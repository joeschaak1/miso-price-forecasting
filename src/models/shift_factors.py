"""Infer nodal shift factors from published congestion components and shadow prices.

Physics
-------
MISO publishes shadow prices mu[k,t] <= 0 for binding constraints. A node whose injection
adds flow on a binding constraint has its price lowered, so in MISO's sign convention

    MCC[n,t] = sum_k SF[n,k] * mu[k,t]          (SF > 0: injection at n loads constraint k)

(CLAUDE.md writes -SF*mu, which is the same relation with mu >= 0). SFs are relative to
MISO's load-weighted reference. If every binding constraint is included and SFs are
constant, the relation is exact: there is no intercept and no noise term apart from rounding,
SF drift (topology changes) and omitted constraints. That makes regression residuals
diagnostic rather than just noise.

Estimator
---------
Ridge regression on a sparse hours x constraints design, solved for all nodes at once via
the Gram matrix: B = (X'X + D)^-1 X'Y, where D is a diagonal penalty.

Two keyings of a constraint:
- "id": one column per MISO Constraint_ID.
- "hier": each constraint's mu enters twice, in a column for its *monitored element*
  (shared by all contingencies and re-issued IDs on that element) and in its own ID column,
  with a smaller penalty on the element block. The effective SF is SF_element + delta_id. A
  constraint never seen in training inherits its element's SF instead of zero.

Sub-regional power balance constraints (RDT) enter as extra columns keyed "RDT:<name>".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data.miso_pbc import to_utc_hour_start

PROJECT_ROOT = Path(__file__).resolve().parents[2]
P = PROJECT_ROOT / "data" / "processed"
MISO_TZ = "EST"


def hours_index(start="2024-12-01", end="2026-11-30") -> pd.DatetimeIndex:
    t0 = pd.Timestamp(start, tz=MISO_TZ).tz_convert("UTC")
    t1 = (pd.Timestamp(end, tz=MISO_TZ) + pd.Timedelta(days=1)).tz_convert("UTC")
    return pd.date_range(t0, t1, freq="h", inclusive="left")


def load_nodes() -> list[str]:
    d = json.loads((Path(__file__).parent / "sf_nodes.json").read_text())
    return d["upper_midwest"] + d["contrast"]


def _norm(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.upper().str.replace(r"\s+", " ", regex=True).str.strip()


def element_map() -> pd.Series:
    """constraint_id -> monitored-element key (normalised branch name; constraint name if blank)."""
    dim = pd.read_parquet(P / "constraint_dim.parquet").set_index("constraint_id")
    b = _norm(dim["branch_name"])
    return ("EL:" + b.where(b != "", _norm(dim["constraint_name"]))).rename("element")


def load_pbc(market: str, label: str = "start") -> pd.DataFrame:
    """Hourly RDT shadow prices (RT: mean of 5-min values, non-binding = 0)."""
    d = pd.read_parquet(P / f"pbc_{market}_raw.parquet").dropna(subset=["market_hour_est"])
    key = "RDT:" + d["constraint_name"]
    if market == "da":
        t = to_utc_hour_start(d["market_hour_est"], label)
        return pd.DataFrame({"interval_start_utc": t, "key": key, "mu": d["shadow_price"]})
    shift = pd.Timedelta(0) if label == "start" else pd.Timedelta(minutes=5)
    t = (d["market_hour_est"] - shift).dt.tz_localize(MISO_TZ).dt.tz_convert("UTC").dt.floor("h")
    g = pd.DataFrame({"interval_start_utc": t, "key": key, "mu": d["shadow_price"] / 12.0})
    return g.groupby(["interval_start_utc", "key"], as_index=False)["mu"].sum()


def load_mu(market: str, include_pbc: bool = True, pbc_label: str = "start") -> pd.DataFrame:
    """Long table (interval_start_utc, constraint_id, key, element, mu) of hourly shadow prices."""
    f = {"da": "constraints_da_hourly", "rt": "constraints_rt_hourly"}[market]
    d = pd.read_parquet(P / f"{f}.parquet", columns=["interval_start_utc", "constraint_id", "shadow_price"])
    d = d.rename(columns={"shadow_price": "mu"})
    d["key"] = "ID:" + d["constraint_id"].astype(str)
    d = d.join(element_map(), on="constraint_id")
    d["element"] = d["element"].fillna(d["key"])
    if include_pbc:
        pb = load_pbc(market, pbc_label)
        pb["element"] = pb["key"]
        d = pd.concat([d, pb], ignore_index=True)
    return d


@dataclass
class Design:
    X: sp.csr_matrix
    columns: pd.Index
    penalty_scale: np.ndarray  # multiplier on lambda per column
    hours: pd.DatetimeIndex


def design_columns(mu: pd.DataFrame, keying: str = "id", element_penalty: float = 0.1) -> tuple[pd.Index, np.ndarray]:
    """Column index (and per-column penalty multiplier) for a keying scheme.

    keying='id'   : one column per key (constraint ID or RDT).
    keying='hier' : element columns (penalty x element_penalty) followed by ID columns (penalty x 1).
                    RDT keys get only one column (they are their own element).
    """
    if keying == "id":
        cols = pd.Index(mu["key"].unique())
        return cols, np.ones(len(cols))
    if keying != "hier":
        raise ValueError(keying)
    is_rdt = mu["key"].str.startswith("RDT:")
    el_cols = pd.Index(mu["element"].unique())
    id_cols = pd.Index(mu.loc[~is_rdt, "key"].unique())
    return el_cols.append(id_cols), np.r_[np.full(len(el_cols), element_penalty), np.ones(len(id_cols))]


def build_design(mu: pd.DataFrame, hours: pd.DatetimeIndex, keying: str = "id", element_penalty: float = 0.1,
                 columns: tuple[pd.Index, np.ndarray] | None = None) -> Design:
    """Sparse hours x columns design. Pass `columns` (from design_columns on a union of markets)
    to build DA and RT designs that share columns; keys not in `columns` are dropped."""
    mu = mu[mu["interval_start_utc"].isin(hours)]
    cols, scale = columns if columns is not None else design_columns(mu, keying, element_penalty)
    hpos = pd.Series(np.arange(len(hours)), index=hours)
    rows = hpos[mu["interval_start_utc"]].to_numpy()
    if keying == "id":
        c = cols.get_indexer(mu["key"])
        r, v = rows, mu["mu"].to_numpy()
    else:
        is_rdt = mu["key"].str.startswith("RDT:").to_numpy()
        r = np.concatenate([rows, rows[~is_rdt]])
        c = np.concatenate([cols.get_indexer(mu["element"]), cols.get_indexer(mu.loc[~is_rdt, "key"])])
        v = np.concatenate([mu["mu"].to_numpy(), mu.loc[~is_rdt, "mu"].to_numpy()])
    keep = c >= 0
    X = sp.csr_matrix((v[keep], (r[keep], c[keep])), shape=(len(hours), len(cols)))
    return Design(X, cols, scale, hours)


def fit_ridge(X: sp.spmatrix, Y: np.ndarray, lam: float, scale: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """(Weighted) ridge without intercept for all columns of Y at once.

    Minimises sum_t w_t ||y_t - x_t B||^2 + lam * sum_j scale_j ||B_j||^2.
    Columns of X that are all-zero get coefficient 0 (no information, so no SF estimate).
    """
    active = np.asarray(abs(X).sum(axis=0)).ravel() > 0
    B = np.zeros((X.shape[1], Y.shape[1]))
    if not active.any():
        return B
    Xa = X[:, active]
    Xw = Xa if w is None else sp.diags(w) @ Xa
    G = (Xw.T @ Xa).toarray()
    G[np.diag_indices_from(G)] += lam * scale[active]
    B[active] = np.linalg.solve(G, np.asarray(Xw.T @ Y))
    return B


def effective_sf(design: Design, B: np.ndarray, mu_keys: pd.DataFrame) -> pd.DataFrame:
    """Per constraint key: SF = (element coef) + (ID coef) under 'hier'; just the coef under 'id'."""
    pos = pd.Series(np.arange(len(design.columns)), index=design.columns)
    km = mu_keys.drop_duplicates("key").set_index("key")["element"]
    out = {}
    for key, el in km.items():
        v = np.zeros(B.shape[1])
        if key in pos.index:
            v = v + B[pos[key]]
        if el != key and el in pos.index:
            v = v + B[pos[el]]
        out[key] = v
    return pd.DataFrame(out).T


def walk_forward(mu: pd.DataFrame, Y: pd.DataFrame, keying: str, lam: float, train_days: int,
                 test_start: str, test_days: int = 7, element_penalty: float = 0.1,
                 half_life_days: float | None = None, return_sf_at: list[str] | None = None,
                 mu_eval: pd.DataFrame | None = None, Y_eval: pd.DataFrame | None = None):
    """Rolling refit: train on the trailing `train_days` (optionally with exponentially decaying
    sample weights, half-life `half_life_days`), predict the next `test_days` using the *realised*
    shadow prices of the test week. This is a structural test, not a forecast.

    If `mu_eval`/`Y_eval` are given (e.g. RT), SFs fitted on (mu, Y) (e.g. DA) are applied to
    mu_eval: the DA->RT transfer test. Both designs share columns.

    Returns (pred DataFrame aligned to Y_eval or Y over the test period, dict of SF snapshots).
    """
    hours = Y.index
    if mu_eval is None:
        d = build_design(mu, hours, keying, element_penalty)
        Xe = d.X.tocsr()
    else:
        cols = design_columns(pd.concat([mu, mu_eval], ignore_index=True), keying, element_penalty)
        d = build_design(mu, hours, keying, element_penalty, columns=cols)
        Xe = build_design(mu_eval, hours, keying, element_penalty, columns=cols).X.tocsr()
    Xc = d.X.tocsr()
    Yv = Y.to_numpy(dtype=float)
    pred = pd.DataFrame(np.nan, index=hours, columns=Y.columns)
    snaps = {}
    t = pd.Timestamp(test_start, tz=MISO_TZ).tz_convert("UTC")
    end = hours[-1] + pd.Timedelta(hours=1)
    want = [pd.Timestamp(s, tz=MISO_TZ).tz_convert("UTC") for s in (return_sf_at or [])]
    while t < end:
        tr = (hours >= t - pd.Timedelta(days=train_days)) & (hours < t)
        te = (hours >= t) & (hours < min(t + pd.Timedelta(days=test_days), end))
        w = None
        if half_life_days:
            age = (t - hours[tr]) / pd.Timedelta(days=1)
            w = 0.5 ** (np.asarray(age) / half_life_days)
        B = fit_ridge(Xc[tr], Yv[tr], lam, d.penalty_scale, w)
        pred.iloc[te] = Xe[te] @ B
        for w in want:
            if t <= w < t + pd.Timedelta(days=test_days):
                snaps[w] = (d, B)
        t += pd.Timedelta(days=test_days)
    return pred, snaps


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[m], yhat[m]
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def scores(Y: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    m = pred.notna().all(axis=1)
    y, p = Y[m], pred[m]
    res = y - p
    return pd.DataFrame({
        "r2": [r2(y[c].to_numpy(), p[c].to_numpy()) for c in Y.columns],
        "mae": res.abs().mean().to_numpy(),
        "rmse": np.sqrt((res**2).mean()).to_numpy(),
        "mcc_sd": y.std().to_numpy(),
        "median_abs_err": res.abs().median().to_numpy(),
    }, index=Y.columns)


# Final configuration, chosen on the Jun-Nov 2025 validation period (notebooks/03, section 3).
BEST = dict(keying="hier", lam=10_000, train_days=182, element_penalty=0.3, half_life_days=30)


def fit_window(mu: pd.DataFrame, Y: pd.DataFrame, end: str, train_days: int = 182, keying: str = "hier",
               lam: float = 10_000, element_penalty: float = 0.3, half_life_days: float | None = 30,
               start: str | None = None) -> pd.DataFrame:
    """Fit SFs on one window ending at `end` (EST date, exclusive). Returns effective SF per
    constraint key (rows) x node (columns), plus 'hours_binding' in the window."""
    t1 = pd.Timestamp(end, tz=MISO_TZ).tz_convert("UTC")
    t0 = pd.Timestamp(start, tz=MISO_TZ).tz_convert("UTC") if start else t1 - pd.Timedelta(days=train_days)
    hours = Y.index[(Y.index >= t0) & (Y.index < t1)]
    m = mu[mu["interval_start_utc"].isin(hours)]
    d = build_design(m, hours, keying, element_penalty)
    w = None
    if half_life_days:
        w = 0.5 ** (np.asarray((t1 - hours) / pd.Timedelta(days=1)) / half_life_days)
    B = fit_ridge(d.X, Y.loc[hours].to_numpy(dtype=float), lam, d.penalty_scale, w)
    out = effective_sf(d, B, m)
    out.columns = Y.columns
    out["hours_binding"] = m.groupby("key").size().reindex(out.index).fillna(0).astype(int)
    return out
