# Backtest rules: bid deadline, information availability, trading costs

These rules fix what a forecast may use and what a trade costs. They are enforced in code by
`src/backtest/rules.py`; this document records the reasoning and sources. Researched 2026-12-19.
Re-check before final results, since MISO rates change monthly.

## 1. Day-ahead bid deadline

**Rule: virtual bids for operating day D must be submitted by 10:30 Eastern *Prevailing* Time on D−1.**

- MISO's tariff (as quoted in MISO's Nov 2024 FERC filing, Docket ER25-579) says: *"The Day-Ahead Energy and Operating
  Reserve Market shall close at 1030 hours EPT"*. It defines Eastern Prevailing Time as EDT during daylight saving.
- MISO's virtual-trading onboarding guide says: *"Virtual must be submitted by the Day Ahead Market close at 10:30
  EPT/Eastern Prevailing Time"*, and bids may be submitted "no earlier than seven days before the operating day".
- **Time-zone trap.** MISO's market data (LMP hours, operating day) is in **EST all year**, but the deadline follows the
  wall clock. So the deadline is **10:30 EST (15:30 UTC) in winter but 09:30 EST (14:30 UTC) in summer**. A fixed-EST cutoff
  would leak about one hour of information for the whole daylight-saving season.
- Conflicting older source: a 2016 MISO notice implementing FERC Order 809 described a close tied to Standard Time. The
  2024 tariff language and the current onboarding guide both say 10:30 EPT, so we use that. Re-verify against the current
  BPM-002 (effective 2025-09-30) when it is accessible.
- DA results are posted by 13:30 EPT on D−1 (tariff), i.e. after the deadline.

**Decision time used in backtests: 10:00 EPT on D−1**, a 30-minute buffer to build features and submit bids.
`rules.decision_time_utc(D)` implements it. Any feature timestamped after that instant is look-ahead.

## 2. What is known at decision time (10:00 EPT, D−1)

| Data | Publication timing (observed or documented) | Usable for operating day D? |
|---|---|---|
| DA LMPs and DA binding constraints for D−1 | Posted ~13:30–13:50 EST on D−2 | Yes |
| DA LMPs and constraints for D | Posted after D−1 clearing | **No** (this is what we bid against) |
| RT 5-min LMPs (preliminary) | Near real time | Yes, up to decision time on D−1 |
| RT hourly *final* LMPs (our cache) | Several days after the operating day (D−4 posted by D, observed) | Only as a stand-in for preliminary values for days ≤ D−2. Days ≤ D−5 are available as final |
| RT binding constraints (daily `rt_bc`) for D−2 | File posted ~05:50 EST on D−1 (observed Last-Modified 10:49 GMT) | Yes for D−2 and earlier. D−1 is partial (real-time feed only) |
| Sub-regional power balance (RDT), RT for D−2 | Daily file named D−1 | Yes for D−2 and earlier |
| MISO wind forecast (Multiday Operating Margin report, `YYYYMMDD_mom.xlsx`) | Once a day, ~18:40 EST on the file date (workbook 'modified' time) | The file dated D−2 (lead 29–53 h). 17 of 737 files were re-posted later; then use the latest file issued before decision time (`src/features/wind.py::asof_forecast`) |
| MISO peak-hour operating margin (same MOM report: committed/uncommitted capacity, projected load, reserve requirement) | Same as wind forecast | As-of file for day D (`src/features/build.py::margin_features`) |
| DA-cleared wind schedule (fuel mix) | Only after DA clearing on D−1 | **No** for day D |
| MISO load / solar forecasts | Issued several times a day | Only vintages issued before decision time. **Never** actuals or later revisions |
| Weather model forecasts (HRRR, ECMWF) | Available ~1–2 h (HRRR) to ~6–7 h (ECMWF) after run start | Only runs *available* (not just initialised) before decision time |

Consequence for simple lag features: the latest full day of RT outcomes known at bid time is **D−2** (a same-hour lag of ≥ 48 h),
plus RT hours on D−1 before about 10:00 EPT.

## 3. Costs of a virtual position (per cleared MWh)

Settlement mechanics (MISO onboarding guide; BPM-005):
- A **virtual supply (increment, "inc")** sells at the DA LMP and buys back at the RT LMP: P&L = DA − RT.
- A **virtual demand (decrement, "dec")** buys at the DA LMP and sells back at the RT LMP: P&L = RT − DA.
- Charges that apply on top:

| Charge | Applies to | Basis | Value used (base) | Source / evidence |
|---|---|---|---|---|
| Schedule 17 (DA & RT market administration) | incs and decs | $/MWh cleared | **$0.10** | Monthly rates for 2026 range $0.075–$0.096 (May $0.0852, Jun $0.0817, Oct $0.0746, Nov $0.096). Rounded up |
| Schedule 24 (Local Balancing Authority cost recovery) | incs and decs | $/MWh cleared | **$0.02** | Nov 2026 "Schedule 24 Allocation Rate = $0.0172" (units not stated; assumed $/MWh) |
| Real-Time RSG first-pass distribution (DDC rate) | **net virtual supply (incs)** | $/MWh, rate varies daily | **$0.50** | IMM 2025 State of the Market: RT RSG costs averaged **$0.16/MWh** in 2025 and offset >20% of virtual supply profits. IMM Winter 2026: RT RSG up **more than tenfold** year over year. Base is set well above the 2025 average |
| Day-Ahead RSG distribution | **net virtual demand (decs)**, netted by location | $/MWh, rate varies daily | **$0.05** | Charge type confirmed (onboarding guide). **No published rate level found.** Assumption, covered by sensitivity analysis |
| RT RSG Congestion Management Charge (CMC) | incs or decs that worsen an active constraint | location-specific | **not in base**; +$0.50 in stress | Onboarding guide says virtuals are "potentially subject" to it. Plausibly relevant at congested Upper-Midwest nodes. Not modelled |

**Historical RT RSG levels** (`rules.IMM_RT_RSG_BY_YEAR`, used for year-specific costs in notebook 07). This is the IMM's annual average real-time RSG
cost borne by virtual supply, from each State of the Market report's day-ahead/real-time convergence section:

| Year | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|
| $/MWh | 0.52* | 0.52 | 0.64 | 0.42* | 0.20 | 1.31 | 0.99 | 0.16 | 0.11 | 0.16 |

\* not found; filled from neighbouring years. These are annual averages. Daily rates spike on scarcity days, which is exactly when the selective rule trades,
so a 3× multiplier is used as an event-day stress.

**Daily RSG rates: not found publicly (searched 2026-12-20).** No daily RT RSG/DDC rate file could be located on MISO's public report server
(docs.misoenergy.org/marketreports, which allows no listing; about 30 plausible file names were probed) or via web search. MISO's main market-reports
page is behind Cloudflare and was not scraped. A market participant, or a manual check of that page in a browser, may find it. Until then, the annual IMM
averages below and a 3× event-day stress bracket the cost.

**RSG netting for hedged pairs** (`rules.PAIR_COSTS_NETTED`, found 2026-12-20; a reading of the documents, not verified against settled bills).
- MISO's *Market Settlements 5-Minute Calculation Guide* (MS-OP-029-r53, draft redline, effective Apr 2025), §D.14.6, builds the Day-Ahead Deviation &
  Headroom Charge (DDC, the RT RSG charge on virtual supply) from `DDC_NDL_VIRT_VOL = −(DA_VSCHD_Seller + DA_VSCHD_Buyer)`. That term is summed with the
  participant's other deviations and floored at zero, so the charge falls on **net** virtual supply. The IMM's State of the Market reports describe DDC as
  "assessed to net virtual supply".
- The **Constraint Management Charge** nets virtuals "by AO by Commercial Pricing Node", so it is not netted across the two legs of a pair. The **DA RSG
  distribution** nets locationally (MISO virtual-trading onboarding FAQ: net virtual demand *at a location* pays).
- **Formula chain** (MS-OP-029-r53 §D.14.6–D.14.7):
  1. `DA_VSCHD` = net cleared virtual schedule **by AO by Commercial Pricing Node by hour** (positive = net load, negative = net supply).
  2. `DDC_NDL_VIRT_VOL = −(DA_VSCHD_Seller + DA_VSCHD_Buyer)`, the AO's net virtual supply.
  3. `DDC_DEV_VOL` (per AO, per hour) = `MAX(sum of all notification-deadline deviation volumes incl. DDC_NDL_VIRT_VOL, 0)` + RAC/RT deviation volumes.
  4. `DDC_DIST = DDC_DEV_VOL × MISO_DDC_RATE`.

  So virtual supply is netted against virtual demand (and the AO's other notification-deadline deviations) *before* the zero floor. In contrast, the CMC volume
  is netted only "by AO by Commercial Pricing Node", weighted by the constraint contribution factor.
- Caveats: (i) r53 is a draft redline, so the current effective BPM-005 should be checked. (ii) The summation across CPNodes into the AO-level volume is implied by
  `DDC_DEV_VOL` being an AO-hour quantity, not written as an explicit sum. (iii) Netting needs **both legs to clear**: incs and decs clear independently at
  their offer/bid prices, so a pair submitted as price-takers is assumed. (iv) Not verified against a settlement statement.
- Implication: a balanced inc/dec pair pays Schedule 17 + 24 on both legs plus DA RSG on the dec leg (**about $0.29 base**), plus CMC on one leg in stress
  (**about $0.99**), instead of $0.79 / $3.49 un-netted. This holds only if the participant's whole virtual book is balanced in that hour.
- Sources: [settlements guide](https://cdn.misoenergy.org/20250728%20SUG%20Item%2005%20Draft%20BPM-005%20Market%20Settlements%205%20Minute%20Calculation%20Guide%20(MSC-2024-6)_redlines705644.pdf),
  [virtual trading onboarding](https://cdn.misoenergy.org/Virtual%20Trading%20In%20MISO624133.pdf).

**Cost scenarios** (`rules.COSTS`); every backtest result must be reported under all three:

| Scenario | inc ($/MWh) | dec ($/MWh) | Composition |
|---|---|---|---|
| `low` | 0.28 | 0.13 | S17 0.10 + S24 0.02 + RT RSG 0.16 (2025 avg) / DA RSG 0.01 |
| `base` | 0.62 | 0.17 | S17 0.10 + S24 0.02 + RT RSG 0.50 / DA RSG 0.05 |
| `stress` | 2.62 | 0.87 | S17 0.10 + S24 0.02 + RT RSG 2.00 + CMC 0.50 / DA RSG 0.25 + CMC 0.50 |

For scale: the IMM reports 2025 *average net* virtual profits of +$1.49/MWh (supply) and −$0.30/MWh (demand) market-wide, and our
MINN.HUB mean spread is +$1.48/MWh. **Costs are of the same order as the edge**, so they cannot be ignored or applied loosely.

## 4. Other modelling rules

- **Positions are price-taking**: a cleared quantity at the DA price, i.e. no bid curves. Real virtual bids have limit prices
  (offers −$500 to $1,000; bids −$500 to $2,000) and can fail to clear; price-sensitive bidding is a later refinement.
- **No price impact**: assumes small size (≤ 50 MW per node-hour). Large virtual positions move DA prices, and the IMM imposes volume limits.
- **No netting benefit**: RSG charges apply to *net* positions (by location for DA RSG). We take one direction per node-hour, so
  netting is ignored (conservative).
- **Dead nodes**: virtuals do not clear at islanded ("dead") nodes. Trades at a node in hours when it was dead must be voided
  (to implement; detectable as missing or identical prices).
- **Collateral**: MISO credit exposure for virtuals = Virtual MWh limit × marginal price differential × 2 days. The capital cost
  is ignored, but position sizes are capped so the implied exposure is realistic.
- **Evaluation**: walk-forward only. Report P&L per MWh and in total, hit rate, worst day and worst week, and P&L at the 1st percentile, under all cost
  scenarios. Report alongside the zero-spread, seasonal-naive and quantile-gradient-boosting baselines.
- **Scarcity regime change**: MISO raised its pricing Value of Lost Load from $3,500 to **$10,000/MWh** (requested effective
  2025-09-30; ER25-579). RT spikes above $3,500 (e.g. $6,675 at MINN.HUB on 2026-09-17) are only possible after that date. Tail
  risk in backtests before and after Oct 2025 is not comparable.

## Open items

- Get the current BPM-002 text and confirm 10:30 EPT (and whether it moves on DST-transition days).
- Find historical daily DA and RT RSG distribution rates (MISO "Market Settlements Rates Factors" file, or the IMM) to replace the flat assumptions.
- Quantify preliminary vs final RT LMP differences to justify using final prices as a stand-in for preliminary.

## Sources
- IMM State of the Market reports (Potomac Economics), RT RSG per MWh: [2017](https://www.potomaceconomics.com/wp-content/uploads/2018/07/2017-MISO-SOM_Report_6-26_Final.pdf),
  [2018](https://cdn.misoenergy.org/2018%20State%20of%20the%20Market%20Report364567.pdf),
  [2020](https://www.potomaceconomics.com/wp-content/uploads/2021/05/2020-MISO-SOM_Report_Body_Compiled_Final_rev-6-1-21.pdf),
  [2021](https://www.potomaceconomics.com/wp-content/uploads/2022/06/2021-MISO-SOM_Report_Body_Final.pdf),
  [2022](https://www.potomaceconomics.com/wp-content/uploads/2023/06/2022-MISO-SOM_Report_Body_Final.pdf),
  [2023](https://www.potomaceconomics.com/wp-content/uploads/2024/06/2023-MISO-SOM_Report_Body-Final.pdf),
  [2024](https://cdn.misoenergy.org/20250626%20Markets%20Committee%20of%20the%20BOD%20Item%2004%20State%20of%20the%20Market%20Report703831.pdf),
  [2025](https://cdn.misoenergy.org/20260701%20Markets%20Committee%20of%20the%20BOD%20Item%2004%20State%20of%20the%20Market%20Report765607.pdf)

- MISO FERC filing ER25-579 (2024-11-26), tariff text on market close and the VOLL changes: https://cdn.misoenergy.org/2024-11-26%20Docket%20No.%20ER25-579-000663536.pdf
- MISO, *New Market Participant Onboarding Documentation: Virtual Trading*: https://cdn.misoenergy.org/Virtual%20Trading%20In%20MISO624133.pdf
- MISO settlement rate notices, 2026: [May](https://www.misoenergy.org/markets-and-operations/notifications/market-settlements-notifications/miso-settlements---energy-market-rates-for-may-2026/), [June](https://www.misoenergy.org/markets-and-operations/notifications/market-settlements-notifications/miso-settlements---energy-market-rates-for-june-2026/), [October](https://www.misoenergy.org/markets-and-operations/notifications/market-settlements-notifications/miso-settlements---energy-market-rates-for-october-2026/), [November](https://www.misoenergy.org/markets-and-operations/notifications/market-settlements-notifications/miso-settlements---energy-market-rates-for-november-2026/)
- Potomac Economics (IMM), 2025 State of the Market Report: https://cdn.misoenergy.org/20260701%20Markets%20Committee%20of%20the%20BOD%20Item%2004%20State%20of%20the%20Market%20Report765607.pdf
- Potomac Economics, IMM Quarterly Report Winter 2026: https://www.potomaceconomics.com/wp-content/uploads/2026/03/IMM-Quarterly-Report_Winter-2026-MSC.pdf
- MISO 2016 Day-Ahead timetable notice (older, conflicting): http://www.oasis.oati.com/MISO/MISOdocs/Day_Ahead_Market_Time_Change.pdf
