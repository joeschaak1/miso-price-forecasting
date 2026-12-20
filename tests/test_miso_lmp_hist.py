import numpy as np
import pandas as pd

from src.data.miso_lmp_hist import parse_csv

CSV = """Day Ahead Market ExPost LMPs
07/01/2015

,,,All Hours-Ending are Eastern Standard Time (EST)
Node,Type,Value,HE 1,HE 2,HE 3,HE 4,HE 5,HE 6,HE 7,HE 8,HE 9,HE 10,HE 11,HE 12,HE 13,HE 14,HE 15,HE 16,HE 17,HE 18,HE 19,HE 20,HE 21,HE 22,HE 23,HE 24
MINN.HUB,Hub,LMP,11.84,11.84,9.45,10,11.59,14.12,19.2,22,22.48,25.86,24.85,23.81,1,1,1,1,1,1,1,1,1,1,1,30
MINN.HUB,Hub,MCC,-1.93,-1.77,-2.45,-2.81,-4.23,-4.55,-4.19,-2.41,-2.94,-.8,-2.11,0,0,0,0,0,0,0,0,0,0,0,0,0
MINN.HUB,Hub,MLC,-1.2,-1.19,-1.04,-1.12,-1.42,-1.25,-.5,-.5,-.55,-.57,-.8,-.56,0,0,0,0,0,0,0,0,0,0,0,0
ALTE.AZ,Hub,LMP,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
NSP.SHERCO1,Gennode,LMP,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5
"""


def test_parse_csv_est_hours_components_and_filter():
    df = parse_csv(CSV, pd.Timestamp("2015-07-01"), keep={"NSP.SHERCO1"})
    # aggregates labelled "Hub" (ALTE.AZ) are dropped; true hubs and kept nodes stay
    assert set(df.location) == {"MINN.HUB", "NSP.SHERCO1"}
    m = df[df.location == "MINN.HUB"].sort_values("interval_start_utc")
    # HE1 EST on Jul 1 = 05:00 UTC even in summer (EST all year); HE24 = 04:00 UTC next day
    assert m.interval_start_utc.iat[0] == pd.Timestamp("2015-07-01 05:00", tz="UTC")
    assert m.interval_start_utc.iat[-1] == pd.Timestamp("2015-07-02 04:00", tz="UTC")
    assert np.isclose(m.lmp.iat[0], 11.84) and np.isclose(m.congestion.iat[0], -1.93)
    assert np.isclose(m.energy.iat[0], 11.84 + 1.93 + 1.2)  # energy = LMP - MCC - MLC
    assert np.isclose(m.lmp.iat[-1], 30)
