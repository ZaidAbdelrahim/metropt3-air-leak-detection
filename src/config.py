"""Central settings for the MetroPT-3 project. Change values HERE only."""
import pandas as pd

SEED = 42                      # fixed random seed (reproducibility)
INTERVAL = "5min"              # aggregation interval
MIN_SAMPLES = 15               # an interval needs >= 15 of ~30 readings (50 %), otherwise it is "invalid"

# The three chosen signals (exact column names found in the CSV)
SIGNALS = ["TP2", "Motor_current", "Oil_temperature"]
FEATURES = [f"{s}_{stat}" for s in SIGNALS for stat in ("mean", "std")]
UNITS = {"TP2": "bar", "Motor_current": "A", "Oil_temperature": "°C"}

# Failure reports: UCI MetroPT-3 page, "Failure Information" table
# https://archive.ics.uci.edu/dataset/791/metropt+3+dataset  (all four are "Air leak", severity "High stress")
FAILURES = pd.DataFrame({
    "failure_id": [1, 2, 3, 4],
    "start": pd.to_datetime(["2020-04-18 00:00", "2020-05-29 23:30", "2020-06-05 10:00", "2020-07-15 14:30"]),
    "end":   pd.to_datetime(["2020-04-18 23:59", "2020-05-30 06:00", "2020-06-07 14:30", "2020-07-15 19:00"]),
    # Maintenance times as printed on the UCI page. In the flattened table text, "Maintenance on 30Apr at 12:00" sits on the
    # row of leak 2 (29-30 May). 30 April cannot follow a leak in late May, so we read it as a typo for 30 May 12:00.
    # Leak 1 has NO stated maintenance. The other reading (30 Apr 12:00 belongs to leak 1) is tested in the assumption checks.
    "maintenance": pd.to_datetime([None, "2020-05-30 12:00", "2020-06-08 16:00", "2020-07-16 00:00"]),
})

# Time-ordered split (never random)
TRAIN_START = pd.Timestamp("2020-02-01 00:00")
TRAIN_END   = pd.Timestamp("2020-03-15 00:00")   # train = [start, end)
VAL_END     = pd.Timestamp("2020-04-17 00:00")   # validation = [TRAIN_END, VAL_END) ; test = [VAL_END, end of data]

# Buffers (screened zones)
PRE_BUFFER_H = 24      # hours before each failure start
POST_BUFFER_H = 24     # hours after failure end (or until the stated maintenance time, whichever is later)

# Alarm logic (SAME for both models)
N_CONSEC = 3           # need 3 consecutive flagged 5-min intervals (15 min) to raise an alarm
MERGE_MIN = 60         # alarm triggers closer than 60 min are merged into one alarm episode
LEAD_H = 24            # a failure also counts as "detected with lead" if the first alarm is <= 24 h before its start

# Threshold choice on the validation period only
VAL_FA_BUDGET = 0.2    # allowed false alarms per monitored day on validation (1 per 5 days)

# Isolation Forest settings (fixed)
IF_TREES = 200
