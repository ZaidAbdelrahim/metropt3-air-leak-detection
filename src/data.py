"""Loading and 5-minute aggregation (memory-safe: only needed columns, float32, one pass)."""
import numpy as np
import pandas as pd
from config import SIGNALS, FEATURES, INTERVAL, MIN_SAMPLES


def load_raw(csv_path):
    """Read only the columns we need, with small dtypes (keeps Colab memory low)."""
    use = ["timestamp"] + SIGNALS
    dtypes = {c: "float32" for c in SIGNALS}
    return pd.read_csv(csv_path, usecols=use, dtype=dtypes, parse_dates=["timestamp"])


def raw_summary(csv_path):
    """Basic facts about the whole file: rows, columns, dates, sampling step, gaps."""
    head = pd.read_csv(csv_path, nrows=5)
    full = pd.read_csv(csv_path, usecols=["timestamp"], parse_dates=["timestamp"])
    step = full["timestamp"].diff().dt.total_seconds()
    rows = {
        "rows": len(full), "columns": head.shape[1], "first_timestamp": full.timestamp.min(),
        "last_timestamp": full.timestamp.max(), "median_step_s": step.median(),
        "gaps_longer_than_60s": int((step > 60).sum()), "longest_gap_h": round(step.max() / 3600, 1),
    }
    return rows, list(head.columns)


def aggregate_5min(raw):
    """Mean and std of each signal per 5-minute interval + number of readings in the interval."""
    raw = raw.copy()
    raw["t"] = raw["timestamp"].dt.floor(INTERVAL)
    g = raw.groupby("t")
    agg = pd.concat([g[SIGNALS].mean().add_suffix("_mean"),
                     g[SIGNALS].std().add_suffix("_std"),
                     g.size().rename("n_samples")], axis=1)
    agg = agg[FEATURES + ["n_samples"]]
    agg.index.name = "t"
    return agg


def completeness(agg):
    """How many 5-min intervals are missing / partial. Long gaps are NOT filled: invalid intervals are dropped."""
    full = pd.date_range(agg.index.min(), agg.index.max(), freq=INTERVAL)
    absent = len(full) - len(agg)
    partial = int((agg.n_samples < MIN_SAMPLES).sum())
    valid = agg[agg.n_samples >= MIN_SAMPLES].copy()
    gaps = full.difference(agg.index)
    s = pd.Series(1, index=gaps)
    run = (s.index.to_series().diff() != pd.Timedelta(INTERVAL)).cumsum()
    run_len = s.groupby(run.values).size()
    stats = {
        "expected_intervals": len(full), "present_intervals": len(agg), "absent_intervals": absent,
        "absent_percent": round(100 * absent / len(full), 1), "partial_intervals_dropped": partial,
        "valid_intervals_kept": len(valid), "missing_runs": len(run_len),
        "missing_runs_longer_than_1h": int((run_len > 12).sum()), "longest_missing_run_h": round(run_len.max() * 5 / 60, 1),
    }
    return valid, stats
