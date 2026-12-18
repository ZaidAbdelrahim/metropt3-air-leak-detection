"""Interval labels, screened buffers and the time-ordered split. Labels are NEVER used as model inputs."""
import numpy as np
import pandas as pd
from config import *


def _screened_end(f, post_h, use_maint=True):
    post_end = f.end + pd.Timedelta(hours=post_h)
    if use_maint and pd.notna(f.maintenance):
        post_end = max(post_end, f.maintenance)
    return post_end


def add_zones(df, pre_h=PRE_BUFFER_H, post_h=POST_BUFFER_H, use_maint=True, failures=None):
    """zone = failure | pre_buffer | post_buffer | normal. Interval timestamp = interval START; interval spans [t, t+5min)."""
    df = df.copy()
    df["zone"] = "normal"
    df["failure_id"] = 0
    end_t = df.index + pd.Timedelta(INTERVAL)
    for _, f in (FAILURES if failures is None else failures).iterrows():
        post_end = _screened_end(f, post_h, use_maint)
        pre = (end_t > f.start - pd.Timedelta(hours=pre_h)) & (df.index < f.start)
        fail = (end_t > f.start) & (df.index <= f.end)
        post = (df.index > f.end) & (df.index < post_end)
        df.loc[pre & (df.zone == "normal"), "zone"] = "pre_buffer"
        df.loc[post & (df.zone == "normal"), "zone"] = "post_buffer"
        df.loc[fail, "zone"] = "failure"
        df.loc[fail, "failure_id"] = int(f.failure_id)
    return df


def add_split(df):
    df = df.copy()
    df["split"] = np.where(df.index < TRAIN_END, "train", np.where(df.index < VAL_END, "validation", "test"))
    return df


def screened_windows(pre_h=PRE_BUFFER_H, post_h=POST_BUFFER_H, use_maint=True, failures=None):
    """One row per failure: lead_start, start, end, screened_end."""
    rows = []
    for _, f in (FAILURES if failures is None else failures).iterrows():
        rows.append(dict(failure_id=int(f.failure_id), lead_start=f.start - pd.Timedelta(hours=pre_h),
                         start=f.start, end=f.end, screened_end=_screened_end(f, post_h, use_maint)))
    return pd.DataFrame(rows)
