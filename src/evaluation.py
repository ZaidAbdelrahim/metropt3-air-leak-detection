"""Alarm logic and evaluation. The SAME functions are used for both models."""
import numpy as np
import pandas as pd
from config import *
from labeling import screened_windows

STEP = pd.Timedelta(INTERVAL)


def flags_to_alarms(flag, n_consec=N_CONSEC, merge_min=MERGE_MIN):
    """flag: boolean Series indexed by interval start (only VALID intervals exist as rows).
    A run of >= n_consec flagged intervals exactly 5 min apart raises a trigger at the END of the n-th interval
    (causal: uses only past data). Triggers less than merge_min apart are merged into one alarm episode."""
    f = flag.sort_index().astype(bool)
    idx = f.index
    contiguous = (pd.Series(idx, index=idx).diff() == STEP).values
    brk = (~f.values) | (~contiguous)
    run_id = np.cumsum(brk)
    run_len = pd.Series(f.values.astype(int), index=idx).groupby(run_id).cumsum().values
    # a flagged interval that follows a gap starts a new run: run_id changes at the gap, so counting restarts
    run_len = np.where(f.values, run_len, 0)
    trig = idx[run_len >= n_consec] + STEP
    if len(trig) == 0:
        return pd.DataFrame({"start": pd.to_datetime([]), "end": pd.to_datetime([])})
    trig = pd.Series(trig)
    ep = (trig.diff() > pd.Timedelta(minutes=merge_min)).cumsum()
    out = trig.groupby(ep).agg(["min", "max"]).rename(columns={"min": "start", "max": "end"})
    return out.reset_index(drop=True)


def event_table(alarms, lead_h=LEAD_H):
    """One row per failure: detected inside the report window? detected with lead? first alarm and delay (h)."""
    rows = []
    for _, f in FAILURES.iterrows():
        # "inside": an alarm episode is ACTIVE at some time inside the report window (its span overlaps the window)
        inside = alarms[(alarms.end >= f.start) & (alarms.start <= f.end)]
        # "with lead": an alarm episode overlaps [start - lead_h, end] (so it may start up to lead_h hours earlier)
        lead = alarms[(alarms.end >= f.start - pd.Timedelta(hours=lead_h)) & (alarms.start <= f.end)]
        first = lead.start.min() if len(lead) else pd.NaT
        rows.append(dict(failure_id=int(f.failure_id), failure_start=f.start, failure_end=f.end,
                         n_alarms_inside_window=len(inside), detected_inside_window=len(inside) > 0,
                         detected_with_lead=len(lead) > 0, first_alarm=first,
                         delay_h=(first - f.start).total_seconds() / 3600 if pd.notna(first) else np.nan))
    return pd.DataFrame(rows)


def false_alarm_episodes(alarms, pre_h=PRE_BUFFER_H, post_h=POST_BUFFER_H, use_maint=True, failures=None):
    """Alarm episodes whose first trigger is OUTSIDE every failure window and OUTSIDE the screened buffers."""
    sw = screened_windows(pre_h, post_h, use_maint, failures)
    keep = np.ones(len(alarms), dtype=bool)
    for _, w in sw.iterrows():
        keep &= ~((alarms.start >= w.lead_start) & (alarms.start <= w.screened_end)).values
    return alarms[keep]


def monitored_days(df):
    """Days of valid data in the normal zone: the fair denominator for false alarms."""
    return (df.zone == "normal").sum() * 5 / 1440


def interval_metrics(df, flag):
    """Secondary metrics. Positives: failure-window intervals. Negatives: normal zone. Buffers excluded."""
    m = df.zone.isin(["failure", "normal"]).values
    y = (df.zone.values[m] == "failure")
    p = np.asarray(flag)[m]
    tp = int((y & p).sum()); fp = int((~y & p).sum()); fn = int((y & ~p).sum()); tn = int((~y & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else np.nan
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=rec, f1=f1)


def summarise(df_split, score, thr, n_consec=N_CONSEC, pre_h=PRE_BUFFER_H, post_h=POST_BUFFER_H, use_maint=True, failures=None):
    """Everything for one threshold on one split."""
    flag = pd.Series(np.asarray(score) > thr, index=df_split.index)
    al = flags_to_alarms(flag, n_consec=n_consec)
    fa = false_alarm_episodes(al, pre_h, post_h, use_maint, failures)
    ev = event_table(al)
    cal_days = (df_split.index.max() + STEP - df_split.index.min()).total_seconds() / 86400
    mdays = monitored_days(df_split)
    flagged_normal_h = float((flag.values & (df_split.zone.values == "normal")).sum() * 5 / 60)
    return dict(flag=flag, alarms=al, false_alarms=fa, events=ev, n_alarms=len(al), n_false=len(fa), flagged_normal_h=flagged_normal_h,
                fa_per_cal_day=len(fa) / cal_days, fa_per_monitored_day=len(fa) / mdays if mdays else np.nan,
                cal_days=cal_days, monitored_days=mdays)


def tune_threshold(df_val, score_val, grid, budget=VAL_FA_BUDGET, n_consec=N_CONSEC):
    """Smallest threshold on the grid whose VALIDATION false alarms per monitored day <= budget."""
    for thr in sorted(grid):
        s = summarise(df_val, score_val, thr, n_consec=n_consec)
        if s["fa_per_monitored_day"] <= budget:
            return thr, s
    thr = max(grid)
    return thr, summarise(df_val, score_val, thr, n_consec=n_consec)
