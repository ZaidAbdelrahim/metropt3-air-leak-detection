"""Experiment steps shared by pipeline.py and the notebook: comparison table, sensitivity, assumption checks, drivers."""
import numpy as np
import pandas as pd
from config import *
from labeling import *
from models import *
from evaluation import *


def fit_models(df, exclude_days=()):
    """Fit both models on TRAINING NORMAL intervals only."""
    train = df[(df.split == "train") & (df.zone == "normal")]
    for d in exclude_days:
        train = train[train.index.normalize() != pd.Timestamp(d)]
    return ThresholdRule().fit(train[FEATURES]), IsolationForestModel().fit(train[FEATURES]), len(train)


def make_grids(val):
    gridA = np.round(np.arange(0.5, 40.0, 0.05), 3)
    gridB = np.linspace(val.score_B.quantile(0.50), val.score_B.max() + 0.02, 600)
    return gridA, gridB


def comparison_tables(test, thrA, thrB, valA, valB, resA, resB):
    rows, ev_rows, al_rows = [], [], []
    for name, thr, vres, res in [("A: threshold rule", thrA, valA, resA), ("B: Isolation Forest", thrB, valB, resB)]:
        im = interval_metrics(test, res["flag"].values)
        e = res["events"]
        delay = e.loc[e.detected_inside_window, "delay_h"]
        rows.append({"model": name, "threshold": round(float(thr), 4),
                     "val_false_alarms": vres["n_false"], "val_FA_per_monitored_day": round(vres["fa_per_monitored_day"], 3),
                     "events_detected_inside_window": int(e.detected_inside_window.sum()),
                     "events_detected_with_24h_lead": int(e.detected_with_lead.sum()), "events_total": len(e),
                     "false_alarms_test": res["n_false"], "flagged_hours_in_normal_zone": round(res["flagged_normal_h"], 1),
                     "test_calendar_days": round(res["cal_days"], 1),
                     "FA_per_calendar_day": round(res["fa_per_cal_day"], 3),
                     "monitored_normal_days": round(res["monitored_days"], 1), "FA_per_monitored_day": round(res["fa_per_monitored_day"], 3),
                     "interval_precision": round(im["precision"], 3), "interval_recall": round(im["recall"], 3), "interval_F1": round(im["f1"], 3),
                     "TP": im["TP"], "FP": im["FP"], "FN": im["FN"], "TN": im["TN"],
                     "median_delay_h_inside": round(float(delay.median()), 2) if len(delay) else np.nan,
                     "alarm_episodes_total": res["n_alarms"]})
        ee = e.copy(); ee.insert(0, "model", name); ev_rows.append(ee)
        aa = res["alarms"].copy(); aa["model"] = name
        fa_set = set(res["false_alarms"].start)
        aa["type"] = ["false_alarm" if s in fa_set else "inside_or_screened" for s in aa.start]
        al_rows.append(aa)
    return pd.DataFrame(rows), pd.concat(ev_rows), pd.concat(al_rows)


def threshold_sensitivity(test, thrA, thrB):
    sens = []
    kA = sorted(set([2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 8, 10, 15, 20, 30] + [round(float(thrA), 2)]))
    qB = np.unique(np.round(np.concatenate([np.linspace(0.50, 0.72, 45), [thrB]]), 4))
    for name, grid, col in [("A: threshold rule", np.array(kA, float), "score_A"), ("B: Isolation Forest", qB, "score_B")]:
        for thr in grid:
            r = summarise(test, test[col].values, thr)
            sens.append({"model": name, "threshold": round(float(thr), 4),
                         "events_inside_window": int(r["events"].detected_inside_window.sum()),
                         "events_with_lead": int(r["events"].detected_with_lead.sum()),
                         "false_alarms": r["n_false"], "FA_per_calendar_day": round(r["fa_per_cal_day"], 3)})
    sens = pd.DataFrame(sens); sens["selected_on_validation"] = False
    for nm, tv in [("A", thrA), ("B", thrB)]:
        m = sens.model.str.startswith(nm)
        sens.loc[(sens.loc[m, "threshold"] - tv).abs().idxmin(), "selected_on_validation"] = True
    return sens


def assumption_checks(df, thrA, thrB):
    val = df[df.split == "validation"]; test = df[df.split == "test"]
    gridA, gridB = make_grids(val)
    chk = []
    def add(label, name, th, r):
        chk.append({"check": label, "model": name, "threshold": round(float(th), 3),
                    "events_inside_window": int(r["events"].detected_inside_window.sum()), "events_with_lead": int(r["events"].detected_with_lead.sum()),
                    "false_alarms": r["n_false"], "FA_per_calendar_day": round(r["fa_per_cal_day"], 3)})
    for n in (1, 3, 6):
        for name, col, grid in [("A: threshold rule", "score_A", gridA), ("B: Isolation Forest", "score_B", gridB)]:
            th, v = tune_threshold(val, val[col].values, grid, n_consec=n)
            add(f"N consecutive intervals = {n}", name, th, summarise(test, test[col].values, th, n_consec=n))
    for hrs in (12, 24, 48):
        for name, col, th in [("A: threshold rule", "score_A", thrA), ("B: Isolation Forest", "score_B", thrB)]:
            tdf = add_zones(test.drop(columns=["zone", "failure_id"]), pre_h=hrs, post_h=hrs)
            add(f"buffer length = {hrs} h (counting only)", name, th, summarise(tdf, tdf[col].values, th, pre_h=hrs, post_h=hrs))
    for name, col, th in [("A: threshold rule", "score_A", thrA), ("B: Isolation Forest", "score_B", thrB)]:
        add("stated maintenance times NOT used to extend screened zone (24 h after end only)", name, th, summarise(test, test[col].values, th, use_maint=False))
    # alternative reading of the UCI table: "30 Apr 12:00" is the maintenance of leak 1 (and leak 2 has none)
    alt = FAILURES.copy(); alt.loc[0, "maintenance"] = pd.Timestamp("2020-04-30 12:00"); alt.loc[1, "maintenance"] = pd.NaT
    talt = add_zones(test.drop(columns=["zone", "failure_id"]), failures=alt)
    for name, col, th in [("A: threshold rule", "score_A", thrA), ("B: Isolation Forest", "score_B", thrB)]:
        add("alternative reading: maintenance 30 Apr 12:00 belongs to leak 1", name, th, summarise(talt, talt[col].values, th, failures=alt))
    A2, B2, _ = fit_models(df, exclude_days=["2020-03-12"])
    v2 = val.copy(); t2 = test.copy()
    for name, M, key in [("A: threshold rule", A2, "A"), ("B: Isolation Forest", B2, "B")]:
        v2["s"] = M.score(v2[FEATURES]); t2["s"] = M.score(t2[FEATURES])
        grid = gridA if key == "A" else np.linspace(v2.s.quantile(0.5), v2.s.max() + 0.02, 600)
        th, v = tune_threshold(v2, v2.s.values, grid)
        add("training without 12 Mar 2020 (unreported unusual day)", name, th, summarise(t2, t2.s.values, th))
    return pd.DataFrame(chk)


def feature_drivers(A, test, resA, resB):
    drv = []
    tt = test[test.zone.isin(["failure", "normal"])]
    Z = pd.DataFrame(A.zscores(tt[FEATURES]), index=tt.index, columns=FEATURES)
    for name, res in [("A: threshold rule", resA), ("B: Isolation Forest", resB)]:
        fl = res["flag"].reindex(tt.index).values
        for f in FEATURES:
            drv.append({"model": name, "feature": f, "median_z_flagged": round(float(Z.loc[fl, f].median()), 2) if fl.any() else np.nan,
                        "median_z_unflagged": round(float(Z.loc[~fl, f].median()), 2),
                        "median_raw_flagged": round(float(tt.loc[fl, f].median()), 3) if fl.any() else np.nan,
                        "median_raw_unflagged": round(float(tt.loc[~fl, f].median()), 3), "n_flagged": int(fl.sum())})
    return pd.DataFrame(drv)


def event_strength(df, thrA, thrB):
    """For each documented leak: highest score level that 3 consecutive intervals inside the window all exceed."""
    rows = []
    for _, f in FAILURES.iterrows():
        w = df[(df.index >= f.start) & (df.index <= f.end)]
        for nm, col, thr in [("A", "score_A", thrA), ("B", "score_B", thrB)]:
            rows.append(dict(failure_id=int(f.failure_id), model=nm, duration_h=round((f.end - f.start).total_seconds() / 3600, 1), n_intervals=len(w),
                             peak_persistent_score=round(float(w[col].rolling(3).min().max()), 3), threshold=round(float(thr), 3),
                             share_flagged=round(float((w[col] > thr).mean()), 3), median_score=round(float(w[col].median()), 3)))
    return pd.DataFrame(rows)


def false_alarm_diagnosis(df, resA, resB):
    """Is a false alarm a frozen (zero-variance) logger value? Post-hoc diagnostic only; not used to change any model."""
    frozen = (df.TP2_std == 0) & (df.Motor_current_std == 0) & (df.Oil_temperature_std == 0)
    out = []
    for nm, res in [("A: threshold rule", resA), ("B: Isolation Forest", resB)]:
        for _, a in res["false_alarms"].iterrows():
            m = (df.index >= a.start - pd.Timedelta(minutes=15)) & (df.index <= a.end)
            out.append(dict(model=nm, start=a.start, end=a.end, duration_h=round((a.end - a.start).total_seconds() / 3600 + 0.25, 2),
                            share_frozen_intervals=round(float(frozen[m].mean()), 2), TP2_std_median=round(float(df.TP2_std[m].median()), 3)))
    return pd.DataFrame(out)


def frozen_runs(df, min_intervals=12):
    """Runs (>= 1 h) where all three signals have exactly zero spread inside every interval = frozen logger / stuck values."""
    frozen = ((df.TP2_std == 0) & (df.Motor_current_std == 0) & (df.Oil_temperature_std == 0)).values
    run = np.cumsum(np.r_[True, frozen[1:] != frozen[:-1]])
    out = []
    for r in np.unique(run):
        m = run == r
        if frozen[m][0] and m.sum() >= min_intervals:
            sub = df[m]
            out.append(dict(start=sub.index[0], end=sub.index[-1] + pd.Timedelta(INTERVAL), hours=round(m.sum() * 5 / 60, 1),
                            TP2_value=round(float(sub.TP2_mean.median()), 2), current_value=round(float(sub.Motor_current_mean.median()), 2),
                            oil_temperature_value=round(float(sub.Oil_temperature_mean.median()), 2), split=sub.split.iloc[0]))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------------------
# Extras requested by the paper template: seeds, single-signal baseline, feature ablation, training-period EDA
# ---------------------------------------------------------------------------------------------------------------
def run_variant(df, cols, kind, seed=SEED, n_consec=N_CONSEC):
    """Fit on training normal, tune the threshold on validation (false-alarm budget), evaluate on test.
    kind 'A' = z-score threshold rule on `cols`; kind 'B' = Isolation Forest on `cols`."""
    train = df[(df.split == "train") & (df.zone == "normal")]
    val = df[df.split == "validation"]; test = df[df.split == "test"]
    M = ThresholdRule().fit(train[cols]) if kind == "A" else IsolationForestModel(seed).fit(train[cols])
    sv, st = M.score(val[cols]), M.score(test[cols])
    grid = np.round(np.arange(0.5, 40.0, 0.05), 3) if kind == "A" else np.linspace(np.quantile(sv, 0.5), sv.max() + 0.02, 600)
    thr, _ = tune_threshold(val, sv, grid, n_consec=n_consec)
    r = summarise(test, st, thr, n_consec=n_consec)
    im = interval_metrics(test, r["flag"].values)
    return dict(threshold=float(thr), events=int(r["events"].detected_inside_window.sum()), false_alarms=r["n_false"],
                fa_per_day=r["fa_per_cal_day"], precision=im["precision"], recall=im["recall"], f1=im["f1"],
                flagged_hours=r["flagged_normal_h"])


def main_table_models(df, seeds=(42, 43, 44, 45, 46)):
    """Table of the paper: single-signal rule, six-feature rule, Isolation Forest (mean +- std over seeds)."""
    rows = []
    single = run_variant(df, ["TP2_mean"], "A")
    six = run_variant(df, FEATURES, "A")
    rows.append(dict(model="Single-signal rule (TP2 mean)", seeds=1, **{f"{k}_mean": v for k, v in single.items()}, **{f"{k}_std": 0.0 for k in single}))
    rows.append(dict(model="Six-feature threshold rule (Model A)", seeds=1, **{f"{k}_mean": v for k, v in six.items()}, **{f"{k}_std": 0.0 for k in six}))
    runs = pd.DataFrame([run_variant(df, FEATURES, "B", seed=s) | {"seed": s} for s in seeds])
    rows.append(dict(model="Isolation Forest (Model B)", seeds=len(seeds), **{f"{k}_mean": runs[k].mean() for k in single}, **{f"{k}_std": runs[k].std(ddof=1) for k in single}))
    return pd.DataFrame(rows), runs


def feature_ablation(df):
    """Remove one design choice at a time (feature group), re-fit, re-tune on validation, evaluate on test."""
    variants = {"all six features": FEATURES,
                "without TP2 (pressure)": [f for f in FEATURES if not f.startswith("TP2")],
                "without Motor_current": [f for f in FEATURES if not f.startswith("Motor")],
                "without Oil_temperature": [f for f in FEATURES if not f.startswith("Oil")],
                "means only (no std)": [f for f in FEATURES if f.endswith("_mean")],
                "TP2 mean only": ["TP2_mean"]}
    rows = []
    for name, cols in variants.items():
        for kind, mname in [("A", "A: threshold rule"), ("B", "B: Isolation Forest")]:
            r = run_variant(df, cols, kind)
            rows.append(dict(variant=name, model=mname, n_features=len(cols), **r))
    out = pd.DataFrame(rows)
    base = out[out.variant == "all six features"].set_index("model")
    out["fa_per_day_change_pct"] = [100 * (r.fa_per_day / base.loc[r.model, "fa_per_day"] - 1) if base.loc[r.model, "fa_per_day"] else np.nan for r in out.itertuples()]
    return out


def eda_train(df, thrA):
    """Exploratory analysis on the TRAINING period only (1 Feb - 15 Mar), as the template requires."""
    tr = df[df.split == "train"]
    trn = tr[tr.zone == "normal"]
    stats = trn[FEATURES].describe(percentiles=[0.01, 0.5, 0.99]).T.round(3)
    corr = trn[FEATURES].corr().round(2)
    full = pd.date_range(tr.index.min(), TRAIN_END - pd.Timedelta(INTERVAL), freq=INTERVAL)
    daily = trn.TP2_mean.resample("D").mean().dropna()
    unusual_days = [str(d.date()) for d in daily[daily > 3.0].index]
    frozen = ((trn.TP2_std == 0) & (trn.Motor_current_std == 0) & (trn.Oil_temperature_std == 0)).sum()
    summary = {"train_valid_intervals": len(trn), "train_grid_intervals": len(full), "train_missing_intervals": len(full) - len(tr),
               "missing_share_percent": round(100 * (len(full) - len(tr)) / len(full), 1),
               "frozen_intervals": int(frozen), "days_with_TP2_daily_mean_above_3_bar": ";".join(unusual_days),
               "intervals_with_A_score_above_chosen_k": int((trn.score_A > thrA).sum()),
               "oil_temperature_std_median_Feb": round(float(tr.loc[:"2020-02-29", "Oil_temperature_std"].median()), 3),
               "oil_temperature_std_median_Mar": round(float(tr.loc["2020-03-01":, "Oil_temperature_std"].median()), 3)}
    return stats, corr, pd.DataFrame([summary]).T.rename(columns={0: "value"})
