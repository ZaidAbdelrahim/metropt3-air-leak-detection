"""Full numeric pipeline: aggregate -> label -> split -> fit -> tune on validation -> test ONCE -> sensitivity -> tables.
Usage:  python pipeline.py /path/to/MetroPT3_AirCompressor_.csv   (writes ../results/*.csv and ../results/state.pkl)"""
import sys, os, pickle, time
import numpy as np, pandas as pd
from config import *
from data import *
from labeling import *
from models import *
from evaluation import *
from experiments import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)


def run(csv_path):
    t0 = time.time()
    summ, cols = raw_summary(csv_path)
    raw = load_raw(csv_path)
    agg = aggregate_5min(raw)
    valid, comp = completeness(agg)
    pd.DataFrame([{**summ, "columns_list": ";".join(cols)}]).T.rename(columns={0: "value"}).to_csv(f"{RES}/data_summary.csv")
    pd.DataFrame([comp]).T.rename(columns={0: "value"}).to_csv(f"{RES}/missing_intervals.csv")
    df = add_split(add_zones(valid))
    lab = df.groupby(["split", "zone"]).size().unstack(fill_value=0)
    lab["total_valid_intervals"] = lab.sum(axis=1)
    lab.to_csv(f"{RES}/label_counts.csv")
    split_tab = pd.DataFrame({
        "split": ["train", "validation", "test"], "from": [TRAIN_START, TRAIN_END, VAL_END],
        "until_exclusive": [TRAIN_END, VAL_END, df.index.max() + pd.Timedelta(INTERVAL)],
        "purpose": ["fit scaler + models (report-screened normal only)", "choose thresholds (no documented failure inside)", "final evaluation, used once (contains 4 documented air leaks)"]})
    split_tab["valid_intervals"] = [int((df.split == s).sum()) for s in split_tab.split]
    split_tab.to_csv(f"{RES}/split_dates.csv", index=False)
    screened_windows().to_csv(f"{RES}/failure_windows_and_buffers.csv", index=False)
    # fit on training normal only
    A, B, n_train = fit_models(df)
    df["score_A"], df["score_B"] = A.score(df[FEATURES]), B.score(df[FEATURES])
    val = df[df.split == "validation"]; test = df[df.split == "test"]
    # tune on validation only
    gridA, gridB = make_grids(val)
    thrA, valA = tune_threshold(val, val.score_A.values, gridA)
    thrB, valB = tune_threshold(val, val.score_B.values, gridB)
    # test, once
    resA = summarise(test, test.score_A.values, thrA)
    resB = summarise(test, test.score_B.values, thrB)
    comp_tab, ev, al = comparison_tables(test, thrA, thrB, valA, valB, resA, resB)
    comp_tab.to_csv(f"{RES}/model_comparison.csv", index=False)
    ev.to_csv(f"{RES}/event_detection.csv", index=False)
    al.to_csv(f"{RES}/alarm_episodes_test.csv", index=False)
    threshold_sensitivity(test, thrA, thrB).to_csv(f"{RES}/sensitivity_threshold.csv", index=False)
    assumption_checks(df, thrA, thrB).to_csv(f"{RES}/assumption_checks.csv", index=False)
    feature_drivers(A, test, resA, resB).to_csv(f"{RES}/feature_drivers.csv", index=False)
    event_strength(df, thrA, thrB).to_csv(f"{RES}/event_strength.csv", index=False)
    false_alarm_diagnosis(df, resA, resB).to_csv(f"{RES}/false_alarm_diagnosis.csv", index=False)
    frozen_runs(df).to_csv(f"{RES}/frozen_runs.csv", index=False)
    mt, seed_runs = main_table_models(df)
    mt.to_csv(f"{RES}/paper_table_models.csv", index=False); seed_runs.to_csv(f"{RES}/isolation_forest_seeds.csv", index=False)
    feature_ablation(df).to_csv(f"{RES}/feature_ablation.csv", index=False)
    st_, co_, su_ = eda_train(df, thrA)
    st_.to_csv(f"{RES}/eda_train_stats.csv"); co_.to_csv(f"{RES}/eda_train_corr.csv"); su_.to_csv(f"{RES}/eda_train_summary.csv")
    pd.DataFrame([{"parameter": k, "value": str(v)} for k, v in [
        ("random_seed", SEED), ("interval", INTERVAL), ("min_samples_per_interval", MIN_SAMPLES), ("signals", ", ".join(SIGNALS)),
        ("features", ", ".join(FEATURES)), ("train_intervals", n_train), ("pre_buffer_h", PRE_BUFFER_H), ("post_buffer_h_or_maintenance", POST_BUFFER_H),
        ("alarm_N_consecutive", N_CONSEC), ("alarm_merge_min", MERGE_MIN), ("lead_window_h", LEAD_H), ("validation_FA_budget_per_monitored_day", VAL_FA_BUDGET),
        ("thresholdA_k", round(float(thrA), 3)), ("thresholdB_score", round(float(thrB), 4)), ("IF_trees", IF_TREES), ("IF_contamination", "auto (threshold set on validation)")]]
    ).to_csv(f"{RES}/parameters.csv", index=False)
    with open(f"{RES}/state.pkl", "wb") as fh:
        pickle.dump(dict(df=df, thrA=thrA, thrB=thrB, resA=resA, resB=resB, valA=valA, valB=valB, comp=comp, summ=summ), fh)
    print(f"pipeline finished in {time.time()-t0:.1f} s")
    return df


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "MetroPT3_AirCompressor_.csv")
