"""Builds MetroPT3_Project.ipynb from src/*.py (so notebook code == src code) plus beginner-friendly markdown."""
import re, nbformat as nbf

def src(name):
    t = open(f"src/{name}.py").read()
    t = re.sub(r"^from (config|data|labeling|models|evaluation|experiments|plotting|cases) import .*\n", "", t, flags=re.M)
    t = t.replace('import matplotlib\nmatplotlib.use("Agg")\n', "import matplotlib\n")
    return t.strip() + "\n"

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""# MetroPT-3 air-compressor project: unsupervised anomaly detection vs a simple threshold rule
**Course:** Machine Intelligence I, German Jordanian University (GJU), Dr Sahar Qaadan  |  **Students:** [NAME 1], [NAME 2]

**Engineering question:** *Can an unsupervised anomaly detector trained only on normal compressor operation flag the documented air-leak failures of a metro compressor, and how does it compare with a simple threshold rule, in terms of detected leak events and false alarms per day?*

**How to use this notebook (no Python needed):** click **Runtime > Run all**. When asked, upload the file `MetroPT3_AirCompressor_.csv`. Everything else runs by itself (about 3-6 minutes on free Colab). Every code cell has a short explanation above it.

**Important honesty note.** Anomaly detection flags *unusual* behaviour. It does **not** by itself show that failures can be *predicted in advance*. There are only **four** documented leaks, so all results carry large uncertainty.""")

md("## 0. Setup\nThis cell loads the tools (libraries) we use and fixes the random seed so everyone gets the same numbers. Colab already has these libraries; the `pip` line is only a safety net.")
code("""!pip -q install pandas scikit-learn matplotlib
import os, glob, random, warnings, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
warnings.filterwarnings("ignore")
random.seed(42); np.random.seed(42)          # fixed seeds = reproducible results
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
FIG, RES = "figures", "results"
def show(path, width=900):                    # helper: display a saved figure
    display(Image(filename=path, width=width))
print("Setup finished")""")

md("""## 0b. Project code (helper functions)
The next cells contain the project's functions. They are identical to the files in the `src/` folder. **You only need to run them (they do nothing visible); read the comments if you are curious.**
1. `config` - all settings in one place (signals, failure dates, split dates, alarm rule).""")
code(src("config"))
md("2. `data` - reading the big CSV safely (only needed columns, small number types) and averaging to 5-minute intervals.")
code(src("data"))
md("3. `labeling` - marks each 5-minute interval as *normal*, *inside a failure*, or *screened* (buffer), and assigns train / validation / test.")
code(src("labeling"))
md("4. `models` - Model A (threshold rule) and Model B (Isolation Forest).")
code(src("models"))
md("5. `evaluation` - turns flags into alarms (same rule for both models) and counts detected events and false alarms.")
code(src("evaluation"))
md("6. `experiments` - the comparison table, sensitivity study, assumption checks and feature comparison.")
code(src("experiments"))
md("7. `plotting` and `cases` - all figures (PNG, 200 dpi).")
code(src("plotting"))
code(src("cases"))

md("""## 1. Load the data
**What one row is:** one reading of the compressor every ~10 seconds (pressures, temperature, motor current, valve signals).
The next cell looks for `MetroPT3_AirCompressor_.csv` in the usual places. In Colab, if it is not found, it opens an upload button.
(Source: Davari, Veloso, Ribeiro and Gama, *MetroPT-3 Dataset*, UCI Machine Learning Repository, donated 21 March 2023, https://doi.org/10.24432/C5VW3R, licence CC BY 4.0.)""")
code("""def find_csv():
    for pat in ["MetroPT3*Compressor*.csv", "/content/MetroPT3*Compressor*.csv", "/content/drive/MyDrive/**/MetroPT3*Compressor*.csv",
                "/mnt/user-data/uploads/MetroPT3*Compressor*.csv", "**/MetroPT3*Compressor*.csv"]:
        hits = glob.glob(pat, recursive=True)
        if hits: return hits[0]
    try:
        from google.colab import files
        print("Please upload MetroPT3_AirCompressor_.csv (about 218 MB, takes a minute)")
        up = files.upload(); return list(up.keys())[0]
    except ImportError:
        raise FileNotFoundError("Put MetroPT3_AirCompressor_.csv next to this notebook.")
CSV_PATH = find_csv(); print("Using file:", CSV_PATH)""")
md("**Inspect the file:** rows, columns, date range, sampling step, missing values and gaps (the exact column names come from the file itself).")
code("""summ, cols = raw_summary(CSV_PATH)
for k, v in summ.items(): print(f"{k:24s} {v}")
print("\\nColumns in the file:", cols)
full_head = pd.read_csv(CSV_PATH, nrows=200000)
print("Missing values in the first 200k rows:", int(full_head.isna().sum().sum()))
pd.DataFrame([{**summ, "columns_list": ";".join(cols)}]).T.rename(columns={0: "value"}).to_csv(f"{RES}/data_summary.csv")
full_head.dtypes.to_frame("dtype").T""")

md("""## 2. Choose three signals (and why)
* **TP2 (bar)** - pressure measured at the compressor. It is about 0 when the compressor is *unloaded or off* and about 8-10 bar when it is *loaded*, so its 5-minute mean tells us how much of the time the compressor is working under load. An air leak makes the compressor work more, so this is the most direct pressure signal here. (The reservoir pressure `Reservoirs` is another option, but it stays near 9 bar and changes little.)
* **Motor_current (A)** - electric current of one motor phase (about 0 A off, about 4 A unloaded, about 7 A loaded).
* **Oil_temperature (°C)** - the compressor oil heats up when the machine works harder.

Other sensors exist (TP3, H1, DV_pressure, valve signals, ...). We ignore them to keep the study simple. For each signal we use the **mean** and the **standard deviation (std)** per 5-minute interval, giving six features.""")
code("""raw = load_raw(CSV_PATH)
print("Memory used by the three signals:", round(raw.memory_usage(deep=True).sum()/1e6, 1), "MB (small enough for free Colab)")
raw[SIGNALS].describe().round(2)""")

md("""## 3. Aggregate to 5-minute intervals, then look at missing data
Each 5-minute interval normally holds about 30 readings. We keep an interval only if it has **at least 15 readings**. We do **not** fill gaps: missing or partial intervals are dropped and counted.""")
code("""agg = aggregate_5min(raw)
valid, comp = completeness(agg)
for k, v in comp.items(): print(f"{k:30s} {v}")
pd.DataFrame([comp]).T.rename(columns={0: "value"}).to_csv(f"{RES}/missing_intervals.csv")
agg.head()""")
md("**One representative week** (16-22 March). The compressor switches between loaded and unloaded every few minutes. Amber hatched areas are gaps of one hour or longer.")
code("""fig_week(valid, f"{FIG}/fig01_week.png"); show(f"{FIG}/fig01_week.png")""")

md("""## 4. Failure reports and the interval label table
The dataset has **no labels**. The company's failure reports are listed on the UCI page (https://archive.ics.uci.edu/dataset/791/metropt+3+dataset): four **air leaks** (see `FAILURES` in the config cell above). These dates were copied from that page. The note "Maintenance on 30Apr at 12:00" stands on the row of leak 2 (29-30 May); 30 April cannot follow that leak, so we read it as a typo for 30 May (no effect, because the 24 h rule is longer). Leak 1 then has no stated maintenance. The other reading (the note belongs to leak 1) is tested in section 15 and lowers the false alarms by 3.

Each interval becomes **failure** (inside a report window), **pre_buffer** (24 h before a failure), **post_buffer** (after the failure until the stated maintenance, at least 24 h) or **normal**. The two buffers are *screened*: never used for training and never counted as false alarms. The labels are **never** given to the models.""")
code("""df = add_split(add_zones(valid))
lab = df.groupby(["split", "zone"]).size().unstack(fill_value=0); lab["total_valid_intervals"] = lab.sum(axis=1)
lab.to_csv(f"{RES}/label_counts.csv"); screened_windows().to_csv(f"{RES}/failure_windows_and_buffers.csv", index=False)
display(FAILURES); display(lab)
fig_availability(df, f"{FIG}/fig02_availability.png"); show(f"{FIG}/fig02_availability.png")""")

md("""**Data-quality check - frozen values.** In some stretches all three signals are *exactly constant* (zero spread) for hours: the logger kept repeating one value. We list runs of one hour or longer. They matter later, because a frozen value that happens to sit at a "loaded" level looks like a leak to any model.""")
code("""fz = frozen_runs(df); fz.to_csv(f"{RES}/frozen_runs.csv", index=False); fz""")
md("""## 5. Time-ordered split (never random)
* **Train** 1 Feb - 15 Mar 2020 (exclusive): the early period before any documented failure. Used to fit the scaler and both models.
* **Validation** 15 Mar - 17 Apr 2020: no documented failure; used only to choose the alarm thresholds.
* **Test** 17 Apr - end of data (1 Sep 2020): contains all four documented leaks. Used **once** at the end.

Why: it follows the UCI advice (first period for training, rest for testing), keeps the future out of training, and leaves all four failures for the test.""")
code("""split_tab = pd.DataFrame({
    "split": ["train", "validation", "test"], "from": [TRAIN_START, TRAIN_END, VAL_END],
    "until_exclusive": [TRAIN_END, VAL_END, df.index.max() + pd.Timedelta(INTERVAL)],
    "purpose": ["fit scaler + models (report-screened normal only)", "choose thresholds (no documented failure inside)", "final evaluation, used once (contains 4 documented air leaks)"]})
split_tab["valid_intervals"] = [int((df.split == s).sum()) for s in split_tab.split]
split_tab.to_csv(f"{RES}/split_dates.csv", index=False); display(split_tab)
fig_split(df, f"{FIG}/fig03_split.png"); show(f"{FIG}/fig03_split.png")""")

md("""## 6. Model A - simple threshold rule
For each of the six features we learn the **mean and standard deviation of the training normal period**. The score of an interval is its largest absolute z-score, `|x - mean| / std`. The interval is flagged when the score is larger than **k**. (k is chosen on the validation period.)

## 7. Model B - Isolation Forest
Isolation Forest is an unsupervised method that randomly cuts the data; unusual points get isolated after very few cuts. We scale the features *inside* a pipeline, fit on the training normal intervals only, and use 200 trees with `random_state=42`. The score is higher for more unusual intervals.""")
code("""A, B, n_train = fit_models(df)                       # both fitted on TRAINING NORMAL data only
df["score_A"], df["score_B"] = A.score(df[FEATURES]), B.score(df[FEATURES])
val = df[df.split == "validation"]; test = df[df.split == "test"]
print("Training intervals used:", n_train)
print("Training mean of each feature:\\n", pd.Series(A.mu_, index=FEATURES).round(3))""")

md("""## 8. From flags to alarms (the same rule for both models)
1. A single flagged interval could be noise. We need **N = 3 consecutive** flagged 5-minute intervals (15 minutes), with no gap between them.
2. The alarm is raised at the *end* of the third interval (only past data are used).
3. Alarms less than 60 minutes apart are merged into one alarm *episode*.

**Counting rules.** A documented leak is **detected** if an alarm episode is active at some moment inside its report window. It is **detected with lead** if an alarm episode starts up to 24 h before the window (or inside it). A **false alarm** is an episode that starts outside every failure window and outside the screened buffers. False alarms per day are divided by the test calendar days (and, as a second number, by days with normal data).""")
code("""demo = pd.Series([False, True, True, True, False, True, True, False, True, True, True, True],
                 index=pd.date_range("2020-01-01", periods=12, freq="5min"))
print("Demo: 12 intervals, flagged =", demo.astype(int).tolist())
flags_to_alarms(demo)""")

md("""## 9. Choose thresholds on the validation period only
The validation period has no documented failure, so we cannot choose the threshold by maximising detection. Instead we use an *operating budget*: the **smallest threshold that gives at most 0.2 false alarms per day (1 per 5 days)** on validation. The same budget is used for both models. (This 0.2 is our assumption; section 14 shows what happens for other choices.)""")
code("""gridA, gridB = make_grids(val)
thrA, valA = tune_threshold(val, val.score_A.values, gridA)
thrB, valB = tune_threshold(val, val.score_B.values, gridB)
print(f"Model A: k = {thrA:.2f}  -> validation false alarms {valA['n_false']} ({valA['fa_per_monitored_day']:.3f} per day)")
print(f"Model B: score threshold = {thrB:.4f} -> validation false alarms {valB['n_false']} ({valB['fa_per_monitored_day']:.3f} per day)")
print("\\nFROZEN. From now on nothing is tuned.")""")

md("## 10. Evaluate on the untouched test period - once\nAll choices are frozen. Secondary numbers (interval precision/recall) count each 5-minute interval; buffers are excluded.")
code("""resA = summarise(test, test.score_A.values, thrA)
resB = summarise(test, test.score_B.values, thrB)
comp_tab, ev, al = comparison_tables(test, thrA, thrB, valA, valB, resA, resB)
comp_tab.to_csv(f"{RES}/model_comparison.csv", index=False); ev.to_csv(f"{RES}/event_detection.csv", index=False); al.to_csv(f"{RES}/alarm_episodes_test.csv", index=False)
pd.DataFrame([{"parameter": k, "value": str(v)} for k, v in [
    ("random_seed", SEED), ("interval", INTERVAL), ("min_samples_per_interval", MIN_SAMPLES), ("signals", ", ".join(SIGNALS)),
    ("features", ", ".join(FEATURES)), ("train_intervals", n_train), ("pre_buffer_h", PRE_BUFFER_H), ("post_buffer_h_or_maintenance", POST_BUFFER_H),
    ("alarm_N_consecutive", N_CONSEC), ("alarm_merge_min", MERGE_MIN), ("lead_window_h", LEAD_H), ("validation_FA_budget_per_monitored_day", VAL_FA_BUDGET),
    ("thresholdA_k", round(float(thrA), 3)), ("thresholdB_score", round(float(thrB), 4)), ("IF_trees", IF_TREES), ("IF_contamination", "auto (threshold set on validation)")]]
).to_csv(f"{RES}/parameters.csv", index=False)
display(comp_tab.T); display(ev)""")

md("## 11. Timeline figures\nFigure 4 shows the whole test period. Figure 5 zooms into each documented leak. Red = documented leak, grey = screened buffer, amber hatched = missing data. Coloured bars = alarms of Model A and Model B.")
code("""alA, alB = resA["alarms"], resB["alarms"]
fig_timeline(df, alA, alB, f"{FIG}/fig04_timeline_test.png", VAL_END, df.index.max() + pd.Timedelta(INTERVAL)); show(f"{FIG}/fig04_timeline_test.png", 1000)
fig_zooms(df, alA, alB, f"{FIG}/fig05_failure_zooms.png"); show(f"{FIG}/fig05_failure_zooms.png", 1100)""")

md("## 12. Sensitivity: how do the results change with the threshold?\nThese test numbers are shown **only** to display the trade-off. They are never used to choose a threshold.")
code("""sens = threshold_sensitivity(test, thrA, thrB); sens.to_csv(f"{RES}/sensitivity_threshold.csv", index=False)
fig_sensitivity(sens, f"{FIG}/fig06_sensitivity.png"); show(f"{FIG}/fig06_sensitivity.png", 1000)
sens""")

md("""## 13. Inspect mistakes
We look at (1) the **weakest event** (the one we would lose first if the threshold were slightly stricter), (2) the **longest false alarm** and a second false-alarm cluster, and (3) a **late detection**. These cases were picked after seeing the test results, so they are for *explanation only*.""")
code("""evs = event_strength(df, thrA, thrB); evs.to_csv(f"{RES}/event_strength.csv", index=False); display(evs)
fad = false_alarm_diagnosis(df, resA, resB); fad.to_csv(f"{RES}/false_alarm_diagnosis.csv", index=False); display(fad)
make_case_figures(df, resA, resB, thrA, thrB, FIG, RES)
for f in ["fig09_case_missed_event", "fig10_case_false_alarm", "fig11_case_late_detection", "fig12_case_false_alarm_may"]:
    show(f"{FIG}/{f}.png", 800)
pd.read_csv(f"{RES}/error_cases.csv")""")

md("""## 14. Which signals drove the flags? (interpretation)
We compare flagged and unflagged test intervals using z-scores relative to the *training* period. **Hypothesis (checked against the data, not assumed):** an air leak makes the compressor run loaded for longer, so TP2 mean, motor current and oil temperature rise and their within-interval variation (std) falls.""")
code("""drv = feature_drivers(A, test, resA, resB); drv.to_csv(f"{RES}/feature_drivers.csv", index=False)
fig_drivers(drv, f"{FIG}/fig07_drivers.png"); show(f"{FIG}/fig07_drivers.png", 1000)
fig_scores(df, thrA, thrB, f"{FIG}/fig08_scores.png"); show(f"{FIG}/fig08_scores.png", 1000)
drv""")

md("## 15. Do our assumptions matter? (cheap checks)\nWe change the alarm rule (N = 1, 3, 6; thresholds re-chosen on validation each time), the buffer length, the use of stated maintenance times, and leave out an unusual training day (12 March).")
code("""chk = assumption_checks(df, thrA, thrB); chk.to_csv(f"{RES}/assumption_checks.csv", index=False)
pd.set_option("display.width", 250); chk""")

md("""## 15b. Extra analyses used in the paper (MDPI template)
The paper template asks for (i) a single-signal baseline, (ii) mean and standard deviation over 5 random seeds, (iii) a feature ablation, (iv) an exploratory data analysis on the training data only, and (v) three extra figures. These run after the main study; thresholds are always chosen on the validation period only and the main configuration is not changed.""")
code("""mt, seed_runs = main_table_models(df); mt.to_csv(f"{RES}/paper_table_models.csv", index=False); seed_runs.to_csv(f"{RES}/isolation_forest_seeds.csv", index=False)
abl = feature_ablation(df); abl.to_csv(f"{RES}/feature_ablation.csv", index=False)
st_, co_, su_ = eda_train(df, thrA); st_.to_csv(f"{RES}/eda_train_stats.csv"); co_.to_csv(f"{RES}/eda_train_corr.csv"); su_.to_csv(f"{RES}/eda_train_summary.csv")
fig_pipeline(f"{FIG}/fig13_pipeline.png"); fig_score_timeline(df, thrA, thrB, alA, alB, f"{FIG}/fig14_score_timeline.png", VAL_END, df.index.max() + pd.Timedelta(INTERVAL))
fig_lead(ev, f"{FIG}/fig15_lead_time.png")
display(mt.T); display(seed_runs.round(3)); display(abl.round(3)); display(su_)""")

md("""## 16. Reproduce everything
1. Open this notebook in Google Colab and choose **Runtime > Run all**; upload `MetroPT3_AirCompressor_.csv` when asked.
2. Seeds are fixed (`SEED = 42`), so the numbers equal the tables in `results/`. All tables are saved in `results/` and all figures in `figures/` (download them from the Colab file panel on the left).
3. Local use: `pip install -r requirements.txt`, put the CSV in the project folder, then `python src/pipeline.py MetroPT3_AirCompressor_.csv` and `python src/make_figures.py`.

**Reminder for the discussion:** the models flag *unusual* behaviour. Detection coincided with the report start; we found no lead-time evidence, and four events cannot establish performance on a new machine.""")
code("""print("Files written to results/:", sorted(os.listdir(RES)))
print("Figures written to figures/:", sorted(os.listdir(FIG)))""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                  "colab": {"name": "MetroPT3_Project.ipynb", "provenance": []}}
nbf.write(nb, "MetroPT3_Project.ipynb")
print("notebook cells:", len(C))
