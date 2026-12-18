"""Make every figure from results/state.pkl. Run after pipeline.py."""
import os, pickle
import numpy as np, pandas as pd
from config import *
from plotting import *
from cases import make_case_figures
from evaluation import STEP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures"); RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)

st = pickle.load(open(f"{RES}/state.pkl", "rb"))
df, thrA, thrB, resA, resB = st["df"], st["thrA"], st["thrB"], st["resA"], st["resB"]
alA, alB = resA["alarms"], resB["alarms"]
test_start, test_end = VAL_END, df.index.max() + STEP

fig_week(df, f"{FIG}/fig01_week.png")
fig_availability(df, f"{FIG}/fig02_availability.png")
fig_split(df, f"{FIG}/fig03_split.png")
fig_timeline(df, alA, alB, f"{FIG}/fig04_timeline_test.png", test_start, test_end)
fig_zooms(df, alA, alB, f"{FIG}/fig05_failure_zooms.png")
fig_sensitivity(pd.read_csv(f"{RES}/sensitivity_threshold.csv"), f"{FIG}/fig06_sensitivity.png")
fig_drivers(pd.read_csv(f"{RES}/feature_drivers.csv"), f"{FIG}/fig07_drivers.png")
fig_scores(df, thrA, thrB, f"{FIG}/fig08_scores.png")
make_case_figures(df, resA, resB, thrA, thrB, FIG, RES)
fig_pipeline(f"{FIG}/fig13_pipeline.png")
fig_score_timeline(df, thrA, thrB, alA, alB, f"{FIG}/fig14_score_timeline.png", test_start, test_end)
fig_lead(pd.read_csv(f"{RES}/event_detection.csv"), f"{FIG}/fig15_lead_time.png")
print("all figures done")
