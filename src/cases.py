"""The three mistake case studies (+ one extra). Chosen AFTER looking at test results; used for explanation only."""
import pandas as pd
from config import *
from plotting import fig_case


def make_case_figures(df, resA, resB, thrA, thrB, FIG, RES):
    alA, alB = resA["alarms"], resB["alarms"]
    rows = []

    def case_stats(name, a, b):
        w = df[(df.index >= a) & (df.index < b)]
        r = {"case": name, "from": a, "to": b, "n_intervals": len(w)}
        for f in FEATURES:
            r[f"{f}_median"] = round(float(w[f].median()), 3)
        r["score_A_median"] = round(float(w.score_A.median()), 3); r["score_B_median"] = round(float(w.score_B.median()), 3)
        rows.append(r)

    # E1: weakest event for the threshold rule (failure 3). A slightly stricter k (4.0) would lose it.
    f3 = FAILURES.iloc[2]
    fig_case(df, alA, alB, f3.start - pd.Timedelta(hours=12), f3.end + pd.Timedelta(hours=12), f"{FIG}/fig09_case_missed_event.png",
             "Weakest event (#3, 5-7 Jun): scores sit just above the chosen thresholds; grey dashed line = k 4.0 (would lose this event)",
             thr=(thrA, thrB), extra_A=4.0)
    case_stats("E1 failure 3 (weakest event)", f3.start, f3.end)
    # E2: longest false alarm (both models)
    fa = resA["false_alarms"].assign(d=lambda d: d.end - d.start).sort_values("d").iloc[-1]
    fig_case(df, alA, alB, fa.start - pd.Timedelta(hours=30), fa.end + pd.Timedelta(hours=30), f"{FIG}/fig10_case_false_alarm.png",
             "Longest false alarm (22-25 Jun): frozen, perfectly constant values for 62 h (not a physical event)", thr=(thrA, thrB))
    case_stats("E2 longest false alarm", fa.start, fa.end)
    # E3: late detection (failure 1: first alarm 40 min after the report start)
    f1 = FAILURES.iloc[0]
    fig_case(df, alA, alB, f1.start - pd.Timedelta(hours=6), f1.start + pd.Timedelta(hours=8), f"{FIG}/fig11_case_late_detection.png",
             "Late detection (#1, 18 Apr): window opens on frozen idle values; leak signature starts 00:25; alarm 00:40",
             mark=f1.start, mark_label="report start", thr=(thrA, thrB))
    case_stats("E3 failure 1 first 2 h", f1.start, f1.start + pd.Timedelta(hours=2))
    # E2b: a non-frozen false-alarm cluster, 19-20 May
    fig_case(df, alA, alB, pd.Timestamp("2020-05-19 06:00"), pd.Timestamp("2020-05-21 06:00"), f"{FIG}/fig12_case_false_alarm_may.png",
             "False-alarm cluster 19-20 May: signals vary (not frozen) but look like the documented leaks", thr=(thrA, thrB))
    case_stats("E2b false alarms 19-20 May", pd.Timestamp("2020-05-19 22:35"), pd.Timestamp("2020-05-20 19:50"))
    pd.DataFrame(rows).to_csv(f"{RES}/error_cases.csv", index=False)
