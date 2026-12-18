"""All plots (PNG, 200 dpi, labelled axes with units, titles, legends)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from config import *
from labeling import screened_windows

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "figure.dpi": 100, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25})
COL = {"TP2": "#222222", "Motor_current": "#009E73", "Oil_temperature": "#CC6677", "A": "#D55E00", "B": "#0072B2"}
LABEL = {"TP2": "TP2 pressure, 5-min mean (bar)", "Motor_current": "Motor current, 5-min mean (A)",
         "Oil_temperature": "Oil temperature, 5-min mean (°C)"}
STEP = pd.Timedelta(INTERVAL)


def full_series(df, col, start, end):
    """Series on the complete 5-min grid, NaN where data are missing (so lines break at gaps)."""
    grid = pd.date_range(pd.Timestamp(start).floor(INTERVAL), pd.Timestamp(end), freq=INTERVAL)
    return df[col].reindex(grid)


def shade(ax, start, end, windows=True, buffers=True):
    for _, w in screened_windows().iterrows():
        if buffers:
            ax.axvspan(w.lead_start, w.start, color="grey", alpha=0.18, lw=0)
            ax.axvspan(w.end, w.screened_end, color="grey", alpha=0.18, lw=0)
        if windows:
            ax.axvspan(w.start, w.end, color="#E41A1C", alpha=0.25, lw=0)


def shade_gaps(ax, df, start, end):
    s = full_series(df, "TP2_mean", start, end)
    miss = s.isna()
    if not miss.any():
        return
    grp = (miss != miss.shift()).cumsum()
    for _, g in miss.groupby(grp):
        if g.iloc[0] and len(g) >= 12:   # only gaps >= 1 h are painted
            ax.axvspan(g.index[0], g.index[-1] + STEP, facecolor="#FFE0A3", edgecolor="#E0A030", alpha=0.7, lw=0, hatch="//")


def alarm_rows(ax, alarms_A, alarms_B, start, end):
    for y, al, c, nm in [(1, alarms_A, COL["A"], "A: threshold rule"), (0, alarms_B, COL["B"], "B: Isolation Forest")]:
        for _, a in al.iterrows():
            if a.end >= pd.Timestamp(start) and a.start <= pd.Timestamp(end):
                ax.plot([a.start, max(a.end, a.start + pd.Timedelta(minutes=25))], [y, y], color=c, lw=7, solid_capstyle="butt")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["B", "A"]); ax.set_ylim(-0.7, 1.7); ax.grid(False)
    ax.set_ylabel("alarm")


def fig_week(df, path, start="2020-03-16", end="2020-03-23"):
    fig, axs = plt.subplots(3, 1, figsize=(9, 6.2), sharex=True)
    for ax, s in zip(axs, SIGNALS):
        ax.plot(full_series(df, f"{s}_mean", start, end), color=COL[s], lw=0.8)
        shade_gaps(ax, df, start, end)
        ax.set_ylabel(LABEL[s].replace(", 5-min mean", "\n5-min mean"))
    axs[0].set_title("One representative week (16-22 March 2020): compressor cycles between loaded and unloaded; amber hatched = missing data (>= 1 h)")
    axs[0].title.set_fontsize(8.5)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b")); axs[-1].set_xlabel("Date (2020)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_availability(df_all_intervals, path):
    """Valid 5-min intervals per day (max 288) with failures and split boundaries."""
    d = df_all_intervals.index.normalize().value_counts().sort_index()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq="D"), fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar(d.index, d.values, width=1.0, color="#4C72B0")
    shade(ax, d.index.min(), d.index.max(), buffers=False)
    for x, t in [(TRAIN_END, "train | validation"), (VAL_END, "validation | test")]:
        ax.axvline(x, color="k", ls="--", lw=1); ax.text(x, 296, " " + t, fontsize=7, va="bottom")
    ax.set_ylim(0, 320); ax.set_ylabel("valid 5-min intervals per day\n(288 = complete day)"); ax.set_xlabel("Date (2020)")
    ax.set_title("Data availability per day; red = documented air-leak windows")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b")); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_split(df, path):
    fig, ax = plt.subplots(figsize=(9, 2.6))
    t_end = df.index.max() + STEP
    for (a, b, c, n) in [(TRAIN_START, TRAIN_END, "#55A868", "train (normal only)"), (TRAIN_END, VAL_END, "#C4AD3B", "validation (tuning)"), (VAL_END, t_end, "#8172B2", "test (used once)")]:
        ax.barh(1, (b - a).days + 0.0, left=a, height=0.5, color=c, alpha=0.8)
        ax.text(a + (b - a) / 2, 1, n, ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    sw = screened_windows()
    for _, w in sw.iterrows():
        ax.barh(0.4, (w.screened_end - w.lead_start).total_seconds() / 86400, left=w.lead_start, height=0.25, color="grey", alpha=0.5)
        ax.barh(0.4, (w.end - w.start).total_seconds() / 86400 + 0.2, left=w.start, height=0.25, color="#E41A1C")
        ax.text(w.start, 0.12, f"#{w.failure_id}", ha="center", fontsize=8)
    ax.set_yticks([0.4, 1]); ax.set_yticklabels(["failures (red)\n+ buffers (grey)", "split"]); ax.set_ylim(-0.1, 1.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); ax.set_xlabel("Date (2020)"); ax.grid(False)
    ax.set_title("Time-ordered split and screened buffers"); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_timeline(df, alA, alB, path, start, end):
    fig, axs = plt.subplots(4, 1, figsize=(10, 7.6), sharex=True, gridspec_kw={"height_ratios": [3, 3, 3, 1.3]})
    for ax, s in zip(axs[:3], SIGNALS):
        ax.plot(full_series(df, f"{s}_mean", start, end), color=COL[s], lw=0.5)
        shade(ax, start, end); shade_gaps(ax, df, start, end)
        ax.set_ylabel(LABEL[s].replace(", 5-min mean", "\n5-min mean"))
    alarm_rows(axs[3], alA, alB, start, end)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color="#E41A1C", alpha=0.35, label="documented air-leak window"), Patch(color="grey", alpha=0.3, label="screened buffer"),
                           Patch(facecolor="#FFE0A3", edgecolor="#E0A030", label="missing data (>=1 h)")], loc="upper left", ncol=3)
    axs[0].set_title("Test period: signals, documented air leaks and alarms (A = threshold rule, B = Isolation Forest)")
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); axs[-1].set_xlabel("Date (2020)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_zooms(df, alA, alB, path, pad_h=36):
    fig, axs = plt.subplots(4, 4, figsize=(12, 8.5), gridspec_kw={"height_ratios": [3, 3, 3, 1.1]})
    for j, (_, f) in enumerate(FAILURES.iterrows()):
        a, b = f.start - pd.Timedelta(hours=pad_h), f.end + pd.Timedelta(hours=pad_h)
        for i, s in enumerate(SIGNALS):
            ax = axs[i, j]
            ax.plot(full_series(df, f"{s}_mean", a, b), color=COL[s], lw=0.7)
            ax.axvspan(f.start, f.end, color="#E41A1C", alpha=0.25, lw=0)
            shade_gaps(ax, df, a, b)
            ax.set_xlim(a, b); ax.set_xticklabels([])
            if j == 0: ax.set_ylabel(LABEL[s].replace(", 5-min mean", "\n5-min mean"), fontsize=8)
            if i == 0: ax.set_title(f"Failure #{int(f.failure_id)}  ({f.start:%d %b %H:%M})", fontsize=9)
        ax = axs[3, j]; alarm_rows(ax, alA, alB, a, b); ax.axvspan(f.start, f.end, color="#E41A1C", alpha=0.25, lw=0)
        ax.set_xlim(a, b); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M")); ax.tick_params(axis="x", labelsize=7)
        if j > 0: ax.set_ylabel("")
    fig.suptitle("Close-up of each documented air leak (red) with alarms of A and B, +/- 36 h", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_sensitivity(sens, path):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, xl in zip(axs, ["A", "B"], ["k  (flag if largest |z| > k)", "Isolation Forest anomaly score threshold"]):
        s = sens[sens.model.str.startswith(key)].sort_values("threshold")
        ax.plot(s.threshold, s.events_inside_window, "o-", color=COL[key], label="events detected (of 4)")
        ax.set_ylim(-0.2, 4.4); ax.set_xlabel(xl); ax.set_ylabel("documented leaks detected (of 4)")
        ax2 = ax.twinx(); ax2.plot(s.threshold, s.FA_per_calendar_day, "s--", color="grey", ms=3, label="false alarms per day"); ax2.set_ylabel("false alarms per calendar test day"); ax2.grid(False)
        sel = s[s.selected_on_validation]
        ax.axvline(sel.threshold.iloc[0], color="k", ls=":", lw=1)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        if key == "A": ax.set_xlim(1.8, 7)
        ax.set_title({"A": "Model A: threshold rule", "B": "Model B: Isolation Forest"}[key] + " (dotted = value chosen on validation)")
    fig.suptitle("Sensitivity to the threshold (test numbers shown only to display the trade-off, never used to choose)", fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_drivers(drv, path):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key in zip(axs, ["A", "B"]):
        d = drv[drv.model.str.startswith(key)].reset_index(drop=True)
        y = np.arange(len(d))
        ax.barh(y + 0.2, d.median_z_flagged, height=0.38, color=COL[key], label="flagged intervals")
        ax.barh(y - 0.2, d.median_z_unflagged, height=0.38, color="#AAAAAA", label="unflagged intervals")
        ax.set_yticks(y); ax.set_yticklabels(d.feature); ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("median z-score (units of training standard deviation)"); ax.legend(loc="lower right")
        ax.set_title({"A": "Model A", "B": "Model B"}[key])
    fig.suptitle("Which features separate flagged from unflagged test intervals", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_scores(df, thrA, thrB, path):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    te = df[df.split == "test"]
    for ax, col, thr, key, xl in zip(axs, ["score_A", "score_B"], [thrA, thrB], ["A", "B"], ["largest |z| (Model A score)", "anomaly score (Model B)"]):
        tr = df[(df.split == "train")][col]
        bins = np.linspace(min(df[col].min(), 0), np.percentile(df[col], 99.9) * 1.05, 60)
        ax.hist(tr, bins=bins, alpha=0.5, color="#55A868", density=True, label="train (normal)")
        ax.hist(te[te.zone == "normal"][col], bins=bins, alpha=0.5, color="#8172B2", density=True, label="test, normal zone")
        ax.hist(te[te.zone == "failure"][col], bins=bins, alpha=0.6, color="#E41A1C", density=True, label="test, documented air leak")
        ax.axvline(thr, color="k", ls="--", lw=1, label="chosen threshold"); ax.set_yscale("log")
        ax.set_xlabel(xl); ax.set_ylabel("density (log)"); ax.legend(fontsize=7); ax.set_title({"A": "Model A", "B": "Model B"}[key])
    fig.suptitle("Score distributions (labels used for display only)", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_case(df, alA, alB, start, end, path, title, mark=None, mark_label=None, score_col=("score_A", "score_B"), thr=(None, None), extra_A=None):
    fig, axs = plt.subplots(5, 1, figsize=(9, 7.6), sharex=True, gridspec_kw={"height_ratios": [3, 3, 3, 2.4, 1.1]})
    for ax, s in zip(axs[:3], SIGNALS):
        ax.plot(full_series(df, f"{s}_mean", start, end), color=COL[s], lw=0.9)
        shade(ax, start, end, buffers=True); shade_gaps(ax, df, start, end)
        ax.set_ylabel(LABEL[s].replace(", 5-min mean", "\n5-min mean"))
    ax = axs[3]
    for c, k, t in zip(["A", "B"], score_col, thr):
        sc = full_series(df, k, start, end)
        if c == "A":
            ax.plot(sc, color=COL["A"], lw=0.8, label="A: largest |z|")
            ax.axhline(t, color=COL["A"], ls=":", lw=1)
            if extra_A is not None:
                ax.axhline(extra_A, color="grey", ls="--", lw=1)
        else:
            ax2 = ax.twinx(); ax2.plot(sc, color=COL["B"], lw=0.8, label="B: anomaly score"); ax2.axhline(t, color=COL["B"], ls=":", lw=1)
            ax2.set_ylabel("B score", color=COL["B"]); ax2.grid(False)
    ax.set_ylabel("A score (|z|)", color=COL["A"]); shade(ax, start, end)
    alarm_rows(axs[4], alA, alB, start, end)
    if mark is not None:
        for a in axs: a.axvline(mark, color="k", ls="--", lw=1)
        axs[0].text(mark, axs[0].get_ylim()[1], " " + mark_label, fontsize=7, va="top")
    axs[0].set_title(title, fontsize=9)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M")); axs[-1].set_xlim(pd.Timestamp(start), pd.Timestamp(end))
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_pipeline(path):
    from matplotlib.patches import FancyBboxPatch
    boxes = [("1  Raw data", "MetroPT-3 CSV\n1.52 M rows, ~10 s\n(failure reports kept apart)"),
             ("2  Preparation", "3 signals -> 5-min mean and std\n6 features; missing and partial\nintervals dropped, never filled"),
             ("3  Labels and split", "Intervals: normal / failure /\nscreened buffer (evaluation only)\nTrain | validation | test (time order)"),
             ("4  Fit (train normal only)", "Single-signal rule (TP2 mean)\nSix-feature z-rule (A)\nIsolation Forest (B), 5 seeds"),
             ("5  Choose thresholds", "Validation only:\nsmallest threshold with\n<= 0.2 false alarms / day"),
             ("6  Alarm logic", "3 consecutive flagged intervals\nmerge alarms < 60 min apart\n(same for all models)"),
             ("7  Evaluate once (test)", "Detected leak events\nfalse alarms per day, lead time\nsensitivity and error analysis")]
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2)
    pos = [(0.1, 2.35), (2.6, 2.35), (5.1, 2.35), (7.6, 2.35), (0.1, 0.35), (2.6, 0.35), (5.1, 0.35)]
    for i, ((t, d), (x, y)) in enumerate(zip(boxes, pos)):
        col = "#DCE6F1" if i < 6 else "#1F3864"
        ax.add_patch(FancyBboxPatch((x, y), 2.3, 1.55, boxstyle="round,pad=0.03", fc=col, ec="#7F8FA9", lw=1))
        tc = "white" if i == 6 else "#1F3864"
        ax.text(x + 1.15, y + 1.3, t, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
        ax.text(x + 1.15, y + 0.62, d, ha="center", va="center", fontsize=7.2, color="white" if i == 6 else "#222222")
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        ax.annotate("", xy=(pos[b][0], pos[b][1] + 0.78), xytext=(pos[a][0] + 2.3, pos[a][1] + 0.78), arrowprops=dict(arrowstyle="->", color="#555555"))
    xm, ym = pos[3][0] + 1.15, 2.13
    ax.plot([xm, xm], [pos[3][1], ym], color="#555555", lw=1); ax.plot([xm, pos[4][0] + 1.15], [ym, ym], color="#555555", lw=1)
    ax.annotate("", xy=(pos[4][0] + 1.15, pos[4][1] + 1.58), xytext=(pos[4][0] + 1.15, ym), arrowprops=dict(arrowstyle="->", color="#555555"))
    for a, b in [(4, 5), (5, 6)]:
        ax.annotate("", xy=(pos[b][0], pos[b][1] + 0.78), xytext=(pos[a][0] + 2.3, pos[a][1] + 0.78), arrowprops=dict(arrowstyle="->", color="#555555"))
    ax.text(9.95, 0.15, "Failure labels are never model inputs.\nTest period is used once.", ha="right", va="bottom", fontsize=7.5, style="italic", color="#7A1F1F")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_score_timeline(df, thrA, thrB, alA, alB, path, start, end):
    fig, axs = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.3]})
    for ax, col, thr, c, lab in [(axs[0], "score_A", thrA, COL["A"], "Model A score (largest |z|)"), (axs[1], "score_B", thrB, COL["B"], "Model B score (Isolation Forest)")]:
        ax.plot(full_series(df, col, start, end), color=c, lw=0.4)
        shade(ax, start, end); shade_gaps(ax, df, start, end)
        ax.axhline(thr, color="k", ls="--", lw=1, label=f"threshold = {thr:.2f}" if col == "score_A" else f"threshold = {thr:.3f}")
        ax.set_ylabel(lab); ax.legend(loc="upper right")
    alarm_rows(axs[2], alA, alB, start, end)
    axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); axs[2].set_xlabel("Date (2020)")
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color="#E41A1C", alpha=0.35, label="documented air leak"), Patch(color="grey", alpha=0.3, label="screened buffer"),
                           axs[0].get_lines()[-1]], loc="upper right", ncol=3)
    axs[0].set_title("Anomaly scores over the test period with report windows shaded")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_lead(ev, path):
    a = ev[ev.model.str.startswith("A")].reset_index(drop=True); b = ev[ev.model.str.startswith("B")].reset_index(drop=True)
    x = np.arange(len(a)); w = 0.36
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(x - w / 2, a.delay_h * 60, w, color=COL["A"], label="A: threshold rule")
    ax.bar(x + w / 2, b.delay_h * 60, w, color=COL["B"], label="B: Isolation Forest")
    ax.axhline(0, color="k", lw=1); ax.set_xticks(x); ax.set_xticklabels([f"Leak #{i}" for i in a.failure_id])
    ax.set_ylabel("first alarm minus report start (min)\nnegative = alarm before report start")
    ax.set_title("Alarm timing relative to the reported start of each leak")
    for xi, v in zip(np.r_[x - w / 2, x + w / 2], np.r_[a.delay_h * 60, b.delay_h * 60]):
        ax.text(xi, v + (1.5 if v >= 0 else -4), f"{v:.0f}", ha="center", fontsize=8)
    ax.legend(); fig.tight_layout(); fig.savefig(path); plt.close(fig)
