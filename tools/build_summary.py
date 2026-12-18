import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from PIL import Image as PI
R = "results/"; F = "figures/"
mc = pd.read_csv(R+"model_comparison.csv"); pt = pd.read_csv(R+"paper_table_models.csv").set_index("model")
ev = pd.read_csv(R+"event_detection.csv"); sens = pd.read_csv(R+"sensitivity_threshold.csv"); chk = pd.read_csv(R+"assumption_checks.csv")
fz = pd.read_csv(R+"frozen_runs.csv"); mi = pd.read_csv(R+"missing_intervals.csv").set_index("Unnamed: 0").value
ds = pd.read_csv(R+"data_summary.csv").set_index("Unnamed: 0").value; fad = pd.read_csv(R+"false_alarm_diagnosis.csv")
sg, six, iff = pt.loc["Single-signal rule (TP2 mean)"], pt.loc["Six-feature threshold rule (Model A)"], pt.loc["Isolation Forest (Model B)"]
A, B = mc.iloc[0], mc.iloc[1]
evA = ev[ev.model.str.startswith("A")]; evB = ev[ev.model.str.startswith("B")]
dl = lambda e: ", ".join(f"{round(x*60):d}" for x in e.delay_h)
k = lambda m, t: sens[(sens.model.str.startswith(m)) & ((sens.threshold - t).abs() < 1e-9)].iloc[0]
alt = chk[chk.check.str.startswith("alternative reading")]
NAVY = colors.HexColor("#1F3864")
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=NAVY, spaceAfter=4)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=NAVY, spaceBefore=8, spaceAfter=3, keepWithNext=1)
BD = ParagraphStyle("b", fontName="Helvetica", fontSize=9.3, leading=12.6, spaceAfter=3)
SM = ParagraphStyle("s", parent=BD, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
BU = ParagraphStyle("bu", parent=BD, leftIndent=12, bulletIndent=2)
def bullets(items): return [Paragraph(t, BU, bulletText="\u2022") for t in items]
def fig(name, w_cm):
    w, h = PI.open(F+name+".png").size; return Image(F+name+".png", width=w_cm*cm, height=w_cm*cm*h/w)
doc = SimpleDocTemplate("MetroPT3_Report_Summary.pdf", pagesize=A4, leftMargin=1.8*cm, rightMargin=1.8*cm, topMargin=1.5*cm, bottomMargin=1.5*cm,
                        title="Summary: Unsupervised detection of air leaks in a metro compressor (MetroPT-3)", author="[NAME 1], [NAME 2], S. Qaadan")
S = []
S += [Paragraph("Unsupervised Detection of Air Leaks in a Metro Train Compressor", H1),
      Paragraph("Two-page summary of the report | Machine Intelligence I, German Jordanian University | MetroPT-3 dataset", SM)]
S += [Paragraph("Question", H2), Paragraph(
    "Can an unsupervised anomaly detector trained only on normal compressor operation flag the documented air-leak failures of a metro compressor, "
    "and how does it compare with simple threshold rules, in terms of detected leak events and false alarms per day? "
    "<b>The detectors flag unusual behaviour; this is not the same as predicting failures in advance.</b>", BD)]
S += [Paragraph("Data and method", H2)] + bullets([
    f"<b>Data:</b> MetroPT-3 (UCI), {int(ds['rows']):,} readings every ~10 s, February to August 2020, one metro compressor; four documented air leaks from the UCI failure information (no row labels).",
    "<b>Features:</b> pressure (TP2), motor current and oil temperature, averaged to 5-minute intervals (mean and standard deviation = 6 features). "
    f"{mi['absent_percent']} % of intervals are missing; they were dropped, never filled.",
    "<b>Time-ordered split:</b> train 1 Feb - 15 Mar (normal only); validation 15 Mar - 17 Apr (no leak; thresholds chosen for at most 0.2 false alarms per day); "
    "test 17 Apr - 1 Sep (all four leaks), evaluated once. The 24 h before and the repair period after each leak are screened.",
    "<b>Models:</b> a single-signal rule (mean TP2), a six-feature z-score rule, and an Isolation Forest (5 random seeds). "
    "<b>Same alarm rule for all:</b> 3 consecutive flagged intervals; alarms within 60 min are merged.",
    "<b>Metrics:</b> leak events detected, false alarms per day, alarm timing; interval precision and recall as secondary numbers."])
S += [Paragraph("Main result (test period, 137 days)", H2)]
rows = [["Model", "Leaks detected", "False alarms / day", "Interval precision", "Interval recall"],
        ["Single-signal rule (TP2 mean)", "4 of 4", f"{sg.fa_per_day_mean:.3f}", f"{sg.precision_mean:.3f}", f"{sg.recall_mean:.3f}"],
        ["Six-feature rule (Model A)", "4 of 4", f"{six.fa_per_day_mean:.3f}", f"{six.precision_mean:.3f}", f"{six.recall_mean:.3f}"],
        ["Isolation Forest (Model B), 5 seeds", "4 of 4 (every seed)", f"{iff.fa_per_day_mean:.3f} \u00b1 {iff.fa_per_day_std:.3f}", f"{iff.precision_mean:.3f} \u00b1 {iff.precision_std:.3f}", f"{iff.recall_mean:.3f} \u00b1 {iff.recall_std:.3f}"]]
t = Table(rows, colWidths=[5.6*cm, 3.1*cm, 3.1*cm, 2.9*cm, 2.5*cm])
t.setStyle(TableStyle([("FONT", (0,0), (-1,0), "Helvetica-Bold", 8.5), ("FONT", (0,1), (-1,-1), "Helvetica", 8.5), ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#DCE6F1")),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F2F2F2")]), ("ALIGN", (1,0), (-1,-1), "CENTER"), ("LINEABOVE", (0,0), (-1,0), 0.8, colors.black),
    ("LINEBELOW", (0,0), (-1,0), 0.8, colors.black), ("LINEBELOW", (0,-1), (-1,-1), 0.8, colors.black), ("TOPPADDING", (0,0), (-1,-1), 3), ("BOTTOMPADDING", (0,0), (-1,-1), 3)]))
S += [t, Spacer(1, 3), Paragraph(
    f"False alarms: {six.false_alarms_mean:.0f} (six-feature rule), {sg.false_alarms_mean:.0f} (single-signal rule), {iff.false_alarms_mean:.1f} \u00b1 {iff.false_alarms_std:.1f} (Isolation Forest), "
    f"roughly one every {137.2/six.false_alarms_mean:.1f} to {137.2/sg.false_alarms_mean:.1f} days (per day of monitored normal data, {A.monitored_normal_days:.1f} days: {A.FA_per_monitored_day:.3f}, {sg.false_alarms_mean/A.monitored_normal_days:.3f} and {iff.false_alarms_mean/A.monitored_normal_days:.3f}; validation: {A.val_FA_per_monitored_day:.3f}, budget 0.2). Thresholds: k = {six.threshold_mean:.1f} (six-feature rule), {sg.threshold_mean:.2f} (single-signal rule), score {B.threshold:.4f} (Isolation Forest, seed 42).", SM)]
S += [fig("fig14_score_timeline", 15.2), Paragraph("Anomaly scores over the test period. Red = documented air leak, grey = screened zone, amber = missing data; bars = alarms of Model A and Model B.", SM)]
S += [Paragraph("What we learned", H2)] + bullets([
    "<b>The simplest rule is as good as the learned model.</b> With four events and false alarm counts that differ by only a few, the detectors cannot be ranked. The leaks appear as a steady plateau: TP2, motor current and oil temperature stay high with little cycling, i.e. the compressor runs loaded almost without a break.",
    f"<b>Detection is real but fragile.</b> The weakest leak (#3) is only slightly above the threshold: k = 4.0 loses one leak ({int(k('A',4.0).events_inside_window)} of 4 found) and k = 5 loses three ({int(k('A',5.0).events_inside_window)} of 4). A single flagged interval as alarm (N = 1) finds only 1 (A) and 0 (B) of 4 leaks.",
    f"<b>No advance warning was found.</b> The first alarm comes at the report start (Model A: {dl(evA)} min; Model B: {dl(evB)} min for leaks 1 to 4; negative = before). Only leak 4 hints at a slow rise earlier, which is one event, not evidence.",
    f"<b>A 62-hour false alarm was a frozen logger.</b> All three signals were exactly constant (zero spread). {len(fz)} such runs of at least one hour ({fz.hours.sum():.1f} h) exist, all in the test period; a frozen-signal check would separate them from compressor faults.",
    "<b>A 21-hour false alarm (19-20 May) looks exactly like a documented leak,</b> so the failure reports may be incomplete."])
S += [Paragraph("Limits and bottom line", H2)] + bullets([
    "Only four events from one machine: very large uncertainty; 4 of 4 does not give a reliable detection rate for another machine.",
    f"The maintenance note on the UCI page (\"30Apr at 12:00\") is ambiguous. Read as a typo on leak 2 (main result), false alarms are {int(A.false_alarms_test)} (A) and {int(B.false_alarms_test)} (B); if it belongs to leak 1 they are {int(alt[alt.model.str.startswith('A')].false_alarms.iloc[0])} and {int(alt[alt.model.str.startswith('B')].false_alarms.iloc[0])}. All leaks are detected either way.",
    "Thresholds follow a false alarm budget (our assumption, 0.2 per day) because validation contains no leak. Six weeks of training do not cover seasonal drift.",
    "<b>Bottom line:</b> trained only on early normal data, simple detectors flagged all four documented leaks at about 0.1 false alarms per day, at the time of the report and not before. Before practical use the study needs many more failures, maintenance records for the unexplained episodes, frozen-data checks and an operator cost model."])
S += [Spacer(1, 4), Paragraph("Full details, tables, error analysis, references and the reproducibility checklist are in MetroPT3_Report.docx (MDPI template). Code: MetroPT3_Project.ipynb and src/.", SM)]
doc.build(S)
