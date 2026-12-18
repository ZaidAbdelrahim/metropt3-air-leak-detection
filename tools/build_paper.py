import re, os, shutil, zipfile, json, platform
import pandas as pd, numpy as np
from xml.sax.saxutils import escape
from PIL import Image

R = "/home/claude/proj/results/"; F = "/home/claude/proj/figures/"
TEMPLATE = "/mnt/user-data/uploads/10_MetroPT3_MDPI_Paper_Template.docx"
OUT = "/home/claude/proj/MetroPT3_Report.docx"
rd = lambda n: pd.read_csv(R + n + ".csv")
mc = rd("model_comparison"); A = mc.iloc[0]; B = mc.iloc[1]
pt = rd("paper_table_models"); seeds = rd("isolation_forest_seeds")
ev = rd("event_detection"); sens = rd("sensitivity_threshold"); chk = rd("assumption_checks"); abl = rd("feature_ablation")
drv = rd("feature_drivers"); strn = rd("event_strength"); fad = rd("false_alarm_diagnosis"); fz = rd("frozen_runs")
eda_s = rd("eda_train_stats"); eda_c = rd("eda_train_corr"); eda_u = rd("eda_train_summary").set_index("Unnamed: 0").value
ds = rd("data_summary").set_index("Unnamed: 0").value; mi = rd("missing_intervals").set_index("Unnamed: 0").value
par = rd("parameters").set_index("parameter").value; lab = rd("label_counts").set_index("split"); spl = rd("split_dates")
cases = rd("error_cases").set_index("case"); fw = rd("failure_windows_and_buffers")
f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"; n0 = lambda x: f"{int(round(float(x))):,}"
MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
def dt(s, t=True):
    x = pd.Timestamp(s); return f"{x.day} {MON[x.month-1]}" + (f" {x:%H:%M}" if t else "")
FONT = '<w:rFonts w:ascii="Palatino Linotype" w:cs="Palatino Linotype" w:eastAsia="Palatino Linotype" w:hAnsi="Palatino Linotype"/>'
BLUE = "1F4E79"

# ------------------------------------------------------------------ citations (numbered by first appearance)
REFS = {
 "carvalho": "Carvalho, T.P.; Soares, F.A.A.M.; Vita, R.; Francisco, R.d.P.; Basto, J.P.; Alcalá, S.G.S. A Systematic Literature Review of Machine Learning Methods Applied to Predictive Maintenance. Comput. Ind. Eng. **2019**, //137//, 106024. https://doi.org/10.1016/j.cie.2019.106024.",
 "garcia": "García-Méndez, S.; de Arriba-Pérez, F.; Leal, F.; Veloso, B.; Malheiro, B.; Burguillo-Rial, J.C. An Explainable Machine Learning Framework for Railway Predictive Maintenance Using Data Streams from the Metro Operator of Portugal. Sci. Rep. **2025**. https://doi.org/10.1038/s41598-025-08084-1 (accepted manuscript read as arXiv:2508.05388).",
 "jakobs": "Jakobs, M.; Veloso, B.; Gama, J. Interpretable Rules for Online Failure Prediction: A Case Study on the Metro do Porto Dataset. arXiv **2025**, arXiv:2502.07394.",
 "uci": "Davari, N.; Veloso, B.; Ribeiro, R.P.; Gama, J. MetroPT-3 Dataset. UCI Machine Learning Repository **2021** (donated 21 March 2023). https://doi.org/10.24432/C5VW3R (accessed on 11 December 2026).",
 "veloso": "Veloso, B.; Ribeiro, R.P.; Gama, J.; Pereira, P.M. The MetroPT Dataset for Predictive Maintenance. Sci. Data **2022**, //9//, 764. https://doi.org/10.1038/s41597-022-01877-3.",
 "davari21": "Davari, N.; Veloso, B.; Ribeiro, R.P.; Pereira, P.M.; Gama, J. Predictive Maintenance Based on Anomaly Detection Using Deep Learning for Air Production Unit in the Railway Industry. In Proceedings of the 2021 IEEE 8th International Conference on Data Science and Advanced Analytics (DSAA), **2021**; pp. 1–10. https://doi.org/10.1109/DSAA53316.2021.9564181.",
 "davari24": "Davari, N.; Veloso, B.; Ribeiro, R.P.; Gama, J. Detecting and Explaining Anomalies in the Air Production Unit of a Train. In Proceedings of the 39th ACM/SIGAPP Symposium on Applied Computing (SAC '24), **2024**; pp. 358–364. https://doi.org/10.1145/3605098.3635906.",
 "mimouni": "Mimouni, A. MetroPT Anomaly Benchmark: Detecting Air Leaks on a Metro Train Compressor. Software repository, not peer reviewed. https://github.com/mimouniahmed/metro-anomaly-benchmark (accessed on 11 December 2026).",
 "kaufman": "Kaufman, S.; Rosset, S.; Perlich, C.; Stitelman, O. Leakage in Data Mining: Formulation, Detection, and Avoidance. ACM Trans. Knowl. Discov. Data **2012**, //6//, 15.",
 "liu": "Liu, F.T.; Ting, K.M.; Zhou, Z.-H. Isolation Forest. In Proceedings of the 2008 Eighth IEEE International Conference on Data Mining, **2008**; pp. 413–422. https://doi.org/10.1109/ICDM.2008.17.",
 "pedregosa": "Pedregosa, F.; Varoquaux, G.; Gramfort, A.; Michel, V.; Thirion, B.; Grisel, O.; et al. Scikit-learn: Machine Learning in Python. J. Mach. Learn. Res. **2011**, //12//, 2825–2830.",
}
order = []
def cite(m):
    keys = m.group(1).split(",")
    nums = []
    for k in keys:
        k = k.strip()
        if k not in order: order.append(k)
        nums.append(order.index(k) + 1)
    nums.sort()
    # compress ranges
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(str(nums[i]) if i == j else (f"{nums[i]},{nums[j]}" if j == i + 1 else f"{nums[i]}–{nums[j]}")); i = j + 1
    return "[" + ",".join(out) + "]"

# ------------------------------------------------------------------ XML helpers
def rpr(sz=20, b=False, i=False, sup=False, sub=False, color=None):
    return ("<w:rPr>" + FONT + ("<w:b/><w:bCs/>" if b else "") + ("<w:i/><w:iCs/>" if i else "") + (f'<w:color w:val="{color}"/>' if color else "")
            + f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>' + ('<w:vertAlign w:val="superscript"/>' if sup else '') + ('<w:vertAlign w:val="subscript"/>' if sub else '') + "</w:rPr>")
def run(t, **k): return f'<w:r>{rpr(**k)}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>'
def parse(text, sz=20, color=None, base_i=False, base_b=False):
    text = re.sub(r"\[@([a-z0-9,\s]+)\]", cite, text)
    toks = re.split(r"(\*\*.+?\*\*|//.+?//|\^.+?\^|~.+?~|\{\{.+?\}\})", text)
    out = ""
    for t in toks:
        if not t: continue
        if t.startswith("**"): out += run(t[2:-2], sz=sz, b=True, i=base_i, color=color)
        elif t.startswith("//"): out += run(t[2:-2], sz=sz, i=True, b=base_b, color=color)
        elif t.startswith("^"): out += run(t[1:-1], sz=sz, sup=True, b=base_b, i=base_i, color=color)
        elif t.startswith("~"): out += run(t[1:-1], sz=sz, sub=True, b=base_b, i=base_i, color=color)
        elif t.startswith("{{"): out += run(t[2:-2], sz=sz, i=True, color=BLUE)   # guidance-style note (blue italic, as in the template)
        else: out += run(t, sz=sz, b=base_b, i=base_i, color=color)
    return out
body = []
def P(text, jc="both", after=60, before=0, first=0, sz=20, keep=False, line=260):
    body.append(f'<w:p><w:pPr>{"<w:keepNext/>" if keep else ""}<w:spacing w:after="{after}" w:before="{before}" w:line="{line}"/><w:ind w:left="0" w:firstLine="{first}"/><w:jc w:val="{jc}"/></w:pPr>{parse(text, sz=sz)}</w:p>')
def H1(t): body.append(f'<w:p><w:pPr><w:keepNext/><w:spacing w:after="60" w:before="240"/></w:pPr>{run(t, b=True)}</w:p>')
def H2(t): body.append(f'<w:p><w:pPr><w:keepNext/><w:spacing w:after="60" w:before="120"/></w:pPr>{run(t, i=True)}</w:p>')
def BUL(t): body.append(f'<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr><w:spacing w:after="40" w:line="260"/><w:jc w:val="both"/></w:pPr>{parse(t)}</w:p>')
def REF(t): body.append(f'<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="3"/></w:numPr><w:spacing w:after="40"/><w:jc w:val="left"/></w:pPr>{run(t, sz=18)}</w:p>')
def CAP(label, t, keep=False, after=160):
    body.append(f'<w:p><w:pPr>{"<w:keepNext/>" if keep else ""}<w:spacing w:after="{after}" w:before="{120 if keep else 0}" w:line="260"/><w:ind w:left="0" w:firstLine="0"/><w:jc w:val="both"/></w:pPr>{run(label + " ", sz=18, b=True)}{parse(t, sz=18)}</w:p>')
def EQ(parts, num):
    body.append(f'<w:p><w:pPr><w:tabs><w:tab w:val="center" w:pos="4819"/><w:tab w:val="right" w:pos="9638"/></w:tabs><w:spacing w:after="80" w:before="40" w:line="260"/></w:pPr><w:r>{rpr()}<w:tab/></w:r>{parse(parts)}<w:r>{rpr()}<w:tab/><w:t>({num})</w:t></w:r></w:p>')
media = []
def FIG(name, width_in, label, cap):
    w, h = Image.open(F + name + ".png").size
    idx = len(media) + 1; media.append(name)
    cx = int(width_in * 914400); cy = int(cx * h / w)
    body.append(f'<w:p><w:pPr><w:keepNext/><w:spacing w:after="40" w:before="80"/><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{100+idx}" name="Picture {idx}" descr="{escape(label)}. {escape(cap)[:180]}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{idx}" name="{name}.png"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="rIdImg{idx}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
    CAP(label, cap)
def TABLE(headers, rows, widths, aligns=None, sz=18):
    total = sum(widths); aligns = aligns or ["left"] + ["center"] * (len(headers) - 1)
    mar = '<w:tcMar><w:top w:type="dxa" w:w="50"/><w:left w:type="dxa" w:w="80"/><w:bottom w:type="dxa" w:w="50"/><w:right w:type="dxa" w:w="80"/></w:tcMar>'
    none = '<w:left w:val="none" w:color="FFFFFF" w:sz="0"/><w:right w:val="none" w:color="FFFFFF" w:sz="0"/>'
    def cell(t, w, al, kind, shade):
        if kind == "head": bd = f'<w:tcBorders><w:top w:val="single" w:color="000000" w:sz="6"/>{none[:none.index("<w:right")]}<w:bottom w:val="single" w:color="000000" w:sz="6"/><w:right w:val="none" w:color="FFFFFF" w:sz="0"/></w:tcBorders>'
        elif kind == "last": bd = f'<w:tcBorders><w:top w:val="none" w:color="FFFFFF" w:sz="0"/>{none[:none.index("<w:right")]}<w:bottom w:val="single" w:color="000000" w:sz="6"/><w:right w:val="none" w:color="FFFFFF" w:sz="0"/></w:tcBorders>'
        else: bd = f'<w:tcBorders><w:top w:val="none" w:color="FFFFFF" w:sz="0"/>{none[:none.index("<w:right")]}<w:bottom w:val="none" w:color="FFFFFF" w:sz="0"/><w:right w:val="none" w:color="FFFFFF" w:sz="0"/></w:tcBorders>'
        shd = '<w:shd w:fill="F2F2F2" w:color="auto" w:val="clear"/>' if shade else ""
        txt = parse(str(t), sz=sz, base_b=(kind == "head"))
        return f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{w}"/>{bd}{shd}{mar}<w:vAlign w:val="center"/></w:tcPr><w:p><w:pPr><w:spacing w:after="0" w:line="240"/><w:jc w:val="{al}"/></w:pPr>{txt}</w:p></w:tc>'
    x = f'<w:tbl><w:tblPr><w:tblW w:type="dxa" w:w="{total}"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>' + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>'
    x += '<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>' + "".join(cell(h, w, "left" if i == 0 else "center", "head", False) for i, (h, w) in enumerate(zip(headers, widths))) + '</w:tr>'
    for r_i, r in enumerate(rows):
        kind = "last" if r_i == len(rows) - 1 else "mid"
        x += '<w:tr><w:trPr><w:cantSplit/></w:trPr>' + "".join(cell(t, w, aligns[i], kind, r_i % 2 == 0) for i, (t, w) in enumerate(zip(r, widths))) + '</w:tr>'
    body.append(x + '</w:tbl>')
    body.append('<w:p><w:pPr><w:spacing w:after="0" w:line="120"/></w:pPr></w:p>')

# ------------------------------------------------------------------ numbers
nEv = int(A.events_total); testdays = A.test_calendar_days
ptm = pt.set_index("model")
sig = ptm.loc["Single-signal rule (TP2 mean)"]; six = ptm.loc["Six-feature threshold rule (Model A)"]; iff = ptm.loc["Isolation Forest (Model B)"]
frozen_fa = fad[fad.share_frozen_intervals > 0.5]; fzA = frozen_fa[frozen_fa.model.str.startswith("A")].iloc[0]
fzTot = fz.hours.sum()
evA = ev[ev.model.str.startswith("A")].reset_index(drop=True); evB = ev[ev.model.str.startswith("B")].reset_index(drop=True)
sA = strn[strn.model == "A"].reset_index(drop=True); sB = strn[strn.model == "B"].reset_index(drop=True)
dA = drv[drv.model.str.startswith("A")].set_index("feature"); dB = drv[drv.model.str.startswith("B")].set_index("feature")
mins = lambda h: int(round(h * 60))
S = lambda m, th: sens[(sens.model.str.startswith(m)) & (np.isclose(sens.threshold, th))].iloc[0]
chkA = lambda name: chk[(chk.check.str.startswith(name)) & (chk.model.str.startswith("A"))].iloc[0]
chkB = lambda name: chk[(chk.check.str.startswith(name)) & (chk.model.str.startswith("B"))].iloc[0]
mean_sd = lambda m, s, d=3: f"{m:.{d}f} ± {s:.{d}f}"
sd_min, sd_max = int(seeds.false_alarms.min()), int(seeds.false_alarms.max())
pr_min, pr_max = seeds.precision.min(), seeds.precision.max()
every = lambda fa: f"{testdays / fa:.1f}"
fa_all = [sig.false_alarms_mean, six.false_alarms_mean, iff.false_alarms_mean]
ev_lo, ev_hi = every(max(fa_all)), every(min(fa_all))
cm = eda_c.set_index("Unnamed: 0"); pairs = [cm.loc[a, b] for a in ["TP2_mean", "TP2_std", "Motor_current_mean", "Motor_current_std"] for b in ["TP2_mean", "TP2_std", "Motor_current_mean", "Motor_current_std"] if a < b]
r_lo, r_hi = min(pairs), max(pairs)
ab_pct = abl.fa_per_day_change_pct; ab_lo, ab_hi = ab_pct.min(), ab_pct.max()
ab_tp2 = abl[(abl.variant == "without TP2 (pressure)") & abl.model.str.startswith("A")].iloc[0]; ab_full = abl[(abl.variant == "all six features") & abl.model.str.startswith("A")].iloc[0]
buf = chk[chk.check.str.startswith("buffer length")]; buf_span = int(max(buf[buf.model.str.startswith(m)].false_alarms.max() - buf[buf.model.str.startswith(m)].false_alarms.min() for m in "AB"))
import sklearn, matplotlib
trainN = int(lab.loc["train", "total_valid_intervals"]); valN = int(lab.loc["validation", "total_valid_intervals"]); testN = int(lab.loc["test", "total_valid_intervals"])

# ================================================================== CONTENT
P("//Article//", jc="left", after=120)
body.append(f'<w:p><w:pPr><w:spacing w:after="120" w:line="360"/></w:pPr>{run("Unsupervised Detection of Air Leaks in a Metro Train Compressor with Event-Level Evaluation and a False Alarm Budget", sz=36, b=True)}</w:p>')
body.append('<w:p><w:pPr><w:spacing w:after="120" w:line="260"/><w:jc w:val="left"/></w:pPr>' + run("Sahar Qaadan ", sz=20, b=True) + run("1,*", sz=20, b=True, sup=True) + run(", ", sz=20, b=True) + run("[NAME 1] ", sz=20, b=True, color=BLUE) + run("1", sz=20, b=True, sup=True) + run(" and ", sz=20, b=True) + run("[NAME 2] ", sz=20, b=True, color=BLUE) + run("1", sz=20, b=True, sup=True) + '</w:p>')
body.append(f'<w:p><w:pPr><w:spacing w:after="20" w:line="260"/><w:jc w:val="left"/></w:pPr>{run("1", sz=16, sup=True)}{run(chr(9) + "Department of Mechatronics Engineering, School of Applied Technical Sciences, German Jordanian University, Amman 11180, Jordan; ", sz=16)}{run("[emails of each author]", i=True, color=BLUE)}</w:p>')
body.append(f'<w:p><w:pPr><w:spacing w:after="120" w:line="260"/><w:jc w:val="left"/></w:pPr>{run("*", sz=16, sup=True)}{run(chr(9) + "Correspondence: ", sz=16)}{run("[corresponding author email]", i=True, color=BLUE)}</w:p>')
P("{{[Author order, affiliation wording and roles must be agreed with the department and in writing before submission.]}}", jc="left", after=120, sz=18)

abstract = (f"Air leaks in the compressor of a metro train can force a vehicle out of service, but failures are rare and seldom labelled. We ask whether an unsupervised detector fitted only on normal operation can flag documented air leaks, and how it compares with simple threshold rules when judged by detected events and false alarms per day. "
 f"We used the MetroPT-3 data ({n0(ds['rows'])} readings, February to August 2020), summarised three signals (pressure, motor current, oil temperature) over 5-minute intervals and applied a time-ordered split: training from 1 February to 15 March, threshold selection on a failure-free validation month with a budget of 0.2 false alarms per day, and a single evaluation from 17 April to 1 September with four reported leaks. "
 f"An Isolation Forest, a six-feature z-score rule and a single-signal rule on the mean TP2 all detected 4 of 4 leaks, with {f3(iff.fa_per_day_mean)} ± {f3(iff.fa_per_day_std)}, {f3(six.fa_per_day_mean)} and {f3(sig.fa_per_day_mean)} false alarms per day. "
 f"One 62-hour false alarm was a frozen logger value. Alarms coincided with the reported start of each leak, so we found no evidence of advance warning. With four events the detectors cannot be ranked, and the simplest baseline was as good as the learned model.")
body.append(f'<w:p><w:pPr><w:spacing w:after="80" w:before="120" w:line="260"/><w:jc w:val="both"/></w:pPr>{run("Abstract: ", sz=18, b=True)}{run(abstract, sz=18)}</w:p>')
body.append(f'<w:p><w:pPr><w:spacing w:after="200" w:line="260"/><w:jc w:val="both"/></w:pPr>{run("Keywords: ", sz=18, b=True)}{run("anomaly detection; isolation forest; MetroPT; air production unit; compressor; railway maintenance", sz=18)}</w:p>')

# ---- 1 Introduction
H1("1. Introduction")
P("On a metro vehicle, compressed air is produced on board by an air production unit (APU). For the trains of the Metro do Porto, the APU is a central unit without a backup, so an APU failure means that the train cannot continue operation [@jakobs]. Predictive maintenance (PdM) tries to anticipate such failures so that maintenance can be planned before a breakdown, which improves availability, reduces operating cost and raises safety [@garcia]. Machine learning methods for PdM have been reviewed systematically [@carvalho].")
P("PdM tasks differ in what they promise. //Diagnosis// recognises damage that is present now; //forecasting// predicts a failure within a stated horizon; //remaining-useful-life estimation// predicts the time to failure. This paper addresses an unsupervised form of diagnosis: a detector is fitted on normal operation only and flags unusual behaviour, and the flags are then checked against the company's failure reports. It does not forecast failures, and we say so wherever a result might be mistaken for prediction.")
P("The MetroPT-3 dataset contains readings from the APU of a metro train between February and August 2020 with 15 signals and no row labels; four air-leak failures are known from the operator's reports [@uci]. The MetroPT datasets are introduced in [@veloso]. Earlier work on this data introduced a deep-learning anomaly detector for the APU [@davari21] and later compared a long short-term memory autoencoder with a sparse autoencoder, adding SHAP-based explanations, with the LSTM autoencoder ahead on F1, recall and precision [@davari24]. Jakobs et al. studied the related MetroPT2 data (two failures, 2022) with a convolutional autoencoder, summarised an earlier autoencoder study with a perfect F1 there, found that one flow sensor makes that dataset easy (a simple rule on the oil temperature maximum already separated its air leak when the flow sensor was removed), and reported that a similar autoencoder produced many false positives on MetroPT-3, which has no such sensor, so that MetroPT-3 is the more challenging benchmark [@jakobs]. García-Méndez et al. classified failures online on the 2022 MetroPT data with an adaptive random forest (accuracy and F-measure above 98 %) using samples from the day before to the day after each failure [@garcia]. An independent, non-peer-reviewed benchmark of 34 detector configurations on MetroPT-3 uses event-based scoring and reports a true sampling step of about 10 s instead of 1 Hz, about 18 % of the period missing, frozen sensor values and eight leak-like episodes absent from the failure reports; it finds that machine learning and deep learning match statistical detectors without beating them, notes that four failures leave a wide uncertainty on any detection rate (4 of 4 is compatible with a true rate as low as 40 %), and reports an early warning of 12.9 h for one leak with a CUSUM chart on the motor current [@mimouni]. These studies use different data versions, labelling windows and metrics (F1 on windows, accuracy on labelled samples, event-based counts), so their numbers cannot be compared with each other or with ours. {{[Add further MetroPT-3 papers after reading them; only sources that were opened by the authors are cited here.]}}")
P("The gap is an evaluation that matches how a maintenance team would use the detector: counting //events// found and //false alarms per day// on a time-ordered test period, with thresholds fixed beforehand on data without failures, and with the data-quality problems of a real logger made visible. The main contributions of this paper are as follows:", keep=True)
BUL("An event-level evaluation with an explicit false alarm budget (0.2 per day on validation) and a single time-ordered test period, instead of point-wise metrics.")
BUL("A comparison under the same budget and alarm logic of a single-signal rule, a six-feature threshold rule and an Isolation Forest (five seeds), showing that the simplest baseline matches the learned detector on four events.")
BUL(f"A data and label audit: {len(fz)} frozen-logger runs ({f1(fzTot)} h) of which one produces a 62-hour false alarm, a leak-like episode missing from the reports, a thin detection margin, and sensitivity and ablation studies that show which choices matter.")
P("The remainder of this paper is organized as follows. Section 2 describes the dataset, preprocessing, models and evaluation protocol. Section 3 presents the results. Section 4 discusses their interpretation and limitations, and Section 5 concludes the paper.")

# ---- 2 Methods
H1("2. Materials and Methods")
H2("2.1. Dataset")
P(f"MetroPT-3 was recorded on the APU of an operating metro train [@uci,veloso]; Table 1 summarises the data and Figure 1 shows one week of the three signals used. One row is one reading of all sensors: seven analogue signals (pressures, motor current, oil temperature) and eight digital signals (valve and switch states). The UCI page gives the logging rate both as 1 Hz and as 0.1 Hz; the file we used has {n0(ds['rows'])} rows over {dt(ds['first_timestamp'], False)} to {dt(ds['last_timestamp'], False)} 2020 with a median step of {int(float(ds['median_step_s']))} s, and {n0(ds['gaps_longer_than_60s'])} gaps longer than one minute (longest {ds['longest_gap_h']} h). The signals used are TP2 (compressor pressure, bar), Motor_current (A) and Oil_temperature (°C). TP2 is near 0 bar when the compressor is unloaded or off and about 8 to 10 bar when it is loaded, so its mean over an interval shows how much of the time the compressor works under load; the reservoir pressure stays near 9 bar and is less informative.")
CAP("Table 1.", "Summary of the MetroPT-3 dataset used in this study.", keep=True, after=60)
TABLE(["Property", "Description"], [
 ["Source and date", "UCI Machine Learning Repository, donated 21 March 2023; measurements February to August 2020 [@uci]"],
 ["Size", f"{n0(ds['rows'])} observations, {int(float(ds['columns']))} columns in the file (index, timestamp, 15 signals); separate failure reports; no row labels"],
 ["Signals and inputs", "Pressure (TP2), motor current and oil temperature; mean and standard deviation per 5-minute interval (six features)"],
 ["Target", "Unusual compressor operation; evaluated against four documented air-leak windows"],
 ["Task type", "Unsupervised anomaly detection on time-ordered data (diagnostic)"],
 ["Licence and terms", "CC BY 4.0 (UCI dataset page)"]], [2400, 7238], ["left", "left"])
P(f"The four air leaks come from the failure information on the UCI page, because no separate failure file was supplied (Table 2). The table on the page is flattened into running text. The note “Maintenance on 30Apr at 12:00” stands on the row of leak 2 (29 to 30 May); 30 April cannot follow that leak, so we read it as a typo for 30 May, which does not change any result because the 24-hour rule is longer. Leak 1 then has no stated maintenance. The other reading (the note belongs to leak 1) is tested in Section 3.3 and lowers the false alarm counts by three.")
CAP("Table 2.", "Documented air leaks (all 2020, severity “High stress”) and screened zones. Source: UCI failure information; the maintenance entry of leak 2 is ambiguous (see text).", keep=True, after=60)
TABLE(["Leak", "Report start", "Report end", "Duration (h)", "Maintenance", "Screened zone ends"],
 [[f"#{int(r.failure_id)}", dt(r.start), dt(r.end), f1((pd.Timestamp(r.end) - pd.Timestamp(r.start)).total_seconds() / 3600), ["none stated", "30 Apr 12:00 as printed (read as 30 May)", "8 Jun 16:00", "16 Jul 00:00"][i], dt(r.screened_end)] for i, r in fw.iterrows()],
 [700, 1500, 1500, 1100, 2900, 1938])
FIG("fig01_week", 6.0, "Figure 1.", "One week of pressure, current and oil temperature (5-minute means, 16 to 22 March 2020). Amber hatched areas are missing data of one hour or more.")
P(f"**Missing and frozen data.** On the 5-minute grid, {n0(mi.absent_intervals)} of {n0(mi.expected_intervals)} intervals ({mi.absent_percent} %) have no reading, in {n0(mi.missing_runs)} runs ({n0(mi.missing_runs_longer_than_1h)} longer than one hour, the longest {mi.longest_missing_run_h} h); {n0(mi.partial_intervals_dropped)} intervals with fewer than 15 readings were dropped. Gaps were never filled. In addition, {len(fz)} runs of one hour or longer ({f1(fzTot)} h, all in the test period) have exactly zero spread in all three signals, which we interpret as a logger repeating one value (Appendix A, Table A3); the valid intervals per day are shown in Appendix Figure A1.")

H2("2.2. Problem Formulation")
P(f"Unsupervised anomaly detection (air leaks). Let //x//~t~ ∈ ℝ^6^ be the feature vector of the 5-minute interval starting at time //t//, and //s//(//x//~t~) a score that is high for unusual intervals. An interval is flagged if //s// > //τ//. A rule turns flags into alarm episodes (Section 2.6). A documented leak is detected if an alarm episode is active inside its report window; a false alarm is an episode outside every window and screened zone. The goal is to detect all leaks with at most about 0.2 false alarms per day on failure-free data, with //τ// chosen only on validation data. Failure labels //y// are never inputs. There is no prediction horizon: a flag describes the present interval.")

H2("2.3. Preprocessing and Leakage Control")
P(f"Before modelling, an exploratory data analysis (EDA) was performed on the training data only (1 February to 15 March), covering variable distributions, missing values, outliers and correlations, and its findings guided the preprocessing choices below.")
P(f"The training period has {n0(eda_u.train_grid_intervals)} intervals on the 5-minute grid, of which {n0(eda_u.train_missing_intervals)} ({eda_u.missing_share_percent} %) are missing and {n0(eda_u.train_valid_intervals)} are valid and normal; {n0(eda_u.frozen_intervals)} valid intervals are frozen. The feature distributions are strongly skewed because the compressor alternates between unloaded and loaded states (median TP2 mean {f3(eda_s.set_index('Unnamed: 0').loc['TP2_mean', '50%'])} bar, a sensor offset around zero, against a 99th percentile of {f2(eda_s.set_index('Unnamed: 0').loc['TP2_mean', '99%'])} bar; Appendix Table A2). The mean and standard deviation of TP2 and the motor current are moderately to strongly correlated (r = {r_lo:.2f} to {r_hi:.2f}), the oil temperature less so. One day, {eda_u.days_with_TP2_daily_mean_above_3_bar}, has a daily mean TP2 above 3 bar and looks like the plateau of a leak but is not in the reports; it stayed in the training data because the reports are the only screening rule (its removal is tested in Section 3.3). The within-interval standard deviation of the oil temperature changes from a median of {eda_u.oil_temperature_std_median_Feb} °C in February to {eda_u.oil_temperature_std_median_Mar} °C from March, a change of logging regime that the training period covers in both states.")
P("All preprocessing steps (imputation, scaling, feature selection, resampling) were fitted on training data only and then applied unchanged to validation and test data [@kaufman]. No imputation or resampling was used. The following dataset-specific rules were applied:")
BUL("Failure reports are used only for evaluation and for building the screened zones, never for fitting.")
BUL("Aggregation to five-minute intervals uses the readings of the interval itself; alarms use only past intervals; missing intervals are dropped explicitly and flags are never joined across a gap.")
BUL("Thresholds were chosen on the failure-free validation period only; the contamination parameter was left at its default and the score threshold was tuned on validation.")
BUL("The 24 hours before each leak and the repair period after it (until the later of the stated maintenance time and 24 hours after the report end) are screened: excluded from training and from false alarm counts.")

H2("2.4. Feature Extraction")
P("For a 5-minute interval with //n// readings //x//~1~, …, //x//~n~ of one signal we compute the mean and the sample standard deviation:", keep=True)
EQ("//x̄// = (1///n//) ∑ //x//~i~", 1)
EQ("//σ// = √( ∑ (//x//~i~ − //x̄//)^2^ / (//n// − 1) )", 2)
P(f"Intervals with fewer than 15 readings (about half of the usual 30) are dropped. For the three signals this gives six features. Physically, the mean of TP2 grows with the share of time the compressor is loaded; the mean motor current and oil temperature grow with the work done; the standard deviations describe cycling inside the interval (a small value means a steady state). Model A standardises each feature with the mean //μ//~j~ and standard deviation //σ//~j~ of the training normal intervals and scores an interval with the largest absolute z-score:")
EQ("//s//~A~(//x//) = max~j~ | //x//~j~ − //μ//~j~ | / //σ//~j~", 3)
EQ("//s//~B~(//x//) = 2^−E[h(x)] / c(ψ)^", 4)
P("Equation (4) is the Isolation Forest score of Liu et al. [@liu]: //h//(//x//) is the path length of //x// in a random isolation tree, //c//(//ψ//) the average path length for a subsample of size //ψ//; scores near 1 mark unusual points. scikit-learn returns the negative of this score, which we reversed so that high means unusual [@pedregosa].")

H2("2.5. Models")
P(f"A simple threshold rule on one physically meaningful signal was used as the reference: the absolute z-score of the mean TP2 only. The compared models were this rule, the six-feature threshold rule of Equation (3) (Model A) and an Isolation Forest (Model B) on the six features. Model B uses a standard scaler and an Isolation Forest with {par.IF_trees} trees, default subsample size and contamination “auto”, in one pipeline fitted on the training normal intervals; five random seeds (42 to 46) were used. For each model the threshold //τ// is the smallest value on a grid (k from 0.5 to 40 in steps of 0.05 for the rules; 600 values between the median and the maximum validation score for Model B) with at most 0.2 false alarms per day of normal data on the validation period. The full search space is in Appendix A (Table A1). The validation period contains no documented leak, so detection cannot be used to tune; the budget of 0.2 per day (one every five days) is our assumption and its effect is shown in Section 3.3.")

H2("2.6. Evaluation Protocol")
P(f"**Split rule.** Fit on an early, report-screened normal period; choose thresholds on the next period; test on the later months (Table 3). Training: {dt(spl.iloc[0]['from'], False)} to {dt(spl.iloc[0].until_exclusive, False)} 2020; validation: {dt(spl.iloc[1]['from'], False)} to {dt(spl.iloc[1].until_exclusive, False)}; test: {dt(spl.iloc[2]['from'], False)} to {dt(spl.iloc[2].until_exclusive, False)}. The dates were fixed before any test result was seen: the UCI page suggests training on the first period, and keeping all four leaks in the test period gives the most events to evaluate. The cost is that no leak is available for tuning.", first=425)
CAP("Table 3.", "Time-ordered split and label counts (valid 5-minute intervals).", keep=True, after=60)
TABLE(["Period", "From", "Until (excl.)", "Valid intervals", "Normal", "Failure", "Screened"],
 [[s.split, dt(s["from"], False) + " 2020", dt(s.until_exclusive, False) + " 2020", n0(lab.loc[s.split, "total_valid_intervals"]), n0(lab.loc[s.split, "normal"]), n0(lab.loc[s.split, "failure"]), n0(lab.loc[s.split, "pre_buffer"] + lab.loc[s.split, "post_buffer"])] for _, s in spl.iterrows()],
 [1300, 1500, 1600, 1400, 1300, 1138, 1400])
P("**Alarm logic.** Three consecutive flagged 5-minute intervals without a gap raise an alarm at the end of the third interval (causal); alarms less than 60 minutes apart are merged into one episode. The same logic is used for all models (pipeline overview in Figure 2).", first=425)
P("**Metrics.** Detected leak events (an episode is active inside the report window; we also report detection with a 24-hour lead window), false alarms per day (episodes outside windows and screened zones, divided by the 137.2 calendar test days; the rate per monitored normal day, comparable with the validation budget, is also given), detection lead time (first alarm minus report start), and interval-level precision and recall as secondary numbers (failure intervals are positives, normal intervals negatives, screened intervals excluded).", first=425)
P("The main configuration (Models A and B, thresholds, alarm logic) was frozen before the test period was evaluated. The single-signal baseline, the five-seed repetition, the ablation and the assumption checks were added afterwards, always with thresholds chosen on validation only and without changing the main configuration. The error-analysis cases were chosen after seeing the test results. Results are reported as mean and standard deviation over five seeds for the Isolation Forest; the rules are deterministic.", first=425)
FIG("fig13_pipeline", 6.3, "Figure 2.", "Overview of the experimental pipeline.")
H2("2.7. Implementation")
P(f"Python {platform.python_version()}, pandas {pd.__version__}, NumPy {np.__version__}, scikit-learn {sklearn.__version__} and matplotlib {matplotlib.__version__} were used. The full pipeline (aggregation of 1.5 million rows, all models, seeds, sensitivity and ablation) runs in about 75 s on a standard CPU of a cloud container; the Colab notebook runs in a few minutes. Random seeds are fixed (42 for the main run, 42 to 46 for Model B). Code and aggregated tables: {{{{[repository URL]}}}}.")

# ---- 3 Results
H1("3. Results")
P("Results are reported in the same order as Section 2.")
H2("3.1. Baseline and Model Comparison")
CAP("Table 4.", "Performance on the held-out test set (mean ± standard deviation over five seeds for the Isolation Forest; the rules are deterministic). Best values in bold.", keep=True, after=60)
bestfa = min(sig.fa_per_day_mean, six.fa_per_day_mean, iff.fa_per_day_mean)
TABLE(["Model", "Detected leak events", "False alarms per day", "Interval precision", "Interval recall", "Notes"], [
 ["Single-signal rule (TP2 mean)", "4 of 4", f"**{f3(sig.fa_per_day_mean)}**", f3(sig.precision_mean), "**" + f3(sig.recall_mean) + "**", f"k = {sig.threshold_mean:.2f}; {sig.false_alarms_mean:.0f} false alarms"],
 ["Six-feature rule (Model A)", "4 of 4", f3(six.fa_per_day_mean), f3(six.precision_mean), f3(six.recall_mean), f"k = {six.threshold_mean:.1f}; {six.false_alarms_mean:.0f} false alarms"],
 ["Isolation Forest (Model B)", f"4.0 ± 0.0 of 4", mean_sd(iff.fa_per_day_mean, iff.fa_per_day_std), "**" + mean_sd(iff.precision_mean, iff.precision_std) + "**", mean_sd(iff.recall_mean, iff.recall_std), f"{iff.false_alarms_mean:.1f} ± {iff.false_alarms_std:.1f} false alarms"]],
 [2400, 1200, 1500, 1500, 1500, 1538], ["left", "center", "center", "center", "center", "left"], sz=16)
P(f"On the validation month the chosen thresholds gave {int(A.val_false_alarms)} false alarms in {A.val_false_alarms/A.val_FA_per_monitored_day:.1f} monitored days ({f3(A.val_FA_per_monitored_day)} per day, budget 0.2). Per monitored normal day ({A.monitored_normal_days:.1f} days in the test period, screened zones and missing data excluded) the test rates are {f3(sig.false_alarms_mean/A.monitored_normal_days)} for the single-signal rule, {f3(A.FA_per_monitored_day)} for Model A and {f3(iff.false_alarms_mean/A.monitored_normal_days)} for the Isolation Forest, so the test rates stay below the budget but lie closer to it than the per-calendar-day figures suggest. All three detectors found all {nEv} documented leaks. Their false alarm rates are {f3(sig.fa_per_day_mean)}, {f3(six.fa_per_day_mean)} and {f3(iff.fa_per_day_mean)} ± {f3(iff.fa_per_day_std)} per day, roughly one false alarm every {ev_lo} to {ev_hi} days; the differences are two alarms or fewer and are smaller than the seed-to-seed spread of the Isolation Forest ({sd_min} to {sd_max} false alarms). Interval-level precision is low ({min(sig.precision_mean, six.precision_mean, iff.precision_mean):.2f} to {max(sig.precision_mean, six.precision_mean, iff.precision_mean):.2f}) because a few long episodes contribute many flagged intervals: one 62-hour frozen-logger episode alone makes up {round(100*fzA.duration_h/A.flagged_hours_in_normal_zone)} % of the falsely flagged hours of Model A at seed 42. Interval precision of the Isolation Forest varies strongly with the seed ({pr_min:.2f} to {pr_max:.2f}), while event-level results do not. The score timeline is shown in Figure 3, the alarm timing in Figures 5 and 6, and the score distributions in Appendix Figure A3.")
FIG("fig14_score_timeline", 6.1, "Figure 3.", "Anomaly score timeline for the test period with report dates shaded (red), screened zones (grey) and missing data (amber); bottom rows show the alarm episodes of Model A and Model B (seed 42). Dashed lines are the thresholds chosen on validation.")
FIG("fig06_sensitivity", 6.4, "Figure 4.", "Detected leaks and false alarms per day against the threshold for Model A (left) and Model B (right); dotted lines mark the thresholds chosen on validation. Test values are shown to display the trade-off only and were not used for any choice.")
FIG("fig15_lead_time", 4.6, "Figure 5.", "First alarm minus reported start for each documented leak (negative: alarm before the report start).")
FIG("fig05_failure_zooms", 6.2, "Figure 6.", "Close-up of each documented leak (red) with the alarm episodes of both models, ±36 h. Amber hatching: missing data.")
CAP("Table 5.", "Event-by-event detection and timing (seed 42). Delay = first alarm minus report start in minutes.", keep=True, after=60)
TABLE(["Leak", "Report window", "A: detected", "A: delay (min)", "B: detected", "B: delay (min)"],
 [[f"#{int(a.failure_id)}", f"{dt(a.failure_start)} to {dt(a.failure_end)}", "yes" if a.detected_inside_window else "no", mins(a.delay_h), "yes" if b.detected_inside_window else "no", mins(b.delay_h)] for (_, a), (_, b) in zip(evA.iterrows(), evB.iterrows())],
 [800, 3338, 1300, 1400, 1400, 1400])
P(f"The first alarm comes at or within minutes of the report start (Table 5, Figures 5 and 6): Model A at {', '.join(str(mins(x)) for x in evA.delay_h)} min and Model B at {', '.join(str(mins(x)) for x in evB.delay_h)} min for leaks 1 to 4. Because an alarm needs three flagged intervals, the first flagged interval lies about 15 minutes before the alarm time, so the report starts appear to coincide with the change in the signals. The largest lead is 10 minutes (Model B, leak 4). We found no warning hours or days ahead.")

H2("3.2. Error Analysis")
P(f"No leak was missed completely at the frozen settings, so we inspected the closest cases. **(i) Weakest event: leak 3** (Figure 7). Its persistent score (the highest level exceeded by three consecutive intervals) is {f3(sA.peak_persistent_score[2])} for Model A, only {f2(sA.peak_persistent_score[2]-sA.threshold[2])} above the threshold {f1(sA.threshold[2])}; at k = 4.0 this leak is lost ({int(S('A',4.0).events_inside_window)} of 4 found) and at k = 5 only {int(S('A',5.0).events_inside_window)} remains. The leak is a steady plateau (TP2 mean {f2(cases.loc['E1 failure 3 (weakest event)','TP2_mean_median'])} bar, motor current {f2(cases.loc['E1 failure 3 (weakest event)','Motor_current_mean_median'])} A, oil temperature {f1(cases.loc['E1 failure 3 (weakest event)','Oil_temperature_mean_median'])} °C) that is only about 4 training standard deviations above normal. The gap in the alarms on the evening of 6 June coincides with missing data. A rule built on single extreme intervals is the wrong tool for such a plateau; the persistence requirement is essential.")
FIG("fig09_case_missed_event", 4.4, "Figure 7.", "Leak 3 (5 to 7 June): scores sit just above the thresholds (dotted); the grey dashed line is k = 4.0 for Model A.")
P(f"**(ii) False alarm: a frozen logger value** (Figure 8). The longest alarm of both models lasted {fzA.duration_h:.0f} hours (22 to 25 June) and is not in the reports. All three signals are exactly constant (TP2 {f2(cases.loc['E2 longest false alarm','TP2_mean_median'])} bar, current {f2(cases.loc['E2 longest false alarm','Motor_current_mean_median'])} A, oil {f2(cases.loc['E2 longest false alarm','Oil_temperature_mean_median'])} °C, standard deviation zero) and then normal cycling resumes: the logger froze at a loaded value. This is one false alarm but {round(100*fzA.duration_h/A.flagged_hours_in_normal_zone)} % of the falsely flagged hours of Model A. A post-hoc diagnostic, not used to change any model, shows that without it the false alarms would be {int(A.false_alarms_test)-1} (A) and {int(B.false_alarms_test)-1} (B). A check for exactly constant signals would separate such data faults from compressor faults. A second long false alarm (19 to 20 May, Appendix Figure A2) is not frozen and looks like the documented leaks (TP2 {f2(cases.loc['E2b false alarms 19-20 May','TP2_mean_median'])} bar, current {f2(cases.loc['E2b false alarms 19-20 May','Motor_current_mean_median'])} A); either the report list is incomplete or another cause produces the same signature, as the independent benchmark also reports for MetroPT-3 [@mimouni].")
FIG("fig10_case_false_alarm", 4.4, "Figure 8.", "Longest false alarm (22 to 25 June): perfectly constant values for 62 hours (frozen logger).")
P("**(iii) Late detection: leak 1** (Figure 9). The report window opens at 00:00, but the first 25 minutes still contain the frozen idle values of the previous evening (TP2 about 0 bar); the leak signature appears at 00:25 and the alarm at 00:40, which is the 15-minute persistence rule on top of a late-starting signal.")
FIG("fig11_case_late_detection", 4.4, "Figure 9.", "Leak 1 (18 April): the window opens on frozen idle values; the leak signature starts at 00:25 and the alarm follows at 00:40.")

H2("3.3. Ablation and Sensitivity Study")
P(f"**Threshold.** Table 6 and Figure 4 show a sharp edge. Model A finds all four leaks up to k ≈ 3.8 and loses them quickly above it; below k = 3 false alarms rise ({int(S('A',2.0).false_alarms)} at k = 2). Model B behaves alike (all four leaks up to a score of about 0.66, steep rise of false alarms below 0.55). The thresholds chosen on validation lie inside the working range but close to its upper edge.")
CAP("Table 6.", "Selected rows of the threshold sensitivity study (test period, seed 42; display only).", keep=True, after=60)
rowsA = [S("A", t) for t in (2.0, 3.0, 3.5, 3.8, 4.0, 4.5, 5.0)]; rowsB = [sens[(sens.model.str.startswith("B"))].iloc[(sens[(sens.model.str.startswith("B"))].threshold - t).abs().argmin()] for t in (0.50, 0.55, 0.60, 0.639, 0.66, 0.67, 0.69)]
TABLE(["Model", "Threshold", "Leaks detected (of 4)", "False alarms", "False alarms per day"],
 [["A (k)", f"{r.threshold:g}" + (" (chosen)" if r.selected_on_validation else ""), int(r.events_inside_window), int(r.false_alarms), f3(r.FA_per_calendar_day)] for r in rowsA] +
 [["B (score)", f"{r.threshold:g}" + (" (chosen)" if r.selected_on_validation else ""), int(r.events_inside_window), int(r.false_alarms), f3(r.FA_per_calendar_day)] for r in rowsB], [1500, 2200, 2200, 1700, 2038])
P(f"**Feature ablation.** Table 7 removes one signal or feature group at a time, re-fits, re-tunes on validation and re-evaluates (Model A, and Model B at seed 42). All variants still detect 4 of 4 leaks: the plateau is visible in several signals. False alarms change by between {ab_lo:+.0f} % and {ab_hi:+.0f} % relative to the full model. Removing TP2 gives the lowest false alarm counts (A {ab_tp2.false_alarms} against {ab_full.false_alarms}) but also lowers the interval recall of Model A from {ab_full.recall:.2f} to {ab_tp2.recall:.2f}: fewer false alarms come with less of each leak flagged. Differences of two to three alarms (for example removing the motor current or the oil temperature) are inside the seed-to-seed spread of Model B ({sd_min} to {sd_max} false alarms), so we do not call any feature group essential; only the removal of TP2 changes the alarm count by more than that spread.")
CAP("Table 7.", "Feature ablation (test period). Δ = relative change of false alarms per day against the full six-feature model of the same type.", keep=True, after=60)
TABLE(["Variant", "Model", "Leaks", "False alarms per day", "Δ false alarms (%)", "Interval recall"],
 [[r.variant, r.model[:1], int(r.events), f3(r.fa_per_day), f"{r.fa_per_day_change_pct:+.0f}", f3(r.recall)] for r in abl.itertuples()], [3000, 900, 900, 1900, 1738, 1200], ["left", "center", "center", "center", "center", "center"], sz=16)
P(f"**Assumptions.** Table 8 tests the alarm rule, buffers, the maintenance assumption and the unusual training day. With a single flagged interval (N = 1) the validation-chosen thresholds become so high that Model A finds {int(chkA('N consecutive intervals = 1').events_inside_window)} and Model B {int(chkB('N consecutive intervals = 1').events_inside_window)} of the leaks; with N = 6 Model B raises {int(chkB('N consecutive intervals = 6').false_alarms)} false alarms because its validation threshold does not transfer (the test period is warmer: the oil temperature of unflagged test intervals has a median z-score near +1). Buffer lengths of 12 to 48 h change the false alarm count by at most {buf_span}. Ignoring the stated maintenance times entirely changes nothing ({int(chkA('stated maintenance').false_alarms)} and {int(chkB('stated maintenance').false_alarms)} false alarms). If the maintenance note belongs to leak 1 instead, the false alarms fall to {int(chkA('alternative reading').false_alarms)} (A) and {int(chkB('alternative reading').false_alarms)} (B), because the alarms of 27 to 29 April, nine to eleven days after leak 1, are then screened as repair period. Leaving out 12 March from training gives {int(chkA('training without').false_alarms)} (A) and {int(chkB('training without').false_alarms)} (B) false alarms with all leaks found.")
CAP("Table 8.", "Effect of assumptions on the test result (leaks found / false alarms). For N the thresholds were re-chosen on validation; other rows keep the frozen thresholds.", keep=True, after=60)
rows8 = []
for name in dict.fromkeys(chk.check):
    a = chk[(chk.check == name) & chk.model.str.startswith("A")].iloc[0]; b = chk[(chk.check == name) & chk.model.str.startswith("B")].iloc[0]
    nm = name.replace(" (counting only)", "").replace("stated maintenance times NOT used to extend screened zone (24 h after end only)", "maintenance times not used (24 h after end)").replace("training without 12 Mar 2020 (unreported unusual day)", "training without 12 March")
    rows8.append([nm, f"{int(a.events_inside_window)} / {int(a.false_alarms)}", f"{int(b.events_inside_window)} / {int(b.false_alarms)}"])
TABLE(["Change to the setup", "A: leaks / false alarms", "B: leaks / false alarms"], rows8, [5438, 2100, 2100])
H2("3.4. Which Signals Drive the Flags")
P(f"Flagged test intervals have a persistently high TP2 mean (median {f2(dA.loc['TP2_mean','median_raw_flagged'])} bar for Model A against {f2(dA.loc['TP2_mean','median_raw_unflagged'])} bar for unflagged intervals; z = {f1(dA.loc['TP2_mean','median_z_flagged'])}), a high motor current ({f2(dA.loc['Motor_current_mean','median_raw_flagged'])} A against {f2(dA.loc['Motor_current_mean','median_raw_unflagged'])} A) and a high oil temperature ({f1(dA.loc['Oil_temperature_mean','median_raw_flagged'])} °C against {f1(dA.loc['Oil_temperature_mean','median_raw_unflagged'])} °C), with small standard deviations (Figure 10). Model B shows the same pattern. Both models therefore flag a compressor that runs loaded almost without a break.")
FIG("fig07_drivers", 6.2, "Figure 10.", "Median z-scores (training standard deviations) of the six features in flagged and unflagged test intervals.")

# ---- 4 Discussion
H1("4. Discussion")
P(f"**Answer to the research question.** Yes: detectors fitted only on early normal data flagged all four documented air leaks of the later months, at {f3(iff.fa_per_day_mean)} ± {f3(iff.fa_per_day_std)} false alarms per day for the Isolation Forest (five seeds) and {f3(six.fa_per_day_mean)} and {f3(sig.fa_per_day_mean)} for the two threshold rules. The answer to the comparison is that the learned detector is not better than a threshold on the mean TP2: with four events and {sd_min} to {sd_max} false alarms the three detectors cannot be separated.")
P("**Comparison with prior work.** We do not compare numbers with earlier studies, because the data versions, labelling windows, splits and metrics differ: F1 on windows, accuracy on samples taken around failures, and event counts are not comparable with false alarms per day on a continuous test period [@davari21,davari24,garcia,jakobs]. Qualitatively, our results agree with the observation that the MetroPT data can be handled by simple rules when a strongly informative sensor is available [@jakobs], and with the reported finding that statistical detectors match machine learning on MetroPT-3 [@mimouni]; the latter source also reports frozen sensor values and leak-like episodes missing from the reports, which we observed independently.")
P("**Which measurements matter physically.** The flags are driven by a steady plateau of high TP2, motor current and oil temperature with little cycling. Our working hypothesis is that an air leak makes the compressor load for longer to hold the pressure, which raises current and oil temperature; the data are consistent with it, but not a test of it. Any cause that keeps the compressor loaded would give the same signature, as the unreported 19 to 20 May episode shows. The detectors therefore identify “loaded without a break”; the leak is the interpretation supplied by the reports.")
P(f"**Cost of missed faults against false alarms.** A missed leak can lead to the removal of a train from service and further damage; a false alarm costs an inspection. At about 0.1 false alarms per day per compressor (one every {ev_lo} to {ev_hi} days) the burden is small for one machine but multiplies over a fleet. We have no operator cost figures and used none; with them, the threshold could be chosen by minimising expected cost instead of our budget. Figure 4 shows the practical meaning: below the edge extra sensitivity buys many alarms, above it events are lost quickly.")
H2("4.1. Limitations")
P(f"Anomaly detection alone does not demonstrate advance failure prediction; only a few reported events exist, so statistical confidence is limited. The data support a diagnostic claim (detecting unusual behaviour while it is present), not forecasting or remaining-life estimation. In detail: (i) four events from one machine leave a very wide uncertainty on any detection rate; (ii) the weakest leak is only slightly above the threshold; (iii) validation has no failure, so thresholds follow a false alarm budget that is our assumption; (iv) the reports may be incomplete and 17.3 % of the intervals are missing; (v) six weeks of training do not cover seasons and the oil temperature drifts upward in summer; (vi) the error cases were chosen after seeing the test data; (vii) the maintenance note of the UCI table is ambiguous, and the false alarm counts depend on its reading by three alarms (Table 8).")
P("Before practical use the following evidence would be needed: many more labelled failures of several types from several trains and seasons; maintenance records that resolve the unreported episodes; a data-quality layer for frozen and missing signals; a drift study over a full year; and an operator cost model. We saw no earlier behaviour that our detectors could use, and a single event would not be evidence of lead time anyway. The independent benchmark cited above reports an early warning for one leak with a CUSUM chart [@mimouni], which suggests that trend-based features, not the interval means used here, are the right tool for a lead-time study.")

# ---- 5 Conclusions
H1("5. Conclusions")
P(f"We tested whether an unsupervised detector trained only on early normal data of a metro compressor flags the four documented air leaks of MetroPT-3 on a later, untouched test period, under a time-ordered split, thresholds chosen on a failure-free month and an event-level evaluation. An Isolation Forest, a six-feature threshold rule and a single-signal rule on the mean TP2 all detected 4 of 4 leaks, at {f3(iff.fa_per_day_mean)} ± {f3(iff.fa_per_day_std)}, {f3(six.fa_per_day_mean)} and {f3(sig.fa_per_day_mean)} false alarms per day; the simplest rule was as good as the learned model, and one 62-hour false alarm was a frozen logger value. The alarms coincided with the reported start of each leak, so the results show detection and not early warning, and four events cannot establish performance on another machine. A concrete next step is a data-quality layer for frozen signals followed by a trend-based test of lead time on additional MetroPT-type data with more failures.")

def BM(label, text, blue=False):
    body.append(f'<w:p><w:pPr><w:spacing w:after="60" w:line="260"/><w:jc w:val="both"/></w:pPr>{run(label + " ", sz=18, b=True)}{parse(text, sz=18)}</w:p>')
body.append('<w:p><w:pPr><w:spacing w:after="60"/></w:pPr></w:p>')
BM("Author Contributions:", "{{[CRediT roles to be completed by the authors, e.g., Conceptualization, S.Q.; methodology, N1 and N2; software, N1; validation, N2; formal analysis, N1 and N2; writing, original draft preparation, N1 and N2; writing, review and editing, S.Q.; supervision, S.Q. All authors have read and agreed to the published version of the manuscript.]}}")
BM("Funding:", "This research received no external funding.")
BM("Institutional Review Board Statement:", "Not applicable.")
BM("Informed Consent Statement:", "Not applicable.")
BM("Data Availability Statement:", "The MetroPT-3 dataset is publicly available from the UCI Machine Learning Repository at https://archive.ics.uci.edu/dataset/791 (accessed on 11 December 2026). The aggregated table and code are available at {{[repository URL]}}.")
BM("Use of Generative AI:", "The analysis code, figures and a first draft of this manuscript were produced with Claude (Anthropic, model Claude Sonnet 5.5) on the instructions of the authors. All numbers in the paper were produced by executing this code on the dataset. {{[The authors must verify the code and every number, rewrite the text in their own words and state here what they checked; authors remain responsible for all content.]}}")
BM("Acknowledgments:", "Not applicable.")
BM("Conflicts of Interest:", "The authors declare no conflicts of interest.")
body.append('<w:p><w:pPr><w:spacing w:before="120" w:after="40"/></w:pPr>' + run("Abbreviations", sz=18, b=True) + '</w:p>')
body.append('<w:p><w:pPr><w:spacing w:after="40"/></w:pPr>' + run("The following abbreviations are used in this manuscript:", sz=18) + '</w:p>')
TABLE(["Abbreviation", "Definition"], [["APU", "Air production unit"], ["EDA", "Exploratory data analysis"], ["PdM", "Predictive maintenance"], ["CUSUM", "Cumulative sum (control chart)"], ["DAS", "Data Availability Statement"], ["LSTM", "Long short-term memory"], ["SHAP", "SHapley Additive exPlanations"], ["TP2", "Pressure signal at the compressor (bar)"], ["UCI", "University of California, Irvine (repository)"]], [2400, 7238], ["left", "left"])
H1("References")
refs_start = len(body)
body.append("@@REFS@@")
body.append('<w:p><w:pPr><w:spacing w:after="120"/></w:pPr></w:p>')
H1("Appendix A. Reproducibility Checklist and Hyperparameters")
P("{{[Complete this checklist before submission. Keep it in the appendix or move it to Supplementary Materials.]}}", sz=18)
TABLE(["Item", "Done", "Where in paper"], [
 ["Dataset source, version and access date cited", "Yes", "Section 2.1, DAS"],
 ["Exploratory data analysis done on training data only and summarized", "Yes", "Section 2.3, Table A2"],
 ["Identifiers and target-revealing columns removed", "Yes (three signals only; labels never inputs)", "Section 2.3"],
 ["Grouped split (recording, bearing, engine, case, or time) justified", "Yes (time-ordered)", "Section 2.6"],
 ["Preprocessing fitted on training data only", "Yes", "Section 2.3"],
 ["Simple baseline reported", "Yes", "Table 4"],
 ["Test set used once, after all choices fixed", "Partly: main configuration frozen first; extra baseline, seeds, ablation added afterwards without changing it", "Section 2.6"],
 ["Mean and standard deviation over seeds or folds", "Yes for Isolation Forest (rules deterministic)", "Table 4"],
 ["Metrics appropriate to class imbalance or units", "Yes (events, false alarms per day)", "Section 2.6"],
 ["At least three errors inspected", "Yes", "Section 3.2"],
 ["Limitations and model type (diagnostic, forecasting, remaining life) stated", "Yes (diagnostic)", "Section 4.1"],
 ["Code repository public with fixed seeds", "Seeds fixed; repository URL still to be added", "DAS"],
 ["Generative AI use declared", "Yes; authors must complete", "Back matter"]], [4600, 3200, 1838], ["left", "left", "left"], sz=16)
CAP("Table A1.", "Hyperparameter search space and selected values.", keep=True, after=60)
TABLE(["Model", "Hyperparameter", "Search space", "Selected"], [
 ["Single-signal rule", "k (|z| of TP2 mean)", "0.5 to 40, step 0.05", f"{sig.threshold_mean:.2f}"],
 ["Six-feature rule (A)", "k (largest |z|)", "0.5 to 40, step 0.05", f"{six.threshold_mean:.2f}"],
 ["Isolation Forest (B)", "score threshold", "600 values, validation median to maximum", f"{iff.threshold_mean:.3f} ± {iff.threshold_std:.3f} (seeds 42 to 46)"],
 ["Isolation Forest (B)", "n_estimators; contamination; subsample", "fixed: 200; auto; default (256)", "200; auto; 256"],
 ["Alarm logic (all)", "N consecutive; merge gap; lead window", "N in {1, 3, 6} checked", "3; 60 min; 24 h"],
 ["Budget (all)", "false alarms per day on validation", "fixed", "0.2"]], [2300, 2700, 2600, 2038], ["left", "left", "left", "left"], sz=16)
CAP("Table A2.", "Training-period EDA: statistics of the six features on training normal intervals.", keep=True, after=60)
TABLE(["Feature", "Mean", "Std", "1 %", "Median", "99 %", "Max"], [[r["Unnamed: 0"], f2(r["mean"]), f2(r["std"]), f3(r["1%"]), f3(r["50%"]), f2(r["99%"]), f2(r["max"])] for _, r in eda_s.iterrows()], [2800, 1100, 1100, 1100, 1200, 1100, 1238], sz=16)
CAP("Table A3.", "Frozen-logger runs of one hour or longer (all three signals exactly constant).", keep=True, after=60)
TABLE(["From", "Until", "Hours", "TP2 (bar)", "Current (A)", "Oil (°C)"], [[dt(r.start), dt(r.end), r.hours, r.TP2_value, r.current_value, r.oil_temperature_value] for r in fz.itertuples()], [1900, 1900, 1100, 1400, 1700, 1638], sz=16)
FIG("fig02_availability", 5.0, "Figure A1.", "Valid 5-minute intervals per day (288 = complete day). Red: documented leaks; dashed: split boundaries.")
FIG("fig12_case_false_alarm_may", 3.9, "Figure A2.", "False-alarm cluster of 19 to 20 May: signals vary slightly but look like the documented leaks.")
FIG("fig08_scores", 4.9, "Figure A3.", "Score distributions of training, normal test and leak test intervals with the chosen thresholds (dashed).")

# ================================================================== assemble package
refs_xml = "".join(f'<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="3"/></w:numPr><w:spacing w:after="40"/><w:jc w:val="left"/></w:pPr>{parse(REFS[k], sz=18)}</w:p>' for k in order)
for k in REFS:
    if k not in order: print("UNCITED reference:", k)
bodyxml = "".join(body).replace("@@REFS@@", refs_xml)
work = "/tmp/paper_pkg"; shutil.rmtree(work, ignore_errors=True)
with zipfile.ZipFile(TEMPLATE) as z: z.extractall(work)
doc = open(f"{work}/word/document.xml", encoding="utf8").read()
head = doc[:doc.index("<w:body>") + 8]; sect = doc[doc.index("<w:sectPr>"):]
head = head if "xmlns:wp=" in head else head
open(f"{work}/word/document.xml", "w", encoding="utf8").write(head + bodyxml + sect)
os.makedirs(f"{work}/word/media", exist_ok=True)
rels = open(f"{work}/word/_rels/document.xml.rels", encoding="utf8").read()
add = ""
for i, n in enumerate(media, 1):
    shutil.copy(F + n + ".png", f"{work}/word/media/{n}.png")
    add += f'<Relationship Id="rIdImg{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{n}.png"/>'
open(f"{work}/word/_rels/document.xml.rels", "w", encoding="utf8").write(rels.replace("</Relationships>", add + "</Relationships>"))
core = open(f"{work}/docProps/core.xml", encoding="utf8").read().replace("GJU Machine Intelligence I", "S. Qaadan; [NAME 1]; [NAME 2]")
open(f"{work}/docProps/core.xml", "w", encoding="utf8").write(core)
if os.path.exists(OUT): os.remove(OUT)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(f"{work}/[Content_Types].xml", "[Content_Types].xml")
    for root, _, files in os.walk(work):
        for f in files:
            full = os.path.join(root, f); arc = os.path.relpath(full, work)
            if arc != "[Content_Types].xml": z.write(full, arc)
print("written", OUT, "citations:", order)
