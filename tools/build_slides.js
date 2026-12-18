const fs = require("fs");
const pptxgen = require("pptxgenjs");
const R = JSON.parse(fs.readFileSync("/tmp/report_data.json", "utf8"));
const FIG = "/home/claude/proj/figures/";
const A = R.model_comparison[0], B = R.model_comparison[1];
const PT = Object.fromEntries(R.paper_table_models.map(r => [r.model, r]));
const SG = PT["Single-signal rule (TP2 mean)"], SX = PT["Six-feature threshold rule (Model A)"], IFm = PT["Isolation Forest (Model B)"];
const evA = R.event_detection.filter(r => r.model.startsWith("A")), evB = R.event_detection.filter(r => r.model.startsWith("B"));
const DS = Object.fromEntries(R.data_summary.map(r => [r["Unnamed: 0"], r.value]));
const MI = Object.fromEntries(R.missing_intervals.map(r => [r["Unnamed: 0"], r.value]));
const fz = R.frozen_runs, fzTotal = fz.reduce((s, r) => s + r.hours, 0);
const f1 = x => Number(x).toFixed(1), f3 = x => Number(x).toFixed(3);
const n0 = x => Number(x).toLocaleString("en-US", { maximumFractionDigits: 0 });
const NAVY = "1F3864", ORG = "D55E00", BLU = "0072B2", GREY = "595959", LIGHT = "F2F5FA";
const FONT = "Arial";
const p = new pptxgen(); p.layout = "LAYOUT_16x9"; p.title = "MetroPT-3 anomaly detection";
const dims = n => R.dims[n];
function img(s, name, x, y, maxW, maxH) { const [w, h] = dims(name); const r = Math.min(maxW / w, maxH / h); const W = w * r, H = h * r;
  s.addImage({ path: FIG + name + ".png", x: x + (maxW - W) / 2, y: y + (maxH - H) / 2, w: W, h: H }); }
function title(s, t, sub) { s.background = { color: "FFFFFF" };
  s.addShape(p.ShapeType.rect, { x: 0, y: 0, w: 0.15, h: 5.625, fill: { color: NAVY }, line: { color: NAVY } });
  s.addText(t, { x: 0.45, y: 0.25, w: 9.1, h: 0.7, fontFace: FONT, fontSize: 26, bold: true, color: NAVY, margin: 0 });
  if (sub) s.addText(sub, { x: 0.45, y: 0.92, w: 9.1, h: 0.35, fontFace: FONT, fontSize: 13, color: GREY, margin: 0 }); }
const foot = (s, n) => s.addText(`Machine Intelligence I  |  MetroPT-3  |  ${n}`, { x: 0.45, y: 5.3, w: 9, h: 0.25, fontFace: FONT, fontSize: 9, color: "8C8C8C", margin: 0 });

// 1 Title
let s = p.addSlide(); s.background = { color: NAVY };
s.addText("Can an unsupervised detector flag air leaks in a metro compressor?", { x: 0.7, y: 1.2, w: 8.6, h: 1.4, fontFace: FONT, fontSize: 34, bold: true, color: "FFFFFF", margin: 0 });
s.addText("Isolation Forest vs a simple threshold rule on MetroPT-3", { x: 0.7, y: 2.7, w: 8.6, h: 0.5, fontFace: FONT, fontSize: 18, color: "D9E2F3", margin: 0 });
s.addText("Machine Intelligence I, GJU  |  Dr Sahar Qaadan\n[NAME 1] and [NAME 2]", { x: 0.7, y: 4.0, w: 8.6, h: 0.9, fontFace: FONT, fontSize: 14, color: "FFFFFF", margin: 0 });
s.addNotes(`Good morning. Our project asks one question: can a model that has only ever seen normal compressor behaviour tell us when a metro compressor develops an air leak? We compare an Isolation Forest with a very simple threshold rule on the real MetroPT-3 data. In the next eight minutes we show the data, the method, the results, our mistakes, and what the results do not prove.`);

// 2 Question
s = p.addSlide(); title(s, "The question and why it matters"); foot(s, 2);
s.addText([
  { text: "Compressed air runs braking and doors. An air leak makes the compressor work harder and can take the train out of service.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Our question:", options: { bold: true, color: NAVY, breakLine: true } },
  { text: "Can a detector trained only on normal operation flag the documented air leaks, and how does it compare with a simple threshold rule: detected leaks and false alarms per day?", options: { italic: true } }],
  { x: 0.45, y: 1.5, w: 5.3, h: 3.4, fontFace: FONT, fontSize: 17, color: "262626", margin: 0, valign: "top" });
s.addShape(p.ShapeType.rect, { x: 6.1, y: 1.5, w: 3.4, h: 2.1, fill: { color: LIGHT }, line: { color: "C9D3E6" } });
s.addText([{ text: "Detects, not predicts", options: { bold: true, color: ORG, fontSize: 16, breakLine: true } },
  { text: "An anomaly detector flags unusual behaviour. It does not by itself show advance warning of failures.", options: { fontSize: 14 } }],
  { x: 6.3, y: 1.7, w: 3.0, h: 1.7, fontFace: FONT, color: "262626", margin: 0, valign: "top" });
s.addNotes(`A compressor leak is a maintenance problem for a metro operator: the compressor runs more and more to keep the pressure up, and in the worst case the train must be taken out of service. Our question is written on the slide. Important: we say detect, not predict. An anomaly detector flags unusual behaviour. It does not by itself show that a failure can be seen in advance, and we will come back to this at the end.`);

// 3 Data
s = p.addSlide(); title(s, "Data: 10-second rows, 5-minute intervals"); foot(s, 3);
img(s, "fig01_week", 0.45, 1.35, 5.2, 3.8);
s.addText([
  { text: `${n0(DS.rows)} readings, Feb to Aug 2020`, options: { bullet: true, breakLine: true } },
  { text: "3 signals: TP2 pressure, motor current, oil temperature", options: { bullet: true, breakLine: true } },
  { text: "5-minute mean and std = 6 features", options: { bullet: true, breakLine: true } },
  { text: `${MI.absent_percent} % of intervals missing: dropped, never filled`, options: { bullet: true, breakLine: true } },
  { text: `${f1(fzTotal)} h of frozen logger values found`, options: { bullet: true, breakLine: true } },
  { text: "4 documented air leaks (UCI failure report)", options: { bullet: true } }],
  { x: 5.85, y: 1.45, w: 3.8, h: 3.6, fontFace: FONT, fontSize: 14, color: "262626", margin: 0, valign: "top", paraSpaceAfter: 6 });
s.addNotes(`The file has about one and a half million readings, one every ten seconds. We use three signals: TP2 pressure, motor current and oil temperature. We average them over five minutes and also take the standard deviation, so one interval is six numbers. The figure shows one normal week: the compressor switches between loaded and unloaded all the time. About seventeen percent of the five-minute intervals are missing. We drop them and never fill them. We also found hours where the signals are frozen at one value. The four leak windows come from the failure report on the UCI page.`);

// 4 Method
s = p.addSlide(); title(s, "Method: fit on early normal data, test once"); foot(s, 4);
const steps = ["5-min mean + std\n(6 features)", "Fit on train normal only\n1 Feb - 15 Mar", "Choose threshold on validation\n15 Mar - 17 Apr", "Test once\n17 Apr - 1 Sep (4 leaks)"];
steps.forEach((t, i) => { const x = 0.45 + i * 2.32; s.addShape(p.ShapeType.roundRect, { x, y: 1.4, w: 2.1, h: 0.95, fill: { color: i == 3 ? NAVY : LIGHT }, line: { color: "C9D3E6" }, rectRadius: 0.08 });
  s.addText(t, { x, y: 1.4, w: 2.1, h: 0.95, fontFace: FONT, fontSize: 11.5, bold: true, color: i == 3 ? "FFFFFF" : NAVY, align: "center", valign: "middle", margin: 4 });
  if (i < 3) s.addText(">", { x: x + 2.1, y: 1.65, w: 0.22, h: 0.4, fontFace: FONT, fontSize: 16, bold: true, color: GREY, align: "center", margin: 0 }); });
img(s, "fig03_split", 0.45, 2.5, 5.6, 2.1);
s.addText([
  { text: "A: threshold rule", options: { bold: true, color: ORG, breakLine: true } },
  { text: "largest |z| > k", options: { breakLine: true } },
  { text: "B: Isolation Forest", options: { bold: true, color: BLU, breakLine: true } },
  { text: "200 trees, seed 42", options: { breakLine: true } },
  { text: "Same alarm rule: 3 flagged intervals in a row", options: { bold: true, color: NAVY } }],
  { x: 6.3, y: 2.55, w: 3.3, h: 2.2, fontFace: FONT, fontSize: 13, color: "262626", margin: 0, valign: "top", paraSpaceAfter: 4 });
s.addNotes(`The split follows time, never random. Both models are fitted only on early normal data from February to mid March. We choose the thresholds on the next month, which has no documented failure, using a budget of at most one false alarm every five days. Then we evaluate once on the later months, which contain all four leaks. Model A flags an interval when any feature is more than k standard deviations from the training mean. Model B is an Isolation Forest. Both use the same alarm rule: three flagged five-minute intervals in a row. Failure labels are never an input.`);

// 5 Timeline
s = p.addSlide(); title(s, "Both models alarm in all four leak windows"); foot(s, 5);
img(s, "fig04_timeline_test", 0.35, 1.2, 6.3, 4.1);
s.addText([
  { text: "Red = documented leak", options: { breakLine: true, bullet: true } },
  { text: "Orange bars = Model A, blue = Model B", options: { breakLine: true, bullet: true } },
  { text: "During a leak TP2, current and oil temperature sit on a steady high plateau", options: { breakLine: true, bullet: true } },
  { text: "Alarms start at the report start, not before", options: { bullet: true, bold: true, color: ORG } }],
  { x: 6.8, y: 1.5, w: 2.85, h: 3.5, fontFace: FONT, fontSize: 13, color: "262626", margin: 0, valign: "top", paraSpaceAfter: 6 });
s.addNotes(`This is the whole test period. The red bands are the four documented leaks. In every leak the pressure, the current and the oil temperature stay on a steady high plateau instead of cycling. The orange and blue bars at the bottom are the alarms of Model A and Model B. Both models alarm inside all four leaks. But note that the alarms begin at the report start; we found no evidence of a warning ahead of time. There are also some alarms outside the red bands, which we look at on the next slides.`);

// 6 Results
s = p.addSlide(); title(s, "Results: the simplest rule is as good"); foot(s, 6);
const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: NAVY }, align: "center", fontFace: FONT, fontSize: 13 } });
const cell = (t, o = {}) => ({ text: String(t), options: { fontFace: FONT, fontSize: 13, align: "center", ...o } });
s.addTable([
  [hdr("Test period, 137 days"), hdr("TP2-mean rule"), hdr("Six-feature rule (A)"), hdr("Isolation Forest (B), 5 seeds")],
  [cell("Leaks detected", { align: "left", bold: true }), cell("4 of 4"), cell("4 of 4"), cell("4 of 4 (every seed)")],
  [cell("False alarms per day", { align: "left", bold: true }), cell(f3(SG.fa_per_day_mean)), cell(f3(SX.fa_per_day_mean)), cell(`${f3(IFm.fa_per_day_mean)} \u00B1 ${f3(IFm.fa_per_day_std)}`)],
  [cell("Interval precision", { align: "left", bold: true }), cell(f3(SG.precision_mean)), cell(f3(SX.precision_mean)), cell(`${f3(IFm.precision_mean)} \u00B1 ${f3(IFm.precision_std)}`)],
  [cell("Interval recall", { align: "left", bold: true }), cell(f3(SG.recall_mean)), cell(f3(SX.recall_mean)), cell(`${f3(IFm.recall_mean)} \u00B1 ${f3(IFm.recall_std)}`)],
  [cell("First alarm vs report start (min), A / B", { align: "left", bold: true }), cell("-"), cell(evA.map(e => Math.round(e.delay_h * 60)).join(", ")), cell(evB.map(e => Math.round(e.delay_h * 60)).join(", "))]],
  { x: 0.45, y: 1.4, w: 9.1, colW: [3.0, 1.7, 2.0, 2.4], rowH: 0.42, border: { type: "solid", color: "C9D3E6", pt: 1 } });
s.addText([{ text: "With 4 events the three detectors cannot be ranked. ", options: { bold: true, color: ORG } },
  { text: `Threshold changes matter more: k = 4.0 already loses one leak, k = 5 loses three.` }],
  { x: 0.45, y: 4.25, w: 9.1, h: 0.8, fontFace: FONT, fontSize: 15, color: "262626", margin: 0 });
s.addNotes(`Here are the numbers on the untouched test period. All three detectors, including the single-signal rule on the mean TP2, detect four of four leaks. Model A raises ${A.false_alarms_test} false alarms and Model B ${B.false_alarms_test}, about one false alarm every ${(137.2 / A.false_alarms_test).toFixed(1)} to ${(137.2 / B.false_alarms_test).toFixed(1)} days. Counted per day of monitored normal data the rates are ${(A.FA_per_monitored_day).toFixed(3)} and ${(B.FA_per_monitored_day).toFixed(3)}, against the validation budget of 0.2 per day. The last row shows the first alarm in minutes after the report start for the four leaks: zero to forty minutes, and Model B was ten minutes early on the last leak. With only four events the models cannot be ranked. What matters more is the threshold: with k equal to four one leak is already lost, and with k equal to five three leaks are lost.`);

// 7 Mistakes
s = p.addSlide(); title(s, "What the mistakes taught us"); foot(s, 7);
const cards = [
  ["Weakest leak (#3)", ORG, "Score only 0.18 above k. A stricter k = 4.0 loses it. Leaks are plateaus, so persistence (3 in a row) matters."],
  ["62-hour false alarm", BLU, "All three signals exactly constant: a frozen logger at a loaded value. Needs a data-quality check, not a repair crew."],
  ["Late alarm (#1)", NAVY, "Window opens on frozen idle data; leak signature starts at 00:25; 3-in-a-row rule gives the alarm at 00:40."]];
cards.forEach(([h, c, t], i) => { const x = 0.45 + i * 3.08;
  s.addShape(p.ShapeType.rect, { x, y: 1.35, w: 2.9, h: 0.12, fill: { color: c }, line: { color: c } });
  s.addShape(p.ShapeType.rect, { x, y: 1.47, w: 2.9, h: 2.55, fill: { color: LIGHT }, line: { color: "C9D3E6" } });
  s.addText(h, { x: x + 0.15, y: 1.6, w: 2.6, h: 0.5, fontFace: FONT, fontSize: 16, bold: true, color: c, margin: 0 });
  s.addText(t, { x: x + 0.15, y: 2.15, w: 2.6, h: 1.8, fontFace: FONT, fontSize: 14, color: "262626", margin: 0, valign: "top" }); });
s.addText("Also: a 21-hour false alarm on 19-20 May looks exactly like a documented leak, so the report list may be incomplete.", { x: 0.45, y: 4.3, w: 9.1, h: 0.6, fontFace: FONT, fontSize: 14, italic: true, color: GREY, margin: 0 });
s.addNotes(`We inspected three mistakes. First, the weakest leak, number three. Its score is only a little above our threshold, so a slightly stricter threshold loses it. Second, the longest false alarm lasted sixty-two hours. When we plotted it, all three signals were perfectly constant, so this is a frozen logger value and not a physical event. Third, the first leak was alarmed forty minutes late, because the report window opens on frozen idle data and our rule needs three flagged intervals in a row. We also found a twenty-one hour episode in May that looks just like a leak but is not in the report. That may mean the report list is incomplete.`);

// 8 Limits
s = p.addSlide(); title(s, "Limits and the evidence needed before practical use"); foot(s, 8);
s.addText([
  { text: "Limits", options: { bold: true, color: NAVY, fontSize: 17, breakLine: true } },
  { text: "Only 4 events, 1 machine: large uncertainty", options: { bullet: true, breakLine: true } },
  { text: "Thin margin: detection is fragile to the threshold", options: { bullet: true, breakLine: true } },
  { text: "Alarms start at the report start: no lead-time evidence", options: { bullet: true, breakLine: true } },
  { text: "Unreported unusual periods; summer drift in oil temperature", options: { bullet: true } }],
  { x: 0.45, y: 1.4, w: 4.4, h: 3.6, fontFace: FONT, fontSize: 14, color: "262626", margin: 0, valign: "top", paraSpaceAfter: 6 });
s.addText([
  { text: "Needed before real use", options: { bold: true, color: NAVY, fontSize: 17, breakLine: true } },
  { text: "Many more labelled failures, several trains and seasons", options: { bullet: true, breakLine: true } },
  { text: "Maintenance records to check unreported episodes", options: { bullet: true, breakLine: true } },
  { text: "Frozen-signal and missing-data checks", options: { bullet: true, breakLine: true } },
  { text: "Operator costs: missed leak vs inspection", options: { bullet: true } }],
  { x: 5.1, y: 1.4, w: 4.5, h: 3.6, fontFace: FONT, fontSize: 14, color: "262626", margin: 0, valign: "top", paraSpaceAfter: 6 });
s.addNotes(`Our limits are clear. We have only four events from one machine, so detecting four of four does not give a reliable detection rate on a new machine. The margin is thin. Our alarms start when the report starts, so we have no evidence of advance warning. Before practical use we would need many more labelled failures from several trains, maintenance records to check the unexplained episodes, a check for frozen or missing signals, and the real costs of a missed leak versus an unnecessary inspection.`);

// 9 Conclusion
s = p.addSlide(); title(s, "Conclusion"); foot(s, 9);
s.addText([
  { text: `Both models, trained only on normal data, flagged all 4 documented air leaks, with ${B.false_alarms_test} and ${A.false_alarms_test} false alarms in 137 days.`, options: { bullet: true, breakLine: true } },
  { text: "They detect a compressor that runs loaded almost without a break: high TP2, current and oil temperature.", options: { bullet: true, breakLine: true } },
  { text: "This is detection at the report time, not advance prediction.", options: { bullet: true, bold: true, color: ORG, breakLine: true } },
  { text: "Honest evaluation (time-ordered split, test once) matters more than the 4 of 4.", options: { bullet: true } }],
  { x: 0.45, y: 1.5, w: 9.1, h: 3.4, fontFace: FONT, fontSize: 18, color: "262626", margin: 0, valign: "top", paraSpaceAfter: 10 });
s.addNotes(`To conclude: trained only on normal data, both the threshold rule and the Isolation Forest flagged all four documented air leaks, with about one false alarm every ${(137.2 / A.false_alarms_test).toFixed(1)} to ${(137.2 / B.false_alarms_test).toFixed(1)} days. What they detect is a compressor that runs loaded almost continuously. We have shown detection at the time of the report, not advance prediction, and with four events we cannot claim more. The most important part of this project for us was the evaluation: a time-ordered split, fitting only on normal training data, and using the test period once. Thank you. We are happy to answer questions.`);

p.writeFile({ fileName: "/home/claude/proj/MetroPT3_Presentation.pptx" }).then(() => console.log("pptx written"));
