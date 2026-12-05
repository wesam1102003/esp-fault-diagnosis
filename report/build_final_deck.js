// Defense deck: Continual learning split benchmark on ESPset
const pptxgen = require("pptxgenjs");
const path = require("path");
// applyTheme writes the theme colours into the deck (from the pptx skill); optional, set APPLY_THEME=/path/to/apply_theme.js
const applyTheme = process.env.APPLY_THEME ? require(process.env.APPLY_THEME).applyTheme : async () => {};

const FIG = path.resolve(__dirname, "../results/figures");
const THEME = {
  name: "ESP Continual",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "17242E", lt1: "FFFFFF", dk2: "1F3A4D", lt2: "EEF3F6",
    accent1: "0F6E8C", accent2: "E3A21A", accent3: "2E9E6B", accent4: "C8453A",
    accent5: "6A4CE2", accent6: "8C8C8C", hlink: "0F6E8C", folHlink: "6A4CE2",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Multi-paradigm AI benchmark for ESP fault diagnosis";
const C = pres.SchemeColor;

// ---------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.3, w: 11.7, h: 1.6, fontSize: 40, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.1, w: 11.7, h: 3.4, fontSize: 18, color: "BFD3DE", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.6, w: 11.7, h: 1.3, fontSize: 36, bold: true, color: C.background1, valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.9, w: 11.7, h: 1.0, fontSize: 18, color: "BFD3DE" }, text: "" } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: "BFD3DE" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 28, bold: true, color: C.text1, valign: "middle" }, text: "" } },
    { text: { text: "ESP fault diagnosis: multi-paradigm benchmark", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: "6B7C87" } } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: "6B7C87" },
});

let secTitle = "";
function slide(master, title, notes) {
  const s = pres.addSlide({ masterName: master, sectionTitle: secTitle });
  if (title) s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function section(t) { secTitle = t; pres.addSection({ title: t }); }
function txt(s, text, o) { s.addText(text, Object.assign({ isTextBox: true, fontSize: 15, color: C.text1, valign: "top", margin: 0 }, o)); }
function bullets(s, items, o) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    Object.assign({ isTextBox: true, fontSize: 16, color: C.text1, valign: "top", paraSpaceAfter: 8, margin: 0 }, o));
}
function card(s, x, y, w, h, head, body, color) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.08, objectName: "card" });
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.28, w: 0.32, h: 0.32, fill: { color: color || C.accent1 }, line: { color: color || C.accent1 } });
  txt(s, head, { x: x + 0.7, y: y + 0.22, w: w - 0.9, h: 0.45, fontSize: 17, bold: true });
  txt(s, body, { x: x + 0.25, y: y + 0.8, w: w - 0.5, h: h - 0.95, fontSize: 14, color: "33454F" });
}
function stat(s, x, y, w, big, label, color) {
  txt(s, big, { x, y, w, h: 0.9, fontSize: 44, bold: true, color: color || C.accent1, fontFace: THEME.headFontFace });
  txt(s, label, { x, y: y + 0.9, w, h: 0.7, fontSize: 13, color: "4A5B66" });
}
function img(s, file, x, y, w, h) { s.addImage({ path: path.join(FIG, file), x, y, w, h }); }
const CHART_TXT = { catAxisLabelColor: "4A5B66", valAxisLabelColor: "4A5B66", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, dataLabelFontSize: 10, legendFontSize: 11 };

// ================= 1. Title
section("Opening");
let s = slide("TITLE_DARK", null, "Opening. This part of the project continues the team's continual-learning (CL) module. It implements every split protocol in the supervisor's rules table, P1 to P7, adds two protocols we propose, and benchmarks 16 methods with honest, leakage-free evaluation.");
s.addText("Multi-paradigm AI for ESP fault diagnosis", { placeholder: "title" });
s.addText("Leakage-free splits P1–P8, continual learning, few-shot TEML, MLOps profiling, FastAPI service and control room\nGraduation project: Multi-Paradigm AI for ESP fault diagnosis · December 2026", { placeholder: "body" });

// ================= 2. At a glance
s = slide("CONTENT", "What this part of the project delivers",
  "Four numbers to remember. Nine split protocols were implemented (P1 to P8 plus P2R; P6 is documented as dropped). Sixteen CL methods and bounds were compared. About 6,300 training runs were performed in total, 1,272 of them for tuning. Zero test pumps were ever used for any choice, which is the core of the honesty claim.");
stat(s, 0.7, 1.6, 2.8, "9", "split protocols (P1–P8 + P2R), P6 documented as dropped");
stat(s, 3.8, 1.6, 2.8, "16", "continual-learning methods and bounds, 3 of them new here");
stat(s, 6.9, 1.6, 2.8, "≈6,300", "real training runs: 1,272 for tuning, ≈5,000 for testing");
stat(s, 10.0, 1.6, 2.8, "0", "choices made on test pumps: tuning used validation pumps only", C.accent3);
card(s, 0.7, 4.0, 3.8, 2.6, "Honest benchmark", "Pump-isolated splits, NaN-masked recall for absent classes, 3 seeds, pooled LOPO metrics.");
card(s, 4.75, 4.0, 3.8, 2.6, "Better CL results", "iCaRL: macro-F1 0.679 on unseen pumps (team's earlier best 0.567) and 85% Misalignment recall.", C.accent3);
card(s, 8.8, 4.0, 3.8, 2.6, "Biggest practical gain", "5 labelled samples per class from a new pump: 91.2% accuracy, macro-F1 0.782.", C.accent2);

// ================= 3. Data
section("Problem and data");
s = slide("CONTENT", "ESPset: 6,032 spectra from 11 pumps, and one fault lives on only 2 of them",
  "Explain the table of pumps by class. Normal is 80 percent of samples. Misalignment has 70 samples and exists only on pumps 4 and 9. That single fact drives the whole split design: any fold that tests Misalignment trains it from the other pump only. There are no timestamps, so a temporal protocol is impossible.");
img(s, "fig_dataset.png", 0.6, 1.4, 6.6, 4.27);
stat(s, 7.8, 1.5, 2.4, "68.6 : 1", "Normal vs Misalignment", C.accent4);
stat(s, 10.4, 1.5, 2.4, "2", "pumps carry Misalignment (4 and 9)", C.accent4);
stat(s, 7.8, 3.5, 2.4, "11", "pumps: the true sample size for generalisation");
stat(s, 10.4, 3.5, 2.4, "0", "timestamps, so no temporal split");
txt(s, "Spectrum: 12,103 order-normalised bins; 1X = bin 3003, 2X = bin 6006.", { x: 7.8, y: 5.6, w: 5, h: 0.6, fontSize: 13, color: "4A5B66" });

// ================= 4. Scenario
s = slide("CONTENT", "The continual scenario: faults arrive one stage at a time",
  "Scenario S1 is kept from the team so results stay comparable. After each stage the model must recognise every class seen so far, without retraining on all old data. Replay methods may keep at most 200 stored samples in total.");
const stages = [["Stage 0", "Normal · Unbalance · Faulty sensor", "learn normal operation and common faults"],
  ["Stage 1", "Rubbing", "a new fault type appears"], ["Stage 2", "Misalignment", "the rarest fault arrives last, with few samples"]];
stages.forEach((st, i) => {
  const x = 0.7 + i * 4.2;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.8, w: 3.6, h: 2.4, fill: { color: i === 2 ? C.accent4 : C.accent1 }, line: { color: i === 2 ? C.accent4 : C.accent1 }, rectRadius: 0.1 });
  txt(s, st[0], { x: x + 0.3, y: 2.0, w: 3.0, h: 0.5, fontSize: 16, color: C.background1, bold: true });
  txt(s, st[1], { x: x + 0.3, y: 2.5, w: 3.0, h: 0.8, fontSize: 20, color: C.background1, bold: true, fontFace: THEME.headFontFace });
  txt(s, st[2], { x: x + 0.3, y: 3.4, w: 3.0, h: 0.7, fontSize: 13, color: C.background1 });
  if (i < 2) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 3.65, y: 2.8, w: 0.5, h: 0.4, fill: { color: C.accent2 }, line: { color: C.accent2 } });
});
bullets(s, ["Evaluated after every stage on all classes seen so far, giving the R matrix, BWT and forgetting",
  "Memory budget M = 200 samples in total for every replay method (sweep 50–1000)",
  "Primary metric macro-F1, plus balanced accuracy, Normal false-alarm rate and per-class recall"], { x: 0.7, y: 4.7, w: 12, h: 1.8 });

// ================= 5. Rules table
section("Split protocols");
s = slide("CONTENT", "Every protocol in the supervisor's table, implemented with its hard rule",
  "Walk the table row by row. Every rule in the supervisor's table is enforced in code. We added P2R and P8, and a pump-baseline normalisation mode inside P7.");
const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } });
const rows = [
  [hdr("Protocol"), hdr("Hard rule (supervisor)"), hdr("How we implemented it"), hdr("Status")],
  ["P1 Stratified random 5-fold", "Upper-bound reference showing the leak", "Shuffled rows; labelled 'leaky' in every table", "Run"],
  ["P2 Stratified group K-fold", "Pumps 4 and 9 placed so test folds contain Misalignment", "4 fixed pump groups; 4 and 9 in separate test folds; 1 validation pump", "Run (primary)"],
  ["P3 Leave-one-pump-out", "Absent-class recall = NaN, never 0 or 1", "11 folds; NaN-masked per pump; pooled headline", "Run"],
  ["P4 Leave-K-pumps-out", "Every fold contains minority classes", "K = 3, 10 repeats; each test set has a Misalignment pump and ≥3 classes", "Run"],
  ["P5 Low-data fractions", "10 / 25 / 50 % inside training pumps", "Stratified per (pump, class), ≥1 sample kept", "Run"],
  ["P6 Temporal", "Dropped: no timestamps", "Not run (would equal a random split)", "Dropped"],
  ["P7 Per-pump calibration", "Few-shot adaptation on the target pump", "LOPO + 5 shots/class; 3 modes incl. pump-baseline normalisation", "Run"],
  ["P2R, P8 (proposed)", "–", "Random constrained partitions; Misalignment-pump folds", "Run"],
];
s.addTable(rows, { x: 0.6, y: 1.35, w: 12.1, colW: [2.6, 3.4, 4.6, 1.5], fontSize: 12, fontFace: THEME.bodyFontFace, color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "D5DEE3" }, rowH: 0.55, valign: "middle" });

// ================= 6. Leak
s = slide("CONTENT", "P1 shows the leak: random splits inflate every method",
  "Red bars are P1. Joint LightGBM drops from 0.91 to about 0.66–0.70 once the test pump is unseen. The leak is largest for the joint learners and smaller for the balanced CL learners. P1 is therefore never used to choose a method.");
img(s, "fig_leakage_gap.png", 0.6, 1.35, 8.4, 3.69);
card(s, 9.3, 1.4, 3.4, 2.4, "Size of the leak", "Joint LightGBM 0.912 → 0.661 (P2)\nJoint MLP 0.866 → 0.596\niCaRL 0.694 → 0.665", C.accent4);
card(s, 9.3, 4.0, 3.4, 2.4, "Why", "Healthy pumps have fingerprints. A random split lets the model recognise the pump, not the fault.");
txt(s, "Macro-F1 pooled over folds, mean ± std over 3 seeds.", { x: 0.6, y: 5.2, w: 8.4, h: 0.4, fontSize: 12, color: "6B7C87" });

// ================= 7. P2 / P3 / P4 design
s = slide("CONTENT", "P2, P3 and P4 keep every test pump unseen",
  "Red cells are test pumps and amber cells are the validation pump. In P2, pumps 4 and 9 are in different test folds, so two folds test Misalignment. In P3 each pump is held out once. In P4, ten 3-pump test sets were drawn and kept only if they contain a Misalignment pump and at least three classes.");
img(s, "fig_split_design.png", 0.6, 1.4, 12.1, 4.29);
txt(s, "Validation pump = the non-Misalignment training pump with the most classes. It is used only for tuning, never trained on.", { x: 0.6, y: 5.95, w: 12, h: 0.5, fontSize: 14, color: "33454F" });

// ================= 8. P2R
s = slide("CONTENT", "Proposed P2R: does the choice of pump partition matter?",
  "P2 uses one fixed partition. P2R draws five random partitions with the same constraint, which gives 20 folds. The spread across partitions is 0.02 to 0.05 macro-F1 and the ranking stays the same, so P2 numbers carry about plus or minus 0.03 of partition uncertainty.");
img(s, "fig_p2r_spread.png", 0.6, 1.4, 8.6, 3.9);
card(s, 9.5, 1.4, 3.2, 2.2, "Result", "Spread across partitions: 0.02–0.05 macro-F1. Ranking stable.", C.accent3);
card(s, 9.5, 3.8, 3.2, 2.2, "Use", "Read P2 numbers as ±0.03. Report P2R as a robustness check.");

// ================= 9. P3 masking
s = slide("CONTENT", "P3 leave-one-pump-out: absent classes are NaN, never 0 or 1",
  "Here is iCaRL per held-out pump. Where a pump never had a class, recall is 0 over 0, which is undefined, so we store NaN. Imputing 0 would punish the model for a class that is not there, and imputing 1 would reward it. Headline LOPO numbers pool the predictions over all 11 folds so every class is defined.");
const pr = [[hdr("Held-out pump"), hdr("Unbalance"), hdr("Faulty sensor"), hdr("Rubbing"), hdr("Misalignment"), hdr("Macro-F1")],
  ["0", "0.967", "NaN", "NaN", "NaN", "0.889"], ["1", "1.000", "0.841", "0.913", "NaN", "0.759"],
  ["4", "0.761", "0.767", "0.762", "0.808", "0.553"], ["7", "1.000", "NaN", "NaN", "NaN", "0.800"],
  ["9", "0.945", "NaN", "0.061", "0.981", "0.542"], ["10", "0.000", "NaN", "0.064", "NaN", "0.348"]];
s.addTable(pr, { x: 0.6, y: 1.5, w: 7.4, fontSize: 13, color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "D5DEE3" }, rowH: 0.5, align: "center" });
txt(s, "iCaRL, mean of 3 seeds. Full table: lopo_per_pump.md", { x: 0.6, y: 5.2, w: 7.4, h: 0.4, fontSize: 12, color: "6B7C87" });
card(s, 8.4, 1.5, 4.3, 2.3, "Rule applied", "9 of 11 pumps have no Misalignment, so their Misalignment recall is NaN. Fold macro-scores average only over the classes present.", C.accent2);
card(s, 8.4, 4.0, 4.3, 2.3, "Hardest pump: 10", "Only 7 Unbalance samples and an unusual healthy spectrum. Every method scores about 0.30–0.35 there.", C.accent4);

// ================= 10. P5 + P6
s = slide("CONTENT", "P5 low data: memory-based CL degrades least; P6 is dropped",
  "With only 10 percent of the training-pump data, GDumb, iCaRL and Replay-LGBM keep macro-F1 around 0.59 to 0.62, which beats the joint MLP at 0.44. P6 was dropped because ESPset has no timestamps; a past/future split would just be another random split with the P1 leak.");
img(s, "fig_p5_lowdata.png", 0.6, 1.35, 6.9, 4.24);
card(s, 7.9, 1.4, 4.8, 2.3, "P5 at 10 % of the data", "GDumb 0.616 · iCaRL 0.604 · Replay-LGBM 0.589\nJoint LightGBM 0.575 · Joint MLP 0.444", C.accent3);
card(s, 7.9, 3.9, 4.8, 2.3, "P6 temporal: dropped", "No timestamps and no serial autocorrelation. A past/future split would be a random split with the same leak as P1.", C.accent6);

// ================= 11. P7 design
s = slide("CONTENT", "P7: calibrate on 5 labelled samples from the new pump",
  "The protocol mirrors commissioning: a new pump first runs healthy, and a technician can label a handful of events. The calibration rows come from the target pump and never overlap its test rows. Pump-baseline normalisation is our proposal: it removes the pump fingerprint using only the five Normal calibration samples.");
const flow = [["Train", "continual stages on 10 pumps"], ["Calibrate", "5 labelled samples per class from the new pump"], ["Normalise", "subtract the median of its 5 Normal samples (pbn)"], ["Update", "add shots to memory / class statistics"], ["Test", "the rest of that pump"]];
flow.forEach((f, i) => {
  const x = 0.6 + i * 2.5;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 2.2, h: 1.9, fill: { color: i === 4 ? C.accent4 : C.accent1 }, line: { color: i === 4 ? C.accent4 : C.accent1 }, rectRadius: 0.1 });
  txt(s, f[0], { x: x + 0.2, y: 1.75, w: 1.8, h: 0.5, fontSize: 18, bold: true, color: C.background1 });
  txt(s, f[1], { x: x + 0.2, y: 2.3, w: 1.8, h: 1.1, fontSize: 13, color: C.background1 });
});
bullets(s, ["Three modes compared on identical test rows: none · pbn · pbn + few-shot",
  "Calibration rows ⟂ test rows; classes with ≤10 samples give at most half to calibration",
  "Realistic: a new pump runs healthy at commissioning, and a technician labels a few events"], { x: 0.6, y: 4.0, w: 12, h: 2.2 });

// ================= 12. P8
s = slide("CONTENT", "Proposed P8: does Misalignment transfer from one pump to the other?",
  "Pump 4 test means Misalignment was learned only from pump 9's 18 samples. Joint learners mostly miss it; the CL prototype methods catch about 81 percent. This is where continual learning clearly beats the classical approach.");
s.addChart(pres.charts.BAR, [
  { name: "Test pump 4 (trained on pump 9)", labels: ["Joint MLP", "Joint LightGBM", "GDumb", "Replay-LGBM", "iCaRL", "SLDA"], values: [0.038, 0.327, 0.699, 0.724, 0.808, 0.808] },
  { name: "Test pump 9 (trained on pump 4)", labels: ["Joint MLP", "Joint LightGBM", "GDumb", "Replay-LGBM", "iCaRL", "SLDA"], values: [0.704, 0.852, 0.963, 1.0, 0.981, 1.0] },
], Object.assign({ x: 0.6, y: 1.35, w: 8.4, h: 5.3, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent4, HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMaxVal: 1.1, valAxisMinVal: 0, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", showTitle: true, title: "Misalignment recall on the held-out Misalignment pump", titleFontSize: 13, titleColor: "33454F", valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, dataLabelColor: "33454F" }, CHART_TXT));
card(s, 9.4, 1.5, 3.3, 2.4, "Finding", "Learning Misalignment in its own stage, with balanced prototypes, transfers to a new pump: about 81% vs 4–33%.", C.accent3);
card(s, 9.4, 4.1, 3.3, 2.4, "Caveat", "Only two such pumps exist. Overall macro-F1 on them is still 0.5–0.6.", C.accent2);

// ================= 13. Methods
section("Methods and fairness");
s = slide("CONTENT", "16 methods, one budget, one backbone",
  "Every neural method uses the same MLP and the same 200-sample memory. Three methods are new to the team's benchmark: SLDA, which stores class statistics and no samples; ER with balanced head fine-tuning; and Replay-LGBM, which replays into a tree learner. Imbalance is handled at three levels: the loss, the memory, and the decision rule.");
const mrows = [[hdr("Family"), hdr("Methods"), hdr("Memory")],
  ["Bounds / reference", "Joint MLP, Cumulative, Finetune, Joint LightGBM", "– / all / 0 / all"],
  ["Replay", "ER, ER-CB, ER-ACE, ER-ACE-CB, DER++, GDumb, ER-CB-BFT (new)", "200 samples"],
  ["Replay + prototypes", "iCaRL (herding, distillation, nearest mean)", "200 samples"],
  ["Statistics only", "SLDA (new): streaming class means + 1 covariance", "no samples"],
  ["Replay + trees", "Replay-LGBM (new): GDumb with LightGBM", "200 samples"],
  ["Regularisation", "EWC (online), LwF", "0"]];
s.addTable(mrows, { x: 0.6, y: 1.4, w: 7.6, colW: [2.0, 4.1, 1.5], fontSize: 13, color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "D5DEE3" }, rowH: 0.55 });
card(s, 8.6, 1.4, 4.1, 2.45, "Imbalance handling", "Loss: CE · weighted CE · focal · balanced softmax\nMemory: class-balanced\nDecision: nearest mean / LDA with equal priors", C.accent2);
card(s, 8.6, 4.05, 4.1, 2.45, "Features (+0.09 to +0.12)", "7 provided + 38 spectrum features: harmonics 0.5X–4X, noise floors, 2X/1X ratio, spectral shape.", C.accent3);

// ================= 14. Tuning honesty
s = slide("CONTENT", "Every choice was made on validation pumps, never on test pumps",
  "This is the honesty slide. 1,272 tuning runs were scored only on the validation pump of each P2 fold. The configuration was frozen before any test run. When the test results later suggested a better loss for the joint bounds, we did not switch, because that would have been tuning on test.");
stat(s, 0.7, 1.6, 3.0, "1,272", "tuning runs on validation pumps");
stat(s, 4.0, 1.6, 3.0, "12", "configurations per method (steps × epochs × loss)");
stat(s, 7.3, 1.6, 3.0, "3", "seeds for every main protocol");
stat(s, 10.4, 1.6, 2.5, "0", "test-set decisions", C.accent3);
bullets(s, ["Scalers fit on stage-0 training rows only (later data does not exist yet)",
  "Leakage checks in code for every fold: no pump in both train/val and test",
  "Known blind spot, kept visible: validation pumps have no Misalignment, so tuning cannot reward it",
  "Raw per-run predictions saved, so every metric can be recomputed"], { x: 0.7, y: 3.9, w: 12, h: 2.6 });

// ================= 15. Headline chart
section("Results");
s = slide("CONTENT", "On unseen pumps, iCaRL and SLDA match the joint models on macro-F1",
  "P3 leave-one-pump-out, pooled, mean of three seeds. Joint LightGBM is trained on all classes at once, so it is a reference rather than a continual method. iCaRL reaches 0.679 macro-F1 and SLDA 0.667, close to the 0.697 reference. On balanced accuracy, the CL methods are clearly ahead.");
const mlab = ["Joint LightGBM*", "iCaRL", "SLDA", "Joint MLP*", "Cumulative*", "GDumb", "Replay-LGBM", "ER-CB-BFT", "ER-ACE", "Finetune", "EWC", "ER"];
s.addChart(pres.charts.BAR, [
  { name: "Macro-F1", labels: mlab, values: [0.697, 0.679, 0.667, 0.662, 0.636, 0.628, 0.625, 0.619, 0.499, 0.444, 0.409, 0.407] },
  { name: "Balanced accuracy", labels: mlab, values: [0.714, 0.838, 0.797, 0.633, 0.613, 0.790, 0.791, 0.765, 0.530, 0.501, 0.523, 0.356] },
], Object.assign({ x: 0.6, y: 1.3, w: 12.1, h: 5.0, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.accent1, HEX.accent2], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t", valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, dataLabelColor: "33454F", dataLabelFontSize: 9 }, CHART_TXT));
txt(s, "* not continual: trained with all classes / all past data. P3 LOPO, pooled over 11 folds, mean of 3 seeds.", { x: 0.6, y: 6.4, w: 12, h: 0.4, fontSize: 12, color: "6B7C87" });

// ================= 16. Rare faults
s = slide("CONTENT", "The trade-off: joint models raise fewer false alarms, CL models catch the rare faults",
  "Each dot is a method. Joint models sit low because they miss Misalignment. iCaRL and SLDA sit at the top right: high macro-F1 and about 85 percent Misalignment recall. The price is a higher Normal false-alarm rate, 15 to 16 percent against 7 percent.");
img(s, "fig_pareto_P3.png", 0.6, 1.3, 6.6, 4.88);
const rr = [[hdr("P3"), hdr("Accuracy"), hdr("Normal FPR"), hdr("Rubbing"), hdr("Misalign.")],
  ["Joint LightGBM", "0.899", "0.066", "0.471", "0.462"], ["iCaRL", "0.843", "0.161", "0.667", "0.852"],
  ["SLDA", "0.840", "0.149", "0.807", "0.857"], ["GDumb", "0.790", "0.218", "0.741", "0.767"]];
s.addTable(rr, { x: 7.5, y: 1.5, w: 5.2, colW: [1.6, 0.9, 0.9, 0.9, 0.9], fontSize: 12, color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "D5DEE3" }, rowH: 0.5, align: "center" });
txt(s, "Accuracy alone would pick the joint model; macro-F1 and balanced accuracy show what it misses.", { x: 7.5, y: 4.4, w: 5.2, h: 1.0, fontSize: 15, color: "33454F" });

// ================= 17. Forgetting
s = slide("CONTENT", "Forgetting: replay with prototypes keeps every stage",
  "R matrix: rows are 'after stage i', columns are stage j's classes. Finetune looks stable only because it never learns the new classes. When forced to learn, it collapses to macro-F1 0.005. ER forgets the old classes. iCaRL and Replay-LGBM keep stage 0 at 0.82 while reaching 0.88 to 0.89 on Misalignment.");
img(s, "fig_rmatrix_P2.png", 0.6, 1.4, 12.1, 3.43);
card(s, 0.6, 5.0, 5.9, 1.6, "Regularisation fails", "EWC, LwF, Finetune: either never learn the new fault, or forget everything else (BWT −0.92).", C.accent4);
card(s, 6.8, 5.0, 5.9, 1.6, "Lowest forgetting", "iCaRL forgetting 0.022, SLDA 0.040, Cumulative bound 0.037 (P3).", C.accent3);

// ================= 18. P7 results
s = slide("CONTENT", "P7: five labelled samples per class lift accuracy above 91%",
  "Same test rows in all three modes. With calibration, joint LightGBM reaches macro-F1 0.782 and 91.2 percent accuracy, and the Cumulative bound reaches 0.753. Among bounded-memory CL methods, SLDA is best at 0.696 with 87 percent Misalignment recall. Pump normalisation alone helps SLDA and Replay-LGBM but hurts iCaRL and GDumb; we report that as observed.");
img(s, "fig_p7_calibration.png", 0.6, 1.3, 8.4, 3.69);
stat(s, 9.4, 1.4, 3.3, "0.782", "macro-F1, Joint LightGBM + calibration (was 0.675)", C.accent3);
stat(s, 9.4, 3.1, 3.3, "91.2 %", "accuracy on the new pump", C.accent3);
stat(s, 9.4, 4.8, 3.3, "0.696", "SLDA + calibration (best CL, no stored samples)");

// ================= 19. Ablations
s = slide("CONTENT", "Memory budget and imbalance handling",
  "Left: iCaRL is almost insensitive to memory and works with 50 samples. GDumb and Replay-LGBM need about 500. Reservoir ER stays poor because its memory follows the 80 percent Normal prior. Right: for joint training every imbalance-aware loss lifts Misalignment recall from 0.23 to 0.60 to 0.73. For replay and prototype methods the loss matters little, because the balanced memory and the decision rule already handle imbalance.");
s.addChart(pres.charts.LINE, [
  { name: "iCaRL", labels: ["50", "100", "200", "500", "1000"], values: [0.671, 0.674, 0.679, 0.681, 0.700] },
  { name: "GDumb", labels: ["50", "100", "200", "500", "1000"], values: [0.575, 0.594, 0.628, 0.696, 0.680] },
  { name: "Replay-LGBM", labels: ["50", "100", "200", "500", "1000"], values: [0.583, 0.596, 0.625, 0.665, 0.667] },
  { name: "ER", labels: ["50", "100", "200", "500", "1000"], values: [0.216, 0.274, 0.407, 0.471, 0.441] },
], Object.assign({ x: 0.6, y: 1.3, w: 6.2, h: 5.1, chartColors: [HEX.accent5, HEX.accent1, HEX.accent3, HEX.accent6], lineSize: 2, lineDataSymbolSize: 7, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", showTitle: true, title: "Macro-F1 (P3) vs memory M", titleFontSize: 13, titleColor: "33454F", valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" } }, CHART_TXT));
s.addChart(pres.charts.BAR, [
  { name: "Misalignment recall", labels: ["CE", "weighted CE", "focal", "balanced softmax"], values: [0.229, 0.600, 0.629, 0.729] },
], Object.assign({ x: 7.1, y: 1.3, w: 5.6, h: 5.1, barDir: "col", chartColors: [HEX.accent4], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: false, showTitle: true, title: "Joint MLP on P3: loss vs Misalignment recall", titleFontSize: 13, titleColor: "33454F", valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, dataLabelColor: "33454F" }, CHART_TXT));

// ================= 20. vs team
s = slide("CONTENT", "Compared with the team's earlier continual-learning results",
  "Same dataset, same scenario, same protocol family. The gains come from the spectrum features, per-method tuning on validation pumps, and correct metric masking, not from looking at test pumps.");
const tr = [[hdr("Leave-one-pump-out"), hdr("Team (earlier)"), hdr("This work"), hdr("Change")],
  ["Best CL macro-F1", "0.567 (iCaRL)", "0.679 (iCaRL)", "+0.112"],
  ["Best CL Misalignment recall", "0.76 (GDumb)", "0.857 (SLDA) / 0.852 (iCaRL)", "+0.09"],
  ["Joint neural bound", "0.671", "0.662 (MLP) / 0.697 (LightGBM)", "≈ / +0.03"],
  ["Classical reference (7 features)", "0.727 (XGBoost)", "0.728 (LightGBM, A only)", "reproduced"],
  ["Protocols run", "LOPO (+ P2 table)", "P1–P5, P7, P2R, P8", "+6"],
  ["Seeds", "5 (LOPO)", "3 per protocol", "–"]];
s.addTable(tr, { x: 0.6, y: 1.5, w: 12.1, colW: [3.4, 2.6, 4.1, 2.0], fontSize: 14, color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "D5DEE3" }, rowH: 0.6 });

// ================= 21. Limitations
s = slide("CONTENT", "Limits we state openly",
  "Say these before the examiners ask. They do not change the conclusions, but they bound them.");
card(s, 0.6, 1.4, 3.9, 2.4, "Validation blind spot", "Validation pumps have no Misalignment, so tuning cannot reward it (ER-ACE never predicts it).", C.accent2);
card(s, 4.7, 1.4, 3.9, 2.4, "One class order", "Scenario S1 only. Other arrival orders may rank methods differently.", C.accent2);
card(s, 8.8, 1.4, 3.9, 2.4, "Only 2 Misalignment pumps", "P8 rests on 70 samples from 2 machines.", C.accent2);
card(s, 0.6, 4.1, 3.9, 2.4, "Seeds", "Main protocols use 3 seeds; P7 and the ablations use 1.", C.accent6);
card(s, 4.7, 4.1, 3.9, 2.4, "Partition noise", "About ±0.03 macro-F1 from the pump partition (P2R).", C.accent6);
card(s, 8.8, 4.1, 3.9, 2.4, "float16 spectrum", "Stored at ≤0.14% relative error to move it off the laptop.", C.accent6);

eval(require("fs").readFileSync(path.join(__dirname, "deck_extra.js"), "utf8"));

// ================= Conclusions
section("Conclusions");
s = slide("TITLE_DARK", null, "Close with the four takeaways and the recommendation. Leave the backup tables in the report for questions.");
s.addText("Conclusions", { placeholder: "title" });
s.addText([
  { text: "1. The split decides the score: report P3/P2; P1 only as the leak.", options: { breakLine: true } },
  { text: "2. iCaRL and SLDA learn faults one by one and still match the joint models on unseen pumps (0.68), catching 85% of Misalignment.", options: { breakLine: true } },
  { text: "3. Five labelled samples from a new pump give 91% accuracy and macro-F1 0.78.", options: { breakLine: true } },
  { text: "4. Trees lead overall (macro-F1 0.73); in the few-shot study LightGBM + 5 shots reaches 0.83. The paper's IIO loss underperformed the prototype loss on ESPset, reported as found.", options: { breakLine: true } },
  { text: "5. Every model is served through ONNX + FastAPI and shown live in the control room." },
], { placeholder: "body", fontSize: 18, paraSpaceAfter: 8 });

(async () => {
  const out = path.join(__dirname, "ESP_MultiParadigm_Final_Defense.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
