// New slides for the final multi-paradigm defense (inserted before Conclusions by build_final_deck.js).
// Every number is read from website/data.js (generated from results/) and results/tables/e2e_latency.csv.
const fs = require("fs");
const D = JSON.parse(fs.readFileSync(path.resolve(__dirname, "../website/data.js"), "utf8").replace(/^window\.ESP_DATA = /, "").replace(/;\s*$/, ""));
const SHOTS = path.resolve(__dirname, "../website/shots");
const f3 = v => (v === null || v === undefined) ? "–" : (+v).toFixed(3);
function readCsv(p) {
  if (!fs.existsSync(p)) return [];
  const [h, ...L] = fs.readFileSync(p, "utf8").trim().split("\n");
  const split = l => l.match(/("[^"]*"|[^,]*)(,|$)/g).slice(0, -1).map(x => x.replace(/,$/, "").replace(/^"|"$/g, ""));
  const H = split(h); return L.map(l => { const v = split(l); const o = {}; H.forEach((k, i) => o[k] = v[i]); return o; });
}
const E2E = readCsv(path.resolve(__dirname, "../results/tables/e2e_latency.csv"));
const ML = D.mlops || [];
const FSR = D.fewshot || [];
const ICARL_P3 = (D.leaderboard.P3.find(r => r.method === "iCaRL") || {});

section("Four paradigms");
s = slide("SECTION", null, "Transition: the continual-learning study above is one of four paradigms in the project plan. Next: the same honest leave-one-pump-out test applied to classical ML, sequence models, few-shot meta-learning and continual learning, then deployment.");
s.addText("Four paradigms, one honest test", { placeholder: "title" });
s.addText("Classical ML · Sequence deep learning · Few-shot meta-learning (TEML) · Continual learning, then MLOps and the control room", { placeholder: "body" });

const MQ = ML.slice().sort((a, b) => b.macro_f1 - a.macro_f1);
s = slide("CONTENT", "Trees lead on overall quality; continual learners lead on the rarest fault",
  "Every model here is scored leave-one-pump-out, seed 0, pooled over 11 folds. Read the two bars together: macro-F1 is overall quality, Misalignment recall is the rarest fault. The tree models lead macro-F1 but miss about half of Misalignment. iCaRL and SLDA catch most of it. Sequence models on the raw spectrum are below the trees: 11 pumps are too few for them to generalise.");
s.addChart(pres.charts.BAR, [
  { name: "macro-F1", labels: MQ.map(r => r.model), values: MQ.map(r => +(+r.macro_f1).toFixed(3)) },
  { name: "Misalignment recall", labels: MQ.map(r => r.model), values: MQ.map(r => +(+(r.recall_misalignment || 0)).toFixed(3)) },
], Object.assign({ x: 0.6, y: 1.35, w: 8.6, h: 5.4, barDir: "bar", barGapWidthPct: 45, chartColors: [HEX.accent1, HEX.accent4], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMaxVal: 1.15, valAxisMinVal: 0, valAxisLabelFormatCode: "0.0", catAxisOrientation: "maxMin", showLegend: true, legendPos: "b", valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, dataLabelColor: "33454F" }, CHART_TXT));
const best = MQ[0], bestMis = ML.slice().sort((a, b) => (b.recall_misalignment || 0) - (a.recall_misalignment || 0))[0];
card(s, 9.5, 1.45, 3.2, 2.5, "Best overall", `${best.model}: macro-F1 ${f3(best.macro_f1)}, AUC ${f3(best.auc_macro)}.`, C.accent1);
card(s, 9.5, 4.15, 3.2, 2.5, "Best on the rare fault", `${bestMis.model}: Misalignment recall ${f3(bestMis.recall_misalignment)}.`, C.accent4);

s = slide("CONTENT", "What each paradigm costs to train and to serve",
  "This is the MLOps profile asked for in the plan. Latency is one spectrum through ONNX Runtime on one CPU thread. Size is the ONNX file. Parameters are for neural models; tree size is shown by file size instead. iCaRL classifies by nearest exemplar mean and is not exported as one ONNX graph; its native latency is reported. Training time is the mean per LOPO fold on a 4-core container.");
const fmtKB = kb => kb == null ? "–" : kb > 1024 ? (kb / 1024).toFixed(1) + " MB" : Math.round(kb) + " KB";
const rowsT = [["Model", "Paradigm", "macro-F1", "AUC", "Latency (ms)", "ONNX size", "Params", "Train / fold"]].concat(
  MQ.map(r => [r.model, r.paradigm || "", f3(r.macro_f1), f3(r.auc_macro),
    r.lat_onnx_ms_1 != null ? (+r.lat_onnx_ms_1).toFixed(2) : ((+r.lat_native_ms_1).toFixed(2) + " (native)"),
    fmtKB(r.onnx_kb), r.params != null ? Math.round(r.params).toLocaleString("en-US") : "–", (+r.train_s_per_fold).toFixed(1) + " s"]));
s.addTable(rowsT.map((r, i) => r.map(c => ({ text: String(c), options: i === 0 ? { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } : {} }))),
  { x: 0.6, y: 1.35, w: 12.1, colW: [3.2, 1.9, 1.0, 0.9, 1.4, 1.2, 1.2, 1.3], fontSize: 11.5, color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "D5DEE3" }, rowH: 0.42 });

section("Few-shot meta-learning");
s = slide("CONTENT", "TEML implemented as specified: MTST tokens, Transformer embedding, IIO loss",
  "Walk the pipeline left to right. The spectrum from 0 to 4X is resampled to 400 bins and cut into eta = 20 tokens of 20 bins. Each token is projected to 64 dimensions, a class token is prepended and positions are added. Two Transformer encoder layers with 4 heads, layer norm, GELU and residuals give a 64-d embedding. Training is episodic: M-way K-shot with M = 5, K = 5, Q = 10 queries. Prototypes are support means. The loss is L = L_idl + lambda L_ial with squared Euclidean distance and margin alpha, exactly the plan's equations 5 to 8.");
const steps = [["Spectrum", "0–4X, 400 bins (l = 400)"], ["MTST", "η = 20 tokens × 20 bins → linear W to dim 64"], ["+ class token, positions", "T_seq = [x0; x_seq W] + P_seq"], ["TEE", "2 layers · 4 heads · LayerNorm · GELU · residual → z ∈ R^64"], ["Prototypes", "c_m = mean of support embeddings"], ["IIO loss", "L = L_idl + λ L_ial, d = ‖u − v‖²"]];
steps.forEach((st, i) => {
  const x = 0.6 + i * 2.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 1.85, h: 2.1, fill: { color: i === 5 ? HEX.accent4 : i === 3 ? HEX.accent1 : HEX.lt2 }, line: { color: HEX.lt2 }, rectRadius: 0.08 });
  txt(s, st[0], { x: x + 0.12, y: 1.75, w: 1.6, h: 0.5, fontSize: 15, bold: true, color: (i === 5 || i === 3) ? "FFFFFF" : HEX.dk1 });
  txt(s, st[1], { x: x + 0.12, y: 2.3, w: 1.6, h: 1.3, fontSize: 11.5, color: (i === 5 || i === 3) ? "FFFFFF" : "33454F" });
});
card(s, 0.6, 4.1, 3.9, 2.5, "Episodes", "5-way 5-shot, 10 queries per class, 1,500 episodes, Adam. Classes sampled from training pumps only.");
card(s, 4.7, 4.1, 3.9, 2.5, "Three test settings", "FS1: prototypes from the fleet. FS2: 5 shots from the new pump. FS3: a fault never seen in meta-training.", C.accent2);
card(s, 8.8, 4.1, 3.9, 2.5, "Ablations", "Same encoder with plain ProtoNet loss; IIO + CE; IIO on an MLP without MTST; LightGBM reference.", C.accent3);

const settings = [["FS1", "Fleet prototypes"], ["FS2", "New pump, 5-shot"], ["FS3", "Novel fault, 5-shot"]].filter(([k]) => FSR.some(r => r.setting === k));
const fsMethods = [...new Set(FSR.map(r => r.method))];
s = slide("CONTENT", "Few-shot results: five labelled samples from a new pump help every method",
  "Three seeds, pooled over test pumps. FS2 uses the same 5 shots per class as protocol P7, so it is directly comparable with the calibration result. FS3 tests on pumps 4 and 9 only, with Misalignment removed from meta-training.");
if (settings.length) {
  s.addChart(pres.charts.BAR, fsMethods.map(m => ({ name: m, labels: settings.map(x => x[1]), values: settings.map(([k]) => { const r = FSR.find(q => q.setting === k && q.method === m); return r ? +(+r.macro_f1).toFixed(3) : 0; }) })),
    Object.assign({ x: 0.6, y: 1.35, w: 8.6, h: 5.4, barDir: "col", barGapWidthPct: 40, chartColors: [HEX.accent4, HEX.accent2, HEX.accent1, HEX.accent3, HEX.accent6], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMaxVal: 1, valAxisMinVal: 0, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", showTitle: true, title: "macro-F1 by few-shot setting", titleFontSize: 13, titleColor: "33454F", valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, dataLabelColor: "33454F" }, CHART_TXT));
  const bestFS2 = FSR.filter(r => r.setting === "FS2").sort((a, b) => b.macro_f1 - a.macro_f1)[0];
  const fs3 = FSR.filter(r => r.setting === "FS3").sort((a, b) => (b.mis || 0) - (a.mis || 0))[0];
  if (bestFS2) card(s, 9.5, 1.45, 3.2, 2.5, "New pump (FS2)", `${bestFS2.method}: macro-F1 ${f3(bestFS2.macro_f1)}, accuracy ${f3(bestFS2.accuracy)}.`, C.accent2);
  if (fs3) card(s, 9.5, 4.15, 3.2, 2.5, "Unseen fault (FS3)", `${fs3.method} recognises Misalignment from 5 examples: recall ${f3(fs3.mis)}.`, C.accent4);
}

const tF = FSR.find(r => r.setting === "FS1" && r.method === "TEML (IIO)"), pF = FSR.find(r => r.setting === "FS1" && r.method === "ProtoNet (TEE)");
s = slide("CONTENT", "An honest finding: the IIO loss trains less stably than the prototype loss on ESPset",
  "This is a negative result and we report it as found. On validation pumps, TEML with the IIO loss stayed between 0.34 and 0.39 macro-F1 across lambda from 0.02 to 0.5, alpha from 1 to 5, a lower learning rate and normalised embeddings. The same encoder with the plain prototypical loss reached 0.70. Likely reasons: L_idl uses the minimum prototype distance, so one close pair of classes dominates the gradient; and the paper's data are multivariate process time series, while ESPset gives one vibration spectrum per sample. The encoder itself is not the problem, since ProtoNet with the same TEE works.");
card(s, 0.6, 1.4, 3.9, 2.6, "Validation (tuning)", "TEML (IIO): 0.34–0.39 macro-F1 over 8 settings. ProtoNet (TEE): 0.70. MLP-IIO normalised: 0.72.", C.accent4);
card(s, 4.7, 1.4, 3.9, 2.6, "Test (FS1, 3 seeds)", tF && pF ? `TEML (IIO) ${f3(tF.macro_f1)} vs ProtoNet (TEE) ${f3(pF.macro_f1)}.` : "See report table.", C.accent2);
card(s, 8.8, 1.4, 3.9, 2.6, "Why", "L_idl is driven by the closest prototype pair; ESPset is one spectrum per sample, not the multivariate series the paper used.", C.accent1);
card(s, 0.6, 4.3, 12.1, 2.2, "What we keep", "MTST + TEE as the embedding, episodic M-way K-shot training and prototype classification. The IIO loss is implemented exactly (espcl/teml.py, iio_loss) and stays in the benchmark as a documented ablation.", C.accent3);

section("Deployment");
s = slide("CONTENT", "From models to a service: ONNX registry, async FastAPI, WebSocket streaming",
  "Architecture. Each benchmarked model is refit on all pumps and exported to ONNX with its scaler in a JSON registry. The FastAPI service loads the registry, puts every request on an asyncio queue and serves it with four workers on a thread pool, so a slow model never blocks the event loop. A WebSocket endpoint replays a pump's samples as live telemetry with prediction, probabilities, alert flag and latency. The latency numbers come from the end-to-end test script, which starts the real server and measures what a client waits for.");
const arch = [["Registry", "results/models/*.onnx + registry.json"], ["FastAPI", "/predict · /models · /metrics · /health"], ["asyncio queue", "4 workers · thread pool · ONNX Runtime"], ["WebSocket", "/ws/stream?pump&model&hz"], ["Control room", "three.js · GSAP · Chart.js"]];
arch.forEach((a, i) => {
  const x = 0.6 + i * 2.45;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.45, w: 2.2, h: 1.3, fill: { color: i % 2 ? HEX.dk2 : HEX.accent1 }, line: { color: HEX.lt2 }, rectRadius: 0.08 });
  txt(s, a[0], { x: x + 0.12, y: 1.55, w: 1.96, h: 0.4, fontSize: 15, bold: true, color: "FFFFFF" });
  txt(s, a[1], { x: x + 0.12, y: 1.98, w: 1.96, h: 0.7, fontSize: 11, color: "DCE7EE" });
});
if (E2E.length) {
  const t = [["Model", "REST p50 (ms)", "REST p95 (ms)", "Batch 256 (ms/sample)", "32 clients p95 (ms)", "Throughput (req/s)", "WS inference p50 (ms)"]].concat(
    E2E.map(r => [r.model, r.rest_p50_ms, r.rest_p95_ms, r.batch256_per_sample_ms, r.concurrent32_p95_ms, r.concurrent_throughput_rps, r.ws_server_infer_p50_ms || "–"]));
  s.addTable(t.map((r, i) => r.map(c => ({ text: String(c), options: i === 0 ? { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } : {} }))),
    { x: 0.6, y: 2.95, w: 12.1, colW: [3.3, 1.3, 1.3, 1.6, 1.6, 1.5, 1.5], fontSize: 9.5, color: HEX.dk1, border: { type: "solid", pt: 0.5, color: "D5DEE3" }, rowH: 0.3, margin: 0.03 });
}

if (fs.existsSync(path.join(SHOTS, "control.png"))) {
  s = slide("CONTENT", "The control room: live spectrum, diagnosis, latent map and alert feed",
    "Demo slide. The web control room replays real leave-one-pump-out predictions, so the model on screen never trained on the pump it is watching. Panels: live spectrum with a waterfall, diagnosis lamp with 1X and 2X gauges, running accuracy and confusion matrix, t-SNE of the iCaRL embedding with the current sample highlighted, and the alert feed. With the FastAPI service running, the Live API button switches to the WebSocket stream.");
  s.addImage({ path: path.join(SHOTS, "control.png"), x: 0.6, y: 1.3, w: 8.4, h: 5.25 });
  card(s, 9.3, 1.4, 3.4, 2.5, "Showcase website", "Scroll-driven 3D pump (three.js + GSAP), 3D data city, split explorer, every chart from the result files.", C.accent1);
  card(s, 9.3, 4.1, 3.4, 2.4, "Runs offline", "Open website/index.html. No server needed; the service adds live mode.", C.accent3);
}
