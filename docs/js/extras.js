/* Interactive layer: references, model cards, live equations, spectrum inspector, pump explorer,
   presentation mode and export. No result is typed here: every number is read from data.js,
   team-data.js or pump-data.js and only formatted. */
(function () {
  const D = window.ESP_DATA, T = window.TEAM, PR = window.PUMP_RES;
  const $ = id => document.getElementById(id);
  const f3 = v => (v == null || isNaN(v) ? "–" : (+v).toFixed(3));
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  /* ------------------------------------------------------------------ references */
  // Every DOI / URL below was checked to resolve (Crossref, arXiv, NeurIPS proceedings).
  const REF = [
    ["F. M. Varejão, L. H. S. Mello, M. P. Ribeiro, T. Oliveira-Santos, A. L. Rodrigues, “An open source experimental framework and public dataset for vibration-based fault diagnosis of electrical submersible pumps used on offshore oil exploration,” Knowledge-Based Systems, vol. 288, 111452, 2024.", "10.1016/j.knosys.2024.111452"],
    ["S. Kapoor, A. Narayanan, “Leakage and the reproducibility crisis in machine-learning-based science,” Patterns, vol. 4, no. 9, 100804, 2023.", "10.1016/j.patter.2023.100804"],
    ["D. A. Rodrigues, G. S. O. Martins, E. R. David, F. L. M. Reis, L. E. M. Carneiro, J. R. Correia, L. M. Lima, A. P. Silva Freire, “Fault diagnosis of electric submersible pumps using vibration signals,” Journal of the Brazilian Society of Mechanical Sciences and Engineering, vol. 45, no. 9, 445, 2023.", "10.1007/s40430-023-04370-z"],
    ["L. Breiman, “Random forests,” Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.", "10.1023/A:1010933404324"],
    ["T. Chen, C. Guestrin, “XGBoost: A scalable tree boosting system,” in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, pp. 785–794, 2016.", "10.1145/2939672.2939785"],
    ["G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, T.-Y. Liu, “LightGBM: A highly efficient gradient boosting decision tree,” in Advances in Neural Information Processing Systems 30 (NeurIPS), pp. 3146–3154, 2017.", "https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html"],
    ["A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin, “Attention is all you need,” in Advances in Neural Information Processing Systems 30 (NeurIPS), 2017.", "https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html"],
    ["Y. Ding, M. Jia, Q. Miao, Y. Cao, “A novel time-frequency Transformer based on self-attention mechanism and its application in fault diagnosis of rolling bearings,” Mechanical Systems and Signal Processing, vol. 168, 108616, 2022.", "10.1016/j.ymssp.2021.108616"],
    ["V. Gialis, M. Metz, D. Esteve, A. Soualhi, “Spectral Aliasing Pretext: A novel task for self-supervised fault diagnosis in rotating machinery,” arXiv preprint arXiv:2608.05705, 2026.", "https://arxiv.org/abs/2608.05705"],
    ["J. Snell, K. Swersky, R. Zemel, “Prototypical networks for few-shot learning,” in Advances in Neural Information Processing Systems 30 (NeurIPS), 2017.", "https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html"],
    ["K. Li, L. Wang, X. Gao, L. Zhang, “Transformer-enhanced meta-learning for few-shot fault diagnosis of electric submersible pump,” Expert Systems with Applications, vol. 284, 127851, 2025.", "10.1016/j.eswa.2025.127851"],
    ["S.-A. Rebuffi, A. Kolesnikov, G. Sperl, C. H. Lampert, “iCaRL: Incremental classifier and representation learning,” in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 5533–5542, 2017.", "10.1109/CVPR.2017.587"],
    ["T. L. Hayes, C. Kanan, “Lifelong machine learning with deep streaming linear discriminant analysis,” in Proc. IEEE/CVF CVPR Workshops, pp. 887–896, 2020.", "10.1109/CVPRW50498.2020.00118"],
    ["J. Kirkpatrick et al., “Overcoming catastrophic forgetting in neural networks,” Proceedings of the National Academy of Sciences, vol. 114, no. 13, pp. 3521–3526, 2017.", "10.1073/pnas.1611835114"],
    ["Z. Li, D. Hoiem, “Learning without forgetting,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 40, no. 12, pp. 2935–2947, 2018.", "10.1109/TPAMI.2017.2773081"]
  ];
  const REFS = REF.map(r => r[0]);
  const refURL = i => (REF[i][1].startsWith("http") ? REF[i][1] : "https://doi.org/" + REF[i][1]);
  const refLink = i => `<a href="${refURL(i)}" target="_blank" rel="noopener">${REF[i][1].startsWith("http") ? REF[i][1].replace("https://", "") : "doi:" + REF[i][1]}</a>`;
  function initRefs() {
    document.querySelectorAll("[data-ref]").forEach(el => {
      const ns = el.dataset.ref.split(",").map(n => +n);
      el.classList.add("t", "cite");
      el.textContent = "[" + ns.join(", ") + "]";
      el.dataset.tip = ns.map(n => "[" + n + "] " + REFS[n - 1]).join("\n\n") + "\n\nClick to go to the reference list.";
      el.setAttribute("href", "#ref" + ns[0]);
      el.addEventListener("click", e => { e.preventDefault(); const li = $("ref" + ns[0]); if (!li) return;
        window.scrollTo({ top: li.getBoundingClientRect().top + scrollY - innerHeight / 3, behavior: "instant" });
        document.querySelectorAll(".reflist li.hit").forEach(x => x.classList.remove("hit")); ns.forEach(n => { const x = $("ref" + n); x && x.classList.add("hit"); }); });
    });
    const ol = $("refList");
    if (ol) ol.innerHTML = REFS.map((r, i) => `<li id="ref${i + 1}">${esc(r)} ${refLink(i)}</li>`).join("");
  }

  /* ------------------------------------------------------------------ model cards */
  const PAR = { classical: ["Classical ML", "#3d8bfd"], transformer: ["Transformer", "#8b7bff"], sequence: ["Sequence model", "#8b7bff"], fewshot: ["Few-shot learning", "#19c3b1"], continual: ["Continual learning", "#f2a600"] };
  const LB = m => (D.leaderboard.P3 || []).find(r => r.method === m);
  const ML = m => (D.mlops || []).find(r => r.model === m);
  const FS = (s, m) => (D.fewshot || []).find(r => r.setting === s && r.method === m);
  const CB = k => T.cl.board.find(r => r[0] === k);
  const CLA = (m, s) => T.classical.find(r => r.model === m && r.set.startsWith(s));
  const REC = n => T.transformers.recipes.find(r => r.name.startsWith(n));
  const TFM = id => T.transformers.models.find(m => m.id === id);
  function cmMetrics(cm) {
    const k = cm.length, n = cm.flat().reduce((a, b) => a + b, 0);
    const row = cm.map(r => r.reduce((a, b) => a + b, 0)), col = cm[0].map((_, j) => cm.reduce((a, r) => a + r[j], 0));
    const P = [], R = [], F = [];
    for (let i = 0; i < k; i++) { const tp = cm[i][i]; P[i] = col[i] ? tp / col[i] : 0; R[i] = row[i] ? tp / row[i] : 0; F[i] = P[i] + R[i] ? 2 * P[i] * R[i] / (P[i] + R[i]) : 0; }
    return { n, row, col, P, R, F, acc: cm.reduce((a, r, i) => a + r[i], 0) / n, f1: F.reduce((a, b) => a + b, 0) / k, ba: R.reduce((a, b) => a + b, 0) / k };
  }
  const misIdx = T.classes.indexOf("Misalignment");
  // results rows: [study / setting, macro-F1, accuracy, Misalignment recall]
  const lbRow = (m, label) => { const r = LB(m); return r ? [label, r.macro_f1, r.accuracy, r.recall_misalignment] : null; };
  const mlRow = (m, label) => { const r = ML(m); return r ? [label, r.macro_f1, r.accuracy, r.recall_misalignment] : null; };
  const fsRow = (s, m, label) => { const r = FS(s, m); return r ? [label, r.macro_f1, r.accuracy, r.mis] : null; };
  const cbRow = (k, label) => { const r = CB(k); return r ? [label, r[3], r[5], r[7]] : null; };
  const INTEG = "Integrated benchmark, leave-one-pump-out, 3 seeds";
  const DEPLOY = "Integrated benchmark, deployment run (seed 0)";
  const CL26 = "26-method benchmark, leave-one-pump-out, 5 seeds";
  const CARDS = {
    xgb: { name: "XGBoost", full: "eXtreme Gradient Boosting", par: "classical", ref: [5],
      what: "Gradient-boosted decision trees: each new tree is fitted to the errors of the trees before it. Class-weighted training.",
      input: "The 7 features provided with ESPset (set A).",
      res: () => { const mis = T.compare.mis.find(r => r[0] === "XGBoost, 7 features"); return [(r => r && ["Classical-ML study, leave-one-pump-out", r.f1, r.acc, mis ? mis[1] : null])(CLA("XGB", "A")), mlRow("XGBoost (A)", DEPLOY)]; } },
    rf: { name: "Random Forest", full: "Random Forest (bagged decision trees)", par: "classical", ref: [4],
      what: "Many decision trees, each trained on a bootstrap sample with random feature subsets; the forest takes a majority vote.",
      input: "The 7 features provided with ESPset (set A); in the few-shot study also 1 or 5 labelled spectra per class of the test pump.",
      res: () => { const m = T.fewshot.main; return [(r => r && ["Classical-ML study, leave-one-pump-out", r.f1, r.acc, null])(CLA("RF", "A")), mlRow("Random Forest (A)", DEPLOY),
        (r => r && ["Few-shot study, no samples of the test pump", r.f1, r.acc, r.mis])(m[0]), (r => r && ["Few-shot study, 5 samples per class", r.f1, r.acc, r.mis])(m[3])]; } },
    lgbm: { name: "LightGBM", full: "Light Gradient-Boosting Machine", par: "classical", ref: [6],
      what: "Gradient-boosted decision trees with histogram-based, leaf-wise growth.",
      input: "45 features: the 7 provided plus 38 computed from the spectrum.",
      res: () => [fsRow("FS2", "LightGBM (A+H)", "Integrated benchmark, new pump 5-shot (FS2)"), lbRow("Joint-LGBM", INTEG + ", joint training on all classes"), mlRow("LightGBM (A+H)", DEPLOY)] },
    pure: { name: "Pure Transformer", full: "Encoder-only Transformer on spectrum patches", par: "transformer", ref: [7], cm: "pure",
      what: () => { const m = TFM("pure"); return `Spectrum cut into ${m.tokens}; ${m.layers} encoder layers, ${m.heads} heads, model width ${m.d}; ${m.params.toLocaleString("en-US")} trainable parameters.`; },
      input: "Full spectrum (12,103 bins).", res: () => [cmRow("pure")] },
    hybrid2: { name: "Hybrid CNN-Transformer v2", full: "1-D convolutional front-end followed by a Transformer encoder", par: "transformer", ref: [7], cm: "hybrid2",
      what: () => { const m = TFM("hybrid2"); return `${m.tokens}; ${m.layers} encoder layers, ${m.heads} heads; ${m.params.toLocaleString("en-US")} trainable parameters.`; },
      input: "Full spectrum (12,103 bins).", res: () => [cmRow("hybrid2")] },
    dingtf: { name: "Ding-TF", full: "Time-frequency Transformer recipe after Ding et al. (2022)", par: "transformer", ref: [8],
      what: "6 encoder layers, 8 heads, trained on labels only.", input: "0–4X spectrum, pooled and log-scaled, 94 patches of 16 values.",
      res: () => [(r => r && ["Leave-one-pump-out", r.f1, r.acc, null])(REC("Ding-TF (after")), (r => r && ["Paper settings, 100 epochs", r.f1, r.acc, null])(REC("Ding-TF, paper"))] },
    saptf: { name: "SAP-TF", full: "Spectral Aliasing Pretext Transformer after Gialis et al. (2026)", par: "transformer", ref: [9],
      what: "Self-supervised pre-training on folded (aliased) spectra of the training pumps, then fine-tuning on labels.", input: "0–4X spectrum, pooled and log-scaled, 94 patches of 16 values.",
      res: () => [(r => r && ["No pre-training", r.f1, r.acc, null])(REC("SAP-TF, no")), (r => r && ["Pre-trained, fine-tuned", r.f1, r.acc, null])(REC("SAP-TF (after")), (r => r && ["Pre-trained, linear probe", r.f1, r.acc, null])(REC("SAP-TF, linear"))] },
    mtst: { name: "Transformer (MTST)", full: "Transformer on multivariate time-series tokens", par: "sequence", ref: [7, 11],
      what: "Spectrum tokenised as in TEML; encoder trained with cross-entropy.", input: "0–4X spectrum resampled to 400 bins and cut into 20 tokens.",
      res: () => [mlRow("Transformer (MTST, CE)", DEPLOY)] },
    gru: { name: "GRU", full: "Gated Recurrent Unit network", par: "sequence", what: "Recurrent network over the spectrum tokens.", input: "20 spectrum tokens (400 bins).", res: () => [mlRow("GRU (MTST tokens)", DEPLOY)] },
    lstm: { name: "LSTM", full: "Long Short-Term Memory network", par: "sequence", what: "Recurrent network over the spectrum tokens.", input: "20 spectrum tokens (400 bins).", res: () => [mlRow("LSTM (MTST tokens)", DEPLOY)] },
    cnn1d: { name: "1-D CNN", full: "One-dimensional convolutional neural network", par: "sequence", what: "Convolutions along the frequency axis.", input: "0–4X spectrum (400 bins).", res: () => [mlRow("1D-CNN (spectrum)", DEPLOY)] },
    fsmodel: { name: "Few-shot model", full: "Episodic embedding with prior-corrected logistic regression", par: "fewshot", ref: [10],
      what: "Encoder 7 → 64 → 64 → 32 trained episodically with the prototypical loss on single-pump episodes; for a new pump, logistic regression on the embedding with support weight 3 and prior shift τ = 0.5; 3-seed ensemble.",
      input: "The 7 provided features; K = 1 or 5 labelled spectra per class of the test pump.",
      res: () => { const m = T.fewshot.main; return [(r => r && ["Few-shot study, 1-shot", r.f1, r.acc, r.mis])(m[2]), (r => r && ["Few-shot study, 5-shot", r.f1, r.acc, r.mis])(m[4])]; } },
    protonet: { name: "ProtoNet (TEE)", full: "Prototypical network on the Transformer-enhanced embedding", par: "fewshot", ref: [10, 11],
      what: "Nearest class prototype (mean support embedding) in the embedding space of the TEML encoder, trained with cross-entropy over distances.",
      input: "20 spectrum tokens (400 bins).",
      res: () => [fsRow("FS1", "ProtoNet (TEE)", "FS1, fleet prototypes"), fsRow("FS2", "ProtoNet (TEE)", "FS2, new pump 5-shot"), fsRow("FS3", "ProtoNet (TEE)", "FS3, novel fault 5-shot"), mlRow("TEML encoder + ProtoNet (few-shot)", DEPLOY)] },
    teml: { name: "TEML", full: "Transformer-Enhanced Meta-Learning (Li et al., 2025)", par: "fewshot", ref: [11],
      what: "Transformer embedding trained episodically with the IIO metric loss (intra-class compactness plus an inter-class margin); nearest-prototype classification.",
      input: "20 spectrum tokens (400 bins).",
      res: () => [fsRow("FS2", "TEML (IIO)", "FS2, new pump 5-shot, IIO loss"), fsRow("FS2", "TEML (IIO+CE)", "FS2, IIO + cross-entropy"), fsRow("FS1", "TEML (IIO)", "FS1, fleet prototypes")] },
    icarl: { name: "iCaRL", full: "Incremental Classifier and Representation Learning", par: "continual", ref: [12],
      what: "Herding-selected replay memory, knowledge distillation and a nearest-class-mean classifier.",
      input: "Integrated benchmark: 45 features, memory M = 200. 26-method benchmark: 7 features, M = 50.",
      res: () => [lbRow("iCaRL", INTEG), cbRow("icarl", CL26)] },
    slda: { name: "SLDA", full: "Streaming Linear Discriminant Analysis", par: "continual", ref: [13],
      what: "Running class means and one shared covariance, updated exactly as data arrive; stores no spectra.", input: "45 features; no memory.",
      res: () => [lbRow("SLDA", INTEG)] },
    replaylgbm: { name: "Replay-LGBM", full: "LightGBM retrained on the current stage plus a replay memory", par: "continual", ref: [6],
      what: "Gradient-boosted trees refitted at every stage on new data plus stored spectra.", input: "45 features, memory M = 200.", res: () => [lbRow("Replay-LGBM", INTEG)] },
    ercbbft: { name: "ER-CB-BFT", full: "Experience Replay with class-balanced memory and balanced fine-tuning", par: "continual",
      what: "Replay memory with equal slots per class; the classifier is fine-tuned on a balanced set after each stage.", input: "45 features, memory M = 200.", res: () => [lbRow("ER-CB-BFT", INTEG)] },
    erace: { name: "ER-ACE", full: "Experience Replay with Asymmetric Cross-Entropy", par: "continual",
      what: "Replay in which new samples are scored only against the classes of the current stage.", input: "45 features, memory M = 200.", res: () => [lbRow("ER-ACE", INTEG)] },
    ercb: { name: "ER-CB", full: "Experience Replay with class-balanced memory", par: "continual",
      what: "Replay memory with equal slots per class.", input: "45 features, memory M = 200.", res: () => [lbRow("ER-CB", INTEG)] }
  };
  // 26-method study keys; names and descriptions come from team-data.js
  const LBKEY = { joint: "Joint", cumulative: "Cumulative", er: "ER", der_plus: "DER++", gdumb: "GDumb", ewc: "EWC", lwf: "LwF", finetune: "Finetune" };
  const CLREF = { ewc: [14], online_ewc: [14], lwf: [15] };
  T.cl.board.forEach(r => {
    const k = r[0]; if (CARDS[k]) return;
    const nm = T.cl.names[k] || [k, ""];
    CARDS[k] = { name: nm[0], full: nm[1], par: "continual", ref: CLREF[k],
      what: `Family: ${r[1]}; implementation fidelity: ${r[2]}.`, input: "26-method benchmark: 7 features, memory M = 50 where the method keeps one.",
      res: () => [cbRow(k, CL26), LBKEY[k] ? lbRow(LBKEY[k], INTEG) : null] };
  });
  function cmRow(id) { const cm = T.transformers.cm[id], m = cmMetrics(cm); return ["Leave-one-pump-out, " + m.n.toLocaleString("en-US") + " spectra (from the confusion matrix)", m.f1, m.acc, m.R[misIdx]]; }

  const ALIAS = [
    [/replay-lgbm/, "replaylgbm"], [/er-cb-bft/, "ercbbft"], [/er-ace/, "erace"], [/^er-cb\b/, "ercb"],
    [/xgb/, "xgb"], [/random forest|^rf\b/, "rf"], [/lightgbm|lgbm/, "lgbm"],
    [/pure transformer/, "pure"], [/hybrid cnn-transformer v2/, "hybrid2"], [/ding-tf/, "dingtf"], [/sap-tf/, "saptf"],
    [/^transformer\b.*(mtst|20 spectrum tokens)/, "mtst"], [/^gru\b/, "gru"], [/^lstm\b/, "lstm"], [/1d-cnn|1-d cnn/, "cnn1d"],
    [/teml encoder \+ protonet|protonet/, "protonet"], [/^teml/, "teml"], [/few-shot model|^\d-shot: few-shot/, "fsmodel"],
    [/icarl/, "icarl"], [/slda/, "slda"], [/joint training|^joint\b|cl joint/, "joint"], [/cumulative/, "cumulative"],
    [/fine-tun|finetune/, "finetune"], [/dynamic expansion|der \(expandable\)/, "dyn_expand"], [/^der\+\+/, "der_plus"],
    [/^der \(dark|^der$/, "der"], [/online ewc/, "online_ewc"], [/^ewc/, "ewc"], [/balanced er/, "balanced_er"], [/^er\b/, "er"]
  ];
  function resolve(label) {
    if (!label) return null;
    const s = String(Array.isArray(label) ? label.join(" ") : label).trim().toLowerCase();
    if (s.includes(" / ")) return null; // rows that group several methods
    for (const [re, k] of ALIAS) if (re.test(s) && CARDS[k]) return k;
    for (const k of Object.keys(T.cl.names)) { const n = T.cl.names[k][0].toLowerCase(); if (CARDS[k] && (s === n || s.startsWith(n + " ") || s.startsWith(n + ","))) return k; }
    return null;
  }

  let drawer;
  function openCard(k) {
    const c = CARDS[k]; if (!c) return;
    if (!drawer) {
      drawer = document.createElement("aside"); drawer.id = "mcard"; drawer.setAttribute("aria-label", "Model card");
      document.body.appendChild(drawer);
      drawer.addEventListener("click", e => { if (e.target.closest(".mclose")) closeCard(); });
      document.addEventListener("keydown", e => { if (e.key === "Escape") closeCard(); });
    }
    const p = PAR[c.par], rows = (c.res() || []).filter(Boolean);
    const what = typeof c.what === "function" ? c.what() : c.what;
    const refs = (c.ref || []).map(n => `<li><b>[${n}]</b> ${esc(REFS[n - 1])} ${refLink(n - 1)}</li>`).join("");
    drawer.innerHTML = `<button class="mclose" aria-label="Close">×</button>
      <span class="mpar" style="--pc:${p[1]}">${p[0]}</span>
      <h3>${esc(c.name)}</h3><p class="mfull">${esc(c.full || "")}</p>
      <dl><dt>Method</dt><dd>${esc(what)}</dd><dt>Input</dt><dd>${esc(c.input || "")}</dd>
      <dt>Training / test</dt><dd>Test pump never seen in training; see <a href="#splits">Validation</a> for the split of each paradigm.</dd></dl>
      <h4>Results</h4>
      <table class="mres"><thead><tr><th>Study and setting</th><th>Macro-F1</th><th>Accuracy</th><th>Misalign. recall</th></tr></thead>
      <tbody>${rows.map(r => `<tr><td>${esc(r[0])}</td><td><b>${f3(r[1])}</b></td><td>${f3(r[2])}</td><td>${f3(r[3])}</td></tr>`).join("")}</tbody></table>
      <p class="mnote">– = not reported by that study.</p>
      ${refs ? `<h4>Reference</h4><ul class="mrefs">${refs}</ul>` : ""}`;
    drawer.classList.add("on");
  }
  function closeCard() { drawer && drawer.classList.remove("on"); }

  function hookCharts() {
    if (!window.Chart) return;
    const lab = (chart, els) => { if (!els.length) return null; const i = els[0].index, ds = chart.data.datasets[els[0].datasetIndex]; return (chart.data.labels && chart.data.labels[i]) || (ds && ds.data[i] && ds.data[i].label) || null; };
    Chart.defaults.onClick = (e, els, chart) => { const k = resolve(lab(chart, els)); if (k) openCard(k); };
    Chart.defaults.onHover = (e, els, chart) => { const k = resolve(lab(chart, els)); chart.canvas.style.cursor = k ? "pointer" : "default"; };
  }
  function decorate(root) {
    root.querySelectorAll("table tbody tr > td:first-child, #mlopsGrid h4").forEach(td0 => {
      // rank tables: the name is in the second cell
      const td = /^\d+$/.test(td0.textContent.trim()) && td0.nextElementSibling ? td0.nextElementSibling : td0;
      if (td._mc) return; td._mc = true;
      const k = resolve(td.textContent); if (!k) return;
      td.classList.add("mlink"); td.title = "Open the model card";
      td.addEventListener("click", () => openCard(k));
    });
  }
  function hookTables() {
    decorate(document);
    new MutationObserver(() => decorate(document)).observe(document.querySelector("main"), { childList: true, subtree: true });
  }

  /* ------------------------------------------------------------------ live equations */
  function liveEq() {
    const el = $("liveEq"); if (!el) return;
    const models = [["pure", "Pure Transformer"], ["hybrid2", "Hybrid CNN-Transformer v2"]];
    let mi = 0, ci = 0;
    el.innerHTML = `<div class="liveHead"><b>Worked example from a real confusion matrix</b><span class="muted small">Leave-one-pump-out, all 6,032 spectra. Pick a model and a class.</span></div>
      <div class="tabs" id="leModel"></div><div class="tabs" id="leClass"></div><div class="leBody" id="leBody"></div>`;
    const draw = () => {
      const cm = T.transformers.cm[models[mi][0]], m = cmMetrics(cm), L = T.classes, k = ci, nI = L.indexOf("Normal");
      const tp = cm[k][k], fp = m.col[k] - tp, fn = m.row[k] - tp;
      const sumF = m.F.map(f3).join(" + "), sumR = m.R.map(f3).join(" + ");
      $("leBody").innerHTML = `
        <div class="leRow"><span>P<sub>${esc(L[k])}</sub></span> = ${tp} / (${tp} + ${fp}) = <b>${f3(m.P[k])}</b></div>
        <div class="leRow"><span>R<sub>${esc(L[k])}</sub></span> = ${tp} / (${tp} + ${fn}) = <b>${f3(m.R[k])}</b></div>
        <div class="leRow"><span>F1<sub>${esc(L[k])}</sub></span> = 2 · ${f3(m.P[k])} · ${f3(m.R[k])} / (${f3(m.P[k])} + ${f3(m.R[k])}) = <b>${f3(m.F[k])}</b></div>
        <div class="leRow"><span>F1<sub>macro</sub></span> = (${sumF}) / 5 = <b class="hi">${f3(m.f1)}</b></div>
        <div class="leRow"><span>BA</span> = (${sumR}) / 5 = <b>${f3(m.ba)}</b></div>
        <div class="leRow"><span>FPR<sub>N</sub></span> = 1 − ${f3(m.R[nI])} = <b>${f3(1 - m.R[nI])}</b> &nbsp;·&nbsp; accuracy = ${f3(m.acc)}</div>
        <p class="muted small">Class order in the sums: ${L.map(esc).join(", ")}. TP: diagonal cell; FP: rest of the predicted column; FN: rest of the true row.</p>`;
    };
    const mk = (box, items, cb) => { box.innerHTML = ""; items.forEach((t, i) => { const b = document.createElement("button"); b.type = "button"; b.textContent = t; if (!i) b.classList.add("on"); b.onclick = () => { [...box.children].forEach(x => x.classList.remove("on")); b.classList.add("on"); cb(i); draw(); }; box.appendChild(b); }); };
    mk($("leModel"), models.map(m => m[1]), i => mi = i);
    mk($("leClass"), T.classes, i => ci = i);
    draw();
  }

  /* ------------------------------------------------------------------ spectrum inspector */
  const BANDS = [
    { id: "med8", label: "Median, 0.08–0.13X", a: 0.08, b: 0.13, tip: "median(8,13): median amplitude between 8 % and 13 % of the running frequency X" },
    { id: "rms", label: "RMS and median, 0.98–1.02X", a: 0.98, b: 1.02, tip: "rms(98,102) and median(98,102): RMS and median amplitude between 98 % and 102 % of X" },
    { id: "p1", label: "Amplitude at 1X", a: 1, b: 1, tip: "peak1x: amplitude at the running frequency X" },
    { id: "p2", label: "Amplitude at 2X", a: 2, b: 2, tip: "peak2x: amplitude at the second harmonic 2X" },
    { id: "exp", label: "Exponential fit a, b: up to 0.4X", a: 0, b: 0.4, tip: "a, b: coefficients of the fit e^(aA+b) to the amplitudes at A = 0.01X … 0.4X" }
  ];
  let activeBand = null;
  const specPlugin = {
    id: "specBands",
    beforeDatasetsDraw(chart) {
      if (chart.canvas.id !== "specChart") return;
      const x = chart.scales.x, a = chart.chartArea, ctx = chart.ctx, n = chart.data.labels.length;
      const px = v => x.getPixelForValue(Math.min(n - 1, v * n / 4));
      ctx.save();
      [0.5, 1, 1.5, 2, 2.5, 3, 3.5].forEach(h => {
        const p = px(h); ctx.strokeStyle = "rgba(142,163,180,.35)"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(p, a.top); ctx.lineTo(p, a.bottom); ctx.stroke();
        ctx.setLineDash([]); ctx.fillStyle = "rgba(142,163,180,.8)"; ctx.font = "11px Segoe UI, sans-serif"; ctx.textAlign = "center"; ctx.fillText(h + "X", p, a.top + 11);
      });
      BANDS.forEach(bd => {
        const on = activeBand === bd.id; if (activeBand && !on) return;
        let p0 = px(bd.a), p1 = px(bd.b); if (p1 - p0 < 6) { const c = (p0 + p1) / 2; p0 = c - 3; p1 = c + 3; }
        ctx.fillStyle = on ? "rgba(242,166,0,.30)" : "rgba(242,166,0,.10)"; ctx.fillRect(p0, a.top + 16, p1 - p0, a.bottom - a.top - 16);
      });
      ctx.restore();
    }
  };
  function specInspector() {
    const box = $("specBands"); if (!box) return;
    box.innerHTML = BANDS.map(b => `<button type="button" class="t" data-band="${b.id}" data-tip="${esc(b.tip)}">${esc(b.label)}</button>`).join("");
    const redraw = () => { const c = window.Chart && Chart.getChart($("specChart")); c && c.draw(); };
    box.querySelectorAll("button").forEach(b => {
      b.addEventListener("mouseenter", () => { activeBand = b.dataset.band; box.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); redraw(); });
      b.addEventListener("mouseleave", () => { activeBand = null; b.classList.remove("on"); redraw(); });
    });
  }

  /* ------------------------------------------------------------------ pump explorer */
  function pumpExplorer() {
    const el = $("pumpX"); if (!el || !PR) return;
    const CL = D.classes, methods = ["iCaRL", "SLDA", "Joint-LGBM", "Replay-LGBM", "GDumb", "ER-CB-BFT", "ER"].filter(m => PR.rows[m]);
    const ci = c => PR.cols.indexOf(c);
    const recCols = [["Unbalance", "recall_unbalance"], ["Faulty sensor", "recall_faulty_sensor"], ["Rubbing", "recall_rubbing"], ["Misalignment", "recall_misalignment"]];
    const chips = D.counts.map((r, p) => `<button type="button" data-p="${p}">Pump ${p}<small>${r.reduce((a, b) => a + b, 0)}</small></button>`).join("");
    el.innerHTML = `<div class="tabs pumpChips" id="pxChips">${chips}</div><div class="pxBody"><div id="pxComp"></div><div class="tblwrap" id="pxTable"></div></div>`;
    const draw = p => {
      const cnt = D.counts[p], tot = cnt.reduce((a, b) => a + b, 0);
      $("pxComp").innerHTML = `<div class="pxBar">${cnt.map((n, i) => n ? `<i style="flex:${n};background:${["#7f8c99", "#3d8bfd", "#f2a600", "#19c3b1", "#ff5a4e"][i]}" title="${esc(CL[i])}: ${n}"></i>` : "").join("")}</div>
        <p class="muted small">Pump ${p}: ${tot.toLocaleString("en-US")} spectra · ${cnt.map((n, i) => n ? `${esc(CL[i])} ${n}` : "").filter(Boolean).join(" · ")}${cnt.some(n => !n) ? " · absent: " + cnt.map((n, i) => n ? "" : esc(CL[i])).filter(Boolean).join(", ") : ""}</p>`;
      const shown = recCols.filter(([c]) => cnt[CL.indexOf(c)] > 0);
      const best = Math.max(...methods.map(m => PR.rows[m][p][ci("macro_f1")]));
      $("pxTable").innerHTML = `<table class="dt"><thead><tr><th>Method</th><th>Macro-F1</th>${shown.map(([c]) => `<th>${esc(c)} recall</th>`).join("")}<th>Normal FPR</th></tr></thead><tbody>${methods.map(m => {
        const v = PR.rows[m][p]; return `<tr><td>${esc(m)}</td><td${v[ci("macro_f1")] === best ? ' class="best"' : ""}>${f3(v[ci("macro_f1")])}</td>${shown.map(([, k]) => `<td>${f3(v[ci(k)])}</td>`).join("")}<td>${f3(v[ci("normal_fpr")])}</td></tr>`; }).join("")}</tbody></table>`;
    };
    const bs = [...el.querySelectorAll("#pxChips button")];
    bs.forEach(b => b.onclick = () => { bs.forEach(x => x.classList.remove("on")); b.classList.add("on"); draw(+b.dataset.p); });
    bs[4].classList.add("on"); draw(4);
  }

  /* ------------------------------------------------------------------ presentation mode */
  function presenter() {
    const btn = $("presentBtn"); if (!btn) return;
    const secs = () => [...document.querySelectorAll("main > section")];
    const bar = document.createElement("div"); bar.id = "presBar"; bar.innerHTML = "<i></i><span></span>"; document.body.appendChild(bar);
    const cur = () => { const s = secs(), y = scrollY + innerHeight * 0.4; let i = 0; s.forEach((x, j) => { if (x.getBoundingClientRect().top + scrollY <= y) i = j; }); return i; };
    let tgt = null, tAt = 0; const idx = () => (tgt != null && Date.now() - tAt < 1500 ? tgt : cur());
    const upd = () => { if (!document.body.classList.contains("present")) return; const s = secs(), i = idx(); bar.querySelector("i").style.width = ((i + 1) / s.length * 100) + "%"; bar.querySelector("span").textContent = `${i + 1} / ${s.length} · ${s[i].dataset.title || ""}`; };
    const go = d => { const s = secs(), i = Math.max(0, Math.min(s.length - 1, idx() + d)); tgt = i; tAt = Date.now(); const t = s[i]; if (window.Charts && Charts.sections.includes(t.id)) Charts.init(t.id); if (window.Team && Team.sections.includes(t.id)) Team.init(t.id); window.scrollTo({ top: t.getBoundingClientRect().top + scrollY + 1, behavior: Math.abs(d) > 1 ? "instant" : "smooth" }); upd();
      setTimeout(() => { if (tgt === i && Math.abs(t.getBoundingClientRect().top) > 4) window.scrollTo({ top: t.getBoundingClientRect().top + scrollY + 1, behavior: "instant" }); }, 1200); };
    const toggle = on => {
      document.body.classList.toggle("present", on); btn.classList.toggle("on", on); btn.textContent = on ? "Exit presentation" : "Present";
      if (on && document.documentElement.requestFullscreen && !document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
      if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
      upd();
    };
    btn.addEventListener("click", () => toggle(!document.body.classList.contains("present")));
    document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && document.body.classList.contains("present")) toggle(false); });
    document.addEventListener("keydown", e => {
      if (!document.body.classList.contains("present") || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
      if (["ArrowRight", "ArrowDown", "PageDown", " "].includes(e.key)) { e.preventDefault(); go(1); }
      else if (["ArrowLeft", "ArrowUp", "PageUp"].includes(e.key)) { e.preventDefault(); go(-1); }
      else if (e.key === "Home") { e.preventDefault(); go(-99); } else if (e.key === "End") { e.preventDefault(); go(99); }
    });
    window.addEventListener("scroll", upd, { passive: true });
  }

  /* ------------------------------------------------------------------ export */
  function save(name, href) { const a = document.createElement("a"); a.href = href; a.download = name; document.body.appendChild(a); a.click(); a.remove(); }
  function exporters() {
    document.querySelectorAll(".chartbox").forEach(box => {
      const cv = box.querySelector("canvas"); if (!cv) return;
      const b = document.createElement("button"); b.type = "button"; b.className = "xbtn"; b.textContent = "PNG ↓"; b.title = "Download this chart as PNG";
      b.onclick = () => {
        const sec = box.closest("section"), bg = sec ? getComputedStyle(sec).backgroundColor : "#060b12";
        const c = document.createElement("canvas"); c.width = cv.width; c.height = cv.height; const g = c.getContext("2d");
        g.fillStyle = bg; g.fillRect(0, 0, c.width, c.height); g.drawImage(cv, 0, 0); save((cv.id || "chart") + ".png", c.toDataURL("image/png"));
      };
      box.appendChild(b);
    });
    document.querySelectorAll(".tblwrap").forEach(w => {
      const b = document.createElement("button"); b.type = "button"; b.className = "xbtn"; b.textContent = "CSV ↓"; b.title = "Download this table as CSV";
      b.onclick = () => {
        const t = w.querySelector("table"); if (!t) return;
        const csv = [...t.rows].map(r => [...r.cells].map(c => '"' + c.innerText.replace(/\s+/g, " ").trim().replace(/"/g, '""') + '"').join(",")).join("\r\n");
        save((w.id || "table") + ".csv", URL.createObjectURL(new Blob(["﻿" + csv], { type: "text/csv;charset=utf-8" })));
      };
      const holder = document.createElement("div"); holder.className = "xwrap"; w.parentNode.insertBefore(holder, w); holder.appendChild(w); holder.appendChild(b);
    });
  }

  /* ------------------------------------------------------------------ boot (before main.js binds tooltips) */
  if (window.Chart) Chart.register(specPlugin);
  initRefs(); hookCharts(); specInspector(); liveEq();
  document.addEventListener("DOMContentLoaded", () => { pumpExplorer(); exporters(); hookTables(); presenter(); });
  window.Extras = { openCard, resolve, CARDS, REFS };
})();

/* Cite this work: copy the BibTeX entry */
(function () {
  const b = document.getElementById("copyBib"); if (!b) return;
  b.addEventListener("click", async () => {
    const txt = document.getElementById("bibtex").textContent;
    try { await navigator.clipboard.writeText(txt); }
    catch (e) { const t = document.createElement("textarea"); t.value = txt; document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove(); }
    b.textContent = "Copied ✓"; setTimeout(() => { b.textContent = "Copy BibTeX"; }, 1600);
  });
})();
