/* Renders the team workstreams (classical ML, transformers, few-shot, continual-learning benchmark) from window.TEAM.
   No number is typed here: everything is read from team-data.js; derived metrics are computed from confusion matrices. */
window.Team = (function () {
  const T = window.TEAM || {};
  const $ = id => document.getElementById(id);
  const f3 = v => v == null ? "–" : (+v).toFixed(3);
  const pct = (v, d = 1) => v == null ? "–" : (100 * v).toFixed(d) + "%";
  const CCLS = { "Faulty sensor": "#f2a600", "Misalignment": "#ff5a4e", "Normal": "#7f8c99", "Rubbing": "#19c3b1", "Unbalance": "#3d8bfd" };
  const FAM = { bound: "#7f8c99", replay: "#3d8bfd", regularisation: "#8b7bff", architecture: "#19c3b1", paper: "#f2a600" };
  const VS = { better: "#36c46f", worse: "#ff5a4e", "n.d.": "#8ea3b4", reference: "#f2a600" };

  /* metrics from a confusion matrix (rows = true, cols = predicted) */
  function metrics(cm) {
    const k = cm.length, n = cm.flat().reduce((a, b) => a + b, 0);
    const rowS = cm.map(r => r.reduce((a, b) => a + b, 0)), colS = cm[0].map((_, j) => cm.reduce((a, r) => a + r[j], 0));
    const P = [], R = [], F = [];
    for (let i = 0; i < k; i++) {
      const tp = cm[i][i]; P[i] = colS[i] ? tp / colS[i] : 0; R[i] = rowS[i] ? tp / rowS[i] : 0;
      F[i] = P[i] + R[i] ? 2 * P[i] * R[i] / (P[i] + R[i]) : 0;
    }
    const acc = cm.reduce((a, r, i) => a + r[i], 0) / n;
    const macro = F.reduce((a, b) => a + b, 0) / k;
    const weighted = F.reduce((a, f, i) => a + f * rowS[i], 0) / n;
    const bacc = R.reduce((a, b) => a + b, 0) / k;
    return { n, acc, macro, weighted, bacc, P, R, F, support: rowS };
  }

  function cmTable(el, cm, title) {
    const L = T.classes, max = Math.max(...cm.flat());
    const short = { "Faulty sensor": "Sensor", "Misalignment": "Misalign.", "Normal": "Normal", "Rubbing": "Rubbing", "Unbalance": "Unbal." };
    let h = `<table class="cm2"><caption>${title}</caption><tr><th class="corner">true ↓ / pred →</th>${L.map(l => `<th>${short[l]}</th>`).join("")}<th>recall</th></tr>`;
    const m = metrics(cm);
    cm.forEach((r, i) => {
      h += `<tr><th>${short[L[i]]}</th>` + r.map((v, j) => {
        const a = v / max, diag = i === j;
        const bg = diag ? `rgba(25,195,177,${0.12 + 0.88 * Math.sqrt(a)})` : (v ? `rgba(255,90,78,${0.10 + 0.9 * Math.sqrt(a)})` : "transparent");
        const al = diag ? 0.12 + 0.88 * Math.sqrt(a) : 0.10 + 0.9 * Math.sqrt(a);
        return `<td style="background:${bg}${v && al > 0.5 ? ";color:#06121c;font-weight:700" : ""}">${v}</td>`;
      }).join("") + `<td class="rc">${pct(m.R[i], 1)}</td></tr>`;
    });
    el.innerHTML = h + "</table>";
  }

  /* ---------------- CLASSICAL ---------------- */
  function classical() {
    const rows = T.classical || [];
    $("tcTable").innerHTML = `<table class="dt"><thead><tr><th>Model</th><th>Feature set</th><th>Accuracy</th><th>Macro-F1</th><th>Balanced acc.</th><th>Normal FPR</th></tr></thead><tbody>` +
      rows.map(r => `<tr${r.model === "XGB" && /^A /.test(r.set) ? ' class="best"' : ""}><td>${r.model === "RF" ? "Random Forest" : "XGBoost"}</td><td>${r.set}</td><td>${r.acc.toFixed(4)}</td><td>${r.f1.toFixed(4)}</td><td>${r.bacc.toFixed(4)}</td><td>${r.fpr.toFixed(4)}</td></tr>`).join("") + "</tbody></table>";
    $("tcPaper").innerHTML = `<table class="dt"><thead><tr><th>Metric</th><th>Rodrigues et al. (2023), random split</th><th>XGBoost (A), leave-one-pump-out</th></tr></thead><tbody>` +
      (T.paperCompare || []).map(r => `<tr><td>${r.metric}</td><td>${r.paper}</td><td><b>${r.lopo}</b></td></tr>`).join("") + "</tbody></table>";
  }

  /* ---------------- TRANSFORMERS ---------------- */
  function transformers() {
    const TF = T.transformers; if (!TF) return;
    $("ttfModels").innerHTML = `<table class="dt"><thead><tr><th>Model</th><th>Tokenisation</th><th>Encoder</th><th>Parameters</th><th>Training</th><th>Evaluation</th></tr></thead><tbody>` +
      TF.models.filter(m => !/random/.test(m.split)).map(m => `<tr><td><b>${m.name}</b></td><td>${m.tokens}</td><td>${m.layers} layers · ${m.heads} heads · d<sub>model</sub> ${m.d} · FF ${m.ff} · dropout ${m.dropout}</td><td>${m.params ? m.params.toLocaleString("en-US") : "n/r"}</td><td class="small">${m.train}</td><td>${m.split}</td></tr>`).join("") + "</tbody></table>";

    const order = ["pure", "hybrid2"];
    const items = order.map(id => ({ id, m: TF.models.find(x => x.id === id) }));
    const tabsEl = $("ttfTabs"); tabsEl.innerHTML = "";
    function show(it) {
      const cm = TF.cm[it.id], m = metrics(cm);
      cmTable($("ttfCM"), cm, `${it.m.name} · ${it.m.split} · n = ${m.n.toLocaleString("en-US")} test spectra`);
      $("ttfKpi").innerHTML = [["Accuracy", pct(m.acc, 2)], ["Macro-F1", f3(m.macro)], ["Weighted F1", f3(m.weighted)], ["Balanced acc.", f3(m.bacc)], ["Misalignment recall", pct(m.R[1], 1)]]
        .map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join("");
      Charts.make("ttfF1", {
        type: "bar",
        data: { labels: T.classes, datasets: [
          { label: "precision", data: m.P, backgroundColor: "#3d8bfd" },
          { label: "recall", data: m.R, backgroundColor: "#19c3b1" },
          { label: "F1", data: m.F, backgroundColor: "#f2a600" }] },
        options: { scales: { y: { min: 0, max: 1 }, x: { grid: { display: false } } }, plugins: { title: { text: "Per-class precision, recall and F1 (from the confusion matrix)" } } }
      });
    }
    items.forEach((it, i) => {
      const b = document.createElement("button"); b.type = "button"; b.textContent = it.m.name;
      b.onclick = () => { [...tabsEl.children].forEach(x => x.classList.remove("on")); b.classList.add("on"); show(it); };
      if (!i) b.classList.add("on"); tabsEl.appendChild(b);
    });
    show(items[0]);

    const F = TF.pureFolds;
    Charts.make("ttfFolds", {
      type: "bar",
      data: { labels: F.map(r => "pump " + r.pump), datasets: [
        { label: "accuracy", data: F.map(r => r.acc), backgroundColor: "#3d8bfd" },
        { label: "macro-F1 (classes present in the pump)", data: F.map(r => r.f1present), backgroundColor: "#f2a600" },
        { label: "macro-F1 (all 5 classes)", data: F.map(r => r.f1all), backgroundColor: "#8b7bff" }] },
      options: { scales: { y: { min: 0, max: 1 }, x: { grid: { display: false } } },
        plugins: { title: { text: "Pure Transformer: one model per held-out pump (11 folds)" },
          tooltip: { callbacks: { afterBody: c => { const r = F[c[0].dataIndex]; return `test spectra ${r.n} · best val macro-F1 ${r.val.toFixed(4)} · epoch ${r.epoch}`; } } } } }
    });

    $("ttfRecipes").innerHTML = `<table class="dt"><thead><tr><th>Model (spectrum 0–4X, 94 patches of 16)</th><th>Accuracy</th><th>Macro-F1</th><th>Balanced acc.</th><th>Normal FPR</th></tr></thead><tbody>` +
      TF.recipes.map(r => `<tr><td>${r.name}</td><td>${pct(r.acc)}</td><td>${f3(r.f1)}</td><td>${pct(r.bacc)}</td><td>${pct(r.fpr)}</td></tr>`).join("") + "</tbody></table>";
  }

  /* ---------------- FEW-SHOT ---------------- */
  function fewshot() {
    const FS = T.fewshot; if (!FS) return;
    Charts.make("tfsLadder", {
      type: "bar",
      data: { labels: FS.ladder.map(r => r.step), datasets: [
        { label: "macro-F1", data: FS.ladder.map(r => r.f1), backgroundColor: "#f2a600" },
        { label: "balanced accuracy", data: FS.ladder.map(r => r.bacc), backgroundColor: "#3d8bfd" },
        { label: "Misalignment recall", data: FS.ladder.map(r => r.mis), backgroundColor: "#ff5a4e" }] },
      options: { scales: { y: { min: 0.4, max: 0.9 }, x: { grid: { display: false }, ticks: { autoSkip: false, maxRotation: 0, callback: function (v) { const s = this.getLabelForValue(v); return s.length > 26 ? s.match(/.{1,26}(\s|$)/g).map(x => x.trim()) : s; } } } },
        plugins: { title: { text: "Random Forest: gain from each added piece of information about the new pump (axis from 0.4)" } } }
    });
    $("tfsMain").innerHTML = `<table class="dt"><thead><tr><th>Model (held-out pump)</th><th>Macro-F1</th><th>Accuracy</th><th>Balanced acc.</th><th>False alarms</th><th>Misalignment recall</th></tr></thead><tbody>` +
      FS.main.map(r => `<tr${/few-shot model/.test(r.name) ? ' class="best"' : ""}><td>${r.name}</td><td>${f3(r.f1)}</td><td>${pct(r.acc)}</td><td>${pct(r.bacc)}</td><td>${pct(r.fa)}</td><td>${pct(r.mis)}</td></tr>`).join("") + "</tbody></table>";
    $("tfsVersions").innerHTML = `<table class="dt"><thead><tr><th>Version</th><th>Macro-F1</th><th>Balanced acc.</th><th>False alarms</th><th>Misalignment recall</th></tr></thead><tbody>` +
      FS.versions.map(r => `<tr${/^Final/.test(r.name) ? ' class="best"' : ""}><td>${r.name}</td><td>${f3(r.f1)}</td><td>${f3(r.bacc)}</td><td>${f3(r.fa)}</td><td>${r.mis.toFixed(2)}</td></tr>`).join("") + "</tbody></table>";
    if ($("tfsRandom")) { const R = FS.random;
    Charts.make("tfsRandom", {
      type: "bar",
      data: { labels: R.map(r => r.name), datasets: [{ label: "macro-F1 (mean of 10 splits)", data: R.map(r => r.f1), backgroundColor: R.map(r => /^Few-shot/.test(r.name) ? "#f2a600" : "#8fa6ba") }] },
      options: { indexAxis: "y", scales: { x: { min: 0.6, max: 0.92, title: { text: "macro-F1 (axis from 0.6)" } }, y: { grid: { display: false } } },
        plugins: { legend: { display: false }, title: { text: "Random 75/25 split (10 stratified splits): reference only" },
          tooltip: { callbacks: { afterLabel: c => { const r = R[c.dataIndex]; return `± ${r.sd.toFixed(3)} (sd over splits) · accuracy ${r.acc.toFixed(3)} · false alarms ${r.fa.toFixed(3)} · Misalignment recall ${r.mis.toFixed(3)}`; } } } } }
    }); }
    $("tfsClass").innerHTML = `<table class="dt"><thead><tr><th>Class</th><th>Share</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>` +
      FS.perClassRF5.map(r => `<tr${r.f1 < 0.7 ? ' class="weak"' : ""}><td>${r.cls}</td><td>${r.share}</td><td>${r.p.toFixed(2)}</td><td>${r.r.toFixed(2)}</td><td>${r.f1.toFixed(2)}</td></tr>`).join("") + "</tbody></table>";
  }

  /* ---------------- CONTINUAL-LEARNING BENCHMARK ---------------- */
  function clbench() {
    const C = T.cl; if (!C) return;
    const rows = C.board.map(r => Object.fromEntries(C.boardCols.map((k, i) => [k, r[i]])));
    const IMB = { effective_number: "effective-number class weights", "focal loss": "focal loss" };
    const NM = k => (C.names && C.names[k] ? C.names[k][0] : k), DESC = k => (C.names && C.names[k] ? C.names[k][1] : "");
    const metricsSel = [
      { label: "Macro-F1 (P3)", k: "f1P3", err: true }, { label: "Accuracy (P3)", k: "accP3" }, { label: "Macro-F1 (P2)", k: "f1P2" },
      { label: "Misalignment recall", k: "misRec" }, { label: "Rubbing recall", k: "rubRec" }, { label: "Forgetting (lower is better)", k: "forget" }];
    const colorBy = { v: "vs" };
    function draw(ms) {
      const R = rows.slice().sort((a, b) => ms.k === "forget" ? a[ms.k] - b[ms.k] : b[ms.k] - a[ms.k]);
      Charts.make("tclBoard", {
        type: "bar",
        data: { labels: R.map(r => NM(r.method)), datasets: [{ label: ms.label, data: R.map(r => r[ms.k]),
          backgroundColor: R.map(r => colorBy.v === "vs" ? VS[r.vsER] : FAM[r.family]) }] },
        options: { indexAxis: "y", scales: { x: { min: 0, max: 1 }, y: { grid: { display: false }, ticks: { autoSkip: false, font: { size: 11 } } } },
          plugins: { legend: { display: false }, title: { text: `S1 class-incremental · ${ms.label} · 5 seeds` },
            tooltip: { callbacks: { afterLabel: c => { const r = R[c.dataIndex]; return [DESC(r.method), `family: ${r.family} · fidelity: ${r.label}`, `macro-F1 P3 ${r.f1P3.toFixed(3)} ± ${r.sd.toFixed(3)} · vs ER: ${r.vsER}`, `train ${r.time} s/run · ${r.latency} ms/sample`]; } } } } }
      });
      $("tclLegend").innerHTML = colorBy.v === "vs"
        ? Object.entries({ "better than ER": VS.better, "not distinguishable": VS["n.d."], "worse than ER": VS.worse, "ER (reference)": VS.reference }).map(([t, c]) => `<span><i style="background:${c}"></i>${t}</span>`).join("")
        : Object.entries(FAM).map(([t, c]) => `<span><i style="background:${c}"></i>${t}</span>`).join("");
    }
    let cur = metricsSel[0];
    const tb = $("tclMetric"); tb.innerHTML = "";
    metricsSel.forEach((m, i) => { const b = document.createElement("button"); b.type = "button"; b.textContent = m.label; if (!i) b.classList.add("on");
      b.onclick = () => { [...tb.children].forEach(x => x.classList.remove("on")); b.classList.add("on"); cur = m; draw(m); }; tb.appendChild(b); });
    const tc = $("tclColor"); tc.innerHTML = "";
    [["Colour: statistical verdict vs ER", "vs"], ["Colour: method family", "fam"]].forEach(([t, v], i) => { const b = document.createElement("button"); b.type = "button"; b.textContent = t; if (!i) b.classList.add("on");
      b.onclick = () => { [...tc.children].forEach(x => x.classList.remove("on")); b.classList.add("on"); colorBy.v = v; draw(cur); }; tc.appendChild(b); });
    draw(cur);

    $("tclTable").innerHTML = `<table class="dt dense"><thead><tr><th>#</th><th>Method</th><th>Family</th><th>Fidelity</th><th>Macro-F1 P3</th><th>Acc. P3</th><th>Macro-F1 P2</th><th>Mis. rec.</th><th>Rub. rec.</th><th>Forgetting</th><th>Time (s)</th><th>Latency (ms)</th><th>vs ER</th></tr></thead><tbody>` +
      rows.map((r, i) => `<tr><td>${i + 1}</td><td title="${DESC(r.method)}"><b>${NM(r.method)}</b></td><td>${r.family}</td><td><span class="lab ${r.label.toLowerCase().replace(/[^a-z]/g, "")}">${r.label}</span></td><td>${r.f1P3.toFixed(3)} ± ${r.sd.toFixed(3)}</td><td>${r.accP3.toFixed(3)}</td><td>${r.f1P2.toFixed(3)}</td><td>${r.misRec.toFixed(3)}</td><td>${r.rubRec.toFixed(3)}</td><td>${r.forget.toFixed(3)}</td><td>${r.time.toFixed(1)}</td><td>${r.latency.toFixed(2)}</td><td><span class="vs" style="color:${VS[r.vsER]}">${r.vsER === "n.d." ? "not dist." : r.vsER}</span></td></tr>`).join("") + "</tbody></table>";

    // robustness heat table
    const rb = C.robust, heat = v => v == null ? "transparent" : `hsl(${(v - 0.25) / 0.6 * 140},60%,${30 + v * 12}%)`;
    $("tclRobust").innerHTML = `<table class="heat"><thead><tr><th>Method</th><th>S1, P3 (main)</th>${rb.cols.map(c => `<th>${c}</th>`).join("")}</tr></thead><tbody>` +
      rb.rows.map(([m, v]) => { const p3 = rows.find(r => r.method === m); return `<tr><th title="${DESC(m)}">${NM(m)}</th>` + [p3 ? p3.f1P3 : null].concat(v).map(x => `<td style="background:${heat(x)}">${x == null ? "–" : x.toFixed(3)}</td>`).join("") + "</tr>"; }).join("") + "</tbody></table>";

    const mem = C.memory, pal = ["#f2a600", "#3d8bfd", "#ff5a4e", "#19c3b1", "#8b7bff"];
    Charts.make("tclMem", {
      type: "line",
      data: { labels: mem.sizes.map(s => "M = " + s), datasets: mem.rows.map(([m, v], i) => ({ label: NM(m), data: v, borderColor: pal[i], backgroundColor: pal[i], pointRadius: 4 })) },
      options: { scales: { y: { min: 0.2, max: 0.7, title: { text: "macro-F1 (axis from 0.2)" } } }, plugins: { title: { text: "Replay-memory size (S1, P3, 5 seeds)" } } }
    });
    const inp = C.inputs;
    Charts.make("tclInput", {
      type: "bar",
      data: { labels: inp.rows.map(r => NM(r[0])), datasets: inp.cols.map((c, j) => ({ label: c, data: inp.rows.map(r => r[1][j]), backgroundColor: ["#f2a600", "#3d8bfd", "#8b7bff"][j] })) },
      options: { scales: { y: { min: 0, max: 0.8 }, x: { grid: { display: false } } }, plugins: { title: { text: "Input representation (S1, P3, 5 seeds)" } } }
    });
    $("tclImb").innerHTML = `<table class="dt"><thead><tr><th>Method</th><th>Best strategy</th><th>Macro-F1</th><th>No strategy</th><th>Verdict</th></tr></thead><tbody>` +
      C.imbalance.map(r => `<tr><td>${NM(r.method)}</td><td>${IMB[r.best] || r.best}</td><td>${r.bestF1.toFixed(3)}</td><td>${r.none.toFixed(3)}</td><td>${r.verdict}</td></tr>`).join("") + "</tbody></table>";
    $("tclAudit").innerHTML = `<table class="dt"><thead><tr><th>Method</th><th>What the paper does</th><th>Gap in the implementation</th><th>Label</th></tr></thead><tbody>` +
      C.audit.map(r => `<tr><td><b>${NM(r.method)}</b></td><td>${r.paper}</td><td>${r.gap}</td><td><span class="lab ${r.label.toLowerCase().replace(/[^a-z]/g, "")}">${r.label}</span></td></tr>`).join("") + "</tbody></table>";
  }


  /* ---------------- COMPARISON ---------------- */
  const PC = { classical: "#3d8bfd", transformer: "#8b7bff", fewshot: "#f2a600", continual: "#19c3b1" };
  const PN = { classical: "Classical ML", transformer: "Transformer", fewshot: "Few-shot learning", continual: "Continual learning" };
  const FULL = {
    "SAP-TF, no pre-training": "Spectrum Transformer after Gialis et al. (2026), trained from scratch on labels",
    "SAP-TF, pre-trained": "Spectrum Transformer after Gialis et al. (2026): self-supervised pre-training on the training pumps, then fine-tuning",
    "Ding-TF": "Transformer after Ding et al. (2022): 6 layers, 8 heads, trained on labels",
    "Pure Transformer": "Encoder-only Transformer on 757 patches of 16 bins of the full 12,103-bin spectrum",
    "Hybrid CNN-Transformer v2": "Conv1D front-end followed by a Transformer encoder on the full spectrum",
    "iCaRL, 26-method benchmark": "iCaRL after the third stage · 26-method benchmark: 7 features, memory M = 50, 5 seeds",
    "iCaRL, integrated benchmark": "iCaRL after the third stage · integrated benchmark: 45 features, memory M = 200, 3 seeds",
    "LightGBM, 45 features + 5 samples (integrated benchmark)": "LightGBM on 7 provided + 38 harmonic features, trained on the 10 training pumps plus 5 labelled spectra per class of the test pump (setting FS2, 3 seeds)",
    "SLDA, integrated benchmark": "Streaming Linear Discriminant Analysis, no replay memory · integrated benchmark: 45 features",
    "Dynamic expansion (CL)": "Dynamically Expandable Representation (Yan et al., 2021), after the third stage",
    "GDumb (CL)": "GDumb: Greedy sampler and Dumb learner, after the third stage",
    "CL joint training (upper bound)": "Continual-learning upper bound: one MLP trained on all classes at once",
    "CL fine-tune (lower bound)": "Continual-learning lower bound: trains on each stage in turn, nothing kept",
    "CL joint + P7 adaptation": "Joint upper bound, then adapted with 5 labelled spectra per class of the test pump (protocol P7)",
    "Dynamic expansion + P7": "Dynamically Expandable Representation, adapted with 5 labelled spectra per class (P7)",
    "MEMO + P7": "MEMO (Memory-efficient Expandable Model), adapted with 5 labelled spectra per class (P7)",
    "DER++ + P7": "Dark Experience Replay++, adapted with 5 labelled spectra per class (P7)",
    "CL fine-tune + P7": "Fine-tuning lower bound, adapted with 5 labelled spectra per class (P7)",
    "ER + P7": "Experience Replay, adapted with 5 labelled spectra per class (P7)"
  };
  function compare() {
    const C = T.compare; if (!C) return;
    const sets = [{ label: "No samples of the test pump", k: "zero" }, { label: "1 labelled sample per class", k: "one" }, { label: "5 labelled samples per class", k: "five" }];
    Charts.tabs($("cmpTabs"), sets, it => {
      const R = C[it.k];
      Charts.make("cmpChart", {
        type: "bar",
        data: { labels: R.map(r => r[0]), datasets: [{ label: "macro-F1", data: R.map(r => r[2]), backgroundColor: R.map(r => PC[r[1]]) }] },
        options: { indexAxis: "y", scales: { x: { min: 0, max: 1, title: { text: "macro-F1, leave-one-pump-out (11 pumps pooled)" } }, y: { grid: { display: false }, ticks: { autoSkip: false } } },
          plugins: { legend: { labels: { generateLabels: () => Object.entries({ "classical ML": PC.classical, "Transformers": PC.transformer, "few-shot": PC.fewshot, "continual learning": PC.continual }).map(([t, c]) => ({ text: t, fillStyle: c, strokeStyle: c, fontColor: "#122230", pointStyle: "circle" })) } },
            title: { text: "Macro-F1 across paradigms and models · " + it.label }, tooltip: { callbacks: { title: c => R[c[0].dataIndex][0], label: c => `${PN[R[c.dataIndex][1]]} · macro-F1 ${(+c.raw).toFixed(3)}`, afterLabel: c => FULL[R[c.dataIndex][0]] || "" } } } }
      });
    });
    const M = C.mis;
    Charts.make("cmpMis", {
      type: "bar",
      data: { labels: M.map(r => r[0] + (r[2] ? " *" : "")), datasets: [{ label: "Misalignment recall", data: M.map(r => r[1]), backgroundColor: M.map(r => r[2] ? "#f2a600" : "#ff5a4e") }] },
      options: { indexAxis: "y", scales: { x: { min: 0, max: 1 }, y: { grid: { display: false }, ticks: { autoSkip: false } } },
        plugins: { legend: { display: false }, title: { text: "* used 5 labelled spectra per class of the test pump" }, tooltip: { callbacks: { label: c => pct(c.raw, 1) } } } }
    });
    const G = [["XGBoost", "Classical ML", "Extreme Gradient Boosting: boosted decision trees"], ["Ding-TF", "Transformer", "Spectrum Transformer following Ding et al. (2022)"],
      ["SAP-TF", "Transformer", "Spectrum Transformer with self-supervised pre-training, following Gialis et al. (2026)"], ["CL", "Continual learning", "Continual learning: classes arrive in stages"],
      ["iCaRL", "Continual learning", "Incremental Classifier and Representation Learning"], ["GDumb", "Continual learning", "Greedy sampler and Dumb learner"],
      ["Dynamic expansion", "Continual learning", "Dynamically Expandable Representation"], ["MEMO", "Continual learning", "Memory-efficient Expandable Model"],
      ["FOSTER", "Continual learning", "Feature Boosting and Compression"], ["LUCIR", "Continual learning", "Learning a Unified Classifier Incrementally via Rebalancing"],
      ["ER / DER++", "Continual learning", "Experience Replay / Dark Experience Replay++"], ["P7", "Protocol", "Leave-one-pump-out plus 5 labelled spectra per class of the test pump"]];
    $("cmpGloss").innerHTML = `<table class="dt"><thead><tr><th>Name</th><th>Paradigm</th><th>Meaning</th></tr></thead><tbody>` +
      G.map(r => `<tr><td><b>${r[0]}</b></td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("") + "</tbody></table>";
  }

  const INIT = { compare: [compare], "t-classical": [classical], "t-transformers": [transformers], "t-fewshot": [fewshot], "t-cl": [clbench] };
  const done = {};
  function init(id) { if (done[id]) return; done[id] = true; (INIT[id] || []).forEach(f => { try { f(); } catch (e) { console.error(id, f.name, e); } }); }
  return { init, sections: Object.keys(INIT), metrics };
})();
