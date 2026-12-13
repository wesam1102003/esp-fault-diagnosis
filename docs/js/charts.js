/* All static charts and interactive explainers. Every number comes from window.ESP_DATA (generated from results/). */
window.Charts = (function () {
  const D = window.ESP_DATA || {};
  const CLS = D.classes || ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment"];
  const CC = ["#7f8c99", "#3d8bfd", "#f2a600", "#19c3b1", "#ff5a4e"];
  const HI = ["iCaRL", "SLDA", "Joint-LGBM"];
  const $ = id => document.getElementById(id);
  const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (+v).toFixed(d);
  const charts = {};

  Chart.defaults.font.family = '"Segoe UI",system-ui,Roboto,Arial,sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.animation.duration = 1100;
  Chart.defaults.plugins.tooltip.backgroundColor = "rgba(6,11,18,.92)";
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.cornerRadius = 8;
  Chart.defaults.elements.bar.borderRadius = 4;
  Chart.defaults.elements.line.borderWidth = 2;
  Chart.defaults.elements.point.radius = 0;
  Chart.defaults.elements.point.hoverRadius = 5;

  function theme(canvas) {
    const light = !!canvas.closest(".panel.light");
    return { ink: light ? "#122230" : "#e8f0f6", muted: light ? "#56697a" : "#8ea3b4", grid: light ? "rgba(18,34,48,.08)" : "rgba(142,163,180,.12)" };
  }
  function make(id, cfg) {
    const c = $(id); if (!c) return null;
    const t = theme(c);
    cfg.options = cfg.options || {};
    const o = cfg.options;
    o.responsive = true; o.maintainAspectRatio = false;
    o.plugins = Object.assign({ legend: { labels: { color: t.ink, boxWidth: 12, usePointStyle: true } }, title: {} }, o.plugins || {});
    if (o.plugins.title && o.plugins.title.text) Object.assign(o.plugins.title, { display: true, color: t.ink, font: { size: 14, weight: "600" }, align: "start", padding: { bottom: 12 } });
    if (cfg.type !== "radar" && cfg.type !== "doughnut") {
      o.scales = o.scales || {};
      ["x", "y"].forEach(a => {
        o.scales[a] = Object.assign({}, o.scales[a] || {});
        o.scales[a].ticks = Object.assign({ color: t.muted }, o.scales[a].ticks || {});
        o.scales[a].grid = Object.assign({ color: t.grid, drawTicks: false }, o.scales[a].grid || {});
        o.scales[a].border = { display: false };
        if (o.scales[a].title && o.scales[a].title.text) Object.assign(o.scales[a].title, { display: true, color: t.muted });
      });
    }
    charts[id] && charts[id].destroy();
    charts[id] = new Chart(c, cfg);
    return charts[id];
  }
  function tabs(el, items, onPick, start = 0) {
    el.innerHTML = "";
    items.forEach((it, i) => {
      const b = document.createElement("button"); b.textContent = it.label || it; b.type = "button";
      b.onclick = () => { [...el.children].forEach(x => x.classList.remove("on")); b.classList.add("on"); onPick(it, i); };
      el.appendChild(b);
      if (i === start) { b.classList.add("on"); }
    });
    onPick(items[start], start);
  }
  const methodColor = (m, base = "#8fa6ba") => HI.includes(m) ? "#f2a600" : base;

  /* ---------------- DATA section ---------------- */
  function legend() {
    $("classLegend").innerHTML = CLS.map((c, i) => `<span><i style="background:${CC[i]}"></i>${c}</span>`).join("");
  }
  function spectra() {
    if (!D.meanSpectra) return;
    const n = D.meanSpectra[0].length, xs = Array.from({ length: n }, (_, i) => (i * 4 / n).toFixed(2));
    const items = [{ label: "All five classes", k: [0, 1, 2, 3, 4] }].concat(CLS.slice(1).map((c, i) => ({ label: c + " vs Normal", k: [0, i + 1] })));
    tabs($("specTabs"), items, it => {
      make("specChart", {
        type: "line",
        data: { labels: xs, datasets: it.k.map(k => ({ label: CLS[k], data: D.meanSpectra[k], borderColor: CC[k], backgroundColor: CC[k] + "22", fill: it.k.length === 2 && k > 0, tension: .25, borderWidth: k === 0 ? 1.5 : 2 })) },
        options: {
          interaction: { mode: "index", intersect: false },
          scales: { x: { title: { text: "frequency (× running speed)" }, ticks: { autoSkip: false, maxRotation: 0, callback: (v, i) => (i % (n / 8) === 0 ? (+xs[i]) + "X" : null) }, grid: { color: (c) => (c.index % (n / 4) === 0 ? "rgba(142,163,180,.18)" : "transparent") } }, y: { title: { text: "mean log amplitude" } } },
          plugins: { tooltip: { callbacks: { title: a => a[0].label + "X" } } }
        }
      });
    });
  }

  /* 3D "city": pump x class towers */
  function city() {
    const canvas = $("city3d"), tip = $("cityTip"); if (!canvas || !D.counts) return;
    const R = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    R.setPixelRatio(Math.min(devicePixelRatio, 2));
    const S = new THREE.Scene(), cam = new THREE.PerspectiveCamera(38, 1, 0.1, 200);
    S.add(new THREE.HemisphereLight(0xcfe6ff, 0x0b1520, 1.1));
    const dl = new THREE.DirectionalLight(0xffffff, 1.4); dl.position.set(8, 14, 6); S.add(dl);
    const G = new THREE.Group(); S.add(G);
    const base = new THREE.Mesh(new THREE.BoxGeometry(12.5, 0.12, 6.4), new THREE.MeshStandardMaterial({ color: 0x0f1d2b, metalness: .3, roughness: .8 }));
    base.position.y = -0.06; G.add(base);
    const grid = new THREE.GridHelper(13, 13, 0x1d3245, 0x1d3245); grid.position.y = 0.001; G.add(grid);
    const bars = [];
    D.counts.forEach((row, p) => row.forEach((n, c) => {
      if (!n) return;
      const h = Math.log10(n + 1) * 1.6;
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.62, 1, 0.62), new THREE.MeshStandardMaterial({ color: CC[c], metalness: .25, roughness: .45, emissive: c === 4 ? 0x401010 : 0x000000 }));
      m.position.set(-5.5 + p * 1.1, 0, -2.4 + c * 1.2);
      m.scale.y = 0.001; m.userData = { p, c, n, h }; G.add(m); bars.push(m);
    }));
    function label(text, x, z, color = "#8ea3b4") {
      const cv = document.createElement("canvas"); cv.width = 128; cv.height = 48;
      const g = cv.getContext("2d"); g.fillStyle = color; g.font = "bold 26px Segoe UI, Arial"; g.textAlign = "center"; g.fillText(text, 64, 34);
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(cv), transparent: true }));
      sp.scale.set(1.2, 0.45, 1); sp.position.set(x, 0.3, z); G.add(sp);
    }
    for (let p = 0; p < 11; p++) label("P" + p, -5.5 + p * 1.1, 3.4, p === 4 || p === 9 ? "#ff5a4e" : "#8ea3b4");
    let rotY = -0.5, rotX = 0.62, drag = false, px = 0, py = 0, grown = false;
    function size() { const w = canvas.clientWidth, h = canvas.clientHeight; R.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
    new ResizeObserver(size).observe(canvas); size();
    canvas.addEventListener("pointerdown", e => { drag = true; px = e.clientX; py = e.clientY; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointerup", () => drag = false);
    const ray = new THREE.Raycaster(), mv = new THREE.Vector2();
    canvas.addEventListener("pointermove", e => {
      const r = canvas.getBoundingClientRect();
      if (drag) { rotY += (e.clientX - px) * 0.008; rotX = Math.max(0.15, Math.min(1.25, rotX + (e.clientY - py) * 0.005)); px = e.clientX; py = e.clientY; }
      mv.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
      ray.setFromCamera(mv, cam);
      const hit = ray.intersectObjects(bars)[0];
      bars.forEach(b => b.material.emissive.setHex(b.userData.c === 4 ? 0x401010 : 0));
      if (hit) {
        const u = hit.object.userData; hit.object.material.emissive.setHex(0x333333);
        tip.style.opacity = 1; tip.style.left = (e.clientX - r.left + 14) + "px"; tip.style.top = (e.clientY - r.top - 10) + "px";
        const pt = D.counts[u.p].reduce((a, b) => a + b, 0), ct = D.counts.reduce((a, r) => a + r[u.c], 0);
        tip.innerHTML = `<b>Pump ${u.p}</b> · ${CLS[u.c]}<br>${u.n} spectra · ${(100 * u.n / pt).toFixed(1)} % of pump ${u.p}<br>${(100 * u.n / ct).toFixed(1)} % of all ${CLS[u.c]} spectra`;
      } else tip.style.opacity = 0;
    });
    canvas.addEventListener("pointerleave", () => tip.style.opacity = 0);
    let vis = false;
    new IntersectionObserver(es => es.forEach(e => {
      vis = e.isIntersecting;
      if (vis && !grown) { grown = true; bars.forEach((b, i) => gsap.to(b.scale, { y: b.userData.h, duration: 1.2, delay: 0.15 + (b.userData.p * 0.06) + b.userData.c * 0.05, ease: "elastic.out(1,0.6)", onUpdate: () => { b.position.y = b.scale.y / 2; } })); }
    })).observe(canvas);
    (function loop() {
      requestAnimationFrame(loop); if (!vis) return;
      if (!drag) rotY += 0.0018;
      const r = 18.5; cam.position.set(Math.sin(rotY) * Math.cos(rotX) * r, Math.sin(rotX) * r, Math.cos(rotY) * Math.cos(rotX) * r); cam.lookAt(0, 0.8, 0);
      R.render(S, cam);
    })();
  }

  /* ---------------- PARADIGM cards ---------------- */
  function paradigms() {
    const ml = D.mlops || [], fs = D.fewshot || [], lb = (D.leaderboard || {}).P3 || [];
    const get = (arr, k, v) => arr.find(r => r[k] === v);
    const set = (id, v) => { const el = $(id); if (el && v != null) el.dataset.count = v; };
    const xg = get(ml, "model", "XGBoost (A)"), tf = get(ml, "model", "Transformer (MTST, CE)");
    const te = fs.filter(r => r.setting === "FS2" && /TEML|ProtoNet \(TEE\)/.test(r.method)).sort((a, b) => b.macro_f1 - a.macro_f1)[0];
    const ic = get(lb, "method", "iCaRL");
    set("pm-cl", xg && xg.macro_f1); set("pm-tf", tf && tf.macro_f1); set("pm-fs", te && te.macro_f1); set("pm-cl2", ic && ic.macro_f1);
    if (te) { const s = $("pm-fs").nextElementSibling; s.textContent = `macro-F1, ${te.method}, 5-shot on a new pump`; }
  }

  /* ---------------- SPLITS ---------------- */
  const RULES = {
    P2: ["P2 · Stratified group 4-fold", "Whole pumps are held out. Pumps 4 and 9, the only two with Misalignment, are placed in different folds, so whenever one is tested the other supplies Misalignment for training."],
    P3: ["P3 · Leave-one-pump-out (primary)", "Eleven folds, one unseen pump each. Classes a pump does not have are masked (NaN), not scored as zero."],
    P4: ["P4 · Leave-3-pumps-out ×10", "Ten random draws of 3 test pumps, constrained so a minority class is present in every test set."],
    P2R: ["P2-R · Repeated group partitions", "Five different pump-to-fold partitions. The spread shows how much the score depends on which pumps land together."]
  };
  function splitsView() {
    const ring = $("pumpRing"); if (!ring || !D.splits) return;
    ring.innerHTML = "";
    const nodes = [];
    for (let p = 0; p < 11; p++) {
      const a = -Math.PI / 2 + p / 11 * Math.PI * 2;
      const n = document.createElement("div"); n.className = "pumpNode" + (p === 4 || p === 9 ? " mis" : "");
      n.style.left = (50 + Math.cos(a) * 40) + "%"; n.style.top = (50 + Math.sin(a) * 40) + "%";
      const tot = D.counts ? D.counts[p].reduce((s, v) => s + v, 0) : "";
      n.innerHTML = `Pump ${p}<small>${tot} spectra</small>`; ring.appendChild(n); nodes.push(n);
    }
    const prots = ["P2", "P3", "P4", "P2R"].filter(k => D.splits[k]);
    let prot = "P2", fold = 0, timer = null;
    function render() {
      const F = prot === "P1" ? [{ train: [], val: [], test: [] }, {}, {}, {}, {}] : D.splits[prot];
      const f = F[fold];
      nodes.forEach((n, p) => {
        n.classList.remove("val", "test", "mixed");
        if (prot === "P1") n.classList.add("mixed");
        else if (f.test.includes(p)) n.classList.add("test");
        else if (f.val.includes(p)) n.classList.add("val");
      });
      $("splitName").textContent = RULES[prot][0]; $("splitRule").textContent = RULES[prot][1];
      $("foldLabel").textContent = `fold ${fold + 1} / ${F.length}`;
      gsap.fromTo(".pumpNode.test", { scale: 0.7 }, { scale: 1.15, duration: 0.5, ease: "back.out(3)" });
    }
    const len = () => prot === "P1" ? 5 : D.splits[prot].length;
    $("foldPrev").onclick = () => { fold = (fold - 1 + len()) % len(); render(); };
    $("foldNext").onclick = () => { fold = (fold + 1) % len(); render(); };
    $("foldPlay").onclick = () => {
      if (timer) { clearInterval(timer); timer = null; $("foldPlay").textContent = "auto ▶"; return; }
      $("foldPlay").textContent = "stop ■"; timer = setInterval(() => { fold = (fold + 1) % len(); render(); }, 1500);
    };
    tabs($("splitTabs"), prots, p => { prot = p; fold = 0; render(); }, prots.indexOf("P2"));
  }
  function leak() {
    const lb = D.leaderboard; if (!lb) return;
    const order = (lb.P3 || []).slice().sort((a, b) => b.macro_f1 - a.macro_f1).slice(0, 9).map(r => r.method);
    const val = (p, m) => { const r = (lb[p] || []).find(x => x.method === m); return r ? r.macro_f1 : null; };
    make("leakChart", {
      type: "bar",
      data: {
        labels: order, datasets: [
          { label: "P1 random split (leaky)", data: order.map(m => val("P1", m)), backgroundColor: "#c4d2dd" },
          { label: "P2 group k-fold", data: order.map(m => val("P2", m)), backgroundColor: "#3d8bfd" },
          { label: "P3 leave-one-pump-out", data: order.map(m => val("P3", m)), backgroundColor: "#f2a600" }]
      },
      options: {
        scales: { y: { min: 0, max: 1, title: { text: "macro-F1" } }, x: { grid: { display: false } } },
        plugins: { title: { text: "Same model, three splits: the random split scores far higher" }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${fmt(c.raw)}` } } }
      }
    });
  }

  /* ---------------- CONTINUAL ---------------- */
  const METRICS = [
    { k: "macro_f1", label: "macro-F1" }, { k: "balanced_accuracy", label: "Balanced acc." }, { k: "accuracy", label: "Accuracy" },
    { k: "recall_misalignment", label: "Misalignment recall" }, { k: "recall_rubbing", label: "Rubbing recall" }, { k: "normal_fpr", label: "False-alarm rate", low: true }];
  function leaderboard() {
    const lb = D.leaderboard; if (!lb) return;
    let prot = "P3", met = METRICS[0];
    function draw() {
      const rows = (lb[prot] || []).filter(r => r[met.k] != null).sort((a, b) => met.low ? a[met.k] - b[met.k] : b[met.k] - a[met.k]);
      make("lbChart", {
        type: "bar",
        data: { labels: rows.map(r => r.method), datasets: [{ label: met.label, data: rows.map(r => r[met.k]), backgroundColor: rows.map(r => methodColor(r.method, "#3c5a75")), barThickness: 14 }] },
        options: {
          indexAxis: "y",
          scales: { x: { min: 0, max: 1, title: { text: met.label + (met.low ? " (lower is better)" : "") } }, y: { grid: { display: false }, ticks: { color: "#e8f0f6" } } },
          plugins: { legend: { display: false }, title: { text: `${prot}: ${met.label}, pooled over 3 seeds` }, tooltip: { callbacks: { afterTitle: c => LBN[rows[c[0].dataIndex].method] || "", label: c => { const r = rows[c.dataIndex]; return `${met.label} ${fmt(c.raw)}  ·  macro-F1 ${fmt(r.macro_f1)} ± ${fmt(r.f1_std)}`; } } } }
        }
      });
    }
    tabs($("lbProt"), ["P3", "P2", "P4"].filter(p => lb[p]).map(p => ({ label: p, p })), it => { prot = it.p; draw(); });
    tabs($("lbMetric"), METRICS, m => { met = m; draw(); });
  }
  const LBN = {
    "Joint": "Joint training: one MLP on all classes at once (upper bound)", "Cumulative": "Retrains on all data seen so far at every stage (upper bound)",
    "Finetune": "Trains on each stage in turn, nothing kept (lower bound)", "ER": "Experience Replay: memory of old spectra mixed into each batch",
    "ER-ACE": "Experience Replay with Asymmetric Cross-Entropy", "ER-CB": "Experience Replay with a class-balanced memory",
    "ER-ACE-CB": "ER-ACE with a class-balanced memory", "ER-CB-BFT": "Class-balanced Experience Replay plus balanced fine-tuning of the classifier",
    "DER++": "Dark Experience Replay++: replays stored logits and labels", "iCaRL": "Incremental Classifier and Representation Learning: herding memory, distillation, nearest-class-mean classifier",
    "GDumb": "Greedy sampler and Dumb learner: retrains on a class-balanced memory", "EWC": "Elastic Weight Consolidation (regularisation only)",
    "LwF": "Learning without Forgetting (distillation only)", "SLDA": "Streaming Linear Discriminant Analysis: running class means and shared covariance",
    "Joint-LGBM": "LightGBM gradient-boosted trees trained on all classes at once", "Replay-LGBM": "LightGBM retrained at every stage on the new stage plus the replay memory"
  };
  function rmatrix() {
    const RM = D.rmatrix; if (!RM) return;
    const grid = $("rmGrid");
    const names = Object.keys(RM);
    function color(v) { if (v == null) return ["#1d3245", "#8ea3b4"]; const h = 8 + v * 160; return [`hsl(${h},65%,${20 + v * 10}%)`, "#fff"]; }
    grid.innerHTML = "";
    const cells = [];
    for (let i = 0; i < 9; i++) { const d = document.createElement("div"); grid.appendChild(d); cells.push(d); }
    tabs($("rmTabs"), names, m => {
      const M = RM[m];
      cells.forEach((d, i) => {
        const r = Math.floor(i / 3), c = i % 3, v = c > r ? null : M[r][c];
        const [bg, fg] = color(v);
        d.style.background = bg; d.style.color = fg;
        d.title = `after stage ${r}, recall on stage ${c} classes`;
        const o = { v: 0 }; const target = v == null ? null : v;
        if (target == null) d.textContent = "·";
        else gsap.to(o, { v: target, duration: 0.8, ease: "power2.out", onUpdate: () => d.textContent = o.v.toFixed(2) });
      });
    }, names.indexOf("iCaRL") >= 0 ? names.indexOf("iCaRL") : 0);
  }
  function pareto() {
    const rows = ((D.leaderboard || {}).P3 || []).filter(r => r.recall_misalignment != null);
    make("paretoChart", {
      type: "scatter",
      data: { datasets: [{ label: "methods (P3)", data: rows.map(r => ({ x: r.macro_f1, y: r.recall_misalignment, m: r.method })), pointRadius: rows.map(r => HI.includes(r.method) ? 8 : 5), pointHoverRadius: 10, backgroundColor: rows.map(r => methodColor(r.method, "#5f86a8")), borderColor: "#060b12", borderWidth: 2 }] },
      options: {
        scales: { x: { title: { text: "macro-F1 (all classes)" }, min: 0.3, max: 0.75 }, y: { title: { text: "Misalignment recall" }, min: 0, max: 1 } },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => `${c.raw.m}: F1 ${fmt(c.raw.x)}, Mis ${fmt(c.raw.y)}` } } }
      },
      plugins: [{ id: "lbl", afterDatasetsDraw(ch) { const g = ch.ctx; g.save(); g.font = "600 11px Segoe UI, Arial"; g.fillStyle = "#e8f0f6"; ch.getDatasetMeta(0).data.forEach((pt, i) => { if (HI.includes(rows[i].method) || ["ER", "LwF", "EWC", "Cumulative"].includes(rows[i].method)) { const k = ["iCaRL","SLDA","Joint-LGBM","ER","LwF","EWC","Cumulative"].indexOf(rows[i].method); g.textAlign = k === 0 ? "right" : "left"; g.fillText(rows[i].method, pt.x + (k === 0 ? -11 : 11), pt.y + (k === 1 ? 14 : 4)); } }); g.restore(); } }]
    });
  }

  /* ---------------- CALIBRATION / ROBUSTNESS ---------------- */
  function p7() {
    const rows = D.p7; if (!rows) return;
    const methods = [...new Set(rows.map(r => r.method))];
    const modes = [["none", "no calibration", "#c4d2dd"], ["pbn", "pump-baseline normalisation", "#3d8bfd"], ["pbn+fewshot", "+ 5 labelled samples / class", "#f2a600"]];
    const v = (m, md) => { const r = rows.find(x => x.method === m && x.mode === md); return r ? r.macro_f1 : null; };
    methods.sort((a, b) => (v(b, "pbn+fewshot") || 0) - (v(a, "pbn+fewshot") || 0));
    make("p7Chart", {
      type: "bar",
      data: { labels: methods, datasets: modes.map(([k, l, c]) => ({ label: l, data: methods.map(m => v(m, k)), backgroundColor: c })) },
      options: { scales: { y: { min: 0, max: 1, title: { text: "macro-F1 on the new pump" } }, x: { grid: { display: false } } }, plugins: { title: { text: "P7: per-pump calibration" } } }
    });
  }
  const LINEC = ["#f2a600", "#3d8bfd", "#19c3b1", "#ff5a4e", "#8b7bff", "#36c46f", "#7f8c99"];
  function p5() {
    const rows = D.p5; if (!rows) return;
    const fr = ["10", "25", "50", "100"];
    const sel = rows.slice().sort((a, b) => (b["100"] || 0) - (a["100"] || 0)).slice(0, 6);
    make("p5Chart", {
      type: "line",
      data: { labels: fr.map(f => f + "%"), datasets: sel.map((r, i) => ({ label: r.method, data: fr.map(f => r[f]), borderColor: LINEC[i], backgroundColor: LINEC[i], pointRadius: 4, tension: .2 })) },
      options: { scales: { y: { min: 0.2, max: 0.8, title: { text: "macro-F1 (P2)" } }, x: { title: { text: "share of training data" } } }, plugins: { title: { text: "P5: training on 10–100% of the data" } } }
    });
  }
  function buffer() {
    const rows = D.buffer; if (!rows) return;
    const bs = ["50", "100", "200", "500", "1000"];
    const sel = rows.filter(r => bs.filter(b => r[b] != null).length >= 3);
    make("bufChart", {
      type: "line",
      data: { labels: bs, datasets: sel.map((r, i) => ({ label: r.method, data: bs.map(b => r[b]), borderColor: LINEC[i % 7], backgroundColor: LINEC[i % 7], pointRadius: 4, tension: .2, spanGaps: true })) },
      options: { scales: { y: { title: { text: "macro-F1 (P3)" } }, x: { title: { text: "replay memory (samples)" } } }, plugins: { title: { text: "Macro-F1 vs replay-memory size" } } }
    });
  }

  /* ---------------- FEW-SHOT ---------------- */
  function tokens() {
    const cv = $("tokenCanvas"); if (!cv || !D.meanSpectra) return;
    const g = cv.getContext("2d");
    let W, H; function size() { W = cv.width = cv.clientWidth * devicePixelRatio; H = cv.height = cv.clientHeight * devicePixelRatio; } size();
    new ResizeObserver(size).observe(cv);
    const sp = D.meanSpectra[1], mn = Math.min(...sp), mx = Math.max(...sp);
    const st = { cut: 0, lift: 0, cls: 0, k: 0 };
    const tl = gsap.timeline({ repeat: -1, repeatDelay: 1.2, paused: true });
    tl.to(st, { cut: 1, duration: 1.2, ease: "power2.inOut" }).to(st, { lift: 1, duration: 1.1, ease: "back.out(1.6)" }).to(st, { cls: 1, duration: 0.7 }).to(st, { k: 1, duration: 2.2, ease: "none" }).to(st, { cut: 0, lift: 0, cls: 0, k: 0, duration: 0.8 }, "+=0.8");
    new IntersectionObserver(es => es.forEach(e => e.isIntersecting ? tl.play() : tl.pause())).observe(cv);
    const T = 20;
    (function draw() {
      requestAnimationFrame(draw);
      const d = devicePixelRatio, pad = 14 * d, w = W - pad * 2, h = H - pad * 2;
      g.clearRect(0, 0, W, H);
      const tw = w / (T + 1.4);
      for (let t = 0; t < T; t++) {
        const x0 = pad + (st.lift ? (t + 1.4) * tw * st.lift + (t * w / T) * (1 - st.lift) : t * w / T);
        const y0 = pad + h * 0.05 - st.lift * h * 0.0;
        const seg = sp.slice(t * 10, t * 10 + 10);
        const segW = st.lift ? tw * 0.86 * st.lift + (w / T) * (1 - st.lift) : w / T;
        if (st.cut > 0) {
          const a = Math.min(1, st.cut * 1.4 - t / T * 0.4);
          g.fillStyle = `rgba(61,139,253,${0.10 * Math.max(a, 0) + st.lift * 0.08})`;
          g.strokeStyle = `rgba(61,139,253,${0.6 * Math.max(a, 0)})`; g.lineWidth = d;
          g.beginPath(); g.roundRect(x0, y0, segW - 3 * d, h * 0.72, 6 * d); g.fill(); if (st.lift) g.stroke();
        }
        g.strokeStyle = "#f2a600"; g.lineWidth = 1.6 * d; g.beginPath();
        seg.forEach((v, i) => { const x = x0 + i / 9 * (segW - 3 * d), y = y0 + h * 0.66 - (v - mn) / (mx - mn) * h * 0.58; i ? g.lineTo(x, y) : g.moveTo(x, y); });
        g.stroke();
        if (st.lift > 0.9) {
          g.fillStyle = `rgba(232,240,246,${st.lift})`; g.font = `${10 * d}px Segoe UI, Arial`; g.textAlign = "center";
          g.fillText("t" + (t + 1), x0 + segW / 2, pad + h * 0.92);
          if (st.k > 0) { const a = 0.15 + 0.85 * Math.abs(Math.sin(st.k * 6 + t * 0.7)); g.fillStyle = `rgba(25,195,177,${a * st.k})`; g.fillRect(x0, y0 - 6 * d, segW - 3 * d, 3 * d); }
        }
      }
      if (st.cls > 0) {
        g.globalAlpha = st.cls; g.fillStyle = "#ff5a4e"; g.beginPath(); g.roundRect(pad, pad + h * 0.05, tw * 0.86, h * 0.72, 6 * d); g.fill();
        g.fillStyle = "#fff"; g.font = `bold ${11 * d}px Segoe UI, Arial`; g.textAlign = "center"; g.fillText("CLS", pad + tw * 0.43, pad + h * 0.45); g.globalAlpha = 1;
      }
      g.fillStyle = "#8ea3b4"; g.font = `${11 * d}px Segoe UI, Arial`; g.textAlign = "right";
      g.fillText(st.k > 0 ? "self-attention across tokens → 64-d embedding" : st.lift > 0 ? "20 tokens × 20 bins + class token" : "Unbalance spectrum, 0–4X", W - pad, H - 4 * d);
    })();
  }
  const FS = {
    FS1: ["Fleet prototypes (LOPO)", "Meta-train on 10 pumps; class prototypes come from those pumps; classify the unseen 11th pump. No labels from the new pump."],
    FS2: ["New pump, 5-shot", "Same encoder, but each class prototype is built from 5 labelled samples of the new pump itself (the P7 support set)."],
    FS3: ["Novel fault, 5-shot", "Misalignment is removed from meta-training entirely. At test time the model sees 5 Misalignment examples from the other Misalignment pump, and must recognise it on the held-out pump."]
  };
  function fewshot() {
    const rows = D.fewshot;
    if (!rows || !rows.length) { $("fsNote").textContent = "Few-shot results are still being generated."; return; }
    const settings = Object.keys(FS).filter(s => rows.some(r => r.setting === s));
    tabs($("fsTabs"), settings.map(s => ({ label: FS[s][0], s })), it => {
      $("fsDesc").textContent = FS[it.s][1];
      const R = rows.filter(r => r.setting === it.s).sort((a, b) => b.macro_f1 - a.macro_f1);
      make("fsChart", {
        type: "bar",
        data: {
          labels: R.map(r => r.method), datasets: [
            { label: "macro-F1", data: R.map(r => r.macro_f1), backgroundColor: R.map(r => /TEML/.test(r.method) ? "#ff5a4e" : /LightGBM/.test(r.method) ? "#7f8c99" : "#f2a600") },
            { label: "Misalignment recall", data: R.map(r => r.mis), backgroundColor: "#19c3b1" }]
        },
        options: {
          scales: { y: { min: 0, max: 1 }, x: { grid: { display: false } } },
          plugins: { legend: { labels: { generateLabels: () => [["macro-F1 (TEML in red)", "#f2a600"], ["Misalignment recall", "#19c3b1"]].map(([t, c]) => ({ text: t, fillStyle: c, strokeStyle: c, fontColor: "#e8f0f6", pointStyle: "circle" })) } }, title: { text: `${FS[it.s][0]}: 3 seeds, pooled over test pumps` }, tooltip: { callbacks: { afterLabel: c => c.datasetIndex === 0 ? `± ${fmt(R[c.dataIndex].f1_std)} (seed sd) · accuracy ${fmt(R[c.dataIndex].accuracy)}` : "" } } }
        }
      });
      const teml = R.find(r => r.method === "TEML (IIO)"), best = R[0];
      $("fsNote").innerHTML = teml && best ? `Best here: <b>${best.method === "LightGBM (A+H)" ? "LightGBM on the 45 features" : best.method}</b> (${fmt(best.macro_f1)}). The paper's IIO loss with the TEE encoder reached ${fmt(teml.macro_f1)}: on ESPset's 11 pumps the plain prototype loss trains more stably. The result is reported unchanged.` : "";
    });
  }

  /* ---------------- MLOPS ---------------- */
  const PAR = { "Random Forest (A)": "classical", "XGBoost (A)": "classical", "LightGBM (A+H)": "classical", "Transformer (MTST, CE)": "sequence", "1D-CNN (spectrum)": "deep", "TEML encoder + ProtoNet (few-shot)": "few-shot", "iCaRL": "continual", "SLDA": "continual", "Replay-LGBM": "continual" };
  function mlops() {
    const rows = D.mlops; if (!rows) { $("mlopsGrid").innerHTML = "<p class='muted'>Benchmark still running.</p>"; return; }
    $("mlopsGrid").innerHTML = rows.map(r => `<div class="mcard"><div class="par">${r.paradigm || PAR[r.model] || ""}</div><h4>${r.model.replace(" (A+H)", " · 45 features").replace(" (A)", " · 7 provided features").replace("CL, ", "").replace("M=200", "memory M = 200").replace(" (MTST, CE)", " · 20 spectrum tokens, cross-entropy").replace(" (MTST tokens)", " · 20 spectrum tokens")}</h4>
      <div class="row"><span>macro-F1</span><b>${fmt(r.macro_f1)}</b></div>
      <div class="row"><span>AUC</span><b>${fmt(r.auc_macro)}</b></div>
      <div class="row"><span>ONNX latency</span><b>${r.lat_onnx_ms_1 != null ? fmt(r.lat_onnx_ms_1, 2) + " ms" : "not exported"}</b></div>
      <div class="row"><span>size</span><b>${r.onnx_kb != null ? (r.onnx_kb > 1024 ? (r.onnx_kb / 1024).toFixed(1) + " MB" : Math.round(r.onnx_kb) + " KB") : "–"}</b></div>
      <div class="row"><span>train / fold</span><b>${fmt(r.train_s_per_fold, 1)} s</b></div></div>`).join("");
    gsap.from("#mlopsGrid .mcard", { y: 40, opacity: 0, stagger: 0.07, duration: 0.7, ease: "power3.out", scrollTrigger: { trigger: "#mlopsGrid", start: "top 85%" } });
    const R = rows.filter(r => r.lat_onnx_ms_1 != null).sort((a, b) => a.lat_onnx_ms_1 - b.lat_onnx_ms_1);
    make("latChart", {
      type: "bar",
      data: { labels: R.map(r => r.model), datasets: [{ label: "single-sample latency (ms)", data: R.map(r => r.lat_onnx_ms_1), backgroundColor: "#3d8bfd" }] },
      options: { indexAxis: "y", scales: { x: { type: "logarithmic", title: { text: "ms per prediction, ONNX Runtime, log scale" } }, y: { grid: { display: false } } }, plugins: { legend: { display: false }, title: { text: "Inference latency (one spectrum)" } } }
    });
    const Q = rows.slice().sort((a, b) => b.macro_f1 - a.macro_f1);
    make("aucChart", {
      type: "bar",
      data: { labels: Q.map(r => r.model), datasets: [{ label: "macro-F1", data: Q.map(r => r.macro_f1), backgroundColor: "#f2a600" }, { label: "macro AUC", data: Q.map(r => r.auc_macro), backgroundColor: "#19c3b1" }, { label: "Misalignment recall", data: Q.map(r => r.recall_misalignment), backgroundColor: "#ff5a4e" }] },
      options: { indexAxis: "y", scales: { x: { min: 0, max: 1 }, y: { grid: { display: false } } }, plugins: { title: { text: "Quality, leave-one-pump-out" } } }
    });
  }

  const INIT = { data: [legend, spectra, city], splits: [splitsView], "t-cl": [leaderboard, rmatrix, pareto, p7, p5, buffer], "t-fewshot": [tokens, fewshot], mlops: [mlops] };
  const done = {};
  function init(section) {
    if (done[section]) return; done[section] = true;
    (INIT[section] || []).forEach(f => { try { f(); } catch (e) { console.error(section, f.name, e); } });
  }
  return { init, sections: Object.keys(INIT), fmt, CLS, CC, make, tabs };
})();
