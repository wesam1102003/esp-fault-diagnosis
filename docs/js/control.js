/* SCADA-style control room: replays real leave-one-pump-out predictions, or streams from the FastAPI service. */
window.Control = (function () {
  const D = window.ESP_DATA || {};
  const CLS = D.classes || ["Normal", "Unbalance", "Faulty sensor", "Rubbing", "Misalignment"];
  const CC = ["#7f8c99", "#3d8bfd", "#f2a600", "#19c3b1", "#ff5a4e"];
  const $ = id => document.getElementById(id);
  const API_MODEL = { lgbm: "LightGBM (A+H)", icarl: "SLDA (CL, no memory)", slda: "SLDA (CL, no memory)" }; // iCaRL classifies by nearest exemplar mean, not exported to ONNX
  const st = { pump: 4, model: "icarl", i: 0, playing: true, speed: 6, acc: 0, n: 0, alerts: 0, miss: 0, fa: 0, conf: null, ws: null, live: false, started: false, waterfall: [], cur: null, peak: [0, 0] };

  // ---- canvases ----
  const spec = $("crSpec"), sg = spec.getContext("2d");
  const tsc = $("crTsne"), tg = tsc.getContext("2d");
  const gauges = [$("g1"), $("g2")];
  function fit(c) { const d = devicePixelRatio; c.width = c.clientWidth * d; c.height = c.clientHeight * d; }
  function fitAll() { [spec, tsc, ...gauges].forEach(fit); drawTsneBase(); }

  // ---- t-SNE ----
  const T = D.tsne, rowIdx = {};
  let tsBase = null;
  if (T) T.row.forEach((r, i) => rowIdx[r] = i);
  function drawTsneBase() {
    if (!T || !tsc.width) return;
    const W = tsc.width, H = tsc.height, d = devicePixelRatio, pad = 10 * d;
    const P = T.icarl; let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    P.forEach(p => { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); });
    tsc._map = p => [pad + (p[0] - x0) / (x1 - x0) * (W - 2 * pad), pad + (p[1] - y0) / (y1 - y0) * (H - 2 * pad)];
    tg.clearRect(0, 0, W, H);
    P.forEach((p, i) => { const [x, y] = tsc._map(p); tg.fillStyle = CC[T.y[i]] + (T.y[i] ? "cc" : "55"); tg.beginPath(); tg.arc(x, y, (T.y[i] ? 2.2 : 1.6) * d, 0, 7); tg.fill(); });
    tsBase = tg.getImageData(0, 0, W, H);
  }
  function drawTsne(row, t) {
    if (!tsBase) return;
    tg.putImageData(tsBase, 0, 0);
    const d = devicePixelRatio;
    // dim everything except the watched pump
    const i = rowIdx[row];
    if (i === undefined) return;
    const [x, y] = tsc._map(T.icarl[i]);
    const r = (6 + 4 * Math.abs(Math.sin(t * 6))) * d;
    tg.strokeStyle = "#fff"; tg.lineWidth = 2 * d; tg.beginPath(); tg.arc(x, y, r, 0, 7); tg.stroke();
    tg.strokeStyle = "rgba(255,255,255,.35)"; tg.beginPath(); tg.moveTo(x, 0); tg.lineTo(x, tsc.height); tg.moveTo(0, y); tg.lineTo(tsc.width, y); tg.stroke();
  }

  // ---- gauges ----
  function gauge(c, v, label) {
    const g = c.getContext("2d"), W = c.width, H = c.height, d = devicePixelRatio;
    const cx = W / 2, cy = H * 0.82, r = Math.min(W / 2, H * 0.8) - 6 * d;
    g.clearRect(0, 0, W, H); g.lineCap = "round";
    g.lineWidth = 8 * d; g.strokeStyle = "#1d3245"; g.beginPath(); g.arc(cx, cy, r, Math.PI, 2 * Math.PI); g.stroke();
    const f = Math.max(0, Math.min(1, v));
    const grad = g.createLinearGradient(cx - r, 0, cx + r, 0); grad.addColorStop(0, "#36c46f"); grad.addColorStop(0.6, "#f2a600"); grad.addColorStop(1, "#ff5a4e");
    g.strokeStyle = grad; g.beginPath(); g.arc(cx, cy, r, Math.PI, Math.PI + f * Math.PI); g.stroke();
    g.fillStyle = "#e8f0f6"; g.font = `700 ${13 * d}px Segoe UI, Arial`; g.textAlign = "center"; g.fillText(label, cx, cy - 2 * d);
  }

  // ---- spectrum + waterfall ----
  const LO = -1, HI = 1;
  function norm(s) {
    // per-sample min/max over all stream samples is noisy; use fixed robust range from mean spectra
    return s;
  }
  let smin = Infinity, smax = -Infinity;
  if (D.stream) Object.values(D.stream).forEach(L => L.forEach(o => o.s.forEach(v => { if (v < smin) smin = v; if (v > smax) smax = v; })));
  function color(v) { // dark blue -> teal -> amber -> red
    const t = Math.max(0, Math.min(1, (v - smin) / (smax - smin)));
    const stops = [[11, 21, 32], [25, 120, 160], [25, 195, 177], [242, 166, 0], [255, 90, 78]];
    const k = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(k)), f = k - i;
    const c = stops[i].map((a, j) => Math.round(a + (stops[i + 1][j] - a) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }
  function drawSpec(cur, prev, f) {
    const W = spec.width, H = spec.height, d = devicePixelRatio; if (!W) return;
    sg.clearRect(0, 0, W, H);
    const top = H * 0.62, pad = 30 * d, w = W - pad - 10 * d;
    // grid + harmonic markers
    sg.strokeStyle = "#1d3245"; sg.lineWidth = 1; sg.font = `${10 * d}px Segoe UI, Arial`; sg.fillStyle = "#8ea3b4"; sg.textAlign = "center";
    for (let h = 0; h <= 4; h += 0.5) { const x = pad + h / 4 * w; sg.beginPath(); sg.moveTo(x, 8 * d); sg.lineTo(x, top); sg.stroke(); if (h % 1 === 0) sg.fillText(h + "X", x, top + 12 * d); }
    if (!cur) return;
    const n = cur.length, Y = v => top - 6 * d - (v - smin) / (smax - smin) * (top - 20 * d);
    const val = i => prev ? prev[i] + (cur[i] - prev[i]) * f : cur[i];
    sg.beginPath(); sg.moveTo(pad, top);
    for (let i = 0; i < n; i++) sg.lineTo(pad + i / (n - 1) * w, Y(val(i)));
    sg.lineTo(pad + w, top); sg.closePath();
    const gr = sg.createLinearGradient(0, 0, 0, top); gr.addColorStop(0, "rgba(242,166,0,.45)"); gr.addColorStop(1, "rgba(242,166,0,0)");
    sg.fillStyle = gr; sg.fill();
    sg.beginPath(); for (let i = 0; i < n; i++) { const x = pad + i / (n - 1) * w, y = Y(val(i)); i ? sg.lineTo(x, y) : sg.moveTo(x, y); }
    sg.strokeStyle = "#f2a600"; sg.lineWidth = 2 * d; sg.shadowColor = "#f2a600"; sg.shadowBlur = 10 * d; sg.stroke(); sg.shadowBlur = 0;
    // waterfall
    const rows = st.waterfall, rh = (H - top - 18 * d) / 40;
    rows.forEach((s, k) => { const y = top + 18 * d + k * rh; const cw = w / s.length; s.forEach((v, i) => { sg.fillStyle = color(v); sg.fillRect(pad + i * cw, y, cw + 1, rh + 0.5); }); });
    sg.fillStyle = "#8ea3b4"; sg.textAlign = "left"; sg.fillText("waterfall: last 40 samples", pad, H - 2 * d);
  }

  // ---- UI ----
  function confusionHTML() {
    if (!st.conf) return "";
    const head = "<tr><th></th>" + CLS.map((c, j) => `<th title="${c}">${c.split(" ")[0].slice(0, 4)}</th>`).join("") + "</tr>";
    const body = st.conf.map((row, i) => row.some(v => v) ? `<tr><th>${CLS[i].split(" ")[0].slice(0, 6)}</th>` + row.map((v, j) => `<td style="background:${v ? (i === j ? "rgba(54,196,111," : "rgba(255,90,78,") + Math.min(0.9, 0.2 + v / 30) + ")" : "transparent"}">${v || ""}</td>`).join("") + "</tr>" : "").join("");
    return `<table class="cm"><caption>true (rows) × predicted (cols)</caption>${head}${body}</table>`;
  }
  function reset() {
    Object.assign(st, { i: 0, acc: 0, n: 0, alerts: 0, miss: 0, fa: 0, waterfall: [], conf: CLS.map(() => CLS.map(() => 0)) });
    $("crFeed").innerHTML = ""; ["kAlerts", "kMiss", "kFalse"].forEach(k => $(k).textContent = 0); $("kAcc").textContent = "–";
  }
  function feed(cls, html) {
    const li = document.createElement("li"); li.className = cls; li.innerHTML = html;
    const ul = $("crFeed"); ul.prepend(li); while (ul.children.length > 30) ul.lastChild.remove();
  }
  let prevS = null, tStep = 0;
  function show(o) {
    // o: {seq,row,t,p,s,p1,p2,conf?,lat?}
    st.n++; if (o.t === o.p) st.acc++;
    st.conf[o.t][o.p]++;
    const alert = o.p !== 0;
    if (alert) st.alerts++;
    if (o.t !== 0 && o.p === 0) st.miss++;
    if (o.t === 0 && o.p !== 0) st.fa++;
    $("kAcc").textContent = (100 * st.acc / st.n).toFixed(1) + "%";
    $("kAlerts").textContent = st.alerts; $("kMiss").textContent = st.miss; $("kFalse").textContent = st.fa;
    $("crLamp").classList.toggle("alert", alert);
    $("crPred").textContent = CLS[o.p]; $("crPred").style.color = CC[o.p] === "#7f8c99" ? "#36c46f" : CC[o.p];
    $("crTrue").textContent = `ground truth: ${CLS[o.t]}${o.t === o.p ? " ✓" : " ✗"}${o.conf != null ? ` · confidence ${(o.conf * 100).toFixed(0)}%` : ""}${o.lat != null ? ` · ${o.lat.toFixed(2)} ms` : ""}`;
    $("crSeq").textContent = `pump ${st.pump} · sample #${o.seq + 1}`;
    $("crConf").innerHTML = confusionHTML();
    const now = new Date().toLocaleTimeString();
    if (o.t !== 0 || o.p !== 0) {
      const cls = o.t === o.p ? "ok" : (o.p === 0 ? "miss" : "bad");
      const msg = o.t === o.p ? `<b>${CLS[o.p]}</b> detected` : o.p === 0 ? `<b>missed</b> ${CLS[o.t]}` : `<b>${CLS[o.p]}</b> flagged, truth ${CLS[o.t]}`;
      feed(cls, `<span class="ts">${now}</span> P${st.pump} · ${msg}`);
    }
    prevS = st.cur ? st.cur.s : null; st.cur = o; tStep = performance.now();
    st.waterfall.unshift(o.s); if (st.waterfall.length > 40) st.waterfall.pop();
    st.peak = [o.p1, o.p2];
  }
  // log-peak ranges for gauges
  let p1r = [0, 1], p2r = [0, 1];
  if (D.stream) { const a = [], b = []; Object.values(D.stream).forEach(L => L.forEach(o => { a.push(o.p1); b.push(o.p2); })); a.sort((x, y) => x - y); b.sort((x, y) => x - y); p1r = [a[a.length * 0.02 | 0], a[a.length * 0.98 | 0]]; p2r = [b[b.length * 0.02 | 0], b[b.length * 0.98 | 0]]; }
  const gv = (v, r) => (v - r[0]) / (r[1] - r[0]);

  function stepReplay() {
    const L = (D.stream || {})[st.pump]; if (!L || !L.length) return;
    const o = L[st.i % L.length]; st.i++;
    if (st.i % L.length === 0) reset();
    const p = o[st.model]; if (p < 0) return;
    show({ seq: st.i - 1, row: o.r, t: o.t, p, s: o.s, p1: o.p1, p2: o.p2 });
  }
  function connectLive() {
    if (st.ws) { st.ws.close(); st.ws = null; }
    const url = `ws://localhost:8000/ws/stream?pump=${st.pump}&model=${encodeURIComponent(API_MODEL[st.model])}&hz=${st.speed}`;
    let ws; try { ws = new WebSocket(url); } catch (e) { return liveFail(); }
    st.ws = ws; reset();
    ws.onopen = () => { $("crSource").innerHTML = `<b style="color:#36c46f">● LIVE</b> streaming from the FastAPI service (${API_MODEL[st.model]}, ONNX Runtime). The deployed model is trained on all pumps, so these are not unseen-pump scores.`; };
    ws.onmessage = ev => {
      const m = JSON.parse(ev.data); if (m.done || m.error) return;
      const s = m.spectrum_0_4x.filter((_, i) => i % 5 === 0 || true);
      const s80 = Array.from({ length: 80 }, (_, i) => s[Math.floor(i * s.length / 80)]);
      show({ seq: m.seq, row: m.row, t: CLS.indexOf(m.true), p: CLS.indexOf(m.pred), s: s80, p1: m.peak1x_log, p2: m.peak2x_log, conf: m.confidence, lat: m.latency_ms });
    };
    ws.onerror = liveFail;
    ws.onclose = () => { if (st.live) liveFail(); };
  }
  function liveFail() {
    st.live = false; st.ws = null; $("crLive").classList.remove("on"); $("crLive").textContent = "Live API";
    $("crSource").innerHTML = "Could not reach <code>ws://localhost:8000</code>. Start the service with <code>uvicorn service.app:app</code>, then press Live API again. Showing the offline replay of leave-one-pump-out predictions.";
  }

  let last = 0;
  function loop(t) {
    requestAnimationFrame(loop);
    if (!st.started) return;
    if (!st.live && st.playing && t - last > 1000 / st.speed) { last = t; stepReplay(); }
    const f = Math.min(1, (performance.now() - tStep) / Math.min(400, 1000 / st.speed));
    drawSpec(st.cur && st.cur.s, prevS, f);
    gauge(gauges[0], gv(st.peak[0], p1r), "1X"); gauge(gauges[1], gv(st.peak[1], p2r), "2X");
    if (st.cur) drawTsne(st.cur.row, t / 1000);
  }

  function init() {
    if (st.started) return;
    const sel = $("crPump");
    for (let p = 0; p < 11; p++) { const o = document.createElement("option"); o.value = p; o.textContent = `Pump ${p}${p === 4 || p === 9 ? " (has Misalignment)" : ""}`; if (p === 4) o.selected = true; sel.appendChild(o); }
    sel.onchange = () => { st.pump = +sel.value; reset(); if (st.live) connectLive(); };
    $("crModel").onchange = e => { st.model = e.target.value; reset(); if (st.live) connectLive(); };
    $("crSpeed").oninput = e => { st.speed = +e.target.value; };
    $("crPlay").onclick = () => { st.playing = !st.playing; $("crPlay").textContent = st.playing ? "Pause" : "Play"; };
    $("crLive").onclick = () => {
      st.live = !st.live; $("crLive").classList.toggle("on", st.live); $("crLive").textContent = st.live ? "Stop live" : "Live API";
      if (st.live) connectLive(); else { st.ws && st.ws.close(); reset(); $("crSource").textContent = "Replay of real leave-one-pump-out predictions."; }
    };
    reset(); fitAll(); new ResizeObserver(fitAll).observe($("control"));
    st.started = true; requestAnimationFrame(loop);
  }
  return { init, st };
})();
