/* Dataset-at-a-glance charts: class distribution and per-pump composition, computed from ESP_DATA.counts. */
window.Dataset = (function () {
  const D = window.ESP_DATA || {}, CLS = D.classes, CC = ["#7f8c99", "#3d8bfd", "#f2a600", "#19c3b1", "#ff5a4e"];
  const $ = id => document.getElementById(id);
  let done = false;
  function init() {
    if (done || !D.counts) return; done = true;
    const C = D.counts, tot = C.flat().reduce((a, b) => a + b, 0);
    const per = CLS.map((_, k) => C.reduce((a, r) => a + r[k], 0));
    const pumpsWith = CLS.map((_, k) => C.filter(r => r[k] > 0).length);
    Charts.make("classDist", {
      type: "bar",
      data: { labels: CLS, datasets: [{ label: "spectra", data: per, backgroundColor: CC }] },
      options: { scales: { y: { type: "logarithmic", title: { text: "spectra (log scale)" } }, x: { grid: { display: false } } },
        plugins: { legend: { display: false }, title: { text: "Spectra per class, all 11 pumps (log scale)" },
          tooltip: { callbacks: { label: c => `${per[c.dataIndex].toLocaleString("en-US")} spectra · ${(100 * per[c.dataIndex] / tot).toFixed(2)} %` } } } }
    });
    $("classTable").innerHTML = `<table class="dt"><thead><tr><th>Class</th><th>Spectra</th><th>Share</th><th>Pumps with the class</th><th>Ratio to Normal</th></tr></thead><tbody>` +
      CLS.map((c, k) => `<tr><td><i class="dot" style="background:${CC[k]}"></i>${c}</td><td>${per[k].toLocaleString("en-US")}</td><td>${(100 * per[k] / tot).toFixed(2)} %</td><td>${pumpsWith[k]} / 11</td><td>${k ? "1 : " + (per[0] / per[k]).toFixed(1) : "–"}</td></tr>`).join("") +
      `<tr class="tot"><td>Total</td><td>${tot.toLocaleString("en-US")}</td><td>100 %</td><td></td><td></td></tr></tbody></table>`;
    const hc = (v, k) => v ? `background:${CC[k]}${Math.round(40 + 215 * Math.min(1, v / 100) ** 0.6).toString(16).padStart(2, "0")}` : "";
    $("pumpTable").innerHTML = `<table class="heat pumps"><thead><tr><th>Pump</th><th>Spectra</th>${CLS.map(c => `<th>${c}</th>`).join("")}</tr></thead><tbody>` +
      C.map((r, p) => { const s = r.reduce((a, b) => a + b, 0); return `<tr><th>${p}${r[4] ? " ●" : ""}</th><td class="n">${s}</td>` + r.map((v, k) => `<td style="${hc(100 * v / s, k)}" title="${v} spectra">${v ? (100 * v / s).toFixed(1) : "–"}</td>`).join("") + "</tr>"; }).join("") + "</tbody></table>";
  }
  return { init };
})();
