(function (root) {
"use strict";
// ================================================================ pure core (also loaded by report2/check_live.js under node)
// Projection of normalised trained-gauge states h (Float64Array chi) on an exported direction.
//   trained gauge: h . w
//   balanced gauge: the balanced state is normalise(h S), so h_mn . u = (h . w) / ||h S|| with w = S u (export_dirs.py)
const CORE = {
  project(states, w, gauge, S) {
    const chi = w.length;
    return states.map(h => {
      let a = 0; for (let i = 0; i < chi; i++) a += h[i] * w[i];
      if (gauge !== "minnorm") return a;
      let nn = 0;
      for (let b = 0; b < chi; b++) { let s = 0; for (let c = 0; c < chi; c++) s += h[c] * S[c][b]; nn += s * s; }
      return a / Math.sqrt(nn);
    });
  },
  pcaCoords(states, pca) {
    return states.map(h => pca.comps.map(c => { let a = 0; for (let i = 0; i < c.length; i++) a += (h[i] - pca.mean[i]) * c[i]; return a; }));
  },
};
root.R2core = CORE;
if (typeof document === "undefined") return;

// ================================================================ data + generic helpers (from report/report.js)
const DATA = JSON.parse(document.getElementById("report-data").textContent);
const LIVE = JSON.parse(document.getElementById("live-data").textContent || "{}");
const CP = DATA.chain_params || { models: {}, _meta: {} }, CB = DATA.chain_behaviour || {};
const MAIN = "txt_mps_chi64_lr0.003_ce", R128 = "txt_mps_chi128_ce_lr0.001";
const MODELS = CP.models || {}, META = CP._meta || {};
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const tip = document.getElementById("tip");
function showTip(ev, html) { tip.innerHTML = html; tip.hidden = false; const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14; if (x + w > innerWidth - 8) x = ev.clientX - w - 14; if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
  tip.style.left = Math.max(4, x) + "px"; tip.style.top = Math.max(4, y) + "px"; }
function hideTip() { tip.hidden = true; }
const fmt = (v, d = 3) => v == null || !isFinite(v) ? "–" : (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0)) ? v.toExponential(1) : (+v).toFixed(d);
const fmtG = v => v == null || !isFinite(v) ? "–" : Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-2 && v !== 0) ? (+v).toExponential(2) : (+v).toPrecision(3);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const disp = ch => ch === " " ? "␣" : ch === "\n" ? "↵" : ch;
const $ = id => document.getElementById(id);
function seg(el, items, cur, onpick) {
  if (!el) return;
  el.innerHTML = "";
  items.forEach(([v, label]) => { const b = document.createElement("button"); b.textContent = label; b.setAttribute("aria-pressed", String(v === cur));
    b.onclick = () => { [...el.children].forEach(c => c.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", "true"); onpick(v); }; el.appendChild(b); });
}
function legend(el, items) { if (el) el.innerHTML = items.map(([c, l, dot]) => `<span><i class="sw${dot ? " dot" : ""}" style="background:${c}"></i>${l}</span>`).join(""); }
const GLAB = { trained: "trained gauge", minnorm: "balanced gauge", step0: "step 0 (init)", gaugefree: "gauge-free" };
const GCLS = { trained: "tr", minnorm: "mn", step0: "s0", gaugefree: "gf" };
const pill = g => `<span class="pill ${GCLS[g]}">${GLAB[g]}</span>`;
const gcol = g => css({ trained: "--g-tr", minnorm: "--g-mn", step0: "--ref", gaugefree: "--g-gf" }[g]);
const GSEG = [["trained", "Trained"], ["minnorm", "Balanced"]];

// redraw registry: theme flips and width changes re-render every view
const VIEWS = [];
function view(fn) { VIEWS.push(fn); try { fn(); } catch (e) { console.error(e); } return fn; }
let rT = null, lastW = innerWidth;
addEventListener("resize", () => { if (Math.abs(innerWidth - lastW) < 40) return; lastW = innerWidth; clearTimeout(rT); rT = setTimeout(() => VIEWS.forEach(f => f()), 200); });
document.querySelectorAll("details").forEach(d => d.addEventListener("toggle", () => VIEWS.forEach(f => f())));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => VIEWS.forEach(f => f()));
new MutationObserver(() => VIEWS.forEach(f => f())).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

// ---------------------------------------------------------------- generic line/scatter chart (report/report.js + symlog)
function chart(host, opt) {
  host.innerHTML = "";
  const W = opt.width || Math.max(320, host.clientWidth || 700), H = opt.height || 320;
  const m = { l: opt.left || 58, r: opt.right || 16, t: opt.top || 12, b: opt.bottom || 42 };
  const svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
  const ok = p => isFinite(p.x) && isFinite(p.y) && p.y !== null && (!opt.xlog || p.x > 0) && (!opt.ylog || p.y > 0);
  const pts = opt.series.flatMap(s => s.points).filter(ok);
  if (!pts.length) { svg.append("text").attr("x", 20).attr("y", 30).text("(no data)"); return; }
  let xd = opt.xdomain || d3.extent(pts, p => p.x), yd = opt.ydomain || d3.extent(pts, p => p.y);
  if (!opt.xdomain) { if (opt.xlog) xd = [xd[0] / 1.2, xd[1] * 1.2]; else { const pad = (xd[1] - xd[0]) * 0.03 || 1; xd = [xd[0] - pad, xd[1] + pad]; } }
  if (!opt.ydomain) { if (opt.ylog) yd = [yd[0] / 1.15, yd[1] * 1.15]; else { const pad = (yd[1] - yd[0]) * 0.08 || 0.1; yd = [yd[0] - pad, yd[1] + pad]; } }
  const x = (opt.xlog ? d3.scaleLog() : d3.scaleLinear()).domain(xd).range([m.l, W - m.r]);
  const y = (opt.ylog ? d3.scaleLog() : opt.ysymlog ? d3.scaleSymlog().constant(opt.ysymlog) : d3.scaleLinear()).domain(yd).range([H - m.b, m.t]);
  const xa = d3.axisBottom(x).ticks(opt.xticks || 6, opt.xlog ? (opt.xfmt || "~s") : undefined);
  if (opt.xtickvalues) xa.tickValues(opt.xtickvalues);
  let ya = d3.axisLeft(y).ticks(opt.yticks || 5, opt.ylog ? (opt.yfmt || "~g") : undefined);
  if (opt.ysymlog) { const tv = [-1e4, -1e3, -100, -10, -1, 0, 1, 10, 100, 1e3, 1e4].filter(v => v >= yd[0] && v <= yd[1]); ya = d3.axisLeft(y).tickValues(tv).tickFormat(d3.format("~s")); }
  if (!opt.xlog && opt.xfmt) xa.tickFormat(d3.format(opt.xfmt));
  if (opt.xtickvalues) xa.tickFormat(d3.format(opt.xfmt || "~g"));
  if (!opt.ylog && !opt.ysymlog && opt.yfmt) ya.tickFormat(d3.format(opt.yfmt));
  if (opt.ytickvalues) ya.tickValues(opt.ytickvalues);
  svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`).call(ya.tickSize(-(W - m.l - m.r)).tickFormat("")).select(".domain").remove();
  ya.tickSize(6); if (opt.ysymlog) ya.tickFormat(d3.format("~s")); else if (opt.yfmt && !opt.ylog) ya.tickFormat(d3.format(opt.yfmt)); else ya.tickFormat(null);
  if (opt.ylog) { const lf = y.tickFormat(opt.yticks || 5, opt.yfmt || "~g");
    ya = d3.axisLeft(y).ticks(opt.yticks || 5).tickFormat(v => { const t = lf(v); return t && (v < 1e-3 || v >= 1e5) ? d3.format(".0e")(v) : t; }); }
  if (opt.ytickvalues) ya = d3.axisLeft(y).tickValues(opt.ytickvalues).tickFormat(d3.format("~g"));
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`).call(xa);
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(ya);
  svg.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 6).attr("text-anchor", "middle").attr("font-size", 12).text(opt.xlabel || "");
  svg.append("text").attr("transform", `translate(14,${(m.t + H - m.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").attr("font-size", 12).text(opt.ylabel || "");
  const cid = "clip" + Math.random().toString(36).slice(2);
  svg.append("clipPath").attr("id", cid).append("rect").attr("x", m.l - 6).attr("y", m.t - 6).attr("width", W - m.l - m.r + 12).attr("height", H - m.t - m.b + 12);
  const sg = svg.append("g").attr("clip-path", `url(#${cid})`);
  for (const s of opt.series) {
    const P = s.points.filter(ok); if (!s.nosort) P.sort((a, b) => a.x - b.x);
    if (s.line !== false && P.length > 1)
      sg.append("path").attr("d", d3.line().x(p => x(p.x)).y(p => y(p.y))(P)).attr("fill", "none").attr("stroke", s.color)
        .attr("stroke-width", s.width || 2).attr("stroke-dasharray", s.dash || null).attr("opacity", s.opacity || 1);
    if (s.dots !== false)
      sg.append("g").selectAll("circle").data(P).join("circle").attr("cx", p => x(p.x)).attr("cy", p => y(p.y)).attr("r", s.r || 4)
        .attr("fill", s.hollow ? css("--surface") : s.color).attr("stroke", s.hollow ? s.color : css("--surface")).attr("stroke-width", s.hollow ? 1.8 : 1.5);
    if (s.label && P.length) { const q = P[P.length - 1];
      svg.append("text").attr("x", x(q.x) + 6).attr("y", y(q.y) + 4).attr("font-size", 11).attr("fill", css("--ink-2")).text(s.label); }
  }
  const all = opt.series.filter(s => !s.notip).flatMap(s => s.points.filter(ok).map(p => ({ ...p, s })));
  svg.append("rect").attr("x", m.l).attr("y", m.t).attr("width", W - m.l - m.r).attr("height", H - m.t - m.b).attr("fill", "transparent")
    .on("pointermove", function (ev) { const [px, py] = d3.pointer(ev, this); let bd = 1e9, bp = null;
      for (const p of all) { const d = (x(p.x) - px) ** 2 + (y(p.y) - py) ** 2; if (d < bd) { bd = d; bp = p; } }
      if (bp && bd < 900) showTip(ev, `<div class="l">${bp.s.name}</div>${bp.label ? `<div>${bp.label}</div>` : ""}<div class="v">${opt.ylabel}: ${fmtG(bp.y)}</div><div class="l">${opt.xlabel}: ${fmtG(bp.x)}</div>`); else hideTip(); })
    .on("pointerleave", hideTip);
  return { x, y, svg, W, H, m };
}

// ---------------------------------------------------------------- vertical bars over categories
function bars(host, o) {
  host.innerHTML = "";
  const n = o.items.length, W = o.width || Math.max(360, host.clientWidth || 640), H = o.height || 240;
  const rot = o.items.some(d => String(d.label).length > 1);
  const m = { l: 52, r: 8, t: 10, b: rot ? 40 : 34 };
  const x = d3.scaleBand().domain(d3.range(n)).range([m.l, W - m.r]).padding(0.16);
  const vals = o.items.map(d => d.v).concat(o.items.filter(d => d.ref != null).map(d => d.ref)).filter(isFinite);
  const yd = o.ydomain || [Math.min(0, d3.min(vals)), Math.max(0, d3.max(vals))];
  const y = d3.scaleLinear().domain(yd).nice().range([H - m.b, m.t]);
  const svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
  svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.l - m.r)).tickFormat("")).select(".domain").remove();
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5, o.yfmt || "~r"));
  svg.append("text").attr("transform", `translate(14,${(m.t + H - m.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").attr("font-size", 12).text(o.ylabel || "");
  const bw = x.bandwidth();
  o.items.forEach((d, i) => {
    if (!isFinite(d.v)) return;
    svg.append("rect").attr("x", x(i)).attr("width", bw).attr("y", Math.min(y(d.v), y(0))).attr("height", Math.max(0.5, Math.abs(y(d.v) - y(0))))
      .attr("fill", d.color || css("--accent")).attr("rx", Math.min(2, bw / 4)).attr("opacity", d.dim ? 0.35 : 1)
      .attr("stroke", d.sel ? css("--ink") : null).attr("stroke-width", d.sel ? 1.5 : 0);
    if (d.ref != null) svg.append("line").attr("x1", x(i) - 1).attr("x2", x(i) + bw + 1).attr("y1", y(d.ref)).attr("y2", y(d.ref)).attr("stroke", css("--ink")).attr("stroke-width", 1.6);
    const long = String(d.label).length > 1 && bw < 8 * String(d.label).length;
    if (bw >= 6 || i % 2 === 0) svg.append("text").attr("transform", long ? `translate(${x(i) + bw / 2 - 3},${H - m.b + 4}) rotate(90)` : `translate(${x(i) + bw / 2},${H - m.b + 13})`)
      .attr("text-anchor", long ? "start" : "middle").attr("font-size", long ? 8.5 : bw >= 9 ? 11 : 9.5)
      .attr("font-family", css("--font-mono")).attr("fill", d.sel ? css("--ink") : css("--ink-2")).text(d.label);
  });
  svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", css("--ink-3"));
  if (o.xlabel) svg.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 4).attr("text-anchor", "middle").attr("font-size", 12).text(o.xlabel);
  svg.append("g").selectAll("rect").data(o.items).join("rect").attr("x", (d, i) => x(i) - x.step() * x.paddingInner() / 2).attr("width", x.step())
    .attr("y", m.t).attr("height", H - m.t - m.b + 16).attr("fill", "transparent").style("cursor", o.onclick ? "pointer" : null)
    .on("pointermove", (ev, d) => showTip(ev, d.tip)).on("pointerleave", hideTip).on("click", (ev, d) => o.onclick && o.onclick(d));
  return { x, y, svg };
}

// ---------------------------------------------------------------- heatmap (svg rects, one hover layer)
function heatmap(host, o) {
  host.innerHTML = "";
  const M = o.M, R = M.length, C = M[0].length, ro = o.rowOrder || d3.range(R), co = o.colOrder || d3.range(C);
  const lab = !!o.rowLabels, cell = o.cell || (lab ? 11 : 7), ml = lab ? 22 : 28, mt = lab ? 22 : 8;
  const W = ml + C * cell + 6, H = mt + R * cell + (lab ? 6 : 22);
  const svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%").style("max-width", (o.maxw || W * 1.25) + "px");
  const vals = M.flat().filter(isFinite);
  const col = o.color(vals);
  const g = svg.append("g");
  for (let a = 0; a < R; a++) for (let b = 0; b < C; b++) {
    const v = M[a][b]; g.append("rect").attr("x", ml + b * cell).attr("y", mt + a * cell).attr("width", cell + 0.4).attr("height", cell + 0.4).attr("fill", isFinite(v) ? col(v) : css("--sunk"));
  }
  if (lab) {
    o.rowLabels.forEach((l, a) => svg.append("text").attr("x", ml - 3).attr("y", mt + a * cell + cell * 0.78).attr("text-anchor", "end").attr("font-size", 8.5).attr("font-family", css("--font-mono")).text(l));
    o.colLabels.forEach((l, b) => svg.append("text").attr("x", ml + b * cell + cell / 2).attr("y", mt - 4).attr("text-anchor", "middle").attr("font-size", 8.5).attr("font-family", css("--font-mono")).text(l));
  } else {
    svg.append("text").attr("x", ml + C * cell / 2).attr("y", H - 6).attr("text-anchor", "middle").attr("font-size", 11).text(o.xlabel || "");
    svg.append("text").attr("transform", `translate(12,${mt + R * cell / 2}) rotate(-90)`).attr("text-anchor", "middle").attr("font-size", 11).text(o.ylabel || "");
  }
  const ln = (x1, y1, x2, y2) => svg.append("line").attr("x1", x1).attr("y1", y1).attr("x2", x2).attr("y2", y2).attr("stroke", css("--ink")).attr("stroke-width", 1.2).attr("opacity", 0.75);
  (o.rowBreaks || []).forEach(a => ln(ml, mt + a * cell, ml + C * cell, mt + a * cell));
  (o.colBreaks || []).forEach(b => ln(ml + b * cell, mt, ml + b * cell, mt + R * cell));
  svg.append("rect").attr("x", ml).attr("y", mt).attr("width", C * cell).attr("height", R * cell).attr("fill", "transparent")
    .on("pointermove", function (ev) { const [px, py] = d3.pointer(ev, this); const b = Math.floor((px - ml) / cell), a = Math.floor((py - mt) / cell);
      if (a < 0 || b < 0 || a >= R || b >= C) return hideTip(); showTip(ev, o.tip(a, b, M[a][b])); })
    .on("pointerleave", hideTip);
  return { svg, col };
}
const seqCol = (lo, hi) => vals => d3.scaleSequential(d3.interpolateRgb(css("--surface"), css("--accent"))).domain([lo != null ? lo : d3.min(vals), hi != null ? hi : d3.quantile(vals.slice().sort(d3.ascending), 0.995)]).clamp(true);
const divCol = lim => vals => { const L = lim || d3.max(vals, Math.abs) || 1; const f = d3.interpolateRgbBasis([css("--s1"), css("--surface"), css("--s2")]); return v => f(Math.max(0, Math.min(1, (v / L + 1) / 2))); };
const breaks = labs => { const out = []; for (let i = 1; i < labs.length; i++) if (labs[i] !== labs[i - 1]) out.push(i); return out; };

// ---------------------------------------------------------------- canvas scatter with svg axes / overlay
function scatter(host, o) {
  host.innerHTML = "";
  const W = Math.max(320, host.clientWidth || 640), H = o.height || 380, m = { l: 50, r: 12, t: 10, b: 40 }, dpr = devicePixelRatio || 1;
  const P = o.points.filter(p => isFinite(p.x) && isFinite(p.y));
  const ex = o.extent || [d3.extent(P, p => p.x), d3.extent(P, p => p.y)];
  const padx = (ex[0][1] - ex[0][0]) * 0.04 || 1, pady = (ex[1][1] - ex[1][0]) * 0.04 || 1;
  const x = d3.scaleLinear().domain([ex[0][0] - padx, ex[0][1] + padx]).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain([ex[1][0] - pady, ex[1][1] + pady]).range([H - m.b, m.t]);
  const cv = document.createElement("canvas"); cv.className = "plot"; cv.width = W * dpr; cv.height = H * dpr; host.appendChild(cv);
  const ctx = cv.getContext("2d"); ctx.scale(dpr, dpr);
  const svg = d3.select(host).append("svg").attr("class", "ov").attr("viewBox", `0 0 ${W} ${H}`).attr("preserveAspectRatio", "none");
  svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.l - m.r)).tickFormat("")).select(".domain").remove();
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(6));
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5));
  svg.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 6).attr("text-anchor", "middle").attr("font-size", 12).text(o.xlabel || "");
  svg.append("text").attr("transform", `translate(13,${(m.t + H - m.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").attr("font-size", 12).text(o.ylabel || "");
  ctx.globalAlpha = o.alpha || 0.65;
  for (const p of P) { ctx.fillStyle = p.c; ctx.beginPath(); ctx.arc(x(p.x), y(p.y), o.r || 2.4, 0, 6.2832); ctx.fill(); }
  const qt = d3.quadtree().x(p => x(p.x)).y(p => y(p.y)).addAll(P);
  cv.addEventListener("pointermove", ev => { const r = cv.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width, py = (ev.clientY - r.top) * H / r.height;
    const p = qt.find(px, py, 8); if (p) showTip(ev, o.tip(p)); else hideTip(); });
  cv.addEventListener("pointerleave", hideTip);
  return { x, y, svg, W, H };
}

// ---------------------------------------------------------------- byte classes
const CLS_P = ["vowel", "consonant", "capital", "digit", "space", "punct", "other"];
const clsColP = c => css({ vowel: "--s2", consonant: "--s1", capital: "--s7", digit: "--s4", space: "--ink", punct: "--s3", other: "--ref" }[c] || "--ref");
const CLS_B = ["letter", "space", "comma", "quote", "sentence", "newline", "other"];
const clsColB = c => css({ letter: "--s1", space: "--s3", comma: "--s5", quote: "--s7", sentence: "--s2", newline: "--s8", other: "--ref" }[c] || "--ref");
const LBL = META.byte_labels || [], BCLS = META.byte_classes || [], BFREQ = META.byte_freq || [];
const B_DISP = (CB._meta || {}).vocab_display || [], B_CLS = (CB._meta || {}).byte_class || [];
const bclsOf = {}; B_DISP.forEach((d, i) => { bclsOf[d] = B_CLS[i]; });
const ctxHTML = (s, n = 20) => { s = String(s || ""); const head = s.slice(Math.max(0, s.length - n), -1), last = s.slice(-1); return esc(head) + "<b>" + esc(disp(last)) + "</b>"; };

// ================================================================ §1 diagram + norms
view(function diagram() {
  const svg = d3.select("#diagram"); if (svg.empty()) return; svg.selectAll("*").remove();
  const ink = css("--ink"), ink2 = css("--ink-2"), ink3 = css("--ink-3"), acc = css("--accent"), wash = css("--accent-wash"), hot = css("--hot"), sunk = css("--sunk"), mono = css("--font-mono");
  const yA = 105, xs = [80, 150, 220, 330, 400];
  const T = (x, y, t, o = {}) => svg.append("text").attr("x", x).attr("y", y).attr("text-anchor", o.a || "middle").attr("font-size", o.s || 12).attr("fill", o.c || ink2).attr("font-family", o.m ? mono : null).text(t);
  const L = (x1, y1, x2, y2, c = ink3, w = 1.6) => svg.append("line").attr("x1", x1).attr("y1", y1).attr("x2", x2).attr("y2", y2).attr("stroke", c).attr("stroke-width", w);
  L(24, yA, xs[2] + 22, yA, acc, 2.2); L(xs[3] - 22, yA, 462, yA, acc, 2.2);
  svg.append("circle").attr("cx", 24).attr("cy", yA).attr("r", 9).attr("fill", hot);
  T(24, yA - 16, "h₀", { c: ink });
  T(275, yA + 4, "…", { s: 18, c: ink3 });
  xs.forEach((x, i) => {
    L(x, yA + 18, x, 168);
    svg.append("rect").attr("x", x - 22).attr("y", yA - 18).attr("width", 44).attr("height", 36).attr("rx", 7).attr("fill", wash).attr("stroke", acc).attr("stroke-width", 1.6);
    T(x, yA + 5, "A", { s: 15, c: ink });
    svg.append("circle").attr("cx", x).attr("cy", 172).attr("r", 6).attr("fill", sunk).attr("stroke", ink3);
    T(x, 200, ["x₁", "x₂", "x₃", "x₁₅", "x₁₆"][i], { m: true, s: 12, c: ink });
  });
  T(115, yA - 26, "χ", { s: 12, c: acc, m: true });
  svg.append("rect").attr("x", 462).attr("y", yA - 16).attr("width", 40).attr("height", 32).attr("rx", 7).attr("fill", css("--hot-wash")).attr("stroke", hot).attr("stroke-width", 1.6);
  T(482, yA + 5, "B", { s: 15, c: ink });
  L(482, yA - 16, 482, 52, hot); T(482, 44, "next byte", { s: 11 }); T(482, 30, "softmax(73)", { s: 11, m: true, c: ink3 });
  T(260, 222, "leaf(x) = [1, e(x)] ∈ ℝ³², e(x) = emb[x] (73 bytes × 31)", { s: 11, c: ink3 });
  T(260, 238, "one core A (χ × 32 × χ) shared by all 16 steps", { s: 11, c: ink3 });
  T(260, 254, "state normalised after every step; log-norms carried as the logit scale", { s: 11, c: ink3 });
  T(240, 22, "h ← normalise(h · Σⱼ leafⱼ(x) A[:, j, :])", { s: 12, m: true, c: ink });
});

const RUNS6 = [["txt_mps_chi32_lr0.003_ce", "χ=32"], [MAIN, "χ=64"], [R128, "χ=128"], [R128 + "_s1", "χ=128 s1"], [R128 + "_s2", "χ=128 s2"], ["txt_mps_chi256_lr0.001_ce", "χ=256"]].filter(r => MODELS[r[0]]);
(function norms() {
  let run = MAIN, mode = "abs";
  const comps = [["A", "core A", "--s3"], ["B", "readout B (centred)", "--s4"], ["h0", "start state h₀", "--s7"], ["emb", "embedding", "--s5"]];
  const draw = view(function () {
    const host = $("n-bars"); if (!host || !MODELS[run]) return; host.innerHTML = "";
    const N = MODELS[run].norms, gs = ["trained", "minnorm", "step0"], W = Math.max(320, host.clientWidth || 460), H = 150, m = { l: 74, r: 14, t: 6, b: 30 };
    const tot = g => N[g].A + N[g].B + N[g].h0 + N[g].emb;
    const x = d3.scaleLinear().domain([0, mode === "abs" ? d3.max(gs, tot) : 1]).range([m.l, W - m.r]);
    const y = d3.scaleBand().domain(gs).range([m.t, H - m.b]).padding(0.28);
    const svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(5, mode === "abs" ? "~s" : ".0%"));
    gs.forEach(g => { let acc = 0; const t = tot(g);
      svg.append("text").attr("x", m.l - 6).attr("y", y(g) + y.bandwidth() / 2 + 4).attr("text-anchor", "end").attr("font-size", 12).attr("fill", gcol(g) || css("--ink-2")).text({ trained: "trained", minnorm: "balanced", step0: "step 0" }[g]);
      comps.forEach(([k, l, c]) => { const v = mode === "abs" ? N[g][k] : N[g][k] / t;
        svg.append("rect").attr("x", x(acc)).attr("y", y(g)).attr("width", Math.max(0, x(acc + v) - x(acc))).attr("height", y.bandwidth()).attr("fill", css(c))
          .on("pointermove", ev => showTip(ev, `<div class="l">${GLAB[g]} · ${run}</div><div class="v">‖${k === "B" ? "B_c" : k}‖² = ${fmtG(N[g][k])}</div><div class="l">${(100 * N[g][k] / t).toFixed(1)}% of ${fmtG(t)}</div>`)).on("pointerleave", hideTip);
        acc += v; });
      if (mode === "abs") svg.append("text").attr("x", Math.min(W - m.r - 2, x(acc) + 5)).attr("y", y(g) + y.bandwidth() / 2 + 4).attr("font-size", 11).attr("text-anchor", x(acc) > W - 60 ? "end" : "start").attr("fill", x(acc) > W - 60 ? css("--surface") : css("--ink-2")).text(fmtG(t));
    });
    svg.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 2).attr("text-anchor", "middle").attr("font-size", 11).text(mode === "abs" ? "squared parameter norm" : "share of squared norm");
    const info = MODELS[run].minnorm_info || {};
    $("n-nums").innerHTML = `<span>trained / balanced norm² <b>${fmt(N.trained.total / N.minnorm.total, 1)}×</b></span><span>trained ‖A‖² share <b>${(100 * N.trained.A / N.trained.total).toFixed(0)}%</b></span>` +
      `<span>balanced function check <b>${fmtG(MODELS[run].gauge_check_minnorm)}</b> (rel. centred-logit error)</span><span>with uncentred B: trained norm² <b>${fmtG(info.norm_trained_uncentredB)}</b></span>`;
  });
  const lg = document.createElement("div"); lg.className = "legend"; $("n-bars").before(lg); legend(lg, comps.map(([k, l, c]) => [css(c), l, true]));
  seg($("n-model"), RUNS6, run, v => { run = v; draw(); });
  seg($("n-mode"), [["abs", "Absolute"], ["share", "Shares"]], mode, v => { mode = v; draw(); });
})();

// ================================================================ §2 spectra + imbalance
const SPM = [["txt_mps_chi32_lr0.003_ce", "χ=32"], [MAIN, "χ=64"], [R128, "χ=128"], ["txt_mps_chi256_lr0.001_ce", "χ=256"]].filter(r => MODELS[r[0]]);
let spRun = MAIN;
const imbDraw = [];
(function spectra() {
  let mode = "in", scale = "raw";
  const MODES = [["in", "In-state"], ["leg", "Input leg"], ["out", "Out-state"], ["emb", "Embedding"], ["B", "Readout B_c"]];
  const draw = view(function () {
    const host = $("sp-plot"), r = MODELS[spRun]; if (!host || !r) return;
    const gs = ["trained", "minnorm", "step0"];
    const S = gs.map(g => { const sv = r.spectra[g]["sv_" + mode] || [], s1 = sv[0] || 1;
      return { name: GLAB[g], color: gcol(g), dash: g === "step0" ? "5 4" : null, r: sv.length > 40 ? 0 : 2.6, dots: sv.length <= 40,
        points: sv.map((v, i) => ({ x: i + 1, y: scale === "raw" ? v : v / s1, label: `index ${i + 1}` })) }; });
    legend($("sp-leg"), S.map(s => [s.color, s.name]));
    chart(host, { series: S, ylog: true, xlabel: "index (sorted)", ylabel: scale === "raw" ? "singular value" : "σᵢ / σ₁", height: 300, xfmt: "d" });
    const keys = [["in", "in-state"], ["leg", "input leg"], ["leg_noconst", "leg w/o const"], ["out", "out-state"], ["emb", "embedding"], ["B", "B_c"]];
    const dims = { in: r.chi, leg: 32, leg_noconst: 31, out: r.chi, emb: 31, B: Math.min(r.chi, 72) };
    $("sp-eff").innerHTML = `<tr><th>effective rank (exp entropy of σ²)</th>${keys.map(k => `<th>${k[1]} (of ${dims[k[0]]})</th>`).join("")}</tr>` +
      gs.map(g => `<tr><td>${pill(g)}</td>${keys.map(k => `<td>${fmt(r.spectra[g].eff_rank[k[0]], 1)}</td>`).join("")}</tr>`).join("");
    imbDraw.forEach(f => f());
  });
  const pick = v => { spRun = v; seg($("sp-model"), SPM, spRun, pick); seg($("im-model"), SPM, spRun, pick); draw(); };
  seg($("sp-model"), SPM, spRun, pick); seg($("im-model"), SPM, spRun, pick);
  seg($("sp-mode"), MODES, mode, v => { mode = v; draw(); });
  seg($("sp-scale"), [["raw", "Raw"], ["norm", "÷ σ₁"]], scale, v => { scale = v; draw(); });
})();
imbDraw.push(view(function imbalance() {
  const r = MODELS[spRun]; if (!r || !$("im-state")) return;
  const gs = ["trained", "minnorm", "step0"];
  legend($("im-leg"), gs.map(g => [gcol(g), GLAB[g]]).concat([[css("--ink-3"), `model: ${SPM.find(s => s[0] === spRun)[1]}`]]));
  const mk = (key, host) => chart(host, { series: gs.map(g => ({ name: GLAB[g], color: gcol(g), dash: g === "step0" ? "5 4" : null, dots: false,
    points: (r.imbalance[g][key] || []).map((v, i) => ({ x: i + 1, y: v })) })), ysymlog: 1, xlabel: "eigenvalue index (sorted)", ylabel: "eigenvalue of D (symlog)", height: 260, xfmt: "d" });
  mk("state_eigs", $("im-state")); mk("leg_eigs", $("im-leg-plot"));
  $("im-nums").innerHTML = gs.map(g => `<span>${pill(g)} ‖D_state‖ <b>${fmtG(r.imbalance[g].state_fro)}</b> (rel ${fmtG(r.imbalance[g].state_rel)}) · ‖D_leg‖ <b>${fmtG(r.imbalance[g].leg_fro)}</b> (rel ${fmtG(r.imbalance[g].leg_rel)})</span>`).join("");
  // extra charge keys (e.g. ||D_trained - D_0||) written by the chain_params agent: render any scalar we do not already show
  const KNOWN = new Set(["state_rel", "leg_rel", "state_fro", "leg_fro", "state_eigs", "leg_eigs", "trace_state", "tr_Gout_h0", "tr_Gin_B", "tr_embGram", "tr_Gleg_nc", "A_only_rel"]);
  const ex = [];
  const scan = (o, pre) => { if (!o || typeof o !== "object") return; for (const [k, v] of Object.entries(o)) {
    if (typeof v === "number" && !KNOWN.has(k)) ex.push(`<span>${pre}${esc(k.replace(/_/g, " "))} <b>${fmtG(v)}</b></span>`);
    else if (v && typeof v === "object" && !Array.isArray(v) && !["trained", "minnorm", "step0"].includes(k) && pre === "") scan(v, esc(k.replace(/_/g, " ")) + ": "); } };
  scan(r.imbalance, "");
  const ch = r.charge;
  if (ch && ch.state) ex.push(`<span><b>charge drift</b> (trained-gauge trajectory, Adam): state ‖D_trained − D₀‖ <b>${fmtG(ch.state.fro_diff)}</b> vs ‖D₀‖ ${fmtG(ch.state.fro_step0)} (Gram scale ${fmtG(ch.state.gram_scale_step0)} → ${fmtG(ch.state.gram_scale_trained)})</span>`,
    `<span>input leg ‖D_trained − D₀‖ <b>${fmtG(ch.leg.fro_diff)}</b> vs ‖D₀‖ ${fmtG(ch.leg.fro_step0)}</span>`,
    ch.affine ? `<span>translation stationarity term ${fmtG(ch.affine.norm_step0)} → ${fmtG(ch.affine.norm_trained)}</span>` : "",
    ch.B_rowmean_norm ? `<span>B row-mean norm (GF-conserved) ${fmtG(ch.B_rowmean_norm.step0)} → ${fmtG(ch.B_rowmean_norm.trained)}</span>` : "");
  gs.forEach(g => scan(Object.fromEntries(Object.entries(r.imbalance[g] || {}).filter(([k]) => !KNOWN.has(k))), GLAB[g] + ": "));
  $("im-extra").innerHTML = ex.join("");
}));

// ================================================================ §3 interpretability
const MM = MODELS[MAIN] || {};
const BRUNS = [[MAIN, "χ=64"], [R128, "χ=128"]];
function byteBars(host, vals, o) {
  const items = vals.map((v, i) => ({ i, v })).filter(d => LBL[d.i] !== "unk").sort((a, b) => b.v - a.v).map(d => ({
    label: LBL[d.i], v: d.v, color: clsColP(BCLS[d.i]), dim: BFREQ[d.i] < 1e-4,
    tip: `<div class="v">${esc(LBL[d.i])} · ${BCLS[d.i]}</div><div>${o.what}: ${fmt(d.v, 3)}</div><div class="l">train frequency ${fmtG(BFREQ[d.i])}</div>` }));
  bars(host, { items, height: 230, ylabel: o.ylabel });
}
// single-random-direction null for input-leg class η² (95th percentile; FINDINGS2, interp_chain agent)
const LEG_NULL_P95 = { trained: 0.38, minnorm: 0.47 };
const clsLegend = el => legend(el, CLS_P.map(c => [clsColP(c), c, true]).concat([[css("--ref"), "faded: frequency < 10⁻⁴", false]]));
(function legScores() {
  let g = "minnorm", k = 0;
  const draw = view(function () {
    const L = (MM.leg_scores || {})[g]; if (!L || !$("ls-plot")) return; const d = L[k];
    $("ls-pill").innerHTML = pill(g); clsLegend($("ls-leg"));
    byteBars($("ls-plot"), d.score_c, { what: "centred score", ylabel: "byte score (centred)" });
    const P95 = LEG_NULL_P95[g];
    if ($("ls-eta")) { const r = bars($("ls-eta"), { items: L.slice(0, 10).map((x, i) => ({ label: String(i), v: x.eta2, sel: i === k, color: gcol(g),
        tip: `<div class="v">direction ${i}: η² ${fmt(x.eta2, 2)}</div><div class="l">single random direction, 95th pct: ${fmt(P95, 2)}</div>` })), height: 150, ylabel: "class η²", ydomain: [0, 1],
        onclick: d => { k = +d.label; seg($("ls-k"), d3.range(10).map(i => [i, String(i)]), k, v => { k = v; draw(); }); draw(); } });
      r.svg.append("line").attr("x1", 52).attr("x2", r.x.range()[1]).attr("y1", r.y(P95)).attr("y2", r.y(P95)).attr("stroke", css("--ink")).attr("stroke-dasharray", "5 4").attr("stroke-width", 1.4);
      r.svg.append("text").attr("class", "ann sub").attr("x", r.x.range()[1] - 4).attr("y", r.y(P95) - 5).attr("text-anchor", "end").text(`random direction, 95th pct ${fmt(P95, 2)}`); }
    $("ls-nums").innerHTML = `<span>σ<sub>leg</sub> <b>${fmt(d.sv, 2)}</b></span><span>η² (class) <b>${fmt(d.eta2, 2)}</b></span><span>constant-channel weight <b>${fmt(d.const_weight, 3)}</b></span>` +
      `<span>top <b class="mono">${d.top.map(esc).join(" ")}</b></span><span>bottom <b class="mono">${d.bottom.map(esc).join(" ")}</b></span>`;
  });
  seg($("ls-gauge"), GSEG, g, v => { g = v; draw(); });
  seg($("ls-k"), d3.range(10).map(i => [i, String(i)]), k, v => { k = v; draw(); });
})();
(function bDirs() {
  let g = "trained", k = 0;
  const draw = view(function () {
    const L = (MM.B_dirs || {})[g]; if (!L || !$("bd-plot")) return; const d = L[k];
    $("bd-pill").innerHTML = pill(g);
    byteBars($("bd-plot"), d.v, { what: "weight", ylabel: "weight on next byte" });
    $("bd-nums").innerHTML = `<span>σ <b>${fmt(d.sv, 2)}</b></span><span>raises <b class="mono">${d.top.map(esc).join(" ")}</b></span><span>lowers <b class="mono">${d.bottom.map(esc).join(" ")}</b></span>`;
  });
  seg($("bd-gauge"), GSEG, g, v => { g = v; draw(); });
  seg($("bd-k"), d3.range(10).map(i => [i, String(i)]), k, v => { k = v; draw(); });
})();

// live direction state (shared by cards, live view and atlas)
const LV = { gauge: "trained", mode: "in", k: 0, listeners: [] };
const setLive = (g, m, k) => { LV.gauge = g; LV.mode = m; LV.k = k; LV.listeners.forEach(f => f()); };
const MODE_LAB = { in: "in-state", out: "out-state" };
(function cards() {
  let g = "trained", mode = "in";
  const C = MM.cards || [];
  const hist = (c) => { const W = 230, H = 38, h = c.act_hist, mx = d3.max(h) || 1, [lo, hi] = c.act_hist_edges, bw = W / h.length;
    const x0 = lo < 0 && hi > 0 ? (-lo / (hi - lo)) * W : null;
    return `<svg viewBox="0 0 ${W} ${H + 12}" width="100%" aria-hidden="true">${h.map((v, i) => `<rect x="${i * bw + 0.5}" y="${H - (v / mx) * H}" width="${bw - 1}" height="${(v / mx) * H}" fill="${gcol(c.gauge)}" opacity="0.8"/>`).join("")}` +
      (x0 != null ? `<line x1="${x0}" x2="${x0}" y1="0" y2="${H}" stroke="${css("--ink-3")}" stroke-dasharray="2 2"/>` : "") +
      `<text x="0" y="${H + 11}" font-size="9.5" font-family="${css("--font-mono")}">${fmt(lo, 2)}</text><text x="${W}" y="${H + 11}" font-size="9.5" text-anchor="end" font-family="${css("--font-mono")}">${fmt(hi, 2)}</text></svg>`; };
  // deletion controls etc. added later by the chain_params agent: any scalar (or {k: scalar}) field not shown above
  const CK = new Set(["gauge", "mode", "k", "sv", "act_mean", "act_std", "act_hist", "act_hist_edges", "top", "bottom", "out_plus", "out_minus", "delete_dbpb_t8", "delete_dbpb_last", "delete_frac_worse", "delete_worst"]);
  const NICE = { delete_dbpb_last: "last-step deletion" };
  const DCOL = [["all_t8", "every step (t≥8)"], ["all_last", "every step (last)"], ["final_last", "final step only"]];
  const cardExtras = c => {
    const D = c.deletion, Z = c.deletion_z || {}, N = c.deletion_null_pct || {};
    if (!D) return `<div>last step only: +${fmt(c.delete_dbpb_last, 2)}</div>`;
    const cell = k => D[k] == null ? "–" : `<b>${fmtG(D[k])}</b>${Z[k] != null ? `<span style="color:var(--ink-3)"> z${fmt(Z[k], 0)}</span>` : ""}`;
    return `<div class="sub">deletion Δbits/byte (z vs 20 random directions)</div><table style="font-size:11px"><tr><th></th>${DCOL.map(d => `<th style="text-transform:none">${d[1]}</th>`).join("")}</tr>` +
      `<tr><td>whole direction</td>${DCOL.map(d => `<td>${cell("full_" + d[0])}</td>`).join("")}</tr><tr><td>fluctuation only</td>${DCOL.map(d => `<td>${cell("fluct_" + d[0])}</td>`).join("")}</tr></table>` +
      (c.cos_mean != null ? `<div>cos with mean state <b>${fmt(c.cos_mean, 2)}</b></div>` : "");
  };
  const ctxRow = e => `<div class="ctx"><span class="v">${fmt(e.v, 2)}</span><i>…</i>${ctxHTML(e.ctx)}<i> → ${esc(e.next)}</i></div>`;
  const draw = view(function () {
    const host = $("dc-grid"); if (!host) return; $("dc-pill").innerHTML = pill(g);
    host.innerHTML = C.filter(c => c.gauge === g && c.mode === mode).map(c => `<button class="dcard" data-k="${c.k}" aria-pressed="${LV.gauge === g && LV.mode === mode && LV.k === c.k}">
      <div class="t">${MODE_LAB[mode]} #${c.k}<span>σ ${fmt(c.sv, 2)}</span></div>
      ${hist(c)}
      <div class="sub">highest projection</div>${c.top.slice(0, 3).map(ctxRow).join("")}
      <div class="sub">lowest projection</div>${c.bottom.slice(0, 3).map(ctxRow).join("")}
      <div class="toks">raises <span class="p">${c.out_plus.map(t => esc(t[0])).join(" ")}</span><br>lowers <span class="m">${c.out_minus.map(t => esc(t[0])).join(" ")}</span></div>
      <div>delete it: <b>+${fmt(c.delete_dbpb_t8, 2)}</b> bits/byte; ${(100 * c.delete_frac_worse).toFixed(0)}% of positions lose &gt;0.1 bit</div>${cardExtras(c)}
      <div class="sub" style="text-transform:none">click to colour the live text ↓</div></button>`).join("");
    host.querySelectorAll(".dcard").forEach(b => {
      b.onclick = () => { setLive(g, mode, +b.dataset.k); draw(); };
      const c = C.find(c => c.gauge === g && c.mode === mode && c.k === +b.dataset.k);
      b.querySelectorAll(".ctx").forEach((el, i) => { const e = i < 3 ? c.top[i] : c.bottom[i - 3];
        el.onpointermove = ev => showTip(ev, `<div class="mono">${ctxHTML(e.ctx)}</div><div class="l">next byte ${esc(e.next)} · position t=${e.t}</div><div class="v">projection ${fmt(e.v, 3)}</div>`); el.onpointerleave = hideTip; });
    });
  });
  // controls: Tucker directions vs PCA directions vs random directions vs the mean-state direction
  let cm = "full_all_t8";
  const ctrl = document.createElement("div"); ctrl.innerHTML = `<div class="ph" style="margin-top:1rem;font-family:var(--font-ui);font-size:var(--step--1);font-weight:600">Controls: deletion cost of Tucker directions vs state-PCA directions, random directions and the mean-state direction <span id="dc-cpill"></span></div><div class="controls"><span class="seg" id="dc-cm"></span></div><div class="legend" id="dc-cleg"></div><div id="dc-cplot"></div><div class="nums" id="dc-cnums"></div>`;
  let cg = "trained";
  ($("dc-ctrl-host") || $("dc-grid").parentElement).appendChild(ctrl);
  const drawCtrl = view(function () {
    const K = (MM.controls || {})[cg]; if (!K) { ctrl.hidden = true; return; }
    $("dc-cpill").innerHTML = pill(cg);
    const tk = m => C.filter(c => c.gauge === cg && c.mode === m).map(c => ({ x: c.k, y: (c.deletion || {})[cm], label: `${MODE_LAB[m]} #${c.k}` }));
    const rnd = K.random.map(r => r[cm]).filter(isFinite).sort(d3.ascending);
    const S = [{ name: "in-state Tucker", color: gcol(cg), points: tk("in") }, { name: "out-state Tucker", color: css("--s3"), points: tk("out") },
      { name: "state PCA", color: css("--s7"), points: K.pca.map(p => ({ x: p.k, y: p[cm], label: `PC${p.k + 1} (var ${fmt(p.var_frac, 3)})` })) },
      { name: "random directions (median, 95th pct)", color: css("--ink-3"), dash: "4 4", dots: false, points: [{ x: 0, y: d3.median(rnd) }, { x: 11, y: d3.median(rnd) }] },
      { name: "", color: css("--ink-3"), dash: "1 3", dots: false, notip: true, points: [{ x: 0, y: d3.quantile(rnd, 0.95) }, { x: 11, y: d3.quantile(rnd, 0.95) }] },
      { name: "mean-state direction", color: css("--hot"), dash: "6 3", dots: false, points: [{ x: 0, y: K.mean_dir[cm] }, { x: 11, y: K.mean_dir[cm] }] }];
    legend($("dc-cleg"), S.filter(x => x.name).map(x => [x.color, x.name]));
    chart($("dc-cplot"), { series: S.map(x => ({ ...x, points: x.points.map(p => ({ ...p, y: Math.max(p.y, 1e-4) })) })), ylog: true, xlabel: "direction index k", ylabel: "Δ bits/byte when deleted", height: 260, xfmt: "d", xtickvalues: d3.range(12) });
    $("dc-cnums").innerHTML = `<span>‖mean state‖ <b>${fmt(K.mean_state_norm, 3)}</b></span><span>mean-state share of state variance <b>${fmt(K.mean_state_var_frac, 3)}</b></span><span>${K.random.length} random directions</span>`;
  });
  seg($("dc-cm"), [["full_all_t8", "Whole direction, every step"], ["fluct_all_t8", "Fluctuation only"], ["full_final_last", "Final step only"]], cm, v => { cm = v; drawCtrl(); });
  seg($("dc-cgauge"), GSEG, cg, v => { cg = v; drawCtrl(); });
  LV.listeners.push(() => { if (LV.gauge !== g || LV.mode !== mode) return; $("dc-grid").querySelectorAll(".dcard").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.k === LV.k))); });
  seg($("dc-gauge"), GSEG, g, v => { g = v; draw(); });
  seg($("dc-mode"), [["in", "In-state"], ["out", "Out-state"]], mode, v => { mode = v; draw(); });
})();

// ---------------------------------------------------------------- live text
let MODEL = null, TRACE = null;
const atlasHooks = [];
(function live() {
  const el = document.querySelector('script[data-weights="txtce64"]');
  if (el && window.TTN) { try { const meta = JSON.parse(el.textContent); MODEL = TTN.load(meta, meta.b64); } catch (e) { console.error(e); } }
  const sel = $("lv-dir"); if (!sel) return;
  const D = LIVE.dirs || {};
  const opts = [];
  for (const g of ["trained", "minnorm"]) for (const m of ["in", "out"]) for (const d of ((D[g] || {})[m] || [])) opts.push([`${g}|${m}|${d.k}`, `${g === "trained" ? "trained" : "balanced"} · ${MODE_LAB[m]} #${d.k} (σ ${fmt(d.sv, 2)})`]);
  sel.innerHTML = opts.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  sel.onchange = () => { const [g, m, k] = sel.value.split("|"); setLive(g, m, +k); };
  const S = LIVE.S;
  let tmr = null;
  function run() {
    const out = $("lv-out"), note = $("lv-note");
    if (!MODEL || !D.trained) { out.textContent = "(model weights or direction vectors missing)"; return; }
    const txt = $("lv-text").value;
    const bytes = Array.from(new TextEncoder().encode(txt)).slice(-64);
    const ids = TTN.encodeText(MODEL, txt).slice(-64);
    if (!ids.length) { out.innerHTML = ""; TRACE = null; atlasHooks.forEach(f => f()); return; }
    const tr = TTN.traceMPS(MODEL, TTN.leafStatesText(MODEL, ids));
    TRACE = { ...tr, bytes, ids };
    atlasHooks.forEach(f => f());
    colour();
    note.textContent = `Fed the last ${ids.length} bytes (from the start state h₀; the model was trained on 16-byte windows). The first 8 states are faded: they sit close to h₀ and are atypical. Model: ${MODEL.meta.name}.`;
  }
  function colour() {
    if (!TRACE) return;
    const d = ((D[LV.gauge] || {})[LV.mode] || [])[LV.k]; if (!d) return;
    sel.value = `${LV.gauge}|${LV.mode}|${LV.k}`;
    $("lv-pill").innerHTML = pill(LV.gauge);
    const proj = CORE.project(TRACE.states, d.w, LV.gauge, S);
    const mu = d.act_mean, sc = Math.max(d.q99 - mu, mu - d.q01, 1e-6);
    const lo = d3.interpolateRgb(css("--surface"), css("--s1")), hi = d3.interpolateRgb(css("--surface"), css("--s2"));
    const colOf = v => { const t = Math.max(-1, Math.min(1, (v - mu) / sc)); return t >= 0 ? hi(t) : lo(-t); };
    const V = MODEL.meta.d_out, voc = i => i === 0 ? "¶" : i === 1 ? "unk" : disp(String.fromCharCode(MODEL.meta.bytes[i - 2]));
    $("lv-out").innerHTML = TRACE.bytes.map((b, i) => { const ch = b === 10 ? "↵\n" : b < 32 ? "·" : b >= 128 ? "·" : String.fromCharCode(b);
      return `<span data-i="${i}" class="${i < 8 ? "early" : ""}" style="background:${colOf(proj[i])}">${esc(ch)}</span>`; }).join("");
    $("lv-out").querySelectorAll("span").forEach(s => { const i = +s.dataset.i;
      s.onpointermove = ev => { const z = TRACE.logits[i], mx = Math.max(...z), e = Array.from(z, v => Math.exp(v - mx)), su = e.reduce((a, b) => a + b, 0);
        const top = d3.range(V).sort((a, b) => e[b] - e[a]).slice(0, 3).map(j => `${esc(voc(j))} ${(100 * e[j] / su).toFixed(0)}%`).join(" · ");
        showTip(ev, `<div class="l">state after byte ${i + 1} of ${TRACE.bytes.length}</div><div class="v">projection ${fmt(proj[i], 3)} (val mean ${fmt(mu, 3)})</div><div class="l">next byte: ${top}</div>`); };
      s.onpointerleave = hideTip; });
    $("lv-scale").innerHTML = `<span>colour: <i class="ramp" style="background:linear-gradient(90deg,${css("--s1")},${css("--surface")},${css("--s2")})"></i> ${fmt(mu - sc, 2)} … <b>${fmt(mu, 2)}</b> (val mean) … ${fmt(mu + sc, 2)}</span>`;
    chart($("lv-plot"), { series: [{ name: "projection", color: gcol(LV.gauge), r: 3, points: proj.map((v, i) => ({ x: i + 1, y: v, label: `byte ${i + 1}: ${esc(disp(String.fromCharCode(TRACE.bytes[i])))}` })) },
      { name: "val mean", color: css("--ink-3"), dash: "4 4", dots: false, notip: true, points: [{ x: 1, y: mu }, { x: proj.length, y: mu }] }],
      xlabel: "byte position in the fed text", ylabel: "projection", height: 170, xfmt: "d" });
  }
  LV.listeners.push(colour);
  $("lv-text").addEventListener("input", () => { clearTimeout(tmr); tmr = setTimeout(run, 120); });
  run();
  VIEWS.push(colour);
})();

// ================================================================ §4 eigenvalues, fixed points, blocks, seeds
let egByte = (MM.eig || [{}])[0].byte;
const egHooks = [];
function cloud(host, sets, R = 1) {
  host.innerHTML = "";
  const L = 1.08 * R, W = 360, H = 360, m = 30, s = d3.scaleLinear().domain([-L, L]).range([m, W - m]), sy = d3.scaleLinear().domain([-L, L]).range([H - m, m]);
  const svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
  svg.append("circle").attr("cx", s(0)).attr("cy", sy(0)).attr("r", s(1) - s(0)).attr("fill", "none").attr("stroke", css("--rule")).attr("stroke-width", 1.5);
  svg.append("line").attr("x1", s(-L)).attr("x2", s(L)).attr("y1", sy(0)).attr("y2", sy(0)).attr("stroke", css("--grid"));
  svg.append("line").attr("y1", sy(-L)).attr("y2", sy(L)).attr("x1", s(0)).attr("x2", s(0)).attr("stroke", css("--grid"));
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m})`).call(d3.axisBottom(s).ticks(5));
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m},0)`).call(d3.axisLeft(sy).ticks(5));
  svg.append("text").attr("x", W - m).attr("y", sy(0) - 5).attr("text-anchor", "end").attr("font-size", 11).text(R === 1 ? "Re λ/ρ" : "Re λ");
  svg.append("text").attr("x", s(0) + 5).attr("y", m + 8).attr("font-size", 11).text(R === 1 ? "Im λ/ρ" : "Im λ");
  for (const set of sets) {
    svg.append("g").selectAll("circle").data(set.re.map((r, i) => ({ r, im: set.im[i], i }))).join("circle").attr("cx", d => s(d.r)).attr("cy", d => sy(d.im))
      .attr("r", d => d.i === 0 ? 5 : 3.2).attr("fill", set.color).attr("opacity", set.opacity || 0.8).attr("stroke", d => d.i === 0 ? css("--ink") : "none")
      .on("pointermove", (ev, d) => showTip(ev, `<div class="l">${set.name}</div><div class="v">λ/ρ = ${fmt(d.r, 3)} ${d.im >= 0 ? "+" : "−"} ${fmt(Math.abs(d.im), 3)}i</div><div class="l">|λ|/ρ ${fmt(Math.hypot(d.r, d.im), 3)} · arg/π ${fmt(Math.atan2(d.im, d.r) / Math.PI, 3)} · rank ${d.i + 1}</div>`)).on("pointerleave", hideTip);
  }
}
(function eig() {
  const E = MM.eig || [], sel = $("eg-byte"); if (!E.length || !sel) return;
  sel.innerHTML = E.map(e => `<option value="${esc(e.byte)}">${esc(e.byte)}</option>`).join("");
  sel.onchange = () => { egByte = sel.value; egHooks.forEach(f => f()); };
  const draw = view(function () {
    const e = E.find(e => e.byte === egByte); sel.value = egByte;
    cloud($("eg-cloud"), [{ name: `M_x for '${e.byte}' (χ=64)`, re: e.re, im: e.im, color: e.lam1_real ? css("--s1") : css("--s2") }]);
    $("eg-nums").innerHTML = `<span>ρ <b>${fmt(e.rho, 3)}</b></span><span>|λ₂/λ₁| <b>${fmt(e.lam2_lam1_distinct, 3)}</b> (raw ${fmt(e.lam2_lam1, 3)})</span><span>leading λ <b>${e.lam1_real ? "real" : "complex pair"}</b>${e.lam1_real ? "" : `, arg/π ${fmt(e.arg1_over_pi, 3)}`}</span>`;
    legend($("eg-leg"), [[css("--s1"), "leading eigenvalue real", true], [css("--s2"), "leading eigenvalue complex pair", true]]);
    const items = E.slice().sort((a, b) => b.lam2_lam1_distinct - a.lam2_lam1_distinct).map(d => ({ label: d.byte, v: d.lam2_lam1_distinct, sel: d.byte === egByte,
      color: d.lam1_real ? css("--s1") : css("--s2"), byte: d.byte,
      tip: `<div class="v">${esc(d.byte)}: |λ₂/λ₁| = ${fmt(d.lam2_lam1_distinct, 3)}</div><div class="l">ρ ${fmt(d.rho, 3)} · ${d.lam1_real ? "real λ₁" : "complex λ₁, arg/π " + fmt(d.arg1_over_pi, 3)} · click to select</div>` }));
    bars($("eg-bars"), { items, height: 250, ylabel: "|λ₂/λ₁| (distinct)", ydomain: [0, 1], onclick: d => { egByte = d.byte; egHooks.forEach(f => f()); } });
  });
  egHooks.push(draw);
})();
(function fixedPoints() {
  const F = MM.fixed_points || [], E = MM.eig || []; if (!F.length || !$("fp-tab")) return;
  const tk = a => a.map(t => `${esc(t[0])} <span style="color:var(--ink-3)">${fmt(t[1], 2)}</span>`).join(" ");
  const draw = () => {
    $("fp-tab").innerHTML = `<tr><th>byte</th><th>ρ</th><th>λ₁</th><th>|λ₂/λ₁|</th><th>after 16 copies: top p</th><th>after 30: top p</th><th>entropy (bits)</th><th>cos(h₂₉,h₃₀)</th><th>direction readout (z)</th></tr>` +
      F.map((f, i) => { const e = E[i] || {}; return `<tr data-b="${esc(f.byte)}" style="cursor:pointer" class="${f.byte === egByte ? "best" : ""}"><td class="mono">${esc(f.byte)}</td><td>${fmt(e.rho, 3)}</td><td>${e.lam1_real ? "real" : "pair"}</td><td>${fmt(e.lam2_lam1_distinct, 2)}</td>` +
        `<td class="mono">${tk(f.top16.slice(0, 2))}</td><td class="mono">${tk(f.top.slice(0, 2))}</td><td>${fmt(f.entropy_bits, 2)}</td><td>${fmt(f.cos_29_30, 3)}</td><td class="mono">${tk(f.readout_dir30.slice(0, 3))}</td></tr>`; }).join("");
    $("fp-tab").querySelectorAll("tr[data-b]").forEach(tr => tr.onclick = () => { egByte = tr.dataset.b; egHooks.forEach(f => f()); });
  };
  draw(); egHooks.push(draw);
})();
function blockSrc(g, basis) { const Bk = (MM.blocks || {})[g]; return Bk ? { Bk, src: basis === "hosvd" ? Bk.hosvd : Bk.shared_basis } : null; }
const BASIS_SEG = [["hosvd", "HOSVD (separate in/out)"], ["shared", "Shared state basis"]];
(function blocks() {
  let g = "trained", basis = "hosvd";
  const draw = view(function () {
    const q = blockSrc(g, basis); if (!q || !$("bk-plot")) return; const { Bk, src } = q;
    $("bk-pill").innerHTML = pill(g);
    const base = (MM.base || {}).bpb_t8, uni = Math.log2(73);
    chart($("bk-plot"), { series: [
      { name: "keep blocks only", color: gcol(g), points: src.K.map(k => ({ x: k.K, y: k.bpb_t8, label: `K=${k.K}, off-block mass ${fmt(k.offblock_mass, 2)}` })) },
      { name: "blocks + hub index kept", color: css("--s3"), points: src.K.map(k => ({ x: k.K, y: k.hub_bpb_t8, label: `K=${k.K}` })) },
      { name: "random partition, same sizes", color: css("--ink-3"), line: false, hollow: true, points: src.K.flatMap(k => k.null_bpb_t8.map((v, j) => ({ x: k.K, y: v, label: `K=${k.K}, null draw ${j + 1}` }))) },
      { name: "full model", color: css("--accent"), dash: "4 4", dots: false, points: [{ x: 1.7, y: base }, { x: 9.4, y: base }] },
      { name: "uniform (log₂ 73)", color: css("--hot"), dash: "2 3", dots: false, points: [{ x: 1.7, y: uni }, { x: 9.4, y: uni }] }],
      xlog: true, xdomain: [1.7, 9.4], xfmt: "d", xtickvalues: [2, 4, 8], xlabel: "number of blocks K", ylabel: "val bits/byte (t ≥ 8)", height: 250, ydomain: [0.9, 6.6] });
    const lg = document.createElement("div"); lg.className = "legend";
    legend(lg, [[gcol(g), "keep blocks only"], [css("--s3"), "blocks + hub kept"], [css("--ink-3"), "random partition", true], [css("--accent"), "full model"], [css("--hot"), "uniform"]]); $("bk-plot").prepend(lg);
    $("bk-tab").innerHTML = `<tr><th>K</th><th>off-block ‖G‖²</th><th>kept</th><th>bpb</th><th>+ hub</th><th>null</th></tr>` +
      src.K.map(k => `<tr class="${k.K === 2 ? "best" : ""}"><td>${k.K}</td><td>${fmt(k.offblock_mass, 3)}</td><td>${fmt(k.kept_frac, 3)}</td><td>${fmt(k.bpb_t8, 2)}</td><td>${fmt(k.hub_bpb_t8, 2)}</td><td>${fmt(d3.mean(k.null_bpb_t8), 2)}</td></tr>`).join("") +
      `<tr><td colspan="6" class="l">full model ${fmt(base, 3)} bpb · uniform ${fmt(uni, 2)} · Tucker rebuild error ${fmtG(Bk.tucker_rebuild_err)}</td></tr>`;
  });
  seg($("bk-gauge"), GSEG, g, v => { g = v; draw(); });
  seg($("bk-basis"), BASIS_SEG, basis, v => { basis = v; draw(); });
})();
(function blockHeat() {
  let g = "trained", basis = "hosvd", slice = "sum";
  const draw = view(function () {
    const q = blockSrc(g, basis); if (!q || !$("bk-heat")) return; const { src } = q;
    $("bh-pill").innerHTML = pill(g);
    const hs = basis === "hosvd";
    const sl = $("bh-slice"); sl.style.opacity = hs ? 1 : 0.4; sl.querySelectorAll("button").forEach(b => b.disabled = !hs);
    const M = hs && slice !== "sum" ? src.heat_leg[+slice].heat : src.heat_sum;
    const K4 = src.K.find(k => k.K === 4);
    const ro = hs ? src.heat_order_rows : src.heat_order, co = hs ? src.heat_order_cols : src.heat_order;
    const rl = ro.map(i => (hs ? K4.row_lab : K4.lab)[i]), cl = co.map(i => (hs ? K4.col_lab : K4.lab)[i]);
    heatmap($("bk-heat"), { M, color: seqCol(0), rowBreaks: breaks(rl), colBreaks: breaks(cl), xlabel: hs ? "out-state HOSVD index (reordered)" : "state index, out (shared basis, reordered)",
      ylabel: hs ? "in-state HOSVD index (reordered)" : "state index, in", maxw: 620,
      tip: (a, b, v) => `<div class="l">${hs ? `in ${ro[a]} → out ${co[b]}` : `state ${ro[a]} → ${co[b]}`}${hs && slice !== "sum" ? ` · leg ${slice}` : " · Σ over leg"}</div><div class="v">|core| ${fmtG(v)}</div><div class="l">blocks (K=4): row ${rl[a]}, col ${cl[b]}</div>` });
  });
  seg($("bh-gauge"), GSEG, g, v => { g = v; draw(); });
  seg($("bh-basis"), BASIS_SEG, basis, v => { basis = v; draw(); });
  seg($("bh-slice"), [["sum", "Σ leg"], ["0", "leg 0"], ["1", "leg 1"], ["2", "leg 2"], ["3", "leg 3"]], slice, v => { slice = v; draw(); });
})();
(function stepFactor() {
  const MC = CP.memory_crosscheck, E = MM.eig || [], SF = (((CB.memory || {})[MAIN]) || {}).step_factor_by_byte;
  if (!$("sf-plot") || (!MC && !(E.length && SF))) return;
  let run = MAIN, xk = "lam2_lam1_distinct", yk = "factor_l2";
  const rowsOf = r => { if (MC && MC[r]) { const c = MC[r].cols; return MC[r].rows.map(a => Object.fromEntries(c.map((k, i) => [k, a[i]]))); }
    return E.map(e => { const f = SF[e.byte === "␣" ? " " : e.byte]; return f && { byte: e.byte, n: f.n, factor_l2: f.factor_l2, factor_js: f.factor_js, lam2_lam1_distinct: e.lam2_lam1_distinct, lam2_lam1: e.lam2_lam1, rho: e.rho }; }).filter(Boolean); };
  const draw = view(function () {
    const R = rowsOf(run).filter(p => isFinite(p[xk]) && isFinite(p[yk]));
    const cl = b => bclsOf[b === "␣" ? " " : b] || "other";
    const cls = [...new Set(R.map(p => cl(p.byte)))];
    legend($("sf-leg"), cls.map(c => [clsColB(c), c, true]));
    const xl = { lam2_lam1_distinct: "|λ₂/λ₁| of M_x (pair counted once)", lam2_lam1: "|λ₂/λ₁| of M_x (raw)", rho: "spectral radius ρ of M_x (leaf [1, e(x)])" }[xk];
    const r = chart($("sf-plot"), { series: cls.map(c => ({ name: c, color: clsColB(c), line: false, r: 4.5, points: R.filter(p => cl(p.byte) === c).map(p => ({ x: p[xk], y: p[yk], label: `'${p.byte}' · n ${p.n}` })) })),
      xlabel: xl, ylabel: yk === "factor_l2" ? "memory step factor (L2 per step)" : "memory step factor (JS per step)", height: 320 });
    if (r) R.forEach(p => r.svg.append("text").attr("x", r.x(p[xk]) + 6).attr("y", r.y(p[yk]) + 3.5).attr("font-size", 10).attr("font-family", css("--font-mono")).attr("pointer-events", "none").text(p.byte));
    const cc = MC && MC[run] && MC[run][`${yk}_vs_${xk}`];
    $("sf-nums").innerHTML = `<span>${R.length} bytes · ${run === MAIN ? "χ=64" : "χ=128"}</span>` + (cc ? `<span>Pearson <b>${fmt(cc.pearson, 2)}</b></span><span>Spearman <b>${fmt(cc.spearman, 2)}</b></span>` : "");
  });
  if (MC) seg($("sf-run"), BRUNS.filter(b => MC[b[0]]), run, v => { run = v; draw(); });
  seg($("sf-x"), [["lam2_lam1_distinct", "|λ₂/λ₁| distinct"], ["lam2_lam1", "|λ₂/λ₁| raw"], ["rho", "ρ"]], xk, v => { xk = v; draw(); });
  seg($("sf-y"), [["factor_l2", "L2 factor"], ["factor_js", "JS factor"]], yk, v => { yk = v; draw(); });
})();
(function seeds() {
  const SD = CP.seeds; if (!SD || !$("sd-cloud")) return;
  const runs = Object.keys(SD.eig_clouds), cols = ["--s1", "--s2", "--s3"], bytes = SD.eig_clouds[runs[0]].map(c => c.byte);
  let b = bytes[0], k = "4";
  const draw = view(function () {
    legend($("sd-leg"), runs.map((r, i) => [css(cols[i]), r.replace("txt_mps_chi128_ce_lr0.001", "seed 0").replace("seed 0_s", "seed "), true]));
    cloud($("sd-cloud"), runs.map((r, i) => { const c = SD.eig_clouds[r].find(c => c.byte === b); return { name: r, re: c.re, im: c.im, color: css(cols[i]), opacity: 0.6 }; }));
    const pc = ["--s4", "--s5", "--s7"];
    legend($("sd-leg2"), SD.pairs.map((p, i) => [css(pc[i]), p.pair.map(r => (r.match(/_s(\d)$/) || [0, "0"])[1]).join(" vs ")]).concat([[css("--ink-3"), "random subspaces (mean dashed, 95th pct dotted)"]]));
    chart($("sd-cos"), { series: SD.pairs.map((p, i) => ({ name: "seeds " + p.pair.map(r => (r.match(/_s(\d)$/) || [0, "0"])[1]).join(" vs "), color: css(pc[i]),
      points: (p.subspace_cos[k] || []).map((v, j) => ({ x: j + 1, y: v, label: `principal cosine ${j + 1} of ${k}` })) }))
      .concat(SD.pairs.slice(0, 1).flatMap(p => { const nc = p.null_cos[k];
        if (nc && typeof nc === "object") return [{ name: "random subspaces: mean", color: css("--ink-3"), dash: "4 4", r: 2.5, points: nc.mean.map((v, j) => ({ x: j + 1, y: v, label: `null mean, cosine ${j + 1}` })) },
          { name: "random subspaces: 95th pct", color: css("--ink-3"), dash: "1 3", dots: false, points: nc.p95.map((v, j) => ({ x: j + 1, y: v, label: `null p95, cosine ${j + 1}` })) }];
        return [{ name: "random-subspace mean", color: css("--ink-3"), dash: "4 4", dots: false, points: [{ x: 1, y: nc }, { x: +k, y: nc }] }]; })),
      xlabel: "principal cosine index", ylabel: "cosine", ydomain: [0, 1.04], height: 280, xfmt: "d", xdomain: [0.7, +k + 0.3], xtickvalues: d3.range(1, +k + 1) });
    $("sd-tab").innerHTML = `<tr><th>seed pair</th><th>Spearman |λ₂/λ₁|</th><th>Pearson</th><th>mean |λ|-profile corr</th><th>fixed-point top-1 agree</th><th>balanced spectra Δ (in/leg/out/emb/B)</th><th>trained B Δ</th></tr>` +
      SD.pairs.map(p => `<tr><td class="mono">${p.pair.map(r => (r.match(/_s(\d)$/) || [0, "0"])[1]).join(" vs ")}</td><td>${fmt(p.lam2_lam1_spearman, 2)}</td><td>${fmt(p.lam2_lam1_pearson, 2)}</td><td>${fmt(d3.mean(p.eig_mag_profile_corr), 3)}</td><td>${(100 * p.fixed_point_top1_agree).toFixed(0)}%</td>` +
        `<td>${["in", "leg", "out", "emb", "B"].map(q => (100 * p.minnorm_spectra_rel_diff[q]).toFixed(1) + "%").join(" / ")}</td><td>${(100 * p.trained_spectra_rel_diff.B).toFixed(1)}%</td></tr>`).join("");
  });
  seg($("sd-byte"), bytes.map(x => [x, x]), b, v => { b = v; draw(); });
  seg($("sd-k"), Object.keys(SD.pairs[0].subspace_cos).map(x => [x, x]), k, v => { k = v; draw(); });
})();

// ================================================================ §4b behaviour
(function memory() {
  const MEM = CB.memory; if (!MEM || !$("mm-plot")) return;
  let run = MAIN, met = "ratio_geo";
  const draw = view(function () {
    const R = MEM[run], lags = R.lags;
    const S = MEM.categories.map(c => ({ name: c, color: clsColB(c), r: 3, points: lags.map((l, i) => ({ x: l, y: R.by_cat[c] && R.by_cat[c][met] ? R.by_cat[c][met][i] : null, label: `n = ${R.by_cat[c] ? R.by_cat[c].n[i] : 0}` })).filter(p => p.y != null) }))
      .concat([{ name: ANNOT.RESET.all, color: css("--ink"), width: 2.6, r: 3, points: lags.map((l, i) => ({ x: l, y: R.overall[met][i], label: `n = ${R.overall.n[i]}` })) }]);
    legend($("mm-leg"), S.map(s => [s.color, s.name]));
    const lab = { ratio_geo: "remaining L2 (geo-mean ratio)", ratio_med: "remaining L2 (median ratio)", js: "JS divergence (bits)", frac_js_gt_0p01: "fraction with JS > 0.01" }[met];
    chart($("mm-plot"), { series: S, ylog: met !== "frac_js_gt_0p01", xlabel: "lag: bytes since the changed letter", ylabel: lab, height: 320, xfmt: "d" });
  });
  seg($("mm-run"), BRUNS, run, v => { run = v; draw(); });
  seg($("mm-metric"), [["ratio_geo", "L2 ratio (geo)"], ["ratio_med", "L2 ratio (median)"], ["js", "JS bits"], ["frac_js_gt_0p01", "JS > 0.01"]], met, v => { met = v; draw(); });
})();
(function examples() {
  const EX = (CB.memory || {}).examples, sel = $("ex-pick"); if (!EX || !sel) return;
  sel.innerHTML = EX.map((e, i) => `<option value="${i}">${i + 1}. ${esc(e.orig.replace(/\n/g, "↵"))} · ${e.final_cat}</option>`).join("");
  let cur = 0; sel.onchange = () => { cur = +sel.value; draw(); };
  const draw = view(function () {
    const e = EX[cur]; let dpos = -1; for (let i = 0; i < e.orig.length; i++) if (e.orig[i] !== e.mod[i]) { dpos = i; break; }
    const mark = s => esc(s.slice(0, dpos)) + "<b>" + esc(s[dpos] || "") + "</b>" + esc(s.slice(dpos + 1));
    $("ex-strings").innerHTML = `original  ${mark(e.orig)}\nchanged   ${mark(e.mod)}\n<span style="color:var(--ink-3)">strongest boundary crossed by the end: ${e.final_cat}</span>`;
    chart($("ex-plot"), { series: [{ name: "JS (bits)", color: css("--g-gf"), points: e.js.map((v, i) => ({ x: i, y: Math.max(v, 1e-5), label: `lag ${i}` })) }], ylog: true, xlabel: "lag (bytes after the change)", ylabel: "JS (bits)", height: 220, xfmt: "d" });
    $("ex-tab").innerHTML = `<tr><th>lag</th><th>original: top (p)</th><th>changed: top (p)</th><th>JS</th><th>L2</th></tr>` +
      e.js.map((v, i) => `<tr><td>${i}</td><td class="mono">${esc(disp(e.top_o[i]))} ${fmt(e.p_o[i], 2)}</td><td class="mono">${esc(disp(e.top_m[i]))} ${fmt(e.p_m[i], 2)}</td><td>${fmt(v, 3)}</td><td>${fmt(e.l2[i], 1)}</td></tr>`).join("");
  });
})();
function corrBars(host, rows) {
  const mx = Math.max(1e-9, d3.max(rows.filter(r => r[1] != null && isFinite(r[1])), r => Math.abs(r[1])) || 1);
  rows = rows.filter(r => r[1] != null && isFinite(r[1]));
  host.innerHTML = `<div class="bars">${rows.map(([l, v, g]) => `<div class="r" style="grid-template-columns:9.5rem minmax(0,1fr) 3rem"><span style="font-family:var(--font-ui);font-size:12px">${l}</span><span class="b" style="width:${Math.max(1, 100 * Math.abs(v) / mx)}%;background:${gcol(g)}"></span><span class="n">${fmt(v, 2)}</span></div>`).join("")}</div>`;
}
(function families() {
  const F = CB.families; if (!F || !$("fm-heat")) return;
  const MATS = [["behaviour", "Behaviour χ=64", "gaugefree"], ["behaviour_chi128", "Behaviour χ=128", "gaugefree"], ["M_trained", "M_x trained", "trained"], ["M_min_norm", "M_x balanced", "minnorm"],
    ["emb_trained", "emb trained", "trained"], ["emb_min_norm", "emb balanced", "minnorm"], ["Mc_trained", "M_x centred, trained", "trained"], ["Mc_min_norm", "M_x centred, balanced", "minnorm"]];
  let cur = "behaviour";
  const draw = view(function () {
    const m = MATS.find(x => x[0] === cur), o = F.order, labs = o.map(i => disp(F.labels[i]));
    $("fm-pill").innerHTML = pill(m[2]);
    const M = o.map(i => o.map(j => F[cur][i][j]));
    const cl = o.map(i => F.clusters8[i]);
    heatmap($("fm-heat"), { M, color: divCol(1), rowLabels: labs, colLabels: labs, rowBreaks: breaks(cl), colBreaks: breaks(cl), maxw: 560,
      tip: (a, b, v) => `<div class="v">${esc(labs[a])} · ${esc(labs[b])}: ${fmt(v, 3)}</div><div class="l">${m[1]} cosine · clusters ${cl[a]} / ${cl[b]}</div>` });
    const C = F.corr_with_behaviour;
    corrBars($("fm-corr"), MATS.slice(1).map(x => [x[1], (C[x[0]] || {}).pearson, x[2]]).concat([["emb centred, trained", (C.embc_trained || {}).pearson, "trained"], ["emb centred, balanced", (C.embc_min_norm || {}).pearson, "minnorm"]]));
    $("fm-clusters").innerHTML = "<span class='lbl'>behavioural clusters (8)</span>" + Object.entries(F.cluster_members).map(([c, mem]) => `<span><b>${c}</b> <span class="mono">${mem.map(x => esc(disp(x))).join(" ")}</span></span>`).join("");
  });
  seg($("fm-mat"), MATS.map(x => [x[0], x[1]]), cur, v => { cur = v; draw(); });
})();
(function commutator() {
  const Cm = CB.commutator; if (!Cm || !$("cm-heat")) return;
  const MATS = [["js_lag0", "Model χ=64", "gaugefree"], ["js_lag1", "χ=64, +1 byte", "gaugefree"], ["js_lag0_chi128", "Model χ=128", "gaugefree"], ["js_lag1_chi128", "χ=128, +1 byte", "gaugefree"],
    ["emp_trigram_js", "Data (trigram)", "gaugefree"], ["emp_bigram_js", "Data (bigram ref.)", "gaugefree"], ["alg_trained", "‖[M_a,M_b]‖ trained", "trained"], ["alg_min", "‖[M_a,M_b]‖ balanced", "minnorm"]];
  let cur = "js_lag0";
  const draw = view(function () {
    const m = MATS.find(x => x[0] === cur), o = Cm.order, labs = o.map(i => disp(Cm.labels[i]));
    $("cm-pill").innerHTML = pill(m[2]);
    const M = o.map(i => o.map(j => i === j ? NaN : Cm[cur][i][j]));
    heatmap($("cm-heat"), { M, color: seqCol(0), rowLabels: labs, colLabels: labs, cell: 14, maxw: 520,
      tip: (a, b, v) => `<div class="v">a = ${esc(labs[a])}, b = ${esc(labs[b])}: ${fmtG(v)}</div><div class="l">${m[1]}${cur.startsWith("alg") ? "" : " (bits)"}</div>` });
    const C = Cm.corr_with_js_lag0;
    corrBars($("cm-corr"), MATS.slice(1).map(x => [x[1], (C[x[0]] || {}).pearson, x[2]]).concat([
      ["lag-1 JS vs ‖[M_a,M_b]‖ trained", Cm.corr_js_lag1_vs_alg.trained.pearson, "trained"], ["lag-1 JS vs ‖[M_a,M_b]‖ balanced", Cm.corr_js_lag1_vs_alg.min_norm.pearson, "minnorm"],
      ["beyond-bigram: model vs data", Cm.corr_js_lag0_minus_bigram_vs_trigram_minus_bigram.pearson, "gaugefree"]]));
  });
  seg($("cm-mat"), MATS.map(x => [x[0], x[1]]), cur, v => { cur = v; draw(); });
})();
(function hankel() {
  const HK = CB.hankel; if (!HK || !$("hk-plot")) return;
  let mat = "one", vr = "start", cent = "col";
  const draw = view(function () {
    const key = vr === "linear" ? "start_linear_two" : `${vr}_${mat}`;
    if (vr === "linear" && mat === "one") { mat = "two"; seg($("hk-mat"), [["one", "1 byte"], ["two", "2 bytes"]], mat, v => { mat = v; draw(); }); }
    const sv = o => cent === "col" ? o.sv : o.sv_double_centred;
    const S = [{ name: "data (Witten-Bell)", o: HK.empirical[mat], color: css("--ink") }, { name: `model χ=64 (${vr})`, o: HK[MAIN][key], color: css("--s1") }, { name: `model χ=128 (${vr})`, o: HK[R128][key], color: css("--s2") }]
      .filter(s => s.o).map(s => ({ ...s, dots: false, points: sv(s.o).map((v, i) => ({ x: i + 1, y: v, label: `index ${i + 1}` })) }));
    legend($("hk-leg"), S.map(s => [s.color, s.name]));
    chart($("hk-plot"), { series: S, xlog: true, ylog: true, xlabel: "singular value index", ylabel: "σᵢ / σ₁", height: 300, ydomain: [1e-4, 1.2] });
    const ck = cent === "col" ? "col_centred" : "double_centred";
    $("hk-tab").innerHTML = `<tr><th>matrix (${cent === "col" ? "column-centred" : "double-centred"})</th><th>participation</th><th>n90</th><th>n99</th><th>n99.9</th></tr>` +
      S.map(s => `<tr><td>${s.name}</td><td>${fmt(s.o[ck].participation, 2)}</td><td>${s.o[ck].n90}</td><td>${s.o[ck].n99}</td><td>${s.o[ck].n999}</td></tr>`).join("") +
      `<tr><td colspan="5" class="l">KL(data ‖ model, in-context) χ=64 ${fmt(HK[MAIN].kl_emp_vs_context_bits_mean, 3)} bits, χ=128 ${fmt(HK[R128].kl_emp_vs_context_bits_mean, 3)} · ${HK.n_prefixes} prefixes</td></tr>`;
  });
  seg($("hk-mat"), [["one", "1 byte"], ["two", "2 bytes"]], mat, v => { mat = v; if (mat === "one" && vr === "linear") { vr = "start"; seg($("hk-var"), VARS, vr, pv); } draw(); });
  const VARS = [["start", "From h₀"], ["context", "In real contexts"], ["linear", "Linear WFA (2 bytes)"]], pv = v => { vr = v; draw(); };
  seg($("hk-var"), VARS, vr, pv);
  seg($("hk-cent"), [["col", "Column-centred"], ["double", "Double-centred"]], cent, v => { cent = v; draw(); });
})();
(function atlas() {
  const A = (CB.atlas || {}).points; if (!A || !$("at-plot")) return;
  const n = A.ctx.length;
  let basis = "trained", ax = [0, 1], col = "cur_cls";
  const COLS = [["cur_cls", "current byte class"], ["entropy", "predicted entropy (bits)"], ["loss", "loss on next byte (bits)"], ["pos_in_word", "letters into the word"], ["in_quote", "inside a quote"],
    ["end_sentence", "current byte ends a sentence"], ["ds", "Δs trained (log-norm step)"], ["s", "s trained (log scale)"], ["seen", "bytes seen"]];
  const sel = $("at-col"); sel.innerHTML = COLS.map(([v, l]) => `<option value="${v}">${l}</option>`).join(""); sel.onchange = () => { col = sel.value; draw(); };
  const draw = view(function () {
    const pc = A[{ trained: "pc_trained", minnorm: "pc_min", logit: "pc_logit" }[basis]];
    $("at-pill").innerHTML = pill(basis === "logit" ? "gaugefree" : basis);
    let cf, leg;
    if (col === "cur_cls") { cf = i => clsColB(A.cur_cls[i]); leg = CLS_B.map(c => [clsColB(c), c, true]); }
    else if (col === "in_quote" || col === "end_sentence") { cf = i => A[col][i] ? css("--hot") : css("--ref"); leg = [[css("--hot"), "yes", true], [css("--ref"), "no", true]]; }
    else { const v = A[col].slice().sort(d3.ascending), lo = d3.quantile(v, 0.02), hi = d3.quantile(v, 0.98);
      const f = d3.interpolateRgbBasis([css("--s7"), css("--s1"), css("--s3"), css("--s4")]);
      cf = i => f(Math.max(0, Math.min(1, (A[col][i] - lo) / (hi - lo || 1))));
      leg = [[`linear-gradient(90deg,${f(0)},${f(0.33)},${f(0.66)},${f(1)})`, `${fmt(lo, 2)} → ${fmt(hi, 2)} (2nd–98th percentile)`]]; }
    $("at-leg").innerHTML = leg.map(([c, l, dot]) => `<span><i class="sw${dot ? " dot" : ""}" style="background:${c};${dot ? "" : "width:60px;height:8px"}"></i>${l}</span>`).join("");
    const pts = d3.range(n).map(i => ({ i, x: pc[i][ax[0]], y: pc[i][ax[1]], c: cf(i) }));
    const sc = scatter($("at-plot"), { points: pts, height: 420, xlabel: `PC${ax[0] + 1}`, ylabel: `PC${ax[1] + 1}`, r: 2.3,
      tip: p => { const i = p.i; return `<div class="mono">…${ctxHTML(A.ctx[i])}<span style="color:var(--ink-3)"> → ${esc(disp(A.nxt[i]))}</span></div><div class="l">${A.cur_cls[i]} · ${A.seen[i]} bytes seen</div><div class="v">entropy ${fmt(A.entropy[i], 2)} bits · loss ${fmt(A.loss[i], 2)}</div><div class="l">s ${fmt(A.s[i], 2)} · Δs ${fmt(A.ds[i], 3)} (trained)</div>`; } });
    const ev = (CB.atlas.summary || {})[{ trained: "explained_var_trained", minnorm: "explained_var_min", logit: "explained_var_logit" }[basis]] || [];
    let note = `Explained variance: PC1 ${fmt(ev[0], 3)}, PC2 ${fmt(ev[1], 3)}, PC3 ${fmt(ev[2], 3)}.`;
    if (TRACE && LIVE.pca) {
      if (basis === "trained") {
        const Z = CORE.pcaCoords(TRACE.states, LIVE.pca), n0 = Math.max(8, Z.length - 16), path = Z.slice(n0).map(z => [sc.x(z[ax[0]]), sc.y(z[ax[1]])]);
        const chars = TRACE.bytes.slice(n0).map(b => disp(b === 10 ? "\n" : String.fromCharCode(b)));
        if (path.length) {
          sc.svg.append("path").attr("d", d3.line().curve(d3.curveCatmullRom)(path)).attr("fill", "none").attr("stroke", css("--ink")).attr("stroke-width", 1.2).attr("opacity", 0.5);
          sc.svg.append("g").selectAll("circle").data(path).join("circle").attr("cx", d => d[0]).attr("cy", d => d[1]).attr("r", (d, i) => i === path.length - 1 ? 6 : 3.4)
            .attr("fill", css("--hot")).attr("stroke", css("--ink")).attr("stroke-width", 1);
          sc.svg.append("g").selectAll("text").data(path).join("text").attr("x", d => d[0] + 5).attr("y", d => d[1] - 5).attr("font-size", 11).attr("font-family", css("--font-mono")).attr("fill", css("--ink")).text((d, i) => chars[i]);
        }
        note += ` Path: the last ${path.length} states of the live text in §2 (labelled by the byte just read; large dot = latest).`;
      } else note += " The live-text trajectory is drawn in the trained basis only.";
    }
    $("at-note").textContent = note;
  });
  atlasHooks.push(draw);
  seg($("at-basis"), [["trained", "Trained"], ["minnorm", "Balanced"], ["logit", "Centred logits"]], basis, v => { basis = v; draw(); });
  seg($("at-pc"), [["0,1", "PC1–PC2"], ["0,2", "PC1–PC3"], ["1,2", "PC2–PC3"]], "0,1", v => { ax = v.split(",").map(Number); draw(); });
})();
(function dsEntropy() {
  const A = (CB.atlas || {}).points; if (!A || !$("ds-plot")) return;
  let g = "trained";
  const draw = view(function () {
    const key = g === "trained" ? "ds" : "ds_min", S = CB.atlas.summary;
    $("ds-pill").innerHTML = pill(g);
    legend($("ds-leg"), CLS_B.map(c => [clsColB(c), c, true]));
    scatter($("ds-plot"), { points: A.entropy.map((e, i) => ({ i, x: e, y: A[key][i], c: clsColB(A.cur_cls[i]) })), height: 300, xlabel: "predicted next-byte entropy (bits)", ylabel: "Δs (log-norm increment)", r: 2,
      tip: p => `<div class="mono">…${ctxHTML(A.ctx[p.i])}</div><div class="v">entropy ${fmt(p.x, 2)} · Δs ${fmt(p.y, 3)}</div>` });
    $("ds-nums").innerHTML = `<span>Spearman(entropy, Δs) <b>${fmt(S["spearman_entropy_vs_ds_" + (g === "trained" ? "trained" : "min")], 2)}</b></span><span>Spearman(entropy, s) <b>${fmt(S["spearman_entropy_vs_s_" + (g === "trained" ? "trained" : "min")], 2)}</b></span><span>η² of Δs by current byte <b>${fmt(S["eta2_ds_by_current_byte_" + (g === "trained" ? "trained" : "min")], 2)}</b></span>`;
  });
  seg($("ds-g"), GSEG, g, v => { g = v; draw(); });
})();
(function perByte() {
  const PB = CB.per_byte_loss; if (!PB || !$("pb-plot")) return;
  let run = MAIN, met = "bits";
  const draw = view(function () {
    const R = PB[run];
    const items = R.rows.map(r => ({ label: disp(r.byte), v: r[met], color: clsColB(bclsOf[r.byte] || "other"), ref: met === "bits" ? r.unigram_bits : null,
      tip: `<div class="v">target ${esc(disp(r.byte))}: ${fmt(r.bits, 2)} bits</div><div class="l">share of loss ${(100 * r.share).toFixed(1)}% · accuracy ${(100 * r.acc).toFixed(0)}% · unigram ${fmt(r.unigram_bits, 2)} bits · n ${r.n}</div>` }));
    legend($("pb-leg"), CLS_B.map(c => [clsColB(c), c, true]).concat(met === "bits" ? [[css("--ink"), "unigram −log₂ p (tick)"]] : []));
    bars($("pb-plot"), { items, height: 250, ylabel: { bits: "bits when this byte is the target", share: "share of total loss", acc: "accuracy" }[met], yfmt: met === "bits" ? "~g" : ".0%" });
  });
  seg($("pb-run"), BRUNS, run, v => { run = v; draw(); });
  seg($("pb-metric"), [["bits", "Bits"], ["share", "Share of loss"], ["acc", "Accuracy"]], met, v => { met = v; draw(); });
})();

// ================================================================ §5 trees and images (report2/data/trees.json)
function renderTrees(T, el) {
  const capT = id => { const t = document.getElementById(id); return t ? t.innerHTML : ""; };
  const RUNS = [["txt_chi32_lr0.003_ce", "Text, balanced"], ["txt_chain_chi32_lr0.003_ce", "Text, chain"], ["img_mnist_sh_chi32_lr0.003_ce", "MNIST log-loss"],
    ["img_mnist_sh_chi32_lr0.003", "MNIST sq. loss"], ["img_fashion_sh_chi32_lr0.003", "Fashion sq. loss"]].filter(r => T.models[r[0]]);
  const G3 = [["trained", "Trained"], ["minnorm", "Balanced"], ["step0", "Step 0"]];
  const ST = { run: RUNS.find(r => r[0] === "img_mnist_sh_chi32_lr0.003_ce") ? "img_mnist_sh_chi32_lr0.003_ce" : RUNS[0][0], gauge: "trained", node: null };
  const isTxt = () => ST.run.startsWith("txt");
  const FASHION = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"];
  const clsName = c => ST.run.includes("fashion") ? FASHION[c] : String(c);
  const subs = [];
  const redraw = () => subs.forEach(f => { try { f(); } catch (e) { console.error(e); } });
  el.innerHTML = `
  <div class="bench" style="margin-top:1.25rem"><div class="controls"><span><span class="lbl">Model</span><span class="seg" id="tr-run"></span></span>
    <span><span class="lbl">Gauge</span><span class="seg" id="tr-g"></span></span></div>
    <div class="nums" id="tr-sum"></div></div>
  <div class="bench"><div class="controls"><span><span class="lbl">Colour by</span><span class="seg" id="tr-meas"></span></span></div>
    <div class="ph">(a) The tree, coloured per core or bond <span id="tr-pill"></span></div>
    <div class="legend" id="tr-leg"></div>
    <div class="scroll"><svg id="tr-svg" viewBox="0 0 1100 300" style="min-width:640px;width:100%"></svg></div>
    <div class="ph" style="margin-top:0.6rem">Tucker spectra of the selected core <span id="tr-node"></span> <span class="pill tr">trained gauge</span><span class="pill mn">balanced gauge</span><span class="pill s0">step 0</span></div>
    <div class="three" id="tr-spec"></div>
    <div class="cap">${capT("cap-tree")}</div></div>
  <div class="bench" id="tp-bench"><div class="controls"><span><span class="lbl">Height-1 node</span><span class="seg" id="tp-node"></span></span></div>
    <div class="ph">(b) Byte-pair nodes: top centred components of the pair-state table vs bigram PMI (40 most frequent bytes) <span id="tp-pill"></span></div>
    <div class="dcards" id="tp-maps" style="grid-template-columns:repeat(auto-fill,minmax(min(100%,240px),1fr))"></div>
    <div class="nums" id="tp-nums"></div><div class="cap">${capT("cap-tpairs")}</div></div>
  <div class="bench" id="im-bench">
    <div class="ph">(c) Image leaf map: top 12 templates (4×4 patch weights) <span id="lt-pill"></span></div>
    <div class="legend" id="lt-leg"></div><div id="lt-tiles" class="gtiles"></div>
    <div class="ph" style="margin-top:0.9rem">Level-1 cores (two neighbouring patches): top output directions as left ⊗ right pixel pairs <span id="l1-pill"></span></div>
    <div id="l1-tiles" class="gtiles"></div>
    <div class="controls" style="margin-top:0.9rem"><span><span class="lbl">Height</span><span class="seg" id="ex-h"></span></span><span><span class="lbl">Direction</span><span class="seg" id="ex-r"></span></span></div>
    <div class="ph">Real test patches with the most extreme projections on a parent-leg Tucker direction (node containing patch 27) <span id="ex2-pill"></span></div>
    <div id="ex-gal"></div><div class="cap">${capT("cap-img")}</div></div>
  <div class="bench" id="cl-bench"><div class="controls"><span><span class="lbl">Root slices in</span><span class="seg" id="cl-g"></span></span></div>
    <div class="ph">(d) Class structure at the root <span id="cl-pill"></span></div>
    <div class="two"><div class="panel"><div class="ph">Row-space overlap of the per-class root slices W[:,:,c] (top 4)</div><div id="cl-heat" style="max-width:420px"></div></div>
      <div class="panel"><div class="ph">Effective rank of each class slice</div><div id="cl-er"></div><div class="nums" id="cl-nums"></div></div></div>
    <div class="ph" style="margin-top:0.6rem">Class separation of node states by height <span class="pill gf">gauge-free</span></div>
    <div class="legend" id="cs-leg"></div><div id="cs-plot"></div><div class="cap">${capT("cap-classes")}</div></div>
  <div class="bench" id="sd2-bench"><div class="controls"><span><span class="lbl">Gauge</span><span class="seg" id="sd2-g"></span></span></div>
    <div class="ph">(e) Three MNIST log-loss seeds <span id="sd2-pill"></span></div>
    <div class="two"><div class="panel"><div class="ph">Normalised Tucker-spectrum distance between seeds, per level</div><div class="legend" id="sd2-leg"></div><div id="sd2-dist"></div></div>
      <div class="panel"><div class="ph">Subspace overlap (mean cos²) of the top-k templates across seeds</div><div class="legend" id="sd2-leg2"></div><div id="sd2-sub"></div></div></div>
    <div class="ph" style="margin-top:0.6rem">Top-8 leaf templates of each seed</div><div id="sd2-tiles"></div>
    <div class="scroll"><table id="sd2-tab"></table></div><div class="cap">${capT("cap-tseeds")}</div></div>
  <div class="bench" id="dl-bench"><div class="ph">(f) Dead leaf directions: image leaf states [1, f·E] span only a few of the 32 channels</div>
    <div class="scroll"><table id="dl-tab"></table></div><div class="cap">${capT("cap-dead")}</div></div>`;

  // ---------- global controls + summary
  const M = () => T.models[ST.run], TU = g => M().tucker[g];
  function summary() {
    const gs = TU("trained") && M().tucker.gauge_summary || {}, mt = M().metric || {};
    const met = isTxt() ? `val ${fmt((mt.trained || {}).bpb, 3)} bits/byte` : `test acc ${fmt((mt.trained || {}).acc, 4)}`;
    $("tr-sum").innerHTML = `<span>norm² trained <b>${fmtG(gs.norm2_trained)}</b> · balanced <b>${fmtG(gs.norm2_minnorm)}</b> · ratio <b>${fmt(gs.ratio, 1)}×</b></span>` +
      `<span>step 0 norm² ${fmtG(gs.norm2_step0)}, already ${fmt(gs.ratio_step0, 2)}× its own balanced point</span><span>${met}</span><span>balanced function check ${fmtG(gs.func_maxrel)}</span>`;
    $("tp-bench").style.display = isTxt() ? "" : "none";
    ["im-bench", "cl-bench", "dl-bench"].forEach(id => $(id).style.display = isTxt() ? "none" : "");
    $("sd2-bench").style.display = ST.run === "img_mnist_sh_chi32_lr0.003_ce" ? "" : "none";
  }
  subs.push(summary);
  seg($("tr-run"), RUNS, ST.run, v => { ST.run = v; ST.node = null; redraw(); });
  seg($("tr-g"), G3, ST.gauge, v => { ST.gauge = v; redraw(); });

  // ---------- (a) tree diagram
  let meas = "er_parent";
  const MEAS = [["er_left", "eff. rank left"], ["er_right", "eff. rank right"], ["er_parent", "eff. rank parent"], ["norm2", "core norm²"], ["log_tr_ratio", "bond log₁₀ tr ratio"], ["drift", "bond ‖D−D₀‖/‖D₀‖"]];
  function layout(m) {
    const n = m.n_leaves, geo = m.geometry, byId = {}; geo.forEach(g => byId[g.id] = g);
    const root = geo.reduce((a, b) => (a.height > b.height || (a.height === b.height && a.id > b.id)) ? a : b);
    const xs = {}, hs = {}; let k = 0;
    (function dfs(id) { if (id < n) { xs[id] = k++; hs[id] = 0; return; } const g = byId[id]; g.children.forEach(dfs); xs[id] = d3.mean(g.children, c => xs[c]); hs[id] = g.height; })(root.id);
    const parent = {}; geo.forEach(g => g.children.forEach(c => parent[c] = g.id));
    const pos = {}; geo.forEach(g => { const internal = g.children.filter(c => c >= n), leaves = g.children.filter(c => c < n);
      const other = new Set(internal.flatMap(c => byId[c].positions)); const own = g.positions.filter(p => !other.has(p)); leaves.forEach((c, i) => pos[c] = own[i]); });
    return { n, geo, byId, root, xs, hs, parent, pos, hmax: root.height, nl: k };
  }
  const coreOf = (g, id) => (TU(g).cores || []).find(c => (c.nodes || []).includes(id));
  const bondOf = (g, id, n) => (TU(g).bonds || []).find(b => b.child_nodes === "leaves" ? id < n : Array.isArray(b.child_nodes) && b.child_nodes.includes(id));
  function drawTree() {
    const svg = d3.select("#tr-svg"); svg.selectAll("*").remove();
    const m = M(), L = layout(m), W = 1100, H = 300, px = 24, top = 24, bot = isTxt() ? 34 : 18;
    const X = id => px + (L.xs[id] / Math.max(1, L.nl - 1)) * (W - 2 * px), Y = id => H - bot - (L.hs[id] / L.hmax) * (H - top - bot);
    const g = ST.gauge, isBond = meas === "log_tr_ratio" || meas === "drift";
    $("tr-pill").innerHTML = meas === "drift" ? pill("trained") + ` <span class="verified">trained-gauge trajectory, step 0 → trained</span>` : pill(g);
    const drift = {}; (m.tucker.charge_drift || []).forEach(d => drift[d.var] = d);
    const val = id => { if (isBond) { const b = bondOf(meas === "drift" ? "trained" : g, id, L.n); if (!b) return NaN;
        return meas === "drift" ? (drift[b.var] ? drift[b.var].D_drift_fro / drift[b.var].D0_fro : NaN) : b.log_tr_ratio; }
      const c = coreOf(g, id); return c ? (meas === "norm2" ? Math.log10(c.norm2) : c[meas]) : NaN; };
    const ids = isBond ? Object.keys(L.parent).map(Number) : L.geo.map(x => x.id);
    const vals = ids.map(val).filter(isFinite), ext = d3.extent(vals);
    const col = meas === "log_tr_ratio" ? (v => { const Lm = d3.max(vals, Math.abs) || 1; return d3.interpolateRgbBasis([css("--s1"), css("--surface"), css("--s2")])((v / Lm + 1) / 2); })
      : d3.scaleSequential(d3.interpolateRgb(css("--grid"), css("--accent"))).domain(ext[0] === ext[1] ? [ext[0] - 1, ext[1]] : ext);
    const lab = { er_left: "Tucker eff. rank, left leg", er_right: "Tucker eff. rank, right leg", er_parent: "Tucker eff. rank, parent leg", norm2: "log₁₀ core norm²",
      log_tr_ratio: "log₁₀ tr(child Gram) / tr(parent-side Gram) on the bond (0 = balanced)", drift: "‖D_trained − D₀‖ / ‖D₀‖ on the bond" }[meas];
    $("tr-leg").innerHTML = `<span><i class="sw" style="width:60px;height:8px;background:linear-gradient(90deg,${col(ext[0])},${col((ext[0] + ext[1]) / 2)},${col(ext[1])})"></i>${lab}: ${fmtG(ext[0])} → ${fmtG(ext[1])}</span><span>click a node for its spectra</span>`;
    Object.entries(L.parent).forEach(([c, p]) => { c = +c; const v = isBond ? val(c) : NaN;
      svg.append("line").attr("x1", X(c)).attr("y1", Y(c)).attr("x2", X(p)).attr("y2", Y(p)).attr("stroke", isBond && isFinite(v) ? col(v) : css("--rule"))
        .attr("stroke-width", isBond ? 4 : 1.5).attr("stroke-linecap", "round")
        .on("pointermove", ev => isBond && showTip(ev, `<div class="l">bond above ${c < L.n ? "leaf " + c : "node " + c}</div><div class="v">${lab}: ${fmtG(v)}</div>`)).on("pointerleave", hideTip); });
    L.geo.forEach(nd => { const v = isBond ? NaN : val(nd.id), c = coreOf(g, nd.id), sel = ST.node === nd.id;
      svg.append("circle").attr("cx", X(nd.id)).attr("cy", Y(nd.id)).attr("r", sel ? 8 : 6).attr("fill", isFinite(v) ? col(v) : css("--surface")).attr("stroke", sel ? css("--hot") : css("--ink-3")).attr("stroke-width", sel ? 2.5 : 1)
        .style("cursor", "pointer").on("click", () => { ST.node = nd.id; drawTree(); drawSpec(); })
        .on("pointermove", ev => showTip(ev, `<div class="l">node ${nd.id} · height ${nd.height}${c && c.nodes.length > 1 ? ` · shared core of ${c.nodes.length} nodes` : ""}</div>${isTxt() ? `<div>bytes ${nd.positions[0]}–${nd.positions[nd.positions.length - 1]} (15 = most recent)</div>` : nd.box ? `<div>pixels rows ${nd.box[0]}–${nd.box[1]}, cols ${nd.box[2]}–${nd.box[3]}</div>` : ""}` +
          (c ? `<div class="v">eff. rank L/R/P ${fmt(c.er_left, 1)} / ${fmt(c.er_right, 1)} / ${fmt(c.er_parent, 1)}</div><div class="l">core norm² ${fmtG(c.norm2)}</div>` : "") + (isFinite(v) ? `<div class="l">${lab}: ${fmtG(v)}</div>` : ""))).on("pointerleave", hideTip); });
    for (let i = 0; i < L.n; i++) svg.append("circle").attr("cx", X(i)).attr("cy", Y(i)).attr("r", 2.5).attr("fill", css("--ink-3"));
    if (isTxt()) for (let i = 0; i < L.n; i++) if (L.pos[i] != null) svg.append("text").attr("x", X(i)).attr("y", H - 8).attr("text-anchor", "middle").attr("font-size", 11).attr("font-family", css("--font-mono")).text("t−" + (16 - L.pos[i]));
  }
  function drawSpec() {
    const m = M(), L = layout(m); if (ST.node == null) ST.node = L.root.id;
    const host = $("tr-spec"); host.innerHTML = "";
    const nd = L.byId[ST.node]; $("tr-node").textContent = `(node ${ST.node}, height ${nd.height}${coreOf("trained", ST.node).nodes.length > 1 ? ", shared core" : ""})`;
    const legs = [["s_left", "left child leg"], ["s_right", "right child leg"], ["s_parent", "parent leg"]];
    const ds = legs.map(([k, t]) => { const d = document.createElement("div"); d.className = "panel"; d.innerHTML = `<div class="ph">${t}</div><div></div>`; host.appendChild(d); return d; });
    for (const [i, [k]] of legs.entries()) {
      const d = ds[i];
      chart(d.lastChild, { series: ["trained", "minnorm", "step0"].map(g => { const c = coreOf(g, ST.node); return { name: GLAB[g], color: gcol(g), dash: g === "step0" ? "5 4" : null, r: 2.2,
        points: c ? c[k].map((v, i) => ({ x: i + 1, y: v, label: `index ${i + 1}, eff. rank ${fmt(c["er_" + k.slice(2)], 1)}` })) : [] }; }),
        ylog: true, xlabel: "index", ylabel: "singular value", height: 220, xfmt: "d" });
    }
  }
  subs.push(drawTree, drawSpec);
  seg($("tr-meas"), MEAS, meas, v => { meas = v; drawTree(); });

  // ---------- (b) text byte pairs
  let tpNode = null;
  function drawPairs() {
    if (!isTxt()) return; const TP = (T.text_pairs || {})[ST.run]; if (!TP) return;
    if (!TP.nodes.find(n => n.node === tpNode)) tpNode = TP.nodes[TP.nodes.length - 1].node;
    seg($("tp-node"), TP.nodes.map(n => [n.node, `bytes ${n.positions.join(",")}`]), tpNode, v => { tpNode = v; drawPairs(); });
    const g = ST.gauge, nd = TP.nodes.find(n => n.node === tpNode), G = nd.gauges[g];
    $("tp-pill").innerHTML = pill(g);
    const B = TP.bytes.map(disp), host = $("tp-maps"); host.innerHTML = "";
    const mk = (title, sub, Mx, color, tipf) => { const d = document.createElement("div"); d.className = "dcard"; d.style.cursor = "default"; d.innerHTML = `<div class="t">${title}</div><div class="hm"></div><div>${sub}</div>`; host.appendChild(d);
      heatmap(d.querySelector(".hm"), { M: Mx, color, cell: 6, maxw: 300, xlabel: "second byte", ylabel: "first byte", tip: tipf }); };
    const mask = TP.pmi_mask, pm = TP.pmi.map((r, a) => r.map((v, b) => mask[a * 40 + b] ? v : NaN));
    mk(`Bigram PMI <span class="pill gf">gauge-free</span>`, `top singular values ${TP.pmi_svd.s.slice(0, 3).map(v => fmtG(v)).join(", ")}; additive a+b model R² ${fmt(TP.r2_additive_baseline, 2)}`, pm, divCol(6),
      (a, b, v) => `<div class="v mono">${esc(B[a] + B[b])}</div><div>PMI ${fmt(v, 2)}</div>`);
    if (!G.components) host.insertAdjacentHTML("beforeend", `<div class="verified">Components are not stored for the step-0 gauge; numbers below are.</div>`);
    (G.components || []).forEach((c, i) => mk(`Component ${i + 1} <span>var ${fmt(G.var_frac[i], 3)}</span>`,
      `<span class="toks">+ <span class="p">${c.top.slice(0, 5).map(esc).join(" ")}</span><br>− <span class="m">${c.bottom.slice(0, 5).map(esc).join(" ")}</span></span><br>corr with PMI <b>${fmt(c.corr_pmi, 2)}</b>`, c.map, divCol(),
      (a, b, v) => `<div class="v mono">${esc(B[a] + B[b])}</div><div>component ${i + 1}: ${fmt(v, 3)}</div>`));
    $("tp-nums").innerHTML = `<span>PMI as linear readout of pair states: R² <b>${fmt(G.r2_pmi_state, 3)}</b> (normalised states ${fmt(G.r2_pmi_state_normalised, 3)})</span>` +
      `<span>top-k components R² ${Object.entries(G.r2_pmi_topk).map(([k, v]) => `k=${k}: ${fmt(v, 3)}`).join(", ")}</span>` +
      `<span>principal cosines, first-byte subspace vs PMI left: <b>${G.cos_first_byte_vs_pmi_left.map(v => fmt(v, 2)).join(" ")}</b></span><span>second byte vs PMI right: ${G.cos_second_byte_vs_pmi_right.map(v => fmt(v, 2)).join(" ")}</span>`;
  }
  subs.push(drawPairs);

  // ---------- (c) images
  const tileSVG = (vals, rows, cols, lim, cell = 9) => { const f = d3.interpolateRgbBasis([css("--s1"), css("--surface"), css("--s2")]);
    let s = `<svg viewBox="0 0 ${cols * cell} ${rows * cell}" width="${cols * cell}" height="${rows * cell}" style="border:1px solid var(--rule);border-radius:3px">`;
    vals.forEach((v, i) => s += `<rect x="${(i % cols) * cell}" y="${Math.floor(i / cols) * cell}" width="${cell}" height="${cell}" fill="${f(Math.max(0, Math.min(1, (v / lim + 1) / 2)))}"/>`); return s + "</svg>"; };
  const fig = (inner, cap) => `<figure style="margin:0;display:inline-grid;gap:2px;justify-items:center;font-family:var(--font-ui);font-size:11px;color:var(--ink-2);margin:0 8px 8px 0">${inner}<figcaption>${cap}</figcaption></figure>`;
  function drawImg() {
    if (isTxt()) return; const g = ST.gauge;
    const LT = ((T.leaf_templates || {})[ST.run] || {})[g];
    $("lt-pill").innerHTML = pill(g); $("l1-pill").innerHTML = pill(g); $("ex2-pill").innerHTML = pill(g === "step0" ? "trained" : g);
    if (LT) { const lim = d3.max(LT.templates.flat(), Math.abs) || 1;
      $("lt-tiles").innerHTML = LT.templates.map((t, i) => fig(tileSVG(t, 4, 4, lim, 11), `σ ${fmt(LT.s[i], 2)}<br>const ${fmt(LT.const[i], 2)}`)).join("");
      legend($("lt-leg"), [[`linear-gradient(90deg,${css("--s1")},${css("--surface")},${css("--s2")})`, `pixel weight −${fmt(lim, 2)} … +${fmt(lim, 2)}`], [css("--ink-3"), `leaf-map singular values ${LT.s.slice(0, 3).map(v => fmt(v, 2)).join(", ")} … ${fmt(LT.s[LT.s.length - 1], 3)}`]]);
      $("lt-leg").querySelectorAll(".sw")[0].style.cssText += ";width:60px;height:8px"; }
    const L1 = ((T.level1 || {})[ST.run] || {})[g];
    if (L1) { const lim = d3.max(L1.dirs.flatMap(d => d.pairs.flatMap(p => p.left.concat(p.right))), Math.abs) || 1;
      $("l1-tiles").innerHTML = L1.dirs.map((d, i) => `<div style="display:inline-block;vertical-align:top;margin:0 14px 10px 0;font-family:var(--font-ui);font-size:11px;color:var(--ink-2)"><div><b>dir ${i}</b> σ ${fmt(d.s_parent, 2)} · pixel×pixel ${(100 * d.frac_pixel_block).toFixed(0)}%</div>` +
        d.pairs.map(p => `<div style="display:flex;gap:3px;align-items:center;margin-top:3px">${tileSVG(p.left, 4, 4, lim, 8)}<span>⊗</span>${tileSVG(p.right, 4, 4, lim, 8)}<span>σ ${fmt(p.sigma, 2)}</span></div>`).join("") + "</div>").join(""); }
    drawEx();
  }
  let exH = 1, exR = 0;
  function crop(vals, h, w, sc = 3) { const c = document.createElement("canvas"); c.width = w; c.height = h; const ctx = c.getContext("2d"), im = ctx.createImageData(w, h);
    vals.forEach((v, i) => { im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = v; im.data[4 * i + 3] = 255; }); ctx.putImageData(im, 0, 0);
    c.style.cssText = `width:${w * sc}px;height:${h * sc}px;image-rendering:pixelated;border-radius:3px;background:#000`; return c; }
  function drawEx() {
    const g = ST.gauge === "step0" ? "trained" : ST.gauge, EX = ((T.extremes || {})[ST.run] || {})[g]; const host = $("ex-gal"); host.innerHTML = ""; if (!EX) return;
    const hs = EX.map(e => e.height); if (!hs.includes(exH)) exH = hs[0];
    seg($("ex-h"), hs.map(h => [h, String(h)]), exH, v => { exH = v; drawEx(); });
    const E = EX.find(e => e.height === exH); if (exR >= E.dirs.length) exR = 0;
    seg($("ex-r"), E.dirs.map((d, i) => [i, `#${d.r}`]), exR, v => { exR = v; drawEx(); });
    const d = E.dirs[exR], [h, w] = E.shape, sc = Math.max(2, Math.min(6, Math.floor(96 / Math.max(h, w))));
    const row = (lab, arr, scores) => { const r = document.createElement("div"); r.style.cssText = "display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:4px 0;font-family:var(--font-ui);font-size:12px;color:var(--ink-2)";
      r.innerHTML = `<span style="width:5.5rem">${lab}</span>`; arr.forEach((a, i) => { const f = document.createElement("figure"); f.style.cssText = "margin:0;display:grid;gap:2px;justify-items:center;font-size:10.5px";
        f.appendChild(crop(a, h, w, sc)); const cp = document.createElement("figcaption"); cp.textContent = fmt(scores[i], 2); f.appendChild(cp); r.appendChild(f); }); host.appendChild(r); };
    host.insertAdjacentHTML("beforeend", `<div class="nums"><span>node ${E.node}, height ${E.height}, pixels rows ${E.box[0]}–${E.box[1]}, cols ${E.box[2]}–${E.box[3]}</span><span>σ ${fmt(d.s, 2)}</span><span>score quantiles 5/25/50/75/95%: ${d.score_q.map(v => fmt(v, 2)).join(" ")}</span></div>`);
    row("highest", d.top, d.top_scores); row("lowest", d.bottom, d.bottom_scores);
  }
  subs.push(drawImg);

  // ---------- (d) class structure
  let clg = "trained";
  function drawClasses() {
    if (isTxt()) return; const RC = (T.root_classes || {})[ST.run]; if (!RC) return;
    const R = RC[clg]; $("cl-pill").innerHTML = pill(clg === "gauge_free" ? "gaugefree" : clg);
    const labs = d3.range(10).map(clsName);
    heatmap($("cl-heat"), { M: R.overlap_rows.map((r, a) => r.map((v, b) => a === b ? NaN : v)), color: seqCol(0, Math.max(0.3, d3.max(R.overlap_rows.flat().filter(v => v < 0.999)))), rowLabels: labs.map(l => l.slice(0, 3)), colLabels: labs.map(l => l.slice(0, 3)), cell: 22, maxw: 400,
      tip: (a, b, v) => `<div class="v">${labs[a]} vs ${labs[b]}: ${fmt(v, 3)}</div><div class="l">top-4 row-space overlap (random ${fmt(R.random_baseline, 3)})</div>` });
    bars($("cl-er"), { items: R.er.map((v, c) => ({ label: labs[c].slice(0, 4), v, color: gcol(clg === "gauge_free" ? "gaugefree" : clg), tip: `<div class="v">${labs[c]}: eff. rank ${fmt(v, 2)}</div><div class="l">top-4 energy ${fmt(R.energy_top4[c], 2)}</div>` })), height: 200, ylabel: "eff. rank of W[:,:,c]" });
    $("cl-nums").innerHTML = `<span>mean off-diagonal overlap <b>${fmt(R.mean_off_overlap_rows, 3)}</b> (random ${fmt(R.random_baseline, 3)})</span><span>Σ class eff. ranks <b>${fmt(R.er_sum_classes, 1)}</b> vs joint ${fmt(R.er_joint_left, 1)} (of 32)</span>`;
    const CM = (T.class_means || {})[ST.run]; if (!CM) return;
    const S = [["trained", "gauge-free sep, trained", "sep_gf", null], ["step0", "gauge-free sep, step 0", "sep_gf", "5 4"]].filter(x => CM[x[0]]).map(([g, nm, k, dash]) => ({ name: nm, color: gcol(g), dash,
      points: CM[g].by_height.map(b => ({ x: b.height, y: b[k], label: `height ${b.height}: ${b.n_nodes} nodes, class-mean eff. rank ${fmt(b.er_gf, 2)}` })) }));
    legend($("cs-leg"), S.map(s => [s.color, s.name]));
    chart($("cs-plot"), { series: S, ylog: true, xlabel: "node height (0 = leaves)", ylabel: "class separation (mean over nodes)", height: 250, xfmt: "d", xtickvalues: d3.range(0, 7) });
  }
  subs.push(drawClasses);
  seg($("cl-g"), [["trained", "Trained"], ["minnorm", "Balanced"], ["step0", "Step 0"], ["gauge_free", "Gauge-free (data metric)"]], clg, v => { clg = v; drawClasses(); });

  // ---------- (f) seeds
  let sg = "minnorm";
  function drawSeeds() {
    const SD = T.seeds; if (!SD || ST.run !== "img_mnist_sh_chi32_lr0.003_ce") return;
    $("sd2-pill").innerHTML = pill(sg);
    const LV = sg === "minnorm" ? SD.levels : SD.levels_trained, cols = { left: "--s1", right: "--s3", parent: "--s7" };
    const S = ["left", "right", "parent"].map(k => ({ name: `${k} leg (mean of 3 pairs)`, color: css(cols[k]), points: LV.map(l => ({ x: l.height, y: d3.mean(l[`s_${k}_pair_dist`]), label: `pairs ${l[`s_${k}_pair_dist`].map(v => fmt(v, 3)).join(", ")}; eff. ranks ${l["er_" + k].map(v => fmt(v, 1)).join(", ")}` })) }));
    legend($("sd2-leg"), S.map(s => [s.color, s.name]));
    chart($("sd2-dist"), { series: S, xlabel: "core height", ylabel: "normalised spectrum distance", height: 240, xfmt: "d", xtickvalues: LV.map(l => l.height) });
    const SU = SD.subspaces[sg], sc = { leaf_map: "--s2", level1_left: "--s1", level1_right: "--s3" };
    const S2 = ["leaf_map", "level1_left", "level1_right"].flatMap(k => [{ name: k.replace("_", " "), color: css(sc[k]), points: Object.entries(SU[k]).map(([kk, v]) => ({ x: +kk, y: d3.mean(v), label: `k=${kk}: pairs ${v.map(x => fmt(x, 2)).join(", ")}` })) }])
      .concat([{ name: "random (leaf map)", color: css("--s2"), dash: "4 4", dots: false, points: Object.entries(SU.baseline_leaf).map(([kk, v]) => ({ x: +kk, y: v })) },
        { name: "random (pixels)", color: css("--ink-3"), dash: "4 4", dots: false, points: Object.entries(SU.baseline_pixel).map(([kk, v]) => ({ x: +kk, y: v })) }]);
    legend($("sd2-leg2"), S2.map(s => [s.color, s.name]));
    chart($("sd2-sub"), { series: S2, xlabel: "subspace size k", ylabel: "mean cos² across seed pairs", height: 240, ydomain: [0, 1], xfmt: "d", xtickvalues: [1, 2, 4, 8, 12] });
    const TT = SU.templates, lim = d3.max(Object.values(TT).flat(2), Math.abs) || 1;
    $("sd2-tiles").innerHTML = Object.entries(TT).map(([r, ts]) => `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:4px 0;font-family:var(--font-ui);font-size:12px;color:var(--ink-2)"><span style="width:4.5rem">${(r.match(/_s(\d)_/) || [0, "0"])[1] === "0" ? "seed 0" : "seed " + r.match(/_s(\d)_/)[1]}</span>${ts.map(t => tileSVG(t, 4, 4, lim, 8)).join("")}</div>`).join("");
    const X = SD.cross_model_leaf_map_minnorm || {};
    $("sd2-tab").innerHTML = `<tr><th>leaf-map subspace overlap, different loss / data (balanced)</th><th>k=2</th><th>k=4</th><th>k=8</th></tr>` +
      Object.entries(X).map(([k, v]) => `<tr><td class="mono">${esc(k.replace(/img_|_sh_chi32_lr0\.003/g, "").replace("|", " vs "))}</td><td>${fmt(v[2], 2)}</td><td>${fmt(v[4], 2)}</td><td>${fmt(v[8], 2)}</td></tr>`).join("");
  }
  subs.push(drawSeeds);
  seg($("sd2-g"), [["trained", "Trained"], ["minnorm", "Balanced"]], sg, v => { sg = v; drawSeeds(); });

  // ---------- (g) dead leaf directions
  function drawDead() {
    const DL = T.dead_leaf_directions || {}; if (!Object.keys(DL).length) return;
    $("dl-tab").innerHTML = `<tr><th>model</th><th>leaf-state span (of 32)</th><th colspan="3" style="text-align:center">share of height-1 core norm² acting on reachable inputs</th></tr><tr><th></th><th></th>${["trained", "minnorm", "step0"].map(g => `<th>${pill(g)}</th>`).join("")}</tr>` +
      Object.entries(DL).map(([r, d]) => `<tr class="${r === ST.run ? "best" : ""}"><td class="mono">${esc(r)}</td><td>${d.trained.span_dim}</td>${["trained", "minnorm", "step0"].map(g => `<td>${(100 * d[g].frac_live_both).toFixed(1)}%</td>`).join("")}</tr>`).join("");
  }
  subs.push(drawDead);
  redraw();
  return redraw;
}

// ================================================================ §6 emergence (report2/data/emergence.json)
function renderEmergence(E, el) {
  const capT = id => { const t = document.getElementById(id); return t ? t.innerHTML : ""; };
  // runs are data-driven: every top-level key "<family>_<variant>" with checkpoints. Variant -> colour + line style.
  const VAR = { adam: ["Adam", "--s2", null], sgd: ["SGD", "--s1", "7 4"], adam_bal: ["Adam, balanced init", "--s7", "2 3"], sgd_copy: ["SGD, copy init", "--s5", "9 3 2 3"] };
  const VORD = ["adam", "sgd", "adam_bal", "sgd_copy"];
  const famOf = r => r.split("_")[0], varOf = r => r.slice(famOf(r).length + 1);
  const FAML = { chain: "Chain", img: "MNIST tree" };
  const vlab = r => (VAR[varOf(r)] || [varOf(r).replace(/_/g, " ")])[0];
  const RUNS = Object.keys(E).filter(k => E[k] && Array.isArray(E[k].steps) && /^(chain|img)_/.test(k))
    .sort((a, b) => famOf(a).localeCompare(famOf(b)) || ((VORD.indexOf(varOf(a)) + 99) % 99) - ((VORD.indexOf(varOf(b)) + 99) % 99) || a.localeCompare(b))
    .map(r => [r, `${FAML[famOf(r)] || famOf(r)}, ${vlab(r)}`]);
  const famRuns = f => RUNS.filter(r => famOf(r[0]) === f).map(r => r[0]);
  const rc = r => css((VAR[varOf(r)] || [0, "--ink-3"])[1]);
  const rdash = r => (VAR[varOf(r)] || [0, 0, "3 3"])[2];
  const dashName = d => ({ "7 4": "dashed", "2 3": "dotted", "9 3 2 3": "dash-dot", "3 3": "short dashes" })[d] || "solid";
  const K = E[RUNS[0][0]].steps.length;
  const ST = { k: K - 1 };
  const subs = [], kSubs = [];
  const redraw = () => subs.concat(kSubs).forEach(f => { try { f(); } catch (e) { console.error(e); } });
  const ser = (r, ys, o = {}) => ({ name: o.name || RUNS.find(x => x[0] === r)[1], color: o.color || rc(r), dash: o.dash !== undefined ? o.dash : rdash(r), hollow: o.hollow !== undefined ? o.hollow : famOf(r) === "img", r: o.r != null ? o.r : 2.6, dots: o.dots,
    points: E[r].steps.map((s, i) => ({ x: s, y: ys[i], label: `${o.lab || ""}step ${s}` })).filter(p => p.x > 0 && p.y != null) });
  el.innerHTML = `
  <div class="bench" style="margin-top:1.25rem"><div class="controls"><span><span class="lbl">Checkpoint</span><input id="em-k" type="range" min="0" max="${K - 1}" step="1" value="${K - 1}" style="width:min(320px,60vw)"></span><span class="nums" id="em-kl" style="margin:0"></span></div>
    <div class="verified">The slider drives the snapshot views below (eigenvalues, spectra, tree norms). Runs share checkpoint indices (30 log-spaced + step 0); SGD runs are 4× longer.</div></div>
  <div class="bench"><div class="ph">(a) Distance from balance during training: norm² trained / balanced <span class="pill tr">trained gauge</span><span class="pill mn">balanced gauge</span></div>
    <div class="legend" id="em-rleg"></div><div id="em-ratio"></div>
    <div class="controls" style="margin-top:0.6rem"><span><span class="lbl">Matched loss</span><span class="seg" id="em-mfam"></span></span></div>
    <div class="scroll"><table id="em-mtab"></table></div><div class="cap">${capT("cap-emratio")}</div></div>
  <div class="bench"><div class="controls"><span><span class="lbl">Model</span><span class="seg" id="em-cfam"></span></span></div>
    <div class="ph">(b) Charge conservation: ‖D(t) − D(0)‖ per bond <span class="pill tr">trained-gauge trajectory</span></div>
    <div class="legend" id="em-cleg"></div><div id="em-charge"></div>
    <div class="ph" style="margin-top:0.5rem">SGD drift budget: predicted Σ η(t)² E[D(g)] vs measured drift</div>
    <div class="scroll"><table id="em-btab"></table></div><div class="cap">${capT("cap-emcharge")}</div></div>
  <div class="bench"><div class="ph">(c) Staged emergence in the chain <span class="pill gf">gauge-free</span></div>
    <div class="two" id="em-hk"></div>
    <div class="legend" id="em-hkleg"></div>
    <div class="controls" style="margin-top:0.8rem"><span><span class="lbl">Per-target-byte loss</span><span class="seg" id="em-blr"></span></span></div>
    <div class="legend" id="em-blleg"></div><div id="em-bl"></div>
    <div class="controls" style="margin-top:0.8rem"><span><span class="lbl">Eigenvalues of M_x for byte</span><span class="seg" id="em-eb"></span></span><span class="nums" id="em-enum" style="margin:0"></span></div>
    <div class="three" id="em-eig"></div>
    <div class="cap">${capT("cap-emstaged")}</div></div>
  <div class="bench"><div class="controls"><span><span class="lbl">Model</span><span class="seg" id="em-tr"></span></span><span><span class="lbl">Core / leg</span><select id="em-tm"></select></span></div>
    <div class="ph">(d) Tucker spectra over training <span class="pill tr">trained gauge</span><span class="pill mn">balanced gauge</span></div>
    <div class="two"><div class="panel"><div class="ph">Effective rank vs step (trained gauge)</div><div id="em-er"></div></div>
      <div class="panel"><div class="ph">Spectrum at the slider checkpoint</div><div class="legend" id="em-spleg"></div><div id="em-sp"></div></div></div>
    <div class="two" style="margin-top:0.6rem"><div class="panel"><div class="ph">Per-class test accuracy, MNIST tree <span class="pill gf">gauge-free</span></div><div class="controls"><span class="seg" id="em-car"></span></div><div class="legend" id="em-caleg"></div><div id="em-ca"></div></div>
      <div class="panel"><div class="ph">Tree core norm² per level at the slider checkpoint <span class="pill tr">trained gauge</span></div><div class="legend" id="em-tnleg"></div><div id="em-tn"></div></div></div>
    <div class="cap">${capT("cap-emtucker")}</div></div>`;

  // ---------- slider
  const kLab = () => { $("em-kl").innerHTML = RUNS.map(([r, l]) => `<span>${l}: <b>step ${E[r].steps[ST.k]}</b></span>`).join(""); };
  $("em-k").addEventListener("input", () => { ST.k = +$("em-k").value; kLab(); kSubs.forEach(f => { try { f(); } catch (e) { console.error(e); } }); });
  kSubs.push(kLab);

  // ---------- (a) ratio + matched table
  subs.push(function ratio() {
    const S = RUNS.map(([r]) => ser(r, E[r].norm_ratio, { lab: `ratio at ` }));
    legend($("em-rleg"), S.map(s => [s.color, `${s.name} (${dashName(s.dash)})`]).concat([[css("--ink-3"), "filled dots = chain, hollow = MNIST tree", true]]));
    chart($("em-ratio"), { series: S, xlog: true, ylog: true, xlabel: "training step (log)", ylabel: "norm² trained / balanced", height: 300, yfmt: "~g" });
  });
  let mfam = "chain";
  function mtab() {
    const M = (E.matched || {})[mfam]; if (!M) return;
    const runs = (M.runs || []).filter(r => E[r]), lab = r => (RUNS.find(x => x[0] === r) || [r, r])[1];
    const xh = mfam === "chain" ? "Hankel rank" : "mean class acc";
    const xv = o => mfam === "chain" ? (o.hankel_rank != null ? o.hankel_rank : "–") : (o.class_acc ? fmt(d3.mean(o.class_acc), 3) : "–");
    $("em-mtab").innerHTML = `<tr><th rowspan="2">${esc(M.loss.replace("_", " "))} level</th>${runs.map(r => `<th colspan="3" style="text-align:center">${esc(lab(r))}</th>`).join("")}</tr>` +
      `<tr>${runs.map(() => `<th>step</th><th>norm² ratio</th><th>${xh}</th>`).join("")}</tr>` +
      M.rows.map(row => `<tr><td>${fmtG(row.level)}</td>${runs.map(r => { const o = (row.runs || {})[r];
        return o ? `<td>${o.step}</td><td><b>${fmt(o.norm_ratio, 2)}</b></td><td>${xv(o)}</td>` : "<td>–</td><td>–</td><td>–</td>"; }).join("")}</tr>`).join("");
  }
  subs.push(mtab);
  seg($("em-mfam"), [["chain", "Chain (val bits/byte)"], ["img", "MNIST tree (val loss)"]], mfam, v => { mfam = v; mtab(); });

  // ---------- (b) charge
  let cfam = "chain";
  function charge() {
    const rs = famRuns(cfam); if (!rs.length) return;
    const bonds = E[rs[0]].imbalance.bonds, bc = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s7", "--s8"];
    const S = [];
    rs.forEach(r => bonds.forEach((b, j) => S.push({ ...ser(r, E[r].imbalance.dq_fro.map(x => x[j] > 0 ? x[j] : null), { name: `${b}, ${vlab(r)}`, color: css(bc[j % 7]), lab: `${b} ${vlab(r)}, `, hollow: varOf(r) !== "adam" }) })));
    legend($("em-cleg"), bonds.map((b, j) => [css(bc[j % 7]), b]).concat(rs.map(r => [css("--ink-3"), `${vlab(r)}: ${dashName(rdash(r))}`])));
    chart($("em-charge"), { series: S, xlog: true, ylog: true, xlabel: "training step (log)", ylabel: "‖D(t) − D(0)‖_F", height: 320 });
    const ra = rs.find(r => varOf(r) === "adam"), rows = [];
    rs.filter(r => E[r].sgd_drift_budget).forEach(r => { const B = E[r].sgd_drift_budget, last = B.steps.length - 1, X = B.exact_check || {};
      bonds.forEach((b, j) => rows.push(`<tr><td>${b} · ${vlab(r)}</td><td>${fmtG(B.pred_fro[last][j])}</td><td>${fmtG(B.meas_fro[last][j])}</td><td><b>${fmt(B.meas_fro[last][j] / B.pred_fro[last][j], 3)}</b></td><td>${fmt(B.cos[last][j], 4)}</td><td>${ra ? fmtG(E[ra].imbalance.dq_fro[E[ra].steps.length - 1][j]) : "–"}</td><td>${fmtG((X.rel_err || [])[j])}${X.step != null ? ` (${X.n_steps} steps from ${X.step})` : ""}</td></tr>`)); });
    $("em-btab").innerHTML = rows.length ? `<tr><th>bond · run</th><th>predicted η² budget</th><th>measured drift</th><th>ratio</th><th>cos(pred, meas)</th><th>Adam drift</th><th>exact check: rel. err</th></tr>` + rows.join("") : "";
  }
  subs.push(charge);
  seg($("em-cfam"), [["chain", "Chain χ=64"], ["img", "MNIST tree χ=16"]], cfam, v => { cfam = v; charge(); });

  // ---------- (c) Hankel, byte loss, eigenvalues
  subs.push(function hankel() {
    const seq = d3.scaleSequential(d3.interpolateRgbBasis([css("--s2"), css("--s7"), css("--s1")])).domain([0, 15]);
    const mk = (r, host) => { if (!E[r]) return; const H = E[r].hankel.sv;
      chart(host, { series: d3.range(16).map(i => ({ name: `σ${i + 1}`, color: seq(i), width: 1.6, dots: false, points: E[r].steps.map((s, k) => ({ x: s, y: H[k][i], label: `σ${i + 1}, step ${s}` })).filter(p => p.x > 0 && p.y > 0) })),
        xlog: true, ylog: true, xlabel: "training step (log)", ylabel: "Hankel singular value", height: 280 }); };
    const host = $("em-hk"); host.innerHTML = "";
    famRuns("chain").filter(r => E[r].hankel).forEach(r => { const d = document.createElement("div"); d.className = "panel"; d.innerHTML = `<div class="ph">Hankel singular values, ${vlab(r)} (top 16)</div><div></div>`; host.appendChild(d); });
    famRuns("chain").filter(r => E[r].hankel).forEach((r, i) => mk(r, host.children[i].lastChild));
    $("em-hkleg").innerHTML = `<span><i class="sw" style="width:60px;height:8px;background:linear-gradient(90deg,${seq(0)},${seq(7)},${seq(15)})"></i>σ₁ → σ₁₆ (1000 frequent 8-byte prefixes × next byte, centred logits)</span>`;
  });
  const chainBL = famRuns("chain").filter(r => E[r].byte_loss);
  let blr = chainBL.find(r => varOf(r) === "sgd") || chainBL[0];
  function byteLoss() {
    const R = E[blr]; if (!R) return; const BL = R.byte_loss;
    const cls = b => bclsOf[b] || "other";
    const S = BL.bytes.map((b, j) => ({ name: `'${disp(b)}' (freq ${fmtG(BL.freq[j])})`, color: clsColB(cls(b)), width: 1.3, dots: false,
      points: R.steps.map((s, k) => ({ x: s, y: BL.bits[k][j], label: `step ${s}` })).filter(p => p.x > 0) }));
    legend($("em-blleg"), [...new Set(BL.bytes.map(cls))].map(c => [clsColB(c), c]).concat([[css("--ink-3"), "30 most frequent target bytes; hover for the byte"]]));
    chart($("em-bl"), { series: S, xlog: true, xlabel: "training step (log)", ylabel: "val bits when this byte is the target", height: 320, right: 30 });
  }
  subs.push(byteLoss);
  seg($("em-blr"), chainBL.map(r => [r, vlab(r)]), blr, v => { blr = v; byteLoss(); });
  let eb = 0;
  const eigRuns = famRuns("chain").filter(r => E[r].eig);
  function eigs() {
    if (!eigRuns.length) return; const k = ST.k, nm = disp(E[eigRuns[0]].eig.bytes[eb]);
    const R = Math.max(1, ...eigRuns.map(r => d3.max(E[r].eig.radius.map(x => x[eb]))));
    const host = $("em-eig"); host.innerHTML = "";
    eigRuns.forEach(r => { const d = document.createElement("div"); d.className = "panel"; d.innerHTML = `<div class="ph">${vlab(r)}, step ${E[r].steps[k]}</div><div style="max-width:400px"></div>`; host.appendChild(d);
      cloud(d.lastChild, [{ name: `M_x for '${nm}', ${vlab(r)}, step ${E[r].steps[k]}`, re: E[r].eig.re[k][eb], im: E[r].eig.im[k][eb], color: rc(r) }], R); });
    $("em-enum").innerHTML = `<span>ρ ${eigRuns.map(r => `${vlab(r)} <b>${fmt(E[r].eig.radius[k][eb], 3)}</b>`).join(" · ")} (axes in raw λ, circle = |λ| = 1)</span>`;
  }
  kSubs.push(eigs);
  if (eigRuns.length) seg($("em-eb"), E[eigRuns[0]].eig.bytes.map((b, i) => [i, disp(b)]), eb, v => { eb = v; eigs(); });

  // ---------- (d) Tucker spectra over training, class accuracy, tree norms
  let tr = (RUNS.find(r => r[0] === "chain_sgd") || RUNS[0])[0], tm = null;
  const modes = r => Object.entries(E[r].tucker_trained).flatMap(([c, o]) => Object.keys(o).map(m => `${c}.${m}`));
  function setModes() { const ms = modes(tr); if (!ms.includes(tm)) tm = ms[0]; $("em-tm").innerHTML = ms.map(m => `<option value="${m}">${m}</option>`).join(""); $("em-tm").value = tm; }
  $("em-tm").onchange = () => { tm = $("em-tm").value; tuck(); tuckK(); };
  function tuck() {
    const [c, m] = tm.split("."), ER = ((E[tr].eff_rank_trained || {})[c] || {})[m];
    chart($("em-er"), { series: ER ? [ser(tr, ER, { lab: "eff. rank at " })] : [], xlog: true, xlabel: "training step (log)", ylabel: `eff. rank, ${tm}`, height: 260 });
  }
  function tuckK() {
    const [c, m] = tm.split("."), k = ST.k, T = E[tr].tucker_trained[c][m], TM = ((E[tr].tucker_min || {})[c] || {})[m], ms = (E[tr].tucker_min || {}).steps || [];
    let j = -1; ms.forEach((s, i) => { if (s <= E[tr].steps[k]) j = i; });
    const S = [{ name: `trained, step ${E[tr].steps[k]}`, color: gcol("trained"), r: 2.4, points: T[k].map((v, i) => ({ x: i + 1, y: v })) },
      { name: "trained, step 0", color: css("--ref"), dash: "5 4", dots: false, points: T[0].map((v, i) => ({ x: i + 1, y: v })) }];
    if (TM && j >= 0) S.push({ name: `balanced, step ${ms[j]}`, color: gcol("minnorm"), r: 2.4, points: TM[j].map((v, i) => ({ x: i + 1, y: v })) });
    legend($("em-spleg"), S.map(s => [s.color, s.name]));
    chart($("em-sp"), { series: S, ylog: true, xlabel: "index", ylabel: "singular value", height: 240, xfmt: "d" });
  }
  subs.push(setModes, tuck); kSubs.push(tuckK);
  seg($("em-tr"), RUNS, tr, v => { tr = v; setModes(); tuck(); tuckK(); });
  const imgCA = famRuns("img").filter(r => E[r].class_acc);
  let car = imgCA.find(r => varOf(r) === "sgd") || imgCA[0];
  const DC = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8", "--ink", "--ref"];
  function classAcc() {
    const R = E[car]; if (!R || !R.class_acc) return;
    const S = d3.range(10).map(c => ({ name: `digit ${c}`, color: css(DC[c]), width: 1.5, dots: false, points: R.steps.map((s, k) => ({ x: s, y: R.class_acc[k][c], label: `step ${s}` })).filter(p => p.x > 0) }));
    legend($("em-caleg"), S.map(s => [s.color, s.name.replace("digit ", "")]));
    chart($("em-ca"), { series: S, xlog: true, xlabel: "training step (log)", ylabel: "test accuracy of the class", height: 260, ydomain: [0, 1.02] });
  }
  subs.push(classAcc);
  seg($("em-car"), imgCA.map(r => [r, vlab(r)]), car, v => { car = v; classAcc(); });
  function treeNorms() {
    const k = ST.k, rs = famRuns("img").filter(r => E[r].tucker_trained);
    const prof = r => Object.keys(E[r].tucker_trained).filter(c => c.startsWith("stage")).sort().map((c, i) => ({ x: i + 1, y: d3.sum(E[r].tucker_trained[c].out[k], v => v * v), label: `${c}` }));
    const S = rs.map(r => ({ name: `${RUNS.find(x => x[0] === r)[1]}, step ${E[r].steps[k]}`, color: rc(r), dash: rdash(r), points: prof(r) }));
    const sb = S[rs.findIndex(r => varOf(r) === "sgd")] || S[0], p0 = sb ? sb.points[0] : null;
    if (p0) S.push({ name: "balanced profile: norm² halves per level (norm ÷ √2)", color: css("--ink-3"), dash: "4 4", dots: false, points: sb.points.map((p, i) => ({ x: p.x, y: p0.y / Math.pow(2, i) })) });
    legend($("em-tnleg"), S.map(s => [s.color, s.name]));
    chart($("em-tn"), { series: S, ylog: true, xlabel: "core level (1 = leaves' parents)", ylabel: "shared core norm²", height: 260, xfmt: "d", xtickvalues: d3.range(1, 7) });
  }
  kSubs.push(treeNorms);
  redraw();
  return redraw;
}

// ================================================================ MAIN BODY (v2): one claim per figure
// All text drawn ON the main charts lives here, so wording can change without touching code. {placeholders} are filled from data.
const ANNOT = {
  PILLS: { tr: "the tensors exactly as training left them", mn: "the same function rewritten with the smallest total squared weights",
    gf: "measured through the outputs; the same in any gauge", s0: "the network at initialisation, before any training" },
  FEATS: { legend: "bold = beats the last-three-bytes baseline" },
  LADDER: {
    // row labels for MNIST log-loss tree, patch 36, trained gauge; key = h<height>d<direction>
    rows: { h2d0: "diagonal strokes", h2d1: "strokes leaning left vs right", h3d0: "horizontal bar vs right-hand arc",
      h3d3: "vertical stem vs stroke end", h4d0: "bottom bar of a 2 vs vertical stem", h4d2: "bowl of a 3/5 vs stem of a 7/9/4",
      h5d0: "9 vs 3/5/8", h5d1: "2/7 vs 3" },
    hiHead: "8 test images with the highest score", loHead: "8 with the lowest", purHead: "class purity",
    purFoot: "dashed: 50 random images ({r})", minnormNote: "Balanced gauge: individual crops are not stored, so each half shows the mean receptive field of the 50 highest / lowest images.",
  },
  SPANS: [
    { gauge: "minnorm", node: 28, dir: 0, side: "top", title: "ends in “d␣”" },
    { gauge: "minnorm", node: 29, dir: 1, side: "top", title: "ends in “.”" },
  ],
  LAG: { untrained: "untrained: the window's first bytes\nstay most decodable", below: "trained falls below the\nuntrained chain here", nothing: "≈ 0 bits recovered", mi: "how much this byte tells you\nabout the next one",
    names: { chi64: "trained χ=64", chi128: "trained χ=128", step0: "untrained (copy init) χ=64", mi: "data, not the model: what byte j back tells about the next byte", H: "byte entropy", minnorm: "χ=64, balanced states" } },
  RESET: { letter: "×{f} per letter", space: "×{f} per space", newline: "×{f} per newline", all: "all windows",
    note: "Each line starts at the first lag at which that kind of boundary can have been crossed since the changed letter." },
  CARDS: {
    ids: ["trained/state PCA/0", "trained/state PCA/1", "trained/state PCA/2"],
    titles: { "trained/state PCA/0": "just read a space vs end of a word", "trained/state PCA/1": "word-initial consonant → vowel next",
      "trained/state PCA/2": "sentence boundary → capital next" },
    band: "range for 20 random directions ({lo}–{hi} bits)", cost: "freezing it costs {b} bits/byte · {z} s.d. above a random direction", hint: "click to colour the live text ↓", selected: "colouring the live text ↓",
  },
  EMERGE: {
    titles: { a: "Loss <span>validation bits per byte</span>", b: "Memory <span>bits the state holds about an earlier byte (linear probe)</span>",
      c: "Forgetting at boundaries <span>per-step shrink of a one-letter change's effect (1 = nothing forgotten)</span>", d: "Word position <span>probe accuracy</span>" },
    lossHalf: "½ of the loss drop", guide: "space reset half-way", peak: "peaks at {v} bits, settles at {w}",
    reset: "space starts erasing memory: step {s},\n{p}% of the loss drop done", lessThan: "here a space erases less than a letter",
    lag1: "1 byte back", lag3: "3 bytes back", letter: "after a letter", space: "after a space", one: "1 = nothing forgotten",
    plateauNote: "Shrink factors are not drawn while the loss is still on its initial plateau (the state carries nothing yet).",
    clipNote: "Points outside 0.2–1.3 are clipped to the panel.",
  },
  MATCHED: { adam: "Adam: reset by {b} bits/byte", sgd: "SGD: reset only by {b} bits/byte", none: "no reset (factor 1)",
    xlabel: "validation bits/byte (lower = later in training) →", xlabelShort: "val bits/byte (lower = later) →", ylabel: "shrink factor after a space" },
  STAGES: { order: "modes switch on in order", pred: "η² prediction" },
  TRUNC: { one: "one core at a time:\nrank 16 is enough", allMn: "all cores at once, balanced: {v}", allTr: "all cores at once, trained: {v}", chance: "chance (10%)",
    full: "full model", allcores: "all non-root cores at rank 16", legendLine: "one core truncated, height {h}", legendNote: "height 1 = just above the leaves" },
};

const IC = DATA.interp_chain || {}, IT = DATA.interp_trees || {}, IE = DATA.interp_emergence || {}, EM = DATA.emergence || {};
const tpl = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => o[k] != null ? o[k] : m);
const NARROW = 460;

// gauge pills: hover / tap for a one-line definition
document.addEventListener("pointerover", ev => { const p = ev.target.closest && ev.target.closest(".pill"); if (!p) return;
  const k = ["tr", "mn", "gf", "s0"].find(c => p.classList.contains(c)); if (!k || !ANNOT.PILLS[k]) return;
  showTip(ev, `<div class="v">${esc(p.textContent)}</div><div>${esc(ANNOT.PILLS[k])}</div>`);
  const out = () => { hideTip(); p.removeEventListener("pointerleave", out); }; p.addEventListener("pointerleave", out); });
document.addEventListener("click", ev => { const p = ev.target.closest && ev.target.closest(".pill"); if (!p) return;
  const k = ["tr", "mn", "gf", "s0"].find(c => p.classList.contains(c)); if (k && ANNOT.PILLS[k]) { showTip(ev, `<div class="v">${esc(p.textContent)}</div><div>${esc(ANNOT.PILLS[k])}</div>`); setTimeout(hideTip, 3500); } });
// "Look for:" lead-ins and gauge pills in the intro key
document.querySelectorAll(".look").forEach(el => { el.innerHTML = el.innerHTML.replace(/^(\s*(?:<p>)?\s*)Look for:?\s*/i, '$1<span class="lf">Look for</span>'); });
document.querySelectorAll(".gauge-key b").forEach(b => { const t = b.textContent.trim(), g = { trained: "trained", "trained gauge": "trained", balanced: "minnorm", "balanced gauge": "minnorm", "min-norm": "minnorm", "gauge-free": "gaugefree" }[t];
  if (g) b.outerHTML = pill(g); });

// On-chart annotations. items: {x, y} = the mark (data coords) or {px, py}; {tx, ty} = text position (data) or {dx, dy} offset (px);
// anchor; text ("\n" = new line). Below NARROW px the text moves into a numbered key under the chart.
function annotate(r, host, items) {
  const narrow = r.W < NARROW, key = [];
  const g = r.svg.append("g").attr("class", "annots");
  items.filter(Boolean).forEach((a, i) => {
    const px = a.px != null ? a.px : r.x(a.x), py = a.py != null ? a.py : r.y(a.y);
    if (!isFinite(px) || !isFinite(py)) return;
    if (narrow) {
      const n = key.length + 1, ox = a.kdx || 0, oy = a.kdy != null ? a.kdy : -14;
      if (ox || oy) g.append("line").attr("x1", px).attr("y1", py).attr("x2", px + ox).attr("y2", py + oy).attr("stroke", css("--ink")).attr("stroke-width", 1);
      g.append("circle").attr("cx", px + ox).attr("cy", py + oy).attr("r", 8).attr("fill", css("--ink"));
      g.append("text").attr("x", px + ox).attr("y", py + oy + 3.5).attr("text-anchor", "middle").attr("font-size", 10).attr("font-weight", 600).attr("fill", css("--surface")).attr("font-family", css("--font-mono")).text(n);
      key.push(a.text.replace(/\n/g, " "));
      return;
    }
    let tx = a.tx != null ? r.x(a.tx) : px + (a.dx || 0), ty = a.ty != null ? r.y(a.ty) : py + (a.dy != null ? a.dy : -26);
    const lines = a.text.split("\n"), wmax = d3.max(lines, l => l.length) * 6.4, anc = a.anchor || "middle";
    const left = anc === "start" ? tx : anc === "end" ? tx - wmax : tx - wmax / 2;
    if (left < r.m.l + 2) tx += r.m.l + 2 - left; if (left + wmax > r.W - 4) tx -= left + wmax - (r.W - 4);
    if (a.leader !== false && Math.hypot(tx - px, ty - py) > 8) {
      const ly = ty + (ty > py ? -12 : (lines.length - 1) * 14 + 4);
      g.append("line").attr("x1", px).attr("y1", py).attr("x2", tx).attr("y2", ly).attr("stroke", css("--ink-2")).attr("stroke-width", 1);
    }
    if (a.dot !== false) g.append("circle").attr("cx", px).attr("cy", py).attr("r", 3).attr("fill", css("--ink"));
    const t = g.append("text").attr("class", "ann").attr("text-anchor", anc).attr("x", tx).attr("y", ty);
    lines.forEach((l, j) => t.append("tspan").attr("x", tx).attr("dy", j ? 14 : 0).text(l));
  });
  let ol = host.nextElementSibling;
  if (!ol || !ol.classList.contains("akey")) { ol = document.createElement("ol"); ol.className = "akey"; host.after(ol); }
  ol.innerHTML = key.map((t, i) => `<li><span class="n">${i + 1}</span><span>${esc(t)}</span></li>`).join("");
  ol.hidden = !key.length;
}
function vline(r, xv, o = {}) {
  const X = r.x(xv); if (!isFinite(X)) return;
  r.svg.append("line").attr("x1", X).attr("x2", X).attr("y1", r.m.t - (o.ext || 0)).attr("y2", r.H - r.m.b).attr("stroke", o.color || css("--ink-3"))
    .attr("stroke-width", o.width || 1.2).attr("stroke-dasharray", o.dash || null);
}
function dlabel(r, x, y, text, color, o = {}) {   // direct line label
  r.svg.append("text").attr("class", "dlab").attr("x", r.x(x) + (o.dx || 6)).attr("y", r.y(y) + (o.dy || 4)).attr("text-anchor", o.anchor || "start").attr("fill", color).text(text);
}

// ---------------------------------------------------------------- §1 LADDER
const FASHION_S = ["tee", "trous", "pull", "dress", "coat", "sandal", "shirt", "sneak", "bag", "boot"];
const RANDOM_PURITY = 0.17;  // class purity of 50 random test images (interp_trees notes)
(function ladder() {
  const F = IT.feats || {}; const host = $("ld-host"); if (!host || !Object.keys(F).length) return;
  const RUNS = [["img_mnist_sh_chi32_lr0.003_ce", "MNIST log-loss"], ["img_fashion_sh_chi32_lr0.003", "Fashion-MNIST"]].filter(r => F[r[0]]);
  const ST = { run: RUNS[0][0], pos: "36", g: "trained", all: false };
  const PICK = { 1: [0, 1], 2: [0, 1], 3: [0, 3], 4: [0, 2], 5: [0, 1] };
  const isDefault = () => ST.run === "img_mnist_sh_chi32_lr0.003_ce" && ST.pos === "36" && ST.g === "trained";
  const lab = c => ST.run.includes("fashion") ? FASHION_S[c] : String(c);
  const purity = (run, g) => d3.range(5).map(i => d3.mean(["27", "36"].flatMap(p => (F[run].positions[p][g][i].dirs).flatMap(d =>
    [d.class_hist_top, d.class_hist_bottom].map(hh => d3.max(hh) / d3.sum(hh))))));
  function crop(vals, h, w, H) {
    const c = document.createElement("canvas"); c.width = w; c.height = h; const ctx = c.getContext("2d"), im = ctx.createImageData(w, h);
    vals.forEach((v, i) => { im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = v; im.data[4 * i + 3] = 255; }); ctx.putImageData(im, 0, 0);
    c.style.width = Math.round(H * w / h) + "px"; c.style.height = Math.round(H) + "px"; return c;
  }
  const icon = box => { let s = `<svg class="ico" viewBox="0 0 34 34" width="30" height="30" aria-hidden="true"><rect x="0.5" y="0.5" width="33" height="33" rx="3" fill="${css("--sunk")}" stroke="${css("--rule")}"/>`;
    const [r0, r1, c0, c1] = box; s += `<rect x="${1 + c0}" y="${1 + r0}" width="${c1 - c0}" height="${r1 - r0}" fill="${css("--accent")}" opacity="0.85"/>`;
    for (let i = 1; i < 8; i++) s += `<line x1="${1 + 4 * i}" x2="${1 + 4 * i}" y1="1" y2="33" stroke="${css("--surface")}" stroke-width="0.4"/><line y1="${1 + 4 * i}" y2="${1 + 4 * i}" x1="1" x2="33" stroke="${css("--surface")}" stroke-width="0.4"/>`;
    return s + "</svg>"; };
  const draw = view(function () {
    const L = F[ST.run].positions[ST.pos][ST.g], W = host.clientWidth || 900, wide = W >= 760;
    $("ld-pill").innerHTML = pill(ST.g);
    const note = $("ld-note"); note.hidden = ST.g !== "minnorm"; note.textContent = ANNOT.LADDER.minnormNote;
    const pur = purity(ST.run, ST.g);
    const cropsW = wide ? W - 152 - 136 - 28 : W - 16;
    let html = wide ? `<div class="hd"></div><div class="hd mid"><span>${ANNOT.LADDER.hiHead} ←</span><span></span><span>→ ${ANNOT.LADDER.loHead}</span></div><div class="hd" style="padding-left:6px">${ANNOT.LADDER.purHead}</div>` : "";
    const rows = [];
    L.forEach((nd, hi) => {
      const [h, w] = nd.shape, a = w / h, dirs = ST.all ? d3.range(nd.dirs.length) : (isDefault() ? PICK[nd.height] : [0, 1]);
      let per = 8, H; const stack = wide && nd.height <= 2;   // small receptive fields: high / low on separate lines, larger crops
      if (stack) H = Math.min(nd.height === 1 ? 36 : 52, (cropsW - 7 * 3 - 22) / (8 * a));
      else if (wide) H = Math.min(44, ((cropsW - 13) / 2 - 7 * 3) / (8 * a));
      else { H = Math.min(44, (cropsW - 7 * 3) / (8 * a)); if (H < 22) { per = 4; H = Math.min(44, (cropsW - 3 * 3) / (4 * a)); } }
      dirs.forEach((r, j) => {
        const d = nd.dirs[r], key = `h${nd.height}d${r}`, an = isDefault() ? ANNOT.LADDER.rows[key] : null;
        rows.push({ nd, d, r, j, n: dirs.length, H, per, an, hi });
        html += `<div class="lab${j === 0 ? " grp" : ""}" data-row="${rows.length - 1}">${j === 0 ? icon(nd.box) + `<span class="h"><b>height ${nd.height}</b><br>${h}×${w} px</span>` : ""}</div>` +
          `<div class="crops${j === 0 ? " grp" : ""}" data-row="${rows.length - 1}"><div class="rdesc${an ? "" : " none"}">${an ? esc(an) : `direction ${r + 1}`}</div>` +
          `<div class="pair${stack ? " stack" : ""}"><div class="half top" data-l="highest"></div><div class="div"></div><div class="half bot" data-l="lowest"></div></div></div>` +
          (j === 0 && wide ? `<div class="pur grp" style="grid-row:span ${dirs.length}"><div><b>${fmt(pur[hi], 2)}</b></div><div class="bar"><i style="width:${100 * pur[hi]}%"></i><u style="left:${100 * RANDOM_PURITY}%"></u></div></div>` : "");
      });
    });
    if (wide) html += `<div></div><div></div><div class="foot">${tpl(ANNOT.LADDER.purFoot, { r: RANDOM_PURITY })}</div>`;
    host.innerHTML = `<div class="ladder">${html}</div>`;
    host.querySelectorAll(".crops").forEach(el => {
      const R = rows[+el.dataset.row], { nd, d, H, per } = R, [h, w] = nd.shape;
      const put = (half, imgs, labs) => imgs.slice(0, per).forEach((im, i) => { const f = document.createElement("figure"); f.appendChild(crop(im, h, w, H));
        const c = document.createElement("figcaption"); c.textContent = labs ? lab(labs[i]) : ""; f.appendChild(c); half.appendChild(f); });
      if (d.top) { put(el.querySelector(".top"), d.top, d.top_label); put(el.querySelector(".bot"), d.bottom, d.bottom_label); }
      else [["top", d.mean_top, "mean of top 50"], ["bot", d.mean_bottom, "mean of bottom 50"]].forEach(([k, im, t]) => { const f = document.createElement("figure"); f.className = "mean";
        f.appendChild(crop(im, h, w, Math.min(2 * H, 88))); const c = document.createElement("figcaption"); c.textContent = t; f.appendChild(c); el.querySelector("." + k).appendChild(f); });
    });
    host.querySelectorAll(".crops .rdesc").forEach(el => { const R = rows[+el.parentElement.dataset.row], d = R.d;
      const hist = hh => d3.range(10).map(c => [c, hh[c]]).filter(x => x[1] > 0).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([c, n]) => `${esc(lab(c))} ${n}`).join(" · ");
      el.onpointermove = ev => showTip(ev, `<div class="l">node ${R.nd.node}, height ${R.nd.height}, direction ${R.r + 1} (σ ${fmt(d.s, 2)}, ${(100 * d.var_frac).toFixed(1)}% of state variance)</div><div>top 50: ${hist(d.class_hist_top)}</div><div>bottom 50: ${hist(d.class_hist_bottom)}</div><div class="l">pixels rows ${R.nd.box[0]}–${R.nd.box[1]}, cols ${R.nd.box[2]}–${R.nd.box[3]}</div>`);
      el.onpointerleave = hideTip; });
    const pm = $("ld-purmini");
    if (!wide && pm) { const r = chart(pm, { series: [{ name: "class purity", color: css("--accent"), points: pur.map((v, i) => ({ x: i + 1, y: v, label: `height ${i + 1}` })) },
        { name: "random 50", color: css("--ink-3"), dash: "4 4", dots: false, points: [{ x: 1, y: RANDOM_PURITY }, { x: 5, y: RANDOM_PURITY }] }],
        xlabel: "height", ylabel: "class purity", height: 170, xfmt: "d", xtickvalues: [1, 2, 3, 4, 5], ydomain: [0, 1], xdomain: [0.7, 5.3], left: 44 });
      dlabel(r, 5, RANDOM_PURITY, "random", css("--ink-3"), { anchor: "end", dx: 0, dy: -6 }); }
    else if (pm) pm.innerHTML = "";
  });
  seg($("ld-run"), RUNS, ST.run, v => { ST.run = v; draw(); });
  seg($("ld-pos"), [["36", "36 (lower right of centre)"], ["27", "27 (upper left of centre)"]], ST.pos, v => { ST.pos = v; draw(); });
  seg($("ld-g"), GSEG, ST.g, v => { ST.g = v; draw(); });
  seg($("ld-n"), [[false, "2 per height"], [true, "All 4"]], ST.all, v => { ST.all = v; draw(); });
})();

// ---------------------------------------------------------------- §1 SPANS
(function spans() {
  const SP = IT.text_spans; if (!SP || !$("sp2-host")) return;
  const find = (g, node) => SP.nodes.find(n => n.gauge === g && n.node === node);
  const pct = v => (100 * v).toFixed(v < 0.1 ? 1 : 0) + "%";
  const q = s => `‘${esc(disp(s).replace(/ /g, "␣"))}’`;
  function col(c) {
    const n = find(c.gauge, c.node); if (!n) return "";
    const d = n.dirs[c.dir], s = c.side, list = d[s].slice(0, 10);
    const suf = d[`${s}_500_suffix2_mode`], sf = d[`${s}_500_suffix2_mode_frac`], lb = d[`${s}_500_last_byte_mode`], lf = d[`${s}_500_last_byte_mode_frac`];
    const useSuf = sf >= 0.8 * lf, k = useSuf ? 2 : 1, isSp = (lb === "␣" || lb === " ");
    const bf = d[`${s}_last_byte_mode_base_frac`], base = isSp ? `base rate ${pct(bf)} for a final space` : `base rate ${pct(bf)}`;
    const enr = `<b>${pct(useSuf ? sf : lf)}</b> of the top 500 end in ${q(useSuf ? suf : lb)}; ${base}`;
    const title = c.title || `ends in ${q(useSuf ? suf : lb)}`;
    const D = t => esc(disp(t).replace(/ /g, "␣").replace(/\n/g, "↵"));
    return `<div class="spcol"><div class="t">${title} ${pill(c.gauge)}</div><div class="sub">height-${n.height} node · bytes ${n.positions[0]}–${n.positions[n.positions.length - 1]} (15 = latest) · direction ${c.dir} · ${s === "top" ? "highest" : "lowest"} projection</div>` +
      `<div class="enr">${enr}</div><ol>${list.map(e => { const sp = e.span; return `<li><i>${D(e.before)}</i><span>${D(sp.slice(0, -k))}</span><b>${D(sp.slice(-k))}</b></li>`; }).join("")}</ol></div>`;
  }
  const drawMain = view(function () { $("sp2-host").innerHTML = ANNOT.SPANS.map(col).join(""); });
  const X = { gauge: "trained", node: 28, dir: 0, side: "top" };
  const nodes = [...new Set(SP.nodes.map(n => n.node))];
  const drawX = view(function () { $("sp2-x").innerHTML = col({ ...X, title: null }); });
  seg($("sp2-g"), GSEG, X.gauge, v => { X.gauge = v; drawX(); });
  seg($("sp2-node"), nodes.map(n => { const nn = SP.nodes.find(x => x.node === n); return [n, `h${nn.height} · bytes ${nn.positions[0]}–${nn.positions[nn.positions.length - 1]}`]; }), X.node, v => { X.node = v; drawX(); });
  seg($("sp2-dir"), d3.range(4).map(i => [i, String(i)]), X.dir, v => { X.dir = v; drawX(); });
  seg($("sp2-side"), [["top", "Highest"], ["bottom", "Lowest"]], X.side, v => { X.side = v; drawX(); });
})();

// ---------------------------------------------------------------- §2 LAG
(function lag() {
  const LG = IC.lag; if (!LG || !$("lag-plot")) return;
  let met = "info_bits", mn = false;
  const draw = view(function () {
    const N = ANNOT.LAG.names, J = LG.lags, P = arr => J.map((j, i) => ({ x: j, y: arr[i], label: `j = ${j}` }));
    const bits = met === "info_bits";
    const S = [
      bits && { name: N.H, color: css("--ink-3"), dash: "1 4", dots: false, width: 1.2, points: P(LG.entropy_bits), notip: true },
      { name: N.step0, color: css("--ink-2"), dash: "7 5", r: 2.5, width: 2.2, points: P(LG.chi64_step0[met]) },
      { name: N.chi128, color: css("--s1"), r: 2.5, width: 1.8, points: P(LG.chi128[met]) },
      mn && { name: N.minnorm, color: gcol("minnorm"), dash: "3 3", r: 2, width: 1.6, points: P(LG.chi64_minnorm[met]) },
      { name: N.chi64, color: css("--accent"), r: 3.4, width: 3.2, points: P(LG.chi64[met]) },
      bits && { name: N.mi, color: css("--hot"), dash: "2 3", r: 2.4, width: 2, points: P(LG.mi_next_byte_bits), hollow: true },
    ].filter(Boolean);
    legend($("lag-leg"), S.map(s => [s.color, s.name]));
    const r = chart($("lag-plot"), { series: S, xlabel: "lag j (bytes back from the one just read)", ylabel: bits ? "bits about that byte" : "probe top-1 accuracy",
      height: 340, xfmt: "d", xtickvalues: d3.range(0, 16, ($("lag-plot").clientWidth || 700) < NARROW ? 3 : 1), xdomain: [-0.4, 15.4], ydomain: bits ? [0, 4.7] : [0, 1.02], top: 16 });
    if (bits) dlabel(r, 15, LG.entropy_bits[15], N.H, css("--ink-3"), { anchor: "end", dx: 0, dy: -6 });
    if (!bits) { annotate(r, $("lag-plot"), []); return; }
    const T = LG.chi64.info_bits;
    annotate(r, $("lag-plot"), [
      { x: 3, y: T[3], tx: 4.2, ty: 2.25, anchor: "start", text: ANNOT.LAG.below },
      { x: 4, y: LG.mi_next_byte_bits[4], tx: 5.6, ty: 1.55, anchor: "start", text: ANNOT.LAG.mi, kdx: 10, kdy: 16 },
      { x: 14, y: LG.chi64_step0.info_bits[14], tx: 12.6, ty: 3.15, anchor: "middle", text: ANNOT.LAG.untrained },
    ]);
  });
  seg($("lag-m"), [["info_bits", "Bits"], ["acc", "Accuracy"]], met, v => { met = v; draw(); });
  seg($("lag-mn"), [[false, "Off"], [true, "On"]], mn, v => { mn = v; draw(); });
})();
(function feats() {
  const FT = IC.features, el = $("feats-tab"); if (!FT || !el) return;
  const NM = { in_quote: "inside quotation marks", pos_in_word: "position in word", first_word: "first word of a sentence", capitalised: "word is capitalised",
    newline_in_window: "a newline in the window", words_since_sentence_start: "words since sentence start" };
  const order = ["in_quote"].concat(FT.map(f => f.feature).filter(f => f !== "in_quote"));
  el.innerHTML = `<caption style="caption-side:top;text-align:left;font-family:var(--font-ui);font-size:12px;color:var(--ink-3);padding-bottom:0.3rem">Held-out linear-probe balanced accuracy: what the χ=64 state knows beyond the last three bytes</caption>` +
    `<tr><th>feature</th><th>state χ=64</th><th>state χ=128</th><th>last 3 bytes</th><th>untrained chain</th><th>chance</th></tr>` +
    (($("feats-leg") || {}).textContent = ANNOT.FEATS.legend, "") +
    order.map(k => { const f = FT.find(x => x.feature === k), up = f.chi64.bacc > f.ctrl_last3.bacc + 0.03;
      return `<tr class="${k === "in_quote" ? "head" : "dim"}"><td>${NM[k] || k}</td><td>${up ? `<span class="up">${fmt(f.chi64.bacc, 2)}</span>` : fmt(f.chi64.bacc, 2)}</td><td>${f.chi128.bacc > f.ctrl_last3.bacc + 0.03 ? `<span class="up">${fmt(f.chi128.bacc, 2)}</span>` : fmt(f.chi128.bacc, 2)}</td><td>${fmt(f.ctrl_last3.bacc, 2)}</td><td>${fmt(f.chi64_step0.bacc, 2)}</td><td>${fmt(f.bacc_majority, 2)}</td></tr>`; }).join("");
})();

// ---------------------------------------------------------------- §2 RESET
(function reset() {
  const MEM = CB.memory; if (!MEM || !$("rs-plot")) return;
  let run = MAIN, cats = "main", met = "ratio_geo";
  const draw = view(function () {
    const R = MEM[run], lags = R.lags, C = cats === "main" ? ["letter", "space", "newline"] : MEM.categories;
    const pts = (o, nn) => lags.map((l, i) => ({ x: l, y: o[met] ? o[met][i] : null, n: nn[i], label: `n = ${nn[i]} pairs` })).filter(p => p.y != null && p.n >= 30 && (met !== "ratio_geo" || p.y > 0));
    const S = C.map(c => ({ name: c === "letter" ? "only letters since the change" : `crossed a ${c}`, cat: c, color: clsColB(c), r: 3, width: 2.2, points: R.by_cat[c] ? pts(R.by_cat[c], R.by_cat[c].n) : [] }))
      .concat([{ name: ANNOT.RESET.all, color: css("--ink"), width: 1.6, dash: "5 3", r: 2, points: pts(R.overall, R.overall.n) }]);
    legend($("rs-leg"), S.map(s => [s.color, s.name]));
    const lab = { ratio_geo: "remaining prediction difference (L2 ratio)", js: "JS divergence (bits)" }[met];
    const wide = ($("rs-plot").clientWidth || 700) >= NARROW;
    const r = chart($("rs-plot"), { series: S, ylog: true, ytickvalues: [0.1, 0.2, 0.5, 1], xlabel: "lag: bytes since the changed letter", ylabel: lab, height: 330, xfmt: "d", right: wide ? 120 : 16, xdomain: [-0.3, 15.3] });
    if ($("rs-note")) $("rs-note").textContent = ANNOT.RESET.note;
    if (met !== "ratio_geo" || cats !== "main") { annotate(r, $("rs-plot"), []); return; }
    const SF = R.step_factor_by_class;
    annotate(r, $("rs-plot"), ["letter", "space", "newline"].map(c => { const s = S.find(x => x.cat === c), q = s && s.points[s.points.length - 1];
      return q && { x: q.x, y: q.y, dx: 10, dy: 4, anchor: "start", leader: false, dot: false, text: tpl(ANNOT.RESET[c], { f: fmt(SF[c].factor_l2, 2) }), kdx: 8, kdy: 0 }; }));
  });
  seg($("rs-run"), BRUNS, run, v => { run = v; draw(); });
  seg($("rs-cat"), [["main", "Letter / space / newline"], ["all", "All types"]], cats, v => { cats = v; draw(); });
  seg($("rs-met"), [["ratio_geo", "L2 ratio"], ["js", "JS bits"]], met, v => { met = v; draw(); });
})();

// ---------------------------------------------------------------- §2 CARDS + live text
const LV2 = { kind: "pca", g: "trained", mode: null, k: 0, label: "", listeners: [] };
function liveDir() {
  if (LV2.kind === "pca") { const d = (LIVE.state_pca || [])[LV2.k]; return d && { ...d, gauge: "trained" }; }
  const d = (((LIVE.dirs || {})[LV2.g] || {})[LV2.mode] || [])[LV2.k]; return d && { ...d, gauge: LV2.g };
}
function setLive2(kind, g, mode, k, label) { Object.assign(LV2, { kind, g, mode, k, label }); LV2.listeners.forEach(f => f()); }
LV.listeners.push(() => setLive2("tucker", LV.gauge, LV.mode, LV.k, `${LV.gauge === "trained" ? "trained" : "balanced"} ${MODE_LAB[LV.mode]} Tucker #${LV.k}`));
(function cards2() {
  const DIRS = IC.directions || [], host = $("cd-host"); if (!host || !DIRS.length) return;
  const NULL = g => ((MM.controls || {})[g] || { random: [] }).random.map(x => x.fluct_all_t8).filter(isFinite);
  const XMAX = Math.max(1.7, d3.max(DIRS, d => d.fluct_delete_bits) * 1.08);
  const parse = d => { const m = d.basis === "state PCA" ? null : d.basis.startsWith("in") ? "in" : "out"; return { kind: m ? "tucker" : "pca", g: d.gauge, mode: m, k: d.k }; };
  const isSel = d => { const p = parse(d); return p.kind === LV2.kind && p.k === LV2.k && (p.kind === "pca" || (p.g === LV2.g && p.mode === LV2.mode)); };
  const ctx = e => { const s = String(e.ctx), head = s.slice(-19, -1), last = s.slice(-1);
    return `<div class="ctx2"><i>…</i>${esc(head.replace(/\n/g, "↵"))}<b>${esc(disp(last === "↵" ? "\n" : last))}</b><i> → </i><em>${esc(disp(e.next === " " ? " " : e.next))}</em></div>`; };
  function delbar(d) {
    const W = 300, H = 44, nv = NULL(d.gauge).sort(d3.ascending), x = v => 6 + (W - 12) * v / XMAX;
    const lo = nv[0], hi = nv[nv.length - 1], med = d3.median(nv);
    return `<div class="delbar"><svg viewBox="0 0 ${W} ${H}" aria-label="deletion cost ${fmt(d.fluct_delete_bits, 2)} bits">` +
      `<rect x="${x(lo)}" y="6" width="${Math.max(2, x(hi) - x(lo))}" height="16" fill="${css("--ink-3")}" opacity="0.35" rx="2"/><line x1="${x(med)}" x2="${x(med)}" y1="4" y2="24" stroke="${css("--ink-2")}" stroke-width="1.2"/>` +
      `<rect x="${x(0)}" y="10" width="${Math.max(1, x(d.fluct_delete_bits) - x(0))}" height="8" fill="${gcol(d.gauge)}" rx="2"/>` +
      `<text x="${x(lo)}" y="38" font-size="10.5" fill="${css("--ink-2")}">${tpl(ANNOT.CARDS.band, { lo: fmt(lo, 2), hi: fmt(hi, 2) })}</text></svg></div>`;
  }
  const card = (d, rank) => `<button class="dcard" data-id="${esc(d.id)}" aria-pressed="${isSel(d)}">
    <div class="rk"><span>${d.basis === "state PCA" ? `principal direction ${d.k + 1}` : `${esc(d.basis)} direction ${d.k + 1}`}${d.gauge === "minnorm" ? " · balanced gauge" : ""}</span><span>${d.state_var_frac != null ? (100 * d.state_var_frac).toFixed(1) + "% of variance" : ""}</span></div>
    <div class="t2">${esc(ANNOT.CARDS.titles[d.id] || d.label)}</div>
    <div class="sub">highest projection: last byte read → next byte</div>${d.top.slice(0, 6).map(ctx).join("")}
    <div class="sub">lowest projection</div>${d.bottom.slice(0, 6).map(ctx).join("")}
    <div class="toks">raises <span class="p">${d.raises.map(t => esc(disp(t[0]))).join(" ")}</span> · lowers <span class="m">${d.lowers.map(t => esc(disp(t[0]))).join(" ")}</span></div>
    <div class="cost">${tpl(ANNOT.CARDS.cost, { b: `<b>${fmt(d.fluct_delete_bits, 2)}</b>`, z: fmt(d.z, 0) })}</div>${delbar(d)}
    <div class="sel-hint">${isSel(d) ? ANNOT.CARDS.selected : ANNOT.CARDS.hint}</div></button>`;
  const rank = d => DIRS.indexOf(d) + 1;  // order of interp_chain.json directions = ranked by deletion z, duplicates removed
  const main = ANNOT.CARDS.ids.map(id => DIRS.find(d => d.id === id)).filter(Boolean), more = DIRS.filter(d => !ANNOT.CARDS.ids.includes(d.id));
  const draw = view(function () {
    host.innerHTML = main.map(d => card(d, rank(d))).join("");
    if ($("cd-more")) $("cd-more").innerHTML = more.map(d => card(d, rank(d))).join("");
    document.querySelectorAll("#cd-host .dcard, #cd-more .dcard").forEach(b => { b.onclick = () => { const d = DIRS.find(x => x.id === b.dataset.id), p = parse(d);
      setLive2(p.kind, p.g, p.mode, p.k, ANNOT.CARDS.titles[d.id] || d.label); }; });
  });
  LV2.listeners.push(draw);
  LV2.label = ANNOT.CARDS.titles[main[0].id] || main[0].label;
})();
(function live2() {
  const out = $("lv2-out"); if (!out) return;
  let tmr = null;
  function run() {
    if (!MODEL || !LIVE.state_pca) { out.textContent = "(model weights or direction vectors missing)"; return; }
    const txt = $("lv2-text").value, bytes = Array.from(new TextEncoder().encode(txt)).slice(-96), ids = TTN.encodeText(MODEL, txt).slice(-96);
    if (!ids.length) { out.innerHTML = ""; TRACE = null; atlasHooks.forEach(f => f()); return; }
    TRACE = { ...TTN.traceMPS(MODEL, TTN.leafStatesText(MODEL, ids)), bytes, ids };
    atlasHooks.forEach(f => f());
    colour();
    $("lv2-note").textContent = `The chain reads the last ${ids.length} bytes from its start state (it was trained on 16-byte windows); the first 8 bytes are faded because states that close to the start are atypical.`;
  }
  function colour() {
    if (!TRACE) return; const d = liveDir(); if (!d) return;
    $("lv2-name").innerHTML = `— ${esc(LV2.label)} ${pill(d.gauge)}`;
    const proj = CORE.project(TRACE.states, d.w, d.gauge, LIVE.S), mu = d.act_mean, sc = Math.max(d.q99 - mu, mu - d.q01, 1e-6);
    const lo = d3.interpolateRgb(css("--surface"), css("--s1")), hi = d3.interpolateRgb(css("--surface"), css("--s2"));
    const colOf = v => { const t = Math.max(-1, Math.min(1, (v - mu) / sc)); return t >= 0 ? hi(t) : lo(-t); };
    const V = MODEL.meta.d_out, voc = i => i === 0 ? "¶" : i === 1 ? "unk" : disp(String.fromCharCode(MODEL.meta.bytes[i - 2]));
    out.innerHTML = TRACE.bytes.map((b, i) => { const ch = b === 10 ? "↵\n" : b < 32 || b >= 128 ? "·" : String.fromCharCode(b);
      return `<span data-i="${i}" class="${i < 8 ? "early" : ""}" style="background:${colOf(proj[i])}">${esc(ch)}</span>`; }).join("");
    out.querySelectorAll("span").forEach(s => { const i = +s.dataset.i;
      s.onpointermove = ev => { const z = TRACE.logits[i], mx = Math.max(...z), e = Array.from(z, v => Math.exp(v - mx)), su = e.reduce((a, b) => a + b, 0);
        const top = d3.range(V).sort((a, b) => e[b] - e[a]).slice(0, 3).map(j => `${esc(voc(j))} ${(100 * e[j] / su).toFixed(0)}%`).join(" · ");
        showTip(ev, `<div class="l">state after byte ${i + 1}</div><div class="v">projection ${fmt(proj[i], 3)} (typical ${fmt(mu, 2)})</div><div class="l">next byte: ${top}</div>`); };
      s.onpointerleave = hideTip; });
    $("lv2-scale").innerHTML = `<span><i class="ramp" style="background:linear-gradient(90deg,${css("--s1")},${css("--surface")},${css("--s2")})"></i> blue = like the lowest contexts · orange = like the highest</span>`;
  }
  LV2.listeners.push(colour); VIEWS.push(colour);
  $("lv2-text").addEventListener("input", () => { clearTimeout(tmr); tmr = setTimeout(run, 120); });
  run();
})();

// ---------------------------------------------------------------- §3 EMERGE
const EM_RUNS = [["chain_adam", "Adam, copy init"], ["chain_sgd", "SGD, small init"], ["chain_adam_bal", "Adam, small init"], ["chain_sgd_copy", "SGD, copy init"]].filter(r => IE[r[0]]);
(function emerge() {
  if (!EM_RUNS.length || !$("em2-a")) return;
  const TOG = [["chain_adam_bal", "Adam, small init"], ["chain_adam", "Adam, copy init"], ["chain_sgd", "SGD, small init"], ["chain_sgd_copy", "SGD, copy init"]].filter(r => IE[r[0]]);
  let run = IE.chain_sgd ? "chain_sgd" : TOG[0][0], extra = false;
  const A = ANNOT.EMERGE;
  // log-interpolate a per-checkpoint trace at step s
  const at = (st, ys, s) => { const i = st.findIndex(x => x >= s); if (i < 1) return ys[Math.max(0, i)];
    const t = (Math.log(s) - Math.log(st[i - 1])) / (Math.log(st[i]) - Math.log(st[i - 1])); return ys[i - 1] + t * (ys[i] - ys[i - 1]); };
  const draw = view(function () {
    const R = IE[run], st = R.steps, T = R.traces, lp = R.features.loss_progress_t8;
    const lh = R.onsets.loss_progress_t8.rel, rs = R.onsets.reset_space.rel;
    const xd = [st[1] * 0.9, st[st.length - 1] * 1.1], wide = ($("em2-a").clientWidth || 700) >= NARROW;
    const base = { xlog: true, xdomain: xd, height: 140, top: 14, bottom: 22, left: 58, right: wide ? 96 : 16, xlabel: "" };
    const P = (ys, keep = () => true) => st.map((s, i) => ({ x: s, y: ys[i], i })).filter(p => p.x > 0 && p.y != null && keep(p));
    const guide = r => { vline(r, rs, { color: css("--s2"), width: 1.4 }); };
    ["a", "b", "c", "d"].forEach(k => { $("em2-t" + k).innerHTML = A.titles[k]; });
    // (a) loss
    const ra = chart($("em2-a"), { ...base, series: [{ name: "val bits/byte", color: css("--ink"), width: 2.2, dots: false, points: P(T.bpb_t8).map(p => ({ ...p, label: `step ${p.x}` })) }],
      ylabel: "bits/byte", yticks: 3 });
    vline(ra, lh, { dash: "4 3" }); guide(ra);
    { const gx = ra.x(rs), endA = gx > ra.W - ra.m.r - 140; ra.svg.append("text").attr("class", "ann sub").attr("x", gx + (endA ? -4 : 4)).attr("y", ra.m.t + 9).attr("text-anchor", endA ? "end" : "start").attr("fill", css("--s2")).text(A.guide); }
    annotate(ra, $("em2-a"), [{ px: ra.x(lh), py: ra.y(at(st, T.bpb_t8, lh)), dx: 8, dy: -10, anchor: "start", text: A.lossHalf }]);
    // (b) memory
    const l1 = P(T.lag_info.map(v => v[1])), l3 = P(T.lag_info.map(v => v[3]));
    const rb = chart($("em2-b"), { ...base, series: [{ name: A.lag3, color: css("--s7"), width: 1.3, dash: "4 3", dots: false, points: l3 },
      { name: A.lag1, color: css("--s7"), width: 2.6, dots: false, points: l1 }], ylabel: "bits", yticks: 3, ydomain: [0, Math.max(4.4, d3.max(l1, p => p.y) * 1.08)] });
    guide(rb);
    if (wide) { dlabel(rb, l1[l1.length - 1].x, l1[l1.length - 1].y, A.lag1, css("--s7")); dlabel(rb, l3[l3.length - 1].x, l3[l3.length - 1].y, A.lag3, css("--s7")); }
    const pk = l1.reduce((a, b) => b.y > a.y ? b : a), fin = l1[l1.length - 1];
    annotate(rb, $("em2-b"), [pk.y > fin.y + 0.1 && { x: pk.x, y: pk.y, dx: 12, dy: -6, anchor: "start", text: tpl(A.peak, { v: fmt(pk.y, 1), w: fmt(fin.y, 1) }) }].concat(wide ? [] : [
      { x: fin.x, y: fin.y, kdx: 0, kdy: -12, text: `solid: ${A.lag1}; dashed: ${A.lag3}` }]));
    // (c) forgetting at boundaries
    const keep = p => lp[p.i] >= 0.1, clip = v => Math.max(0.2, Math.min(1.3, v));
    let clipped = false;
    const cl = ys => P(ys, keep).map(p => { if (p.y < 0.2 || p.y > 1.3) clipped = true; return { ...p, y: clip(p.y), label: `factor ${fmt(p.y, 2)}` }; });
    const fl = cl(T.step_factor.letter), fs = cl(T.step_factor.space);
    const rc = chart($("em2-c"), { ...base, series: [{ name: A.letter, color: clsColB("letter"), width: 2, dots: false, points: fl }, { name: A.space, color: clsColB("space"), width: 2.6, dots: false, points: fs }],
      ylabel: "shrink factor", ydomain: [0.2, 1.32], yticks: 3, bottom: 36, xlabel: "training step (log)" });
    rc.svg.insert("line", "g[clip-path]").attr("x1", rc.m.l).attr("x2", rc.W - rc.m.r).attr("y1", rc.y(1)).attr("y2", rc.y(1)).attr("stroke", css("--ink-3")).attr("stroke-dasharray", "2 3");
    guide(rc);
    if (wide) { dlabel(rc, fl[fl.length - 1].x, fl[fl.length - 1].y, A.letter, clsColB("letter"), { dy: -4 }); dlabel(rc, fs[fs.length - 1].x, fs[fs.length - 1].y, A.space, clsColB("space"), { dy: 10 }); }
    // longest run of checkpoints where the space factor is clearly above the letter factor
    let best = [], cur = [];
    fs.forEach(p => { const q = fl.find(x => x.i === p.i); if (q && p.y > q.y + 0.04) cur.push(p); else { if (cur.length > best.length) best = cur; cur = []; } });
    if (cur.length > best.length) best = cur;
    const mid = best.length >= 2 ? best[Math.floor((best.length - 1) / 2)] : null;
    const pdone = Math.round(100 * Math.max(0, Math.min(1, at(st, lp, rs))));
    annotate(rc, $("em2-c"), [
      { px: rc.x(rs), py: rc.y(clip(at(st, T.step_factor.space, rs))), dx: rc.x(rs) > rc.W * 0.6 ? -10 : 10, dy: rc.x(rs) > rc.W * 0.6 ? rc.y(0.43) - rc.y(clip(at(st, T.step_factor.space, rs))) : -(rc.y(clip(at(st, T.step_factor.space, rs))) - rc.y(1.27)), anchor: rc.x(rs) > rc.W * 0.6 ? "end" : "start", text: tpl(A.reset, { s: d3.format(",.3r")(Math.trunc(rs)), p: pdone }) },
      mid && { x: mid.x, y: mid.y, dx: -14, ty: 1.255, anchor: "end", text: A.lessThan },
      !wide && { x: fs[fs.length - 1].x, y: fs[fs.length - 1].y, kdx: 0, kdy: 12, text: `blue: ${A.letter}; green: ${A.space}; dotted: ${A.one}` },
    ]);
    // (d) optional word position
    $("em2-dwrap").hidden = !extra;
    if (extra) { const rd = chart($("em2-d"), { ...base, series: [{ name: "word position", color: css("--s5"), width: 2, dots: false, points: P(T.wordpos_acc) },
        { name: "majority class", color: css("--ink-3"), dash: "2 3", dots: false, notip: true, points: P(T.wordpos_base_acc) }], ylabel: "accuracy", ydomain: [0, 1], yticks: 3 }); guide(rd); }
    const skipped = lp.some((v, i) => i > 0 && v < 0.1);
    $("em2-note").textContent = [skipped ? A.plateauNote : "", clipped ? A.clipNote : ""].filter(Boolean).join(" ");
  });
  seg($("em2-run"), TOG, run, v => { run = v; draw(); });
  seg($("em2-extra"), [[false, "Off"], [true, "On"]], extra, v => { extra = v; draw(); });
})();

// ---------------------------------------------------------------- §3 MATCHED
(function matched() {
  if (!EM_RUNS.length || !$("mt-plot")) return;
  const STY = { chain_adam: ["--s2", null, 2.8], chain_adam_bal: ["--s4", null, 1.8], chain_sgd: ["--s1", "7 4", 2.8], chain_sgd_copy: ["--s7", "7 4", 1.8] };
  const draw = view(function () {
    const onsetPt = R => { const st = R.steps, s = R.onsets.reset_space.rel, i = st.findIndex(x => x >= s); if (i < 1) return null;
      const t = (Math.log(s) - Math.log(st[i - 1])) / (Math.log(st[i]) - Math.log(st[i - 1])), T = R.traces;
      return { x: T.bpb_t8[i - 1] + t * (T.bpb_t8[i] - T.bpb_t8[i - 1]), y: T.step_factor.space[i - 1] + t * (T.step_factor.space[i] - T.step_factor.space[i - 1]) }; };
    const S = EM_RUNS.map(([r, l]) => { const T = IE[r].traces, [c, dash, w] = STY[r] || ["--ink-3", null, 2];
      return { name: l, run: r, color: css(c), dash, width: w, r: 0, dots: false, nosort: true,
        points: IE[r].steps.map((s, i) => ({ x: T.bpb_t8[i], y: T.step_factor.space[i], label: `step ${s}` })).filter((p, i) => i > 0) }; });
    const ons = S.map(s => ({ ...s, points: [onsetPt(IE[s.run])].filter(Boolean).map(p => ({ ...p, label: "reset half-way" })), line: false, dots: true, r: 5.5, hollow: true, width: 2, name: s.name + " · reset onset", notip: false }));
    legend($("mt-leg"), S.map(s => [s.color + (s.dash ? ";background:repeating-linear-gradient(90deg," + s.color + " 0 7px,transparent 7px 11px)" : ""), s.name]).concat([[css("--ink-3"), "circle: reset half-way", true]]));
    const r = chart($("mt-plot"), { series: S.concat(ons), xlabel: ($("mt-plot").clientWidth || 700) < NARROW ? ANNOT.MATCHED.xlabelShort : ANNOT.MATCHED.xlabel, ylabel: ANNOT.MATCHED.ylabel, height: 340, xdomain: [3.3, 1.2], ydomain: [0.35, 1.3], top: 16, left: 66 });
    r.svg.insert("line", "g[clip-path]").attr("x1", r.m.l).attr("x2", r.W - r.m.r).attr("y1", r.y(1)).attr("y2", r.y(1)).attr("stroke", css("--ink-3")).attr("stroke-dasharray", "2 3");
    r.svg.append("text").attr("class", "dlab").attr("x", r.m.l + 6).attr("y", r.y(1) - 6).attr("fill", css("--ink-3")).text(ANNOT.MATCHED.none);
    const oa = onsetPt(IE.chain_adam), os = onsetPt(IE.chain_sgd);
    annotate(r, $("mt-plot"), [
      oa && { x: oa.x, y: oa.y, dx: -10, dy: 52, anchor: "middle", text: tpl(ANNOT.MATCHED.adam, { b: fmt(IE.chain_adam.bpb_t8_at_reset_onset, 2) }) },
      os && { x: os.x, y: os.y, tx: 1.72, ty: 1.2, anchor: "middle", text: tpl(ANNOT.MATCHED.sgd, { b: fmt(IE.chain_sgd.bpb_t8_at_reset_onset, 2) }) },
    ]);
  });
})();

// ---------------------------------------------------------------- §3 STAGES
(function stages() {
  const R = EM.chain_sgd; if (!R || !$("st-hk")) return;
  const draw = view(function () {
    const seq = d3.scaleSequential(d3.interpolateRgbBasis([css("--s2"), css("--s7"), css("--s1")])).domain([0, 11]);
    const H = R.hankel.sv;
    const r = chart($("st-hk"), { series: d3.range(12).map(i => ({ name: `σ${i + 1}`, color: seq(i), width: 1.7, dots: false,
      points: R.steps.map((s, k) => ({ x: s, y: H[k][i], label: `σ${i + 1}` })).filter(p => p.x >= 2500 && p.y > 0) })),
      xlog: true, ylog: true, xlabel: "training step (log)", ylabel: "Hankel singular value", height: 270, top: 16, xdomain: [3000, 26000], ydomain: [0.25, 1600] });
    const k5 = R.steps.findIndex(s => s >= 4200); annotate(r, $("st-hk"), [{ x: R.steps[k5], y: H[k5][9], dx: 40, dy: 46, anchor: "start", text: ANNOT.STAGES.order }]);
    const runs = [["chain_adam_bal", "Adam (small balanced init)", "--s2"], ["chain_sgd", "SGD (small balanced init)", "--s1"]].filter(x => EM[x[0]]);
    const S = runs.map(([k, l, c]) => ({ name: l, color: css(c), width: 2.4, dots: false, points: EM[k].steps.map((s, i) => ({ x: s, y: EM[k].imbalance.dq_fro[i][0] })).filter(p => p.x > 0 && p.y > 0) }));
    const B = R.sgd_drift_budget;
    if (B) S.push({ name: "SGD drift predicted from the η² term", color: css("--ink"), line: false, r: 4, hollow: true, points: B.steps.map((s, i) => ({ x: s, y: B.pred_fro[i][0] })).filter(p => p.x > 0 && p.y > 0) });
    legend($("st-cleg"), S.map(s => [s.color, s.name, s.line === false]));
    const r2 = chart($("st-ch"), { series: S, xlog: true, ylog: true, xlabel: "training step (log)", ylabel: "‖D(t) − D(0)‖ (state bond)", height: 270, top: 16 });
    if (B) { const i = B.steps.length - 1; annotate(r2, $("st-ch"), [{ x: B.steps[i], y: B.pred_fro[i][0], dx: -20, dy: 34, anchor: "end", text: ANNOT.STAGES.pred }]); }
  });
})();

// ---------------------------------------------------------------- §4 TRUNC
(function trunc() {
  const BL = ((IT.blocks || {})["img_mnist_sh_chi32_lr0.003_ce"] || {}).gauges; if (!BL || !$("tc-plot")) return;
  let g = "minnorm";
  const A = ANNOT.TRUNC, pc = v => (100 * v).toFixed(1) + "%";
  const draw = view(function () {
    const C = BL[g].cores, full = BL.minnorm.full.acc;
    const ramp = t => d3.interpolateRgb(d3.interpolateRgb(css("--surface"), css("--s3"))(0.42), d3.interpolateRgb(css("--s3"), css("--ink"))(0.55))(t);   // height 1 light -> 6 dark
    const S = C.map((c, i) => ({ name: tpl(A.legendLine, { h: c.height }), color: ramp(i / Math.max(1, C.length - 1)), width: 1.6, r: 2.2,
      points: Object.entries(c.trunc_rank).map(([rk, m]) => ({ x: +rk, y: m.acc, label: `core at height ${c.height}, rank ${rk}` })) }));
    const am = BL.minnorm.all_cores_trunc_rank["16"].acc, at = BL.trained.all_cores_trunc_rank["16"].acc;
    S.push({ name: A.full, color: css("--ink"), dash: "5 4", dots: false, width: 1.4, notip: true, points: [{ x: 3, y: full }, { x: 25, y: full }] });
    S.push({ name: A.chance, color: css("--ink-3"), dash: "1 3", dots: false, width: 1.4, notip: true, points: [{ x: 3, y: 0.1 }, { x: 25, y: 0.1 }] });
    S.push({ name: `${A.allcores}, balanced`, color: gcol("minnorm"), line: false, dots: false, points: [{ x: 16, y: am, label: "all non-root cores at rank 16, balanced gauge" }] });
    S.push({ name: `${A.allcores}, trained`, color: gcol("trained"), line: false, dots: false, points: [{ x: 16, y: at, label: "all non-root cores at rank 16, trained gauge" }] });
    legend($("tc-leg"), S.slice(0, C.length).map(s => [s.color, s.name + (g === "trained" ? " (trained gauge)" : "")]).concat([[css("--ink-3"), A.legendNote, false]]));
    $("tc-leg").lastElementChild.querySelector("i").style.display = "none";
    const r = chart($("tc-plot"), { series: S, xlabel: "Tucker rank kept on every leg (of 32)", ylabel: "test accuracy", height: 340, xdomain: [3, 25], ydomain: [0, 1.04], xtickvalues: [4, 8, 12, 16, 20, 24], xfmt: "d", top: 16 });
    [[am, "minnorm"], [at, "trained"]].forEach(([v, gg]) => r.svg.append("circle").attr("cx", r.x(16)).attr("cy", r.y(v)).attr("r", 9).attr("fill", "none").attr("stroke", gcol(gg)).attr("stroke-width", 3));
    dlabel(r, 24.9, full, `${A.full} ${pc(full)}`, css("--ink-2"), { dx: 0, dy: -6, anchor: "end" });
    dlabel(r, 24.9, 0.1, A.chance, css("--ink-3"), { dx: 0, dy: 15, anchor: "end" });
    const wide = r.W >= NARROW;
    annotate(r, $("tc-plot"), [
      { x: 16, y: am, dx: 16, dy: 26, anchor: "start", dot: false, text: tpl(A.allMn, { v: pc(am) }), kdx: 14, kdy: 0 },
      { x: 16, y: at, dx: 16, dy: -2, anchor: "start", leader: false, dot: false, text: tpl(A.allTr, { v: pc(at) }), kdx: 14, kdy: 0 },
      { x: 15.6, y: d3.min(C, c => c.trunc_rank["16"].acc), tx: 6, ty: 0.93, anchor: "middle", text: A.one, kdx: -14, kdy: -10 },
    ]);
    if (wide) r.svg.selectAll("text.ann").filter(function () { return this.textContent.startsWith("all cores"); }).attr("font-weight", 600).attr("font-size", 13);
  });
  seg($("tc-g"), [["minnorm", "Balanced"], ["trained", "Trained"]], g, v => { g = v; draw(); });
})();

// ================================================================ §5 / §6 hooks for data still to come
const R2 = root.R2 = { DATA, LIVE, chart, bars, heatmap, scatter, seg, legend, pill, view, showTip, hideTip, fmt, fmtG, css,
  renderTrees: null, renderEmergence: null };
function pending(id, key) { const el = $(id); if (el && DATA[key] && typeof R2["render" + key[0].toUpperCase() + key.slice(1)] !== "function")
  el.innerHTML = `report2/data/${key}.json is loaded (${Object.keys(DATA[key]).length} top-level keys) but no renderer is defined yet: add <code>R2.render${key[0].toUpperCase() + key.slice(1)}</code> in report2.js.`; }
// renderers are defined below as they are written; each receives its JSON and the section element
R2.renderTrees = renderTrees;
R2.renderEmergence = renderEmergence;
for (const [id, key, fn] of [["sec-trees", "trees", "renderTrees"], ["sec-emergence", "emergence", "renderEmergence"]]) {
  if (DATA[key] && typeof R2[fn] === "function") { const el = $(id); el.className = ""; el.innerHTML = "";
    try { const redraw = R2[fn](DATA[key], el); if (typeof redraw === "function") VIEWS.push(redraw); } catch (e) { console.error(e); } } else pending(id, key);
}
})(typeof window !== "undefined" ? window : globalThis);
