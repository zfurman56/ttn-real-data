(function (root) {
"use strict";
// ================================================================ pure core (also loaded by report2/check_live.js under node)
// Projection of normalised trained-gauge states h (Float64Array chi) on an exported direction.
//   trained gauge: h . w
//   min-norm gauge: the min-norm state is normalise(h S), so h_mn . u = (h . w) / ||h S|| with w = S u (export_dirs.py)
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
const GLAB = { trained: "trained gauge", minnorm: "min-norm gauge", step0: "step 0 (init)", gaugefree: "gauge-free" };
const GCLS = { trained: "tr", minnorm: "mn", step0: "s0", gaugefree: "gf" };
const pill = g => `<span class="pill ${GCLS[g]}">${GLAB[g]}</span>`;
const gcol = g => css({ trained: "--g-tr", minnorm: "--g-mn", step0: "--ref", gaugefree: "--g-gf" }[g]);
const GSEG = [["trained", "Trained"], ["minnorm", "Min-norm"]];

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
  const m = { l: opt.left || 58, r: opt.right || 16, t: 12, b: 42 };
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
  svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`).call(ya.tickSize(-(W - m.l - m.r)).tickFormat("")).select(".domain").remove();
  ya.tickSize(6); if (opt.ysymlog) ya.tickFormat(d3.format("~s")); else if (opt.yfmt && !opt.ylog) ya.tickFormat(d3.format(opt.yfmt)); else ya.tickFormat(null);
  if (opt.ylog) { const lf = y.tickFormat(opt.yticks || 5, opt.yfmt || "~g");
    ya = d3.axisLeft(y).ticks(opt.yticks || 5).tickFormat(v => { const t = lf(v); return t && (v < 1e-3 || v >= 1e5) ? d3.format(".0e")(v) : t; }); }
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
  T(260, 224, "leaf(x) = [1, e(x)] ∈ ℝ³², e(x) = emb[x] (73 bytes × 31); one core A (χ × 32 × χ) for all 16 steps", { s: 11, c: ink3 });
  T(260, 244, "state normalised after every step; log-norms carried as the logit scale", { s: 11, c: ink3 });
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
      svg.append("text").attr("x", m.l - 6).attr("y", y(g) + y.bandwidth() / 2 + 4).attr("text-anchor", "end").attr("font-size", 12).attr("fill", gcol(g) || css("--ink-2")).text({ trained: "trained", minnorm: "min-norm", step0: "step 0" }[g]);
      comps.forEach(([k, l, c]) => { const v = mode === "abs" ? N[g][k] : N[g][k] / t;
        svg.append("rect").attr("x", x(acc)).attr("y", y(g)).attr("width", Math.max(0, x(acc + v) - x(acc))).attr("height", y.bandwidth()).attr("fill", css(c))
          .on("pointermove", ev => showTip(ev, `<div class="l">${GLAB[g]} · ${run}</div><div class="v">‖${k === "B" ? "B_c" : k}‖² = ${fmtG(N[g][k])}</div><div class="l">${(100 * N[g][k] / t).toFixed(1)}% of ${fmtG(t)}</div>`)).on("pointerleave", hideTip);
        acc += v; });
      if (mode === "abs") svg.append("text").attr("x", Math.min(W - m.r - 2, x(acc) + 5)).attr("y", y(g) + y.bandwidth() / 2 + 4).attr("font-size", 11).attr("text-anchor", x(acc) > W - 60 ? "end" : "start").attr("fill", x(acc) > W - 60 ? css("--surface") : css("--ink-2")).text(fmtG(t));
    });
    svg.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 2).attr("text-anchor", "middle").attr("font-size", 11).text(mode === "abs" ? "squared parameter norm" : "share of squared norm");
    const info = MODELS[run].minnorm_info || {};
    $("n-nums").innerHTML = `<span>trained / min-norm norm² <b>${fmt(N.trained.total / N.minnorm.total, 1)}×</b></span><span>trained ‖A‖² share <b>${(100 * N.trained.A / N.trained.total).toFixed(0)}%</b></span>` +
      `<span>min-norm function check <b>${fmtG(MODELS[run].gauge_check_minnorm)}</b> (rel. centred-logit error)</span><span>with uncentred B: trained norm² <b>${fmtG(info.norm_trained_uncentredB)}</b></span>`;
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
  seg($("sp-model"), SPM, spRun, v => { spRun = v; draw(); });
  seg($("sp-mode"), MODES, mode, v => { mode = v; draw(); });
  seg($("sp-scale"), [["raw", "Raw"], ["norm", "÷ σ₁"]], scale, v => { scale = v; draw(); });
})();
imbDraw.push(view(function imbalance() {
  const r = MODELS[spRun]; if (!r || !$("im-state")) return;
  const gs = ["trained", "minnorm", "step0"];
  legend($("im-leg"), gs.map(g => [gcol(g), GLAB[g]]).concat([[css("--ink-3"), `model: ${SPM.find(s => s[0] === spRun)[1]} (follows the spectra selector)`]]));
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
const clsLegend = el => legend(el, CLS_P.map(c => [clsColP(c), c, true]).concat([[css("--ref"), "faded: frequency < 10⁻⁴", false]]));
(function legScores() {
  let g = "minnorm", k = 0;
  const draw = view(function () {
    const L = (MM.leg_scores || {})[g]; if (!L || !$("ls-plot")) return; const d = L[k];
    $("ls-pill").innerHTML = pill(g); clsLegend($("ls-leg"));
    byteBars($("ls-plot"), d.score_c, { what: "centred score", ylabel: "byte score (centred)" });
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
  for (const g of ["trained", "minnorm"]) for (const m of ["in", "out"]) for (const d of ((D[g] || {})[m] || [])) opts.push([`${g}|${m}|${d.k}`, `${g === "trained" ? "trained" : "min-norm"} · ${MODE_LAB[m]} #${d.k} (σ ${fmt(d.sv, 2)})`]);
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
    $("sd-tab").innerHTML = `<tr><th>seed pair</th><th>Spearman |λ₂/λ₁|</th><th>Pearson</th><th>mean |λ|-profile corr</th><th>fixed-point top-1 agree</th><th>min-norm spectra Δ (in/leg/out/emb/B)</th><th>trained B Δ</th></tr>` +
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
      .concat([{ name: "all pairs", color: css("--ink"), width: 2.6, r: 3, points: lags.map((l, i) => ({ x: l, y: R.overall[met][i], label: `n = ${R.overall.n[i]}` })) }]);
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
  const MATS = [["behaviour", "Behaviour χ=64", "gaugefree"], ["behaviour_chi128", "Behaviour χ=128", "gaugefree"], ["M_trained", "M_x trained", "trained"], ["M_min_norm", "M_x min-norm", "minnorm"],
    ["emb_trained", "emb trained", "trained"], ["emb_min_norm", "emb min-norm", "minnorm"], ["Mc_trained", "M_x centred, trained", "trained"], ["Mc_min_norm", "M_x centred, min-norm", "minnorm"]];
  let cur = "behaviour";
  const draw = view(function () {
    const m = MATS.find(x => x[0] === cur), o = F.order, labs = o.map(i => disp(F.labels[i]));
    $("fm-pill").innerHTML = pill(m[2]);
    const M = o.map(i => o.map(j => F[cur][i][j]));
    const cl = o.map(i => F.clusters8[i]);
    heatmap($("fm-heat"), { M, color: divCol(1), rowLabels: labs, colLabels: labs, rowBreaks: breaks(cl), colBreaks: breaks(cl), maxw: 560,
      tip: (a, b, v) => `<div class="v">${esc(labs[a])} · ${esc(labs[b])}: ${fmt(v, 3)}</div><div class="l">${m[1]} cosine · clusters ${cl[a]} / ${cl[b]}</div>` });
    const C = F.corr_with_behaviour;
    corrBars($("fm-corr"), MATS.slice(1).map(x => [x[1], (C[x[0]] || {}).pearson, x[2]]).concat([["emb centred, trained", (C.embc_trained || {}).pearson, "trained"], ["emb centred, min-norm", (C.embc_min_norm || {}).pearson, "minnorm"]]));
    $("fm-clusters").innerHTML = "<span class='lbl'>behavioural clusters (8)</span>" + Object.entries(F.cluster_members).map(([c, mem]) => `<span><b>${c}</b> <span class="mono">${mem.map(x => esc(disp(x))).join(" ")}</span></span>`).join("");
  });
  seg($("fm-mat"), MATS.map(x => [x[0], x[1]]), cur, v => { cur = v; draw(); });
})();
(function commutator() {
  const Cm = CB.commutator; if (!Cm || !$("cm-heat")) return;
  const MATS = [["js_lag0", "Model χ=64", "gaugefree"], ["js_lag1", "χ=64, +1 byte", "gaugefree"], ["js_lag0_chi128", "Model χ=128", "gaugefree"], ["js_lag1_chi128", "χ=128, +1 byte", "gaugefree"],
    ["emp_trigram_js", "Data (trigram)", "gaugefree"], ["emp_bigram_js", "Data (bigram ref.)", "gaugefree"], ["alg_trained", "‖[M_a,M_b]‖ trained", "trained"], ["alg_min", "‖[M_a,M_b]‖ min-norm", "minnorm"]];
  let cur = "js_lag0";
  const draw = view(function () {
    const m = MATS.find(x => x[0] === cur), o = Cm.order, labs = o.map(i => disp(Cm.labels[i]));
    $("cm-pill").innerHTML = pill(m[2]);
    const M = o.map(i => o.map(j => i === j ? NaN : Cm[cur][i][j]));
    heatmap($("cm-heat"), { M, color: seqCol(0), rowLabels: labs, colLabels: labs, cell: 14, maxw: 520,
      tip: (a, b, v) => `<div class="v">a = ${esc(labs[a])}, b = ${esc(labs[b])}: ${fmtG(v)}</div><div class="l">${m[1]}${cur.startsWith("alg") ? "" : " (bits)"}</div>` });
    const C = Cm.corr_with_js_lag0;
    corrBars($("cm-corr"), MATS.slice(1).map(x => [x[1], (C[x[0]] || {}).pearson, x[2]]).concat([
      ["lag-1 JS vs ‖[M_a,M_b]‖ trained", Cm.corr_js_lag1_vs_alg.trained.pearson, "trained"], ["lag-1 JS vs ‖[M_a,M_b]‖ min-norm", Cm.corr_js_lag1_vs_alg.min_norm.pearson, "minnorm"],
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
        note += ` Path: the last ${path.length} states of the live text in §7d (labelled by the byte just read; large dot = latest).`;
      } else note += " The live-text trajectory is drawn in the trained basis only.";
    }
    $("at-note").textContent = note;
  });
  atlasHooks.push(draw);
  seg($("at-basis"), [["trained", "Trained"], ["minnorm", "Min-norm"], ["logit", "Centred logits"]], basis, v => { basis = v; draw(); });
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
  const G3 = [["trained", "Trained"], ["minnorm", "Min-norm"], ["step0", "Step 0"]];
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
    <div class="ph" style="margin-top:0.6rem">Tucker spectra of the selected core <span id="tr-node"></span> <span class="pill tr">trained</span><span class="pill mn">min-norm</span><span class="pill s0">step 0</span></div>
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
  <div class="bench"><div class="controls"><span><span class="lbl">Blocks K</span><span class="seg" id="bl-k"></span></span><span><span class="lbl">Metric</span><span class="seg" id="bl-m"></span></span></div>
    <div class="ph">(e) Block leakage, one core at a time: keep K HOSVD blocks vs K random blocks <span class="pill tr">trained</span><span class="pill mn">min-norm</span></div>
    <div class="legend" id="bl-leg"></div><div id="bl-plot"></div><div class="nums" id="bl-nums"></div><div class="cap">${capT("cap-tblocks")}</div></div>
  <div class="bench" id="sd2-bench"><div class="controls"><span><span class="lbl">Gauge</span><span class="seg" id="sd2-g"></span></span></div>
    <div class="ph">(f) Three MNIST log-loss seeds <span id="sd2-pill"></span></div>
    <div class="two"><div class="panel"><div class="ph">Normalised Tucker-spectrum distance between seeds, per level</div><div class="legend" id="sd2-leg"></div><div id="sd2-dist"></div></div>
      <div class="panel"><div class="ph">Subspace overlap (mean cos²) of the top-k templates across seeds</div><div class="legend" id="sd2-leg2"></div><div id="sd2-sub"></div></div></div>
    <div class="ph" style="margin-top:0.6rem">Top-8 leaf templates of each seed</div><div id="sd2-tiles"></div>
    <div class="scroll"><table id="sd2-tab"></table></div><div class="cap">${capT("cap-tseeds")}</div></div>
  <div class="bench" id="dl-bench"><div class="ph">(g) Dead leaf directions: image leaf states [1, f·E] span only a few of the 32 channels</div>
    <div class="scroll"><table id="dl-tab"></table></div><div class="cap">${capT("cap-dead")}</div></div>`;

  // ---------- global controls + summary
  const M = () => T.models[ST.run], TU = g => M().tucker[g];
  function summary() {
    const gs = TU("trained") && M().tucker.gauge_summary || {}, mt = M().metric || {};
    const met = isTxt() ? `val ${fmt((mt.trained || {}).bpb, 3)} bits/byte` : `test acc ${fmt((mt.trained || {}).acc, 4)}`;
    $("tr-sum").innerHTML = `<span>norm² trained <b>${fmtG(gs.norm2_trained)}</b> · min-norm <b>${fmtG(gs.norm2_minnorm)}</b> · ratio <b>${fmt(gs.ratio, 1)}×</b></span>` +
      `<span>step 0 norm² ${fmtG(gs.norm2_step0)}, already ${fmt(gs.ratio_step0, 2)}× its own min-norm</span><span>${met}</span><span>min-norm function check ${fmtG(gs.func_maxrel)}</span>`;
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
  seg($("cl-g"), [["trained", "Trained"], ["minnorm", "Min-norm"], ["step0", "Step 0"], ["gauge_free", "Gauge-free (data metric)"]], clg, v => { clg = v; drawClasses(); });

  // ---------- (e) block leakage
  let bk = "2", bm = null;
  function drawBlocks() {
    const BL = (T.blocks || {})[ST.run]; if (!BL) return;
    const metrics = isTxt() ? [["bpb", "Bits/byte"], ["bpb_refit", "Bits/byte (refit scale)"]] : [["acc", "Accuracy"], ["bpb", "Bits"], ["brier", "Brier"]];
    if (!metrics.find(m => m[0] === bm)) bm = metrics[0][0];
    seg($("bl-m"), metrics, bm, v => { bm = v; drawBlocks(); });
    const mk = (g, key, nm, color, hollow) => ({ name: nm, color, hollow, line: false, r: 5.5, points: BL[g].map((c, i) => ({ x: i + 1, y: (c.K[bk] || {})[key] ? c.K[bk][key][bm] : NaN,
      label: `core ${i + 1}: height ${c.height}${c.nodes.length > 1 ? `, shared by ${c.nodes.length} nodes` : `, node ${c.nodes[0]}`}; block mass ${fmt((c.K[bk] || {}).mass, 2)} (random ${fmt((c.K[bk] || {}).mass_random_assign, 2)}, Gaussian ${fmt((c.K[bk] || {}).mass_gaussian_optimised, 2)})` })) });
    const full = BL.full.trained[bm], n = BL.trained.length;
    const S = [mk("trained", "metric_block", "HOSVD blocks, trained", gcol("trained")), mk("trained", "metric_random_block", "random blocks, trained", gcol("trained"), true),
      mk("minnorm", "metric_block", "HOSVD blocks, min-norm", gcol("minnorm")), mk("minnorm", "metric_random_block", "random blocks, min-norm", gcol("minnorm"), true),
      { name: "full model", color: css("--ink-3"), dash: "4 4", dots: false, points: [{ x: 0.6, y: full }, { x: n + 0.4, y: full }] }];
    legend($("bl-leg"), S.map(s => [s.hollow ? `transparent;border:2px solid ${s.color}` : s.color, s.name, s.dots !== false]));
    chart($("bl-plot"), { series: S, xlabel: "core (ordered by stage; leaves → root)", ylabel: { acc: "test accuracy", bpb: isTxt() ? "val bits/byte" : "test bits", bpb_refit: "val bits/byte (refit)", brier: "Brier" }[bm], height: 300, xfmt: "d", xtickvalues: d3.range(1, n + 1), xdomain: [0.5, n + 0.5] });
    const best = BL.minnorm.map((c, i) => [i, (c.K[bk] || {}).metric_block]).filter(x => x[1]);
    $("bl-nums").innerHTML = `<span>full model ${fmtG(full)}</span>` + (isTxt() ? "" : `<span>min-norm HOSVD blocks keep ${best.map(([i, m]) => fmt(m.acc, 3)).join(" / ")} accuracy per core</span>`);
  }
  subs.push(drawBlocks);
  seg($("bl-k"), [["2", "K = 2"], ["4", "K = 4"]], bk, v => { bk = v; drawBlocks(); });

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
    $("sd2-tab").innerHTML = `<tr><th>leaf-map subspace overlap, different loss / data (min-norm)</th><th>k=2</th><th>k=4</th><th>k=8</th></tr>` +
      Object.entries(X).map(([k, v]) => `<tr><td class="mono">${esc(k.replace(/img_|_sh_chi32_lr0\.003/g, "").replace("|", " vs "))}</td><td>${fmt(v[2], 2)}</td><td>${fmt(v[4], 2)}</td><td>${fmt(v[8], 2)}</td></tr>`).join("");
  }
  subs.push(drawSeeds);
  seg($("sd2-g"), [["trained", "Trained"], ["minnorm", "Min-norm"]], sg, v => { sg = v; drawSeeds(); });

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
  <div class="bench"><div class="ph">(a) Distance from balance during training: norm² trained / min-norm <span class="pill tr">trained</span><span class="pill mn">min-norm</span></div>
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
    <div class="ph">(d) Tucker spectra over training <span class="pill tr">trained</span><span class="pill mn">min-norm</span></div>
    <div class="two"><div class="panel"><div class="ph">Effective rank vs step (trained gauge)</div><div id="em-er"></div></div>
      <div class="panel"><div class="ph">Spectrum at the slider checkpoint</div><div class="legend" id="em-spleg"></div><div id="em-sp"></div></div></div>
    <div class="two" style="margin-top:0.6rem"><div class="panel"><div class="ph">Per-class test accuracy, MNIST tree <span class="pill gf">gauge-free</span></div><div class="controls"><span class="seg" id="em-car"></span></div><div class="legend" id="em-caleg"></div><div id="em-ca"></div></div>
      <div class="panel"><div class="ph">Tree core norm² per level at the slider checkpoint <span class="pill tr">trained</span></div><div class="legend" id="em-tnleg"></div><div id="em-tn"></div></div></div>
    <div class="cap">${capT("cap-emtucker")}</div></div>`;

  // ---------- slider
  const kLab = () => { $("em-kl").innerHTML = RUNS.map(([r, l]) => `<span>${l}: <b>step ${E[r].steps[ST.k]}</b></span>`).join(""); };
  $("em-k").addEventListener("input", () => { ST.k = +$("em-k").value; kLab(); kSubs.forEach(f => { try { f(); } catch (e) { console.error(e); } }); });
  kSubs.push(kLab);

  // ---------- (a) ratio + matched table
  subs.push(function ratio() {
    const S = RUNS.map(([r]) => ser(r, E[r].norm_ratio, { lab: `ratio at ` }));
    legend($("em-rleg"), S.map(s => [s.color, `${s.name} (${dashName(s.dash)})`]).concat([[css("--ink-3"), "filled dots = chain, hollow = MNIST tree", true]]));
    chart($("em-ratio"), { series: S, xlog: true, ylog: true, xlabel: "training step (log)", ylabel: "norm² trained / min-norm", height: 300, yfmt: "~g" });
  });
  let mfam = "chain";
  function mtab() {
    const M = (E.matched || {})[mfam]; if (!M) return;
    const fq = a => (a || []).map(v => fmt(v, 2)).join(" ");
    const extra = mfam === "chain" ? ["Hankel rank A / S", r => `${r.adam_hankel_rank} / ${r.sgd_hankel_rank}`] : ["mean class acc A / S", r => `${fmt(d3.mean(r.adam_class_acc), 3)} / ${fmt(d3.mean(r.sgd_class_acc), 3)}`];
    $("em-mtab").innerHTML = `<tr><th>${M.loss} level</th><th>Adam step</th><th>SGD step</th><th>Adam loss</th><th>SGD loss</th><th>Adam ratio</th><th>SGD ratio</th><th>q_rel Adam (per bond)</th><th>q_rel SGD</th><th>${extra[0]}</th></tr>` +
      M.rows.map(r => `<tr><td>${fmtG(r.level)}</td><td>${r.adam_step}</td><td>${r.sgd_step}</td><td>${fmt(r.adam_loss, 3)}</td><td>${fmt(r.sgd_loss, 3)}</td><td><b>${fmt(r.adam_norm_ratio, 2)}</b></td><td><b>${fmt(r.sgd_norm_ratio, 2)}</b></td><td class="mono">${fq(r.adam_q_rel)}</td><td class="mono">${fq(r.sgd_q_rel)}</td><td>${extra[1](r)}</td></tr>`).join("");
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
    if (TM && j >= 0) S.push({ name: `min-norm, step ${ms[j]}`, color: gcol("minnorm"), r: 2.4, points: TM[j].map((v, i) => ({ x: i + 1, y: v })) });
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
