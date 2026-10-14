(function () {
"use strict";
const DATA = JSON.parse(document.getElementById("report-data").textContent);
const RUNS = DATA.runs || {};
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const tip = document.getElementById("tip");
function showTip(ev, html) { tip.innerHTML = html; tip.hidden = false; const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14; if (x + w > innerWidth - 8) x = ev.clientX - w - 14; if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px"; }
function hideTip() { tip.hidden = true; }
const fmt = (v, d = 3) => v == null || !isFinite(v) ? "–" : (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0)) ? v.toExponential(1) : (+v).toFixed(d);
const fmtN = v => v >= 1e6 ? (v / 1e6).toFixed(v >= 1e7 ? 0 : 1) + "M" : v >= 1e3 ? (v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + "k" : String(v);
function seg(el, items, cur, onpick) {
  el.innerHTML = "";
  items.forEach(([v, label]) => { const b = document.createElement("button"); b.textContent = label; b.setAttribute("aria-pressed", String(v === cur));
    b.onclick = () => { [...el.children].forEach(c => c.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", "true"); onpick(v); }; el.appendChild(b); });
}
function legend(el, items) { el.innerHTML = items.map(([c, l, dot]) => `<span><i class="sw${dot ? " dot" : ""}" style="background:${c}"></i>${l}</span>`).join(""); }

// best-of-lr helper: among runs whose name starts with prefix + "_lr", pick min val Brier
function bestLR(prefix) {
  let best = null;
  for (const [n, r] of Object.entries(RUNS)) {
    if (!(n.startsWith(prefix + "_lr")) || /_s\d+$/.test(n)) continue;
    if (!best || r.final.val.brier < best.final.val.brier) best = { ...r, name: n };
  }
  return best;
}

// ---------------------------------------------------------------- generic line/scatter chart
function chart(host, opt) {
  host.innerHTML = "";
  const W = opt.width || Math.max(320, host.clientWidth || 700), H = opt.height || 320;
  const m = { l: 58, r: opt.right || 16, t: 12, b: 42 };
  const svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
  const pts = opt.series.flatMap(s => s.points).filter(p => isFinite(p.x) && isFinite(p.y) && (!opt.xlog || p.x > 0) && (!opt.ylog || p.y > 0));
  if (!pts.length) { svg.append("text").attr("x", 20).attr("y", 30).text("(no data yet)"); return; }
  let xd = opt.xdomain || d3.extent(pts, p => p.x), yd = opt.ydomain || d3.extent(pts, p => p.y);
  if (opt.xlog) xd = [xd[0] / 1.4, xd[1] * 1.4]; else { const pad = (xd[1] - xd[0]) * 0.04 || 1; xd = [xd[0] - pad, xd[1] + pad]; }
  if (opt.ylog) yd = [yd[0] / 1.15, yd[1] * 1.15]; else { const pad = (yd[1] - yd[0]) * 0.08 || 0.1; yd = [yd[0] - pad, yd[1] + pad]; }
  const x = (opt.xlog ? d3.scaleLog() : d3.scaleLinear()).domain(xd).range([m.l, W - m.r]);
  const y = (opt.ylog ? d3.scaleLog() : d3.scaleLinear()).domain(yd).range([H - m.b, m.t]);
  const xa = d3.axisBottom(x).ticks(opt.xticks || 6, opt.xlog ? (opt.xfmt || "~s") : undefined);
  const ya = d3.axisLeft(y).ticks(opt.yticks || 5, opt.ylog ? (opt.yfmt || "~g") : undefined);
  if (!opt.xlog && opt.xfmt) xa.tickFormat(d3.format(opt.xfmt));
  if (!opt.ylog && opt.yfmt) ya.tickFormat(d3.format(opt.yfmt));
  svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(opt.yticks || 5).tickSize(-(W - m.l - m.r)).tickFormat("")).select(".domain").remove();
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`).call(xa);
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(ya);
  svg.append("text").attr("x", (m.l + W - m.r) / 2).attr("y", H - 6).attr("text-anchor", "middle").attr("font-size", 12).text(opt.xlabel || "");
  svg.append("text").attr("transform", `translate(14,${(m.t + H - m.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").attr("font-size", 12).text(opt.ylabel || "");
  for (const s of opt.series) {
    const P = s.points.filter(p => isFinite(p.x) && isFinite(p.y) && (!opt.xlog || p.x > 0) && (!opt.ylog || p.y > 0)).sort((a, b) => a.x - b.x);
    if (s.line !== false && P.length > 1)
      svg.append("path").attr("d", d3.line().x(p => x(p.x)).y(p => y(p.y))(P)).attr("fill", "none").attr("stroke", s.color)
        .attr("stroke-width", s.width || 2).attr("stroke-dasharray", s.dash || null).attr("opacity", s.opacity || 1);
    if (s.dots !== false)
      svg.append("g").selectAll("circle").data(P).join("circle").attr("cx", p => x(p.x)).attr("cy", p => y(p.y)).attr("r", s.r || 4.5)
        .attr("fill", s.hollow ? css("--surface") : s.color).attr("stroke", s.hollow ? s.color : css("--surface")).attr("stroke-width", 2);
    if (s.label && P.length) { const q = P[P.length - 1];
      svg.append("text").attr("x", x(q.x) + 8).attr("y", y(q.y) + 4).attr("font-size", 11).attr("fill", css("--ink-2")).text(s.label); }
  }
  // hover: nearest point
  const all = opt.series.flatMap(s => s.points.filter(p => isFinite(p.x) && isFinite(p.y) && (!opt.xlog || p.x > 0) && (!opt.ylog || p.y > 0)).map(p => ({ ...p, s })));
  svg.append("rect").attr("x", m.l).attr("y", m.t).attr("width", W - m.l - m.r).attr("height", H - m.t - m.b).attr("fill", "transparent")
    .on("pointermove", function (ev) { const [px, py] = d3.pointer(ev, this); let bd = 1e9, bp = null;
      for (const p of all) { const d = (x(p.x) - px) ** 2 + (y(p.y) - py) ** 2; if (d < bd) { bd = d; bp = p; } }
      if (bp && bd < 900) showTip(ev, `<div class="l">${bp.s.name}</div><div>${bp.label || ""}</div><div class="v">${opt.ylabel}: ${fmt(bp.y, 4)}</div><div class="l">${opt.xlabel}: ${opt.xlog ? fmtN(Math.round(bp.x)) : fmt(bp.x)}</div>`); else hideTip(); })
    .on("pointerleave", hideTip);
  return { x, y, svg };
}

// ---------------------------------------------------------------- headline cards
(function cards() {
  const el = document.getElementById("cards"); const C = DATA.cards || [];
  el.innerHTML = C.map(c => `<div class="card"><span class="k">${c.k}</span><span class="v">${c.v}</span><span class="d">${c.d}</span></div>`).join("");
})();

// ---------------------------------------------------------------- capability: text
const SEL = DATA.sel || { text: {}, img: {} };
(function capText() {
  const host = document.getElementById("c-text"); if (!host) return;
  let metric = "bpb", xk = "params", loss = "ce";
  const targets = r => (r.cfg.model === "ngram") ? 147e6 : (r.cfg.steps || 0) * 256 * ((r.info && r.info.targets_per_example) || 1);
  const xv = r => xk === "params" ? r.n_params : xk === "flops" ? (r.info && r.info.flops) : targets(r);
  const lab = r => r.cfg.model === "ngram" ? `${r.cfg.K}-gram` : r.cfg.chi ? `χ=${r.cfg.chi}` : r.cfg.model === "mlp" ? `h=${r.cfg.h}` : r.cfg.model === "transformer" ? `d=${r.cfg.d}` : r.cfg.model;
  function draw() {
    const S = (SEL.text[loss] || []).filter(s => !(xk === "flops" && s.name.startsWith("Byte"))).map(s => ({ name: s.name, color: css("--" + s.color),
      points: s.runs.map(n => RUNS[n]).filter(r => r && r.final.test[metric] != null).map(r => ({ x: xv(r), y: r.final.test[metric], label: lab(r) })) }));
    legend(document.getElementById("c-leg"), S.map(s => [s.color, s.name, true]));
    chart(host, { series: S, xlog: true, ylog: false, xlabel: { params: "parameters (n-gram: stored counts)", flops: "FLOPs per prediction", targets: "training targets seen" }[xk],
      ylabel: { bpb: "test bits per byte (lower is better)", brier: "test Brier (lower is better)", acc: "test next-byte accuracy" }[metric], height: 340, yfmt: metric === "acc" ? ".0%" : null });
  }
  seg(document.getElementById("c-loss"), [["ce", "Log-loss"], ["mse", "Squared loss"]], loss, v => { loss = v; draw(); });
  seg(document.getElementById("c-metric"), [["bpb", "Bits per byte"], ["brier", "Brier"], ["acc", "Accuracy"]], metric, v => { metric = v; draw(); });
  seg(document.getElementById("c-x"), [["params", "Parameters"], ["flops", "FLOPs"], ["targets", "Targets seen"]], xk, v => { xk = v; draw(); });
  draw();
})();

// ---------------------------------------------------------------- capability: images
(function capImg() {
  const host = document.getElementById("c-img"); if (!host) return;
  let ds = "mnist";
  const lab = r => r.cfg.chi ? `χ=${r.cfg.chi}` : r.cfg.model === "mlp" ? `h=${r.cfg.h}` : r.cfg.model === "cnn" ? `c=${r.cfg.c1}` : r.cfg.model;
  function draw() {
    const S = (SEL.img[ds] || []).map(s => ({ name: s.name, color: css("--" + s.color), dash: s.dash, hollow: s.hollow,
      points: s.runs.map(n => RUNS[n]).filter(Boolean).map(r => ({ x: r.n_params, y: 1 - r.final.test.acc, label: lab(r) })) }));
    legend(document.getElementById("ci-leg"), S.map(s => [s.color, s.name, !s.hollow]));
    chart(host, { series: S, xlog: true, ylog: true, xlabel: "parameters", ylabel: "test error", height: 330, yfmt: ".1%" });
  }
  seg(document.getElementById("ci-ds"), [["mnist", "MNIST"], ["fashion", "Fashion-MNIST"]], ds, v => { ds = v; draw(); });
  draw();
})();

// ---------------------------------------------------------------- truncation
const STRUCT = DATA.struct || {};
(function trunc() {
  const host = document.getElementById("tr-plot"); if (!host) return;
  const opts = [["txt_mps_chi128_ce_lr0.001", "Shared chain χ=128"], ["txt_mps_chi64_lr0.003_ce", "Shared chain χ=64"], ["txt_chi32_lr0.003_ce", "Balanced tree χ=32"],
    ["txt_chain_chi32_lr0.003_ce", "Chain tree χ=32"], ["img_mnist_sh_chi32_lr0.003", "MNIST χ=32"], ["img_fashion_sh_chi32_lr0.003", "Fashion χ=32"]].filter(o => STRUCT[o[0]]);
  if (!opts.length) return;
  let cur = opts[0][0];
  function draw() {
    const st = STRUCT[cur], S = [], isTxt = cur.startsWith("txt"), m = isTxt ? "bpb" : "brier";
    const levels = Object.keys(st.trunc_level || {}).map(Number).sort((a, b) => a - b);
    const seq = d3.scaleSequential(d3.interpolateRgb(css("--s4"), css("--s7"))).domain([0, Math.max(1, levels.length - 1)]);
    levels.forEach((L, i) => S.push({ name: L === 0 ? "only leaf bonds truncated" : `only height-${L} bonds truncated`, color: seq(i), width: 1.5, r: 3,
      points: st.trunc_level[L].map(t => ({ x: t.k, y: t[m], label: `k=${t.k}` })) }));
    S.push({ name: "all bonds truncated to k", color: css("--ink"), width: 2.5, points: st.trunc_all.map(t => ({ x: t.k, y: t[m], label: `k=${t.k}` })) });
    const fam = cur.startsWith("txt_mps") ? 0 : cur.startsWith("txt_chain") ? 1 : cur.startsWith("txt") ? 2 : null;
    let refs = [];
    if (fam !== null) refs = ((SEL.text.ce || [])[fam] || { runs: [] }).runs;
    else { const ds = cur.includes("fashion") ? "fashion" : "mnist"; refs = ((SEL.img[ds] || [])[0] || { runs: [] }).runs; }
    S.push({ name: "separately trained model with χ = k", color: css("--s2"), line: false, r: 6, hollow: true,
      points: refs.map(n => RUNS[n]).filter(r => r && r.final.val[m] != null).map(r => ({ x: r.cfg.chi, y: r.final.val[m], label: `trained χ=${r.cfg.chi}` })) });
    legend(document.getElementById("tr-leg"), S.map(s => [s.color, s.name, !!s.hollow]));
    chart(host, { series: S, xlog: true, ylog: !isTxt, xlabel: "bond dimension kept, k", ylabel: isTxt ? "val bits per byte" : "val Brier", height: 330, xfmt: "~d", xticks: 7 });
  }
  seg(document.getElementById("tr-pick"), opts, cur, v => { cur = v; draw(); });
  draw();
})();

// ---------------------------------------------------------------- tree view coloured by bond measure
function treeLayout(st, W, H, padX = 20, padTop = 20, padBot = 26) {
  const n = st.n_leaves, nodes = st.nodes, N = n + nodes.length;
  const height = new Array(N).fill(0), xs = new Array(N).fill(0);
  for (let i = 0; i < n; i++) xs[i] = i; // leaves in tree-leaf order
  nodes.forEach(([a, b], j) => { height[n + j] = 1 + Math.max(height[a], height[b]); xs[n + j] = (xs[a] + xs[b]) / 2; });
  const hmax = Math.max(...height);
  const X = i => padX + (xs[i] / Math.max(1, n - 1)) * (W - 2 * padX), Y = i => H - padBot - (height[i] / hmax) * (H - padTop - padBot);
  const parent = new Array(N).fill(-1); nodes.forEach(([a, b], j) => { parent[a] = n + j; parent[b] = n + j; });
  return { n, N, X, Y, parent, height };
}
(function treeView() {
  const svg = d3.select("#tv-svg"); if (svg.empty()) return;
  const opts = [["txt_chi32_lr0.003_ce", "Text, balanced"], ["txt_chain_chi32_lr0.003_ce", "Text, chain"], ["txt_topo_perm_ce", "Text, permuted order"], ["txt_topo_recency_ce", "Text, recency tree"], ["img_mnist_sh_chi32_lr0.003", "MNIST χ=32"], ["img_fashion_sh_chi32_lr0.003", "Fashion χ=32"]].filter(o => STRUCT[o[0]]);
  if (!opts.length) return;
  let cur = opts[0][0], meas = "rank";
  function draw() {
    svg.selectAll("*").remove();
    const st = STRUCT[cur], W = 1100, H = 300, L = treeLayout(st, W, H);
    const val = pos => meas === "rank" ? st.eff_rank_c[pos] : (() => { const s = st.spectra_c[pos]; return Math.sqrt(s.reduce((a, b) => a + b * b, 0)); })();
    const vals = []; for (let i = 0; i < L.N - 1; i++) vals.push(val(st.pool_pos[i]));
    const vmax = d3.max(vals) || 1;
    const col = d3.scaleSequential(d3.interpolateRgb(css("--grid"), css("--accent"))).domain(meas === "rank" ? [1, vmax] : [0, vmax]);
    for (let i = 0; i < L.N - 1; i++) {
      const p = L.parent[i], v = val(st.pool_pos[i]);
      svg.append("line").attr("x1", L.X(i)).attr("y1", L.Y(i)).attr("x2", L.X(p)).attr("y2", L.Y(p)).attr("stroke", col(v)).attr("stroke-width", 2 + 5 * (meas === "rank" ? (v - 1) / Math.max(1e-9, vmax - 1) : v / vmax)).attr("stroke-linecap", "round")
        .on("pointermove", ev => showTip(ev, `<div class="l">${i < L.n ? "leaf bond (input " + (st.leaf_order[i] + 1) + ")" : "bond above node at height " + L.height[i]}</div><div class="v">eff. rank (centred) ${fmt(st.eff_rank_c[st.pool_pos[i]], 2)}</div><div class="l">‖s‖ = ${fmt(Math.sqrt(st.spectra_c[st.pool_pos[i]].reduce((a, b) => a + b * b, 0)), 3)}</div>`)).on("pointerleave", hideTip);
    }
    svg.append("circle").attr("cx", L.X(L.N - 1)).attr("cy", L.Y(L.N - 1)).attr("r", 6).attr("fill", css("--hot"));
    const isTxt = cur.startsWith("txt");
    if (isTxt) for (let i = 0; i < L.n; i++) svg.append("text").attr("x", L.X(i)).attr("y", H - 6).attr("text-anchor", "middle").attr("font-size", 11).attr("font-family", css("--font-mono"))
      .text("t−" + (16 - st.leaf_order[i]));
    svg.append("text").attr("x", 1090).attr("y", 18).attr("text-anchor", "end").attr("font-size", 12).text(meas === "rank" ? `edge colour/width: centred effective rank (max ${fmt(vmax, 1)})` : `edge colour/width: spectral weight ‖s‖ (max ${fmt(vmax, 2)})`);
  }
  seg(document.getElementById("tv-pick"), opts, cur, v => { cur = v; draw(); });
  seg(document.getElementById("tv-meas"), [["rank", "Effective rank"], ["weight", "Spectral weight"]], meas, v => { meas = v; draw(); });
  draw();
})();

// ---------------------------------------------------------------- position panels (text)
(function positions() {
  const host = document.getElementById("pos-panels"); if (!host) return;
  const main = STRUCT["txt_chi32_lr0.003_ce"]; if (!main) return;
  const n = main.n_leaves;
  const mk = (title, sub) => { const d = document.createElement("div"); d.className = "panel"; d.innerHTML = `<div class="ph">${title}</div><div class="legend">${sub}</div><div></div>`; host.appendChild(d); return d.lastChild; };
  const dist = i => n - i; // input position i (0 oldest) -> bytes back
  const variants = [["txt_mps_chi128_ce_lr0.001", "shared chain χ=128", css("--s1")], ["txt_chi32_lr0.003_ce", "balanced tree", css("--s4")], ["txt_chain_chi32_lr0.003_ce", "chain tree", css("--s5")], ["txt_topo_perm_ce", "permuted leaves", css("--s2")], ["txt_topo_recency_ce", "recency tree", css("--s7")]].filter(v => STRUCT[v[0]]);
  const h1 = mk("Model: extra bits per byte when one context byte is replaced by its mean", variants.map(v => `<span><i class="sw dot" style="background:${v[2]}"></i>${v[1]}</span>`).join(""));
  chart(h1, { series: variants.map(([k, l, c]) => ({ name: l, color: c, points: (STRUCT[k].ablation_bpb || STRUCT[k].ablation).map((a, i) => ({ x: dist(i), y: Math.max(a, 1e-4), label: `${dist(i)} bytes back` })) })),
    xlog: false, ylog: true, xlabel: "bytes back from the target", ylabel: "Δ bits per byte", height: 300, width: 420, xfmt: "d" });
  const mi = DATA.mi || [];
  const h2 = mk("Data: mutual information with the target", `<span><i class="sw dot" style="background:${css("--s2")}"></i>I(x<sub>t−k</sub>; x<sub>t</sub>) in bits, train set</span>`);
  chart(h2, { series: [{ name: "plug-in MI", color: css("--s2"), points: mi.map((v, i) => ({ x: i + 1, y: v, label: `k=${i + 1}` })) }], ylog: true, xlabel: "k (bytes back)", ylabel: "bits", height: 300, width: 420, xfmt: "d" });
  const lr = [], lrperm = [];
  for (let i = 0; i < n; i++) lr.push({ x: dist(main.leaf_order[i]), y: main.eff_rank_c[main.pool_pos[i]], label: `${dist(main.leaf_order[i])} bytes back` });
  const mp = STRUCT["txt_mps_chi128_ce_lr0.001"];
  const h3 = mk("Model: how many directions the state uses after each byte", `<span><i class="sw dot" style="background:${css("--s1")}"></i>shared chain χ=128 (PCA effective rank of the state)</span><span><i class="sw dot" style="background:${css("--s4")}"></i>balanced tree χ=32 (leaf bonds, centred spectrum)</span>`);
  const S3 = [{ name: "balanced tree leaf bond", color: css("--s4"), points: lr }];
  if (mp && mp.pca_eff_rank) S3.unshift({ name: "shared chain state", color: css("--s1"), points: mp.pca_eff_rank.map((v, t) => ({ x: n - t, y: v, label: `state after byte t−${n - t}` })) });
  chart(h3, { series: S3, xlabel: "state after the byte k back (k = 1: most recent)", ylabel: "effective rank", height: 300, width: 420, xfmt: "d", ylog: true });
})();

// ---------------------------------------------------------------- patch heatmap (images)
(function heat() {
  const host = document.getElementById("hm"); if (!host) return;
  const opts = [["img_mnist_sh_chi32_lr0.003", "MNIST"], ["img_fashion_sh_chi32_lr0.003", "Fashion"]].filter(o => STRUCT[o[0]]);
  if (!opts.length) return;
  let cur = opts[0][0];
  function draw() {
    host.innerHTML = "";
    const a = STRUCT[cur].ablation, S = 26, svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${8 * S + 120} ${8 * S + 4}`).attr("width", "100%").style("max-width", "380px");
    const vmax = d3.max(a), col = d3.scaleSequential(d3.interpolateRgb(css("--sunk"), css("--hot"))).domain([0, vmax]);
    a.forEach((v, i) => { const r = Math.floor(i / 8), c = i % 8;
      svg.append("rect").attr("x", c * S + 2).attr("y", r * S + 2).attr("width", S - 2).attr("height", S - 2).attr("rx", 3).attr("fill", col(Math.max(0, v)))
        .on("pointermove", ev => showTip(ev, `<div class="l">patch row ${r + 1}, col ${c + 1}</div><div class="v">ΔBrier ${fmt(v, 4)}</div>`)).on("pointerleave", hideTip); });
    const g = svg.append("g").attr("transform", `translate(${8 * S + 16},4)`);
    [0, 0.5, 1].forEach((f, i) => { g.append("rect").attr("x", 0).attr("y", i * 30).attr("width", 18).attr("height", 18).attr("rx", 3).attr("fill", col(f * vmax));
      g.append("text").attr("x", 26).attr("y", i * 30 + 13).attr("font-size", 11).text(fmt(f * vmax, 3)); });
  }
  seg(document.getElementById("hm-pick"), opts, cur, v => { cur = v; draw(); });
  draw();
})();

// ---------------------------------------------------------------- embedding scatter
(function emb() {
  const host = document.getElementById("emb"); if (!host) return;
  const opts = [["txt_chi32_lr0.003_ce", "χ=32"], ["txt_chi64_lr0.003_ce", "χ=64"], ["txt_chain_chi32_lr0.003_ce", "chain χ=32"]].filter(o => STRUCT[o[0]] && STRUCT[o[0]].leaf_coords);
  const vocab = DATA.vocab || []; if (!opts.length || !vocab.length) return;
  let cur = opts[0][0];
  const cls = ch => ch === "<eos>" ? ["end of story", css("--s8")] : ch === " " || ch === "\n" ? ["space / newline", css("--ink")] : /[aeiou]/.test(ch) ? ["vowel", css("--s2")] : /[a-z]/.test(ch) ? ["consonant", css("--s1")] : /[A-Z]/.test(ch) ? ["capital", css("--s7")] : /[0-9]/.test(ch) ? ["digit", css("--s4")] : ["punctuation / other", css("--s3")];
  function draw() {
    host.innerHTML = "";
    const Z = STRUCT[cur].leaf_coords, W = 460, H = 360, m = 24;
    const pts = Z.map((z, i) => ({ x: z[1], y: z[2], ch: vocab[i] })).filter(p => p.ch !== "<unk>");
    const x = d3.scaleLinear().domain(d3.extent(pts, p => p.x)).nice().range([m, W - m]), y = d3.scaleLinear().domain(d3.extent(pts, p => p.y)).nice().range([H - m, m]);
    const svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%");
    svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", m).attr("y2", H - m).attr("stroke", css("--grid"));
    svg.append("line").attr("y1", y(0)).attr("y2", y(0)).attr("x1", m).attr("x2", W - m).attr("stroke", css("--grid"));
    for (const p of pts) { const [lab, c] = cls(p.ch);
      svg.append("text").attr("x", x(p.x)).attr("y", y(p.y)).attr("text-anchor", "middle").attr("dominant-baseline", "middle").attr("font-family", css("--font-mono")).attr("font-size", 13).attr("fill", c)
        .text(p.ch === " " ? "␣" : p.ch === "\n" ? "↵" : p.ch === "<eos>" ? "◆" : p.ch)
        .on("pointermove", ev => showTip(ev, `<div class="v">${JSON.stringify(p.ch)}</div><div class="l">${lab}</div>`)).on("pointerleave", hideTip); }
    const leg = [...new Map(pts.map(p => cls(p.ch)).map(([l, c]) => [l, c])).entries()];
    const lg = document.createElement("div"); lg.className = "legend"; lg.innerHTML = leg.map(([l, c]) => `<span><i class="sw dot" style="background:${c}"></i>${l}</span>`).join(""); host.appendChild(lg);
  }
  seg(document.getElementById("em-pick"), opts, cur, v => { cur = v; draw(); });
  draw();
})();

// ---------------------------------------------------------------- rank over training
(function rankTime() {
  const host = document.getElementById("rt-panels"); if (!host) return;
  const RT = DATA.rank_time || {};
  const names = { "txt_chi32_lr0.003_ce": "Text balanced, init ×0.1", "txt_init0.3_ce": "×0.3", "txt_init1_ce": "×1", "txt_init_random_ce": "random init", "txt_chain_chi32_lr0.003_ce": "Text chain",
    "txt_chi32_lr0.003": "Text balanced, squared loss", "img_mnist_sh_chi32_lr0.003": "MNIST, squared loss", "img_fashion_sh_chi32_lr0.003": "Fashion, squared loss",
    "img_mnist_sh_chi32_lr0.003_ce": "MNIST, log-loss", "img_fashion_sh_chi32_lr0.003_ce": "Fashion, log-loss" };
  const opts = Object.keys(names).filter(k => RT[k]).map(k => [k, names[k]]);
  if (!opts.length) return;
  let cur = opts[0][0];
  function draw() {
    host.innerHTML = "";
    const R = RT[cur], levels = Object.keys(R[0].eff_rank_c_by_level).map(Number).sort((a, b) => a - b);
    const seq = d3.scaleSequential(d3.interpolateRgb(css("--s4"), css("--s7"))).domain([0, Math.max(1, levels.length - 1)]);
    const a = document.createElement("div"), b = document.createElement("div"); a.className = b.className = "panel"; host.append(a, b);
    a.innerHTML = '<div class="ph">Centred effective rank by height in the tree</div><div class="legend"></div><div></div>';
    legend(a.children[1], levels.map((L, i) => [seq(i), L === 0 ? "leaf bonds" : `height ${L}`, false]));
    chart(a.children[2], { series: levels.map((L, i) => ({ name: L === 0 ? "leaf bonds" : `height ${L}`, color: seq(i), points: R.map(r => ({ x: Math.max(r.step, 10), y: r.eff_rank_c_by_level[L], label: `step ${r.step}` })) })),
      xlog: true, xlabel: "training step (step 0 plotted at 10)", ylabel: "mean effective rank", height: 260 });
    const tm = "Brier";
    b.innerHTML = `<div class="ph">Val ${tm}, full and with every bond truncated to k</div><div class="legend"></div><div></div>`;
    const ks = Object.keys(R[R.length - 1].trunc || {}).map(Number);
    const kc = d3.scaleSequential(d3.interpolateRgb(css("--s2"), css("--s5"))).domain([0, Math.max(1, ks.length - 1)]);
    const S = [{ name: "full model", color: css("--ink"), points: R.map(r => ({ x: Math.max(r.step, 10), y: r.brier, label: `step ${r.step}` })) }]
      .concat(ks.map((k, i) => ({ name: `k=${k}`, color: kc(i), width: 1.5, r: 3, points: R.map(r => ({ x: Math.max(r.step, 10), y: r.trunc[k], label: `step ${r.step}` })) })));
    legend(b.children[1], S.map(s => [s.color, s.name, false]));
    chart(b.children[2], { series: S, xlog: true, ylog: true, xlabel: "training step", ylabel: "val " + tm, height: 260 });
  }
  seg(document.getElementById("rt-pick"), opts, cur, v => { cur = v; draw(); });
  draw();
})();

// ---------------------------------------------------------------- live models
const MODELS = {};
document.querySelectorAll("script[data-weights]").forEach(s => { try { const meta = JSON.parse(s.textContent); MODELS[s.dataset.weights] = TTN.load(meta, meta.b64); } catch (e) { console.error(e); } });
function verify(model) {
  const fx = model.meta.fixtures; let maxAbs = 0, maxRef = 0, agree = 0;
  fx.x.forEach((x, i) => { const out = model.meta.kind === "text" ? TTN.contract(model, TTN.leafStatesText(model, x)) : TTN.classify(model, Float64Array.from(x.flat()));
    let am = 0, ar = 0; for (let c = 0; c < out.length; c++) { maxAbs = Math.max(maxAbs, Math.abs(out[c] - fx.out[i][c])); maxRef = Math.max(maxRef, Math.abs(fx.out[i][c])); if (out[c] > out[am]) am = c; if (fx.out[i][c] > fx.out[i][ar]) ar = c; }
    agree += am === ar; });
  return `In-page check against the JAX model on ${fx.x.length} held-out inputs: max relative output error ${(maxAbs / maxRef).toExponential(1)}, argmax agreement ${agree}/${fx.x.length}.`;
}

(function textLab() {
  const keys = Object.keys(MODELS).filter(k => MODELS[k].meta.kind === "text");
  const sel = document.getElementById("t-model"); if (!keys.length) { document.getElementById("t-out").textContent = "(text model not exported yet)"; return; }
  keys.forEach(k => { const o = document.createElement("option"); o.value = k; o.textContent = MODELS[k].meta.label || k; sel.appendChild(o); });
  const prompt = document.getElementById("t-prompt"), out = document.getElementById("t-out"), temp = document.getElementById("t-temp"), topk = document.getElementById("t-topk");
  let gen = [], busy = false, seed = 12345;
  const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
  const M = () => MODELS[sel.value];
  const vocabChar = (m, i) => i === 0 ? "◆" : i === 1 ? "?" : (() => { const b = m.meta.bytes[i - 2]; return b === 32 ? "␣" : b === 10 ? "↵" : b < 128 ? String.fromCharCode(b) : "0x" + b.toString(16); })();
  function render(fast) {
    const m = M(); const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    out.innerHTML = esc(prompt.value) + '<span class="gen">' + esc(TTN.decodeIds(m, gen)) + "</span>";
    out.scrollTop = out.scrollHeight;
    const ids = TTN.encodeText(m, prompt.value).concat(gen);
    const { p } = TTN.nextProbs(m, ids);
    const top = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 10);
    document.getElementById("t-bars").innerHTML = top.map(([v, i]) => `<div class="r"><span>${vocabChar(m, i)}</span><span><i class="b" style="display:block;width:${(100 * v / top[0][0]).toFixed(1)}%"></i></span><span class="n">${(100 * v).toFixed(1)}%</span></div>`).join("");
    // context sensitivity: drop in probability of the top prediction when each leaf is replaced by its mean
    if (fast) return;
    const ctx = TTN.contextIds(m, ids), H = TTN.leafStatesText(m, ctx), base = TTN.contract(m, H), k0 = top[0][1];
    const abl = TTN.ablate(m, H).map(f => TTN.toProbs(m, f)[k0]);
    const pb = top[0][0], drops = abl.map(q => Math.max(0, pb - q)), dm = Math.max(1e-9, ...drops);
    document.getElementById("t-ctx").innerHTML = ctx.map((id, i) => { const a = drops[i] / dm;
      return `<div title="drop in p(top) ${(100 * drops[i]).toFixed(1)} pts" style="background:color-mix(in srgb, var(--accent) ${(a * 85).toFixed(0)}%, var(--surface));color:${a > 0.55 ? "var(--surface)" : "var(--ink)"}">${vocabChar(m, id)}</div>`; }).join("");
  }
  function step() { const m = M(), ids = TTN.encodeText(m, prompt.value).concat(gen); const { p } = TTN.nextProbs(m, ids); gen.push(TTN.sample(p, +temp.value, +topk.value, rnd)); }
  document.getElementById("t-step").onclick = () => { step(); render(); };
  document.getElementById("t-reset").onclick = () => { gen = []; render(); };
  document.getElementById("t-gen").onclick = () => { if (busy) return; busy = true; let left = 300; const btn = document.getElementById("t-gen"); btn.disabled = true;
    const per = M().meta.chi >= 256 ? 2 : 6;
    const tick = () => { for (let j = 0; j < per && left > 0; j++, left--) step(); render(left > 0); if (left > 0) requestAnimationFrame(tick); else { busy = false; btn.disabled = false; } }; tick(); };
  temp.oninput = () => { document.getElementById("t-temp-v").textContent = (+temp.value).toFixed(2); };
  prompt.oninput = () => { gen = []; render(); };
  sel.onchange = () => { gen = []; render(); document.getElementById("t-verified").textContent = verify(M()); };
  render(); document.getElementById("t-verified").textContent = verify(M());
})();

(function imageLab() {
  const keys = Object.keys(MODELS).filter(k => MODELS[k].meta.kind === "image"); if (!keys.length) return;
  const NAMES = { mnist: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"], fashion: ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"] };
  let ds = keys.find(k => k.startsWith("mnist")) ? "mnist" : "fashion";
  const model = () => MODELS[keys.find(k => k.startsWith(ds))];
  const draw = document.getElementById("draw"), dctx = draw.getContext("2d"), prev = document.getElementById("prev"), pctx = prev.getContext("2d");
  let X28 = new Float64Array(784), source = "drawing";
  function clear() { dctx.fillStyle = "#000"; dctx.fillRect(0, 0, 224, 224); X28 = new Float64Array(784); source = "drawing"; update(); }
  let drawing = false, last = null;
  const pos = ev => { const r = draw.getBoundingClientRect(); return [(ev.clientX - r.left) * 224 / r.width, (ev.clientY - r.top) * 224 / r.height]; };
  draw.addEventListener("pointerdown", ev => { drawing = true; last = pos(ev); draw.setPointerCapture(ev.pointerId); source = "drawing"; });
  draw.addEventListener("pointermove", ev => { if (!drawing) return; const p = pos(ev); dctx.strokeStyle = "#fff"; dctx.lineWidth = 17; dctx.lineCap = "round"; dctx.beginPath(); dctx.moveTo(...last); dctx.lineTo(...p); dctx.stroke(); last = p; fromCanvas(draw, true); });
  draw.addEventListener("pointerup", () => { drawing = false; });
  // MNIST-style preprocessing: bbox -> fit 20x20 -> centre of mass at (14,14) in 28x28; Fashion: fit 28x28 keeping aspect
  function fromCanvas(src, digitStyle) {
    const w = src.width, h = src.height, c = document.createElement("canvas"); c.width = w; c.height = h; const cx = c.getContext("2d"); cx.drawImage(src, 0, 0);
    const d = cx.getImageData(0, 0, w, h).data, g = new Float64Array(w * h);
    for (let i = 0; i < w * h; i++) g[i] = (0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]) / 255;
    let border = 0, nb = 0; for (let x = 0; x < w; x++) { border += g[x] + g[(h - 1) * w + x]; nb += 2; } for (let y = 0; y < h; y++) { border += g[y * w] + g[y * w + w - 1]; nb += 2; }
    if (border / nb > 0.5) for (let i = 0; i < g.length; i++) g[i] = 1 - g[i];
    let x0 = w, x1 = -1, y0 = h, y1 = -1; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (g[y * w + x] > 0.15) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    if (x1 < 0) { X28 = new Float64Array(784); update(); return; }
    const gc = document.createElement("canvas"); gc.width = w; gc.height = h; const gx = gc.getContext("2d"), im = gx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) { const v = Math.round(255 * g[i]); im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = v; im.data[4 * i + 3] = 255; } gx.putImageData(im, 0, 0);
    const box = digitStyle ? 20 : 28, bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = box / Math.max(bw, bh), tw = Math.max(1, Math.round(bw * s)), th = Math.max(1, Math.round(bh * s));
    const t = document.createElement("canvas"); t.width = 28; t.height = 28; const tx = t.getContext("2d"); tx.fillStyle = "#000"; tx.fillRect(0, 0, 28, 28); tx.imageSmoothingQuality = "high";
    let ox = Math.round((28 - tw) / 2), oy = Math.round((28 - th) / 2); tx.drawImage(gc, x0, y0, bw, bh, ox, oy, tw, th);
    let a = tx.getImageData(0, 0, 28, 28).data, v = new Float64Array(784); for (let i = 0; i < 784; i++) v[i] = a[4 * i] / 255;
    if (digitStyle) { let sx = 0, sy = 0, sm = 0; for (let i = 0; i < 784; i++) { sx += (i % 28) * v[i]; sy += Math.floor(i / 28) * v[i]; sm += v[i]; }
      const dx = Math.round(14 - sx / sm), dy = Math.round(14 - sy / sm); const u = new Float64Array(784);
      for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) { const xx = x - dx, yy = y - dy; if (xx >= 0 && xx < 28 && yy >= 0 && yy < 28) u[y * 28 + x] = v[yy * 28 + xx]; } v = u; }
    const mx = Math.max(...v); if (mx > 0) for (let i = 0; i < 784; i++) v[i] = Math.min(1, v[i] / mx);
    X28 = v; update();
  }
  function update() {
    const m = model(), X = new Float64Array(1024); for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) X[(y + 2) * 32 + x + 2] = X28[y * 28 + x];
    const H = TTN.leafStatesLinear(m, TTN.patchFeatures(X)), f = TTN.contract(m, H); let k0 = 0; for (let c = 1; c < 10; c++) if (f[c] > f[k0]) k0 = c;
    const P = TTN.toProbs(m, f), abl = TTN.ablate(m, H).map(o => Math.max(0, P[k0] - TTN.toProbs(m, o)[k0])), am = Math.max(1e-9, ...abl);
    const im = pctx.createImageData(28, 28);
    for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) { const v = X28[y * 28 + x], pr = Math.floor((y + 2) / 4), pc = Math.floor((x + 2) / 4), a = abl[pr * 8 + pc] / am, i = 4 * (y * 28 + x);
      im.data[i] = Math.min(255, 255 * v + 150 * a); im.data[i + 1] = Math.min(255, 255 * v + 70 * a); im.data[i + 2] = Math.min(255, 255 * v); im.data[i + 3] = 255; }
    pctx.putImageData(im, 0, 0);
    const mx = Math.max(...P, 1e-9);
    document.getElementById("i-bars").innerHTML = P.map((v, c) => `<div class="r"><span style="${c === k0 ? "font-weight:600;color:var(--ink)" : ""}">${NAMES[ds][c]}</span><span><i class="b" style="display:block;width:${Math.max(0, 100 * v / mx).toFixed(1)}%;${c === k0 ? "background:var(--hot)" : ""}"></i></span><span class="n">${(100 * v).toFixed(1)}%</span></div>`).join("");
    document.getElementById("i-note").textContent = source === "test" ? "A real held-out test image." : X28.some(v => v > 0) ? "Your input after MNIST-style preprocessing. Hand drawings and photos are out of distribution, so expect more mistakes than on test images." : "Draw something, upload an image, or pick a random test image.";
  }
  function randomTest() {
    const G = (DATA.gallery || {})[(DATA.demo_gallery || {})[ds]]; if (!G) return;
    const pool = G.random.concat(G.errors), e = pool[Math.floor(Math.random() * pool.length)];
    X28 = Float64Array.from(e.x, v => v / 255); source = "test";
    const im = dctx.createImageData(224, 224); for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) { const v = e.x[Math.floor(y / 8) * 28 + Math.floor(x / 8)], i = 4 * (y * 224 + x); im.data[i] = im.data[i + 1] = im.data[i + 2] = v; im.data[i + 3] = 255; }
    dctx.putImageData(im, 0, 0); update();
  }
  document.getElementById("i-clear").onclick = clear;
  document.getElementById("i-rand").onclick = randomTest;
  document.getElementById("i-file").onchange = ev => { const f = ev.target.files[0]; if (!f) return; const img = new Image(); img.onload = () => {
    const c = document.createElement("canvas"), s = 224 / Math.max(img.width, img.height); c.width = Math.round(img.width * s); c.height = Math.round(img.height * s); c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    dctx.fillStyle = "#000"; dctx.fillRect(0, 0, 224, 224); dctx.drawImage(c, (224 - c.width) / 2, (224 - c.height) / 2); source = "upload"; fromCanvas(c, ds === "mnist"); URL.revokeObjectURL(img.src); }; img.src = URL.createObjectURL(f); };
  seg(document.getElementById("i-ds"), [["mnist", "MNIST"], ["fashion", "Fashion-MNIST"]].filter(([d]) => keys.some(k => k.startsWith(d))), ds, v => { ds = v; document.getElementById("i-verified").textContent = verify(model()); randomTest(); });
  document.getElementById("i-verified").textContent = verify(model());
  clear(); randomTest();
})();

// ---------------------------------------------------------------- samples + gallery
(function samples() {
  const S = DATA.samples || {}, NG = DATA.ngram_samples;
  const opts = Object.keys(S).map(k => [k, (DATA.sample_labels || {})[k] || k]);
  if (NG) opts.push(["ngram", `${NG.best_K}-gram`]);
  if (!opts.length) return;
  const el = document.getElementById("s-out"); const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  const show = k => { const L = k === "ngram" ? NG.samples : S[k];
    el.innerHTML = L.map(s => `<div><div class="h">Prompt “${esc(s.prompt)}”, temperature 1</div><div class="s">${esc(s.prompt)}<b>${esc(s.text.slice(s.prompt.length))}</b></div></div>`).join(""); };
  const def = opts.find(o => o[0] === "txt_mps_chi128_ce_lr0.001") ? "txt_mps_chi128_ce_lr0.001" : opts[0][0];
  seg(document.getElementById("s-pick"), opts, def, show); show(def);
})();
(function gallery() {
  const G = DATA.gallery || {}; const NAMES = { mnist: [..."0123456789"], fashion: ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"] };
  const opts = [[(DATA.demo_gallery || {}).mnist, "MNIST"], [(DATA.demo_gallery || {}).fashion, "Fashion"]].filter(o => G[o[0]]); if (!opts.length) return;
  const el = document.getElementById("g-out");
  const show = k => { const ds = k.includes("fashion") ? "fashion" : "mnist"; el.innerHTML = "";
    for (const e of G[k].errors) { const f = document.createElement("figure"), c = document.createElement("canvas"); c.width = c.height = 28; const cx = c.getContext("2d"), im = cx.createImageData(28, 28);
      e.x.forEach((v, i) => { im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = v; im.data[4 * i + 3] = 255; }); cx.putImageData(im, 0, 0);
      const cap = document.createElement("figcaption"); cap.innerHTML = `<span class="bad">${NAMES[ds][e.pred]}</span> · true ${NAMES[ds][e.y]}`; f.append(c, cap); el.appendChild(f); } };
  seg(document.getElementById("g-pick"), opts, opts[0][0], show); show(opts[0][0]);
})();

// ---------------------------------------------------------------- hero tree (live prediction on "Once upon a time")
(function hero() {
  const svg = d3.select("#hero-tree"), W = 340, H = 190, n = 16, text = "Once upon a time";
  const m = MODELS.txtce128 || Object.values(MODELS).find(x => x.meta.kind === "text");
  const x0 = 14, x1 = 300, X = i => x0 + i * (x1 - x0) / (n - 1), yLeaf = H - 26, yCore = 92;
  const mp = STRUCT["txt_mps_chi128_ce_lr0.001"], ab = mp && mp.ablation_bpb, amax = ab ? Math.max(...ab) : 1;
  for (let i = 0; i < n; i++) {
    const w = ab ? Math.max(0.12, Math.sqrt(Math.max(0, ab[i]) / amax)) : 0.5;
    svg.append("line").attr("x1", X(i)).attr("y1", yLeaf - 12).attr("x2", X(i)).attr("y2", yCore).attr("stroke", css("--accent")).attr("stroke-opacity", 0.2 + 0.8 * w).attr("stroke-width", 1 + 2.5 * w);
    if (i < n - 1) svg.append("line").attr("x1", X(i)).attr("y1", yCore).attr("x2", X(i + 1)).attr("y2", yCore).attr("stroke", css("--accent")).attr("stroke-width", 3).attr("stroke-linecap", "round");
    svg.append("rect").attr("x", X(i) - 4.5).attr("y", yCore - 4.5).attr("width", 9).attr("height", 9).attr("rx", 2).attr("fill", css("--surface")).attr("stroke", css("--accent")).attr("stroke-width", 1.6);
    svg.append("text").attr("x", X(i)).attr("y", H - 8).attr("text-anchor", "middle").attr("font-family", css("--font-mono")).attr("font-size", 12).attr("fill", css("--ink")).text(text[i] === " " ? "␣" : text[i]);
  }
  svg.append("line").attr("x1", X(n - 1)).attr("y1", yCore).attr("x2", X(n - 1) + 22).attr("y2", yCore - 40).attr("stroke", css("--accent")).attr("stroke-width", 3);
  let pred = "?", pp = 0;
  if (m) { const { p } = TTN.nextProbs(m, TTN.encodeText(m, text)); let k = 0; p.forEach((v, i) => { if (v > p[k]) k = i; }); const b = m.meta.bytes[k - 2]; pred = b === 32 ? "␣" : String.fromCharCode(b); pp = p[k]; }
  const cx = X(n - 1) + 22, cy = yCore - 40;
  svg.append("circle").attr("cx", cx).attr("cy", cy).attr("r", 11).attr("fill", css("--hot"));
  svg.append("text").attr("x", cx).attr("y", cy + 4.5).attr("text-anchor", "middle").attr("font-family", css("--font-mono")).attr("font-size", 15).attr("font-weight", 600).attr("fill", css("--surface")).text(pred);
  svg.append("text").attr("x", cx - 16).attr("y", cy + 4).attr("text-anchor", "end").attr("font-size", 11).attr("fill", css("--ink-3")).text(`next byte, computed live: “${pred}” ${(100 * pp).toFixed(0)}%`);
  svg.append("text").attr("x", x0).attr("y", yCore - 14).attr("font-size", 11).attr("fill", css("--ink-3")).text("one shared core per byte →");
})();
})();
