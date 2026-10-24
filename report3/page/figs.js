/* Figures for the slow-regime evidence page. Inline SVG, drawn at the container's pixel width (re-drawn on resize), colours from
   CSS tokens (var(--...)) so light and dark themes both work. DATA is inlined by assemble.py. */
(function () {
  const D = window.SLOW_DATA;
  const NS = "http://www.w3.org/2000/svg";
  const css = (n) => `var(--${n})`;
  const KCOL = (k) => css("k" + k);
  const fmtK = (v) => {
    if (v >= 1e6) return (v / 1e6).toFixed(v % 1e6 ? 1 : 0).replace(/\.0$/, "") + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(v % 1e3 ? 1 : 0).replace(/\.0$/, "") + "k";
    return String(+v.toPrecision(3));
  };
  const fmtSteps = (v) => (v >= 1e6 ? (v / 1e6).toFixed(2).replace(/0$/, "") + "M" : v >= 1e4 ? Math.round(v / 1e3) + "k" : v >= 1e3 ? (v / 1e3).toFixed(1) + "k" : Math.round(v) + "");
  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, attrs) {
    const t = el("text", Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }
  function logTicks(lo, hi) {
    const out = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      for (const m of [1, 2, 5]) {
        const v = m * Math.pow(10, e);
        if (v >= lo * 0.999 && v <= hi * 1.001) out.push({ v, major: m === 1 });
      }
    }
    return out;
  }
  function linTicks(lo, hi, n) {
    const span = hi - lo, raw = span / (n || 5), p = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => span / s <= (n || 5) + 0.5);
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push({ v: +v.toFixed(10), major: true });
    return out;
  }

  const TIP = document.createElement("div");
  TIP.className = "tip";
  TIP.style.display = "none";
  document.body.appendChild(TIP);

  /* A line/point chart. o = {x:{min,max,log,label,fmt}, y:{min,max,log,label,fmt}, series:[{name,x,y,color,dash,width,points,
     open,label,labelAt}], refs:[{y|x|pts, color, dash, label, labelX}], notes:[{x,y,text,anchor,dy}], height, legend:true} */
  function chart(host, o) {
    const W = Math.max(260, host.clientWidth);
    const H = o.height || Math.round(Math.min(330, Math.max(220, W * 0.58)));
    const m = Object.assign({ l: 50, r: 16, t: 12, b: 42 }, o.margin || {});
    if (W < 420) m.r = Math.min(m.r, 40);
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const sx = scale(o.x, 0, pw), sy = scale(o.y, ph, 0);
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || "" });
    const g = el("g", { transform: `translate(${m.l},${m.t})` }, svg);
    // grid + axes
    const xt = o.x.ticks || (o.x.log ? logTicks(o.x.min, o.x.max) : linTicks(o.x.min, o.x.max, o.x.n || 5));
    const yt = o.y.ticks || (o.y.log ? logTicks(o.y.min, o.y.max) : linTicks(o.y.min, o.y.max, o.y.n || 5));
    const gx = el("g", { class: "axis" }, g), gy = el("g", { class: "axis" }, g);
    const narrow = W < 480;
    yt.forEach((t) => {
      const y = sy(t.v);
      el("line", { x1: 0, x2: pw, y1: y, y2: y, class: "grid" }, gy);
      if (t.major || !o.y.log) txt(gy, -7, y + 4, (o.y.fmt || fmtK)(t.v), { "text-anchor": "end", class: "tick" });
    });
    xt.forEach((t) => {
      const x = sx(t.v);
      if (o.x.log && !t.major && narrow) return;
      el("line", { x1: x, x2: x, y1: ph, y2: ph + 4, class: "tickline" }, gx);
      if (t.major || !narrow) txt(gx, x, ph + 17, (o.x.fmt || fmtK)(t.v), { "text-anchor": "middle", class: "tick" + (t.major ? "" : " minor") });
    });
    el("line", { x1: 0, x2: pw, y1: ph, y2: ph, class: "baseline" }, g);
    if (o.x.label) txt(g, pw / 2, ph + 35, o.x.label, { "text-anchor": "middle", class: "axlab" });
    if (o.y.label) txt(g, -m.l + 12, -2, "", {}), txt(svg, 4, 10, "", {});
    if (o.y.label) {
      const t = txt(g, 0, 0, o.y.label, { class: "axlab", "text-anchor": "middle", transform: `translate(${-m.l + 13},${ph / 2}) rotate(-90)` });
    }
    const clipId = "c" + Math.random().toString(36).slice(2);
    const cp = el("clipPath", { id: clipId }, svg);
    el("rect", { x: -4, y: -4, width: pw + 8, height: ph + 8 }, cp);
    const gd = el("g", { "clip-path": `url(#${clipId})` }, g);
    // reference lines
    (o.refs || []).forEach((r) => {
      let d;
      if (r.y !== undefined) d = `M0,${sy(r.y)}H${pw}`;
      else if (r.x !== undefined) d = `M${sx(r.x)},0V${ph}`;
      else d = "M" + r.pts.map((p) => `${sx(p[0])},${sy(p[1])}`).join("L");
      el("path", { d, class: "ref", stroke: r.color || css("ref"), "stroke-dasharray": r.dash === undefined ? "5 4" : r.dash, fill: "none", "stroke-width": r.width || 1.3 }, gd);
      if (r.label) {
        const lx = r.labelX !== undefined ? sx(r.labelX) : r.x !== undefined ? sx(r.x) + 5 : pw - 4;
        const ly = r.labelY !== undefined ? sy(r.labelY) : r.y !== undefined ? sy(r.y) - 6 : 12;
        txt(g, lx, ly + (r.dy || 0), r.label, { "text-anchor": r.anchor || (r.x !== undefined ? "start" : "end"), class: "reflab" });
      }
    });
    if (o.band) o.band.forEach((b) => el("rect", { x: sx(b[0]), y: 0, width: sx(b[1]) - sx(b[0]), height: ph, class: "band" }, gd));
    // series
    const live = [], endLabels = [];
    o.series.forEach((s) => {
      const pts = [];
      for (let i = 0; i < s.x.length; i++) {
        const xv = s.x[i], yv = s.y[i];
        if (yv === null || yv === undefined || !isFinite(yv) || (o.y.log && yv <= 0) || (o.x.log && xv <= 0)) { pts.push(null); continue; }
        pts.push([sx(xv), sy(yv), xv, yv]);
      }
      if (!s.points || s.line) {
        let d = "", pen = false;
        pts.forEach((p) => { if (!p) { pen = false; return; } d += (pen ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1); pen = true; });
        el("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || "", "stroke-linejoin": "round", "stroke-linecap": "round", opacity: s.opacity || 1 }, gd);
      }
      if (s.points) pts.forEach((p) => {
        if (!p) return;
        const rr = s.r || 4.5;
        if (s.tri) el("path", { d: `M${p[0]},${p[1] - rr - 2}L${p[0] + rr + 1},${p[1] + rr}L${p[0] - rr - 1},${p[1] + rr}Z`, fill: css("surface"), stroke: s.color, "stroke-width": 2 }, g);
        else el("circle", { cx: p[0], cy: p[1], r: rr, fill: s.open ? css("surface") : s.color, stroke: s.open ? s.color : css("surface"), "stroke-width": s.open ? 2 : 1.5 }, g);
      });
      (s.marks || []).forEach((mk) => el("circle", { cx: sx(mk[0]), cy: sy(mk[1]), r: 4, fill: s.color, stroke: css("surface"), "stroke-width": 1.5 }, g));
      if (s.label) {
        const last = s.labelAt ? [sx(s.labelAt[0]), sy(s.labelAt[1])] : pts.filter(Boolean).slice(-1)[0];
        if (last) endLabels.push({ x: last[0] + (s.labelDx === undefined ? 6 : s.labelDx), y: last[1] + (s.labelDy || 4), s, fixed: !!s.labelAt });
      }
      if (!s.noTip) live.push({ s, pts });
    });
    // end labels: push apart vertically so they never overlap (min 12 px)
    const free = endLabels.filter((l) => !l.fixed).sort((a, b) => a.y - b.y);
    for (let i = 1; i < free.length; i++) if (free[i].y - free[i - 1].y < 12) free[i].y = free[i - 1].y + 12;
    endLabels.forEach((l) => txt(g, l.x, l.y, l.s.label, { class: "slab", "text-anchor": l.s.labelAnchor || "start" }));
    (o.notes || []).forEach((n) => txt(g, sx(n.x) + (n.dx || 0), sy(n.y) + (n.dy || 0), n.text, { class: "note-t", "text-anchor": n.anchor || "start" }));
    // hover: crosshair at nearest x, values of every series
    const cross = el("line", { y1: 0, y2: ph, class: "cross", visibility: "hidden" }, g);
    const hit = el("rect", { x: 0, y: 0, width: pw, height: ph, fill: "transparent" }, g);
    const fx = o.tipX || ((v) => fmtSteps(v) + " steps"), fy = o.tipY || ((v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toPrecision(2)));
    function move(ev) {
      const r = svg.getBoundingClientRect();
      const px = (ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left - m.l;
      const rows = [];
      let bx = null;
      live.forEach(({ s, pts }) => {
        let best = null;
        pts.forEach((p) => { if (p && (!best || Math.abs(p[0] - px) < Math.abs(best[0] - px))) best = p; });
        if (best && Math.abs(best[0] - px) < 40) { rows.push([s, best]); if (bx === null || Math.abs(best[0] - px) < Math.abs(bx - px)) bx = best[0]; }
      });
      if (!rows.length) { leave(); return; }
      cross.setAttribute("x1", bx); cross.setAttribute("x2", bx); cross.setAttribute("visibility", "visible");
      TIP.innerHTML = `<div class="l">${fx(rows[0][1][2])}</div>` + rows.map(([s, p]) => `<div><span class="sw" style="background:${s.color}"></span>${s.name}: <span class="v">${fy(p[3], s)}</span>${Math.abs(p[2] - rows[0][1][2]) / rows[0][1][2] > 0.02 ? ` <span class="l">(at ${fmtSteps(p[2])})</span>` : ""}</div>`).join("");
      TIP.style.display = "block";
      const cx = (ev.touches ? ev.touches[0].clientX : ev.clientX), cy = (ev.touches ? ev.touches[0].clientY : ev.clientY);
      const tw = TIP.offsetWidth;
      TIP.style.left = Math.min(window.innerWidth - tw - 8, cx + 14) + "px";
      TIP.style.top = cy + 14 + "px";
    }
    function leave() { cross.setAttribute("visibility", "hidden"); TIP.style.display = "none"; }
    hit.addEventListener("mousemove", move); hit.addEventListener("mouseleave", leave);
    hit.addEventListener("touchstart", move, { passive: true }); hit.addEventListener("touchend", leave);
    host.innerHTML = "";
    if (o.title) { const h = document.createElement("div"); h.className = "ph"; h.innerHTML = o.title; host.appendChild(h); }
    host.appendChild(svg);
    if (o.legend) {
      const lg = document.createElement("div"); lg.className = "legend";
      lg.innerHTML = o.legend.map((it) => `<span><span class="sw${it.dot ? " dot" : ""}${it.dash ? " dash" : ""}" style="${it.dash ? `border-top:2px dashed ${it.color};background:none` : `background:${it.color}`}"></span><span>${it.name}</span></span>`).join("");
      host.appendChild(lg);
    }
  }
  function scale(ax, a, b) {
    if (ax.log) { const l0 = Math.log10(ax.min), l1 = Math.log10(ax.max); return (v) => a + (Math.log10(v) - l0) / (l1 - l0) * (b - a); }
    return (v) => a + (v - ax.min) / (ax.max - ax.min) * (b - a);
  }
  const STEP_AX = (min, max) => ({ min, max, log: true, label: "training steps (log scale)", fmt: fmtK });
  const col = (arr, j) => arr[j];
  const finalOf = (y) => { const v = y.filter((q) => q !== null).slice(-3); return v.reduce((a, b) => a + b, 0) / v.length; };
  const tAt = (x, y, lev) => { for (let i = 1; i < y.length; i++) if (y[i] !== null && y[i] >= lev && y[i - 1] !== null) { const f = (lev - y[i - 1]) / (y[i] - y[i - 1]); return Math.exp(Math.log(x[i - 1]) + f * (Math.log(x[i]) - Math.log(x[i - 1]))); } return null; };

  const FIGS = {
    phen(host) {
      host.classList.add("two");
      host.innerHTML = '<div class="panel"><div class="sub-l"></div><div class="sub-e"></div></div><div class="panel"><div class="sub-g"></div></div>';
      const b = D.ts_ell.base.ell, L = D.ts.loss;
      // loss strip
      chart(host.querySelector(".sub-l"), {
        title: "Loss (bits per byte)", height: 120, margin: { b: 22, t: 8 },
        x: Object.assign(STEP_AX(1000, 1.3e6), { label: "" }), y: { min: 1, max: 7, ticks: [{ v: 2, major: 1 }, { v: 4, major: 1 }, { v: 6, major: 1 }], fmt: (v) => v },
        refs: [{ x: 8000, color: css("ink-3"), dash: "2 3", label: "first escape (8k)", labelY: 4.4 }],
        series: [{ name: "loss", x: L[0], y: L[1], color: css("ink-2"), width: 2 }], tipY: (v) => v.toFixed(2) + " bits",
      });
      // memory length with log-t fit from 40k
      const sl = D.ts_ell.base.slope;  // reported log-t fit slope from 40k on (bytes per decade)
      const xs = [], ys = [];
      b[0].forEach((x, i) => { if (x >= 4e4 && b[1][i] !== null) { xs.push(Math.log10(x)); ys.push(b[1][i]); } });
      const mx = xs.reduce((a, c) => a + c, 0) / xs.length, my = ys.reduce((a, c) => a + c, 0) / ys.length;
      const fit = (t) => my + sl * (Math.log10(t) - mx);
      chart(host.querySelector(".sub-e"), {
        title: "Memory length ℓ (bytes)", height: 230,
        x: STEP_AX(1000, 1.3e6), y: { min: 0, max: 5, n: 5, fmt: (v) => v },
        refs: [{ x: 8000, color: css("ink-3"), dash: "2 3" }, { pts: [[3e4, fit(3e4)], [1.3e6, fit(1.3e6)]], color: css("hot"), dash: "7 4", width: 2.2, label: `dashed: log-t fit, +${sl.toFixed(2)} bytes per decade`, labelX: 1.25e6, labelY: fit(1.25e6) - 1.7, anchor: "end" }],
        series: [{ name: "ℓ", x: b[0], y: b[1], color: css("s1"), width: 1.6, opacity: 0.9 }, { name: "fit", x: [3e4, 1.3e6], y: [fit(3e4), fit(1.3e6)], color: css("hot"), dash: "7 4", width: 2.2, noTip: true }], tipY: (v) => v.toFixed(2) + " bytes",
      });
      // normalised long-range information per k
      const G = D.ts.gain, KS = D.ts.KS;
      const ser = KS.map((k, j) => {
        const y = G[j + 1], f = finalOf(y), yn = y.map((v) => v / f);
        const t5 = D.ts.t50[String(k)];
        return { name: `k = ${k}`, x: G[0], y: yn, color: KCOL(j + 1), width: 2, marks: t5 ? [[t5, 0.5]] : [], t5, k };
      });
      chart(host.querySelector(".sub-g"), {
        title: "Long-range information I<sub>&gt;k</sub>, as a fraction of its final value", height: 372, margin: { r: 44 },
        x: STEP_AX(5000, 4e5), y: { min: -0.12, max: 1.08, ticks: [0, 0.25, 0.5, 0.75, 1].map((v) => ({ v, major: 1 })), fmt: (v) => v },
        refs: [{ y: 0.5, color: css("ink-3"), dash: "1 4", label: "half of final", labelX: 5400, anchor: "start" }],
        notes: [{ x: 9500, y: 0.5, text: "k =", anchor: "end", dy: 21 }].concat(ser.map((s) => ({ x: s.t5, y: 0.5, text: String(s.k), anchor: "middle", dy: 21 }))),
        series: ser, tipY: (v) => v.toFixed(2),
        legend: [{ name: "dot = halfway time t<sub>50</sub>(k), numbered by k (light → dark = short → long range)", color: css("ink-2"), dot: 1 }],
      });
    },
    gdsgd(host) {
      const A = D.gdsgd.gd.frac, B = D.gdsgd.sgd.frac;
      const ser = [];
      [1, 3, 5, 7].forEach((j) => {
        ser.push({ name: `k=${j} exact GD`, x: A[0], y: A[j], color: KCOL(j), width: 3, label: `k=${j}` });
        ser.push({ name: `k=${j} SGD`, x: B[0], y: B[j], color: css("s2"), width: 1.6, dash: "4 4" });
      });
      chart(host, {
        height: 330, margin: { r: 44 },
        x: Object.assign(STEP_AX(1000, 4e5), { ticks: [1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 4e5].map((v) => ({ v, major: true })) }),
        y: { min: -0.1, max: 1.02, ticks: [0, 0.25, 0.5, 0.75, 1].map((v) => ({ v, major: 1 })), fmt: (v) => v, label: "fraction of available information learned" },
        series: ser, tipY: (v) => v.toFixed(3),
        legend: [{ name: "exact population GD (k = 1, 3, 5, 7; darker = longer range)", color: css("k5") }, { name: "sampled SGD, batch 512, same init", color: css("s2"), dash: 1 }],
      });
    },
    iso(host) {
      const one = D.iso.one.frac, flat = D.iso.flat.frac;
      chart(host, {
        height: 300, margin: { r: 20 },
        x: STEP_AX(1000, 1.6e6), y: { min: -0.08, max: 1.05, ticks: [0, 0.25, 0.5, 0.75, 1].map((v) => ({ v, major: 1 })), fmt: (v) => v, label: "fraction of available long-range info" },
        series: [
          { name: "all lags 1–8, strength 0.15 each", x: flat[0], y: flat[1], color: css("s1"), width: 2.4, label: "all lags (0.15 each)", labelAt: [1.2e5, 0.93], labelAnchor: "end", labelDx: -6 },
          { name: "lone lag 6, strength 0.25", x: one[0], y: one[1], color: css("s2"), width: 2.4, label: "lone lag 6 (0.25)", labelAt: [1.6e6, 0.0], labelAnchor: "end", labelDx: -2, labelDy: -9 },
        ],
        tipY: (v) => (Math.abs(v) < 1e-3 ? v.toExponential(1) : v.toFixed(3)),
      });
    },
    toy(host) {
      const R = D.toy.rows;
      const x = R.map((r) => 1 / r.eps);
      const alone = R.map((r) => r.lag2_alone), l1 = R.map((r) => r.lag1), l2 = R.map((r) => r.lag2_with);
      const miss = R.filter((r) => !r.lag2_alone);
      chart(host, {
        height: 300, margin: { r: 26 },
        x: { min: 1.6, max: 25, log: true, label: "1 / ε (inverse init scale, log scale)", fmt: (v) => v, ticks: [2, 3, 5, 10, 20].map((v) => ({ v, major: 1 })) },
        y: { min: 30, max: 8e5, log: true, label: "halfway time (lr × steps, log scale)", fmt: fmtK },
        series: [
          { name: "lag 2 alone", x, y: alone, color: css("s2"), width: 2.2, points: true, line: true, label: "lag 2 alone", labelAt: [5, 17622], labelDx: 8, labelDy: -8, labelAnchor: "end" },
          { name: "lag 2 (with lag 1)", x, y: l2, color: css("s1"), width: 2.4, points: true, line: true, open: true, r: 6, label: "lag 1 and lag 2 together (gap 72–153 τ at every ε)", labelAt: [4.2, 240], labelDy: 0, labelDx: 0 },
          { name: "lag 1 (with lag 2)", x, y: l1, color: css("s3"), width: 1.6, points: true, line: true, r: 3 },
          { name: "lag 2 alone (lower bound)", x: miss.map((r) => 1 / r.eps), y: miss.map((r) => r.lag2_alone_tau_end), color: css("s2"), points: true, open: true, r: 6, tri: true },
        ],
        notes: miss.map((r) => ({ x: 1 / r.eps, y: r.lag2_alone_tau_end, text: "not escaped by 4×10⁵", anchor: "end", dx: -10, dy: 4 })),
        tipX: (v) => `ε = ${(1 / v).toFixed(2)}`, tipY: (v) => Math.round(v).toLocaleString() + " τ",
        legend: [{ name: "lag 2 alone (triangle: lower bound)", color: css("s2"), dot: 1 }, { name: "lag 1, in the combined law", color: css("s3"), dot: 1 }, { name: "lag 2, in the combined law", color: css("s1"), dot: 1 }],
      });
    },
    flat(host) {
      const F = D.iso.flat.frac, t5 = D.iso.flat.t50;
      const KS = [1, 2, 4, 7];
      const ser = KS.map((j) => ({ name: `k = ${j}`, x: F[0], y: F[j], color: KCOL(j), width: 2.2, marks: [[t5[String(j)], 0.5]] }));
      chart(host, {
        height: 320, margin: { r: 16 },
        x: STEP_AX(1e4, 4e5), y: { min: -0.06, max: 1.04, ticks: [0, 0.25, 0.5, 0.75, 1].map((v) => ({ v, major: 1 })), fmt: (v) => v, label: "fraction of available info learned" },
        refs: [{ y: 0.5, color: css("ink-3"), dash: "1 4" }],
        notes: [{ x: 3.4e4, y: 0.5, text: "k =", anchor: "end", dy: 21 }].concat(KS.map((j) => ({ x: t5[String(j)], y: 0.5, text: String(j), anchor: "middle", dy: 21 }))),
        series: ser, tipY: (v) => v.toFixed(3),
        legend: [{ name: "k = 1, 2, 4, 7 shown (light → dark); dot = halfway time t<sub>50</sub>", color: css("ink-2"), dot: 1 }],
      });
    },
    beta(host) {
      const R = D.beta.runs;
      const b = R.map((r) => r.beta), t5 = R.map((r) => r.t50), t9 = R.map((r) => r.t90);
      const fitline = (ys, slope) => {
        const p = b.map((x, i) => [Math.log(x), ys[i]]).filter((q) => q[1]).map((q) => [q[0], Math.log(q[1])]);
        const mx = p.reduce((a, q) => a + q[0], 0) / p.length, my = p.reduce((a, q) => a + q[1], 0) / p.length;
        return (x) => Math.exp(my + slope * (Math.log(x) - mx));
      };
      const f5 = fitline(t5, D.beta.exp_t50), f9 = fitline(t9, D.beta.exp_t90);
      const r5 = t5[b.indexOf(0.1)], r9 = t9[b.indexOf(0.1)];
      chart(host, {
        height: 300, margin: { r: 20 },
        x: { min: 0.04, max: 0.5, log: true, label: "added strength β of the lag-6 feature (log scale)", fmt: (v) => v, ticks: [0.05, 0.1, 0.2, 0.4].map((v) => ({ v, major: 1 })) },
        y: { min: 4000, max: 2e5, log: true, label: "steps to learn (log scale)", fmt: fmtK },
        refs: [
          { pts: [[0.045, r5 * 0.1 / 0.045], [0.5, r5 * 0.1 / 0.5]], color: css("ink-3"), dash: "6 4", label: "dashed: slope −1 (independent channels)", labelX: 0.047, labelY: r5 * 0.1 / 0.047 * 1.25, anchor: "start" },
          { pts: [[0.045, f5(0.045)], [0.47, f5(0.47)]], color: css("s1"), dash: "none", width: 1.4, label: `fit: t50 slope ${D.beta.exp_t50.toFixed(2).replace("-", "−")}`, labelX: 0.07, labelY: f5(0.07) * 0.72, anchor: "middle" },
          { pts: [[0.085, f9(0.085)], [0.47, f9(0.47)]], color: css("s2"), dash: "none", width: 1.4, label: `fit: t90 slope ${D.beta.exp_t90.toFixed(2).replace("-", "−")}`, labelX: 0.3, labelY: f9(0.3) * 1.45, anchor: "middle" },
        ],
        series: [
          { name: "t50", x: b, y: t5, color: css("s1"), points: true, r: 5 },
          { name: "t90", x: b, y: t9, color: css("s2"), points: true, open: true, r: 5 },
        ],
        tipX: (v) => `β = ${v}`, tipY: (v) => fmtSteps(v) + " steps",
        legend: [{ name: "t<sub>50</sub> (half learned)", color: css("s1"), dot: 1 }, { name: "t<sub>90</sub> (90% learned; β = 0.05 not reached)", color: css("s2"), dot: 1 }, { name: "slope −1 reference through the β = 0.1 halfway point", color: css("ink-3"), dash: 1 }],
      });
    },
    eps(host) {
      host.classList.add("two");
      host.innerHTML = '<div class="panel e1"></div><div class="panel e2"></div>';
      const R = D.ratios;
      const s = (k) => ({ x: R[k].map((q) => q.ta), y: R[k].map((q) => q.ratio) });
      chart(host.querySelector(".e1"), {
        title: "Steps needed at ε = 0.03 ÷ steps at ε = 0.1, at equal progress", height: 300, margin: { r: 18 },
        x: Object.assign(STEP_AX(2.2e4, 4.3e5), { label: "steps at ε = 0.1 (log scale)" }), y: { min: 0.8, max: 1.75, ticks: [0.8, 1, 1.2, 1.4, 1.6].map((v) => ({ v, major: 1 })), fmt: (v) => v.toFixed(1), label: "step ratio" },
        refs: [{ y: 1.523, color: css("ink-3"), dash: "6 4", label: "init sets the clock (×1.52)", labelX: 4.2e5 }, { y: 1, color: css("ink-3"), dash: "2 3", label: "init scale forgotten (×1)", labelX: 2.4e4, anchor: "start", dy: 20 }],
        series: [
          Object.assign(s("ts_ell_0.03"), { name: "TinyStories (memory length)", color: css("s1"), width: 2.4 }),
          Object.assign(s("bot_gain4_0.03_s0"), { name: "bottom system, seed 0 (I>4)", color: css("s2"), width: 2.4 }),
          Object.assign(s("bot_gain4_0.03_s1"), { name: "bottom system, seed 1 (I>4)", color: css("s3"), width: 2, dash: "5 3" }),
        ],
        tipX: (v) => fmtSteps(v) + " steps at ε = 0.1", tipY: (v) => "×" + v.toFixed(2),
        legend: [{ name: "TinyStories (memory length ℓ)", color: css("s1") }, { name: "bottom system, seed 0 (I<sub>&gt;4</sub>)", color: css("s2") }, { name: "bottom system, seed 1", color: css("s3"), dash: 1 }],
      });
      const T = D.ts_ell;
      chart(host.querySelector(".e2"), {
        title: "TinyStories memory length ℓ at three init scales", height: 300, margin: { r: 18 },
        x: STEP_AX(5000, 6e5), y: { min: 0, max: 4.5, n: 5, fmt: (v) => v, label: "ℓ (bytes)" },
        series: [
          { name: "ε = 0.1", x: T["e0.1"].ell[0], y: T["e0.1"].ell[1], color: css("k2"), width: 1.8 },
          { name: "ε = 0.03", x: T["e0.03"].ell[0], y: T["e0.03"].ell[1], color: css("k4"), width: 1.8 },
          { name: "ε = 0.01", x: T["e0.01"].ell[0], y: T["e0.01"].ell[1], color: css("k7"), width: 1.8 },
        ],
        tipY: (v) => v.toFixed(2) + " bytes",
        legend: [{ name: "ε = 0.1", color: css("k2") }, { name: "ε = 0.03", color: css("k4") }, { name: "ε = 0.01", color: css("k7") }],
      });
    },
  };

  // combined figures: two existing figures as side-by-side panels with short panel titles
  function combo(host, a, b, ta, tb) {
    host.classList.add("two");
    host.innerHTML = `<div class="panel"><div class="ph">${ta}</div><div class="c1"></div></div><div class="panel"><div class="ph">${tb}</div><div class="c2"></div></div>`;
    FIGS[a](host.querySelector(".c1"));
    FIGS[b](host.querySelector(".c2"));
  }
  FIGS.isotoy = (h) => combo(h, "iso", "toy", "Bottom system: lone lag-6 law vs a law with every lag", "Exact toy (χ 3): halfway time vs inverse init scale");
  FIGS.flatbeta = (h) => combo(h, "flat", "beta", "Equal strengths at every lag: still learned in lag order", "Strength intervention: learning time vs added strength β");

  function drawAll() {
    document.querySelectorAll("[data-fig]").forEach((h) => {
      const f = FIGS[h.dataset.fig];
      if (!f) return;
      try { f(h); } catch (e) { h.textContent = "figure error: " + e.message; console.error(e); }
    });
  }
  let rt = null, lastW = 0;
  window.addEventListener("resize", () => { if (Math.abs(window.innerWidth - lastW) < 8) return; clearTimeout(rt); rt = setTimeout(() => { lastW = window.innerWidth; drawAll(); }, 150); });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => { lastW = window.innerWidth; drawAll(); });
  else { lastW = window.innerWidth; drawAll(); }
})();
