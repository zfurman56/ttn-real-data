// Plain-JS tree tensor network inference (float64), mirroring models.py.
// A model is {meta, buf} where meta comes from export_models.py and buf is a Float32Array.
(function (root) {
  function view(buf, t) { return buf.subarray(t.offset, t.offset + t.size); }

  function decodeB64(b64, dtype) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    if (dtype === "f32") return new Float32Array(bytes.buffer);
    // f16 -> f32
    const h = new Uint16Array(bytes.buffer), out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const x = h[i], s = x & 0x8000 ? -1 : 1, e = (x >> 10) & 0x1f, m = x & 0x3ff;
      out[i] = e === 0 ? s * Math.pow(2, -14) * (m / 1024) : e === 31 ? (m ? NaN : s * Infinity)
        : s * Math.pow(2, e - 15) * (1 + m / 1024);
    }
    return out;
  }

  function load(meta, b64) {
    const buf = decodeB64(b64, meta.dtype);
    if (meta.arch === "mps") return { meta, buf, emb: view(buf, meta.emb), A: view(buf, meta.A), h0: view(buf, meta.h0), B: view(buf, meta.B) };
    return { meta, buf, emb: view(buf, meta.emb), cores: meta.cores.map(c => view(buf, c)) };
  }

  // shared-core chain: h_t = A(h_{t-1}, leaf_t), output = B h_T. H: leaf states (one per position).
  function contractMPS(model, H) {
    const m = model.meta, chi = m.chi, d = m.d, V = m.d_out, A = model.A, B = model.B;
    let h = Float64Array.from(model.h0), logs = 0;
    for (const leaf of H) {
      const v = new Float64Array(chi);
      for (let i = 0; i < chi; i++) { const hi = h[i]; if (hi === 0) continue;
        for (let j = 0; j < d; j++) { const a = hi * leaf[j]; if (a === 0) continue; const b = (i * d + j) * chi;
          for (let k = 0; k < chi; k++) v[k] += a * A[b + k]; } }
      let nn = 0; for (let k = 0; k < chi; k++) nn += v[k] * v[k]; nn = Math.sqrt(nn) || 1e-300;
      for (let k = 0; k < chi; k++) v[k] /= nn; logs += Math.log(nn); h = v;
    }
    const out = new Float64Array(V), sc = Math.exp(Math.max(-700, Math.min(700, logs)));
    for (let k = 0; k < chi; k++) { const hk = h[k] * sc; if (hk === 0) continue; for (let c = 0; c < V; c++) out[c] += hk * B[k * V + c]; }
    return out;
  }

  // shared-core chain, every step: normalised states h_t (Float64Array(chi)), log-norm increments dlg_t (the factor the logits are
  // multiplied by grows by exp(dlg_t); leaf norms are included because leaves enter unnormalised), and centred logits after each step
  // (the prediction for the next byte). Same arithmetic as contractMPS.
  function traceMPS(model, H) {
    const m = model.meta, chi = m.chi, d = m.d, V = m.d_out, A = model.A, B = model.B;
    let h = Float64Array.from(model.h0), logs = 0;
    const states = [], dlg = [], logits = [];
    for (const leaf of H) {
      const v = new Float64Array(chi);
      for (let i = 0; i < chi; i++) { const hi = h[i]; if (hi === 0) continue;
        for (let j = 0; j < d; j++) { const a = hi * leaf[j]; if (a === 0) continue; const b = (i * d + j) * chi;
          for (let k = 0; k < chi; k++) v[k] += a * A[b + k]; } }
      let nn = 0; for (let k = 0; k < chi; k++) nn += v[k] * v[k]; nn = Math.sqrt(nn) || 1e-300;
      for (let k = 0; k < chi; k++) v[k] /= nn;
      const step = Math.log(nn); logs += step; h = v;
      const out = new Float64Array(V), sc = Math.exp(Math.max(-700, Math.min(700, logs)));
      for (let k = 0; k < chi; k++) { const hk = h[k] * sc; if (hk === 0) continue; for (let c = 0; c < V; c++) out[c] += hk * B[k * V + c]; }
      let mu = 0; for (let c = 0; c < V; c++) mu += out[c]; mu /= V; for (let c = 0; c < V; c++) out[c] -= mu;
      states.push(Float64Array.from(h)); dlg.push(step); logits.push(out);
    }
    return { states, dlg, logits };
  }

  // leaf states in tree-leaf order: array of Float64Array(chi)
  function leafStatesText(model, ids) {
    const m = model.meta, ce = m.emb.shape[1], out = [];
    if (m.arch === "mps") return ids.map(id => { const v = new Float64Array(ce + 1); v[0] = 1; for (let k = 0; k < ce; k++) v[1 + k] = model.emb[id * ce + k]; return v; });
    for (let i = 0; i < m.n_leaves; i++) {
      const id = ids[m.leaf_order[i]], v = new Float64Array(m.chi);
      let o = 0;
      if (m.const) v[o++] = 1;
      for (let k = 0; k < ce; k++) v[o + k] = model.emb[id * ce + k];
      out.push(v);
    }
    return out;
  }

  // feats: array (input positions) of Float64Array(d_feat)
  function leafStatesLinear(model, feats) {
    const m = model.meta, [nl, df, ce] = m.emb.shape.length === 3 ? m.emb.shape : [0, ...m.emb.shape];
    const shared = m.emb.shape.length === 2, out = [];
    for (let i = 0; i < m.n_leaves; i++) {
      const f = feats[m.leaf_order[i]], v = new Float64Array(m.chi);
      let o = 0;
      if (m.const) v[o++] = 1;
      const base = shared ? 0 : i * df * ce;
      for (let a = 0; a < df; a++) {
        const fa = f[a];
        if (fa === 0) continue;
        const row = base + a * ce;
        for (let k = 0; k < ce; k++) v[o + k] += fa * model.emb[row + k];
      }
      out.push(v);
    }
    return out;
  }

  function contract(model, H) {
    if (model.meta.arch === "mps") return contractMPS(model, H);
    const m = model.meta, chi = m.chi, pool = H.slice();
    for (let s = 0; s < m.stages.length; s++) {
      const idx = m.stages[s], W = model.cores[s], shp = m.cores[s].shape;
      const shared = shp.length === 3, cout = shp[shp.length - 1];
      for (let t = 0; t < idx.length; t++) {
        const [li, ri] = m.lr[idx[t]], L = pool[li], R = pool[ri];
        const base0 = shared ? 0 : t * chi * chi * cout, v = new Float64Array(cout);
        for (let i = 0; i < chi; i++) {
          const Li = L[i];
          if (Li === 0) continue;
          for (let j = 0; j < chi; j++) {
            const a = Li * R[j];
            if (a === 0) continue;
            const b = base0 + (i * chi + j) * cout;
            for (let c = 0; c < cout; c++) v[c] += a * W[b + c];
          }
        }
        if (s === m.stages.length - 1) return v;
        pool.push(v);
      }
    }
  }

  // Ablation: replace each tree leaf by its mean state; returns per input position the outputs
  function ablate(model, H) {
    const m = model.meta, res = new Array(m.n_leaves);
    for (let i = 0; i < m.n_leaves; i++) {
      const H2 = H.slice();
      H2[i] = Float64Array.from(m.leaf_mean[i]);
      res[m.arch === "mps" ? i : m.leaf_order[i]] = contract(model, H2);
    }
    return res;
  }

  // ----- text helpers
  function encodeText(model, str) {
    const bytes = new TextEncoder().encode(str), map = model.meta.byte_to_id;
    return Array.from(bytes, b => (map[b] === undefined ? 1 : map[b]));
  }
  function decodeIds(model, ids) {
    const bytes = [];
    for (const i of ids) bytes.push(i === 0 ? 10 : i === 1 ? 63 : model.meta.bytes[i - 2]);
    return new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(bytes));
  }
  function contextIds(model, ids) {
    const n = model.meta.n_leaves, pad = model.meta.pad_ids, full = pad.concat(ids);
    return full.slice(full.length - n);
  }
  // outputs -> probabilities: softmax for log-loss models, clip + renormalise for squared-loss models
  function toProbs(model, f) {
    if (model.meta.loss === "ce") {
      const mx = Math.max(...f), e = Array.from(f, x => Math.exp(x - mx)), s = e.reduce((a, b) => a + b, 0);
      return e.map(x => x / s);
    }
    const p = Array.from(f, x => Math.max(x, 0)), s = p.reduce((a, b) => a + b, 0);
    return s > 0 ? p.map(x => x / s) : p.map(() => 1 / p.length);
  }
  function nextProbs(model, ids) {
    const f = contract(model, leafStatesText(model, contextIds(model, ids)));
    return { raw: f, p: toProbs(model, f) };
  }
  function sample(p, temp, topk, rnd) {
    let idx = p.map((x, i) => [x, i]).filter(a => a[0] > 0).sort((a, b) => b[0] - a[0]);
    if (topk > 0) idx = idx.slice(0, topk);
    if (temp <= 0) return idx[0][1];
    const w = idx.map(a => Math.pow(a[0], 1 / temp)), s = w.reduce((a, b) => a + b, 0);
    let r = rnd() * s;
    for (let k = 0; k < w.length; k++) { r -= w[k]; if (r <= 0) return idx[k][1]; }
    return idx[idx.length - 1][1];
  }

  // ----- image helpers: X is Float64Array(32*32) in [0,1]
  function patchFeatures(X) {
    const feats = [];
    for (let gr = 0; gr < 8; gr++) for (let gc = 0; gc < 8; gc++) {
      const f = new Float64Array(17); f[0] = 1; let nn = 1;
      for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
        const v = X[(gr * 4 + r) * 32 + gc * 4 + c]; f[1 + r * 4 + c] = v; nn += v * v;
      }
      const s = Math.sqrt(nn);
      for (let a = 0; a < 17; a++) f[a] /= s;
      feats.push(f);
    }
    return feats;
  }
  function classify(model, X) {
    return contract(model, leafStatesLinear(model, patchFeatures(X)));
  }

  root.TTN = { load, leafStatesText, leafStatesLinear, contract, traceMPS, ablate, encodeText, decodeIds,
               contextIds, nextProbs, toProbs, sample, patchFeatures, classify };
})(typeof window !== "undefined" ? window : globalThis);
