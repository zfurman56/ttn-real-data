// node report/check_js.js report/weights/<key>.json  -> compares JS outputs to JAX fixtures
const fs = require("fs");
require("./ttn.js");
const TTN = globalThis.TTN;
globalThis.atob = s => Buffer.from(s, "base64").toString("binary");
for (const path of process.argv.slice(2)) {
  const meta = JSON.parse(fs.readFileSync(path));
  const model = TTN.load(meta, meta.b64);
  let maxAbs = 0, maxRef = 0, argAgree = 0, n = meta.fixtures.x.length;
  for (let i = 0; i < n; i++) {
    const x = meta.fixtures.x[i];
    const out = meta.kind === "text" ? TTN.contract(model, TTN.leafStatesText(model, x))
      : TTN.classify(model, Float64Array.from(x.flat()));
    const ref = meta.fixtures.out[i];
    let am = 0, ar = 0;
    for (let c = 0; c < ref.length; c++) {
      maxAbs = Math.max(maxAbs, Math.abs(out[c] - ref[c]));
      maxRef = Math.max(maxRef, Math.abs(ref[c]));
      if (out[c] > out[am]) am = c;
      if (ref[c] > ref[ar]) ar = c;
    }
    argAgree += am === ar;
  }
  const t0 = Date.now();
  for (let r = 0; r < 20; r++) {
    const x = meta.fixtures.x[r % n];
    meta.kind === "text" ? TTN.contract(model, TTN.leafStatesText(model, x)) : TTN.classify(model, Float64Array.from(x.flat()));
  }
  console.log(`${path}: max abs err ${maxAbs.toExponential(2)} (rel ${(maxAbs / maxRef).toExponential(2)}), argmax agree ${argAgree}/${n}, ${(Date.now() - t0) / 20} ms/forward`);
}
