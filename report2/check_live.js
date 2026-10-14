// node report2/check_live.js -> JS states (report/ttn.js traceMPS on report/weights/txtce64.json) projected with report2.js's
// R2core vs the Python projections in report2/data/live.json (fixture from report2/export_dirs.py)
const fs = require("fs"), path = require("path");
globalThis.atob = s => Buffer.from(s, "base64").toString("binary");
require(path.join(__dirname, "..", "report", "ttn.js"));
require(path.join(__dirname, "report2.js"));
const TTN = globalThis.TTN, CORE = globalThis.R2core;
const meta = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "report", "weights", "txtce64.json")));
const model = TTN.load(meta, meta.b64);
const L = JSON.parse(fs.readFileSync(path.join(__dirname, "data", "live.json")));
let worst = 0, worstPca = 0, n = 0;
L.fixture.ids.forEach((ids, f) => {
  const tr = TTN.traceMPS(model, TTN.leafStatesText(model, ids));
  for (const g of ["trained", "minnorm"]) for (const m of ["in", "out"]) L.dirs[g][m].forEach((d, k) => {
    const js = CORE.project(tr.states, d.w, g, L.S), py = L.fixture.proj[f][`${g}_${m}`].map(r => r[k]);
    js.forEach((v, t) => { worst = Math.max(worst, Math.abs(v - py[t])); n++; });
  });
  CORE.pcaCoords(tr.states, L.pca).forEach((z, t) => z.forEach((v, j) => { worstPca = Math.max(worstPca, Math.abs(v - L.fixture.pca[f][t][j])); }));
});
const enc = TTN.encodeText(model, L.fixture.text0), same = JSON.stringify(enc) === JSON.stringify(L.fixture.ids[0]);
console.log(`projections: ${n} values, max abs diff ${worst.toExponential(2)}; PCA coords max abs diff ${worstPca.toExponential(2)}; encodeText matches Python ids: ${same}`);
process.exit(worst < 1e-3 && worstPca < 1e-3 && same ? 0 : 1);
