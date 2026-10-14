"""Assemble report/index.html from report/template.html, report_data.json, the exported
weights and the narrative fragments in report/narrative.py."""
import glob
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "report"))
import narrative as N  # noqa: E402

data = json.load(open(ROOT / "report_data.json"))
import analyze as Z  # noqa: E402  refresh run results (cheap) so late runs appear without redoing the structure analysis
import series as S  # noqa: E402
data["runs"] = Z.collect_runs()
for key, f in (("calib", "calib.json"), ("dedup", "dedup.json")):
    if (ROOT / "results" / f).exists():
        data[key] = json.load(open(ROOT / "results" / f))
data["sel"] = S.select(data)
data["demo_gallery"] = N.DEMO_GALLERY
data["sample_labels"] = N.SAMPLE_LABELS
vocab = json.load(open(ROOT / "data" / "tinystories" / "vocab.json"))
data["vocab"] = vocab["vocab"]
data["cards"] = N.cards(data)
html = (ROOT / "report" / "template.html").read_text()
frag = {k: getattr(N, k) for k in dir(N) if k.isupper() and (callable(getattr(N, k)) or isinstance(getattr(N, k), str))}
for k, v in frag.items():
    html = html.replace(f"__{k}__", v(data) if callable(v) else v)

weights = []
for key in N.DEMO_MODELS:
    path = ROOT / "report" / "weights" / f"{key}.json"
    if path.exists():
        meta = json.load(open(path))
        meta["label"] = N.DEMO_MODELS[key]
        weights.append(f'<script type="application/json" data-weights="{key}">'
                       + json.dumps(meta, separators=(",", ":")).replace("</", "<\\/") + "</script>")
html = html.replace("__WEIGHTS__", "\n".join(weights))
html = html.replace("__TTNJS__", (ROOT / "report" / "ttn.js").read_text())
html = html.replace("__REPORTJS__", (ROOT / "report" / "report.js").read_text())
html = re.sub(r"__(?!DATA__)[A-Z_]+__", "<p><i>(pending)</i></p>", html)
def _round(o):
    if isinstance(o, float):
        return float(f"{o:.4g}") if o == o and abs(o) != float("inf") else None
    if isinstance(o, dict):
        return {k_: _round(v) for k_, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    return o


payload = json.dumps(_round(data), separators=(",", ":")).replace("</", "<\\/")
html = html.replace("__DATA__", payload)
(ROOT / "report" / "index.html").write_text(html)
print("wrote report/index.html", len(html) // 1024, "KB")
