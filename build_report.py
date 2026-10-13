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
vocab = json.load(open(ROOT / "data" / "tinystories" / "vocab.json"))
data["vocab"] = vocab["vocab"]
data["cards"] = N.cards(data)
html = (ROOT / "report" / "template.html").read_text()
frag = {k: getattr(N, k) for k in dir(N) if k.isupper() and (callable(getattr(N, k)) or isinstance(getattr(N, k), str))}
for k, v in frag.items():
    html = html.replace(f"__{k}__", v(data) if callable(v) else v)

weights = []
for path in sorted(glob.glob(str(ROOT / "report" / "weights" / "*.json"))):
    key = Path(path).stem
    if key in N.DEMO_MODELS:
        meta = json.load(open(path))
        meta["label"] = N.DEMO_MODELS[key]
        weights.append(f'<script type="application/json" data-weights="{key}">'
                       + json.dumps(meta, separators=(",", ":")).replace("</", "<\\/") + "</script>")
html = html.replace("__WEIGHTS__", "\n".join(weights))
html = html.replace("__TTNJS__", (ROOT / "report" / "ttn.js").read_text())
html = html.replace("__REPORTJS__", (ROOT / "report" / "report.js").read_text())
html = re.sub(r"__(?!DATA__)[A-Z_]+__", "<p><i>(pending)</i></p>", html)
payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
html = html.replace("__DATA__", payload)
(ROOT / "report" / "index.html").write_text(html)
print("wrote report/index.html", len(html) // 1024, "KB")
