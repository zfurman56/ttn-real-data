"""Assemble report2/index.html (the structure report) from report2/template.html, the analysis JSONs in report2/data/, the
exported chi=64 chain weights and the narrative fragments in report2/narrative.py.

Placeholders: __NAME__ <- upper-case attribute NAME of report2/narrative.py (callables get the data dict); __DATA__ <- inlined
JSON (floats rounded to 4 significant digits); __LIVE__ <- report2/data/live.json (direction vectors, 6 s.f.); __WEIGHTS__ <-
report/weights/txtce64.json; __TTNJS__ / __REPORT2JS__ <- the scripts. Any placeholder left unfilled renders as "(pending)".
Optional data files (trees.json, emergence.json) are included when present; their sections stay empty otherwise.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
R2 = ROOT / "report2"
sys.path.insert(0, str(R2))
import narrative as N  # noqa: E402


def _round(o):
    if isinstance(o, float):
        return float(f"{o:.4g}") if o == o and abs(o) != float("inf") else None
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v) for v in o]
    if isinstance(o, str):  # context windows can cut a multi-byte UTF-8 character; show the fragment as ▯, not U+FFFD
        return o.replace("�", "▯")
    return o


def _js(o):
    return json.dumps(o, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")


data = {}
for key in ("chain_params", "chain_behaviour", "trees", "emergence"):
    f = R2 / "data" / f"{key}.json"
    if f.exists():
        data[key] = json.load(open(f))
if "trees" in data:  # per-core affinity matrices are not rendered; drop them (~1 MB)
    for run in data["trees"].get("blocks", {}).values():
        for g in ("trained", "minnorm"):
            for c in run.get(g, []):
                c.pop("affinity", None)
if "emergence" in data:  # per-checkpoint byte scores and the raw train-loss trace are not rendered
    for k, run in data["emergence"].items():
        if isinstance(run, dict):
            run.pop("byte_scores", None)
live = json.load(open(R2 / "data" / "live.json")) if (R2 / "data" / "live.json").exists() else {}
live.pop("fixture", None)

html = (R2 / "template.html").read_text()
frag = {k: getattr(N, k) for k in dir(N) if k.isupper() and (callable(getattr(N, k)) or isinstance(getattr(N, k), str))}
for k, v in frag.items():
    val = v(data) if callable(v) else v
    if val:
        html = html.replace(f"__{k}__", val)

w = json.load(open(ROOT / "report" / "weights" / "txtce64.json"))
html = html.replace("__WEIGHTS__", '<script type="application/json" data-weights="txtce64">' + _js(w) + "</script>")
html = html.replace("__TTNJS__", (ROOT / "report" / "ttn.js").read_text())
html = html.replace("__REPORT2JS__", (R2 / "report2.js").read_text())
html = html.replace("__LIVE__", _js(live))
html = re.sub(r"__(?!DATA__)[A-Z][A-Z0-9_]*__", "<p><i>(pending)</i></p>", html)
html = html.replace("__DATA__", _js(_round(data)))
(R2 / "index.html").write_text(html)
print("wrote report2/index.html", len(html.encode()) // 1024, "KB;", "data:", ", ".join(data), "| live:", bool(live))
