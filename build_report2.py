"""Assemble report2/index.html (the structure report) from report2/template.html, the analysis JSONs in report2/data/, the
exported chi=64 chain weights and the narrative fragments in report2/narrative.py.

Placeholders: __NAME__ <- upper-case attribute NAME of report2/narrative.py (callables get the data dict); __DATA__ <- inlined
JSON (floats rounded to 4 significant digits); __LIVE__ <- report2/data/live.json (direction vectors, 6 s.f.); __WEIGHTS__ <-
report/weights/txtce64.json; __TTNJS__ / __REPORT2JS__ <- the scripts. Any placeholder left unfilled renders as "(pending)".
Optional data files (trees.json, emergence.json, interp_*.json) are included when present; their sections stay empty otherwise.
Fields that no figure renders are stripped here (block affinities/heatmaps, the retracted tree block-leakage data, raw traces).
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
for key in ("chain_params", "chain_behaviour", "trees", "emergence", "interp_chain", "interp_trees", "interp_emergence"):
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
if "trees" in data:  # v1 tree block leakage is retracted and no longer rendered
    data["trees"].pop("blocks", None)
for m in data.get("chain_params", {}).get("models", {}).values():  # chain block heatmaps are not rendered (K-sweep chart is)
    for g in (m.get("blocks") or {}).values():
        for b in ("hosvd", "shared_basis"):
            for k in [k for k in (g.get(b) or {}) if k.startswith("heat")]:
                g[b].pop(k)
if "interp_trees" in data:  # TRUNC needs only accuracies of the seed-0 truncations; pair tables are rendered from trees.json
    it = data["interp_trees"]
    for k in ("reproduce", "text_pairs"):
        it.pop(k, None)
    bl = it.get("blocks", {}).get("img_mnist_sh_chi32_lr0.003_ce")
    if bl:
        it["blocks"] = {"img_mnist_sh_chi32_lr0.003_ce": {"gauges": {g: {
            "full": {"acc": v["full"]["acc"]},
            "cores": [{"height": c["height"], "trunc_rank": {r: {"acc": m["acc"]} for r, m in c["trunc_rank"].items()}} for c in v["cores"]],
            "all_cores_trunc_rank": {r: {"acc": m["acc"]} for r, m in v["all_cores_trunc_rank"].items()}} for g, v in bl["gauges"].items()}}}
    it.pop("trained_vs_minnorm", None)
    for f in it.get("feats", {}).values():
        f.pop("trained_vs_minnorm", None)
if "interp_emergence" in data:
    for k, run in data["interp_emergence"].items():
        if isinstance(run, dict) and "traces" in run:
            for t in ("lag_H", "lag_acc", "leg_eta2_top5", "in_space_eta2", "in0_hist_final", "in0_hist_edges_final", "probe_fit_loss_rel_change_last50"):
                run["traces"].pop(t, None)
live = json.load(open(R2 / "data" / "live.json")) if (R2 / "data" / "live.json").exists() else {}
live.pop("fixture", None)

html = (R2 / "template.html").read_text()
import assemble  # noqa: E402  (Gemini-written prose: blocks, details, footnotes)
html = assemble.apply(html)
frag = {k: getattr(N, k) for k in dir(N) if k.isupper() and (callable(getattr(N, k)) or isinstance(getattr(N, k), str))}
for k, v in frag.items():
    val = v(data) if callable(v) else v
    if val or (val == "" and not k.startswith("GEM")):  # an empty fragment is intentional; empty Gemini boxes stay "(pending)"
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
