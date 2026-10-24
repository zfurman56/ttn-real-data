"""Assemble the fidelity brief from Gemini's output (edit/out_brief.json), data.json and figs.js into template.html -> index.html
(artifact fragment) + preview.html / preview_dark.html. Reuses the block renderer of report3/page/assemble.py."""
import html as H
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "page"))
import assemble as A  # noqa: E402

FIGS = ["twin", "rungs", "eps"]


def main():
    d = json.load(open(os.path.join(HERE, "edit", "out_brief.json")))
    notes = d.get("footnotes", [])
    figs = {fid: A.figure(fid, d.get("figures", {}).get(fid), "b", notes) for fid in FIGS if fid in d.get("figures", {})}
    body = A.blocks(d.get("blocks", []), "b", notes, figs) + A.notes_list("b", notes)
    answer = A.fn(A.para(d.get("answer_html", "")), "b", notes)
    tpl = open(os.path.join(HERE, "template.html")).read()
    out = (tpl.replace("__TITLE__", H.escape(d.get("title", "Simplification Fidelity"))).replace("__DECK__", d.get("deck", ""))
           .replace("__INTRO__", answer).replace("__SECTIONS__", body)
           .replace("__FOOT__", "Hover or tap a plot to read values.")
           .replace("__DATA__", open(os.path.join(HERE, "data.json")).read())
           .replace("__FIGJS__", open(os.path.join(HERE, "figs.js")).read()))
    left = re.findall(r"__[A-Z]+__", out)
    if left:
        print("unfilled:", set(left))
    open(os.path.join(HERE, "index.html"), "w").write(out)
    pre = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
    open(os.path.join(HERE, "preview.html"), "w").write(pre + "</head><body>" + out + "</body></html>")
    open(os.path.join(HERE, "preview_dark.html"), "w").write(pre.replace('<html lang="en">', '<html lang="en" data-theme="dark">') + "</head><body>" + out + "</body></html>")
    print("index.html", len(out), "bytes")


if __name__ == "__main__":
    main()
