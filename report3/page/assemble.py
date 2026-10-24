"""Assemble the slow-regime evidence page from Gemini's section outputs (edit/out_<sec>.json), the figure data (data.json) and the
figure code (figs.js) into template.html -> index.html (artifact fragment) and preview.html / preview_dark.html (local screenshots).
Adapted from report2/assemble.py: ordered blocks (text, figure, details), footnote pop-ups + per-section footnote list.
Run: python3 assemble.py"""
import html as H
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ED = os.path.join(HERE, "edit")
MAIN = ["n1", "n2", "n3", "n4"]
FIGS = {"n1": ["phen"], "n2": ["isotoy", "flatbeta", "eps", "ladder", "gdsgd"], "n3": [], "n4": []}
PAIRS = {("iso", "toy"), ("flat", "beta")}  # consecutive figures shown side by side on wide screens

LADDER = [  # (step, removed, system after the step, outcome, row class)
    ("1", "—", "TinyStories bytes (73 symbols), window 16, χ 64, SGD", '<span class="ok">slow regime present</span>: ℓ and long-range information still growing at 400k', ""),
    ("2", "real text", "student χ 64 trained on samples from a fixed χ-128 MPS teacher", '<span class="ok">survives</span> (init-scale signature ambiguous)', ""),
    ("3", "teacher bigger than student", "realisable teacher (χ 64)", '<span class="ok">survives</span>', ""),
    ("branch", "capacity", "teacher/student shrunk together: 64/32, 32/16, 16/8", '<span class="chg">capacity boundary</span>: ℓ saturates at 2.65 (χ 32), flat at 1.9 (χ 16); the ladder continues from the step-2 setting (χ-128 teacher, student χ 64)', "branch"),
    ("4", "alphabet size", "73 bytes → 32 → 16 → 4 symbol classes", '<span class="ok">survives</span>; <span class="chg">changes at 4 classes</span>: space reset gone, steeper per-lag clock, init-scale signature closer to a rescale', ""),
    ("5", "window length", "window 16 → 8: the law can be enumerated (4<sup>9</sup> windows), so every information measure is exact", '<span class="ok">survives</span>; information beyond 4 symbols nearly saturates (94% by 400k), ℓ still growing', ""),
    ("6", "bond dimension", "χ 64 → 32 (χ 16 is too small)", '<span class="ok">survives</span>', ""),
    ("7", "sampling noise", "exact population gradient descent: <b>the bottom system</b>", '<span class="ok">survives, unchanged</span> (same per-lag learning times)', "bottom"),
    ("branch", "tying / loss / init", "untied cores; squared loss; default unbalanced init", '<span class="ok">none needed</span> (untied ~3.5× slower; squared loss slower)', "branch"),
]


def ladder_html():
    rows = "".join(f'<tr class="{c}"><td class="n" data-h="step">{n}</td><td data-h="removed">{r}</td><td data-h="system">{s}</td>'
                   f'<td data-h="outcome">{o}</td></tr>' for n, r, s, o, c in LADDER)
    return ('<div class="tscroll"><table class="ladder"><thead><tr><th>step</th><th>ingredient removed</th><th>system after the step</th>'
            f'<th>what happens</th></tr></thead><tbody>{rows}</tbody></table></div>')


def load(sec):
    p = os.path.join(ED, f"out_{sec}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fn(html, sec, notes):
    def sub(m):
        n = int(m.group(1))
        t = notes[n - 1] if 0 < n <= len(notes) else ""
        return (f'<sup class="fn"><a href="#fn-{sec}-{n}" id="fnr-{sec}-{n}">{n}</a>'
                f'<span class="fn-pop" role="note">{t}</span></sup>')
    return re.sub(r"\[\^(\d+)\]", sub, html or "")


def notes_list(sec, notes):
    if not notes:
        return ""
    li = "".join(f'<li id="fn-{sec}-{i + 1}">{fn(t, sec, [])} <a href="#fnr-{sec}-{i + 1}" aria-label="back to text">↩</a></li>'
                 for i, t in enumerate(notes))
    return f'<ol class="footnotes">{li}</ol>'


def para(h):
    h = (h or "").strip()
    return h if re.match(r"^<(p|ul|ol|table|div)", h) else f"<p>{h}</p>"


def figure(fid, ft, sec, notes):
    ft = ft or {}
    look = ft.get("look", "")
    look = re.sub(r"^Look for:?\s*", "", look)
    body = ladder_html() if fid == "ladder" else f'<div class="plot" data-fig="{fid}"></div>'
    return (f'<figure class="fig" id="fig-{fid}"><div class="fig-t">{fn(ft.get("title", ""), sec, notes)}</div>'
            f'<div class="look"><span class="lf">Look for</span>{fn(look, sec, notes)}</div>{body}'
            f'<figcaption class="cap">{fn(ft.get("caption", ""), sec, notes)}</figcaption></figure>')


def blocks(bl, sec, notes, figs=None):
    out, i = [], 0
    bl = list(bl)
    while i < len(bl):
        b = bl[i]
        t = b.get("type")
        if t == "text":
            out.append(f'<div class="col">{fn(para(b["html"]), sec, notes)}</div>')
        elif t == "h3":
            out.append(f'<h3 class="item">{fn(b.get("text", ""), sec, notes)}</h3>')
        elif t == "details":
            inner = figs.pop(b["figure"], "") if (figs is not None and b.get("figure")) else ""
            out.append(f'<details class="more"><summary>{fn(b["summary"], sec, notes)}</summary><div>{fn(para(b.get("html", "")), sec, notes)}{inner}</div></details>')
        elif t == "figure" and figs is not None:
            fid = b["id"]
            nxt = bl[i + 1] if i + 1 < len(bl) else None
            if nxt and nxt.get("type") == "figure" and (fid, nxt["id"]) in PAIRS:
                out.append('<div class="pair">' + figs.pop(fid, "") + figs.pop(nxt["id"], "") + "</div>")
                i += 1
            else:
                out.append(figs.pop(fid, f"<!-- missing figure {fid} -->"))
        i += 1
    return "\n".join(out)


def section(n, sec):
    d = load(sec)
    if not d:
        return f'<section id="{sec}"><h2><span class="n">{n:02d}</span>(pending)</h2></section>'
    notes = d.get("footnotes", [])
    figs = {fid: figure(fid, d.get("figures", {}).get(fid), sec, notes) for fid in FIGS[sec]}
    body = blocks(d.get("blocks", []), sec, notes, figs)
    left = "".join(figs.values())
    head = H.escape(re.sub(r"^\s*\d+[.:]\s*", "", d.get("heading", "")))
    return f'<section id="{sec}"><h2><span class="n">{n:02d}</span>{head}</h2>\n{body}\n{left}\n{notes_list(sec, notes)}</section>', head


def main():
    tpl = open(os.path.join(HERE, "template.html")).read()
    intro = load("intro") or {}
    notes = intro.get("footnotes", [])
    intro_html = blocks(intro.get("blocks", []), "intro", notes) + notes_list("intro", notes)
    secs, toc = [], []
    for n, s in enumerate(MAIN, 1):
        r = section(n, s)
        if isinstance(r, tuple):
            secs.append(r[0]); toc.append(f'<a href="#{s}">{n}. {r[1]}</a>')
        else:
            secs.append(r)
    toc.append('<a href="#appendix">Appendix</a>')
    app = load("app") or {}
    an = app.get("footnotes", [])
    parts = "".join(f'<details class="app" id="app-{p["id"]}"><summary>{fn(p["summary"], "app", an)}</summary><div>{fn(para(p["html"]), "app", an)}</div></details>'
                    for p in app.get("parts", []))
    parts += notes_list("app", an)
    data = open(os.path.join(HERE, "data.json")).read()
    title = intro.get("title", "The Slow Regime")
    out = (tpl.replace("__TITLE__", H.escape(title)).replace("__DECK__", intro.get("deck", ""))
           .replace("__DESCRIPTION__", H.escape(re.sub(r"<[^>]+>", "", intro.get("deck", ""))))
           .replace("__INTRO__", intro_html).replace("__TOC__", " ".join(toc)).replace("__SECTIONS__", "\n".join(secs))
           .replace("__APPENDIX__", parts)
           .replace("__FOOT__", "Hover or tap a plot to read values.")
           .replace("__DATA__", data).replace("__FIGJS__", open(os.path.join(HERE, "figs.js")).read()))
    left = re.findall(r"__[A-Z]+__", out)
    if left:
        print("unfilled placeholders:", set(left))
    open(os.path.join(HERE, "index.html"), "w").write(out)
    pre = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
    open(os.path.join(HERE, "preview.html"), "w").write(pre + "</head><body>" + out + "</body></html>")
    open(os.path.join(HERE, "preview_dark.html"), "w").write(pre.replace('<html lang="en">', '<html lang="en" data-theme="dark">') + "</head><body>" + out + "</body></html>")
    print("index.html", len(out), "bytes")


if __name__ == "__main__":
    main()
