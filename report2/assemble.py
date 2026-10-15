"""Lay out the Gemini-written prose (report2/edit/out_<sec>.json, see gemini_write.py) into the template.

Main sections (§1–§4): the template region of each section is rebuilt from Gemini's ordered blocks — text, collapsible details, and
the section's figures (lifted out of the template by id) — with the figure title / look-for line / caption replaced by Gemini's.
Footnote markers [^n] become hover/tap pop-ups plus a numbered list at the end of the section. The intro, the appendix parts and
the limitations part are filled the same way. Sections without an out_<sec>.json keep the template as it is."""
import html as H
import json
import os
import re

ED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edit")
FIG = {"ladder": "fig-ladder", "spans": "fig-spans", "lag": "fig-lag", "reset": "fig-reset", "cards": "fig-cards",
       "emerge": "fig-emerge", "matched": "fig-matched", "trunc": "fig-trunc"}


def _load(sec):
    p = os.path.join(ED, f"out_{sec}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def _fn(html, sec, notes):
    """[^n] -> pop-up footnote reference."""
    def sub(m):
        n = int(m.group(1))
        txt = notes[n - 1] if 0 < n <= len(notes) else ""
        return (f'<sup class="fn"><a href="#fn-{sec}-{n}" id="fnr-{sec}-{n}">{n}</a>'
                f'<span class="fn-pop" role="note">{txt}</span></sup>')
    return re.sub(r"\[\^(\d+)\]", sub, html)


def _notes(sec, notes):
    if not notes:
        return ""
    li = "".join(f'<li id="fn-{sec}-{i + 1}">{_fn(t, sec, [])} <a href="#fnr-{sec}-{i + 1}" aria-label="back">↩</a></li>'
                 for i, t in enumerate(notes))
    return f'<ol class="footnotes">{li}</ol>'


def _blocks(blocks, sec, notes, figs=None):
    out = []
    for b in blocks:
        t = b.get("type")
        if t == "text":
            out.append(f'<div class="col">{_fn(b["html"], sec, notes)}</div>')
        elif t == "details":
            out.append(f'<details class="more"><summary>{_fn(b["summary"], sec, notes)}</summary>'
                       f'<div>{_fn(b["html"], sec, notes)}</div></details>')
        elif t == "figure" and figs is not None:
            out.append(figs.pop(b["id"], f"<!-- missing figure {b['id']} -->"))
    return "\n".join(out)


def _fig_text(fhtml, fid, ftxt, sec, notes):
    if not ftxt:
        return fhtml
    if ftxt.get("title"):  # keep any pills that follow the title text inside the h3
        fhtml = re.sub(r'(<h3 class="fig-t">)(.*?)(\s*(?:<span[^>]*(?:pill|ld-pill)[^>]*>.*?</span>\s*)*</h3>)',
                       lambda m: m.group(1) + _fn(ftxt["title"], sec, notes) + " " + m.group(3).lstrip(), fhtml, count=1, flags=re.S)
    if ftxt.get("look"):
        fhtml = re.sub(r'(<div class="look">)(.*?)(</div>)', lambda m: m.group(1) + _fn(ftxt["look"], sec, notes) + m.group(3),
                       fhtml, count=1, flags=re.S)
    if ftxt.get("caption"):
        cap = _fn(ftxt["caption"], sec, notes)
        if '<figcaption class="cap">' in fhtml:
            fhtml = re.sub(r'(<figcaption class="cap">)(.*?)(</figcaption>)', lambda m: m.group(1) + cap + m.group(3), fhtml,
                           count=1, flags=re.S)
        else:
            fhtml = fhtml.replace('<div class="nullnote">__FEATS_NOTE__</div>', f'<div class="cap">{cap}</div>')
    return fhtml


def _section(html, n, sec):
    d = _load(sec)
    if not d:
        return html
    mk = f"<!-- ============================================================ §{n} -->"
    i0 = html.index(mk)
    i1 = html.index("<!-- ====", i0 + len(mk))
    region = html[i0:i1]
    figs = {}
    for fid, eid in FIG.items():
        m = re.search(rf'<figure class="fig[^"]*" id="{eid}">.*?</figure>', region, flags=re.S)
        if m:
            figs[fid] = m.group(0)
    m = re.search(r'<div class="feats">.*?</div>\s*</div>', region, flags=re.S)
    if m:
        figs["feats"] = m.group(0)
    notes = d.get("footnotes", [])
    for fid in list(figs):
        figs[fid] = _fig_text(figs[fid], fid, d.get("figures", {}).get(fid), sec, notes)
    h2 = re.search(r"<h2 [^>]*>.*?</h2>", region, flags=re.S).group(0)
    h2 = re.sub(r"(</span>)(.*?)(</h2>)", lambda m: m.group(1) + H.escape(d.get("heading", "")) + m.group(3), h2, count=1, flags=re.S) \
        if d.get("heading") else h2
    body = _blocks(d.get("blocks", []), sec, notes, figs)
    left = "\n".join(figs.values())  # figures Gemini did not place: keep them, at the end
    new = f"{mk}\n{h2}\n{body}\n{left}\n{_notes(sec, notes)}\n\n"
    return html[:i0] + new + html[i1:]


def _intro(html):
    d = _load("intro")
    if not d:
        return html
    notes = d.get("footnotes", [])
    body = _blocks(d.get("blocks", []), "intro", notes)
    if d.get("findings"):
        body += '\n<div class="col"><ol class="findings">' + "".join(f"<li>{_fn(f, 'intro', notes)}</li>" for f in d["findings"]) + "</ol></div>"
    body += _notes("intro", notes)
    html = re.sub(r'<div class="col intro">.*?</div>\n', lambda m: f'<div class="intro">{body}</div>\n', html, count=1, flags=re.S)
    if d.get("deck"):
        html = re.sub(r'(<div class="deck">)(.*?)(</div>)', lambda m: m.group(1) + d["deck"] + m.group(3), html, count=1, flags=re.S)
    return html


def _app(html, part, aid, phs):
    d = _load(part)
    if not d:
        return html
    i0 = html.index(f'id="{aid}"')
    i1 = html.index("</details>", i0)
    seg = html[i0:i1]
    notes = d.get("footnotes", [])
    if d.get("summary"):
        seg = re.sub(r"(<summary>)(.*?)(<span>.*?</span>)?(</summary>)",
                     lambda m: m.group(1) + f"{part[-1]}. " + H.escape(re.sub(r"^[A-D]\.\s*", "", d["summary"])) + m.group(4), seg, count=1, flags=re.S)
    body = _blocks(d.get("blocks", []), part, notes) + _notes(part, notes)
    for k, ph in enumerate(phs):
        seg = seg.replace(f'<div class="col">{ph}</div>', body if k == 0 else "")
    for cid, cap in d.get("captions", {}).items():
        seg = seg.replace(f"__CAP_{cid.upper()}__", _fn(cap, part, notes))
    return html[:i0] + seg + html[i1:]


def _appD(html):
    d = _load("appD")
    if not d:
        return html
    i0 = html.index('id="app-d"')
    i1 = html.index("</details>", i0)
    notes = d.get("footnotes", [])
    summ = H.escape(re.sub(r"^[A-D]\.\s*", "", d.get("summary") or "Limitations"))
    seg = (f'id="app-d"><summary>D. {summ}</summary>\n' + _blocks(d.get("blocks", []), "appD", notes) + _notes("appD", notes) + "\n")
    return html[:i0] + seg + html[i1:]


def apply(html):
    for n, sec in enumerate(["s1", "s2", "s3", "s4"], 1):
        html = _section(html, n, sec)
    html = _intro(html)
    html = _app(html, "appA", "app-a", ["__APP_GF__", "__APP_A__"])
    html = _app(html, "appB", "app-b", ["__APP_B__"])
    html = _app(html, "appC", "app-c", ["__APP_C__"])
    html = _appD(html)
    if all(_load(s) for s in ["s1", "s2", "s3", "s4"]):  # Gemini wrote the sections: its per-section "take" boxes are redundant
        html = re.sub(r'<aside class="gem">(?!<div class="gem-h">Summary).*?</aside>\n?', "", html, flags=re.S)
        html = html.replace('<div class="col">__APP_INTRO__</div>', "")
        html = re.sub(r'<aside class="gem gem-top">.*?</aside>\n?', "", html, flags=re.S)
    return html
