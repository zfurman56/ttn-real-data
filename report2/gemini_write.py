"""Gemini 3.1 Pro writes the page, one section at a time, from self-contained fact sheets (report2/edit/<sec>.md).
Each call sees only its own section's facts (no other sections), so the text cannot lean on context the reader of that section
lacks. Output: report2/edit/out_<sec>.json. Optional reviewer notes per section in report2/edit/notes_<sec>.md are appended
(fact-check corrections, cold-reader confusions) and the previous draft is passed back for revision.

Usage: python report2/gemini_write.py [sec ...]   (default: all)"""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ED = os.path.join(HERE, "edit")
MAIN = ["s1", "s2", "s3", "s4"]
APP = ["appA", "appB", "appC", "appD"]
ALL = ["intro"] + MAIN + APP

STYLE = """You are the writer and editor of one section of an interactive research web page about what the parts of small trained
tensor networks compute. The reader is a researcher in tensor-network learning theory, reading on a laptop: they skim first, then
open the details they care about. You have full editorial control over wording and organisation; the facts below are the only
content (do not add claims, numbers or interpretations they do not contain; you may drop minor facts).

Writing rules:
- Plain, short sentences. One idea per sentence. Define every technical term the first time this section uses it (the reader may
  land here without reading other sections). No "as above", "earlier", "see previous", no references to other documents or to
  earlier versions of the page.
- Mainline = what a skimming reader needs: the question, the answer, and how to read the figure. Keep it short (roughly 60-160
  words of prose per section besides figure text). Everything else — method details, controls, caveats, secondary results — goes
  into collapsible "details" blocks (each with a short, specific summary line) or footnotes. Caveats that change how a claim should
  be read get a footnote right on the claim.
- Numbers: keep the few that carry the claim in the mainline; move the rest into details.
- Figure text: a title that states the figure's claim (≤ 14 words), a one-sentence "look for" line (start with "Look for"), and a
  caption of ≤ 2 sentences saying exactly what is plotted. Keep the given figure ids; you decide where each figure goes.
- Terminology (use exactly these words): "trained gauge" (the tensors as training left them), "balanced gauge" (the same function
  rewritten with the change of basis that minimises the total squared weights; say "minimum-norm" at most once as a gloss),
  "gauge-free" (measured through the outputs). Never "min-norm gauge". "shrink factor" for how much of an earlier change's effect
  survives one more byte (1 = nothing forgotten).
- Every section may be read on its own: re-introduce the model in one short phrase and define each term the first time this
  section uses it (in a phrase or a footnote). Mention the appendix only as "the appendix (collapsed at the bottom of the page)".
- Never refer to figures by their ids; say "the figure below".
- Allowed HTML inside strings: <p>, <b>, <i>, <ul>, <ol>, <li>, <sub>, <sup>, <code> (and <a href> only where the facts give a link). Mark footnote references as [^1], [^2] …
  in the text; give the footnote texts in "footnotes" in order.
"""

SCHEMA_MAIN = """Output a single JSON object, no preamble, no code fences:
{"heading": "<section heading, a claim, ≤ 10 words>",
 "blocks": [ {"type": "text", "html": "..."},
             {"type": "figure", "id": "<figure id>"},
             {"type": "details", "summary": "<one specific line>", "html": "..."} ... ],
 "figures": {"<figure id>": {"title": "...", "look": "Look for ...", "caption": "..."}},
 "footnotes": ["...", ...]}
Every figure id listed in the facts must appear exactly once in blocks."""

SCHEMA_INTRO = """Output a single JSON object, no preamble, no code fences:
{"deck": "<one-sentence subtitle under the page title>",
 "blocks": [ {"type": "text", "html": "..."}, {"type": "details", "summary": "...", "html": "..."} ... ],
 "findings": ["<finding 1 as HTML, ≤ 30 words, ending with the section link text '(§1)'>", "...", "...", "..."],
 "footnotes": ["...", ...]}
The findings list is rendered as a numbered list after the blocks."""

SCHEMA_APP = """This is a collapsed appendix part with a fixed sequence of interactive figures (listed below, in order); you write
the prose that sits above the figures and every figure caption. Output a single JSON object, no preamble, no code fences:
{"summary": "<the one-line label of this collapsed part, ≤ 12 words>",
 "blocks": [ {"type": "text", "html": "..."}, {"type": "details", "summary": "...", "html": "..."} ... ],
 "captions": {"<figure id>": "<≤ 2 sentences: what is plotted and what to look at>"},
 "footnotes": ["...", ...]}
Keep the prose short: an orientation paragraph, then one details block per topic for the findings."""


def prompt(sec):
    facts = open(os.path.join(ED, f"{sec}.md")).read()
    schema = SCHEMA_INTRO if sec == "intro" else SCHEMA_APP if sec in APP else SCHEMA_MAIN
    p = STYLE + "\n" + schema + "\n\n=== FACTS FOR THIS SECTION ===\n" + facts
    notes = os.path.join(ED, f"notes_{sec}.md")
    prev = os.path.join(ED, f"out_{sec}.json")
    if os.path.exists(notes) and os.path.exists(prev):
        p += ("\n\n=== YOUR PREVIOUS DRAFT ===\n" + open(prev).read() +
              "\n\n=== REVIEW NOTES ON THAT DRAFT (fix all of these; keep what works) ===\n" + open(notes).read())
    return p


def run(sec):
    pf, of = os.path.join(ED, f"prompt_{sec}.txt"), os.path.join(ED, f"raw_{sec}.txt")
    open(pf, "w").write(prompt(sec))
    for attempt in range(3):
        r = subprocess.run([os.path.join(HERE, "gem.sh"), pf, of], capture_output=True, text=True, timeout=1200)
        if r.returncode == 0:
            out = re.sub(r"^```(?:json)?|```$", "", open(of).read().strip(), flags=re.M).strip()
            m = re.search(r"\{.*\}", out, flags=re.S)
            try:
                d = json.loads(m.group(0))
                json.dump(d, open(os.path.join(ED, f"out_{sec}.json"), "w"), indent=1, ensure_ascii=False)
                return sec, "ok"
            except Exception as e:  # noqa: BLE001
                err = f"bad json: {e}"
        else:
            err = r.stdout[-300:] + r.stderr[-300:]
    return sec, "FAILED " + err


if __name__ == "__main__":
    secs = sys.argv[1:] or ALL
    with ThreadPoolExecutor(4) as ex:
        for sec, st in ex.map(run, secs):
            print(sec, st, flush=True)
