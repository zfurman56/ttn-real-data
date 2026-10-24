"""Gemini 4 writes the slow-regime evidence page one section at a time (adapted from report2/gemini_write.py).
Each call sees only its own fact sheet (edit/<sec>.md + edit/_common.md), never the other sections, so the text cannot lean on context
the reader of that section lacks. Output: edit/out_<sec>.json. Reviewer notes in edit/notes_<sec>.md (fact-check corrections,
cold-reader confusions) are appended together with the previous draft, and Gemini rewrites in its own words.

Usage: python3 gemini_write.py [sec ...]   (default: all)"""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ED = os.path.join(HERE, "edit")
AGY = "/home/ubuntu/work/ttn-real-data/report2/agy4.sh"
MAIN = ["n1", "n2", "n3", "n4"]
ABSORB = {"n1": ["s1"], "n2": ["s2", "s3", "s4", "s5", "s6"], "n3": ["s7"], "n4": ["s8"]}
ALL = ["intro"] + MAIN + ["app"]

STYLE = """You are the writer and editor of one section of a single web page that presents research evidence about the "slow regime"
of a tied matrix product state (MPS) language model. You have full editorial control over wording, order and presentation inside this
section. The facts below are the only content: do not add claims, numbers, mechanisms or interpretations that they do not contain
(you may drop minor facts).

The reader: a theoretical ML researcher who knows deep-linear-network and saddle-to-saddle learning theory very well, skeptical, wants
evidence that is both important and quick to be convinced by, dislikes descriptive "interpretability slop" and overclaiming. They skim
first, then open the details they care about.

The reader's own instructions: "Be selective. Maximise information value per unit of reading time. Inline details go in collapsibles and
footnotes, not in the mainline. No references to previous versions, other documents or internal codenames. Don't overclaim. No mechanism
is established. The page presents what we know, the evidence and its strength, and what's open."

Voice. Write the way this reader writes: direct, active, first person plural for what we did ("we planted...", "we removed..."),
plain words, normal sentence lengths that carry linked logic (not chopped one-idea-per-sentence fragments, which this reader called
"really passive and stilted"). An example of the reader's own voice: "Be selective. Maximise information value per unit of reading
time (importance × how quickly it can be conveyed). Everything below the bar goes in an appendix." Another: "this seems cool but is a
bit overwhelming and hard to follow - hard to separate whats important from what's not."

Section shape:
- HARD BUDGET: the reader wants the whole page's mainline (all visible text outside collapsibles, footnotes and the appendix,
  INCLUDING figure titles, look-for lines and captions) to be ≤ ~700 words, readable in 5 minutes. This section's budget is given in its
  facts; stay under it. Count your words. Mainline = the claim and the 1–2 numbers that carry it; one short lead-in per figure at most.
- Right after the opening, one collapsible holding the setup and the definitions this section uses (keep it short; the appendix has a
  full setup-and-definitions part, which you may point to as "the appendix at the bottom of the page").
- Exact numbers, tables, controls and secondary results go into collapsible "details" blocks, each with a short, specific summary line.
- Caveats that change how a claim should be read are footnotes on that claim ([^1] markers).
- Re-introduce the model in one short phrase and define every term the first time this section uses it (the reader may land here
  without reading anything else). Never refer to other sections by number, never say "as above"/"earlier"/"see previous", never refer
  to figures by id ("the figure below" is fine). Mention the appendix only as "the appendix at the bottom of the page".
- Hedge exactly as much as the facts do: "consistent with", "suggests", "we have not tested" where the facts say so. Never "proves",
  "demonstrates the mechanism", "confirms", "perfectly", "only", "zero role".
- Figure text: a title that states what the figure shows (≤ 10 words), a short "look for" line (start with "Look for", ≤ 18 words), and
  a caption of ONE short sentence (≤ 25 words) saying what is plotted; details go in a collapsible. Keep the given figure ids.
- Notation: write the long-range information as I<sub>&gt;k</sub>, halfway times as t<sub>50</sub>, memory length as ℓ, init scale as
  ε, bond dimension as χ. Allowed HTML inside strings: <p>, <b>, <i>, <ul>, <ol>, <li>, <sub>, <sup>, <code>, <table>, <tr>, <th>, <td>.
  Mark footnote references as [^1], [^2] … in the text and give the footnote texts in "footnotes", in order.
"""

SCHEMA_MAIN = """Output a single JSON object, no preamble, no code fences:
{"heading": "<section heading: a claim or a plain question, ≤ 10 words, no numbering>",
 "blocks": [ {"type": "text", "html": "..."},
             {"type": "figure", "id": "<figure id>"},
             {"type": "h3", "text": "<short sub-heading, only where the facts ask for sub-items>"},
             {"type": "details", "summary": "<one specific line>", "html": "...", "figure": "<optional figure id shown inside this collapsible>"} ... ],
 "figures": {"<figure id>": {"title": "...", "look": "Look for ...", "caption": "..."}},
 "footnotes": ["...", ...]}
Every figure id listed in the facts must appear exactly once (as a figure block, or as the "figure" of a details block when the facts
say it lives in a collapsible). If the facts list no figure, use no figure blocks."""

SCHEMA_INTRO = """Output a single JSON object, no preamble, no code fences:
{"title": "<page title, 2–5 words>",
 "deck": "<one-sentence subtitle under the title, ≤ 30 words>",
 "blocks": [ {"type": "text", "html": "..."}, {"type": "details", "summary": "...", "html": "..."} ... ],
 "footnotes": ["...", ...]}
The blocks are the summary at the top of the page: the reader's 2-minute version of everything."""

SCHEMA_APP = """Output a single JSON object, no preamble, no code fences:
{"parts": [ {"id": "a1", "summary": "<the one-line label of this collapsed part, ≤ 12 words>", "html": "<the part's content>"}, ... ],
 "footnotes": ["...", ...]}
One part per id in the facts, in order. Tables are welcome where the facts are tabular."""


def prompt(sec):
    facts = open(os.path.join(ED, f"{sec}.md")).read()
    common = open(os.path.join(ED, "_common.md")).read() if sec in MAIN or sec == "intro" else ""
    schema = SCHEMA_INTRO if sec == "intro" else SCHEMA_APP if sec == "app" else SCHEMA_MAIN
    p = STYLE + "\n" + schema + "\n\n=== FACTS FOR THIS SECTION ===\n" + facts + "\n" + common
    for old in ABSORB.get(sec, []):
        fo = os.path.join(ED, "old", f"out_{old}.json")
        if os.path.exists(fo):
            p += f"\n\n=== MATERIAL: YOUR EARLIER (FACT-CHECKED) DRAFT OF OLD SECTION {old}, WHICH THIS SECTION ABSORBS ===\n" + open(fo).read()
    notes = os.path.join(ED, f"notes_{sec}.md")
    prev = os.path.join(ED, f"out_{sec}.json")
    if os.path.exists(notes) and os.path.exists(prev):
        p += ("\n\n=== YOUR PREVIOUS DRAFT ===\n" + open(prev).read() +
              "\n\n=== REVIEW NOTES ON THAT DRAFT (fix all of these in your own words; keep what works) ===\n" + open(notes).read())
    return p


def run(sec):
    pf, of = os.path.join(ED, f"prompt_{sec}.txt"), os.path.join(ED, f"raw_{sec}.txt")
    open(pf, "w").write(prompt(sec))
    err = ""
    for attempt in range(3):
        r = subprocess.run(["taskset", "-c", "20-23", AGY, pf, of], capture_output=True, text=True, timeout=1800)
        if r.returncode == 0:
            out = re.sub(r"^```(?:json)?|```$", "", open(of).read().strip(), flags=re.M).strip()
            m = re.search(r"\{.*\}", out, flags=re.S)
            try:
                d = json.loads(m.group(0))
                prev = os.path.join(ED, f"out_{sec}.json")
                if os.path.exists(prev):  # keep the history of drafts
                    k = 1
                    while os.path.exists(os.path.join(ED, f"hist_{sec}_{k}.json")):
                        k += 1
                    os.replace(prev, os.path.join(ED, f"hist_{sec}_{k}.json"))
                json.dump(d, open(prev, "w"), indent=1, ensure_ascii=False)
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
