"""Gemini 4 writes the fidelity brief from edit/brief.md (+ review notes edit/notes_brief.md with the previous draft).
Output edit/out_brief.json.  Usage: python3 gemini_brief.py"""
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ED = os.path.join(HERE, "edit")
AGY = "/home/ubuntu/work/ttn-real-data/report2/agy4.sh"

STYLE = """You are writing and designing a SMALL weekly brief that a PhD student presents to their advisor at a weekly meeting. You own
the writing and presentation decisions (structure, what goes in the mainline vs collapsibles/footnotes, which figures to use). The facts
below are the only content: do not add claims, numbers or interpretations they do not contain; drop whatever is below the bar.

The question the brief answers: what evidence is there that the simplified models reflect the original TinyStories slow regime?

The reader (the advisor) knows the project and saddle-to-saddle theory; they want the answer, the evidence and its strength, and what
is open, in 2–3 minutes. Their instructions: "Be selective. Maximise information value per unit of reading time. Inline details go in
collapsibles and footnotes. No references to previous versions, other documents or internal codenames. Don't overclaim."

HARD BUDGET: the mainline (all visible text outside collapsibles and footnotes, INCLUDING the title, deck, short answer, headings, figure
titles, look-for lines and captions) ≤ 350 words, and ≤ 3 figures in the mainline (a figure may also sit inside a collapsible, which does
not count). No appendix; at most a few collapsibles, each short. Count your words.

Voice: how a sharp student talks to their advisor: direct, active, first person plural ("we trained…", "we see…"), plain words,
complete sentences (not telegraphic jargon), honest about strength ("well supported", "plausible but unconfirmed"). Define a symbol in a
few words the first time it appears in the mainline, or use plain words.

Suggested shape (change it if you have a better one within the budget): a 2–3 sentence short answer; figure 1 student vs TinyStories
twin; figure 2 the key numbers along the ladder; optional figure 3 (or put it in a collapsible); "What's solid / what isn't" in 3–4
bullets; "Next" in 2 bullets.

Figure text: title ≤ 10 words, a short "look for" line (start with "Look for", ≤ 16 words), a one-sentence caption (≤ 22 words).
Allowed HTML in strings: <p>, <b>, <i>, <ul>, <ol>, <li>, <sub>, <sup>, <table>, <tr>, <th>, <td>. Footnote markers [^1], [^2] … with the
texts in "footnotes".

Output a single JSON object, no preamble, no code fences:
{"title": "<2–5 words>", "deck": "<≤ 14 words>", "answer_html": "<the short answer, 2–3 sentences>",
 "blocks": [ {"type": "h3", "text": "..."}, {"type": "text", "html": "..."}, {"type": "figure", "id": "<twin|rungs|eps>"},
             {"type": "details", "summary": "<one line>", "html": "...", "figure": "<optional figure id inside the collapsible>"} ... ],
 "figures": {"<id>": {"title": "...", "look": "Look for ...", "caption": "..."}},
 "footnotes": ["..."]}
Include in "figures" only the ids you use (in a figure block or as a collapsible's figure)."""


def main():
    p = STYLE + "\n\n=== FACTS ===\n" + open(os.path.join(ED, "brief.md")).read()
    notes, prev = os.path.join(ED, "notes_brief.md"), os.path.join(ED, "out_brief.json")
    if os.path.exists(notes) and os.path.exists(prev):
        p += "\n\n=== YOUR PREVIOUS DRAFT ===\n" + open(prev).read() + "\n\n=== REVIEW NOTES (fix all, in your own words; keep what works) ===\n" + open(notes).read()
    pf, of = os.path.join(ED, "prompt_brief.txt"), os.path.join(ED, "raw_brief.txt")
    open(pf, "w").write(p)
    for _ in range(3):
        r = subprocess.run(["taskset", "-c", "20-23", AGY, pf, of], capture_output=True, text=True, timeout=1800)
        if r.returncode == 0:
            m = re.search(r"\{.*\}", open(of).read(), flags=re.S)
            try:
                d = json.loads(m.group(0))
            except Exception as e:  # noqa: BLE001
                print("bad json", e); continue
            if os.path.exists(prev):
                k = 1
                while os.path.exists(os.path.join(ED, f"hist_brief_{k}.json")):
                    k += 1
                os.replace(prev, os.path.join(ED, f"hist_brief_{k}.json"))
            json.dump(d, open(prev, "w"), indent=1, ensure_ascii=False)
            print("ok"); return
        print("fail", r.stdout[-300:], r.stderr[-300:])


if __name__ == "__main__":
    main()
