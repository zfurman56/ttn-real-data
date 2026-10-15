"""Gemini 3.1 Pro (CLI) writes the top summary and one short blurb per section of the built structure report.
Reads report2/index.html, writes report2/gemini/{summary,s1,s2,s3,s4,s4b,s5,s6}.html. Run from the repo root; the CLI runs in an
empty temporary directory so it cannot read or touch the project."""
import html
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECTIONS = ["s1", "s2", "s3", "s4", "app"]


def page_text():
    src = open(os.path.join(ROOT, "report2", "index.html")).read()
    for pat in (r"<script.*?</script>", r"<style.*?</style>", r"<aside class=.gem.*?</aside>", r"<div class=\"gem.*?</div>\s*</div>"):
        src = re.sub(pat, " ", src, flags=re.S)
    src = re.sub(r"<(td|th)[^>]*>", " | ", src)
    src = re.sub(r"</(p|li|h[1-6]|tr|div|table)>", "\n", src)
    txt = html.unescape(re.sub(r"<[^>]+>", " ", src))
    txt = re.sub(r"[ \t]+", " ", txt)
    return re.sub(r"\n\s*\n+", "\n", txt).strip()


PROMPT = """Below is the full text of an interactive research report (figures omitted; their captions and "Look for" lines are
included) about what the parts of trained tensor networks compute. The reader is a tensor-network learning theorist who will skim
first and then dig into a few figures. Write, in your own voice:
- "summary": the summary shown at the very top of the report: 4-5 numbered points (use <ol><li>), under 170 words in total, concrete,
  with the key numbers, including the main caveat. Lead with what the reader will find most surprising.
- one blurb for each main section, keys "s1" (§1), "s2" (§2), "s3" (§3), "s4" (§4): 1-3 sentences (under 60 words) saying what the
  reader should take away and what to look at in the section's main figure.
- "app": 1-2 sentences telling the reader what is in the appendix and when it is worth opening.
Only state things the report supports; do not add interpretations it does not make. Output a single JSON object with exactly those
keys whose values are HTML strings using only <ol>, <ul>, <li>, <p>, <b>, <i>. No preamble, no code fences.

=== REPORT TEXT ===
"""


def main():
    txt = page_text()
    fb = os.path.join(ROOT, "report2", "gemini_feedback.txt")
    feedback = ("\n\n=== REVIEWER FEEDBACK ON YOUR PREVIOUS DRAFT ===\n" + open(fb).read()) if os.path.exists(fb) else ""
    work = tempfile.mkdtemp(prefix="gem_")
    env = {**os.environ, "PATH": os.path.expanduser("~/.nvm/versions/node/v22.23.3/bin") + ":" + os.environ.get("PATH", "")}
    r = subprocess.run(["gemini", "--skip-trust", "-m", "gemini-3.1-pro-preview", "-p", PROMPT + txt + feedback], cwd=work, env=env,
                       capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    out = re.sub(r"^```(?:json)?|```$", "", r.stdout.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", out, flags=re.S)
    if not m:
        sys.exit("no JSON in Gemini output:\n" + out[:3000] + "\n" + r.stderr[-2000:])
    d = json.loads(m.group(0))
    os.makedirs(os.path.join(ROOT, "report2", "gemini"), exist_ok=True)
    for k in ["summary"] + SECTIONS:
        v = re.sub(r"<(?!/?(ol|ul|li|p|b|i)\b)[^>]*>", "", d.get(k, ""))  # keep only the allowed tags
        open(os.path.join(ROOT, "report2", "gemini", f"{k}.html"), "w").write(v)
        print(f"--- {k}\n{v}\n")
    print(f"[{len(txt)} chars of report text sent]")


if __name__ == "__main__":
    main()
