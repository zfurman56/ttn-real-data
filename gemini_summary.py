"""Ask Gemini 3.1 Pro (CLI) for a short independent summary of the built report's text -> report/gemini_summary.html"""
import html
import os
import re
import subprocess
import sys
import tempfile

src = open("report/index.html").read()
src = re.sub(r"<script.*?</script>", " ", src, flags=re.S)
src = re.sub(r"<style.*?</style>", " ", src, flags=re.S)
src = re.sub(r"<aside class='gem'>.*?</aside>", " ", src, flags=re.S)  # never feed it its own previous summary
src = re.sub(r"<(td|th)[^>]*>", " | ", src)
src = re.sub(r"</(p|li|h[1-6]|tr|div|table)>", "\n", src)
txt = html.unescape(re.sub(r"<[^>]+>", " ", src))
txt = re.sub(r"[ \t]+", " ", txt)
txt = re.sub(r"\n\s*\n+", "\n", txt).strip()
prompt = ("Below is the full text of a research report (figures omitted). Write a short summary to appear at the very top of the "
          "report, for a reader who knows machine learning but not tensor networks: 4-6 bullet points, under 170 words total, plain and "
          "concrete, with the key numbers. Only state things the report supports; include the main caveat. Output only HTML using <ul>, "
          "<li>, <b> and <i> tags, no preamble, no code fences.\n\n=== REPORT TEXT ===\n" + txt)
work = tempfile.mkdtemp(prefix="gem_")  # empty, untrusted-free working dir for the CLI
r = subprocess.run(["gemini", "--skip-trust", "-m", "gemini-3.1-pro-preview", "-p", prompt], cwd=work,
                   capture_output=True, text=True, timeout=600)
out = r.stdout.strip()
out = re.sub(r"^```(?:html)?|```$", "", out, flags=re.M).strip()
m = re.search(r"<ul.*</ul>", out, flags=re.S)
if not m:
    sys.exit("no <ul> in Gemini output:\n" + out[:2000] + "\n" + r.stderr[-2000:])
clean = re.sub(r"<(?!/?(ul|li|b|i)\b)[^>]*>", "", m.group(0))  # keep only the allowed tags
open("report/gemini_summary.html", "w").write(clean)
print(clean)
print(f"\n[{len(txt)} chars of report text sent]")
