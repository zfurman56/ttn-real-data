"""Mainline word count of index.html: all visible text excluding collapsibles (<details>), footnote lists/pop-ups, the appendix,
scripts/styles and SVG. Figure titles, look-for lines and captions count. Also counts figures.
Usage: python3 wordcount.py [-v]"""
import html as H
import os
import re
import sys

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")).read()
s = src[src.index('<div class="wrap">'):]
s = s[:s.index('<section id="appendix">')]
s = re.sub(r"<script.*?</script>|<style.*?</style>|<svg.*?</svg>", " ", s, flags=re.S)
s = re.sub(r"<details.*?</details>", " ", s, flags=re.S)
s = re.sub(r'<span class="fn-pop"[^>]*>.*?</span>', " ", s, flags=re.S)
s = re.sub(r'<ol class="footnotes">.*?</ol>', " ", s, flags=re.S)
s = re.sub(r'<nav class="toc">.*?</nav>', " ", s, flags=re.S)
s = re.sub(r'<table class="ladder">.*?</table>', " [ladder table] ", s, flags=re.S)
figs = len(re.findall(r'<figure class="fig"', s))
t = H.unescape(re.sub(r"<[^>]+>", " ", s))
t = re.sub(r"\s+", " ", t)
words = len(re.findall(r"[A-Za-z0-9χεℓβτ][^\s]*", t))
print(f"mainline words: {words}   figures: {figs}")
if "-v" in sys.argv:
    print(t)

if "-s" in sys.argv:
    def cnt(x):
        x = re.sub(r"<script.*?</script>|<style.*?</style>|<svg.*?</svg>|<details.*?</details>|<span class=\"fn-pop\"[^>]*>.*?</span>|<ol class=\"footnotes\">.*?</ol>", " ", x, flags=re.S)
        return len(re.findall(r"[A-Za-z0-9χεℓβτ][^\s]*", H.unescape(re.sub(r"<[^>]+>", " ", x))))
    a = src.index('<div class="wrap">'); b = src.index('<nav class="toc">')
    print("header+summary", cnt(src[a:b]))
    for sec in ["n1", "n2", "n3", "n4"]:
        i = src.index(f'<section id="{sec}">'); j = src.index("</section>", i); print(sec, cnt(src[i:j]))
