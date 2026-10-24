"""Standalone view of one section of page/preview.html (everything else hidden), screenshot + text dump, for cold reads by agents
that see nothing but that section (adapted from report2/section_view.py).
Usage: python3 section_view.py <outdir> intro s1 s2 ... app   (collapsibles are rendered open, in the screenshot and the text)"""
import html as H
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1134/chrome-linux/chrome")

JS = """<script>
window.addEventListener('load', () => {
  const want = '%s';
  const wrap = document.querySelector('.wrap');
  Array.from(wrap.children).forEach(el => {
    let on;
    if (want === 'intro') on = el.matches('header.top') || el.matches('.summary');
    else if (want === 'app') on = el.id === 'appendix';
    else on = el.id === want;
    if (!on) el.style.display = 'none';
  });
  document.querySelectorAll('details').forEach(d => d.open = true);
});
</script>"""


def text_of(src, want):
    if want == "intro":
        a = src.index('<header class="top">'); b = src.index('<nav class="toc">')
    elif want == "app":
        a = src.index('<section id="appendix">'); b = src.index('<div class="foot">')
    else:
        a = src.index(f'<section id="{want}">'); b = src.index("</section>", a)
    s = src[a:b]
    s = re.sub(r"<script.*?</script>|<style.*?</style>|<svg.*?</svg>", " ", s, flags=re.S)
    s = re.sub(r'<span class="fn-pop"[^>]*>.*?</span>', "", s, flags=re.S)
    s = re.sub(r'<div class="plot" data-fig="(\w+)"></div>', r"\n[plot: see screenshot]\n", s)
    s = re.sub(r"<(td|th)[^>]*>", " | ", s)
    s = re.sub(r"</(p|li|h[1-6]|tr|div|table|summary|figcaption|details)>", "\n", s)
    s = re.sub(r"<summary>", "\n[collapsible] ", s)
    s = re.sub(r"<sub>(.*?)</sub>", r"_\1", s)
    s = re.sub(r"<sup>(.*?)</sup>", r"^\1", s)
    s = H.unescape(re.sub(r"<[^>]+>", " ", s))
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n", s).strip()


def main():
    out, secs = os.path.abspath(sys.argv[1]), sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    src = open(os.path.join(HERE, "preview.html")).read()
    for w in secs:
        page = os.path.join(out, f"view_{w}.html")
        open(page, "w").write(src.replace("</body>", JS % w + "</body>"))
        png = os.path.join(out, f"view_{w}.png")
        subprocess.run(["taskset", "-c", "20-23", CHROME, "--headless=new", "--no-sandbox", "--hide-scrollbars", "--window-size=1200,7000",
                        "--virtual-time-budget=10000", f"--screenshot={png}", "file://" + page], capture_output=True, timeout=180)
        from PIL import Image
        import numpy as np
        im = Image.open(png).convert("RGB"); a = np.asarray(im.convert("L"))
        rows = np.where((np.abs(a.astype(int) - int(a[5, 5])) > 12).sum(1) > 5)[0]
        H_ = int(rows.max()) + 30 if len(rows) else im.height
        k = 0
        for k, y in enumerate(range(0, H_, 2000)):
            im.crop((0, y, im.width, min(H_, y + 2000))).save(os.path.join(out, f"view_{w}_{k + 1}.png"))
        os.remove(png)
        open(os.path.join(out, f"text_{w}.txt"), "w").write(text_of(src, w))
        print(w, "ok", k + 1, "images")


if __name__ == "__main__":
    main()
