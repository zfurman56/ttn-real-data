"""Make a standalone view of one section of report2/index.html (everything else hidden), screenshot it and extract its text — for
cold-read reviews by agents that see nothing but that section.
Usage: python report2/section_view.py <outdir> s1 s2 ... | intro | appA ...  (details blocks are rendered open in the text dump)"""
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
  const wrap = document.querySelector('.wrap'); const kids = Array.from(wrap.children);
  let on = false;
  kids.forEach(el => {
    if (want === 'intro') { on = !el.matches('h2') && (on || el.matches('header.top')); if (el.matches('h2')) on = false; }
    else if (want.startsWith('app')) { const id = 'app-' + want.slice(3).toLowerCase(); on = el.id === id; if (on) el.open = true; }
    else { if (el.matches('h2')) on = el.id === want; }
    if (!on) el.style.display = 'none';
  });
  if (want === 'intro') document.querySelectorAll('.gem-top').forEach(e => e.style.display = 'none');
  document.querySelectorAll('details.more').forEach(d => d.open = true);
});
</script>"""


def text_of(src, want):
    """Rough text dump of the section (from the built HTML, not the rendered DOM)."""
    if want == "intro":
        a = src.index('<header class="top">'); b = src.index('<h2 id="s1"')
    elif want.startswith("app"):
        a = src.index(f'id="app-{want[3:].lower()}"')
        nxt = src.find('<details class="app"', a + 10)
        b = nxt if nxt > 0 else src.index("</details>", a)
    else:
        a = src.index(f'<h2 id="{want}"'); m = re.search(r'<h2 id="', src[a + 5:]); b = a + 5 + m.start() if m else len(src)
    s = src[a:b]
    s = re.sub(r"<script.*?</script>|<style.*?</style>|<svg.*?</svg>", " ", s, flags=re.S)
    s = re.sub(r'<span class="fn-pop"[^>]*>.*?</span>', "", s, flags=re.S)
    s = re.sub(r"<(td|th)[^>]*>", " | ", s)
    s = re.sub(r"</(p|li|h[1-6]|tr|div|table|summary|figcaption|details)>", "\n", s)
    s = re.sub(r"<summary>", "\n[collapsible] ", s)
    s = H.unescape(re.sub(r"<[^>]+>", " ", s))
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n", s).strip()


def main():
    out, secs = sys.argv[1], sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    src = open(os.path.join(HERE, "index.html")).read()
    for w in secs:
        page = os.path.join(out, f"view_{w}.html")
        open(page, "w").write(src.replace("</body>", JS % w + "</body>") if "</body>" in src else src + JS % w)
        png = os.path.join(out, f"view_{w}.png")
        subprocess.run([CHROME, "--headless=new", "--no-sandbox", "--hide-scrollbars", "--window-size=1200,9000",
                        "--virtual-time-budget=15000", f"--screenshot={png}", "file://" + page], capture_output=True, timeout=180)
        try:  # trim the empty bottom and split into ≤ 2400 px parts
            from PIL import Image
            import numpy as np
            im = Image.open(png).convert("RGB"); a = np.asarray(im.convert("L"))
            rows = np.where((a < 240).sum(1) > 5)[0]; H_ = int(rows.max()) + 30 if len(rows) else im.height
            for k, y in enumerate(range(0, H_, 2400)):
                im.crop((0, y, im.width, min(H_, y + 2400))).save(os.path.join(out, f"view_{w}_{k + 1}.png"))
            os.remove(png)
        except Exception as e:  # noqa: BLE001
            print("screenshot split failed", e)
        open(os.path.join(out, f"text_{w}.txt"), "w").write(text_of(src, w))
        print(w, "ok")


if __name__ == "__main__":
    main()
