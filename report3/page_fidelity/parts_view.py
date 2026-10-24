"""Cold-read views of three parts of the brief (A: header+answer+first figure, B: the ladder figure, C: bullets+footnotes), with
collapsibles open. -> cold/<round>/part_<X>.png + part_<X>.txt.  Usage: python3 parts_view.py cold/r1"""
import os
import re
import subprocess
import sys
import html as H

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = os.path.expanduser("~/.cache/ms-playwright/chromium-1134/chrome-linux/chrome")
JS = """<script>
window.addEventListener('load', () => {
  document.querySelectorAll('details').forEach(d => d.open = true);
  const part = '%s';
  const wrap = document.querySelector('.wrap'); const main = document.querySelector('main.brief');
  const kids = Array.from(main.children);
  const iR = kids.findIndex(e => e.id === 'fig-rungs'); const iH = kids.findIndex(e => e.matches('h3'));
  kids.forEach((e, i) => {
    let on = part === 'A' ? i < iR - (kids[iR - 1] && kids[iR - 1].matches('div.col') ? 1 : 0) : part === 'B' ? (i >= iR - (kids[iR - 1] && kids[iR - 1].matches('div.col') ? 1 : 0) && i < iH) : i >= iH;
    if (!on) e.style.display = 'none';
  });
  if (part !== 'A') { document.querySelector('header.top').style.display = 'none'; document.querySelector('.summary').style.display = 'none'; }
  if (part !== 'C') document.querySelectorAll('ol.footnotes').forEach(e => e.style.display = 'none');
});
</script>"""


def main():
    out = os.path.abspath(sys.argv[1]); os.makedirs(out, exist_ok=True)
    src = open(os.path.join(HERE, "preview.html")).read()
    for p in "ABC":
        page = os.path.join(out, f"part_{p}.html")
        open(page, "w").write(src.replace("</body>", JS % p + "</body>"))
        png = os.path.join(out, f"part_{p}.png")
        subprocess.run(["taskset", "-c", "20-23", CHROME, "--headless=new", "--no-sandbox", "--hide-scrollbars", "--window-size=1200,5000",
                        "--virtual-time-budget=9000", f"--screenshot={png}", "file://" + page], capture_output=True, timeout=180)
        from PIL import Image
        import numpy as np
        im = Image.open(png).convert("RGB"); a = np.asarray(im.convert("L"))
        rows = np.where((np.abs(a.astype(int) - int(a[-3, 3])) > 12).sum(1) > 5)[0]
        im.crop((0, 0, im.width, int(rows.max()) + 30)).save(png)
        # text via dump-dom of the rendered page
        dom = subprocess.run(["taskset", "-c", "20-23", CHROME, "--headless=new", "--no-sandbox", "--virtual-time-budget=9000", "--dump-dom",
                              "file://" + page], capture_output=True, text=True, timeout=180).stdout
        print(p, "ok", Image.open(png).size)
    print("done")


if __name__ == "__main__":
    main()
