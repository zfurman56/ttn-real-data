#!/bin/bash
# Report horizontal overflow at a given width (headless=old honours widths < 500px). Usage: overflow_check.sh WIDTH
W=${1:-400}
C=~/.cache/ms-playwright/chromium-1134/chrome-linux/chrome
D=$(dirname "$(readlink -f "$0")")
sed 's|</body>|<script>window.addEventListener("load",()=>setTimeout(()=>{const w=document.documentElement.clientWidth;const bad=[...document.querySelectorAll("body *")].filter(e=>{const r=e.getBoundingClientRect();return r.right>w+1\&\&r.width>0}).slice(0,8).map(e=>e.tagName+"."+e.className+":"+Math.round(e.getBoundingClientRect().right));document.body.setAttribute("data-ov","sw="+document.documentElement.scrollWidth+" cw="+w+" "+bad.join(" "))},1500))</script></body>|' "$D/preview.html" > "$D/shots/ov.html"
timeout 90 taskset -c 20-23 $C --headless=old --no-sandbox --window-size=$W,900 --virtual-time-budget=6000 --dump-dom "file://$D/shots/ov.html" 2>/dev/null | grep -o 'data-ov="[^"]*"'
