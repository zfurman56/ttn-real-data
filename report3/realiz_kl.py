"""quick exact-KL trajectories of realizable-teacher runs (report3/realiz.py): python report3/realiz_kl.py RUN [RUN ...]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import realiz as R

for run in sys.argv[1:]:
    d = os.path.join(R.RESULTS, run)
    st = sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_"))
    if not st:
        continue
    law = run.split("_")[2]
    P = np.load(os.path.join(R.ENUM, law + ".npz"))["P"]
    pick = sorted({min(st, key=lambda s: abs(np.log(s + 1) - np.log(t))) for t in (1e3, 3e3, 1e4, 2e4, 3e4, 5e4, 1e5, 2e5, 3e5, 4e5)})
    row = []
    for s in pick:
        z = np.load(os.path.join(d, f"ckpt_{s}.npz"))
        row.append("%dk:%.2e" % (s // 1000, R.kl_bits({k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(R.KEYS)}, P)))
    print("%-40s" % run, " ".join(row), flush=True)
