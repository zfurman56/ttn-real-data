"""Score the planted lag ladder (lr 0.005, tied, rho 0.125) against the pre-registered laws in report3/data/planted.json.
python report3/planted_lag_report.py      (needs report3/planted.py measure for each run first)
Per lag: a(eta t) at 500/1000/2000/3000, post-escape minimum, growth rate in the exponential window, crossing of 0.05 a*,
the carrier gamma_d at eta t 200 and at the end, and the measured-gamma forecast lam4 W(d)/W(4) (gamma_d(200)/gamma_4(200))^2."""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import planted as P
runs = {1: 'r3_p_lag_d1', 4: 'r3_p_b1_r0.125_d4_t_lr0.005', 5: 'r3_p_lag_d5', 6: 'r3_p_lag_d6', 8: 'r3_p_lag_d8', 12: 'r3_p_lag_d12', '4gap6': 'r3_p_lag_d4_gap6'}
W = lambda d, gap=0: (17 - d) / (16 * (d + 2 + gap))
lam4, g4 = 4.11e-3, 0.123
for key, r in runs.items():
    try: tr = P.load_trace(r)
    except FileNotFoundError: print(key, 'not measured yet'); continue
    cfg, meta, _ = P.load_run(r); ast = meta['exact']['a_star_bayes0']
    t = np.array([x['step'] for x in tr]) * cfg['lr']; a = np.array([x['a0'] for x in tr]); g = np.array([x['gamma_d'] for x in tr])
    m = (t > 150) & (a > 0); tm, am = t[m], a[m]; i0 = int(np.argmin(am)); lo = am[i0]
    w = (tm >= tm[i0]) & (am >= 2 * lo) & (am <= ast / 4)
    lam = np.polyfit(tm[w], np.log(am[w]), 1)[0] if w.sum() >= 3 else float('nan')
    cr = next((float(tm[n]) for n in range(1, len(tm)) if am[n - 1] < 0.05 * ast <= am[n]), None)
    d = 4 if key == '4gap6' else key; gap = 6 if key == '4gap6' else 0
    g200 = float(np.interp(200, t, g))
    fc = lam4 * W(d, gap) / W(4) * (g200 / g4) ** 2
    print(f"d={key}: a(500,1000,2000,3000)=" + ' '.join(f'{np.interp(e, t, a):.2e}' if e <= t.max() else '  n/a  ' for e in (500, 1000, 2000, 3000))
          + f" | min {lo:.1e}@{tm[i0]:.0f} | rate {lam:.2e}/eta t | t(0.05a*) {cr} | gamma_d 200/end {g200:.3f}/{g[-1]:.3f} | measured-gamma forecast {fc:.2e}")
