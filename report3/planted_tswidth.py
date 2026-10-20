import os
import json, sys, numpy as np
def cross(t, y, thr):
    for n in range(1, len(y)):
        if y[n-1] < thr <= y[n]:
            lt = np.log(t[n-1]) + (thr - y[n-1])/(y[n]-y[n-1])*(np.log(t[n])-np.log(t[n-1])); return float(np.exp(lt))
    return None
for r in sys.argv[1:]:
    d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', '_planted', f'{r}_ts.json'))); ks = sorted(d, key=int)
    t = np.array([int(k) for k in ks], float); a = np.array([d[k]['a'] for k in ks])
    rho = float(r.split('_r')[1].split('_')[0]) if '_r0.' in r else 0.0
    if rho == 0: print(r, 'twin: max|a|', float(np.abs(a[t > 25000]).max())); continue
    astar = np.arctanh(rho); af = float(np.mean(a[-5:]))
    m = t > 0
    out = {}
    for ref, nm in ((astar, 'a*'), (af, 'a_final')):
        t10, t50, t90 = (cross(t[m], a[m], q*ref) for q in (0.1, 0.5, 0.9))
        out[nm] = (t10, t50, t90, (np.log10(t90/t10) if t10 and t90 else None))
    print(r, 'a* %.3f a_final %.3f' % (astar, af), {k: tuple(None if v is None else round(v, 3) if isinstance(v, float) and v < 10 else (None if v is None else int(v)) for v in vals) for k, vals in out.items()})
