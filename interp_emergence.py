"""When do the chi=64 chain's interpretable features appear during training, and in what order? (report 2, "interp_emergence")

Runs (checkpoints from structure_emergence / run_sweeps g_emg_final): emg_chain_adam (Adam, copy init = the published recipe),
emg_chain_sgd (plain SGD, small balanced init), controls emg_chain_adam_bal (Adam from the SGD init), emg_chain_sgd_copy (SGD
from the copy init). Per checkpoint, on FIXED held-out data (identical for every checkpoint):
  bpb        : val bits/byte at t >= 8 on the probe windows (gauge-free); the last-position curve is reused from emergence.json
  lag memory : linear softmax-probe information about x_{t-j}, j = 0..6, from the normalised state h_t (t >= 8, 16-byte val
               windows): I_j = H(x_{t-j}) - held-out probe cross-entropy (bits). H = held-out CE of the fit-split marginal.
               Fit split / eval split = val windows before / after the median text position (disjoint text).  [gauge-free up to
               the state normalisation; linear probes are invariant to invertible linear maps of the features]
  reset      : per-step shrink factor of the centred-logit difference after a one-letter change, by the class of the consumed
               byte (letter / space / newline / sentence end); structure_chain_behaviour.memory_pairs/memory_analysis on a
               fixed set of ~4000 pairs. Reset selectivity = log(f_letter / f_space) (> 0: spaces erase more). [gauge-free]
  leg classes: max byte-class eta^2 over the top-5 input-leg Tucker directions of A (structure_chain_params.input_leg_scores,
               trained gauge), with a null from random leg directions of the same checkpoint.
  word pos   : held-out linear-probe accuracy for the position in the current word (letters since the last non-letter,
               0..5+, 0 = x_t is not a letter); eta^2 of the leading in-state Tucker direction (trained gauge) for the
               after-space indicator [x_t == ' '] (in-0 and max over in-0..2), with a random-direction null.
Onsets: step at which a feature first reaches half its final value (abs) and half its rise from step 0 (rel), log-interpolated.

python interp_emergence.py [run_key ...] [--test]   -> report2/data/interp_emergence.json (per-checkpoint cache in CACHE)
"""
import json
import os
import pickle
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import structure_chain_behaviour as SB  # noqa: E402  (enables x64)
import structure_chain_params as SP  # noqa: E402
import analysis as AN  # noqa: E402
import data as D  # noqa: E402
import train as T  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "report2", "data", "interp_emergence.json")
CACHE = os.environ.get("IEMG_CACHE", "/tmp/claude-1000/-lambda-nfs-general-experiments/ba66bc31-a4c8-4451-a120-b6665fe0ddc0/"
                                     "scratchpad/interp_emg_cache")
EMG = os.path.join(HERE, "report2", "data", "emergence.json")
RUNS = {"chain_adam": "emg_chain_adam", "chain_sgd": "emg_chain_sgd", "chain_adam_bal": "emg_chain_adam_bal",
        "chain_sgd_copy": "emg_chain_sgd_copy"}
REF = "txt_mps_chi64_lr0.003_ce"  # the published chi=64 model, as a cross-check of the final checkpoint
N_WIN = int(os.environ.get("IEMG_NWIN", 16000))
N_PAIRS_WIN = int(os.environ.get("IEMG_NPAIRS", 4000))
T_MIN, LAGS, POS_CAP = 8, list(range(7)), 5
MATCH_LEVELS = [4.0, 3.0, 2.5, 2.0, 1.75, 1.5, 1.4, 1.35, 1.3]
LAM, ITERS = 1e-4, int(os.environ.get("IEMG_ITERS", 400))
FEATURES = ["lag0", "lag1", "lag2", "lag3", "lag4", "lag5", "lag6", "reset_space", "reset_newline", "leg_eta2", "wordpos_acc",
            "in0_space_eta2"]


def r4(x):
    return SP.r4(x)


# ---------------------------------------------------------------------------------------------- fixed data
class Data:
    def __init__(self):
        self.T = SB.Text()
        val = self.T.arrs["val"]
        pos = D.text_eval_positions(val, 16, N_WIN, seed=1)
        X, Y = D.text_windows(val, pos, 16)
        self.X, self.Y, self.pos = X.astype(np.int32), Y.astype(np.int32), pos
        self.fit = pos < np.median(pos)
        nxt = np.concatenate([X[:, 1:], Y[:, None]], 1)
        self.nxt = nxt[:, T_MIN:]                                   # next byte after x_t, [N, 8]
        self.lag_y = np.stack([X[:, T_MIN - j:16 - j] for j in LAGS], 0)  # [7, N, 8]: x_{t-j}
        letter = np.array([c == "letter" for c in self.T.cls])
        run = np.zeros(X.shape, int)
        for t in range(16):
            prev = run[:, t - 1] if t > 0 else np.full(len(X), POS_CAP)  # unknown history at t=0: treat as long word
            run[:, t] = np.where(letter[X[:, t]], np.minimum(prev + 1, POS_CAP), 0)
        self.wordpos = run[:, T_MIN:]                               # 0..5, valid because word runs are capped at 5 < 8
        self.space = (X[:, T_MIN:] == self.T.ids[" "])
        self.freq = np.bincount(self.T.arrs["train"][:20_000_000], minlength=self.T.V).astype(np.float64)
        Xo, Xm, J, _ = SB.memory_pairs(self.T, n_win=N_PAIRS_WIN)
        self.pairs = (Xo, Xm, J)


# ---------------------------------------------------------------------------------------------- probes
def _probe_loss(W, F, Y, w):
    """W [K, f+1, C], F [n, f+1], Y [K, n], w [n] sample weights (mean). Sum over the K independent problems."""
    lp = jax.nn.log_softmax(jnp.einsum("nf,kfc->knc", F, W), -1)
    ce = -jnp.take_along_axis(lp, Y[..., None], -1)[..., 0]
    return jnp.sum(ce @ w) / jnp.sum(w) * 1.0 + 0.5 * LAM * jnp.sum(W ** 2)


@jax.jit
def _fit(W0, F, Y):
    w = jnp.ones(F.shape[0])
    opt = optax.lbfgs()
    vg = optax.value_and_grad_from_state(lambda W: _probe_loss(W, F, Y, w))

    def body(c, _):
        W, st = c
        v, g = vg(W, state=st)
        u, st = opt.update(g, st, W, value=v, grad=g, value_fn=lambda W: _probe_loss(W, F, Y, w))
        return (optax.apply_updates(W, u), st), v

    (W, _), vals = jax.lax.scan(body, (W0, opt.init(W0)), None, length=ITERS)
    return W, vals


@jax.jit
def _eval(W, F, Y):
    lp = jax.nn.log_softmax(jnp.einsum("nf,kfc->knc", F, W), -1)
    ce = -jnp.take_along_axis(lp, Y[..., None], -1)[..., 0]
    acc = jnp.argmax(lp, -1) == Y
    return jnp.mean(ce, 1) / np.log(2), jnp.mean(acc, 1)


def probe(Hf, He, Yf, Ye, C):
    """Linear softmax probes for K label sets at once. Hf/He [n, chi] fit/eval features, Yf/Ye [K, n]. Returns per problem:
    held-out CE (bits), accuracy, marginal baseline CE (bits) and majority accuracy, plus the fit loss trace end."""
    mu, sd = Hf.mean(0), Hf.std(0) + 1e-8
    aug = lambda H: np.concatenate([(H - mu) / sd, np.ones((len(H), 1))], 1)
    Ff, Fe = jnp.asarray(aug(Hf)), jnp.asarray(aug(He))
    K = Yf.shape[0]
    W, vals = _fit(jnp.zeros((K, Ff.shape[1], C)), Ff, jnp.asarray(Yf))
    ce, acc = _eval(W, Fe, jnp.asarray(Ye))
    base_ce, base_acc = [], []
    for k in range(K):
        cnt = np.bincount(Yf[k], minlength=C) + 0.5
        pm = cnt / cnt.sum()
        base_ce.append(float(-np.mean(np.log2(pm[Ye[k]]))))
        base_acc.append(float(np.mean(Ye[k] == np.argmax(cnt))))
    vals = np.asarray(vals)
    return dict(ce=np.asarray(ce), acc=np.asarray(acc), base_ce=np.array(base_ce), base_acc=np.array(base_acc),
                fit_loss_end=float(vals[-1]), fit_loss_rel_change_last50=float(abs(vals[-50] - vals[-1]) / abs(vals[-1])))


def eta2(a, ind):
    """Variance of a explained by a boolean indicator."""
    a = np.asarray(a, float)
    v = a.var() + 1e-30
    m1, m0 = a[ind].mean(), a[~ind].mean()
    q = ind.mean()
    return float(q * (1 - q) * (m1 - m0) ** 2 / v)


# ---------------------------------------------------------------------------------------------- per checkpoint
def measure(Dd, p):
    p = {k: np.asarray(p[k], np.float64) for k in ("emb", "A", "h0", "B")}
    ch = SB.Chain(p)
    H, _, Z = ch.run(Dd.X)
    Ht, Zt = H[:, T_MIN:], Z[:, T_MIN:]
    lp = SB.log_softmax(Zt)
    bits = -np.take_along_axis(lp, Dd.nxt[..., None], -1)[..., 0] / np.log(2)
    out = {"bpb_t8": float(bits.mean()), "bpb_last": float(bits[:, -1].mean())}
    chi = H.shape[-1]
    f, e = Dd.fit, ~Dd.fit
    Hf, He = Ht[f].reshape(-1, chi), Ht[e].reshape(-1, chi)
    # lag memory + position-in-word, one batched probe fit (word position labels live in classes 0..5)
    Yall = np.concatenate([Dd.lag_y, Dd.wordpos[None]], 0)
    Yf = Yall[:, f].reshape(len(Yall), -1)
    Ye = Yall[:, e].reshape(len(Yall), -1)
    pr = probe(Hf, He, Yf, Ye, ch.V)
    info = pr["base_ce"] - pr["ce"]
    out["lag_info"] = info[:len(LAGS)]
    out["lag_H"] = pr["base_ce"][:len(LAGS)]
    out["lag_acc"] = pr["acc"][:len(LAGS)]
    out["wordpos_acc"] = float(pr["acc"][-1])
    out["wordpos_base_acc"] = float(pr["base_acc"][-1])
    out["wordpos_info"] = float(info[-1])
    out["probe_fit_loss_rel_change_last50"] = pr["fit_loss_rel_change_last50"]
    # boundary reset
    Xo, Xm, J = Dd.pairs
    res, _ = SB.memory_analysis(Dd.T, ch, Xo, Xm, J)
    sf = res["step_factor_by_class"]
    out["step_factor"] = {c: (sf[c]["factor_l2"] if c in sf else None) for c in ("letter", "space", "newline", "sentence", "comma")}
    out["step_factor_n"] = {c: (sf[c]["n"] if c in sf else 0) for c in ("letter", "space", "newline", "sentence", "comma")}
    fl = out["step_factor"]["letter"]
    out["reset_space"] = float(np.log(fl / out["step_factor"]["space"]))
    out["reset_newline"] = float(np.log(fl / out["step_factor"]["newline"])) if out["step_factor"]["newline"] else None
    # input-leg byte classes (trained gauge)
    legs = SP.input_leg_scores(p, Dd.freq, k=5)
    e2 = np.array([l["eta2"] for l in legs])
    out["leg_eta2_top5"] = e2
    out["leg_eta2"] = float(e2.max())
    out["leg_eta2_argmax"] = int(e2.argmax())
    top = legs[int(e2.argmax())]
    out["leg_best_top"], out["leg_best_bottom"] = top["top"][:6], top["bottom"][:6]
    L = SP.leafmat(p)
    rng = np.random.default_rng(7)
    nul = []
    for _ in range(40):
        u = rng.standard_normal((L.shape[1], 5))
        nul.append(max(SP.class_breakdown(L @ (u[:, i] / np.linalg.norm(u[:, i])), Dd.freq)["eta2"] for i in range(5)))
    out["leg_eta2_null_med"], out["leg_eta2_null_p95"] = float(np.median(nul)), float(np.percentile(nul, 95))
    # leading in-state Tucker direction(s): after-space indicator
    U, S = SP.hosvd(p["A"])[:2]
    He_all = He
    sp = Dd.space[e].reshape(-1)
    ins = []
    for k in range(3):
        a = He_all @ U["in"][:, k]
        ins.append(eta2(a, sp))
    out["in_space_eta2"] = np.array(ins)
    out["in0_space_eta2"] = ins[0]
    out["in_space_eta2_max3"] = float(max(ins))
    a0 = He_all @ U["in"][:, 0]
    a0 = a0 if a0.mean() >= 0 else -a0
    out["in0_hist"] = np.histogram(a0, 24)[0]
    out["in0_hist_edges"] = [float(a0.min()), float(a0.max())]
    nul = []
    for _ in range(40):
        u = rng.standard_normal(chi)
        nul.append(eta2(He_all @ (u / np.linalg.norm(u)), sp))
    out["in_space_eta2_null_med"], out["in_space_eta2_null_p95"] = float(np.median(nul)), float(np.percentile(nul, 95))
    # top state-PCA direction for comparison (basis-free version of the same question)
    C_ = np.cov(Hf.T)
    w, V = np.linalg.eigh(C_)
    out["pca0_space_eta2"] = eta2(He_all @ V[:, -1], sp)
    out["pca_max8_space_eta2"] = float(max(eta2(He_all @ V[:, -1 - k], sp) for k in range(8)))
    return out


def run_key(key, Dd):
    os.makedirs(CACHE, exist_ok=True)
    name = RUNS[key]
    run = AN.load_run(name)
    steps = SE_ckpt_steps(name)
    for s in steps:
        fn = os.path.join(CACHE, f"{key}_{s}.pkl")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        z = np.load(os.path.join(T.RESULTS, name, f"ckpt_{s}.npz"))
        leaves, treedef = jax.tree_util.tree_flatten(run["p"])
        p = jax.tree_util.tree_unflatten(treedef, [np.asarray(z[str(i)]) for i in range(len(leaves))])
        o = measure(Dd, p)
        o["secs"] = time.time() - t0
        pickle.dump(o, open(fn, "wb"))
        print(f"{key} step {s}: bpb_t8 {o['bpb_t8']:.3f} lag_info {np.round(o['lag_info'], 2)} reset_sp {o['reset_space']:.2f} "
              f"leg {o['leg_eta2']:.2f} wordpos {o['wordpos_acc']:.3f} in0sp {o['in0_space_eta2']:.2f} ({o['secs']:.0f}s)",
              flush=True)


def SE_ckpt_steps(name):
    d = os.path.join(T.RESULTS, name)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def ref_model(Dd):
    fn = os.path.join(CACHE, "ref.pkl")
    if not os.path.exists(fn):
        run = AN.load_run(REF)
        pickle.dump(measure(Dd, run["p"]), open(fn, "wb"))
    return pickle.load(open(fn, "rb"))


# ---------------------------------------------------------------------------------------------- onsets / assembly
def onset(v, steps, frac=0.5, rel=False):
    """First step at which v reaches frac of its final value (rel: frac of its rise from step 0), log-interpolated between
    checkpoints (step 0 is placed at 25 for the interpolation). Returns None when the final value is not above the start."""
    v = np.asarray([np.nan if x is None else x for x in v], float)
    st = np.maximum(np.asarray(steps, float), 25.0)
    lo = v[0] if rel else 0.0
    fin = v[-1]
    if not np.isfinite(fin) or fin - lo <= 0:
        return None
    thr = lo + frac * (fin - lo)
    for i in range(len(v)):
        if np.isfinite(v[i]) and v[i] >= thr:
            if i == 0:
                return float(steps[0])
            a, b = v[i - 1], v[i]
            w = (thr - a) / (b - a) if np.isfinite(a) and b != a else 1.0
            return float(np.exp(np.log(st[i - 1]) + w * (np.log(st[i]) - np.log(st[i - 1]))))
    return None


def fall_half(a, steps, ip):
    """After the peak at index ip: first step where the value has lost half of (peak - final), log-interpolated. None if the
    overshoot is < 5% of the final value."""
    pk, fin = a[ip], a[-1]
    if not (pk - fin > 0.05 * abs(fin)):
        return None
    thr = pk - 0.5 * (pk - fin)
    st = np.maximum(np.asarray(steps, float), 25.0)
    for i in range(ip + 1, len(a)):
        if a[i] <= thr:
            w = (a[i - 1] - thr) / (a[i - 1] - a[i])
            return float(np.exp(np.log(st[i - 1]) + w * (np.log(st[i]) - np.log(st[i - 1]))))
    return None


def loss_progress(bpb):
    """Fraction of the total bpb drop achieved: (b0 - b) / (b0 - b_end)."""
    b = np.asarray(bpb, float)
    return (b[0] - b) / (b[0] - b[-1])


def assemble():
    emg = json.load(open(EMG))
    out = {"_meta": {"runs": RUNS, "reference": REF, "n_windows": N_WIN, "t_min": T_MIN, "lags": LAGS,
                     "split": "fit = val windows before the median text position, eval = after (disjoint text)",
                     "probe": f"multinomial logistic regression on z-scored normalised states + bias, L2 {LAM} (per-sample-mean CE), "
                              f"L-BFGS {ITERS} iterations, all labels fit jointly (independent problems)",
                     "lag_info": "H(x_{t-j}) - held-out probe CE (bits); H = held-out CE of the fit-split marginal (add-0.5)",
                     "reset": f"structure_chain_behaviour.memory_pairs(n_win={N_PAIRS_WIN}, seed 11) + memory_analysis; "
                              "step_factor = geometric-mean per-step shrink of the centred-logit L2 difference by consumed-byte class; "
                              "reset_space = log(f_letter / f_space), reset_newline likewise",
                     "leg_eta2": "max byte-class eta^2 (classes vowel/consonant/capital/digit/space/punct/other, frequency-weighted) over "
                                 "the top-5 input-leg Tucker directions of A, trained gauge; null = 40 draws of the max over 5 random "
                                 "unit leg directions of the same checkpoint",
                     "wordpos": f"letters since the last non-letter, capped at {POS_CAP} (0 = x_t not a letter); held-out probe accuracy",
                     "in0_space_eta2": "eta^2 of the projection of the normalised state (eval split, t >= 8) on in-state Tucker direction 0 "
                                       "of A (trained gauge), explained by [x_t == space]",
                     "onset": "step at which a feature first reaches 0.5 x its final value (abs) / 0.5 of its rise from step 0 (rel), "
                              "log-interpolated between checkpoints",
                     "norm": "normalised curves: (v - v_0) / (v_end - v_0)"},
           "_notes": []}
    for key in RUNS:
        name = RUNS[key]
        steps = SE_ckpt_steps(name)
        fns = [os.path.join(CACHE, f"{key}_{s}.pkl") for s in steps]
        if not all(os.path.exists(f) for f in fns):
            print("incomplete", key)
            continue
        per = [pickle.load(open(f, "rb")) for f in fns]
        tr = {}
        for k in ("bpb_t8", "bpb_last", "wordpos_acc", "wordpos_base_acc", "wordpos_info", "reset_space", "reset_newline", "leg_eta2",
                  "leg_eta2_argmax", "leg_eta2_null_med", "leg_eta2_null_p95", "in0_space_eta2", "in_space_eta2_max3",
                  "in_space_eta2_null_med", "in_space_eta2_null_p95", "pca0_space_eta2", "pca_max8_space_eta2",
                  "probe_fit_loss_rel_change_last50"):
            tr[k] = [o[k] for o in per]
        tr["lag_info"] = [list(o["lag_info"]) for o in per]          # [n_ckpt, 7]
        tr["lag_H"] = [list(o["lag_H"]) for o in per]
        tr["lag_acc"] = [list(o["lag_acc"]) for o in per]
        tr["leg_eta2_top5"] = [list(o["leg_eta2_top5"]) for o in per]
        tr["in_space_eta2"] = [list(o["in_space_eta2"]) for o in per]
        tr["step_factor"] = {c: [o["step_factor"][c] for o in per] for c in per[-1]["step_factor"]}
        tr["step_factor_n"] = {c: [o["step_factor_n"][c] for o in per] for c in per[-1]["step_factor_n"]}
        tr["leg_best_top"] = per[-1]["leg_best_top"]
        tr["leg_best_bottom"] = per[-1]["leg_best_bottom"]
        tr["in0_hist_final"], tr["in0_hist_edges_final"] = per[-1]["in0_hist"], per[-1]["in0_hist_edges"]
        e = emg.get(key, {})
        last_bpb = e.get("val_bpb")
        feats = {f"lag{j}": [o["lag_info"][j] for o in per] for j in LAGS}
        feats.update({k: tr[k] for k in ("reset_space", "reset_newline", "leg_eta2", "wordpos_acc", "in0_space_eta2")})
        feats["loss_progress_t8"] = list(loss_progress(tr["bpb_t8"]))
        feats["in_space_eta2_max3"] = tr["in_space_eta2_max3"]
        norm = {}
        for k, v in feats.items():
            a = np.asarray([np.nan if x is None else x for x in v], float)
            norm[k] = list((a - a[0]) / (a[-1] - a[0])) if a[-1] != a[0] else [None] * len(a)
        ons = {}
        for k, v in feats.items():
            a = np.asarray([np.nan if x is None else x for x in v], float)
            ip = int(np.nanargmax(a))
            ons[k] = {"abs": onset(v, steps), "rel": onset(v, steps, rel=True), "peak_step": steps[ip], "peak": float(a[ip]),
                      "peak_over_final": float(a[ip] / a[-1]) if a[-1] != 0 else None,
                      "rel_to_peak": onset(list(a[:ip + 1]), steps[:ip + 1], rel=True) if ip > 0 else None,
                      "fall_half": fall_half(a, steps, ip)}
        for frac in (0.1, 0.9):
            ons["loss_progress_t8"][f"rel_{frac}"] = onset(feats["loss_progress_t8"], steps, frac, rel=True)
        # Hankel staging (gauge-free, from emergence.json): steps at which Hankel sv k reaches half its final value
        hank = None
        if "hankel" in e:
            sv = np.asarray(e["hankel"]["sv"], float)
            hank = {"sv_half_rise_steps": [onset(sv[:, k], e["steps"]) for k in range(12)],
                    "num_rank": [int(np.sum(s > 1e-2 * s.max())) if s.max() > 1e-3 else None for s in sv]}
        # loss-matched view: features interpolated (in log step) at the first crossing of each bpb_t8 level
        b = np.asarray(tr["bpb_t8"], float)
        lst = np.log(np.maximum(np.asarray(steps, float), 25.0))
        matched = []
        for L in MATCH_LEVELS:
            i = next((i for i in range(1, len(b)) if b[i] <= L), None)
            if i is None:
                continue
            w = (b[i - 1] - L) / (b[i - 1] - b[i]) if b[i - 1] != b[i] else 1.0
            row = {"bpb": L, "step": float(np.exp(lst[i - 1] + w * (lst[i] - lst[i - 1])))}
            for k in ("lag1", "lag2", "lag3", "lag5", "reset_space", "reset_newline", "wordpos_acc", "in_space_eta2_max3", "leg_eta2"):
                a = np.asarray([np.nan if x is None else x for x in feats[k]], float)
                row[k] = float(a[i - 1] + w * (a[i] - a[i - 1]))
            row["space_factor"] = float(tr["step_factor"]["space"][i - 1] + w * (tr["step_factor"]["space"][i] - tr["step_factor"]["space"][i - 1]))
            row["letter_factor"] = float(tr["step_factor"]["letter"][i - 1] + w * (tr["step_factor"]["letter"][i] - tr["step_factor"]["letter"][i - 1]))
            matched.append(row)
        ro = ons["reset_space"]["rel"]
        bpb_at_reset = float(np.interp(np.log(ro), lst, b)) if ro else None
        out[key] = {"run": name, "matched_loss": matched, "bpb_t8_at_reset_onset": bpb_at_reset,
                    "reset_onset_over_loss_half": (ro / ons["loss_progress_t8"]["rel"]) if ro else None, "cfg": e.get("cfg"), "steps": steps, "val_bpb_last_emergence": last_bpb, "traces": tr,
                    "features": feats, "norm": norm, "onsets": ons, "hankel": hank}
    if os.path.exists(os.path.join(CACHE, "ref.pkl")):
        rf = pickle.load(open(os.path.join(CACHE, "ref.pkl"), "rb"))
        out["reference_final"] = {k: rf[k] for k in ("bpb_t8", "bpb_last", "lag_info", "reset_space", "reset_newline", "step_factor",
                                                      "leg_eta2", "leg_eta2_top5", "wordpos_acc", "wordpos_base_acc",
                                                      "in0_space_eta2", "in_space_eta2", "in_space_eta2_null_p95",
                                                      "pca0_space_eta2", "leg_best_top", "leg_best_bottom")}
    out["_notes"] = notes(out)
    out = r4(out)
    s = json.dumps(out, allow_nan=False)
    open(OUT, "w").write(s)
    print(f"wrote {OUT} ({len(s) / 1e6:.2f} MB)")
    for n in out["_notes"]:
        print("-", n)


def notes(out):
    N = []
    g = lambda x: "—" if x is None else f"{x:.3g}"
    for key in RUNS:
        if key not in out:
            continue
        o = out[key]
        ons = o["onsets"]
        tr = o["traces"]
        order = sorted([(v["rel"], k) for k, v in ons.items() if v["rel"] is not None])
        N.append(f"{key}: half-rise (rel) onsets, ordered: " + ", ".join(f"{k}@{v:.0f}" for v, k in order))
        N.append(f"{key}: final lag info (bits, j=0..6) {[round(x, 2) for x in tr['lag_info'][-1]]} vs step 0 "
                 f"{[round(x, 2) for x in tr['lag_info'][0]]}; step factor letter/space/newline final "
                 f"{g(tr['step_factor']['letter'][-1])}/{g(tr['step_factor']['space'][-1])}/{g(tr['step_factor']['newline'][-1])} "
                 f"(step 0 {g(tr['step_factor']['letter'][0])}/{g(tr['step_factor']['space'][0])}/{g(tr['step_factor']['newline'][0])})")
        N.append(f"{key}: leg eta2 max {g(tr['leg_eta2'][0])} -> {g(tr['leg_eta2'][-1])} (null p95 final {g(tr['leg_eta2_null_p95'][-1])}); "
                 f"word-pos acc {g(tr['wordpos_acc'][0])} -> {g(tr['wordpos_acc'][-1])} (majority {g(tr['wordpos_base_acc'][-1])}); "
                 f"in0 space eta2 {g(tr['in0_space_eta2'][0])} -> {g(tr['in0_space_eta2'][-1])} (null p95 {g(tr['in_space_eta2_null_p95'][-1])})")
        N.append(f"{key}: boundary reset (log f_letter/f_space) reaches half its final value at step {g(ons['reset_space']['rel'])} = "
                 f"{g(o['reset_onset_over_loss_half'])}x the loss half-drop step, at bpb_t8 {g(o['bpb_t8_at_reset_onset'])}; lag-1/lag-3 info "
                 f"peak {g(ons['lag1']['peak'])}/{g(ons['lag3']['peak'])} bits at steps {ons['lag1']['peak_step']}/{ons['lag3']['peak_step']}, "
                 f"half-way back down at {g(ons['lag1']['fall_half'])}/{g(ons['lag3']['fall_half'])}; word-pos acc peak {g(ons['wordpos_acc']['peak'])} "
                 f"at {ons['wordpos_acc']['peak_step']}, half-way down at {g(ons['wordpos_acc']['fall_half'])}")
        if o["hankel"]:
            N.append(f"{key}: Hankel sv1..6 half-rise steps {o['hankel']['sv_half_rise_steps'][:6]}; loss 10/50/90% of drop (t>=8) at "
                     f"{g(ons['loss_progress_t8'].get('rel_0.1'))}/{g(ons['loss_progress_t8']['rel'])}/{g(ons['loss_progress_t8'].get('rel_0.9'))}")
    # loss-matched optimiser comparison
    for L in (2.0, 1.5, 1.4):
        parts = []
        for key in RUNS:
            row = next((r for r in out.get(key, {}).get("matched_loss", []) if r["bpb"] == L), None)
            if row:
                parts.append(f"{key} space factor {row['space_factor']:.2f} (letter {row['letter_factor']:.2f}), lag1 {row['lag1']:.2f} / lag3 "
                             f"{row['lag3']:.2f} bits, word-pos acc {row['wordpos_acc']:.2f}")
        N.append(f"at matched bpb_t8 {L}: " + "; ".join(parts))
    if "reference_final" in out:
        rf = out["reference_final"]
        N.append(f"cross-check, published chi=64 model {REF}: lag info j=0..6 {[round(x, 2) for x in rf['lag_info']]} (interp_chain.py, "
                 f"same definition but all t>=j and tuned L2: 4.21/2.77/1.55/0.89/0.55/-/0.23); step factors letter/space/newline "
                 f"{rf['step_factor']['letter']:.3f}/{rf['step_factor']['space']:.3f}/{rf['step_factor']['newline']:.3f} (chain_behaviour.json "
                 f"0.973/0.527/0.500); leg eta2 max {rf['leg_eta2']:.2f}; in0 space eta2 {rf['in0_space_eta2']:.2f}")
    N.append("leg-class eta2 is not a clean emergence trace: random leg directions of the same checkpoint score 0.34-0.80 (p95 of max over 5), "
             "the measured max tracks this null, and its final value differs between the published model (0.60) and its reproduction "
             "emg_chain_adam (0.45, null p95 0.41)")
    N.append("in-state Tucker direction 0 is basis-order sensitive during training (chain_sgd: eta2 0.72 at 3.2k, 0.02 at 9.2k, 0.89 at end) "
             "while max over in-0..2 is stable (0.73-0.90 from 3.2k): the after-space direction appears with byte identity, not with the reset")
    return N


def test():
    Dd = Data()
    print("fit/eval windows", Dd.fit.sum(), (~Dd.fit).sum(), "pairs", len(Dd.pairs[2]))
    rng = np.random.default_rng(0)
    # null: random features carry no information
    Hn = rng.standard_normal((len(Dd.X), 8, 64))
    f, e = Dd.fit, ~Dd.fit
    Yf = Dd.lag_y[:, f].reshape(7, -1)
    Ye = Dd.lag_y[:, e].reshape(7, -1)
    pr = probe(Hn[f].reshape(-1, 64), Hn[e].reshape(-1, 64), Yf, Ye, Dd.T.V)
    print("random-feature info (should be ~0, slightly negative):", np.round(pr["base_ce"] - pr["ce"], 4))
    # planted: one-hot of x_{t-1} projected to 64 dims -> lag1 info ~ H, others ~ small
    P = rng.standard_normal((Dd.T.V, 64))
    Hp = P[Dd.lag_y[1]].transpose(0, 1, 2)  # [N, 8, 64]
    pr = probe(Hp[f].reshape(-1, 64), Hp[e].reshape(-1, 64), Yf, Ye, Dd.T.V)
    print("planted lag1 info:", np.round(pr["base_ce"] - pr["ce"], 3), "H", np.round(pr["base_ce"], 3),
          "fit rel change last50", pr["fit_loss_rel_change_last50"])
    t0 = time.time()
    rf = measure(Dd, AN.load_run(REF)["p"])
    print("reference model", {k: (np.round(v, 3) if isinstance(v, np.ndarray) else v) for k, v in rf.items()
                              if k not in ("in0_hist",)}, f"{time.time() - t0:.0f}s")
    pickle.dump(rf, open(os.path.join(CACHE, "ref.pkl"), "wb")) if os.path.isdir(CACHE) else None


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--test" in sys.argv:
        os.makedirs(CACHE, exist_ok=True)
        test()
        return
    if "--assemble" not in sys.argv:
        Dd = Data()
        os.makedirs(CACHE, exist_ok=True)
        ref_model(Dd)
        for key in (args or list(RUNS)):
            run_key(key, Dd)
    assemble()


if __name__ == "__main__":
    main()
