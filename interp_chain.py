"""What does the state of the shared-core chain (uniform MPS LM) encode?  -> report2/data/interp_chain.json

Usage: python interp_chain.py [prep|probes|assemble|all] [--workers 10]       (default: all; every stage is cached/resumable)

Runs: chi=64 `txt_mps_chi64_lr0.003_ce` (primary), chi=128 `txt_mps_chi128_ce_lr0.001` (carry-over check), and their rebuilt
step-0 (copy-init) parameters. States are the normalised chain states h_t (trained gauge) at positions t = 8..15 (0-based index
of the last consumed byte) of 16-byte validation windows (the training context; on 64-byte windows bpb drifts up from 1.20 at
t=15 to 1.34 at t=63 for chi=64, so the states beyond 16 are slightly off-distribution and are not used).

  1. lag probes  : multinomial logistic probe h_t -> x_{t-j}, j = 0..15, only states with t >= j (so x_{t-j} is inside the
                   window). Retained bits = held-out CE of the class prior - held-out CE of the probe. Baselines: step-0 states;
                   the data's own I(x_{t-j}; x_{t+1}) from train counts. Split: same word (no non-letter among x_{t-j+1..t},
                   i.e. letters-in-word-so-far >= j) vs earlier word. Gauge check: chi=64 min-norm states.
  2. features    : position in word, in quote, first word of sentence, word capitalised, newline/story break in window, words
                   since sentence start; probe from the state vs from a one-hot of the last 3 bytes (control).
  3. directions  : the existing direction cards (structure_chain_params: Tucker in/out-state, state PCA; trained and min-norm
                   gauges) ranked by fluctuation-only deletion cost (z vs 20 random directions), de-duplicated by activation
                   correlation, with feature correlations and contexts.

Probe details: features standardised on the fit set; logits = log prior (fit counts + 0.5) + W z + b; loss = mean CE + lam (|W|^2 +
|b|^2); lam chosen from LAMS on an inner 80/20 split of the fit set, then refit on the whole fit set; L-BFGS (scipy) <= MAXIT
iterations on JAX value_and_grad in float64. Fit and eval states come from disjoint window sets; the same (window, t) sample is
used for every model for a given probe.
"""
import json
import os
import sys
import time

for _k, _v in dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").items():
    os.environ.setdefault(_k, _v)

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "report2", "data", "interp_chain.json")
CACHE = os.environ.get("INTERP_CACHE", "/tmp/claude-1000/-lambda-nfs-general-experiments/"
                       "ba66bc31-a4c8-4451-a120-b6665fe0ddc0/scratchpad/interp_cache")
RUN64 = "txt_mps_chi64_lr0.003_ce"
RUN128 = "txt_mps_chi128_ce_lr0.001"
MODELS = {"chi64": (RUN64, "trained"), "chi64_minnorm": (RUN64, "minnorm"), "chi64_step0": (RUN64, "step0"),
          "chi128": (RUN128, "trained"), "chi128_step0": (RUN128, "step0")}
N_WIN, NCTX, T_MIN, NLAG = 40000, 16, 8, 16
N_FIT, N_EV = 20000, 10000
LAMS = (1e-5, 1e-4, 1e-3, 1e-2)
MAXIT = 1000
LN2 = np.log(2.0)
SENT_END = (".", "!", "?", "\n", "<eos>")
NEWLINE = ("\n", "<eos>")
FEATURES = {  # name -> (number of classes, restricted to in-word states?, class names)
    "pos_in_word": (5, False, ["not in word", "1st letter", "2nd", "3rd", "4th+"]),
    "in_quote": (2, False, ["no", "yes"]),
    "first_word": (2, True, ["no", "yes"]),
    "capitalised": (2, True, ["no", "yes"]),
    "newline_in_window": (2, False, ["no", "yes"]),
    "words_since_sentence_start": (4, False, ["0", "1", "2", "3+"]),
}
CTX = 24


def r4(x):
    if isinstance(x, dict):
        return {str(k): r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, np.ndarray):
        return r4(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return float(f"{x:.4g}") if np.isfinite(x) else None
    return x


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================================ data / features
def byte_masks(vocab):
    V = len(vocab)
    letter = np.array([c.isascii() and c.isalpha() for c in vocab])
    upper = np.array([c.isascii() and c.isupper() for c in vocab])
    sent = np.isin(np.array(vocab, dtype=object), SENT_END)
    nl = np.isin(np.array(vocab, dtype=object), NEWLINE)
    assert letter.sum() == 52 and V == 73
    return letter, upper, sent, nl


def global_features(T, val):
    """Per absolute position i of val: letters-in-word-so-far piw (0 if val[i] is not a letter), number of word starts since
    the last sentence end kc (sentence end = . ! ? newline eos; a word start = letter after a non-letter), quote state."""
    letter, upper, sent, nl = byte_masks(T.vocab)
    a = val.astype(np.int64)
    L = letter[a]
    idx = np.arange(len(a))
    last_non = np.maximum.accumulate(np.where(~L, idx, -1))
    piw = idx - last_non
    ws = L & np.concatenate([[True], ~L[:-1]])
    cum = np.cumsum(ws)
    S = sent[a]
    last_reset = np.maximum.accumulate(np.where(S, idx, -1))
    kc = cum - np.where(last_reset >= 0, cum[np.maximum(last_reset, 0)], 0)
    import structure_chain_behaviour as CB
    inq = CB.quote_state(T, val)
    return dict(piw=piw, kc=kc, inq=inq, letter=letter, upper=upper, nl=nl)


def window_features(G, val, pos, X):
    """States at t = T_MIN..15 of windows ending before pos (X = val[pos-16:pos]). Returns dict of [N, 8] arrays."""
    t = np.arange(T_MIN, NCTX)
    g = pos[:, None] - NCTX + t[None, :]                       # absolute index of x_t
    piw = G["piw"][g]
    inword = piw >= 1
    kc = G["kc"][g]
    first = val[np.maximum(g - piw + 1, 0)]
    nlw = np.cumsum(G["nl"][X], 1)[:, T_MIN:] > 0
    f = dict(
        piw=piw, inword=inword,
        pos_in_word=np.minimum(piw, 4),
        in_quote=G["inq"][g].astype(np.int64),
        first_word=(inword & (kc == 1)).astype(np.int64),
        capitalised=(inword & G["upper"][first]).astype(np.int64),
        newline_in_window=nlw.astype(np.int64),
        words_since_sentence_start=np.minimum(kc - inword, 3),
        t=np.broadcast_to(t, g.shape).copy(), g=g,
        nxt=val[g + 1],
        xlag=np.stack([val[g - j] for j in range(NLAG)], -1),   # [N, 8, 16]
    )
    return f


# ============================================================================================ stage 1: states
def load_params(run_name, gauge):
    import structure_chain_params as SP
    run, p, p0 = SP.load(run_name)
    if gauge == "trained":
        return run, p
    if gauge == "step0":
        return run, p0
    q, _ = SP.min_norm(run_name, p)
    return run, q


def prep():
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, "windows.npz")
    import structure_chain_behaviour as CB
    import data as D
    T = CB.Text()
    val = T.arrs["val"]
    if not os.path.exists(fn):
        G = global_features(T, val)
        pos = D.text_eval_positions(val, NCTX, N_WIN, seed=7)
        pos = pos[pos < len(val) - 1]
        X, _ = D.text_windows(val, pos, NCTX)
        rng = np.random.default_rng(8)
        fit_win = np.zeros(len(pos), bool)
        fit_win[rng.permutation(len(pos))[: int(round(len(pos) * 2 / 3))]] = True
        F = window_features(G, val, pos, X)
        np.savez(fn, pos=pos, X=X, fit_win=fit_win, **{k: v for k, v in F.items()})
        log("windows saved", len(pos), "fit windows", fit_win.sum())
    W = np.load(fn)
    X = W["X"].astype(np.int32)
    for key, (run_name, gauge) in MODELS.items():
        fs = os.path.join(CACHE, f"states_{key}.npy")
        if os.path.exists(fs):
            continue
        run, p = load_params(run_name, gauge)
        ch = CB.Chain({k: np.asarray(p[k], np.float64) for k in ("emb", "A", "h0", "B")})
        H, S, Z = ch.run(X)
        H = H[:, T_MIN:]
        mu = H.reshape(-1, H.shape[-1]).mean(0)
        np.save(fs, (H - mu).astype(np.float32))               # centred in f64 first (step-0 states vary little)
        tgt = np.concatenate([X[:, 1:], val[W["pos"]][:, None]], 1)
        bits = -np.take_along_axis(CB.log_softmax(Z), tgt[..., None], -1)[..., 0] / LN2
        json.dump({"bpb_t8": float(bits[:, T_MIN:].mean()), "rel_spread": float(np.sqrt(((H - mu) ** 2).sum(-1).mean()))},
                  open(os.path.join(CACHE, f"states_{key}.json"), "w"))
        log("states", key, H.shape, "bpb_t8", bits[:, T_MIN:].mean())


# ============================================================================================ stage 2: probes (workers)
_W = {}


def _data():
    if not _W:
        W = np.load(os.path.join(CACHE, "windows.npz"))
        _W.update({k: W[k] for k in W.files})
    return _W


def _states(key):
    k = "H_" + key
    if k not in _W:
        _W[k] = np.load(os.path.join(CACHE, f"states_{key}.npy"), mmap_mode="r")
    return _W[k]


def fit_softmax(Zf, yf, Ze, ye, K, lams=LAMS, maxit=MAXIT, seed=0):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from scipy.optimize import minimize
    mu, sd = Zf.mean(0), Zf.std(0)
    keep = sd > 1e-12 * max(sd.max(), 1e-300)
    Zf = (Zf[:, keep] - mu[keep]) / sd[keep]
    Ze = (Ze[:, keep] - mu[keep]) / sd[keep]
    D = Zf.shape[1]
    cnt = np.bincount(yf, minlength=K) + 0.5
    lp = np.log(cnt / cnt.sum())

    def make(Z, y, lam):
        Zj, yj, lpj = jnp.asarray(Z), jnp.asarray(y), jnp.asarray(lp)

        def f(w):
            W, b = w[: D * K].reshape(D, K), w[D * K:]
            lo = lpj + Zj @ W + b
            lo = lo - jax.scipy.special.logsumexp(lo, 1, keepdims=True)
            return -jnp.mean(jnp.take_along_axis(lo, yj[:, None], 1)) + lam * jnp.sum(w ** 2)
        vg = jax.jit(jax.value_and_grad(f))
        return lambda w: tuple(np.asarray(v, np.float64) for v in vg(jnp.asarray(w)))

    def ce(w, Z, y):
        W, b = w[: D * K].reshape(D, K), w[D * K:]
        lo = lp + Z @ W + b
        lo = lo - lo.max(1, keepdims=True)
        lo = lo - np.log(np.exp(lo).sum(1, keepdims=True))
        return -lo[np.arange(len(y)), y], lo.argmax(1)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(yf))
    ntr = int(0.8 * len(yf))
    itr, iva = perm[:ntr], perm[ntr:]
    w0 = np.zeros(D * K + K)
    scores, ws = [], []
    for lam in lams:
        r = minimize(make(Zf[itr], yf[itr], lam), w0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxit))
        scores.append(float(ce(r.x, Zf[iva], yf[iva])[0].mean()))
        ws.append(r.x)
    best = int(np.argmin(scores))
    r = minimize(make(Zf, yf, lams[best]), ws[best], jac=True, method="L-BFGS-B", options=dict(maxiter=maxit))
    l, pred = ce(r.x, Ze, ye)
    prior = -lp[ye]
    present = np.unique(ye)
    bacc = float(np.mean([np.mean(pred[ye == c] == c) for c in present]))
    maj = int(np.argmax(cnt))
    return dict(ce_prior_bits=float(prior.mean() / LN2), ce_probe_bits=float(l.mean() / LN2),
                info_bits=float((prior.mean() - l.mean()) / LN2), acc=float(np.mean(pred == ye)), bacc=bacc,
                acc_majority=float(np.mean(ye == maj)), bacc_majority=float(1.0 / len(present)),
                lam=float(lams[best]), inner_val_ce=scores, n_fit=int(len(yf)), n_eval=int(len(ye)), iters=int(r.nit),
                converged=bool(r.success))


def one_hot_last3(xlag):
    V = 73
    out = np.zeros((len(xlag), 3 * V), np.float64)
    for j in range(3):
        out[np.arange(len(xlag)), j * V + xlag[:, j]] = 1.0
    return out


def sample(mask, n, seed):
    idx = np.flatnonzero(mask.ravel())
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, min(n, len(idx)), replace=False))


def job_id(j):
    return "__".join(str(j[k]) for k in sorted(j))


def run_job(job):
    fn = os.path.join(CACHE, "jobs", job_id(job) + ".json")
    if os.path.exists(fn):
        return json.load(open(fn))
    t0 = time.time()
    W = _data()
    fitw = np.broadcast_to(W["fit_win"][:, None], W["t"].shape)
    if job["kind"] in ("lag", "split", "lag_t15"):
        j = job["j"]
        elig = W["t"] >= j if job["kind"] != "lag_t15" else W["t"] == NCTX - 1
        if job["kind"] == "split":
            elig = elig & ((W["piw"] >= j) if job["subset"] == "same_word" else (W["piw"] < j))
        seed = 1000 + 37 * j + {"lag": 0, "lag_t15": 3}.get(job["kind"], 1 if job.get("subset") == "same_word" else 2)
        y_all = W["xlag"][..., j].reshape(-1).astype(np.int64)
        K = 73
    else:
        nc, inword_only, _ = FEATURES[job["feature"]]
        elig = W["inword"] if inword_only else np.ones(W["t"].shape, bool)
        seed = 5000 + sorted(FEATURES).index(job["feature"])
        y_all = W[job["feature"]].reshape(-1).astype(np.int64)
        K = nc
    i_f = sample(elig & fitw, N_FIT, seed)
    i_e = sample(elig & ~fitw, N_EV, seed + 1)
    if len(i_f) < 1000 or len(i_e) < 300:
        res = dict(skipped=True, n_fit=int(len(i_f)), n_eval=int(len(i_e)))
    else:
        if job["model"] in ("ctrl_last3", "ctrl_last3_pos"):
            XL = W["xlag"].reshape(-1, NLAG)
            Zf, Ze = one_hot_last3(XL[i_f]), one_hot_last3(XL[i_e])
            if job["model"] == "ctrl_last3_pos":           # + one-hot of letters-in-word-so-far (capped at 12)
                P = np.eye(13)[np.minimum(W["piw"].reshape(-1), 12)]
                Zf, Ze = np.c_[Zf, P[i_f]], np.c_[Ze, P[i_e]]
        else:
            H = _states(job["model"])
            Hf = H.reshape(-1, H.shape[-1])
            Zf, Ze = np.asarray(Hf[i_f], np.float64), np.asarray(Hf[i_e], np.float64)
        res = fit_softmax(Zf, y_all[i_f], Ze, y_all[i_e], K)
    res["secs"] = time.time() - t0
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    json.dump({**job, **res}, open(fn + ".tmp", "w"))
    os.replace(fn + ".tmp", fn)
    return {**job, **res}


def all_jobs():
    jobs = []
    for m in MODELS:
        for j in range(NLAG):
            jobs.append(dict(kind="lag", model=m, j=j))
    for m in ("chi64", "chi64_step0"):
        for j in range(NLAG):
            jobs.append(dict(kind="lag_t15", model=m, j=j))
    for m in ("chi64", "chi64_step0", "chi128", "ctrl_last3", "ctrl_last3_pos"):
        for j in range(1, NLAG):
            for s in ("same_word", "earlier_word"):
                jobs.append(dict(kind="split", model=m, j=j, subset=s))
    for m in ("chi64", "chi64_step0", "chi128", "ctrl_last3"):
        for f in FEATURES:
            jobs.append(dict(kind="feature", model=m, feature=f))
    return jobs


def probes(workers=10):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = [j for j in all_jobs() if not os.path.exists(os.path.join(CACHE, "jobs", job_id(j) + ".json"))]
    # largest first: lag jobs with many classes
    log(f"{len(jobs)} probe jobs to run on {workers} workers")
    if not jobs:
        return
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for k, f in enumerate(as_completed(futs)):
            r = f.result()
            log(f"[{k + 1}/{len(jobs)}]", job_id(futs[f]), {q: r.get(q) for q in ("info_bits", "acc", "bacc", "lam", "secs")})


# ============================================================================================ stage 3: assemble
def mutual_info(arr, V, dists):
    a = arr.astype(np.int64)
    out = []
    px = np.bincount(a, minlength=V) / len(a)
    H = -np.sum(px[px > 0] * np.log2(px[px > 0]))
    for d in dists:
        J = np.bincount(a[:-d] * V + a[d:], minlength=V * V).reshape(V, V).astype(np.float64)
        J /= J.sum()
        p1, p2 = J.sum(1), J.sum(0)
        nz = J > 0
        out.append(float(np.sum(J[nz] * np.log2(J[nz] / np.outer(p1, p2)[nz]))))
    return out, float(H)


def ridge_r2(Zf, yf, Ze, ye, lam=1e-3):
    mu, sd = Zf.mean(0), Zf.std(0) + 1e-12
    A = np.c_[(Zf - mu) / sd, np.ones(len(Zf))]
    B = np.c_[(Ze - mu) / sd, np.ones(len(Ze))]
    w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ yf)
    pr = B @ w
    return float(1 - np.mean((ye - pr) ** 2) / np.var(ye))


def length_regression():
    """Continuous version of word length so far: ridge R^2 of letters-in-word-so-far (in-word states, capped at 12)."""
    W = _data()
    fitw = np.broadcast_to(W["fit_win"][:, None], W["t"].shape)
    i_f = sample(W["inword"] & fitw, N_FIT, 77)
    i_e = sample(W["inword"] & ~fitw, N_EV, 78)
    y = np.minimum(W["piw"].reshape(-1), 12).astype(np.float64)
    out = {}
    XL = W["xlag"].reshape(-1, NLAG)
    for m in ("chi64", "chi64_step0", "chi128", "ctrl_last3"):
        if m == "ctrl_last3":
            Zf, Ze = one_hot_last3(XL[i_f]), one_hot_last3(XL[i_e])
        else:
            Hf = _states(m).reshape(-1, _states(m).shape[-1])
            Zf, Ze = np.asarray(Hf[i_f], np.float64), np.asarray(Hf[i_e], np.float64)
        out[m] = ridge_r2(Zf, y[i_f], Ze, y[i_e])
    return out


def onehot_feats(W, idx):
    cols = []
    for f, (nc, _, _) in FEATURES.items():
        v = W[f].reshape(-1)[idx]
        cols.append(np.eye(nc)[v][:, 1:])
    return np.concatenate(cols, 1)


def variance_explained(key="chi64"):
    """Fraction of the (centred) state variance that is a linear function of: the probe features (one-hot), the current
    byte, the last 3 bytes (one-hot). Fit on fit windows, R^2 on eval windows."""
    W = _data()
    fitw = np.broadcast_to(W["fit_win"][:, None], W["t"].shape)
    ok = np.ones(W["t"].shape, bool)
    i_f, i_e = sample(ok & fitw, 60000, 91), sample(ok & ~fitw, 20000, 92)
    Hf = _states(key).reshape(-1, _states(key).shape[-1])
    Yf, Ye = np.asarray(Hf[i_f], np.float64), np.asarray(Hf[i_e], np.float64)
    XL = W["xlag"].reshape(-1, NLAG)
    designs = {"probe_features": (onehot_feats(W, i_f), onehot_feats(W, i_e)),
               "current_byte": (one_hot_last3(XL[i_f])[:, :73], one_hot_last3(XL[i_e])[:, :73]),
               "last3_bytes": (one_hot_last3(XL[i_f]), one_hot_last3(XL[i_e]))}
    designs["probe_features+current_byte"] = tuple(np.c_[designs["probe_features"][s], designs["current_byte"][s]]
                                                   for s in (0, 1))
    out = {}
    for k, (Af, Ae) in designs.items():
        Af1, Ae1 = np.c_[Af, np.ones(len(Af))], np.c_[Ae, np.ones(len(Ae))]
        w = np.linalg.lstsq(Af1, Yf, rcond=None)[0]
        R = Ye - Ae1 @ w
        out[k] = float(1 - np.sum(R ** 2) / np.sum((Ye - Yf.mean(0)) ** 2))
    out["n_feature_columns"] = int(designs["probe_features"][0].shape[1])
    return out


# ---------------------------------------------------------------------------------------- directions
# Short labels proposed after reading each direction's contexts / byte enrichments / feature correlations (filled in by hand
# after a first assemble; ids are "<gauge>/<basis>/<k>").
DIR_LABELS = {
    "trained/state PCA/0": "just read a space (a word starts next) vs end of a word (space/punctuation next)",
    "trained/state PCA/1": "word-initial consonant just read (t/w/h/b) -> vowel next",
    "trained/state PCA/3": "'t' read, 'h' expected (the/to) vs 'th'/'k' read, 'e' expected",
    "trained/state PCA/2": "sentence boundary ('.', '. ', newline) -> capital/newline next, vs after a vowel mid-word",
    "trained/state PCA/4": "word ending late in a sentence -> '.'/space next, vs sentence-initial 'Th'/'H' -> 'e'",
    "minnorm/out-state Tucker/0": "inside a word, continuing (piec|e, hous|e) vs after '. ' (capital next)",
    "trained/state PCA/9": "'w' after a subject (He w|as, w|ith) vs 'an' (an|d, an|y)",
    "minnorm/out-state Tucker/6": "space after a determiner/possessive (his, the, One) -> noun onset next",
}


def directions():
    import structure_chain_behaviour as CB
    import structure_chain_params as SP
    import data as D
    cp = json.load(open(os.path.join(HERE, "report2", "data", "chain_params.json")))["models"][RUN64]
    T = CB.Text()
    val = T.arrs["val"]
    run, p = load_params(RUN64, "trained")
    _, q = load_params(RUN64, "minnorm")
    X, Y = run["task"]["evset"]("val", SP.N_EVAL)
    pos = D.text_eval_positions(val, NCTX, SP.N_EVAL, seed=1)
    assert np.array_equal(D.text_windows(val, pos, NCTX)[0], X)
    G = global_features(T, val)
    F = window_features(G, val, pos, X)
    gauges = {"trained": p, "minnorm": q}
    Hs, U, Bc = {}, {}, {}
    for g, pp in gauges.items():
        ch = CB.Chain({k: np.asarray(pp[k], np.float64) for k in ("emb", "A", "h0", "B")})
        Hs[g] = ch.run(X)[0][:, T_MIN:]                        # [N, 8, chi]
        U[g] = SP.hosvd(np.asarray(pp["A"], np.float64))[0]
        Bc[g] = np.asarray(pp["B"]) - np.asarray(pp["B"]).mean(1, keepdims=True)
    cards = {(c["gauge"], c["mode"], c["k"]): c for c in cp["cards"]}
    cand, checks = [], []
    for g in gauges:
        flat = Hs[g].reshape(-1, Hs[g].shape[-1])
        null = np.array([r["fluct_all_t8"] for r in cp["controls"][g]["random"]])
        nullf = np.array([r["fluct_final_last"] for r in cp["controls"][g]["random"]])
        z = lambda v: float((v - null.mean()) / null.std())
        zf = lambda v: float((v - nullf.mean()) / nullf.std())
        for mode in ("in", "out"):
            for k in range(SP.N_CARDS):
                u = U[g][mode][:, k].copy()
                a = flat @ u
                if a.mean() < 0:
                    u, a = -u, -a
                c = cards[(g, mode, k)]
                checks.append(abs(a.mean() - c["act_mean"]) + abs(a.std() - c["act_std"]))
                cand.append(dict(id=f"{g}/{mode}-state Tucker/{k}", gauge=g, basis=f"{mode}-state Tucker", k=k, u=u, a=a,
                                 cost=c["deletion"]["fluct_all_t8"], z=z(c["deletion"]["fluct_all_t8"]),
                                 cost_final=c["deletion"]["fluct_final_last"], z_final=zf(c["deletion"]["fluct_final_last"]),
                                 sv=c["sv"], var_frac=float(a.var() / flat.var(0).sum())))
        C = np.cov(flat.T)
        w, V = np.linalg.eigh(C)
        w, V = w[::-1], V[:, ::-1]
        for k, pc in enumerate(cp["controls"][g]["pca"]):
            u = V[:, k].copy()
            a = flat @ u
            if np.mean((a - a.mean()) ** 3) < 0:                 # sign: positive skew (long tail = "top")
                u, a = -u, -a
            checks.append(abs(w[k] / w.sum() - pc["var_frac"]))
            cand.append(dict(id=f"{g}/state PCA/{k}", gauge=g, basis="state PCA", k=k, u=u, a=a, cost=pc["fluct_all_t8"],
                             z=z(pc["fluct_all_t8"]), cost_final=pc["fluct_final_last"], z_final=zf(pc["fluct_final_last"]),
                             var_frac=float(w[k] / w.sum())))
    log("direction reconstruction max mismatch vs chain_params.json", max(checks))
    cand.sort(key=lambda c: -c["z"])
    A = np.stack([c["a"] for c in cand])
    R = np.corrcoef(A)
    chosen = []
    for i, c in enumerate(cand):
        dup = [cand[j]["id"] for j in chosen if abs(R[i, j]) > 0.7]
        if dup:
            for j in chosen:
                if abs(R[i, j]) > 0.7:
                    cand[j].setdefault("same_as", []).append(dict(id=c["id"], corr=float(R[i, j])))
                    break
            continue
        chosen.append(i)
        if len(chosen) == 8:
            break
    # features over the card windows
    fl = {k: F[k].reshape(-1) for k in ("pos_in_word", "in_quote", "first_word", "capitalised", "newline_in_window",
                                       "words_since_sentence_start", "inword")}
    cur = F["xlag"][..., 0].reshape(-1)
    nxt = F["nxt"].reshape(-1)
    extra = {"cur_is_space": cur == T.ids[" "], "cur_is_letter": T.cls[cur] == "letter",
             "cur_is_sentence_punct": T.cls[cur] == "sentence", "next_is_space": nxt == T.ids[" "],
             "next_is_letter": T.cls[nxt] == "letter"}
    inw = fl["inword"].astype(bool)
    rng = np.random.default_rng(3)
    out = []
    for i in chosen:
        c = cand[i]
        a = c["a"]
        corr = {}
        for k, v in list(fl.items()) + list(extra.items()):
            if k == "inword":
                continue
            m = inw if k in ("first_word", "capitalised") else np.ones_like(inw)
            corr[k] = float(np.corrcoef(a[m], v[m].astype(np.float64))[0, 1])
        qs = np.quantile(a, [0.01, 0.05, 0.95, 0.99])

        def ctxs(sel, n=6):
            idx = rng.choice(np.flatnonzero(sel), n, replace=False)
            res = []
            for f in idx:
                gabs = int(F["g"].reshape(-1)[f])
                res.append({"ctx": T.s(val[gabs - CTX + 1:gabs + 1]), "next": T.disp[int(val[gabs + 1])],
                            "v": float(a[f])})
            return res

        def enrich(sel, arr):
            base = np.bincount(arr, minlength=T.V) / len(arr)
            top = np.bincount(arr[sel], minlength=T.V) / sel.sum()
            o = np.argsort(-(top - base))[:4]
            return [[T.disp[int(x)], float(top[x]), float(base[x])] for x in o]

        hi, lo = a >= qs[2], a <= qs[1]
        contrast = c["u"] @ Bc[c["gauge"]]
        co = np.argsort(-contrast)
        out.append(dict(
            id=c["id"], label=DIR_LABELS.get(c["id"], "(unlabelled)"), gauge=c["gauge"], basis=c["basis"], k=c["k"],
            fluct_delete_bits=c["cost"], z=c["z"], fluct_final_step_bits=c["cost_final"], z_final=c["z_final"],
            state_var_frac=c["var_frac"], sv=c.get("sv"), feature_corr=corr,
            top=ctxs(a >= qs[3]), bottom=ctxs(a <= qs[0]),
            top5pct_current_byte=enrich(hi, cur), top5pct_next_byte=enrich(hi, nxt),
            bottom5pct_current_byte=enrich(lo, cur), bottom5pct_next_byte=enrich(lo, nxt),
            raises=[[T.disp[x], float(contrast[x])] for x in co[:6]],
            lowers=[[T.disp[x], float(contrast[x])] for x in co[::-1][:6]],
            same_as=c.get("same_as", [])))
    ranking = [dict(id=c["id"], z=c["z"], fluct_delete_bits=c["cost"]) for c in cand[:20]]
    return out, ranking, float(max(checks))


def collect():
    rs = {}
    for j in all_jobs():
        fn = os.path.join(CACHE, "jobs", job_id(j) + ".json")
        if os.path.exists(fn):
            rs[job_id(j)] = json.load(open(fn))
    return rs


def assemble():
    import structure_chain_behaviour as CB
    T = CB.Text()
    rs = collect()
    get = lambda **j: rs.get(job_id(j), {})
    W = _data()
    states_info = {k: json.load(open(os.path.join(CACHE, f"states_{k}.json"))) for k in MODELS}
    mi, Hx = mutual_info(T.arrs["train"][:30_000_000], T.V, [j + 1 for j in range(NLAG)])
    o = {"_meta": dict(
        runs={k: dict(run=v[0], gauge=v[1]) for k, v in MODELS.items()},
        settings=dict(windows=int(len(W["pos"])), window_len=NCTX, positions="t = 8..15 (0-based index of the last consumed "
                      "byte); lag-j probes use only t >= j", split="val; fit and eval states from disjoint windows (2/3 : 1/3)",
                      n_fit=N_FIT, n_eval=N_EV, features="normalised state h_t (trained gauge unless named), standardised",
                      probe="multinomial logistic with log-prior offset, L2 lam from " + str(LAMS) + " on an inner 80/20 "
                      "split, L-BFGS <= " + str(MAXIT) + " its, float64", retained_bits="held-out CE(class prior) - held-out "
                      "CE(probe), bits", same_word="no non-letter among x_{t-j+1..t} (letters in word so far >= j)",
                      mi="I(x_{t-j}; x_{t+1}) plug-in from train[:3e7] counts, bits",
                      context_len_note="16-byte windows (training context). On 64-byte windows chi=64 bpb at t=15/32/63 is "
                      "1.20/1.29/1.34 (chi=128: 1.07/1.12/1.16), so longer windows are mildly off-distribution; not used.",
                      words="word = maximal run of ASCII letters (apostrophes split words); sentence end = . ! ? newline eos"),
        states=states_info)}
    lagc = {}
    for m in MODELS:
        rows = [get(kind="lag", model=m, j=j) for j in range(NLAG)]
        lagc[m] = {k: [r.get(k) for r in rows] for k in ("info_bits", "acc", "ce_prior_bits", "ce_probe_bits", "lam", "n_fit")}
    lagc["t15_only"] = {m: {k: [get(kind="lag_t15", model=m, j=j).get(k) for j in range(NLAG)]
                            for k in ("info_bits", "acc", "ce_prior_bits")} for m in ("chi64", "chi64_step0")}
    lagc["entropy_bits"] = lagc["chi64"]["ce_prior_bits"]
    lagc["mi_next_byte_bits"] = mi
    lagc["H_byte_bits"] = Hx
    lagc["lags"] = list(range(NLAG))
    o["lag"] = lagc
    sp = {"lags": list(range(1, NLAG))}
    for m in ("chi64", "chi64_step0", "chi128"):
        sp[m] = {}
        for s in ("same_word", "earlier_word"):
            rows = [get(kind="split", model=m, j=j, subset=s) for j in range(1, NLAG)]
            sp[m][s] = {k: [None if r.get("skipped") else r.get(k) for r in rows]
                        for k in ("info_bits", "acc", "ce_prior_bits", "n_fit", "n_eval")}
            sp[m][s]["n_fit"] = [r.get("n_fit") for r in rows]
            sp[m][s]["frac_of_entropy"] = [None if r.get("skipped") or not r.get("ce_prior_bits") else
                                           r["info_bits"] / r["ce_prior_bits"] for r in rows]
    for c in ("ctrl_last3", "ctrl_last3_pos"):
        sp[c] = {}
        for s_ in ("same_word", "earlier_word"):
            rows = [get(kind="split", model=c, j=j, subset=s_) for j in range(1, NLAG)]
            sp[c][s_] = {k: [None if r.get("skipped") else r.get(k) for r in rows] for k in ("info_bits", "acc", "n_eval")}
        for m in ("chi64", "chi64_step0", "chi128"):
            sp[m][c] = {s_: {"state_minus_ctrl_bits": [None if a is None or b is None else a - b for a, b in
                                                       zip(sp[m][s_]["info_bits"], sp[c][s_]["info_bits"])]}
                        for s_ in ("same_word", "earlier_word")}
    o["split"] = sp
    tab = []
    for f, (nc, inw, names) in FEATURES.items():
        row = dict(feature=f, classes=names, in_word_states_only=inw)
        for m in ("chi64", "chi64_step0", "chi128", "ctrl_last3"):
            r = get(kind="feature", model=m, feature=f)
            row[m] = {k: r.get(k) for k in ("acc", "bacc", "info_bits", "ce_prior_bits", "lam")}
            row["acc_majority"], row["bacc_majority"] = r.get("acc_majority"), r.get("bacc_majority")
        row["state_minus_control_bacc"] = {m: (row[m]["bacc"] - row["ctrl_last3"]["bacc"]) if row[m]["bacc"] is not None
                                           else None for m in ("chi64", "chi128", "chi64_step0")}
        tab.append(row)
    o["features"] = tab
    o["word_length_ridge_r2"] = length_regression()
    o["variance_explained"] = {"chi64": variance_explained("chi64"), "chi128": variance_explained("chi128")}
    dirs, ranking, mism = directions()
    o["directions"] = dirs
    o["direction_ranking_top20"] = ranking
    o["_sanity"] = dict(direction_reconstruction_max_mismatch=mism,
                        lag_gauge_check_max_abs_diff_bits=float(np.max(np.abs(np.array(lagc["chi64"]["info_bits"]) -
                                                                              np.array(lagc["chi64_minnorm"]["info_bits"])))),
                        probes_not_converged=[k for k, r in rs.items() if not r.get("skipped") and not r.get("converged")],
                        n_jobs=len(rs))
    o["_notes"] = make_notes(o)
    json.dump(r4(o), open(OUT, "w"), ensure_ascii=False)
    log("wrote", OUT, os.path.getsize(OUT) // 1024, "kB")
    return o


def make_notes(o):
    L, S, F = o["lag"], o["split"], {r["feature"]: r for r in o["features"]}
    a, b, z = L["chi64"]["info_bits"], L["chi128"]["info_bits"], L["chi64_step0"]["info_bits"]
    s64, s128 = S["chi64"], S["chi128"]
    f = lambda x: f"{x:.2f}"
    n = []
    n.append(f"[lag, chi=64] bits about x_(t-j) linearly readable from the state (of H~4.4): j=0 {f(a[0])}, 1 {f(a[1])}, 2 "
             f"{f(a[2])}, 3 {f(a[3])}, 4 {f(a[4])}, 6 {f(a[6])}, 8 {f(a[8])}, 12 {f(a[12])}; falls by about x0.6 per byte from j=2 and "
             f"is ~0 beyond 10. Top-1 accuracy {f(L['chi64']['acc'][0])} at j=0, {f(L['chi64']['acc'][3])} at j=3, majority "
             f"('space') level ~0.19-0.20 from j=8. chi=128 keeps more at every lag ({f(b[0])}, {f(b[1])}, {f(b[2])}, {f(b[3])}, "
             f"{f(b[4])} for j=0..4; {f(b[8])} at j=8) but the shape is the same.")
    n.append(f"[lag, data] I(x_(t-j); x_(t+1)) from counts: {f(L['mi_next_byte_bits'][0])}, {f(L['mi_next_byte_bits'][1])}, "
             f"{f(L['mi_next_byte_bits'][2])}, {f(L['mi_next_byte_bits'][3])} bits for j=0..3, {L['mi_next_byte_bits'][8]:.3f} "
             f"at j=8. The state's retained bits fall about as fast as this (ratio state/MI 4-5 at j=1..4, ~3 at j=8), i.e. the "
             f"model keeps the recent bytes that predict the next one and drops the rest.")
    t0 = L["t15_only"]["chi64_step0"]["info_bits"]
    n.append(f"[lag, step 0 = copy init] The untrained near-identity chain does NOT forget: >=0.8 bits about every byte "
             f"since the window start (t=15 only: j=0 {f(t0[0])}, j=4 {f(t0[4])}, j=8 {f(t0[8])}, j=15 {f(t0[15])}, the first "
             f"byte of the window best = primacy). Trained chi=64 beats it only for j<=2 and falls below it from j=3 "
             f"({f(a[3])} vs {f(z[3])}). Training teaches the chain to forget.")
    sw, ew = s64["same_word"]["info_bits"], s64["earlier_word"]["info_bits"]
    swf, ewf = s64["same_word"]["frac_of_entropy"], s64["earlier_word"]["frac_of_entropy"]
    n.append(f"[split, chi=64; confounded, see split-control note] Same word vs earlier word (lag j): j=4 {f(sw[3])} vs {f(ew[3])} bits, j=5 {f(sw[4])} vs "
             f"{f(ew[4])}, j=6 {f(sw[5])} vs {f(ew[5])}, j=8 {f(sw[7])} vs {f(ew[7])} (n_fit {s64['same_word']['n_fit'][7]} "
             f"same-word states at j=8; j>=9 too rare). As a fraction of the byte's entropy: same word stays flat at "
             f"{f(swf[3])}-{f(swf[7])} from j=4 to 8, earlier word falls {f(ewf[3])} -> {f(ewf[7])}. Inside the current word "
             f"the state does not decay; across a space it drops. chi=128: same word {f(s128['same_word']['info_bits'][4])} vs "
             f"earlier {f(s128['earlier_word']['info_bits'][4])} at j=5, {f(s128['same_word']['info_bits'][7])} vs "
             f"{f(s128['earlier_word']['info_bits'][7])} at j=8. Step 0 shows no such split (j=8: "
             f"{f(S['chi64_step0']['same_word']['info_bits'][7])} vs {f(S['chi64_step0']['earlier_word']['info_bits'][7])}).")
    c3, c3p = S["ctrl_last3_pos"], S["chi64"]["ctrl_last3_pos"]
    dsw, dew = c3p["same_word"]["state_minus_ctrl_bits"], c3p["earlier_word"]["state_minus_ctrl_bits"]
    d128 = S["chi128"]["ctrl_last3_pos"]
    n.append(f"[split control, spelling/long-word confound] The last-3-bytes + position-in-word one-hot probe gets, same word "
             f"vs earlier word, j=4 {f(c3['same_word']['info_bits'][3])} vs {f(c3['earlier_word']['info_bits'][3])}, j=6 "
             f"{f(c3['same_word']['info_bits'][5])} vs {f(c3['earlier_word']['info_bits'][5])}, j=8 "
             f"{f(c3['same_word']['info_bits'][7])} vs {f(c3['earlier_word']['info_bits'][7])} bits. State minus this control "
             f"(chi=64): same word j=4 {f(dsw[3])}, 5 {f(dsw[4])}, 6 {f(dsw[5])}, 8 {f(dsw[7])}; earlier word j=4 {f(dew[3])}, "
             f"5 {f(dew[4])}, 6 {f(dew[5])}, 8 {f(dew[7])}. chi=128 same word j=6 {f(d128['same_word']['state_minus_ctrl_bits'][5])},"
             f" 8 {f(d128['same_word']['state_minus_ctrl_bits'][7])}; earlier word j=6 "
             f"{f(d128['earlier_word']['state_minus_ctrl_bits'][5])}, 8 {f(d128['earlier_word']['state_minus_ctrl_bits'][7])}. "
             f"(For j<=2 the control contains x_(t-j) itself.) Verdict: the flat same-word curve is explained by spelling "
             f"regularity + position in word (the state retains LESS than that control inside words); beyond the control the "
             f"state adds <=0.07 bits (chi=64) / <=0.17 (chi=128) about earlier-word bytes. The state is ~a 3-5 byte memory, "
             f"not a word buffer.")
    rows = []
    for k in FEATURES:
        r = F[k]
        rows.append(f"{k} {f(r['chi64']['bacc'])}/{f(r['chi128']['bacc'])} vs ctrl {f(r['ctrl_last3']['bacc'])} (step0 "
                    f"{f(r['chi64_step0']['bacc'])})")
    n.append("[features, balanced acc chi64/chi128 vs last-3-bytes control] " + "; ".join(rows) + ".")
    q = F["in_quote"]
    n.append(f"[features] Only in-quote clearly needs longer memory and is linearly present: balanced acc {f(q['chi64']['bacc'])} "
             f"(chi=64) / {f(q['chi128']['bacc'])} (chi=128) vs {f(q['ctrl_last3']['bacc'])} for the last 3 bytes and "
             f"{f(q['chi64_step0']['bacc'])} at step 0; {f(q['chi64']['info_bits'])}/{f(q['chi128']['info_bits'])} of "
             f"{f(q['chi64']['ce_prior_bits'])} bits. Words-since-sentence-start also beats the control "
             f"({f(F['words_since_sentence_start']['chi64']['bacc'])} vs "
             f"{f(F['words_since_sentence_start']['ctrl_last3']['bacc'])}) but the non-forgetting step-0 chain does better "
             f"({f(F['words_since_sentence_start']['chi64_step0']['bacc'])}); same for newline-in-window (step0 "
             f"{f(F['newline_in_window']['chi64_step0']['bacc'])} vs trained {f(F['newline_in_window']['chi64']['bacc'])}). "
             f"Position in word / capitalised / first word are read as well or better from 3 raw bytes than from the state.")
    v = o["variance_explained"]["chi64"]
    n.append(f"[variance, chi=64] Linear span of the 6 probe features (11 one-hot columns) explains {f(v['probe_features'])} of "
             f"state variance; the current byte alone {f(v['current_byte'])}, last 3 bytes {f(v['last3_bytes'])}. chi=128: "
             f"{f(o['variance_explained']['chi128']['probe_features'])} / {f(o['variance_explained']['chi128']['current_byte'])}"
             f" / {f(o['variance_explained']['chi128']['last3_bytes'])}. Most state variance is about the identity of the last "
             f"few bytes (in a nonlinear code), not the abstract features.")
    d = o["directions"]
    n.append("[directions, chi=64, ranked by fluctuation-deletion z] " + "; ".join(
        f"{x['id']} z {x['z']:.1f} ({x['fluct_delete_bits']:.2f} bits): {x['label']}" for x in d) + ".")
    n.append(f"[directions] The top direction (trained state PCA #0, 9.8% of variance, +1.58 bits) = trained in-state Tucker #0 "
             f"= min-norm PCA #0 = (−) min-norm out-state #1 (|activation corr| 0.73-0.96): one 'after a space vs end of word' "
             f"axis (corr {d[0]['feature_corr']['cur_is_space']:.2f} with current byte = space, "
             f"{d[0]['feature_corr']['pos_in_word']:.2f} with position in word). No curated direction tracks in-quote "
             f"(|corr| <= {max(abs(x['feature_corr']['in_quote']) for x in d):.2f}): the quote signal is spread out.")
    n.append(f"[gauge check] chi=64 lag curve on min-norm states differs from the trained-gauge one by <= "
             f"{o['_sanity']['lag_gauge_check_max_abs_diff_bits']:.3f} bits (max over lags).")
    return n


def main():
    args = sys.argv[1:]
    stage = args[0] if args and not args[0].startswith("--") else "all"
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 10
    if stage in ("prep", "all"):
        prep()
    if stage in ("probes", "all"):
        probes(workers)
    if stage in ("assemble", "all"):
        assemble()


if __name__ == "__main__":
    main()
