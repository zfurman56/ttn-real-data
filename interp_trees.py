"""Report 2 (round 2) -- what do the nodes of the trained trees detect?

python interp_trees.py job <job>     # one piece -> report2/data/.cache_interp/<job>.json (resumable: skips existing)
python interp_trees.py all [--workers 8]   # every missing job in parallel (single-threaded subprocesses), then main
python interp_trees.py main          # merge -> report2/data/interp_trees.json

Jobs
  reproduce              rerun structure_trees.part_blocks (seed 0) on the MNIST log-loss tree, compare with trees.json
  blocks:<run>           K=2 Tucker-block analysis (min-norm + trained gauge): what are the two blocks?
  feats:<run>            top/bottom real receptive fields per parent-leg Tucker direction, heights 1..5, two positions
  text_pairs             height-1 byte-pair nodes of the text tree: top-2 centred output components vs bigram PMI
  text_spans             heights 2-3 of the text tree: top-activating real 4-/8-byte spans per Tucker direction

Conventions: "A"/"B" = the two blocks of block_cluster (K=2); A is the block holding the larger share of the core's
parent-leg Tucker energy. Tucker directions are HOSVD factors of the core (structure_trees.tucker); a node state is the
normalised pool state of models.contract; its "share in A" = ||U_par[:, A]^T h||^2 (h unit norm, U_par orthogonal).
"""
import json
import os
import subprocess
import sys
import time

for _k, _v in (("JAX_PLATFORMS", "cpu"), ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"),
               ("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")):
    os.environ.setdefault(_k, _v)

import numpy as np

import data as D
import models as M
import structure_trees as ST
import train as T

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "report2", "data", "interp_trees.json")
CACHE = os.path.join(ROOT, "report2", "data", ".cache_interp")

MNIST_CE = "img_mnist_sh_chi32_lr0.003_ce"
SEEDS = [MNIST_CE, "img_mnist_sh_chi32_lr0.003_s1_ce", "img_mnist_sh_chi32_lr0.003_s2_ce"]
FASHION = "img_fashion_sh_chi32_lr0.003"
TEXT = "txt_chi32_lr0.003_ce"
JOBS = (["reproduce"] + [f"blocks:{n}" for n in SEEDS] + [f"feats:{MNIST_CE}", f"feats:{FASHION}", "text_pairs", "text_spans"])
r4 = ST.r4


# ============================================================================================== helpers
def ev(run, p, X, y):
    """Like structure_trees.evaluate(refit=True) plus per-class accuracy (one forward pass)."""
    F = ST.predict(run, p, X)
    kind = T.out_kind(run["cfg"])
    C = run["task"]["C"]
    m = T.metrics(F, y, C, kind=kind)
    out = {k: float(m[k]) for k in ("acc", "bpb", "brier")}
    pred = F.argmax(1)
    if C <= 10:
        out["acc_class"] = [float(np.mean(pred[y == c] == c)) for c in range(C)]
    if kind == "ce":
        from scipy.optimize import minimize_scalar
        Fc = F - F.mean(1, keepdims=True)

        def nll(la):
            Z = np.exp(la) * Fc
            Z = Z - Z.max(1, keepdims=True)
            return -np.mean(Z[np.arange(len(y)), y] - np.log(np.exp(Z).sum(1)))
        r = minimize_scalar(nll, bounds=(-12, 8), method="bounded")
        out["bpb_refit"] = float(r.fun / np.log(2))
    else:
        Y = np.eye(C)[y]
        a = float(np.sum(F * Y) / max(np.sum(F * F), 1e-300))
        out["brier_refit"] = float(np.mean(np.sum((a * F - Y) ** 2, 1)))
    return out


def crop(X, i, box):
    r0, r1, c0, c1 = box
    return (X[i, r0:r1, c0:c1] * 255).round().astype(np.uint8).ravel().tolist()


def mean_crop(X, ii, box):
    r0, r1, c0, c1 = box
    return (X[ii, r0:r1, c0:c1].mean(0) * 255).round().astype(np.uint8).ravel().tolist()


def blank_mask(X, box):
    r0, r1, c0, c1 = box
    return X[:, r0:r1, c0:c1].reshape(len(X), -1).max(1) == 0


def cluster_random_only(S2, K, rng, restarts=10, iters=50):
    """block_cluster without its sorted first restart (random initial labels only); returns (mass, labels)."""
    sizes = [np.repeat(np.arange(K), [len(a) for a in np.array_split(np.arange(d), K)]) for d in S2.shape]
    from scipy.optimize import linear_sum_assignment
    best = (-1, None)
    for _ in range(restarts):
        lab = [rng.permutation(sz) for sz in sizes]
        for _ in range(iters):
            changed = False
            for m in range(3):
                o = [x for x in range(3) if x != m]
                Tm = np.moveaxis(S2, [m] + o, [0, 1, 2])
                H1, H2 = np.eye(K)[lab[o[0]]], np.eye(K)[lab[o[1]]]
                mass = np.einsum("ijk,jq,kq->iq", Tm, H1, H2, optimize=True)
                _, cols = linear_sum_assignment(-mass[:, sizes[m]])
                new = sizes[m][cols]
                if np.any(new != lab[m]):
                    changed, lab[m] = True, new
            if not changed:
                break
        f = ST.block_mass(S2, lab) / S2.sum()
        if f > best[0]:
            best = (f, [l.copy() for l in lab])
    return best


def sorted_agreement(lab):
    """Per leg: fraction of indices whose block equals 'top half of the Tucker spectrum' (best of the two namings)."""
    out = []
    for l in lab:
        top = (np.arange(len(l)) >= len(l) // 2).astype(int)  # 0 = top half
        out.append(float(max(np.mean(l == top), np.mean(l == 1 - top))))
    return out


def node_positions(run, stage):
    pos, _ = M.pool_positions(run["tree"])
    js = run["tree"].stages[stage]
    return [int(pos[run["tree"].n_leaves + int(j)]) for j in js], [int(j) for j in js]


# ============================================================================================== 0. reproduce
def job_reproduce():
    mod = ST.load_model(MNIST_CE)
    run = mod["run"]
    X, y = ST.eval_set(run, 10000)
    res = ST.part_blocks(mod, X, y)
    old = json.load(open(os.path.join(ROOT, "report2", "data", "trees.json")))["blocks"][MNIST_CE]
    oldc = json.load(open(os.path.join(ST.CACHE, MNIST_CE + ".json")))["blocks"]
    out = {}
    for g in ("trained", "minnorm"):
        out[g] = dict(acc_block_now=[c["K"][2]["metric_block"]["acc"] for c in res[g]],
                      acc_block_trees_json=[c["K"]["2"]["metric_block"]["acc"] for c in old[g]],
                      acc_random_now=[c["K"][2]["metric_random_block"]["acc"] for c in res[g]],
                      acc_random_trees_json=[c["K"]["2"]["metric_random_block"]["acc"] for c in old[g]],
                      mass_now=[c["K"][2]["mass"] for c in res[g]],
                      labels_identical=[all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in
                                            zip(c["K"][2]["labels"], co["K"]["2"]["labels"])) for c, co in zip(res[g], oldc[g])],
                      sorted_split_agreement=[sorted_agreement(c["K"][2]["labels"]) for c in res[g]])
    return out


# ============================================================================================== 1. blocks
def job_blocks(name, n_top=8, n_rank=(4, 8, 12, 16, 20, 24)):
    t0 = time.time()
    mod = ST.load_model(name)
    run = mod["run"]
    tree = run["tree"]
    geo = {d["id"]: d for d in ST.node_geometry(run)}
    X, y = ST.eval_set(run, 10000)
    Xblank = np.zeros((1,) + X.shape[1:], X.dtype)
    nst = len(tree.stages)
    out = dict(run=name, gauges={})
    for g in ("minnorm", "trained"):
        p = mod["P"][g]
        H = ST.pool_states(run, p, X)
        Hb = ST.pool_states(run, p, Xblank)[0].astype(np.float64)
        rng = np.random.default_rng(0)
        full = ev(run, p, X, y)
        cores, facs = [], []
        for s, W, js in ST.core_list(p, tree):
            Us, ss, S = ST.tucker(W)
            S2 = S ** 2
            tot = S2.sum()
            lab = ST.block_cluster(S2, 2, rng)
            # name blocks: A = larger parent-leg Tucker energy
            e_par = [float(np.sum(ss[2][lab[2] == q] ** 2)) for q in (0, 1)]
            if e_par[1] > e_par[0]:
                lab = [1 - l for l in lab]
            mass = ST.block_mass(S2, lab) / tot
            rmass, rlab = cluster_random_only(S2, 2, np.random.default_rng(100 + s))
            sub = {}
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        m_ = (lab[0][:, None, None] == a) & (lab[1][None, :, None] == b) & (lab[2][None, None, :] == c)
                        sub["AB"[a] + "AB"[b] + "AB"[c]] = float(np.sum(S2 * m_) / tot)
            Hs = H[:2000]

            def mk(msk):
                Wn = ST.from_tucker(S * msk, Us)
                c = ST.norm_match(run, Hs, s, js, W, Wn)
                return ev(run, ST.replace_core(p, tree, s, js, c * Wn), X, y)

            L0, L1, L2 = lab[0][:, None, None], lab[1][None, :, None], lab[2][None, None, :]
            ones = np.ones(S.shape, bool)
            var = {"AAA": (L0 == 0) & (L1 == 0) & (L2 == 0), "BBB": (L0 == 1) & (L1 == 1) & (L2 == 1)}
            var["AAA+BBB"] = var["AAA"] | var["BBB"]
            var["outA"] = ones & (L2 == 0)
            var["outB"] = ones & (L2 == 1)
            rl = [rng.permutation(l) for l in lab]
            var["random_blocks"] = ST.block_mask(rl)
            metrics = {k: mk(v) for k, v in var.items()}
            trunc = {}
            for r in n_rank:
                ix = [np.arange(d) < min(r, d) for d in S.shape]
                trunc[r] = mk(ix[0][:, None, None] & ix[1][None, :, None] & ix[2][None, None, :])
            d = dict(stage=s, height=s + 1, shape=list(W.shape), labels=lab, mass=mass, sub_mass=sub,
                     sorted_split_agreement=sorted_agreement(lab), random_init_only=dict(mass=rmass,
                     sorted_split_agreement=sorted_agreement(rlab)), s_parent=ss[2], s_left=ss[0], s_right=ss[1],
                     metrics=metrics, trunc_rank=trunc)
            facs.append((Us, lab))
            # ---------------------------------------------------------------- state energy (non-root)
            if s < nst - 1:
                P_, J_ = node_positions(run, s)
                hs = H[:, P_].astype(np.float64)  # [N, nodes, chi]
                UA, UB = Us[2][:, lab[2] == 0], Us[2][:, lab[2] == 1]
                shA = np.sum((hs @ UA) ** 2, -1)  # [N, nodes]  (hs unit norm -> shB = 1 - shA)
                boxes = [geo[tree.n_leaves + j]["box"] for j in J_]
                blank = np.stack([blank_mask(X, b) for b in boxes], 1)  # [N, nodes]
                hb = Hb[P_[0]]
                hb_all_same = float(np.max(np.abs(Hb[P_] - hb)))
                cls = []
                for c in range(10):
                    mc = y == c
                    nb = mc[:, None] & ~blank
                    hc = hs[mc][~blank[mc]]  # nonblank states of class c, all nodes
                    hcen = hc - hc.mean(0)
                    vA = float(np.sum((hcen @ UA) ** 2) / np.sum(hcen ** 2))
                    cls.append(dict(shareA=float(shA[mc].mean()), shareA_nonblank=float(shA[nb].mean()), varA_nonblank=vA))
                hn = hs[~blank]
                hcen = hn - hn.mean(0)
                d["energy"] = dict(
                    shareA_mean=float(shA.mean()), shareA_nonblank=float(shA[~blank].mean()),
                    shareA_blank=float(np.sum((hb @ UA) ** 2)), blank_state_same_at_all_nodes_maxdiff=hb_all_same,
                    blank_rate=float(blank.mean()), varA_nonblank=float(np.sum((hcen @ UA) ** 2) / np.sum(hcen ** 2)),
                    cos_blank_vs_top_parent_dir=float(abs(hb @ Us[2][:, 0])),
                    cos_mean_nonblank_vs_top_parent_dir=float(abs(hn.mean(0) @ Us[2][:, 0]) / np.linalg.norm(hn.mean(0))),
                    shareA_quantiles=np.quantile(shA[~blank], [0.01, 0.1, 0.5, 0.9, 0.99]), per_class=cls)
                # top (node, image) pairs by share in A and in B; blank fractions; crops (distinct images)
                flatA = shA.ravel()
                ex = {}
                for key, sc in (("A", flatA), ("B", 1 - flatA)):
                    o = np.argsort(-sc)
                    ex[f"top50_blank_frac_{key}"] = float(blank.ravel()[o[:50]].mean())
                    for tag, cand in (("any", o), ("nonblank", o[~blank.ravel()[o]])):
                        seen, picks = set(), []
                        for f in cand:
                            i, k = divmod(int(f), shA.shape[1])
                            if i in seen:
                                continue
                            seen.add(i)
                            picks.append((i, k))
                            if len(picks) == n_top:
                                break
                        ex[f"{key}_{tag}"] = dict(crops=[crop(X, i, boxes[k]) for i, k in picks],
                                                  shape=[boxes[0][1] - boxes[0][0], boxes[0][3] - boxes[0][2]],
                                                  box=[boxes[k] for _, k in picks], label=[int(y[i]) for i, _ in picks],
                                                  share=[float(sc[i * shA.shape[1] + k]) for i, k in picks])
                    top500 = o[~blank.ravel()[o]][:500] // shA.shape[1]
                    ex[f"top500_nonblank_class_hist_{key}"] = np.bincount(y[top500], minlength=10).tolist()
                d["examples"] = ex
            cores.append(d)
            print(name, g, "stage", s, f"mass {mass:.3f} AAA {metrics['AAA']['acc']:.4f} BBB {metrics['BBB']['acc']:.4f} "
                  f"AAA+BBB {metrics['AAA+BBB']['acc']:.4f} rand {metrics['random_blocks']['acc']:.3f} "
                  f"sorted {d['sorted_split_agreement']}  {time.time() - t0:.0f}s", flush=True)
        # ---------------------------------------------------------------- flow across levels
        flow = []
        lp = ST.leaf_in(run, p, X[:2000])
        lp = np.asarray(lp, np.float64)
        lp = lp / np.linalg.norm(lp, axis=-1, keepdims=True)
        U0, lab0 = facs[0]
        flow.append(dict(frm="leaf", to=1, data_in_share=[[float(np.mean([np.mean(np.sum((lp @ U0[leg][:, lab0[leg] == b]) ** 2, -1))
                                                                          for leg in (0, 1)])) for b in (0, 1)]]))
        pos, lr = M.pool_positions(tree)
        for s in range(nst - 1):
            Uc, lc = facs[s]
            Up, lpb = facs[s + 1]
            Wf, Df = np.zeros((2, 2)), np.zeros((2, 2))
            js1 = [int(j) for j in tree.stages[s + 1]]
            for leg in (0, 1):
                Uin = Up[leg]
                ch = [int(pos[tree.nodes[j][leg]]) for j in js1]
                hc = H[:2000, ch].astype(np.float64).reshape(-1, H.shape[-1])
                for a in (0, 1):
                    Ua = Uc[2][:, lc[2] == a]
                    pa = (hc @ Ua) @ Ua.T
                    for b in (0, 1):
                        Ub = Uin[:, lpb[leg] == b]
                        Wf[a, b] += np.sum((Ua.T @ Ub) ** 2) / Ua.shape[1] / 2
                        Df[a, b] += np.mean(np.sum((pa @ Ub) ** 2, -1)) / 2
            flow.append(dict(frm=s + 1, to=s + 2, weight_flow=Wf, data_flow=Df))
        # all non-root cores truncated at once to Tucker rank r
        allr = {}
        for r in (8, 12, 16):
            q = p
            for s, W, js in ST.core_list(p, tree)[:-1]:
                Us, ss, S = ST.tucker(W)
                ix = np.arange(32) < r
                q = ST.replace_core(q, tree, s, js, ST.from_tucker(S * (ix[:, None, None] & ix[None, :, None] & ix[None, None, :]), Us))
            allr[r] = ev(run, q, X, y)
        out["gauges"][g] = dict(full=full, cores=cores, flow=flow, all_cores_trunc_rank=allr)
    return out


# ============================================================================================== 2. feature visualisation
def job_feats(name, heights=(1, 2, 3, 4, 5), patches=(27, 36), n_dir=4, k=8, n_mean=50):
    mod = ST.load_model(name)
    run = mod["run"]
    tree = run["tree"]
    pos, _ = M.pool_positions(tree)
    geo = ST.node_geometry(run)
    X, y = ST.eval_set(run, 10000)
    out = dict(run=name, positions={})
    raw = {}
    for g in ("trained", "minnorm"):
        H = ST.pool_states(run, mod["P"][g], X)
        for patch in patches:
            res = []
            for h in heights:
                nd = [d for d in geo if d["height"] == h and patch in d["positions"]][0]
                W = np.asarray(mod["P"][g]["cores"][nd["stage"]], np.float64)
                W = W if W.ndim == 3 else W[nd["index"]]
                Uo, so, _ = np.linalg.svd(ST.unfold(W, 2), full_matrices=False)
                box = nd["box"]
                hs = H[:, pos[nd["id"]]].astype(np.float64)
                blank = blank_mask(X, box)
                hc = hs - hs.mean(0)
                dirs = []
                for r in range(n_dir):
                    u = ST._sign_fix(Uo[:, r])
                    sc = hs @ u
                    o = np.argsort(-sc)
                    top, bot = o[:n_mean], o[::-1][:n_mean]
                    r0, r1, c0, c1 = box
                    contrast = X[top, r0:r1, c0:c1].mean(0) - X[bot, r0:r1, c0:c1].mean(0)
                    raw[(g, patch, h, r)] = dict(contrast=contrast.ravel(), top=set(top.tolist()), bot=set(bot.tolist()))
                    d = dict(r=r, s=float(so[r]), s_frac=float(so[r] ** 2 / np.sum(so ** 2)),
                             var_frac=float(np.mean((hc @ u) ** 2) / np.mean(np.sum(hc ** 2, 1))),
                             mean_top=mean_crop(X, top, box), mean_bottom=mean_crop(X, bot, box),
                             blank_frac_top=float(blank[top].mean()), blank_frac_bottom=float(blank[bot].mean()),
                             class_hist_top=np.bincount(y[top], minlength=10).tolist(),
                             class_hist_bottom=np.bincount(y[bot], minlength=10).tolist(),
                             ink_top=float(X[top, r0:r1, c0:c1].mean()), ink_bottom=float(X[bot, r0:r1, c0:c1].mean()),
                             score_q=np.quantile(sc, [0.01, 0.25, 0.5, 0.75, 0.99]))
                    if g == "trained":
                        d.update(top=[crop(X, i, box) for i in o[:k]], bottom=[crop(X, i, box) for i in o[::-1][:k]],
                                 top_label=[int(y[i]) for i in o[:k]], bottom_label=[int(y[i]) for i in o[::-1][:k]],
                                 top_scores=sc[o[:k]], bottom_scores=sc[o[::-1][:k]])
                    dirs.append(d)
                res.append(dict(node=nd["id"], height=h, box=box, shape=[box[1] - box[0], box[3] - box[2]],
                                ink_mean=float(X[:, box[0]:box[1], box[2]:box[3]].mean()), blank_rate=float(blank.mean()),
                                dirs=dirs))
            out["positions"].setdefault(str(patch), {})[g] = res
        del H
    # trained vs min-norm: match each trained direction to the min-norm direction with the most similar contrast image
    match = {}
    for patch in patches:
        rows = []
        for h in heights:
            for r in range(n_dir):
                a = raw[("trained", patch, h, r)]
                best = (-1, None, None)
                for r2 in range(n_dir):
                    b = raw[("minnorm", patch, h, r2)]
                    c = float(np.corrcoef(a["contrast"], b["contrast"])[0, 1]) if np.std(b["contrast"]) > 0 else 0.0
                    if abs(c) > abs(best[0]) or best[1] is None:
                        best = (c, r2, b)
                c, r2, b = best
                same = (b["top"], b["bot"]) if c >= 0 else (b["bot"], b["top"])
                jac = len(a["top"] & same[0]) / len(a["top"] | same[0])
                rows.append(dict(height=h, r=r, best_minnorm_r=r2, contrast_corr=c, jaccard_top50=jac))
        match[str(patch)] = rows
    out["trained_vs_minnorm"] = match
    return out


# ============================================================================================== 3. text
def _decode(vocab, ids):
    b = "".join(vocab[i] if len(vocab[i]) == 1 else {"<eos>": "¶", "<unk>": "?"}[vocab[i]] for i in ids)
    try:
        return b.encode("latin-1").decode("utf-8", errors="replace")
    except UnicodeEncodeError:
        return b


def _additive_r2(Mp, mask):
    """R^2 of a(first byte) + b(second byte), of a alone and of b alone, over the masked pairs of a 2-D map."""
    I, J_ = np.nonzero(mask)
    yv = Mp[mask]
    n1, n2 = Mp.shape
    A1, A2 = np.eye(n1)[I], np.eye(n2)[J_]
    out = []
    for Xf in (np.concatenate([A1, A2], 1), A1, A2):
        coef, *_ = np.linalg.lstsq(Xf, yv, rcond=None)
        out.append(float(1 - np.sum((yv - Xf @ coef) ** 2) / np.sum((yv - yv.mean()) ** 2)))
    return out


def _resid_additive(Mp, mask):
    I, J_ = np.nonzero(mask)
    yv = Mp[mask]
    Xf = np.concatenate([np.eye(Mp.shape[0])[I], np.eye(Mp.shape[1])[J_]], 1)
    coef, *_ = np.linalg.lstsq(Xf, yv, rcond=None)
    return yv - Xf @ coef


def _corr_interaction(Mp, pmi, mask):
    """Correlation of the non-additive parts (residuals after a(first)+b(second)) of a component map and of PMI."""
    return float(np.corrcoef(_resid_additive(Mp, mask), _resid_additive(pmi, mask))[0, 1])


def job_text_pairs(n_freq=30, n_comp=2, n_list=12, recent=4):
    mod = ST.load_model(TEXT)
    run = mod["run"]
    tree = run["tree"]
    J, vocab = ST.bigram_counts()
    V = J.shape[0]
    P = J / J.sum()
    freq = np.argsort(-J.sum(1))[:n_freq]
    Ps = (J + 0.5) / (J + 0.5).sum()
    PMI = np.log(Ps) - np.log(Ps.sum(1, keepdims=True)) - np.log(Ps.sum(0, keepdims=True))
    pmiF = PMI[np.ix_(freq, freq)]
    maskF = J[np.ix_(freq, freq)] >= 20
    frequent_pair = P >= 1e-4
    rng = np.random.default_rng(0)
    split = rng.random(maskF.sum()) < 0.5
    pair = lambda f: ST.byte_label(vocab[f // V]) + ST.byte_label(vocab[f % V])
    geo = {d["id"]: d for d in ST.node_geometry(run)}
    nodes = []
    for s, _, js in ST.core_list(mod["P"]["trained"], tree):
        if s != 0:
            continue
        j = js[0]
        nd = dict(node=tree.n_leaves + j, positions=geo[tree.n_leaves + j]["positions"], gauges={})
        for g in ("trained", "minnorm", "step0"):
            p = mod["P"][g]
            W = [w for (ss, w, jj) in ST.core_list(p, tree) if ss == 0 and jj[0] == j][0]
            E = np.asarray(p["emb"], np.float64)
            Lm = np.concatenate([np.ones((V, 1)), E], 1)
            Tab = np.einsum("ai,bj,ijk->abk", Lm, Lm, W, optimize=True)
            m = np.einsum("ab,abk->k", P, Tab)
            Zc = Tab - m
            _, sv, Vt = np.linalg.svd((np.sqrt(P)[..., None] * Zc).reshape(V * V, -1), full_matrices=False)
            score = np.einsum("abk,rk->rab", Zc, Vt[:n_comp])
            comps = []
            for r in range(n_comp):
                sc = score[r]
                mapF = sc[np.ix_(freq, freq)]
                cr = float(np.corrcoef(mapF[maskF], pmiF[maskF])[0, 1])
                if cr < 0:  # orient each component so that + goes with high PMI
                    sc, mapF, cr = -sc, -mapF, -cr
                order = np.argsort(np.where(frequent_pair, -sc, np.inf).ravel())
                order_b = np.argsort(np.where(frequent_pair, sc, np.inf).ravel())
                c = dict(corr_pmi=cr, corr_pmi_interaction=_corr_interaction(mapF, pmiF, maskF),
                         additive_r2=_additive_r2(mapF, maskF)[0], first_byte_r2=_additive_r2(mapF, maskF)[1],
                         second_byte_r2=_additive_r2(mapF, maskF)[2], spearman_pmi=float(np.corrcoef(np.argsort(np.argsort(mapF[maskF])),
                                                                     np.argsort(np.argsort(pmiF[maskF])))[0, 1]),
                         top=[pair(f) for f in order[:n_list]], bottom=[pair(f) for f in order_b[:n_list]],
                         top_pmi=[float(PMI[f // V, f % V]) for f in order[:n_list]],
                         bottom_pmi=[float(PMI[f // V, f % V]) for f in order_b[:n_list]],
                         scale=float(np.max(np.abs(mapF))), map=mapF / np.max(np.abs(mapF)))
                comps.append(c)
            # held-out probe: PMI ~ a + b1 c1 + b2 c2 on half the (masked) pairs, R^2 on the other half
            Xf = np.stack([cc["map"][maskF] for cc in comps], 1)
            Xf1 = np.concatenate([np.ones((len(Xf), 1)), Xf], 1)
            yv = pmiF[maskF]
            coef, *_ = np.linalg.lstsq(Xf1[split], yv[split], rcond=None)
            pr = Xf1[~split] @ coef
            r2 = float(1 - np.sum((yv[~split] - pr) ** 2) / np.sum((yv[~split] - yv[~split].mean()) ** 2))
            nd["gauges"][g] = dict(var_frac=(sv ** 2 / np.sum(sv ** 2))[:4], components=comps, r2_pmi_top2_heldout=r2)
        nodes.append(nd)
    # pick: among the `recent` height-1 nodes nearest the most recent byte, the 2 with the highest max |corr| (trained)
    near = sorted(nodes, key=lambda d: -max(d["positions"]))[:recent]
    picked = sorted(near, key=lambda d: -max(c["corr_pmi"] for c in d["gauges"]["trained"]["components"]))[:2]
    pick_ids = [d["node"] for d in picked]
    for d in nodes:
        for g in d["gauges"]:
            for c in d["gauges"][g]["components"]:
                if d["node"] not in pick_ids or g != "trained":
                    c.pop("map")
    return dict(run=TEXT, bytes=[ST.byte_label(vocab[i]) for i in freq], pmi=pmiF, pmi_additive_r2=_additive_r2(pmiF, maskF), pmi_mask=maskF.astype(int).tolist(),
                nodes=nodes, picked=pick_ids, pick_rule=f"of the {recent} height-1 nodes nearest the most recent byte, the 2 "
                "with the highest correlation of a top-2 component map with PMI (trained gauge)")


def job_text_spans(n_win=60000, n_dir=4, k=12, ctx=8, nodes_spec=((2, 15), (3, 15), (2, 3), (3, 7))):
    mod = ST.load_model(TEXT)
    run = mod["run"]
    tree = run["tree"]
    pos, _ = M.pool_positions(tree)
    geo = ST.node_geometry(run)
    arrs, meta = D.load_text()
    vocab = meta["vocab"]
    n = run["cfg"]["n"]
    tpos = D.text_eval_positions(arrs["val"], n + ctx, n_win, seed=11)
    Wn, _ = D.text_windows(arrs["val"], tpos, n + ctx)
    Wn = Wn.astype(np.int32)
    Xw = Wn[:, ctx:]
    out = dict(run=TEXT, n_windows=n_win, nodes=[])
    for g in ("trained", "minnorm"):
        H = ST.pool_states(run, mod["P"][g], Xw)
        for h, last in nodes_spec:
            nd = [d for d in geo if d["height"] == h and last in d["positions"]][0]
            W = np.asarray(mod["P"][g]["cores"][nd["stage"]], np.float64)
            W = W if W.ndim == 3 else W[nd["index"]]
            Uo, so, _ = np.linalg.svd(ST.unfold(W, 2), full_matrices=False)
            P0, P1 = min(nd["positions"]), max(nd["positions"])
            hs = H[:, pos[nd["id"]]].astype(np.float64)
            hc = hs - hs.mean(0)
            dirs = []
            for r in range(n_dir):
                u = ST._sign_fix(Uo[:, r])
                sc = hs @ u
                ent = {}
                for key, o in (("top", np.argsort(-sc)), ("bottom", np.argsort(sc))):
                    seen, rows = {}, []
                    for i in o[:20000]:
                        sp = _decode(vocab, Xw[i, P0:P1 + 1])
                        if sp in seen:
                            seen[sp] += 1
                            continue
                        seen[sp] = 1
                        rows.append(dict(span=sp, before=_decode(vocab, Wn[i, ctx + P0 - min(ctx, ctx + P0):ctx + P0]),
                                         score=float(sc[i])))
                        if len(rows) == k:
                            break
                    for rw in rows:
                        rw["n_dup_in_top20000"] = seen[rw["span"]]
                    ent[key] = rows
                    # fraction of top/bottom 500 windows whose span ends with (or contains) a space / newline
                    spans = [_decode(vocab, Xw[i, P0:P1 + 1]) for i in o[:500]]
                    ent[key + "_500_frac_end_space"] = float(np.mean([s_[-1] in " \n" for s_ in spans]))
                    ent[key + "_500_frac_contains_space"] = float(np.mean([(" " in s_) or ("\n" in s_) for s_ in spans]))
                    ent[key + "_500_frac_starts_space"] = float(np.mean([s_[0] in " \n" for s_ in spans]))
                    last = Xw[o[:500], P1]
                    mode = int(np.bincount(last, minlength=len(vocab)).argmax())
                    ent[key + "_500_last_byte_mode"] = ST.byte_label(vocab[mode])
                    ent[key + "_500_last_byte_mode_frac"] = float(np.mean(last == mode))
                    ent[key + "_last_byte_mode_base_frac"] = float(np.mean(Xw[:, P1] == mode))
                    sfx = [s_[-2:] for s_ in spans]
                    sm = max(set(sfx), key=sfx.count)
                    ent[key + "_500_suffix2_mode"] = sm
                    ent[key + "_500_suffix2_mode_frac"] = sfx.count(sm) / len(sfx)
                dirs.append(dict(r=r, s=float(so[r]), var_frac=float(np.mean((hc @ u) ** 2) / np.mean(np.sum(hc ** 2, 1))),
                                 base_frac_end_space=float(np.mean(np.isin(Xw[:, P1], [2, 3]))),
                                 base_frac_starts_space=float(np.mean(np.isin(Xw[:, P0], [2, 3]))), **ent))
            out["nodes"].append(dict(gauge=g, node=nd["id"], height=h, positions=nd["positions"], dirs=dirs))
            print(g, h, nd["positions"], [(d["top"][0]["span"], d["bottom"][0]["span"]) for d in dirs], flush=True)
        del H
    return out


# ============================================================================================== driver
def run_job(job):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, job.replace(":", "__") + ".json")
    if os.path.exists(path):
        print("exists", path, flush=True)
        return
    t0 = time.time()
    if job == "reproduce":
        res = job_reproduce()
    elif job.startswith("blocks:"):
        res = job_blocks(job.split(":", 1)[1])
    elif job.startswith("feats:"):
        res = job_feats(job.split(":", 1)[1])
    elif job == "text_pairs":
        res = job_text_pairs()
    elif job == "text_spans":
        res = job_text_spans()
    else:
        raise ValueError(job)
    res = r4(res)
    res["_wall"] = time.time() - t0
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print("done", job, round(time.time() - t0), "s", flush=True)


def run_all(workers=8):
    todo = [j for j in JOBS if not os.path.exists(os.path.join(CACHE, j.replace(":", "__") + ".json"))]
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    procs = []
    while todo or procs:
        while todo and len(procs) < workers:
            j = todo.pop(0)
            lg = open(os.path.join(ROOT, "logs", "interp_" + j.replace(":", "__") + ".log"), "w")
            procs.append((j, subprocess.Popen([sys.executable, __file__, "job", j], stdout=lg, stderr=subprocess.STDOUT, cwd=ROOT)))
        time.sleep(5)
        for j, pr in list(procs):
            if pr.poll() is not None:
                print("finished", j, pr.returncode, flush=True)
                procs.remove((j, pr))
    main()


def load(job):
    path = os.path.join(CACHE, job.replace(":", "__") + ".json")
    return json.load(open(path)) if os.path.exists(path) else None


def _purity(hist):
    h = np.asarray(hist, float)
    return float(h.max() / h.sum())


def _purity_null(n=50, C=10, draws=4000, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.mean([np.bincount(rng.integers(0, C, n), minlength=C).max() / n for _ in range(draws)]))


def feats_purity(f, g):
    """Mean top-50 class purity (max class fraction) per height, over directions, both ends and both positions."""
    by_h = {}
    for patch, gd in f["positions"].items():
        for nd in gd[g]:
            for dr in nd["dirs"]:
                by_h.setdefault(nd["height"], []).extend([_purity(dr["class_hist_top"]), _purity(dr["class_hist_bottom"])])
    return {h: float(np.mean(v)) for h, v in sorted(by_h.items())}


def make_notes(d):
    N = []
    f = lambda x, k=3: "nan" if x is None else f"{x:.{k}g}"
    j = lambda xs, k=3: " ".join(f(x, k) for x in xs)
    if "reproduce" in d:
        R = d["reproduce"]["minnorm"]
        N.append(f"[reproduce] part_blocks rerun (seed 0) gives identical labels at all {len(R['labels_identical'])} cores "
                 f"({all(R['labels_identical']) and all(d['reproduce']['trained']['labels_identical'])}) and the same K=2 accuracies "
                 f"(min-norm {j(R['acc_block_now'])})")
    B = d.get("blocks", {})
    if MNIST_CE in B:
        g0 = B[MNIST_CE]["gauges"]["minnorm"]
        agr = [min(c["sorted_split_agreement"]) for n in B for c in B[n]["gauges"]["minnorm"]["cores"]]
        rnd = [c["random_init_only"] for n in B for c in B[n]["gauges"]["minnorm"]["cores"]]
        N.append(f"[blocks = Tucker halves] in every core of all {len(B)} seeds (min-norm) the K=2 blocks are just the top-16 vs the "
                 f"bottom-16 HOSVD directions of each leg (agreement with that split {f(min(agr), 3)}-{f(max(agr), 3)} per leg; "
                 "block_cluster's first restart starts from exactly this split, and 10 random-init-only restarts converge to the same "
                 f"split (agreement >= {f(min(min(r['sorted_split_agreement']) for r in rnd), 2)}, same mass): the optimal K=2 'blocks' "
                 "are the ordering of the Tucker spectrum, not a block structure")
        for n in B:
            cs = B[n]["gauges"]["minnorm"]["cores"]
            full = B[n]["gauges"]["minnorm"]["full"]["acc"]
            N.append(f"[blocks/{n}] keep one core's AAA (= Tucker truncation to 16x16x16) -> acc {j([c['metrics']['AAA']['acc'] for c in cs])}; "
                     f"AAA+BBB {j([c['metrics']['AAA+BBB']['acc'] for c in cs])}; BBB alone {j([c['metrics']['BBB']['acc'] for c in cs], 2)} "
                     f"(full {f(full, 4)}; heights 1-6): block B adds nothing, the '98% block split' is rank-16 compressibility")
        cs = g0["cores"]
        N.append(f"[blocks/{MNIST_CE}] block masses AAA/BBB of the HOSVD energy per level {j([c['sub_mass']['AAA'] for c in cs], 2)} / "
                 f"{j([c['sub_mass']['BBB'] for c in cs], 2)}; off-diagonal AAB (top inputs -> bottom output) "
                 f"{j([c['sub_mass']['AAB'] for c in cs], 2)} -- no second block")
        N.append(f"[blocks/{MNIST_CE}] output projected on A (all inputs kept) acc {j([c['metrics']['outA']['acc'] for c in cs])}; "
                 f"on B {j([c['metrics']['outB']['acc'] for c in cs], 2)}; per-class acc with only B never exceeds "
                 f"{f(max(max(c['metrics']['outB']['acc_class']) for c in cs[:-1]), 2)} below the root: B carries no class")
        for r in ("4", "8", "12", "16", "24"):
            pass
        tr = {r: [c["trunc_rank"][r]["acc"] for c in cs] for r in cs[0]["trunc_rank"]}
        N.append(f"[trunc/{MNIST_CE}] one core truncated to Tucker rank r (min-norm), acc per height 1-6: " +
                 "; ".join(f"r={r}: {j(v)}" for r, v in tr.items()))
        al = g0["all_cores_trunc_rank"]
        alt = B[MNIST_CE]["gauges"]["trained"]["all_cores_trunc_rank"]
        N.append(f"[trunc/{MNIST_CE}] ALL non-root cores truncated at once to rank 8/12/16: acc {f(al['8']['acc'])}/{f(al['12']['acc'])}/"
                 f"{f(al['16']['acc'])} min-norm vs {f(alt['8']['acc'])}/{f(alt['12']['acc'])}/{f(alt['16']['acc'])} trained gauge "
                 f"(full {f(g0['full']['acc'], 4)})")
        en = [c["energy"] for c in cs[:-1]]
        N.append(f"[energy/{MNIST_CE}] share of a node's (unit) state in block A per height 1-5: {j([e['shareA_nonblank'] for e in en])} "
                 f"(non-blank fields); class range {j([max(x['shareA_nonblank'] for x in e['per_class']) - min(x['shareA_nonblank'] for x in e['per_class']) for e in en], 2)}; "
                 f"state variance in A {j([e['varA_nonblank'] for e in en])}")
        N.append(f"[blank/{MNIST_CE}] blank-field state: share in A {j([e['shareA_blank'] for e in en])}, |cos| with top parent "
                 f"direction {j([e['cos_blank_vs_top_parent_dir'] for e in en], 2)}; blank fields among top-50 by share-A "
                 f"{j([c['examples']['top50_blank_frac_A'] for c in cs[:-1]], 2)} / by share-B {j([c['examples']['top50_blank_frac_B'] for c in cs[:-1]], 2)} "
                 f"(base rate {j([e['blank_rate'] for e in en], 2)}): neither block is a blank-patch channel (blank states sit at the "
                 "typical A share)")
        fl = [x for x in g0["flow"] if "data_flow" in x]
        N.append(f"[flow/{MNIST_CE}] child out-A energy landing in parent in-A (data, of total state energy): "
                 f"{j([x['data_flow'][0][0] for x in fl])}; out-B -> in-B {j([x['data_flow'][1][1] for x in fl], 2)}; "
                 f"weight subspaces A->A {j([x['weight_flow'][0][0] for x in fl], 2)} (0.5 = unrelated); largely forced by min-norm "
                 "balancing (child output Gramian = parent input Gramian), so not a finding")
    F = d.get("feats", {})
    nul = _purity_null()
    for n in F:
        pt, pm = feats_purity(F[n], "trained"), feats_purity(F[n], "minnorm")
        N.append(f"[feats/{n}] class purity of the top-50 / bottom-50 images per Tucker direction, heights 1-5: "
                 f"{j(pt.values(), 2)} trained, {j(pm.values(), 2)} min-norm (random 50: {f(nul, 2)})")
        m = [r for p in F[n]["trained_vs_minnorm"].values() for r in p]
        N.append(f"[feats/{n}] trained vs min-norm directions: best-match |corr| of top-minus-bottom mean images median "
                 f"{f(np.median([abs(r['contrast_corr']) for r in m]), 2)}, top-50 Jaccard median {f(np.median([r['jaccard_top50'] for r in m]), 2)}: "
                 "similar kinds of pictures, different individual directions")
    if "text_pairs" in d:
        tp = d["text_pairs"]
        cc = [abs(c["corr_pmi"]) for nd in tp["nodes"] for c in nd["gauges"]["trained"]["components"]]
        ci = [abs(c["corr_pmi_interaction"]) for nd in tp["nodes"] for c in nd["gauges"]["trained"]["components"]]
        ad = [c["additive_r2"] for nd in tp["nodes"] for c in nd["gauges"]["trained"]["components"]]
        a0 = [c["additive_r2"] for nd in tp["nodes"] for c in nd["gauges"]["step0"]["components"]]
        sb = [c["second_byte_r2"] for nd in tp["nodes"] for c in nd["gauges"]["trained"]["components"]]
        N.append(f"[text_pairs] top-2 centred output components of the 8 byte-pair nodes vs PMI (30 bytes): |corr| <= {f(max(cc), 2)}, "
                 f"interaction parts |corr| <= {f(max(ci), 2)} -- null; the maps are {f(min(ad), 2)}-{f(max(ad), 2)} additive "
                 f"(a(first)+b(second); step 0 {f(min(a0), 3)}), second byte alone R^2 {f(min(sb), 2)}-{f(max(sb), 2)}")
        for nd in tp["nodes"]:
            if nd["node"] in tp["picked"]:
                c = nd["gauges"]["trained"]["components"]
                N.append(f"[text_pairs] node {nd['positions']}: comp1 + {' '.join(c[0]['top'][:6])} / - {' '.join(c[0]['bottom'][:6])}; "
                         f"comp2 + {' '.join(c[1]['top'][:6])} / - {' '.join(c[1]['bottom'][:6])}")
    if "text_spans" in d:
        for nd in d["text_spans"]["nodes"]:
            if max(nd["positions"]) != 15:
                continue
            cand = [(r, e) for r in nd["dirs"] for e in ("top", "bottom")]
            best = sorted(cand, key=lambda t: -t[0][t[1] + "_500_last_byte_mode_frac"])[:2]
            txt = []
            for r, e in best:
                txt.append(f"dir {r['r']} {e}: last byte '{r[e + '_500_last_byte_mode']}' in {f(r[e + '_500_last_byte_mode_frac'], 2)} of the "
                           f"top-500 (base {f(r[e + '_last_byte_mode_base_frac'], 2)}), suffix '{r[e + '_500_suffix2_mode']}' "
                           f"{f(r[e + '_500_suffix2_mode_frac'], 2)}, e.g. {' | '.join(repr(x['span']) for x in r[e][:4])}")
            N.append(f"[text_spans/{nd['gauge']}] height {nd['height']} node {nd['positions'][0]}-{nd['positions'][-1]}: " + "; ".join(txt))
    return N


def main():
    data = {"_meta": dict(
        runs=dict(blocks=SEEDS, feats=[MNIST_CE, FASHION], text=TEXT),
        settings=dict(
            eval="image: test split, 10000 images; text: val windows",
            blocks="structure_trees.block_cluster(K=2, rng seed 0) on squared HOSVD core entries per core; A = block with the "
                   "larger parent-leg Tucker energy; metrics after replacing ONE (shared) core, norm-matched as in part_blocks; "
                   "acc + bpb after a refitted global logit scale (bpb_refit)",
            variants="AAA / BBB = keep only that diagonal block; AAA+BBB = the block-diagonal core of part_blocks; outA/outB = "
                     "keep all inputs, project the parent leg onto that block's Tucker directions; trunc_rank[r] = Tucker "
                     "truncation of all three legs to the top r directions",
            energy="share of each unit-norm node state on block A's parent-leg Tucker directions (1 - share = block B); blank = "
                   "receptive field with all pixels 0; varA = share of the (non-blank) state variance in A",
            flow="weight_flow[a][b] = ||U_out_a^T U_in_b||_F^2 / dim(a): fraction of the child's out-block a subspace inside the "
                 "parent's in-block b (mean over left/right legs); data_flow = same with the child's projected data states "
                 "(fraction of total state energy)",
            feats="node containing patch 27 (row 3, col 3) and patch 36 (row 4, col 4) at heights 1..5; top 4 parent-leg Tucker "
                  "directions of the core; top/bottom 8 test images by projection of the normalised state; mean_top/mean_bottom "
                  "= mean receptive field of the top/bottom 50 (uint8); crops only stored for the trained gauge",
            text_pairs="height-1 byte-pair tables; top-2 centred output components (frequency-weighted SVD); 30 most frequent "
                       "bytes; PMI add-0.5 smoothed over the first 50M train bytes; corr over pairs with count >= 20",
            text_spans="60000 val windows (seed 11); top/bottom distinct spans per parent-leg Tucker direction; 'before' = up to "
                       "8 preceding bytes the node does not see"),
        image_layout="32x32 padded images; crops row-major uint8 of the node's box [r0, r1, c0, c1]",
        text_layout="positions 0..15, 15 = most recent byte"), "_notes": []}
    rep = load("reproduce")
    if rep:
        data["reproduce"] = rep
    data["blocks"] = {}
    for n in SEEDS:
        b = load("blocks:" + n)
        if b is None:
            continue
        b.pop("_wall", None)
        for g, gd in b["gauges"].items():
            for c in gd["cores"]:
                if not (n == MNIST_CE and g == "minnorm") and "examples" in c:
                    for key in list(c["examples"]):
                        if isinstance(c["examples"][key], dict):
                            c["examples"][key].pop("crops")
        data["blocks"][n] = b
    data["feats"] = {}
    for n in (MNIST_CE, FASHION):
        f = load("feats:" + n)
        if f is not None:
            f.pop("_wall", None)
            data["feats"][n] = f
    for key in ("text_pairs", "text_spans"):
        t = load(key)
        if t is not None:
            t.pop("_wall", None)
            data[key] = t
    data["_notes"] = make_notes(data)
    json.dump(r4(data), open(OUT, "w"), separators=(",", ":"), ensure_ascii=False)
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB", flush=True)
    for k in data:
        print(f"  {k}: {len(json.dumps(r4(data[k]), separators=(',', ':'), ensure_ascii=False)) // 1024} KB")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "job":
        run_job(sys.argv[2])
    elif cmd == "all":
        run_all(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8)
    elif cmd == "main":
        main()
