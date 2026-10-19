"""Untied MPS LM (model "mpslm_untied", train.py / models.mpslm_untied_apply) vs the tied chain (report 3, A2 runs).

python report3/untied.py verify <run> [tied_ref]        init checks: per-bond charge at step 0, same function as the tied init
python report3/untied.py strata                          stratum-invariance test (runs r3_u_strata_f32 / _f64), like Finding 11
python report3/untied.py measure <run> [--workers 8]     dyn_measure.py's own per-checkpoint suite (same Fixed data, same
                                                         sections tucker/loss/lag/reset/quote + per-bond charges), CPU workers
                                                         -> report3/data/dyn/<run>.json (same format as the tied runs; spectra
                                                         keyed "<leg>@t" per position t)
python report3/untied.py analyse                         -> report3/data/untied.json (head-to-head with the tied chain)

dyn_measure is reused unmodified: this module patches, in its own process only, the chain-specific pieces (spectra, norm, charges,
the Chain forward pass) so every other number is computed by exactly the same code as for the tied runs. Sections 'output' and
'input' (prefix continuation from mixed positions) and 'minnorm' are not run for untied models.
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
CPU_ENV = dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1", JAX_DEFAULT_MATMUL_PRECISION="highest")
SECTIONS_U = ("tucker", "loss", "lag", "reset", "quote")
RESULTS = os.path.join(ROOT, "results")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================================ patched pieces
def untied_spectra(p, ce):
    import numpy as np
    import dyn_measure as DM
    A, B, E = (np.asarray(p[k], np.float64) for k in ("A", "B", "emb"))
    out = {"h0": np.array([np.linalg.norm(p["h0"])])}
    for t in range(A.shape[0]):
        s_in, s_leg, s_out = DM.tucker_sv(A[t])
        Bt = B[t] - B[t].mean(1, keepdims=True) if ce else B[t]
        out[f"A_in@{t}"], out[f"A_leg@{t}"], out[f"A_out@{t}"] = s_in, s_leg, s_out
        out[f"B@{t}"] = DM.sv(Bt)
        out[f"emb_c@{t}"] = DM.sv(E[t] - E[t].mean(0))
    out["A_in"] = out["A_in@0"]  # alias only so that dyn_measure's progress message works; ignored by the analysis
    return out


def untied_norm(p, ce):
    import numpy as np
    B = np.asarray(p["B"], np.float64)
    B = B - B.mean(2, keepdims=True) if ce else B
    return float(sum(np.sum(np.asarray(a, np.float64) ** 2) for a in (p["A"], B, p["emb"], p["h0"])))


class UntiedChain:
    """structure_chain_behaviour.Chain interface for the untied model; run() starts at position 0 (h = None) or continues
    at position t0 (attribute, default = 0)."""

    def __init__(self, p):
        import jax
        import jax.numpy as jnp
        import numpy as np
        self.p = {k: jnp.asarray(np.asarray(p[k], np.float64)) for k in ("emb", "A", "h0", "B")}
        self.V, self.chi = self.p["B"].shape[2], self.p["A"].shape[1]
        self.Tn = self.p["A"].shape[0]
        L = jnp.concatenate([jnp.ones(self.p["emb"].shape[:2] + (1,)), self.p["emb"]], 2)  # [T, V, d]
        n = jnp.linalg.norm(L, axis=2)
        self.leafn, self.leaf_logn = L / n[..., None], jnp.log(n)
        self._scan = jax.jit(self._scan_impl, static_argnums=(3,))
        self.t0 = 0

    def _scan_impl(self, X, h, s, t0):
        import jax
        import jax.numpy as jnp
        Tl = X.shape[1]
        ts = jnp.arange(t0, t0 + Tl)

        def f(c, inp):
            h, s = c
            x, t = inp
            v = jnp.einsum("bi,bj,ijk->bk", h, self.leafn[t, x], self.p["A"][t])
            vn = jnp.linalg.norm(v, axis=-1)
            h = v / vn[:, None]
            s = s + jnp.log(vn) + self.leaf_logn[t, x]
            return (h, s), (h, s, (h @ self.p["B"][t]) * jnp.exp(s)[:, None])

        _, (H, S, Z) = jax.lax.scan(f, (h, s), (X.T, ts))
        return jnp.swapaxes(H, 0, 1), S.T, jnp.swapaxes(Z, 0, 1)

    def init(self, n):
        import numpy as np
        return np.broadcast_to(np.asarray(self.p["h0"]), (n, self.chi)).copy(), np.zeros(n)

    def run(self, X, h=None, s=None, bs=4096, last_only=False):
        import jax.numpy as jnp
        import numpy as np
        X = np.asarray(X, np.int32)
        t0 = 0 if h is None else self.t0
        assert t0 + X.shape[1] <= self.Tn, (t0, X.shape, self.Tn)
        if h is None:
            h, s = self.init(len(X))
        outs = []
        for i in range(0, len(X), bs):
            H, S, Z = self._scan(jnp.asarray(X[i:i + bs]), jnp.asarray(h[i:i + bs]), jnp.asarray(s[i:i + bs]), int(t0))
            if last_only:
                H, S, Z = H[:, -1], S[:, -1], Z[:, -1]
            outs.append((np.asarray(H), np.asarray(S), np.asarray(Z)))
        return tuple(np.concatenate([o[k] for o in outs]) for k in range(3))


def patch():
    """Patch dyn_measure / structure_chain_behaviour (this process only) for untied runs."""
    import numpy as np
    import dyn_measure as DM
    import structure_chain_behaviour as SB
    import train as T
    if getattr(DM, "_untied_patched", False):
        return DM
    orig_cfg, orig_measure, orig_chain = DM.run_cfg, DM.measure, SB.Chain

    def run_cfg(name):
        c = orig_cfg(name)
        if c["model"] == "mpslm_untied":
            c = {**c, "model": "mpslm", "_untied": True}
        return c

    def chain_factory(p):
        return UntiedChain(p) if np.asarray(p["A"]).ndim == 4 else orig_chain(p)

    def chain_spectra(p, ce):
        return untied_spectra(p, ce) if np.asarray(p["A"]).ndim == 4 else DM._orig_chain_spectra(p, ce)

    def chain_norm(p, ce):
        return untied_norm(p, ce) if np.asarray(p["A"]).ndim == 4 else DM._orig_chain_norm(p, ce)

    def measure(p, fx, cfg, sections, balancer=None, do_minnorm=True):
        if np.asarray(p["A"]).ndim != 4:
            return orig_measure(p, fx, cfg, sections, balancer, do_minnorm)
        secs = [s for s in sections if s not in ("charge", "minnorm", "output", "input")]
        out = orig_measure(p, fx, cfg, secs, None, False)
        Q = T.chain_untied_charges(p, DM.is_ce(cfg))  # B centred over bytes inside
        out["D"] = [q[0] for q in Q]
        out["G_fro"] = [[float(np.linalg.norm(q[1])), float(np.linalg.norm(q[2]))] for q in Q]
        out["Dc"] = np.zeros(1)
        return out

    DM._orig_chain_spectra, DM._orig_chain_norm = DM.chain_spectra, DM.chain_norm
    DM.run_cfg, DM.measure, DM.chain_spectra, DM.chain_norm = run_cfg, measure, chain_spectra, chain_norm
    SB.Chain = chain_factory
    DM._untied_patched = True
    return DM


def _g(x, d=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{d}g}"
    return str(x)


def eps_collapse(out, traces):
    """slow.py's test on late observables: does eps shift the curve by an absolute time (y_e(t) = y_0.1(t - D)) or rescale it
    (y_e(t) = y_0.1(t / k))? Window: from 15k steps after bpb_t8 first <= 4 to 400k. Observables (both models, from the
    dyn_measure traces): memory length l = -1 / ln f_letter (per-byte survival of a one-letter change, gauge-free; the tied
    report used the Lyapunov gap, not defined for a 16-position untied chain), space reset log(f_letter / f_space); and from the
    non-local lite eval (32 log-spaced checkpoints): gain_4, gain_w, name priming P_break_dbits."""
    import numpy as np
    nl = os.path.join(HERE, "data", "_dyn", "untied_nonlocal.json")
    NL = json.load(open(nl)) if os.path.exists(nl) else {}
    res = {}
    for fam, runs in (("tied", TIED), ("untied", UNTIED)):
        r0 = runs[0.1]
        if r0 not in traces:
            continue
        def series(run):
            t = traces[run]
            st = t["steps"]
            fl = t["step_factor"]["letter"]
            S = {"g_letter": (st, -np.log(np.clip(fl, 1e-6, None))), "reset_space": (st, t["reset_space"])}
            if run in NL:
                rows = NL[run]["rows"]
                sn = np.array([r_["step"] for r_ in rows], float)
                for k in ("gain_4", "gain_w", "P_break_dbits"):
                    S[k] = (sn, np.array([r_[k] for r_ in rows], float))
            return S
        S0 = series(r0)
        for e in (0.03, 0.01):
            r1 = runs[e]
            if r1 not in traces:
                continue
            S1 = series(r1)
            esc = out["runs"][r1]["step_bpb_le4"] or 0
            row = {}
            for k in S0:
                if k not in S1:
                    continue
                st0, y0 = S0[k]
                st1, y1 = S1[k]
                ok0 = np.isfinite(y0)
                f_ref = lambda tt: np.interp(np.log(tt), np.log(np.maximum(st0[ok0], 1)), y0[ok0])
                m = (st1 >= esc + 15000) & (st1 <= 400000) & np.isfinite(y1)
                if m.sum() < 5:
                    continue
                ts, ys = st1[m], y1[m]
                shifts = np.arange(-5000, 150001, 250)
                rs = [np.sqrt(np.mean((ys - f_ref(np.maximum(ts - D_, 1000))) ** 2)) for D_ in shifts]
                facs = np.exp(np.linspace(np.log(0.5), np.log(4), 300))
                rf = [np.sqrt(np.mean((ys - f_ref(ts / k_)) ** 2)) for k_ in facs]
                kpred = float(np.log(1 / e) / np.log(10))
                row[k] = dict(best_shift=float(shifts[int(np.argmin(rs))]), rms_shift=float(min(rs)), rms_none=float(rs[int(np.argmin(np.abs(shifts)))]),
                              best_factor=float(facs[int(np.argmin(rf))]), rms_factor=float(min(rf)),
                              rms_at_log1eps_factor=float(np.sqrt(np.mean((ys - f_ref(ts / kpred)) ** 2))),
                              range_y=float(np.nanmax(ys) - np.nanmin(ys)), n=int(m.sum()))
            res[f"{fam} {e} vs 0.1"] = row
    return res


def lr_pilots():
    """lr 0.005 vs lr 0.02 (eps 0.1), tied and untied, from result.json curves (val bpb at the last position, charge_rel per eval):
    first step with val bpb <= 4 and <= 3, and the max state-bond charge drift at those points and at the end."""
    import numpy as np
    out = {}
    for run in ("r3_u_chi64_eps0.1_lr0.005", "r3_u_tiedref_chi64_eps0.1_lr0.005", UNTIED[0.1], TIED[0.1]):
        fn = os.path.join(RESULTS, run, "result.json")
        if not os.path.exists(fn):
            continue
        r = json.load(open(fn))
        c = r["curve"]
        lr = r["cfg"]["lr"]
        unt = r["cfg"]["model"] == "mpslm_untied"
        nb = 17 if unt else 1
        def at(m):
            i = next((k for k, x in enumerate(c) if x["bpb"] <= m), None)
            if i is None:
                return None
            ch = c[i].get("charge_rel")
            return dict(step=c[i]["step"], gf=c[i]["step"] * lr, charge_bond_max=None if ch is None else float(max(ch[:nb])))
        ch_end = c[-1].get("charge_rel")
        gf_max = min(r["steps_done"], 120000) * lr  # compare at the pilot's GF horizon too
        out[run] = dict(lr=lr, untied=unt, at_bpb4=at(4.0), at_bpb3=at(3.0), at_bpb25=at(2.5),
                        end=dict(step=c[-1]["step"], bpb=c[-1]["bpb"], charge_bond_max=None if ch_end is None else float(max(ch_end[:nb]))))
    return out


def _dist(r_):
    return "{" + ", ".join("%s: %.2f" % (k, v["cost"]) for k, v in r_["copy_by_distance"].items()) + "}"


def make_notes(res):
    """Head-to-head notes, tied (r3_a2) vs untied (r3_u), numbers pulled from res."""
    import numpy as np
    from scipy.stats import spearmanr
    N = []
    R = res["runs"]
    N.append("SETUP. Untied MPS LM = the tied chain (mpslm: chi 64, d 32, 16-byte windows, every-position next-byte CE) with per-position "
             "A_t, B_t, emb_t (one h0); init = the tied small-balanced init replicated per position (same function at step 0), then "
             "moved to the per-bond min-norm point; plain SGD lr 0.02, batch 512, same steps and checkpoints as r3_a2_chi64_eps*_lr0.02; "
             "measured with dyn_measure.py's own code (sections tucker/loss/lag/reset/quote; output/input spectra and min-norm not run), "
             "per-bond charges. Untied Tucker legs are per position ('A_out@t'); rank rule = quanta.py edge1.5.")
    v = res.get("verify", {})
    for r, d in v.items():
        N.append(f"[init {r}] same function as the tied init: max |centred-logit difference| {_g(d.get('max_abs_diff_centred_logits_vs_tied'))} "
                 f"(rms {_g(d.get('rms_centred_logits'))}); per-bond |D(0)|/(|P|+|N|) max {_g(max(d['charge_abs_rel_step0_bonds']))}, "
                 f"input legs max {_g(max(d['charge_abs_rel_step0_legs']))}.")
    st = res.get("strata", {})
    if st:
        N.append("STRATUM TEST (cf. Finding 11): untied chi 8, every state bond rank 3 in its OWN random subspace (independent across "
                 "bonds), small-lr GD 6k steps: max over bonds/legs of s3/s0 = " +
                 ", ".join(f"{p}: {_g(st[p]['max_ratio_s3_s0'][0])} -> {_g(st[p]['max_ratio_s3_s0'][-1])}" for p in st) +
                 " (tracks the precision floor = invariant; the tied chain with independent in/out subspaces leaks to 0.06-0.19).")
    for e in ("0.1", "0.03", "0.01"):
        rt, ru = R.get(TIED[float(e)]), R.get(UNTIED[float(e)])
        if not (rt and ru):
            continue
        N.append(f"[eps {e}] final bpb_t8 tied {_g(rt['final_bpb_t8'])} vs untied {_g(ru['final_bpb_t8'])} (at {int(ru['final_step'])} steps); "
                 f"bpb_t8 <= 4 at step tied {_g(rt['step_bpb_le4'])} vs untied {_g(ru['step_bpb_le4'])}; charge drift there: tied state "
                 f"{_g(rt['charge_state_at_bpb4'])} / input {_g(rt['charge_input_at_bpb4'])} vs untied bonds max "
                 f"{_g(ru['charge_bond_max_at_bpb4'])}; at the end tied {_g(rt['charge_state_end'])} vs untied bond max "
                 f"{_g(ru['charge_bond_max_end'])} (median {_g(ru['charge_bond_median_end'])}), input legs max {_g(ru['charge_leg_max_end'])}.")
        fp = ru["first_increment_per_position_by_kind"]
        rho = spearmanr(np.arange(16), [x if x is not None else np.nan for x in fp["A_out"]], nan_policy="omit")[0]
        N.append(f"[eps {e}] first escape: tied {', '.join(f'{l}:{k}@{int(s_)}' for s_, l, k in rt['first_increments'][:4])}; untied "
                 f"first A_out increment by position 0..15 = {[None if x is None else int(x) for x in fp['A_out']]} (Spearman with "
                 f"position {_g(rho, 2)}), first A_in = {[None if x is None else int(x) for x in fp['A_in']]}; B by position "
                 f"{[None if x is None else int(x) for x in fp['B']]}.")
        N.append(f"[eps {e}] cascade: increments tied {rt['n_increments_edge1.5']} (5 legs) vs untied {ru['n_increments_edge1.5']} (80 legs; "
                 f"per position {ru['n_increments_by_position']}); max SVs in transit (1.25-1.5 e0, all legs) tied {rt['in_transit_total_max']} "
                 f"@{int(rt['in_transit_total_max_step'])} vs untied {ru['in_transit_total_max']} @{int(ru['in_transit_total_max_step'])}; "
                 f"leading separable increments per leg tied {rt['transit']['n_leading_separable']} vs untied (A_out) "
                 f"{[ru['transit']['n_leading_separable'].get(f'A_out@{t_}') for t_ in range(16)]}; final edge1.5 ranks untied A_out "
                 f"{ru['final_rank_by_kind']['A_out']}, B {ru['final_rank_by_kind']['B']} vs tied {rt.get('final_rank_by_leg')}.")
        segt, segu = rt["segments"][:5], ru["segments"][:6]
        sm = res["segment_match"].get(UNTIED[float(e)], {})
        N.append(f"[eps {e}] quanta (byte-signature segments): tied " + "; ".join(f"{int(x['step_lo'])}-{int(x['step_hi'])} {x['label'].split(' {')[0]} ({100 * x['frac_bpb']:.0f}%)" for x in segt) +
                 " || untied " + "; ".join(f"{int(x['step_lo'])}-{int(x['step_hi'])} {x['label'].split(' {')[0]} ({100 * x['frac_bpb']:.0f}%)" for x in segu) +
                 (" || untied->tied(eps0.1) best-match cos: " + ", ".join(f"u{m['seg']}->t{m['best_tied_segment']} {m['cos']:.2f}" for m in sm.get("match", [])[:6]) +
                  f"; byte-t50 Spearman vs tied {_g(sm.get('byte_t50_spearman_vs_tied'), 2)}, median t50 ratio {_g(sm.get('byte_t50_median_ratio_vs_tied'))}" if sm else ""))
        bt, bu = rt["byte_summary"], ru["byte_summary"]
        N.append(f"[eps {e}] per-byte learning: median log10 width tied {_g(bt['median_log10_width'])} vs untied {_g(bu['median_log10_width'])}; "
                 f"median harm ratio {_g(bt['median_harm_ratio'])} vs {_g(bu['median_harm_ratio'])}; bytes worse-before-better "
                 f"{_g(bt['frac_bytes_worse_first'])} vs {_g(bu['frac_bytes_worse_first'])}; Spearman t50 vs log freq "
                 f"{_g(bt['spearman_t50_vs_logfreq'], 2)} vs {_g(bu['spearman_t50_vs_logfreq'], 2)}.")
        ft, fu = rt["features"], ru["features"]
        N.append(f"[eps {e}] late regime: space reset t10/t50/t90 tied {_g(ft['reset_space']['t10'])}/{_g(ft['reset_space']['t50'])}/"
                 f"{_g(ft['reset_space']['t90'])} final {_g(ft['reset_space']['final'])} (min {_g(ft['reset_space']['min'])} @"
                 f"{_g(ft['reset_space']['min_step'])}, zero cross {_g(ft['reset_space']['zero_cross'])}) vs untied "
                 f"{_g(fu['reset_space']['t10'])}/{_g(fu['reset_space']['t50'])}/{_g(fu['reset_space']['t90'])} final {_g(fu['reset_space']['final'])} "
                 f"(min {_g(fu['reset_space']['min'])} @{_g(fu['reset_space']['min_step'])}, zero cross {_g(fu['reset_space']['zero_cross'])}); "
                 f"lag-1 memory peak {_g(ft['lag1']['peak'])}@{_g(ft['lag1']['peak_step'])} -> final {_g(ft['lag1']['final'])} vs "
                 f"{_g(fu['lag1']['peak'])}@{_g(fu['lag1']['peak_step'])} -> {_g(fu['lag1']['final'])}; quote probe max/final "
                 f"{_g(ft['quote_bacc']['final'])} vs {_g(fu['quote_bacc']['final'])}; per-step contraction (dyn_measure step factor, l2) final "
                 f"letter/space/newline tied {[_g(rt['step_factor_final'][c]) for c in ('letter', 'space', 'newline')]} vs untied "
                 f"{[_g(ru['step_factor_final'][c]) for c in ('letter', 'space', 'newline')]}.")
    for k, d in res.get("cross_eps", {}).items():
        N.append(f"[cross-eps {k}] matched increments (abs rule) {d['n_common']}, Kendall tau {_g(d.get('kendall_tau'), 2)}, median time ratio "
                 f"{_g(d.get('median_ratio'))} (first 20: {_g(d.get('median_ratio_first20'))}; log(1/eps) predicts {_g(d['pred_ratio_log'])}); "
                 f"ratio of steps to bpb_t8 <= 4: {_g(d.get('ratio_step_bpb_le4'))}" + (f"; per-position first A_out increment (abs rule) ref "
                 f"{[None if x is None else int(x) for x in d['first_A_out_by_position']['ref']]} vs {[None if x is None else int(x) for x in d['first_A_out_by_position']['run']]}, "
                 f"median ratio {_g(d.get('first_A_out_ratio_median'))}" if "first_A_out_by_position" in d else "") + ".")
    I = res.get("interp", {})
    rt, ru = I.get(TIED[0.1]), I.get(UNTIED[0.1])
    if rt and ru:
        sfc = lambda r_, c: r_["step_factor_by_class"][c]["factor_l2"]
        N.append(f"[interp eps 0.1, final models] space reset log(f_letter/f_space) tied {_g(rt['reset_space'])} vs untied {_g(ru['reset_space'])}; "
                 f"newline {_g(rt['reset_newline'])} vs {_g(ru['reset_newline'])}; per-byte survival factor letter/space/sentence/newline "
                 f"tied {[_g(sfc(rt, c)) for c in ('letter', 'space', 'sentence', 'newline')]} vs untied {[_g(sfc(ru, c)) for c in ('letter', 'space', 'sentence', 'newline')]}; "
                 f"memory length 1/-ln f_letter: {_g(-1 / np.log(sfc(rt, 'letter')))} vs {_g(-1 / np.log(sfc(ru, 'letter')))} bytes.")
        N.append(f"[interp] bits by position 0..15 tied {[round(x, 2) for x in rt['bits_by_position']]} vs untied {[round(x, 2) for x in ru['bits_by_position']]}; "
                 f"per-position byte->next-byte logit map (context-averaged, gauge-free) correlation with position 15: tied "
                 f"{[round(x, 2) for x in rt['bigram_map_corr_to_last']]} vs untied {[round(x, 2) for x in ru['bigram_map_corr_to_last']]}; adjacent positions: "
                 f"tied median {_g(float(np.median(rt['bigram_map_corr_adjacent'])), 2)} vs untied {_g(float(np.median(ru['bigram_map_corr_adjacent'])), 2)}; "
                 f"readout top-8 byte subspace overlap between adjacent positions (untied) {[round(x, 2) for x in ru.get('readout_top8_subspace_overlap_adjacent', [])]}; "
                 f"readout effective rank by position (untied) {[round(r_['eff_rank'], 1) for r_ in ru['readout']]} vs tied {round(rt['readout'][0]['eff_rank'], 1)}.")
        qt, qu = rt["quotes"], ru["quotes"]
        N.append(f"[interp] quotes: deleting the opening quote costs {_g(qt['Q_del_dbits'])} vs {_g(qu['Q_del_dbits'])} bits (KL at distance 4-7: "
                 f"{_g(qt['Q_del_kl_d4_7'])} vs {_g(qu['Q_del_kl_d4_7'])}; 8-15: {_g(qt['Q_del_kl_d8_15'])} vs {_g(qu['Q_del_kl_d8_15'])}); p(closing quote) inside "
                 f"vs control {_g(qt['p_close_quote_inside'])}/{_g(qt['p_close_quote_control'])} vs {_g(qu['p_close_quote_inside'])}/{_g(qu['p_close_quote_control'])}.")
        ct, cu = rt["copy"], ru["copy"]
        N.append(f"[interp] name copying (copymech sets): breaking the earlier capital costs {_g(ct['cost'])} vs {_g(cu['cost'])} bits, copy-byte "
                 f"log2p drop {_g(ct['dlogp_c'])} vs {_g(cu['dlogp_c'])}; by distance (cost) tied {_dist(rt)} vs untied "
                 f"{_dist(ru)}; name swap (Tim->Tom): dlogp old/new name byte "
                 f"{_g(rt['name_swap']['dlogp_c1'])}/{_g(rt['name_swap']['dlogp_c2'])} vs {_g(ru['name_swap']['dlogp_c1'])}/{_g(ru['name_swap']['dlogp_c2'])}, "
                 f"preference for the old continuation {_g(rt['name_swap']['pref_c1_orig'])}->{_g(rt['name_swap']['pref_c1_swapped'])} vs "
                 f"{_g(ru['name_swap']['pref_c1_orig'])}->{_g(ru['name_swap']['pref_c1_swapped'])}; crossed edit (arbitrary 2nd letter b): dlogp b "
                 f"{_g(rt['binding']['dlogp_b_arbitrary'])} vs {_g(ru['binding']['dlogp_b_arbitrary'])} (no binding in either); familiar pool names vs other words "
                 f"{_g(rt['binding']['orig_dlogp_c_pool_names'])}/{_g(rt['binding']['orig_dlogp_c_other_words'])} vs "
                 f"{_g(ru['binding']['orig_dlogp_c_pool_names'])}/{_g(ru['binding']['orig_dlogp_c_other_words'])}.")
        N.append("[interp] A_out direction cards (top-3 out-state Tucker directions at position t, score = state . u, eta^2 with the current byte): "
                 "tied (same core at every t) " + "; ".join(f"t{t}: " + ", ".join(f"{c['high']}|{c['low']} ({c['eta2_current_byte']:.2f})" for c in rt['A_out_cards'][t]) for t in (1, 8, 15)) +
                 " || untied " + "; ".join(f"t{t}: " + ", ".join(f"{c['high']}|{c['low']} ({c['eta2_current_byte']:.2f})" for c in ru['A_out_cards'][t]) for t in (0, 1, 8, 15)) +
                 ". Readout top direction by position (untied): " + "; ".join(f"t{r_['pos']}: {r_['dirs'][0]['up']}|{r_['dirs'][0]['down']}" for r_ in ru['readout'][::3]) +
                 f" vs tied {rt['readout'][0]['dirs'][0]['up']}|{rt['readout'][0]['dirs'][0]['down']}.")
    rm = I.get(TIED[0.1] + ":58300")
    if rm and ru:
        sfc = lambda r_, c: r_["step_factor_by_class"][c]["factor_l2"]
        N.append(f"[interp, MATCHED LOSS] tied eps 0.1 at step 58300 (bpb_t8 1.368, mean bits at positions 4-15 "
                 f"{np.mean(rm['bits_by_position'][4:]):.3f}) vs untied final (1.373 / {np.mean(ru['bits_by_position'][4:]):.3f}): space reset "
                 f"{_g(rm['reset_space'])} vs {_g(ru['reset_space'])}, newline {_g(rm['reset_newline'])} vs {_g(ru['reset_newline'])}; f_letter "
                 f"{_g(sfc(rm, 'letter'))} vs {_g(sfc(ru, 'letter'))}; name priming cost {_g(rm['copy']['cost'])} vs {_g(ru['copy']['cost'])}, copy-byte drop "
                 f"{_g(rm['copy']['dlogp_c'])} vs {_g(ru['copy']['dlogp_c'])}; name swap dlogp old/new {_g(rm['name_swap']['dlogp_c1'])}/"
                 f"{_g(rm['name_swap']['dlogp_c2'])} vs {_g(ru['name_swap']['dlogp_c1'])}/{_g(ru['name_swap']['dlogp_c2'])}; crossed-edit dlogp b "
                 f"{_g(rm['binding']['dlogp_b_arbitrary'])} vs {_g(ru['binding']['dlogp_b_arbitrary'])}; quote deletion KL d4-7 {_g(rm['quotes']['Q_del_kl_d4_7'])} vs "
                 f"{_g(ru['quotes']['Q_del_kl_d4_7'])}; per-position map corr with position 15 (min over t) {_g(min(rm['bigram_map_corr_to_last']), 2)} vs "
                 f"{_g(min(ru['bigram_map_corr_to_last']), 2)}. => at matched loss the late features (reset, priming, non-local gain) are the same: "
                 f"'not yet', not 'absent'; positional specialisation and the absent anti-copy suppression remain.")
    for r, d in res.get("lr_pilots", {}).items():
        N.append(f"[lr check {r}] lr {d['lr']}: val(last-position) bpb <= 4 at step {_g((d['at_bpb4'] or {}).get('step'))} (GF "
                 f"{_g((d['at_bpb4'] or {}).get('gf'))}), charge drift max over state bonds there {_g((d['at_bpb4'] or {}).get('charge_bond_max'))}; "
                 f"at bpb <= 3: {_g((d['at_bpb3'] or {}).get('charge_bond_max'))}; at bpb <= 2.5: {_g((d['at_bpb25'] or {}).get('charge_bond_max'))}; "
                 f"end (step {d['end']['step']}, bpb {_g(d['end']['bpb'])}): {_g(d['end']['charge_bond_max'])}.")
    N.append("SHARPNESS (power iteration, top Hessian eigenvalue of the every-position CE on 2048 train windows): lr x lambda_max = "
             "3.18 / 1.96 / 2.06 for the untied eps 0.1 run at steps 7k / 8k / 20k (escape at ~7k) and 3.17 / 2.78 for the tied run at "
             "8.5k / 9.25k: BOTH sit at or above the edge of stability (2) through the first escape at lr 0.02.")
    for fam, d in res.get("escape_clock", {}).items():
        N.append(f"[escape clock {fam}] t = a + b ln(1/eps) over eps 0.1/0.03/0.01: " + "; ".join(
            f"{k}: steps {[int(v) for v in o['steps']]}, a {o['intercept']:.0f}, b {o['slope_per_nat']:.0f}/nat, R2 {o['R2']:.3f}" for k, o in d.items()))
    for k, d in res.get("eps_collapse", {}).items():
        N.append(f"[late eps collapse {k}] (rms of y_eps(t) - y_0.1(t - D) at the best shift D | rms of y_eps(t) - y_0.1(t / k) at the best "
                 f"factor k | at k = log(1/eps) ratio | no shift): " + "; ".join(
                     f"{o}: shift {v['rms_shift']:.3g} (D={v['best_shift']:.0f}) | rescale {v['rms_factor']:.3g} (k={v['best_factor']:.2f}) | log-k "
                     f"{v['rms_at_log1eps_factor']:.3g} | none {v['rms_none']:.3g} [range {v['range_y']:.3g}]" for o, v in d.items()))
    for k, d in res.get("quanta_timing", {}).items():
        N.append(f"[quanta timing {k}] segments (matched to eps 0.1 by byte profile; end-step ratio): " +
                 "; ".join(f"{x['label']} ->ref{x['match']} cos {x['cos']:.2f} x{x['hi_ratio']:.2f}" for x in d["segments"]) +
                 (f"; switch-on components mid-step ratios {[round(x, 2) for x in d['unsup']['ratios']]}, first-drop ratio {_g(d['unsup']['first_drop_ratio'])}" if d.get("unsup") else "") +
                 f" (log(1/eps) predicts x{_g(d['pred_log'])}).")
    for r, d in res.get("unsup", {}).items():
        ex = d["sigmoid_fit"]["explained"]
        N.append(f"[function side {r}] logistic switch-on fit explains {', '.join(_g(x, 2) for x in ex[:6])} with K=1..6 components; "
                 f"components (mid step, width dex, reading): " + "; ".join(f"{int(c['mid'])} {c['width_dex']:.2f} {c['desc'][:70]}" for c in d["components"][:6]))
    for r, d in res.get("nonlocal", {}).items():
        rows = d["rows"]
        if rows:
            a, b = rows[0], rows[-1]
            N.append(f"[non-local {r}] last ckpt {b['step']}: bits {_g(b['bits'])}, gain from context older than 4 bytes {_g(b['gain_4'])}, "
                     f"older than 8 {_g(b['gain_8'])}, older than the current word {_g(b['gain_w'])}; name priming (break the earlier capital) "
                     f"dbits {_g(b['P_break_dbits'])}, copy-byte log2p drop {_g(b['P_break_dlogp_copy'])}; trajectory gain_4 " +
                     " ".join(f"{x['step']}:{x['gain_4']:.2f}" for x in rows[::max(1, len(rows) // 8)]))
    return N


# ============================================================================================ commands
def verify(run, tied=None):
    import numpy as np
    import train as T
    import models as M
    import jax
    import jax.numpy as jnp
    z = np.load(os.path.join(RESULTS, run, "ckpt_0.npz"))
    L = [np.asarray(z[str(i)], np.float64) for i in range(len(z.files))]
    p = dict(zip(("A", "B", "emb", "h0"), L))
    Q = T.chain_untied_charges(p, True)
    Tn = p["A"].shape[0]
    rel = [float(np.linalg.norm(D) / (np.linalg.norm(a) + np.linalg.norm(b))) for D, a, b in Q]
    out = dict(run=run, charge_abs_rel_step0_bonds=rel[:Tn + 1], charge_abs_rel_step0_legs=rel[Tn + 1:])
    if tied:
        zt = np.load(os.path.join(RESULTS, tied, "ckpt_0.npz"))
        pt = dict(zip(("A", "B", "emb", "h0"), [np.asarray(zt[str(i)], np.float64) for i in range(len(zt.files))]))
        import data as D
        arrs, _ = D.load_text()
        pos = D.text_eval_positions(arrs["val"], 16, 2000, seed=1)
        X, _ = D.text_windows(arrs["val"], pos, 16)
        X = jnp.asarray(X.astype(np.int32))
        jax.config.update("jax_enable_x64", True)
        fu = np.asarray(M.mpslm_untied_apply(jax.tree_util.tree_map(jnp.asarray, p), X))
        ft = np.asarray(M.mpslm_apply(jax.tree_util.tree_map(jnp.asarray, pt), X))
        cu, ct = fu - fu.mean(-1, keepdims=True), ft - ft.mean(-1, keepdims=True)
        out["tied_ref"] = tied
        out["max_abs_diff_centred_logits_vs_tied"] = float(np.abs(cu - ct).max())
        out["rms_centred_logits"] = float(np.sqrt(np.mean(ct ** 2)))
    return out


def strata():
    """Rank-3 aligned init on every state bond; s_3 / s_0 of every A[t] out- and in-leg spectrum over checkpoints (f32 vs f64:
    exact invariance tracks the precision floor, a first-order leak does not)."""
    import numpy as np
    res = {}
    for prec in ("f32", "f64"):
        run = f"r3_u_strata_{prec}"
        d = os.path.join(RESULTS, run)
        if not os.path.isdir(d):
            continue
        steps = sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_"))
        leak = []
        for st in steps:
            z = np.load(os.path.join(d, f"ckpt_{st}.npz"))
            A = np.asarray(z["0"], np.float64)
            r = []
            for t in range(A.shape[0]):
                for m in (0, 2):
                    s = np.linalg.svd(np.moveaxis(A[t], m, 0).reshape(A.shape[1], -1), compute_uv=False)
                    r.append(s[3] / s[0])
            leak.append(max(r))
        rj = os.path.join(d, "result.json")
        bpb = json.load(open(rj))["curve"][-1]["bpb"] if os.path.exists(rj) else None
        res[prec] = dict(steps=steps, max_ratio_s3_s0=leak, final_bpb=bpb)
    return res


def measure(run, workers=8, every=1):
    import subprocess
    if "--shard" in sys.argv:
        r, W = map(int, sys.argv[sys.argv.index("--shard") + 1].split("/"))
        DM = patch()
        steps = DM.ckpt_list(run)[::every]
        mine = steps[r::W]
        orig = DM.ckpt_list
        DM.ckpt_list = lambda name: mine if name == run else orig(name)
        DM.measure_run(run, sections=SECTIONS_U)
        return
    env = {**os.environ, **CPU_ENV}
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "measure", run, "--every", str(every),
                               "--shard", f"{r}/{workers}"], env=env) for r in range(workers)]
    for pr in procs:
        pr.wait()
    # assemble (single process, every checkpoint)
    DM = patch()
    cfg = DM.run_cfg(run)
    steps = DM.ckpt_list(run)[::every]
    DM.assemble(run, cfg, steps)


# ============================================================================================ analysis
TIED = {0.1: "r3_a2_chi64_eps0.1_lr0.02", 0.03: "r3_a2_chi64_eps0.03_lr0.02", 0.01: "r3_a2_chi64_eps0.01_lr0.02"}
UNTIED = {0.1: "r3_u_chi64_eps0.1_lr0.02", 0.03: "r3_u_chi64_eps0.03_lr0.02", 0.01: "r3_u_chi64_eps0.01_lr0.02"}
UNTIED_S1 = "r3_u_chi64_eps0.1_lr0.02_s1"
KINDS = ("A_in", "A_leg", "A_out", "emb_c", "B")


def u_legs(n=16):
    return tuple(f"{k}@{t}" for t in range(n) for k in KINDS)


def qload(run):
    """quanta.load for either model (untied: legs '<kind>@t'; missing 'out1' replaced by a dummy)."""
    import numpy as np
    import quanta as Q
    d = json.load(open(os.path.join(Q.DYN, f"{run}.json")))
    if "out1" not in d:
        d["out1"] = [[1.0]] * len(d["steps"])
        json_fn = None
    t = dict(run=run, d=d, steps=np.asarray(d["steps"], float), eps=d["cfg"]["init_scale"])
    legs = [l for l in d["spec"]["sv"] if l not in ("A_in", "h0") or "@" in l] if any("@" in l for l in d["spec"]["sv"]) else list(Q.LEGS)
    legs = [l for l in legs if l != "h0" and not (l == "A_in" and any("@" in x for x in d["spec"]["sv"]))]
    t["legs"] = legs
    t["spec"] = {l: np.array([np.asarray(s, float) for s in d["spec"]["sv"][l]]) for l in legs}
    t["bpb"] = np.asarray(d["bpb_t8"], float)
    bb = d["byte_bits"]
    keep = [i for i in range(len(bb[0])) if all(o is not None and o[i] is not None for o in bb)]
    t["bytes"] = keep
    t["byte_bits"] = np.array([[o[i] for i in keep] for o in bb], float)
    t["byte_n"] = np.asarray(d["byte_n"])[keep]
    t["lag"] = np.array(d["lag_info"], float)
    for k in ("reset_space", "reset_newline", "quote_bacc", "quote_info"):
        t[k] = np.array([np.nan if v is None else v for v in d[k]], float)
    t["out1"] = np.array(d["out1"], float)
    t["charge"] = np.array(d["charge_rel"], float)
    t["step_factor"] = {c: np.array([np.nan if v is None else v for v in d["step_factor"][c]], float) for c in d["step_factor"]}
    return t


def with_legs(legs):
    import quanta as Q
    Q.LEGS = tuple(legs)
    for l in legs:
        if l not in Q.SHORT:
            k, _, p = l.partition("@")
            Q.SHORT[l] = {"A_in": "I", "A_leg": "L", "A_out": "O", "emb_c": "E", "B": "B"}[k] + (p if p else "")
    return Q


def increments(t, rule="edge1.5", abs_thr=None):
    Q = with_legs(t["legs"])
    return Q.increments(t, "spec", rule, abs_thr)


def seg_profiles(t, segs):
    """byte name -> fraction, per segment."""
    import numpy as np
    import quanta as Q
    ok = Q.big_bytes(t)
    return [{Q.NAMES[t["bytes"][j]]: float(s["frac"][j]) for j in np.where(ok)[0]} for s in segs]


def pcos(fa, fb):
    import numpy as np
    com = sorted(set(fa) & set(fb))
    a = np.array([fa[c] for c in com]); b = np.array([fb[c] for c in com])
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run_summary(run, abs_thr=None):
    import numpy as np
    from scipy.stats import spearmanr
    t = qload(run)
    Q = with_legs(t["legs"])
    st = t["steps"]
    untied = any("@" in l for l in t["legs"])
    i4 = int(np.argmax(t["bpb"] <= 4.0)) if (t["bpb"] <= 4.0).any() else None
    R = dict(run=run, eps=t["eps"], untied=untied, n_ckpt=len(st), final_step=float(st[-1]), final_bpb_t8=float(t["bpb"][-1]),
             step_bpb_le4=None if i4 is None else float(st[i4]))
    ch = t["charge"]
    if untied:
        nb = (ch.shape[1] + 1) // 2  # T + 1 bonds, then T legs
        R["charge_bonds_at_bpb4"] = None if i4 is None else ch[i4, :nb].tolist()
        R["charge_legs_at_bpb4"] = None if i4 is None else ch[i4, nb:].tolist()
        R["charge_bond_max_at_bpb4"] = None if i4 is None else float(ch[i4, :nb].max())
        R["charge_bond_max_end"] = float(ch[-1, :nb].max())
        R["charge_bond_median_end"] = float(np.median(ch[-1, :nb]))
        R["charge_leg_max_end"] = float(ch[-1, nb:].max())
    else:
        R["charge_state_at_bpb4"], R["charge_input_at_bpb4"] = (None, None) if i4 is None else ch[i4].tolist()
        R["charge_state_end"], R["charge_input_end"] = ch[-1].tolist()
    ev = increments(t, "edge1.5")
    R["n_increments_edge1.5"] = len(ev)
    R["first_increments"] = [[e["step"], e["leg"], e["k"]] for e in ev[:30]]
    fi = {}
    for e in ev:
        fi.setdefault(e["leg"], e["step"])
    R["first_increment_per_leg"] = fi
    if untied:
        Tn = 16
        R["first_increment_per_position"] = {t_: min([fi[l] for l in fi if l.endswith(f"@{t_}")], default=None) for t_ in range(Tn)}
        R["first_increment_per_position_by_kind"] = {k: [fi.get(f"{k}@{t_}") for t_ in range(Tn)] for k in KINDS}
        R["final_rank_by_kind"] = {k: [max([e["k"] for e in ev if e["leg"] == f"{k}@{t_}"], default=0) for t_ in range(Tn)] for k in KINDS}
        R["n_increments_by_position"] = [sum(1 for e in ev if e["leg"].endswith(f"@{t_}")) for t_ in range(Tn)]
    else:
        R["final_rank_by_leg"] = {l: max([e["k"] for e in ev if e["leg"] == l], default=0) for l in t["legs"]}
    tr = Q.transit(t)
    R["transit"] = dict(n_leading_separable={l: v["n_leading_separable"] for l, v in tr.items() if v["n"]},
                        in_transit_max={l: v["in_transit_max"] for l, v in tr.items() if v["n"]},
                        median_overlap_factor={l: v["overlap_factor"] for l, v in tr.items() if v["overlap_factor"] is not None})
    # total SVs in transit (1.25 e0 .. 1.5 e0) summed over legs, max over checkpoints
    tot = sum((Q.counts(t["spec"][l], "edge1.25") - Q.counts(t["spec"][l], "edge1.5")) for l in t["legs"])
    R["in_transit_total_max"] = int(np.max(tot))
    R["in_transit_total_max_step"] = float(st[int(np.argmax(tot))])
    cl = Q.window_clusters(t, ev)
    segs = Q.segment(t, cl)
    R["segments"] = [dict(step_lo=s_["step_lo"], step_hi=s_["step_hi"], label=s_["label"], frac_bpb=s_["frac_bpb"], n_incr=s_["n_incr"])
                     for s_ in segs]
    loc = Q.byte_localisation(t, cl, segs)
    R["bytes_t50"] = {r["byte"]: r["t50"] for r in loc}
    R["byte_summary"] = dict(median_log10_width=float(np.median([r["log10_width"] for r in loc if r["log10_width"] is not None])),
                             median_harm_ratio=float(np.median([r["harm_ratio"] for r in loc])),
                             frac_bytes_worse_first=float(np.mean([r["peak"] > r["bits0"] + 0.05 for r in loc])),
                             spearman_t50_vs_logfreq=float(spearmanr([r["t50"] for r in loc], np.log([r["freq"] for r in loc]))[0]))
    feat, _, _ = Q.features(t, ev)
    R["features"] = {k: {q: v.get(q) for q in ("t10", "t50", "t90", "final", "min", "min_step", "zero_cross", "peak", "peak_step",
                                                "post_escape_min", "late_peak", "rebuild_t50", "decline_t50")}
                     for k, v in feat.items()}
    sf = t["step_factor"]
    R["step_factor_final"] = {c: float(v[-1]) for c, v in sf.items()}
    R["memory_rate_letter"] = dict(start=float(-np.log(sf["letter"][1])), final=float(-np.log(sf["letter"][-1])))
    return R, t, ev, segs


def cross(ref, other, tref, toth):
    """Matched increments (abs rule, thresholds of the reference run) and timing across eps (cf. quanta.cross_eps)."""
    import numpy as np
    from scipy.stats import kendalltau
    Q = with_legs(tref["legs"])
    thr = {l: 1.5 * Q.edge0(tref["spec"][l][0]) for l in tref["legs"]}
    ea, eb = increments(tref, "abs", thr), increments(toth, "abs", thr)
    ma, mb = {(e["leg"], e["k"]): e["step"] for e in ea}, {(e["leg"], e["k"]): e["step"] for e in eb}
    com = sorted([k for k in set(ma) & set(mb) if ma[k] > 0 and mb[k] > 0], key=lambda k: ma[k])  # (step-0 'increments' excluded)
    out = dict(n_common=len(com), pred_ratio_log=float(np.log(1 / other["eps"]) / np.log(1 / ref["eps"])))
    if len(com) >= 3:
        a = np.array([ma[k] for k in com]); b = np.array([mb[k] for k in com])
        r = b / np.maximum(a, 1)
        out.update(kendall_tau=float(kendalltau(a, b)[0]), median_ratio=float(np.median(r)),
                   median_ratio_first20=float(np.median(r[:20])), first5=[[f"{k[0]}:{k[1]}", float(x), float(y)] for k, x, y in zip(com[:5], a, b)])
    if any("@" in l for l in tref["legs"]):  # untied: first abs-rule A_out increment per position, ratio across eps
        fa = {l: min([ma[k] for k in com if k[0] == l], default=None) for l in tref["legs"] if l.startswith("A_out@")}
        fb = {l: min([mb[k] for k in com if k[0] == l], default=None) for l in tref["legs"] if l.startswith("A_out@")}
        out["first_A_out_by_position"] = dict(ref=[fa.get(f"A_out@{t}") for t in range(16)], run=[fb.get(f"A_out@{t}") for t in range(16)])
        rr = [fb[l] / fa[l] for l in fa if fa[l] and fb.get(l)]
        out["first_A_out_ratio_median"] = float(np.median(rr)) if rr else None
    for key in ("step_bpb_le4",):
        if ref[key] and other[key]:
            out[f"ratio_{key}"] = other[key] / ref[key]
    return out


def analyse():
    import numpy as np
    from scipy.stats import spearmanr
    out = {"_notes": [], "runs": {}, "cross_eps": {}, "segment_match": {}}
    traces, segs_all = {}, {}
    for fam, runs in (("tied", TIED), ("untied", {**UNTIED, "0.1s1": UNTIED_S1})):
        for e, run in runs.items():
            if not os.path.exists(os.path.join(HERE, "data", "dyn", f"{run}.json")):
                continue
            R, t, ev, segs = run_summary(run)
            out["runs"][run] = R
            traces[run], segs_all[run] = t, seg_profiles(t, segs)
            log(f"summarised {run}")
    for fam, runs in (("tied", TIED), ("untied", UNTIED)):
        r0 = runs[0.1]
        if r0 not in traces:
            continue
        for e in (0.03, 0.01):
            if runs[e] in traces:
                out["cross_eps"][f"{fam} {e} vs 0.1"] = cross(out["runs"][r0], out["runs"][runs[e]], traces[r0], traces[runs[e]])
    # quanta timing across eps (same family): each early segment of the small-eps run matched to the eps 0.1 run's segments by
    # byte-profile cosine; ratio of their start / end steps; unsup switch-on component mid-steps (first 3) ratios
    fu = os.path.join(HERE, "data", "_dyn", "unsup", "untied_fn.json")
    UF = json.load(open(fu)) if os.path.exists(fu) else {}
    out["quanta_timing"] = {}
    for fam, runs in (("tied", TIED), ("untied", UNTIED)):
        r0 = runs[0.1]
        if r0 not in segs_all:
            continue
        for e in (0.03, 0.01):
            r1 = runs[e]
            if r1 not in segs_all:
                continue
            rows = []
            for i, p in enumerate(segs_all[r1][:6]):
                sims = [pcos(p, q) for q in segs_all[r0][:8]]
                j = int(np.argmax(sims))
                a, b = out["runs"][r0]["segments"][j], out["runs"][r1]["segments"][i]
                rows.append(dict(seg=i, label=b["label"].split(" {")[0], match=j, cos=sims[j], lo_ratio=(b["step_lo"] / a["step_lo"]) if a["step_lo"] else None,
                                 hi_ratio=b["step_hi"] / a["step_hi"]))
            uq = None
            if r0 in UF and r1 in UF:
                m0 = [c["mid"] for c in UF[r0]["components"]][:3]
                m1 = [c["mid"] for c in UF[r1]["components"]][:3]
                uq = dict(mid_ref=m0, mid=m1, ratios=[b / a for a, b in zip(m0, m1)],
                          first_drop_ratio=UF[r1]["first_drop_step"] / UF[r0]["first_drop_step"])
            out["quanta_timing"][f"{fam} {e} vs 0.1"] = dict(segments=rows, unsup=uq,
                                                             pred_log=float(np.log(1 / e) / np.log(10)))
    out["eps_collapse"] = eps_collapse(out, traces)
    # escape clock: t = a + b ln(1/eps) fitted on the three eps (steps to bpb_t8 <= 4; and the first A_out increment of
    # positions 0 / 8 / 15 for the untied model)
    clock = {}
    for fam, runs in (("tied", TIED), ("untied", UNTIED)):
        es = [e for e in (0.1, 0.03, 0.01) if runs[e] in out["runs"]]
        if len(es) < 3:
            continue
        x = np.log(1 / np.array(es))
        def fit(y):
            y = np.array(y, float)
            b, a = np.polyfit(x, y, 1)
            r2 = 1 - np.sum((a + b * x - y) ** 2) / np.sum((y - y.mean()) ** 2)
            return dict(steps=y.tolist(), intercept=float(a), slope_per_nat=float(b), R2=float(r2))
        clock[fam] = {"bpb4": fit([out["runs"][runs[e]]["step_bpb_le4"] for e in es])}
        if fam == "untied":
            for t_ in (0, 4, 8, 15):
                ys = [out["runs"][runs[e]]["first_increment_per_position_by_kind"]["A_out"][t_] for e in es]
                if all(v is not None for v in ys):
                    clock[fam][f"A_out@{t_}"] = fit(ys)
    out["escape_clock"] = clock
    # function side: untied segments matched to the tied eps=0.1 segments; byte order
    tref = TIED[0.1]
    for run in out["runs"]:
        if run == tref or tref not in segs_all:
            continue
        m = []
        for i, p in enumerate(segs_all[run][:12]):
            sims = [pcos(p, q) for q in segs_all[tref][:8]]
            j = int(np.argmax(sims))
            m.append(dict(seg=i, label=out["runs"][run]["segments"][i]["label"], step_lo=out["runs"][run]["segments"][i]["step_lo"],
                          frac_bpb=out["runs"][run]["segments"][i]["frac_bpb"], best_tied_segment=j,
                          best_tied_label=out["runs"][tref]["segments"][j]["label"], cos=sims[j], cos_to_tied_first4=sims[:4]))
        b0, b1 = out["runs"][tref]["bytes_t50"], out["runs"][run]["bytes_t50"]
        com = [b for b in b0 if b in b1 and b0[b] and b1[b]]
        out["segment_match"][run] = dict(match=m, byte_t50_spearman_vs_tied=float(spearmanr([b0[b] for b in com], [b1[b] for b in com])[0]),
                                         byte_t50_median_ratio_vs_tied=float(np.median([b1[b] / b0[b] for b in com])))
    return out


# ============================================================================================ unsup_quanta (function side), same contexts
def unsup_eval(run):
    """Write unsup_quanta's per-checkpoint cache (F, H, L, S on its 20k fixed contexts, last position) for an untied run."""
    import numpy as np
    import unsup_quanta as UQ
    d = os.path.join(UQ.CACHE, run)
    os.makedirs(d, exist_ok=True)
    steps = UQ.ckpt_steps(run)
    if os.path.exists(os.path.join(d, "done.json")) and json.load(open(os.path.join(d, "done.json")))["steps"] == steps:
        return
    X, Y, pos, vocab, unigram = UQ.contexts()
    T = len(steps)
    F = np.lib.format.open_memmap(os.path.join(d, "F.npy"), "w+", np.float32, (T, UQ.N_CTX, 73))
    H = np.lib.format.open_memmap(os.path.join(d, "H.npy"), "w+", np.float16, (T, UQ.N_CTX, 64))
    Lb, S = np.zeros((T, UQ.N_CTX), np.float32), np.zeros((T, UQ.N_CTX), np.float32)
    t0 = time.time()
    for i, st in enumerate(steps):
        z = np.load(os.path.join(RESULTS, run, f"ckpt_{st}.npz"))
        ch = UntiedChain(dict(zip(("A", "B", "emb", "h0"), [np.asarray(z[str(k)], np.float64) for k in range(4)])))
        h, s_, Z = ch.run(X, last_only=True)
        Zc = Z - Z.mean(1, keepdims=True)
        lp = Z - Z.max(1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
        F[i], H[i], S[i] = Zc.astype(np.float32), h.astype(np.float16), s_.astype(np.float32)
        Lb[i] = -lp[np.arange(len(Y)), Y] / np.log(2)
        if i % 50 == 0:
            log(run, i, st, f"bits {Lb[i].mean():.3f}", f"{time.time() - t0:.0f}s")
    F.flush(); H.flush()
    del F, H
    np.save(os.path.join(d, "L.npy"), Lb); np.save(os.path.join(d, "S.npy"), S)
    np.save(os.path.join(d, "ctx.npy"), np.stack([pos, Y]))
    json.dump(dict(steps=steps, n=UQ.N_CTX), open(os.path.join(d, "done.json"), "w"))


def unsup_fn(run, cx=None):
    """Function-native part of unsup_quanta.analyse_run (loss-curve clusters, windowed PCA, logistic switch-on fit + readout of
    each switch-on component); parameter-native cards are skipped (tied-specific). Same code for tied and untied runs."""
    import numpy as np
    import unsup_quanta as UQ
    cx = cx or UQ.Ctx()
    rd = UQ.RunData(run, cx)
    R = dict(run=run, eps=rd.eps, final_bits_last_pos=float(rd.L[-1].mean()), first_drop_step=float(rd.steps[rd.t_first()]))
    lc, _ = UQ.loss_curve_analysis(rd, cx)
    R["loss_curves"] = lc
    K = rd.gram("fisher")
    W = UQ.window_pcs(rd, K)
    R["windows_dominated_frac"] = float(np.mean([w["dom"] > 0.6 for w in W]))
    sf = UQ.sigmoid_fit(rd, K)
    R["sigmoid_fit"] = dict(explained=sf["explained"], pca_bound=sf["pca_bound"])
    Kuse = max(6, int(1 + np.argmax(sf["explained"] >= sf["explained"][-1] - 0.01)))
    Cs, ms, ss = UQ.sigmoid_components(rd, sf, Kuse)
    G = rd.materialise(Cs, "fisher")
    comps = []
    for j in range(len(G)):
        lo, hi = 10 ** (ms[j] - 2.2 * ss[j]), 10 ** (ms[j] + 2.2 * ss[j])
        rc, a, b = UQ.read_component(G[j], cx, rd, max(lo, rd.steps[1]), min(hi, rd.steps[-1]))
        comps.append(dict(id=f"S{j}", mid=float(10 ** ms[j]), width_dex=float(ss[j]), desc=rc["desc"], bytes_up=rc["bytes_up"],
                          bytes_down=rc["bytes_down"], rank1_frac=rc["rank1_frac"], dbits_span_all=rc["dbits_span_all"],
                          norm=rc["norm"], top=rc["top"][:4]))
    R["components"] = sorted(comps, key=lambda c: c["mid"])
    return R


# ============================================================================================ non-local use + name priming (lite)
def nonlocal_lite(runs, n_ck=32):
    """report3/nonlocal.py definitions on its prepared sets (_dyn/nonlocal/sets.npz), same for tied and untied: on ~n_ck
    log-spaced checkpoints, gain_v = bits(mixture over R=16 real windows sharing the last v bytes / the current word) - bits(model)
    for v in 4, 8, w; name priming P_break_dbits = bits(PY | earlier capital replaced) - bits(PY | original), and the drop of
    log2 p(copy byte). GPU (float32) -> report3/data/_dyn/untied_nonlocal.json"""
    import numpy as np
    import jax
    import jax.numpy as jnp
    import models as M
    S = dict(np.load(os.path.join(HERE, "data", "_dyn", "nonlocal", "sets.npz")))
    LN2 = np.log(2.0)
    fn = os.path.join(HERE, "data", "_dyn", "untied_nonlocal.json")
    out = json.load(open(fn)) if os.path.exists(fn) else {}
    ap_t = jax.jit(lambda p, X: jax.nn.log_softmax(M.mpslm_apply(p, X, all_positions=False), -1))
    ap_u = jax.jit(lambda p, X: jax.nn.log_softmax(M.mpslm_untied_apply(p, X, all_positions=False), -1))
    for run in runs:
        d = os.path.join(RESULTS, run)
        steps = sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))
        pick = sorted(set(np.unique(np.searchsorted(np.log10(np.maximum(steps, 1)), np.linspace(np.log10(2000), np.log10(steps[-1]), n_ck)).clip(0, len(steps) - 1)).tolist()) | {len(steps) - 1})
        rows = out.get(run, {}).get("rows", [])
        have = {r_["step"] for r_ in rows}
        for i in pick:
            st = steps[i]
            if st in have:
                continue
            z = np.load(os.path.join(d, f"ckpt_{st}.npz"))
            p = dict(zip(("A", "B", "emb", "h0"), [jnp.asarray(np.asarray(z[str(k)], np.float32)) for k in range(4)]))
            ap = ap_u if p["A"].ndim == 4 else ap_t
            lpf = lambda X: np.concatenate([np.asarray(ap(p, jnp.asarray(X[a:a + 16000]))) for a in range(0, len(X), 16000)])
            Y = S["Y"]
            ar = np.arange(len(Y))
            lp = lpf(S["X"])
            b0 = -lp[ar, Y] / LN2
            row = dict(step=st, bits=float(b0.mean()))
            for v in ("4", "8", "w"):
                W = S[f"W_{v}"].reshape(-1, 16)
                lw = lpf(W).reshape(len(Y), 16, -1)
                mix = np.log(np.exp(lw).mean(1))
                row[f"gain_{v}"] = float((-mix[ar, Y] / LN2 - b0).mean())
            p0, pb = lpf(S["PX"]), lpf(S["PXb"])
            py, pc = S["PY"], S["Pcopy"]
            ap_ = np.arange(len(py))
            row["P_break_dbits"] = float(((-pb[ap_, py] + p0[ap_, py]) / LN2).mean())
            row["P_break_dlogp_copy"] = float(((p0[ap_, pc] - pb[ap_, pc]) / LN2).mean())
            rows.append(row)
            rows.sort(key=lambda r_: r_["step"])
            out[run] = dict(rows=rows)
            json.dump(out, open(fn, "w"))
            log(run, st, {k: round(v, 3) for k, v in row.items() if k != "step"})
    return out


# ============================================================================================ interpretability suite (final models)
def _final_params(run):
    """run or 'run:step' (a specific checkpoint)."""
    import numpy as np
    if ":" in run:
        run, st = run.split(":")
        z = np.load(os.path.join(RESULTS, run, f"ckpt_{st}.npz"))
        return dict(zip(("A", "B", "emb", "h0"), [np.asarray(z[str(k)], np.float64) for k in range(4)]))
    d = os.path.join(RESULTS, run)
    fn = os.path.join(d, "params.npz") if os.path.exists(os.path.join(d, "params.npz")) else None
    if fn is None:
        st = max(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_"))
        fn = os.path.join(d, f"ckpt_{st}.npz")
    z = np.load(fn)
    return dict(zip(("A", "B", "emb", "h0"), [np.asarray(z[str(k)], np.float64) for k in range(4)]))


def model_F(p):
    """copymech.model_fns-style functions for either model (float32, jit): fwd (last-position log-probs), fwd_states (normalised
    states after every byte, log scales, final log-probs), step_from (continue from a state at position 16 - k)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    untied = np.asarray(p["A"]).ndim == 4
    P = {k: jnp.asarray(np.asarray(p[k], np.float64)) for k in ("A", "B", "emb", "h0")}  # (float64 iff jax x64 is on)
    if untied:
        L = jnp.concatenate([jnp.ones(P["emb"].shape[:2] + (1,)), P["emb"]], 2)
    else:
        L = jnp.concatenate([jnp.ones((P["emb"].shape[0], 1)), P["emb"]], 1)[None].repeat(16, 0)
    n = jnp.linalg.norm(L, axis=2)
    leafn, leaf_logn = L / n[..., None], jnp.log(n)
    A = P["A"] if untied else P["A"][None].repeat(16, 0)
    B = P["B"] if untied else P["B"][None].repeat(16, 0)

    def run_states(h, s, X, t0):
        ts = jnp.arange(t0, t0 + X.shape[1])

        def f(c, inp):
            h, s = c
            x, t = inp
            v = jnp.einsum("bi,bj,ijk->bk", h, leafn[t, x], A[t])
            vn = jnp.linalg.norm(v, axis=-1) + 1e-30
            h2, s2 = v / vn[:, None], s + jnp.log(vn) + leaf_logn[t, x]
            return (h2, s2), (h2, s2)

        (h, s), (Hs, Ss) = jax.lax.scan(f, (h, s), (X.T, ts))
        return h, s, Hs, Ss

    def logp(h, s, t):
        Z = (h @ B[t]) * jnp.exp(jnp.clip(s, -60.0, 60.0))[:, None]
        return Z - jax.scipy.special.logsumexp(Z, axis=1, keepdims=True)

    @jax.jit
    def fwd(X):
        h = jnp.broadcast_to(P["h0"], (X.shape[0], P["h0"].shape[0])); s = jnp.zeros(X.shape[0], P["A"].dtype)
        h, s, _, _ = run_states(h, s, X, 0)
        return logp(h, s, X.shape[1] - 1)

    @jax.jit
    def fwd_all(X):
        """log-probs after every position [N, T, V]."""
        h = jnp.broadcast_to(P["h0"], (X.shape[0], P["h0"].shape[0])); s = jnp.zeros(X.shape[0], P["A"].dtype)
        _, _, Hs, Ss = run_states(h, s, X, 0)
        Z = jnp.einsum("tbi,tiv->btv", Hs, B[:X.shape[1]]) * jnp.exp(jnp.clip(Ss.T, -60, 60))[..., None]
        return Z - jax.scipy.special.logsumexp(Z, axis=2, keepdims=True)

    @jax.jit
    def fwd_states(X):
        h = jnp.broadcast_to(P["h0"], (X.shape[0], P["h0"].shape[0])); s = jnp.zeros(X.shape[0], P["A"].dtype)
        h, s, Hs, Ss = run_states(h, s, X, 0)
        return jnp.swapaxes(Hs, 0, 1), Ss.T, logp(h, s, X.shape[1] - 1)

    def step_from(h, s, X):
        t0 = 16 - X.shape[1]
        hh, ss, _, _ = run_states(jnp.asarray(h, P["A"].dtype), jnp.asarray(s, P["A"].dtype), jnp.asarray(X), t0)
        return np.asarray(logp(hh, ss, 15))

    def batched(fn, X, bs=8000):
        return np.concatenate([np.asarray(fn(jnp.asarray(X[a:a + bs]))) for a in range(0, len(X), bs)])

    return dict(fwd=lambda X: batched(fwd, X), fwd_all=lambda X: batched(fwd_all, X, 4000),
                fwd_states=lambda X: [np.concatenate(z) for z in zip(*[[np.asarray(a) for a in fwd_states(jnp.asarray(X[i:i + 6000]))]
                                                                           for i in range(0, len(X), 6000)])],
                step_from=step_from, untied=untied, P=p)


def interp_run(run):
    """Tied-chain interpretability items on the final model of `run` (tied or untied), same code for both."""
    import numpy as np
    import structure_chain_behaviour as SB
    import dyn_measure as DM
    import copymech as CM
    LN2 = np.log(2.0)
    patch()
    p = _final_params(run)
    F = model_F(p)
    R = dict(run=run, untied=F["untied"])
    Tx = SB.Text()
    vocab = Tx.vocab
    # ---- c. survival curves / reset (structure_chain_behaviour.memory_analysis on dyn_measure's fixed pairs)
    fx = DM.Fixed.get(None, DM.OPT)
    ch = SB.Chain(p)
    mem, _ = SB.memory_analysis(fx.T, ch, *fx.pairs)
    R["survival"] = {c: dict(ratio_geo=mem["by_cat"][c]["ratio_geo"][:12], n=mem["by_cat"][c]["n"][:12]) for c in mem["by_cat"]}
    R["survival_overall"] = mem["overall"]["ratio_geo"][:15]
    R["step_factor_by_class"] = mem["step_factor_by_class"]
    sf = mem["step_factor_by_class"]
    R["reset_space"] = float(np.log(sf["letter"]["factor_l2"] / sf["space"]["factor_l2"]))
    R["reset_newline"] = float(np.log(sf["letter"]["factor_l2"] / sf["newline"]["factor_l2"]))
    # ---- per-position loss (16-byte val windows, every position)
    import data as D
    arrs, _ = D.load_text()
    val = arrs["val"]
    pos = D.text_eval_positions(val, 17, 20000, seed=3)
    W = np.stack([val[q - 16:q + 1] for q in pos]).astype(np.int32)
    X, Ynext = W[:, :16], W[:, 1:17]
    LP = F["fwd_all"](X)
    bits_pos = (-np.take_along_axis(LP, Ynext[..., None], 2)[..., 0] / LN2).mean(0)
    R["bits_by_position"] = bits_pos.tolist()
    # ---- b. per-position byte -> next-byte logit map (gauge-free 'bigram map' of position t, context averaged)
    rng = np.random.default_rng(4)
    Nc = 256
    ctx = X[rng.choice(len(X), Nc, replace=False)]
    maps = []
    for t in range(16):
        Xs = np.repeat(ctx[:, :t + 1], 73, 0)
        Xs[:, t] = np.tile(np.arange(73), Nc)
        lp = F["fwd_all"](Xs)[:, t] if t > 0 else F["fwd_all"](Xs)[:, 0]
        Z = lp - lp.mean(1, keepdims=True)
        Mt = Z.reshape(Nc, 73, 73).mean(0)
        Mt = Mt - Mt.mean(0, keepdims=True)
        maps.append(Mt)
    maps = np.array(maps)
    flat = maps.reshape(16, -1)
    flat = flat - flat.mean(1, keepdims=True)
    C = (flat @ flat.T) / np.outer(np.linalg.norm(flat, axis=1), np.linalg.norm(flat, axis=1))
    R["bigram_map_corr"] = C.tolist()
    R["bigram_map_corr_adjacent"] = [float(C[t, t + 1]) for t in range(15)]
    R["bigram_map_corr_to_last"] = C[:, 15].tolist()
    R["bigram_map_norm"] = np.linalg.norm(flat, axis=1).tolist()
    # ---- d/f. non-local sets: quotes (opening-quote deletion / replacement), quote insertion control
    S = dict(np.load(os.path.join(HERE, "data", "_dyn", "nonlocal", "sets.npz")))
    def bt(lp, y):
        return -lp[np.arange(len(y)), y] / LN2
    def klf(lp, lq):
        return ((np.exp(lp) * (lp - lq)).sum(1)) / LN2
    q0, qs, qd = F["fwd"](S["QX"]), F["fwd"](S["QXs"]), F["fwd"](S["QXd"])
    c0, ci = F["fwd"](S["CX"]), F["fwd"](S["CXi"])
    qy, cy = S["QY"], S["CY"]
    R["quotes"] = dict(Q_del_dbits=float((bt(qd, qy) - bt(q0, qy)).mean()), Q_space_dbits=float((bt(qs, qy) - bt(q0, qy)).mean()),
                       Q_del_kl=float(klf(q0, qd).mean()), Q_del_kl_d4_7=float(klf(q0, qd)[(S["Qd"] >= 4) & (S["Qd"] <= 7)].mean()),
                       Q_del_kl_d8_15=float(klf(q0, qd)[S["Qd"] >= 8].mean()), C_ins_dbits=float((bt(ci, cy) - bt(c0, cy)).mean()),
                       C_ins_kl=float(klf(c0, ci).mean()),
                       p_close_quote_inside=float(np.exp(q0[:, vocab.index('"')]).mean()),
                       p_close_quote_control=float(np.exp(c0[:, vocab.index('"')]).mean()))
    # ---- e. name copying (copymech sets): priming cost, copy-byte drop, distance profile, crossed edits, name swap
    CS = CM.load_sets()
    y, c, I = CS["P_Y"].astype(np.int64), CS["P_c"].astype(np.int64), CS["P_i"]
    Ho, Sco, lpo = F["fwd_states"](CS["P_X"])
    Hb, Scb, lpb = F["fwd_states"](CS["Pb_X"])
    ar = np.arange(len(y))
    R["copy"] = CM.copy_metrics(lpo, lpb, y, c)
    d_ = 15 - I
    R["copy_by_distance"] = {int(dd): dict(n=int((d_ == dd).sum()), cost=float(((lpo[d_ == dd, y[d_ == dd]] - lpb[d_ == dd, y[d_ == dd]]) / LN2).mean()),
                                           dlogp_c=float(((lpo[d_ == dd, c[d_ == dd]] - lpb[d_ == dd, c[d_ == dd]]) / LN2).mean()))
                             for dd in range(3, 15) if (d_ == dd).sum() > 50}
    si, c2 = CS["S_idx"], CS["S_c2"].astype(np.int64)
    lps = F["fwd"](CS["S_X"])
    c1 = c[si]
    lo1, lo2 = lpo[si, c1], lpo[si, c2]
    ls1, ls2 = lps[np.arange(len(si)), c1], lps[np.arange(len(si)), c2]
    R["name_swap"] = dict(n=int(len(si)), dlogp_c1=float(((ls1 - lo1) / LN2).mean()), dlogp_c2=float(((ls2 - lo2) / LN2).mean()),
                          pref_c1_orig=float((lo1 > lo2).mean()), pref_c1_swapped=float((ls1 > ls2).mean()))
    Fc = dict(fwd=lambda *a: None, jnp=None)
    # crossed edits (copymech.binding_tests with this model's forward)
    class _J:  # binding_tests calls batched(F["fwd"], pj, X) -> route to our forward
        pass
    orig_batched = CM.batched
    CM.batched = lambda fn, pj, X, bs=16000: F["fwd"](X)
    try:
        R["binding"] = CM.binding_tests(None, CS, dict(jnp=None, fwd=None), lpo, lpb)
    finally:
        CM.batched = orig_batched
    # memory of the copy delta per intervening byte class (copymech survival_log_per_byte)
    e_ = np.minimum(I + CS["P_Lw"], 14)
    nrm = np.linalg.norm(Ho - Hb, axis=2)
    cls = CM.byte_class_arr()
    surv = {}
    for t in range(2, 15):
        m = t > e_
        if m.any():
            r_ = np.log(nrm[m, t] + 1e-12) - np.log(nrm[m, t - 1] + 1e-12)
            for cl, v in zip(cls[CS["P_X"][m, t]], r_):
                surv.setdefault(cl, []).append(v)
    R["copy_delta_survival_log_per_byte"] = {k: dict(mean=float(np.mean(v)), n=len(v)) for k, v in surv.items()}
    # ---- g. readout SVD and input-leg byte scores per position (trained gauge), A_out direction cards
    B = np.asarray(p["B"]); E = np.asarray(p["emb"]); A = np.asarray(p["A"])
    Bs = B if F["untied"] else B[None]
    Es = E if F["untied"] else E[None]
    disp = Tx.disp
    def bytes_of(v, k=6):
        o = np.argsort(-v)
        return "".join(disp[i] for i in o[:k]), "".join(disp[i] for i in o[::-1][:k])
    ro = []
    for t in range(Bs.shape[0]):
        Bc = Bs[t] - Bs[t].mean(1, keepdims=True)
        u_, sv, vt = np.linalg.svd(Bc, full_matrices=False)
        e = sv ** 2 / (sv ** 2).sum()
        ro.append(dict(pos=t, eff_rank=float(1 / (e ** 2).sum()), top_frac=float(e[0]),
                       dirs=[dict(zip(("up", "down"), bytes_of(vt[k] * np.sign(vt[k][np.argmax(np.abs(vt[k]))])))) for k in range(3)],
                       right_vecs=vt[:3]))
    R["readout"] = [{k: v for k, v in r_.items() if k != "right_vecs"} for r_ in ro]
    if len(ro) > 1:  # similarity of readout subspaces across positions (top-8 right singular subspaces, gauge-free on the byte side)
        Vs = []
        for t in range(Bs.shape[0]):
            Bc = Bs[t] - Bs[t].mean(1, keepdims=True)
            Vs.append(np.linalg.svd(Bc, full_matrices=False)[2][:8].T)
        R["readout_top8_subspace_overlap_adjacent"] = [float(np.linalg.norm(Vs[t].T @ Vs[t + 1]) ** 2 / 8) for t in range(15)]
        R["readout_top8_subspace_overlap_to_last"] = [float(np.linalg.norm(Vs[t].T @ Vs[15]) ** 2 / 8) for t in range(16)]
    cls_arr = np.array([byte_class_s(v) for v in vocab])
    ins = []
    for t in range(Es.shape[0]):
        Ec = Es[t] - Es[t].mean(0)
        u_, sv, vt = np.linalg.svd(Ec, full_matrices=False)
        sc = u_[:, 0] * sv[0]
        ok = Tx.unigram > 1e-5
        eta = eta2(sc[ok], cls_arr[ok])
        ins.append(dict(pos=t, eta2_class_top_dir=eta, top=bytes_of(np.where(ok, sc, 0) * np.sign(sc[np.argmax(np.abs(sc))]))))
    R["input_leg"] = ins
    # A_out direction cards: per position t, top-3 out-state directions; score = state after position t . u over val contexts;
    # eta^2 of the score with the current byte x_t and with the previous byte x_{t-1}; bytes x_t with the highest / lowest mean score
    H, _, _ = F["fwd_states"](X[:6000])
    cards = []
    for t in range(16):
        At = A[t] if F["untied"] else A
        U = np.linalg.svd(np.moveaxis(At, 2, 0).reshape(At.shape[2], -1), full_matrices=False)[0]
        row = []
        for k in range(3):
            sc = H[:, t] @ U[:, k]
            e_cur = eta2(sc, X[:6000, t])
            e_prev = eta2(sc, X[:6000, t - 1]) if t > 0 else None
            mb = np.array([sc[X[:6000, t] == b].mean() if (X[:6000, t] == b).sum() >= 20 else np.nan for b in range(73)])
            mb = mb * np.sign(np.nanmax(np.abs(mb)) * np.sign(mb[np.nanargmax(np.abs(mb))]))
            o = np.argsort(-np.nan_to_num(mb, nan=-1e9))
            ol = np.argsort(np.nan_to_num(mb, nan=1e9))
            row.append(dict(k=k, eta2_current_byte=e_cur, eta2_prev_byte=e_prev, high="".join(disp[i] for i in o[:6]),
                            low="".join(disp[i] for i in ol[:6])))
        cards.append(row)
    R["A_out_cards"] = cards
    return R


def byte_class_s(c):
    if c.isalpha() and c.isascii():
        return "vowel" if c.lower() in "aeiou" else ("capital" if c.isupper() else "consonant")
    return {" ": "space", "\n": "newline", "<eos>": "newline", ".": "sentence", "!": "sentence", "?": "sentence",
            '"': "quote", ",": "comma"}.get(c, "other")


def eta2(x, cat, min_n=20):
    import numpy as np
    x = np.asarray(x, float)
    cat = np.asarray(cat)
    tot = ((x - x.mean()) ** 2).sum()
    if tot <= 0:
        return None
    b = 0.0
    for c in np.unique(cat):
        m = cat == c
        if m.sum() >= 1:
            b += m.sum() * (x[m].mean() - x.mean()) ** 2
    return float(b / tot)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "verify":
        print(json.dumps(verify(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None), indent=1))
    elif cmd == "strata":
        r = strata()
        for k, v in r.items():
            print(k, "final bpb", v["final_bpb"], "max s3/s0 at steps", list(zip(v["steps"][::10], [f"{x:.2e}" for x in v["max_ratio_s3_s0"][::10]])))
    elif cmd == "measure":
        ev = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
        W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
        measure(sys.argv[2], W, ev)
    elif cmd == "unsup_eval":
        for r in sys.argv[2:]:
            unsup_eval(r)
    elif cmd == "unsup_fn":
        import unsup_quanta as UQ
        cx = UQ.Ctx()
        out = {}
        fn = os.path.join(HERE, "data", "_dyn", "unsup", "untied_fn.json")
        if os.path.exists(fn):
            out = json.load(open(fn))
        for r in sys.argv[2:]:
            out[r] = unsup_fn(r, cx)
            import quanta as Q
            json.dump(Q.r3(out), open(fn, "w"))
            log("unsup_fn", r, "done")
    elif cmd == "nonlocal":
        nonlocal_lite(sys.argv[2:])
    elif cmd == "interp":
        import quanta as Q
        fn = os.path.join(HERE, "data", "_dyn", "untied_interp.json")
        out = json.load(open(fn)) if os.path.exists(fn) else {}
        for r in sys.argv[2:]:
            out[r] = interp_run(r)
            json.dump(Q.r3(out), open(fn, "w"))
            log("interp", r, "done")
    elif cmd == "analyse":
        res = analyse()
        res["strata"] = strata()
        res["verify"] = {r: verify(r, TIED.get(e)) for e, r in UNTIED.items() if os.path.exists(os.path.join(RESULTS, r, "ckpt_0.npz"))}
        res["lr_pilots"] = lr_pilots()
        fu = os.path.join(HERE, "data", "_dyn", "unsup", "untied_fn.json")
        if os.path.exists(fu):
            res["unsup"] = {k: {kk: vv for kk, vv in v.items() if kk != "loss_curves"} for k, v in json.load(open(fu)).items()}
        fnl = os.path.join(HERE, "data", "_dyn", "untied_nonlocal.json")
        if os.path.exists(fnl):
            res["nonlocal"] = json.load(open(fnl))
        fi = os.path.join(HERE, "data", "_dyn", "untied_interp.json")
        if os.path.exists(fi):
            res["interp"] = json.load(open(fi))
        res["_notes"] = make_notes(res)
        import quanta as Q
        json.dump(Q.r3(res), open(os.path.join(HERE, "data", "untied.json"), "w"), indent=1)
        log("wrote report3/data/untied.json")
        print("\n".join(res["_notes"]))
    else:
        raise SystemExit(cmd)
