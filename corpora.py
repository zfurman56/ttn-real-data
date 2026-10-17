"""Edited TinyStories corpora for the report-3 data interventions.

Every corpus is written to data/corpora/<name>.npz with
  train, val : uint8 symbol ids in the SAME 73-symbol vocabulary as data.load_text()
  meta       : json string (description, construction parameters, validation stats)
and validated in report3/corpora_report.md.

    python corpora.py                 # build all corpora + write the report
    python corpora.py quote_strip ... # build only these (report covers all corpora on disk)
    python corpora.py --report        # only rewrite the report from the corpora on disk

numpy only, one process. Statistics are computed on the full train split.

Conventions
  word   : maximal run of ASCII letters, with an apostrophe counted as a letter when it sits
           between two letters ("don't" is one word, "Ben's" is one word, a quote ' is not).
  quote  : the straight double quote '"' (802,840 in train) plus the curly UTF-8 sequences
           "â\\x80\\x9c" (open) and "â\\x80\\x9d" (close), ~10.8k each, treated as one 3-byte unit.
  story  : bytes between <eos> (id 0) markers. paragraph: bytes between '\\n' / <eos>.
"""
import json
import os
import sys
import time

import numpy as np

import data as D

OUT = os.path.join(D.ROOT, "corpora")
REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report3", "corpora_report.md")
SEED = 20261017

ARRS, META = D.load_text()
VOCAB = META["vocab"]
V = len(VOCAB)
ID = {s: i for i, s in enumerate(VOCAB)}
EOS, UNK, NL, SP, Q, APOS = 0, 1, ID["\n"], ID[" "], ID['"'], ID["'"]
A_HAT, X80, X9C, X9D, X93 = ID["â"], ID["\x80"], ID["\x9c"], ID["\x9d"], ID["\x93"]
BYTES = np.zeros(V, np.uint8)
for i, b in enumerate(META["bytes"]):
    BYTES[i + 2] = b
IS_LETTER = np.zeros(V, bool)
for s, i in ID.items():
    if len(s) == 1 and s.isascii() and s.isalpha():
        IS_LETTER[i] = True
SENT_END = np.zeros(V, bool)
for s in ".!?\n":
    SENT_END[ID[s]] = True
SENT_END[EOS] = True


# --------------------------------------------------------------------------- helpers
def decode(a):
    """ids -> readable text (UTF-8 where valid, <eos>/<unk> spelled out)."""
    out, buf = [], []
    for x in a.tolist():
        if x in (EOS, UNK):
            out.append(bytes(buf).decode("utf-8", "backslashreplace"))
            buf = []
            out.append("<eos>\n" if x == EOS else "<unk>")
        else:
            buf.append(int(BYTES[x]))
    out.append(bytes(buf).decode("utf-8", "backslashreplace"))
    return "".join(out)


def word_mask(a):
    m = IS_LETTER[a]
    ap = np.zeros_like(m)
    ap[1:-1] = (a[1:-1] == APOS) & m[:-2] & m[2:]
    return m | ap


def runs(mask):
    """(start, end) of maximal True runs."""
    d = np.diff(np.concatenate([[0], mask.view(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def segments_index(starts, lens):
    """Concatenated aranges [s, s+l) for each (s, l)."""
    lens = np.asarray(lens, np.int64)
    tot = int(lens.sum())
    off = np.cumsum(lens) - lens
    return np.repeat(np.asarray(starts, np.int64) - off, lens) + np.arange(tot)


def quote_tokens(a):
    """start positions and lengths of quote tokens (straight 1 byte, curly 3 bytes)."""
    st = np.flatnonzero(a == Q)
    c = np.flatnonzero((a[:-2] == A_HAT) & (a[1:-1] == X80) & ((a[2:] == X9C) | (a[2:] == X9D)))
    pos = np.concatenate([st, c])
    ln = np.concatenate([np.ones(len(st), np.int64), np.full(len(c), 3, np.int64)])
    o = np.argsort(pos, kind="stable")
    return pos[o], ln[o]


def story_bounds(a):
    """start/end (exclusive, without the <eos>) of every story."""
    e = np.flatnonzero(a == EOS)
    s = np.concatenate([[0], e[:-1] + 1])
    return s, e


def mi_table(x, y, kx, ky):
    c = np.bincount(x.astype(np.int64) * ky + y, minlength=kx * ky).reshape(kx, ky).astype(np.float64)
    p = c / c.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (px @ py)[nz])).sum())


def cond_entropy(ctx, y, kc, ky):
    """H(y | ctx) in bits (plug-in)."""
    c = np.bincount(ctx.astype(np.int64) * ky + y, minlength=kc * ky).reshape(kc, ky).astype(np.float64)
    n = c.sum()
    pc = c.sum(1)
    nz = c > 0
    hj = -(c[nz] / n * np.log2(c[nz] / n)).sum()
    nzc = pc > 0
    hc = -(pc[nzc] / n * np.log2(pc[nzc] / n)).sum()
    return float(hj - hc)


# --------------------------------------------------------------------------- validation statistics
def base_stats(a):
    n = len(a)
    uni = np.bincount(a, minlength=V) / n
    wm = word_mask(a)
    s, e = runs(wm)
    wl = e - s
    wl_hist = np.bincount(np.minimum(wl, 13), minlength=14)[1:] / max(len(wl), 1)
    # bytes immediately before / after a single space (both neighbours non-space)
    i = np.flatnonzero(a[1:-1] == SP) + 1
    i = i[(a[i - 1] != SP) & (a[i + 1] != SP)]
    mi_sp = mi_table(a[i - 1], a[i + 1], V, V)
    j = i[(i >= 2) & (i < n - 2)]
    pre2 = a[j - 2].astype(np.int64) * V + a[j - 1]
    post2 = a[j + 1].astype(np.int64) * V + a[j + 2]
    mi_sp2 = mi_table(pre2, post2, V * V, V * V)
    # control: MI between bytes at distance 2 straddling a letter (non-space middle)
    k = np.flatnonzero(IS_LETTER[a[1:-1]]) + 1
    mi_let = mi_table(a[k - 1], a[k + 1], V, V)
    # how predictable is "next byte is a space" from the previous 3 bytes
    t = np.arange(3, n)
    ctx = (a[t - 3].astype(np.int64) * V + a[t - 2]) * V + a[t - 1]
    isp = (a[t] == SP).astype(np.int64)
    p = isp.mean()
    h_sp = float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p))) if 0 < p < 1 else 0.0
    h_sp_ctx = cond_entropy(ctx, isp, V ** 3, 2)
    qpos, qln = quote_tokens(a)
    return dict(
        n_bytes=int(n), n_stories=int((a == EOS).sum()),
        unigram=uni.tolist(),
        space_rate=float(uni[SP]), newline_rate=float(uni[NL]), eos_rate=float(uni[EOS]),
        straight_quote_rate=float(uni[Q]), quote_tokens_per_byte=float(len(qpos) / n),
        curly_quote_tokens=int((qln == 3).sum()),
        double_space_rate=float(((a[1:] == SP) & (a[:-1] == SP)).mean()),
        n_words=int(len(wl)), mean_word_len=float(wl.mean()) if len(wl) else 0.0,
        word_len_hist=wl_hist.tolist(),
        mi_byte_across_space=mi_sp, mi_2bytes_across_space=mi_sp2, mi_byte_across_letter=mi_let,
        h_space=h_sp, h_space_given_prev3=h_sp_ctx,
        h1=cond_entropy(a[:-1], a[1:], V, V),
    )


def quote_inside_stats(a, extra_quote=None):
    """Does 'inside quotes' (parity of quote tokens so far in the story) inform the next byte?
    Measured over non-quote positions whose previous byte is not a quote, in stories with >= 1 quote
    token (so the statistic is not just 'this story has dialogue'). extra_quote: an additional
    one-byte quote symbol (the close quote of quote_onesym)."""
    qpos, qln = quote_tokens(a)
    is_q = np.zeros(len(a), np.int64)
    is_q[qpos] = 1
    if extra_quote is not None:
        is_q[a == extra_quote] = 1
    cq = np.cumsum(is_q)
    s, e = story_bounds(a)
    sid = np.cumsum(a == EOS) - (a == EOS)  # story index of each byte (eos belongs to its story)
    base = np.concatenate([[0], cq[e]])[sid]  # quotes before the story start
    inside = ((cq - is_q - base) % 2).astype(np.int64)
    story_q = (np.concatenate([[0], cq[e]])[1:] - np.concatenate([[0], cq[e]])[:-1]) > 0
    has_q = np.concatenate([story_q, [False]])[sid]
    q_or_eos = (is_q == 1) | (a == EOS)
    keep = ~q_or_eos & has_q
    keep[1:] &= ~q_or_eos[:-1]
    keep[0] = False
    t = np.flatnonzero(keep)
    y = a[t].astype(np.int64)
    prev = a[t - 1].astype(np.int64)
    ins = inside[t]
    h_y_prev = cond_entropy(prev, y, V, V)
    h_y_prev_in = cond_entropy(prev * 2 + ins, y, 2 * V, V)
    return dict(frac_stories_with_quotes=float(story_q.mean()), frac_inside=float(ins.mean()),
                mi_inside_next=mi_table(ins, y, 2, V),
                mi_inside_next_given_prev=h_y_prev - h_y_prev_in)


def quote_symbol_stats(a):
    """H(next byte | quote symbol) and H(prev byte | quote symbol) over straight-quote / close symbols."""
    out = {}
    for name, sym in (("straight", Q), ("x93", X93)):
        i = np.flatnonzero(a[1:-1] == sym) + 1
        out[f"count_{name}"] = int(len(i))
    i = np.flatnonzero(np.isin(a[1:-1], [Q, X93])) + 1
    lab = (a[i] == X93).astype(np.int64)
    out["h_next_given_qsym"] = cond_entropy(lab, a[i + 1].astype(np.int64), 2, V)
    out["h_prev_given_qsym"] = cond_entropy(lab, a[i - 1].astype(np.int64), 2, V)
    out["h_next_any_quote"] = cond_entropy(np.zeros(len(i), np.int64), a[i + 1].astype(np.int64), 1, V)
    return out


def pair_stats(a):
    """Word-level MI across the space for the pair corpora (lines 'w1 w2\\n')."""
    s, e = runs(word_mask(a))
    s1, e1, s2, e2 = s[0::2], e[0::2], s[1::2], e[1::2]
    m = min(len(s1), len(s2))
    s1, e1, s2, e2 = s1[:m], e1[:m], s2[:m], e2[:m]
    l1, l2 = e1 - s1, e2 - s2
    first2 = a[s2].astype(np.int64)
    # word identity of w1 via a polynomial hash of its bytes
    h = np.zeros(m, np.int64)
    for k in range(7):
        b = np.where(k < l1, a[np.minimum(s1 + k, len(a) - 1)], 0).astype(np.int64)
        h = h * 131 + b + 1
    _, wid = np.unique(h, return_inverse=True)
    eq = np.ones(m, bool)
    for k in range(7):
        eq &= np.where(k < l1, a[np.minimum(s1 + k, len(a) - 1)] == a[np.minimum(s2 + k, len(a) - 1)], True)
    eq &= l1 == l2
    return dict(n_pairs=int(m), frac_second_equals_first=float(eq.mean()),
                mi_len1_len2=mi_table(l1, l2, 9, 9),
                mi_word1_firstbyte2=mi_table(wid, first2, int(wid.max()) + 1, V),
                h_firstbyte2=cond_entropy(np.zeros(m, np.int64), first2, 1, V),
                mean_line_len=float(len(a) / m))


# --------------------------------------------------------------------------- builders
def rng_for(name, split):
    return np.random.default_rng([SEED, sum(map(ord, name)), 0 if split == "train" else 1])


def build_freq_swap(a, rng):
    lut = np.arange(V, dtype=np.uint8)
    for x, y in (("t", "v"), ("T", "V"), ("e", "k"), ("E", "K")):
        lut[ID[x]], lut[ID[y]] = ID[y], ID[x]
    return lut[a]


def build_quote_strip(a, rng):
    """Every quote token -> one space; a created space is dropped when it touches an existing space,
    newline, <eos>, the story start, or another created space (so no new double spaces appear)."""
    qpos, qln = quote_tokens(a)
    PH = 255
    b = a.copy()
    b[qpos] = PH
    drop = np.zeros(len(a), bool)
    cur = qpos[qln == 3]
    drop[cur + 1] = True
    drop[cur + 2] = True
    b = b[~drop]
    ph = np.flatnonzero(b == PH)
    prev = np.where(ph > 0, b[np.maximum(ph - 1, 0)], EOS)
    nxt = np.where(ph < len(b) - 1, b[np.minimum(ph + 1, len(b) - 1)], EOS)
    ws = np.array([SP, NL, EOS, PH])
    kill = np.isin(prev, ws) | np.isin(nxt, [SP, NL, EOS])
    b[ph[~kill]] = SP
    keep = np.ones(len(b), bool)
    keep[ph[kill]] = False
    return b[keep]


def open_close(a):
    """Classify straight quotes as open/close: parity within the paragraph when its count is even,
    otherwise a context rule (open iff preceded by space/newline/<eos>/start and followed by non-space)."""
    i = np.flatnonzero(a == Q)
    par_end = np.flatnonzero((a == NL) | (a == EOS))
    pid = np.searchsorted(par_end, i)  # paragraph index of each quote
    first = np.concatenate([[0], np.flatnonzero(np.diff(pid)) + 1])
    cnt = np.diff(np.concatenate([first, [len(i)]]))
    rank = np.arange(len(i)) - np.repeat(first, cnt)
    even = np.repeat(cnt % 2 == 0, cnt)
    prev = np.where(i > 0, a[np.maximum(i - 1, 0)], EOS)
    nxt = np.where(i < len(a) - 1, a[np.minimum(i + 1, len(a) - 1)], EOS)
    ctx_open = np.isin(prev, [SP, NL, EOS]) & ~np.isin(nxt, [SP, NL, EOS])
    is_open = np.where(even, rank % 2 == 0, ctx_open)
    agree = float((ctx_open[even] == (rank[even] % 2 == 0)).mean())
    return i, is_open, dict(frac_even_paragraph_quotes=float(even.mean()),
                            context_rule_agrees_with_parity=agree)


def build_quote_onesym(a, rng):
    """TinyStories already uses ONE straight-quote symbol for open and close (curly quotes are
    rare and already distinct), so instead make open/close distinguishable: close '"' -> the
    rarest vocab symbol '\\x93' (409 train occurrences, the tail of the UTF-8 en dash), whose own
    original occurrences become <unk>."""
    b = a.copy()
    b[a == X93] = UNK
    i, is_open, info = open_close(a)
    b[i[~is_open]] = X93
    build_quote_onesym.info = info
    return b


def _reinsert_quotes(a, rng, mode):
    qpos, qln = quote_tokens(a)
    drop = np.zeros(len(a), bool)
    drop[segments_index(qpos, qln)] = True
    tok_story = np.cumsum(a == EOS)[qpos]  # story index (eos counted before)
    keep_idx = np.flatnonzero(~drop)
    r = a[keep_idx]
    s, e = story_bounds(r)
    ins_pos, ins_val = [], []
    order = np.argsort(tok_story, kind="stable")
    tok_story_s = tok_story[order]
    starts = np.searchsorted(tok_story_s, np.arange(len(s) + 1))
    sp_all = np.flatnonzero(r == SP)
    for k in range(len(s)):
        lo, hi = starts[k], starts[k + 1]
        if hi == lo:
            continue
        toks = order[lo:hi]
        toks = toks[rng.permutation(len(toks))]  # which quote kind lands where is random too
        nq = len(toks)
        if mode == "any":
            # gaps 0..L (before byte j of the story, or after the last byte, before <eos>)
            L = e[k] - s[k]
            p = s[k] + np.sort(rng.choice(L + 1, size=nq, replace=nq > L + 1))
        else:  # word boundary: next to a random space (before or after it)
            a0, a1 = np.searchsorted(sp_all, [s[k], e[k]])
            sps = sp_all[a0:a1]
            if len(sps) == 0:
                p = np.full(nq, s[k])
            else:
                ch = rng.choice(len(sps), size=nq, replace=nq > len(sps))
                p = np.sort(sps[ch] + rng.integers(0, 2, nq))
        for pp, t in zip(p, toks):
            if qln[t] == 1:
                ins_pos.append(pp); ins_val.append(Q)
            else:
                ins_pos += [pp, pp, pp]; ins_val += [A_HAT, X80, int(a[qpos[t] + 2])]
    o = np.argsort(np.asarray(ins_pos), kind="stable")
    return np.insert(r, np.asarray(ins_pos)[o], np.asarray(ins_val, np.uint8)[o])


def build_quote_shuffle(a, rng):
    """Remove all quote tokens of a story and re-insert the same tokens (same kinds, random order)
    at uniformly random byte gaps of that story (without replacement)."""
    return _reinsert_quotes(a, rng, "any")


def build_quote_shuffle_wb(a, rng):
    """Extra control: like quote_shuffle but each quote lands right before or right after a random
    space of the same story, so quotes stay at word boundaries but 'inside quotes' is uninformative."""
    return _reinsert_quotes(a, rng, "wb")


def build_space_random(a, rng):
    """Remove all spaces; re-insert the story's space count at distinct random gaps between adjacent
    non-space bytes of that story. Newlines, punctuation, quotes and <eos> stay in order."""
    nsp = a != SP
    r = a[nsp]
    sid_sp = np.cumsum(a == EOS)[~nsp]
    cnt = np.bincount(sid_sp, minlength=int((a == EOS).sum()) + 1)
    s, e = story_bounds(r)
    pos = []
    for k in range(len(s)):
        c = cnt[k]
        if c == 0:
            continue
        L = e[k] - s[k]  # gaps after byte j, j = 0..L-2 (internal gaps)
        if L < 2:
            pos.append(np.full(c, s[k] + L)); continue
        g = rng.choice(L - 1, size=c, replace=c > L - 1)
        pos.append(s[k] + 1 + g)
    pos = np.sort(np.concatenate(pos))
    return np.insert(r, pos, np.uint8(SP))


def build_word_shuffle(a, rng):
    """Within each sentence (ended by . ! ? newline or <eos>), permute the words among the word
    slots; every non-word byte (spaces, punctuation, quotes, newlines) stays where it was."""
    s, e = runs(word_mask(a))
    sent = np.cumsum(SENT_END[a])
    sid = sent[s]  # words of one sentence share sid (a word never contains a boundary byte)
    perm = np.lexsort((rng.random(len(s)), sid))  # slot i (natural order) <- word perm[i]
    gap_s = np.concatenate([[0], e])
    gap_l = np.concatenate([s, [len(a)]]) - gap_s
    ws, wl = s[perm], (e - s)[perm]
    seg_s = np.empty(2 * len(s) + 1, np.int64)
    seg_l = np.empty(2 * len(s) + 1, np.int64)
    seg_s[0::2], seg_l[0::2] = gap_s, gap_l
    seg_s[1::2], seg_l[1::2] = ws, wl
    out = a[segments_index(seg_s, seg_l)]
    assert len(out) == len(a)
    return out


# ---- pair corpora
def word_inventory(a, min_count=50, max_len=7):
    s, e = runs(word_mask(a))
    l = e - s
    s, l = s[l <= max_len], l[l <= max_len]
    lut = np.arange(V, dtype=np.uint8)
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        lut[ID[ch]] = ID[ch.lower()]
    key = np.zeros(len(s), np.int64)  # 7 symbols x 7 bits packed into one int64
    for k in range(max_len):
        key = key * 128 + np.where(k < l, lut[a[np.minimum(s + k, len(a) - 1)]], 0)
    uk, cnt = np.unique(key, return_counts=True)
    uw = np.zeros((len(uk), max_len), np.uint8)
    for k in range(max_len):
        uw[:, k] = (uk >> (7 * (max_len - 1 - k))) & 127
    ln = (uw > 0).sum(1)
    keep = cnt >= min_count
    return uw[keep], ln[keep], cnt[keep].astype(np.float64)


INV = None


def _pairs(rng, n_bytes, mode):
    W, ln, cnt = INV
    p = cnt / cnt.sum()
    mean_line = 2 * (p * ln).sum() + 2
    N = int(n_bytes / mean_line)
    i1 = rng.choice(len(W), size=N, p=p)
    if mode == "free":
        i2 = rng.choice(len(W), size=N, p=p)
    else:
        # independent draw within the length stratum of w1
        i2 = np.empty(N, np.int64)
        for L in np.unique(ln):
            idx = np.flatnonzero(ln == L)
            sel = ln[i1] == L
            pl = cnt[idx] / cnt[idx].sum()
            i2[sel] = idx[rng.choice(len(idx), size=int(sel.sum()), p=pl)]
        rep = {"indep": 0.0, "rep50": 0.5, "rep100": 1.0}[mode]
        r = rng.random(N) < rep
        i2[r] = i1[r]
    rows = np.zeros((N, 16), np.uint8)
    rows[:, 0:7] = W[i1]
    rows[:, 7] = SP
    rows[:, 8:15] = W[i2]
    rows[:, 15] = NL
    col = np.arange(16)
    mask = (col[None, :7] < ln[i1][:, None])
    mask = np.concatenate([mask, np.ones((N, 1), bool), col[None, :7] < ln[i2][:, None], np.ones((N, 1), bool)], 1)
    return rows[mask]


CORPORA = {
    "pairs_indep": dict(kind="pairs", mode="indep",
                        desc="lines 'w1 w2\\n'; w2 drawn independently of w1 from the word distribution restricted "
                             "to len(w1) (length stratum), so w1 tells only len(w2)"),
    "pairs_rep50": dict(kind="pairs", mode="rep50",
                        desc="as pairs_indep, but with prob 0.5 w2 = w1"),
    "pairs_rep100": dict(kind="pairs", mode="rep100", desc="as pairs_indep, but always w2 = w1"),
    "pairs_indep0": dict(kind="pairs", mode="free",
                         desc="extra control: w2 fully independent of w1 (lengths independent too): zero "
                              "cross-space utility"),
    "quote_strip": dict(kind="edit", fn=build_quote_strip, desc=build_quote_strip.__doc__),
    "quote_onesym": dict(kind="edit", fn=build_quote_onesym, desc=build_quote_onesym.__doc__),
    "quote_shuffle": dict(kind="edit", fn=build_quote_shuffle, desc=build_quote_shuffle.__doc__),
    "quote_shuffle_wb": dict(kind="edit", fn=build_quote_shuffle_wb, desc=build_quote_shuffle_wb.__doc__),
    "space_random": dict(kind="edit", fn=build_space_random, desc=build_space_random.__doc__),
    "word_shuffle": dict(kind="edit", fn=build_word_shuffle, desc=build_word_shuffle.__doc__),
    "freq_swap": dict(kind="edit", fn=build_freq_swap,
                      desc="consistent bijection t<->v, T<->V, e<->k, E<->K applied everywhere (frequent letter "
                           "takes a rare letter's role and vice versa; all conditional structure preserved)"),
}


def targeted(name, a):
    if name.startswith("pairs"):
        return pair_stats(a)
    if name.startswith("quote") or name == "original":
        d = quote_inside_stats(a, X93 if name == "quote_onesym" else None)
        d.update(quote_symbol_stats(a))
        return d
    return {}


def build(name):
    global INV
    spec = CORPORA[name]
    t0 = time.time()
    out, params = {}, dict(seed=SEED)
    for split in ("train", "val"):
        a = ARRS[split]
        rng = rng_for(name, split)
        if spec["kind"] == "pairs":
            if INV is None:
                INV = word_inventory(ARRS["train"])
            out[split] = _pairs(rng, len(a), spec["mode"])
            params.update(mode=spec["mode"], inventory_min_count=50, max_word_len=7, n_inventory=int(len(INV[0])),
                          lowercased=True, target_bytes="same as original split")
        else:
            out[split] = spec["fn"](a, rng).astype(np.uint8)
            if hasattr(spec["fn"], "info") and split == "train":
                params.update(spec["fn"].info)
        assert out[split].dtype == np.uint8 and out[split].max() < V
    stats = base_stats(out["train"])
    stats.update(targeted(name, out["train"]))
    meta = dict(name=name, description=" ".join(spec["desc"].split()), params=params,
                sizes={k: int(len(v)) for k, v in out.items()}, stats=stats, vocab_size=V,
                build_seconds=round(time.time() - t0, 1))
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"{name}.npz"), train=out["train"], val=out["val"], meta=np.array(json.dumps(meta)))
    print(f"{name}: {meta['sizes']} {meta['build_seconds']}s", flush=True)
    return meta


# --------------------------------------------------------------------------- report
def original_meta():
    p = os.path.join(OUT, "_original_stats.json")
    if os.path.exists(p):
        return json.load(open(p))
    st = base_stats(ARRS["train"])
    st.update(targeted("original", ARRS["train"]))
    m = dict(name="original", sizes={k: int(len(ARRS[k])) for k in ("train", "val")}, stats=st)
    os.makedirs(OUT, exist_ok=True)
    json.dump(m, open(p, "w"))
    return m


def write_report():
    orig = original_meta()
    metas, samples = {}, {}
    for name in CORPORA:
        p = os.path.join(OUT, f"{name}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        metas[name] = json.loads(str(z["meta"]))
        tr = z["train"]
        ok = bool(tr.max() < V and z["val"].max() < V)
        metas[name]["valid_ids"] = ok
        rng = np.random.default_rng(1)
        L = 160 if name.startswith("pairs") else 360
        samples[name] = [decode(tr[s:s + L]) for s in rng.integers(0, len(tr) - L, 3)]
    u0 = np.array(orig["stats"]["unigram"])
    f = lambda x, d=4: f"{x:.{d}f}"
    lines = ["# Report 3 corpora: construction and validation", "",
             "Built by `corpora.py` (numpy, one process, seed 20261017) into `data/corpora/<name>.npz` "
             "(`train`, `val`: uint8 ids in the original 73-symbol vocabulary; `meta`: JSON string). "
             "All statistics below are on the full train split. Word = maximal run of letters (an apostrophe "
             "between letters counts as a letter). Quote token = straight `\"` or a curly UTF-8 quote "
             "(3 bytes, rare: ~10.8k each of open/close vs 803k straight).", "",
             "MI columns: `MI sp` = I(byte before a single space; byte after it), `MI sp2` = same with the 2 bytes "
             "on each side, `MI let` = I(x[t-1]; x[t+1]) around a letter (control), `H(sp|3)/H(sp)` = how much of "
             "the 'next byte is a space' uncertainty remains given the previous 3 bytes. L1 = sum |unigram - "
             "original unigram|.", "",
             "## Summary", "",
             "| corpus | train bytes | val bytes | ids valid | L1 unigram | space rate | quote tok/byte | mean word len | MI sp | MI sp2 | MI let | H(sp\\|3)/H(sp) | H(x\\|prev) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(name, m):
        s = m["stats"]
        l1 = np.abs(np.array(s["unigram"]) - u0).sum()
        return (f"| {name} | {m['sizes']['train']:,} | {m['sizes']['val']:,} | {m.get('valid_ids', True)} | "
                f"{l1:.4f} | {f(s['space_rate'])} | {f(s['quote_tokens_per_byte'])} | {s['mean_word_len']:.2f} | "
                f"{f(s['mi_byte_across_space'],3)} | {f(s['mi_2bytes_across_space'],3)} | "
                f"{f(s['mi_byte_across_letter'],3)} | {s['h_space_given_prev3']/max(s['h_space'],1e-12):.3f} | "
                f"{f(s['h1'],3)} |")
    lines.append(row("original", orig))
    for n, m in metas.items():
        lines.append(row(n, m))
    lines += ["", "Word-length distribution (fraction of words with 1..12, 13+ letters):", "",
              "| corpus | " + " | ".join(str(i) for i in range(1, 13)) + " | 13+ |",
              "|---|" + "---|" * 13]
    for n, m in [("original", orig)] + list(metas.items()):
        lines.append(f"| {n} | " + " | ".join(f"{x:.3f}" for x in m["stats"]["word_len_hist"]) + " |")
    # largest unigram changes
    lines += ["", "Largest unigram changes vs original (symbol: original% -> corpus%):", ""]
    for n, m in metas.items():
        u = np.array(m["stats"]["unigram"])
        o = np.argsort(-np.abs(u - u0))[:5]
        lines.append(f"- **{n}**: " + ", ".join(f"`{VOCAB[i]!r}` {100*u0[i]:.3f}->{100*u[i]:.3f}" for i in o))

    lines += ["", "## Targeted statistics", ""]
    pk = ["n_pairs", "mean_line_len", "frac_second_equals_first", "mi_len1_len2", "h_firstbyte2", "mi_word1_firstbyte2"]
    lines += ["### Pair corpora (cross-space utility)", "",
              "| corpus | " + " | ".join(pk) + " | MI sp | MI sp2 |", "|---|" + "---|" * (len(pk) + 2)]
    for n, m in metas.items():
        if n.startswith("pairs"):
            s = m["stats"]
            lines.append(f"| {n} | " + " | ".join(f"{s[k]:.4f}" if isinstance(s[k], float) else f"{s[k]:,}" for k in pk)
                         + f" | {s['mi_byte_across_space']:.4f} | {s['mi_2bytes_across_space']:.4f} |")
    qk = ["frac_stories_with_quotes", "frac_inside", "mi_inside_next", "mi_inside_next_given_prev", "count_straight", "count_x93",
          "h_next_any_quote", "h_next_given_qsym", "h_prev_given_qsym"]
    lines += ["", "### Quote corpora", "",
              "`inside` = parity of quote tokens seen so far in the story. `mi_inside_next_given_prev` = "
              "I(inside; x[t] | x[t-1]) over positions t with x[t], x[t-1] not quotes, in stories containing quotes: the information 'inside quotes' carries about "
              "the next byte beyond the previous byte. `h_next_given_qsym` = H(byte after a quote | which quote "
              "symbol: '\"' or '\\x93'); compare with `h_next_any_quote` (symbol identity ignored).", "",
              "| corpus | " + " | ".join(qk) + " |", "|---|" + "---|" * len(qk)]
    for n, m in [("original", orig)] + list(metas.items()):
        if n.startswith("quote") or n == "original":
            s = m["stats"]
            lines.append(f"| {n} | " + " | ".join(
                (f"{s[k]:.4f}" if isinstance(s[k], float) and s[k] == s[k] else (f"{s[k]:,}" if isinstance(s[k], int) else "-")) if k in s else "-" for k in qk) + " |")
    if "quote_onesym" in metas:
        pr = metas["quote_onesym"]["params"]
        lines += ["", f"quote_onesym open/close labelling: {100*pr['frac_even_paragraph_quotes']:.2f}% of straight "
                      f"quotes sit in paragraphs with an even quote count (labelled by parity); the context rule used "
                      f"for the rest agrees with parity on {100*pr['context_rule_agrees_with_parity']:.2f}% of the "
                      f"even-paragraph quotes."]
    lines += ["", "### Spaces / words / frequency", "",
              "- space_random: targeted stat is `H(sp|3)/H(sp)` (1.0 = spaces unpredictable from the previous 3 "
              "bytes) and `MI sp` (bytes on both sides of a space were adjacent original bytes, so this rises "
              "towards `MI let`-like values instead of dropping).",
              "- word_shuffle: word multiset per sentence, word lengths and within-word bytes are exactly preserved "
              "(identical unigram and word-length histogram); `MI sp`/`MI sp2` show the cross-word dependence removed "
              "(what remains is the punctuation skeleton and capitalisation).",
              "- freq_swap: a bijection, so every conditional entropy is unchanged (`H(x|prev)` identical) while the "
              "unigram of t/v and e/k (and T/V, E/K) is exchanged.", ""]
    lines += ["## Notes and deviations", "",
              "- **Sizes.** Edited corpora keep the original train/val sizes exactly (quote_strip is 0.6% shorter: "
              "quotes removed). Pair corpora are generated to the same byte budget (147.4M / 11.0M bytes; 15.8M "
              "train pairs; train and val pairs are drawn with different seeds from the same train-word inventory).",
              "- **Pair corpora are matched to each other, not to TinyStories.** Lines are `w1 w2\\n` (lowercased "
              "words of <= 7 symbols with train count >= 50, 4,173 words, sampled by token frequency; no "
              "punctuation, so the longest line is 16 bytes). Hence the large unigram L1 vs the original "
              "(space and newline 10.7% each, no punctuation or capitals). Across the four conditions the "
              "unigram, word-length histogram and per-position word marginals agree to sampling noise. In "
              "`pairs_indep` w2 is drawn within the length stratum of w1 (so it differs from rep50/rep100 only "
              "in identity, not length); it therefore keeps I(len1;len2) = 2.44 bits and 0.42 bits of "
              "I(w1; first byte of w2). `pairs_indep0` (fully independent) is the zero-utility control. "
              "Plug-in MI bias for the word table is ~0.005 bits (pairs_indep0 value).",
              "- **quote_onesym was changed** (as anticipated in the brief): TinyStories already writes open and "
              "close with the same straight `\"`, so close quotes were relabelled to the rarest symbol `\\x93`; "
              "its 409 original occurrences (en-dash tails) became `<unk>`. Curly quotes (already distinct) "
              "untouched. Effect: H(next byte | quote symbol) drops 3.47 -> 2.47 bits, H(prev | symbol) 2.38 -> "
              "1.39 bits.",
              "- **quote_strip**: collapse rule documented above; double-space rate essentially "
              "unchanged (4.1e-6 -> 4.6e-6), quote mass spread over the other symbols (+0.6% relative).",
              "- **quote_shuffle** puts quotes inside words (uniform gaps, as specified), which splits ~1% of "
              "words (1-letter fraction 0.041 -> 0.051) and makes the quote byte locally unpredictable. "
              "`quote_shuffle_wb` (quotes next to a random space) is the extra control that keeps quotes at "
              "word boundaries. Both reduce I(inside; next | prev) from 0.050 to 0.002 bits; the residual "
              "is most likely story position (parity is 0 before the first quote, and story openings are formulaic).",
              "- **space_random**: spaces are placed at distinct gaps, so a space is never followed by a space; "
              "that is why H(sp|3)/H(sp) is 0.90 rather than 1.0. `MI sp` rises (0.58 -> 0.98) because the bytes "
              "on both sides of a random space were adjacent in the original text.",
              "- **word_shuffle** keeps capitalisation with the word (a capitalised sentence-initial word moves "
              "mid-sentence), so case no longer marks sentence starts reliably.",
              ""]
    lines += ["## Corpora", ""]
    for n, m in metas.items():
        lines += [f"### {n}", "", m["description"], "",
                  f"params: `{json.dumps(m['params'])}`; build {m['build_seconds']} s", "", "Samples (train):", ""]
        for smp in samples[n]:
            lines += ["```", smp.replace("```", "'''"), "```"]
        lines.append("")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", REPORT)


def restats(name):
    """Recompute the validation stats of a corpus on disk (no rebuild)."""
    p = os.path.join(OUT, f"{name}.npz")
    z = np.load(p)
    meta = json.loads(str(z["meta"]))
    st = base_stats(z["train"])
    st.update(targeted(name, z["train"]))
    meta["stats"] = st
    np.savez(p, train=z["train"], val=z["val"], meta=np.array(json.dumps(meta)))
    print("restats", name, flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--restats" in args:
        os.remove(os.path.join(OUT, "_original_stats.json"))
        for name in [x for x in args if x != "--restats"] or list(CORPORA):
            restats(name)
    elif "--report" not in args:
        for name in (args or list(CORPORA)):
            build(name)
    write_report()
