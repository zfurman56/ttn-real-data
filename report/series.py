"""Which runs make up each plotted series (best learning rate picked on validation)."""


def _best(d, names, key):
    rs = [(n, d["runs"][n]) for n in names if n in d["runs"]]
    if not rs:
        return None
    if key == "acc":
        return max(rs, key=lambda t: t[1]["final"]["val"]["acc"])[0]
    return min(rs, key=lambda t: t[1]["final"]["val"].get(key, 9e9))[0]


def select(d):
    R = d["runs"]
    ce = lambda names: _best(d, names, "bpb")
    ms = lambda names: _best(d, names, "brier")
    lrs = ("0.001", "0.003", "0.01")
    text = {
        "ce": [
            ("Shared-core chain (uniform MPS)", "s1", [ce([f"txt_mps_chi{c}_lr{lr}_ce" for lr in lrs] + [f"txt_mps_chi{c}_ce_lr{lr}" for lr in lrs]) for c in (32, 64, 128, 256)]),
            ("Chain tree, separate core per position", "s5", [f"txt_chain_chi{c}_lr0.003_ce" for c in (8, 16, 32, 64)]),
            ("Balanced tree", "s4", [f"txt_chi{c}_lr0.003_ce" for c in (4, 8, 16, 32, 64)]),
            ("Byte n-gram (Witten–Bell)", "s2", [f"ngram_K{k}" for k in range(1, 9)]),
            ("MLP", "s3", [ce([f"tb_mlp_h{h}_lr{lr}_ce" for lr in lrs]) for h in (256, 1024, 4096)]),
            ("Transformer (2 layers)", "s7", [ce([f"tb_tf_d{dd}_L2_lr{lr}_ce" for lr in lrs]) for dd in (64, 128)]),
            ("Linear", "ref", [ce([f"tb_linear_lr{lr}_ce" for lr in lrs])]),
        ],
        "mse": [
            ("Shared-core chain (uniform MPS)", "s1", ["txt_mps_chi32", "txt_mps_chi64", "txt_mps_chi128", "ex2_mps_chi256"]),
            ("Chain tree, separate core per position", "s5", [f"txt_chain_chi{c}_lr0.003" for c in (8, 16, 32, 64)]),
            ("Balanced tree", "s4", [ms([f"txt_chi{c}_lr{lr}" for lr in lrs]) for c in (4, 8, 16, 32, 64)]),
            ("Byte n-gram (Witten–Bell)", "s2", [f"ngram_K{k}" for k in range(1, 9)]),
            ("MLP", "s3", [ms([f"tb_mlp_h{h}_lr{lr}" for lr in lrs]) for h in (256, 1024, 4096)]),
            ("Transformer (2 layers)", "s7", [ms([f"tb_tf_d{dd}_L2_lr{lr}" for lr in lrs]) for dd in (64, 128)]),
            ("Linear", "ref", [ms([f"tb_linear_lr{lr}" for lr in lrs])]),
        ],
    }
    ce = lambda names: _best(d, names, "acc")  # images: pick the learning rate by validation accuracy
    img = {}
    for ds in ("mnist", "fashion"):
        img[ds] = [
            ("TTN shared, squared loss", "s1", {}, [f"img_{ds}_sh_chi{c}_lr0.003" for c in (16, 32)]),
            ("TTN shared, log-loss", "s4", {}, [ce([f"img_{ds}_sh_chi{c}_lr{lr}_ce" for lr in lrs]) for c in (4, 8, 16, 32, 64)]),
            ("TTN shared, log-loss, early stop (4k steps)", "s4", {"dash": "5 4", "hollow": True}, [f"img_{ds}_sh_chi{c}_lr0.003_4k_ce" for c in (4, 8, 16, 32, 64)]),
            ("TTN unshared, log-loss", "s5", {"dash": "2 3"}, [f"img_{ds}_un_chi{c}_lr0.003_ce" for c in (8, 16, 32)]),
            ("MLP", "s3", {}, [ce([f"ib_{ds}_mlp_h{h}_lr{lr}_ce" for lr in lrs]) for h in (128, 512, 2048)]),
            ("CNN", "s2", {}, [ce([f"ib_{ds}_cnn_c{c}_lr{lr}_ce" for lr in lrs]) for c in (8, 16, 32)]),
            ("Linear", "ref", {}, [ce([f"ib_{ds}_linear_lr{lr}_ce" for lr in lrs])]),
        ]
    clean = lambda L: [n for n in L if n and n in R]
    return {"text": {k: [{"name": a, "color": c, "runs": clean(L)} for a, c, L in v] for k, v in text.items()},
            "img": {ds: [{"name": a, "color": c, **ex, "runs": clean(L)} for a, c, ex, L in v] for ds, v in img.items()}}
