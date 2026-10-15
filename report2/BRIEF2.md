# Structure report, rewrite — shared brief for analysis agents (round 2)

## Why a rewrite
The user's verdict on the first version: it "mostly focuses on balancedness stuff… little on the interpretability aspect… totally
uncurated". The first brief organised everything by gauge (trained / min-norm / gauge-free); the report became "how unbalanced is
it?". The new report is organised by **what the networks compute**. Gauge appears only where it changes an answer. The criterion for
anything reaching the main body is **information value per minute of reader time**: how important × how easy to convey. A result is
easy to convey when one figure plus one sentence makes it obvious (top-activating examples, a curve that steps, a clean split).

So for every analysis you run, deliver (a) the number, (b) the single best figure idea for it with the default view preset to the
most telling case, and (c) an honest verdict: *headline / supporting / appendix / null*. Nulls are fine and useful — say so plainly;
do not dress them up.

## What we already know (data in report2/data/*.json; see `_notes` lists)
- Chain (uniform MPS LM, χ=64 `txt_mps_chi64_lr0.003_ce`, 1.24 bits/byte; χ=128 `txt_mps_chi128_ce_lr0.001`, 1.10):
  input-leg Tucker vectors sort bytes into classes (vowels vs space/newline/capitals, η² up to 0.60 trained); readout directions
  (continuation bytes vs lowercase; punctuation vs capitals); state Tucker direction in-0 is bimodal: after-space vs inside-word,
  fluctuation-only deletion 0.78 bits vs ~0.1 for random directions; beyond the top two, Tucker state directions ≈ random under
  deletion; memory of a one-letter change shrinks ×0.97 per letter, ×0.53 per space, ×0.50 per newline; behavioural byte families
  (vowels / consonant groups / boundary group). No block structure in the chain. Tucker spectra flat.
- Trees: text byte-pair nodes align with bigram PMI (cos 0.78–0.87 vs 0.36 at init); image level-1 directions are pixel×pixel pair
  filters; class separation rises with height; the MNIST log-loss tree (`img_mnist_sh_chi32_lr0.003_ce`) has a real K=2 Tucker block
  split at every non-root core in the min-norm gauge (≈98% accuracy kept vs 32–68% for random blocks) — **never interpreted**.

## Model facts
- Chain: params emb [73,31], A [χ,32,χ], h0 [χ], B [χ,73]; leaf(x) = [1, emb(x)]; h ← normalise(h · M_x), M_x = Σ_j leaf_j(x) A[:,j,:];
  logits = h B (scaled by exp(lg)). Copy init: A[:,0,:] ≈ I. States at t < 8 are atypical. Helpers: `structure_chain_behaviour.py`
  (chain wrappers, data/byte helpers, quote_state, atlas), `structure_chain_params.py` (cards, deletion tests, leg scores).
- Trees: `structure_trees.py` (load_model, pool_states, part_extremes, part_blocks, block_cluster, replace_core, evaluate, minnorm
  cache via compute_minnorm). Image layout: 32×32 padded, 8×8 grid of 4×4 patches, Z-order tree; text: 16 positions, 15 = most recent.
- Generic: `analysis.load_run(name)`, `run["task"]["evset"]("val"|"test", n)`, `train.metrics`, `gauge.py`.

## Machine rules
- Work ONLY in the local clone `/home/ubuntu/work/ttn-real-data` (never write under /lambda/nfs). Python `~/venvs/ttnrd/bin/python`.
- CPU jobs single-threaded: `JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"`. Respect the worker cap in your prompt (the
  machine is shared with another project). Never set JAX_COMPILATION_CACHE_DIR.
- GPU: only the emergence agent (one process). Set `JAX_DEFAULT_MATMUL_PRECISION=highest` on GPU.
- Longer than a few minutes: `nohup`, log on disk, resumable.
- Edit only the files you own (your new script + your JSON). Do not edit existing structure_*.py / gauge.py / analysis.py /
  models.py / report2 front-end files; import from them.

## Output contract
- Script `interp_<part>.py` with `main()` → `report2/data/interp_<part>.json`: plain lists, floats to 4 s.f., no NaN, ≲ 2 MB,
  `"_meta"` (runs, settings) and `"_notes"` (one-line findings with numbers). Context strings: decode bytes with
  errors="replace" is fine (the build turns U+FFFD into ▯).
- Sanity checks for anything non-trivial; held-out evaluation for every probe (fit on one split, report on another).
- Final message ≤ 30 lines: findings with numbers, a verdict per analysis (headline/supporting/appendix/null) with the figure you
  would draw, anything suspicious, and the JSON schema (keys → shapes).
