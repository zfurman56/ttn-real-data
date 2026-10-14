# Structure report — shared brief for analysis agents

Goal: a second interactive report on the **internal structure of the trained tensor networks** from report 1 (TinyStories next-byte
models and (Fashion-)MNIST trees). Dead-simple analyses first; every analysis should feed one interactive view.

## Framing (from the user — follow exactly)
1. **Primary object = the networks as trained, in the gauge training left them in.** "Singular values" means **Tucker (mode-n
   unfolding) singular values / vectors of each trained 3-tensor core** — never singular values of matrix slices.
2. **Secondary = the balanced (minimum-norm) gauge**: the point of the gauge orbit with least total parameter norm. Use `gauge.py`
   (`min_norm_chain`, `min_norm_tree`; verified: function unchanged to ~1e-5, idempotent). Report how far the trained model is
   from it (norm ratio, per-bond imbalance) and how spectra differ there. First numbers: trained/min-norm norm² ratio is 13× (χ=64
   chain), 29× (χ=32 balanced text tree), 15× (χ=32 MNIST tree).
3. **Gauge-free invariants only as cross-checks** (eigenvalues of per-byte transfer matrices, Hankel spectra, effects measured
   through the outputs). Label every number: trained gauge / min-norm gauge / gauge-free.

## Model facts
- Shared-core chain (uniform MPS LM), `models.py:init_mpslm/mpslm_apply`: params emb [73,31], A [χ,32,χ], h0 [χ], B [χ,73];
  leaf(x) = [1, emb(x)]; state update h ← normalise(h · M_x), M_x = Σ_j leaf_j(x) A[:, j, :]; logits = (h B)·exp(lg) where lg
  accumulates the dropped log-norms (and leaf norms). Copy init: A[:,0,:] ≈ I, A[0,j,j] = 1, h0 = e₀.
- Trees (`models.py:init_ttn/contract`): cores per height stage, shape (n_nodes, χ, χ, c_out) or shared (χ, χ, c_out); leaf
  state [1, emb-part] when `const`; image leaf map emb [17, χ-1] (shared) applied to [1, 4×4 patch]/‖·‖.
- Load any run: `analysis.load_run(name)` → dict(p, cfg, task, predict, tree). Eval sets: `run["task"]["evset"]("val"|"test", n)`.
  Metrics: `train.metrics(F, y, C, kind=train.out_kind(cfg))` (bits per byte = `bpb`). Step-0 params: rebuild with
  `train.build_model(cfg, task, jax.random.split(jax.random.PRNGKey(cfg["seed"]))[0])` (see `analyze.py:untrained_analysis`).
- Pitfalls: softmax shift (B ↦ B + c1ᵀ is invisible → centre logits / B rows across classes before interpreting output
  directions; include that shift when computing the min-norm gauge of log-loss models); the constant channel dominates uncentred
  statistics (report centred versions too); states at positions t < 8 are atypical (start from h0 = e₀); log-domain scale is
  carried separately in lg.

## Machine rules (the shared NFS mount hung once and forced a reboot)
- Work ONLY in the local clone `/home/ubuntu/work/ttn-real-data` (never write to /lambda/nfs/...). Python: `~/venvs/ttnrd/bin/python`.
- CPU jobs single-threaded: `JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"`; respect your worker cap (in your prompt).
- GPU: only the emergence agent may use it (one process at a time). Others: CPU. For linear algebra precision on GPU set
  `JAX_DEFAULT_MATMUL_PRECISION=highest`.
- Anything longer than a few minutes: `nohup` with a log on disk, resumable (skip outputs that already exist).
- Edit only the files you own (listed in your prompt). Don't edit gauge.py, analysis.py, models.py; if you find a bug there, report it.

## Output contract
- Your module `structure_<part>.py` (functions + a `main()` that writes `report2/data/<part>.json`). JSON: plain lists, floats
  rounded to 4 significant digits, no NaN, keep each file ≲ 3 MB. Include a top-level `"_meta"` with run names and settings, and a
  `"_notes"` list of one-line findings with numbers (these feed the narrative).
- Sanity tests for anything non-trivial (e.g. reconstructing a core from its Tucker factors, a projected model matching the
  unprojected one at full rank).
- Final message: ≤ 25 lines — what you computed, the 5–8 most interesting findings with numbers (say which gauge), anything
  surprising or suspicious, and the JSON schema (keys → shapes).
