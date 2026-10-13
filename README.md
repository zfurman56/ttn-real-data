# TTNs on natural data

Tree tensor networks (binary trees, MPS-style chains) trained on TinyStories next-byte prediction and
weight-shared MNIST / Fashion-MNIST classification: capability vs baselines, and learned structure.

- `data.py` downloads and caches datasets into `data/`
- `models.py` TTN / MPS-LM contraction (log domain), `baselines.py` linear / MLP / transformer / CNN
- `train.py '<json cfg>'` trains one run into `results/<name>/`; `run_sweeps.py <group>` runs a sweep group (resumable)
- `ngram.py`, `als.py` baselines; `analysis.py`, `analyze.py` structure analysis -> `report_data.json`
- `export_models.py` + `report/` build the interactive HTML report (`build_report.py`)
- `tests.py` checks contractions against dense brute force

Environment: JAX (CPU, f32), optax, numpy. Model weights (`*.npz`) and datasets are not tracked.
