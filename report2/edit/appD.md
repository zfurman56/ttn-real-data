# Appendix part D: limitations

## Facts (rewrite as a short, plain list; no references to earlier versions)
Small models, one architecture family. Chains up to χ = 256, trees at χ = 32.
Probes decode; they do not show use. A linear probe finding information in the state does not mean the model uses it, and a
probe failing does not mean it is absent (nonlinear codes). Deleting directions in a recurrence compounds; we report fluctuation-only
deletions against random-direction nulls.
Curated examples. Feature pictures show the leading Tucker directions at fixed node positions; other nodes and directions are
in the explorer. Class purity summarises them without hand-picking.
Observational behaviour. The memory-survival split by boundary type conditions on what followed in real text.
Seeds. Three seeds for the χ=128 chain and the MNIST tree; the emergence runs are one seed each.


- Gauge-dependence: the few gauge-dependent results are labelled; everything measured through outputs is gauge-free.
