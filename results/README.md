# Results layout
One folder per run: `results/<experiment>/<run_id>/` containing
- `config.json`: the exact config, seed, git commit (and whether the tree was dirty), library versions, GPU
- `metrics.json`: final metrics (accuracy, macro-F1, invalid-output rate, per-user scores)
- `predictions.json`: raw model outputs (so any metric can be recomputed)

Rule: never overwrite a run. Re-running creates a new folder.
