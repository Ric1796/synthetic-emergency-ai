# Future work

None of this is built yet. Listed here rather than as empty folders in
`src/` — an empty `src/llm/` or `src/deployment/` would claim more than
exists; this file says the same thing honestly.

## Near-term, well-scoped

- **Explainability + LLM incident reports.** The pipeline diagram in the
  README already names this as the natural next stage: take a classifier
  prediction + its SHAP attribution + the conformal threshold that fired,
  and generate a short natural-language incident brief (which NIO, which
  horizon, which features drove it, how confident). This is a templating /
  prompt-engineering task on top of artifacts the pipeline already produces
  (`models/nio_classifier.pkl`'s SHAP values, `conformal_thresholds.json`)
  — no new modeling required.
- **CI pipeline.** No automated testing or retraining trigger exists today.
  A GitHub Actions workflow that runs `python -m src.pipeline` on a
  schedule or on `src/simulation/` changes, plus a smoke test that each
  module's `train()`/`generar_dataset()` entrypoint runs without error,
  would be a reasonable first step — genuinely useful, not just a badge.
- **Seed the GAN/PINN training runs.** `src/simulation/scenario_generator.py`
  fixes its NumPy seed so the datasets are reproducible; `src/pinn/trainer.py`
  and `src/gan/trainer.py` don't fix a torch seed, so exact loss curves and
  the GAN's conformal acceptance rate vary run to run (see
  experiments.md). Worth fixing for reproducible experiment comparisons.
- **Narrow the input-marginal drift.** experiments.md §3 shows wind speed
  and distance marginals drifting moderately (PSI ≈ 0.14–0.20) between the
  real seed data and the GAN's certified output, even though the dose
  output matches closely. Adding an explicit marginal-matching term to the
  GAN loss (or stratifying the noise prior by archetype, mirroring
  `scenario_generator.py`'s severity strata) is a concrete way to close
  that gap.

## Longer-term

- **Source-term inverse estimation.** The PINN (`models/pinn_forward_model.pth`)
  is a differentiable surrogate for the GPM forward model. Gradient-based
  inversion — given multi-station dose readings, estimate the release rate
  Q, height H and position — is a substantially different problem
  (optimization over inputs instead of prediction over outputs) that reuses
  this same artifact.
- **Cloud deployment.** Serving `nio_classifier.pkl` + `conformal_thresholds.json`
  behind an API (e.g. on Azure) for real-time inference from live station
  readings. Out of scope until there's an actual production consumer for
  it — building it speculatively now would be infrastructure with no load,
  not a demonstrated capability.
- **Model card / experiment tracking.** As the pipeline gets re-run with
  different seeds or hyperparameters, `docs/experiments.md` will need to
  become either versioned per-run or replaced with a proper experiment
  tracker (MLflow, Weights & Biases) if the project grows past a small
  number of manually-recorded runs.
