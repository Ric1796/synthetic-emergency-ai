# Experiments

Full numeric results from `python -m src.pipeline --force` (all 5 stages
regenerated from scratch, ~4 minutes on CPU). The README shows the
headline figures with plots; this is the complete breakdown. For why each
metric was chosen, see [methodology.md](methodology.md).

## 1. PINN digital twin

Early stopping triggered at epoch 914 (patience of 300 epochs with no
improvement on the combined data+physics loss). Best balanced loss:
**0.0244**.

The physics loss (shielding monotonicity + wet/dry deposition ratio)
stabilizes near 0 within the first 200 epochs but shows intermittent spikes
throughout training — expected from the second-order autograd term (see
methodology.md §2), and not a sign of divergence since the checkpoint
saved is always the best-so-far, not the final epoch.

See `figures/pinn_training_evaluation.png`.

## 2. GAN + conformal certification

Calibrated on a held-out 20% of `seed_scenarios.csv` (2,000 scenarios, never
seen by GAN or PINN training) at α=5%:

| Metric | Value |
|---|---|
| Scenarios generated | 10,000 |
| Accepted (physically consistent) | 9,127 (91.3%) |
| Rejected ("hallucinated") | 873 (8.7%) |
| q_hat (log-dose tolerance) | 4.388 |

See `figures/gan_training_metrics.png`, `figures/gan_scenario_analysis.png`,
`figures/gan_conformal_trust_dashboard.png`.

## 3. Synthetic dataset audit

Comparing `seed_scenarios.csv` (10,000, physics-only) against
`gan_certified_scenarios.csv` (9,127, GAN + conformal-certified):

| Check | Value | Reading |
|---|---|---|
| JSD, dose distribution (global) | 0.098 | shape similarity, dose only |
| PSI, dose (continuous bins) | 0.005 | negligible drift |
| PSI, dose (operational NIO bins) | 0.027 | negligible drift |
| **PSI, average across all 5 physical vars** | **0.102** | at the "moderate drift" boundary (convention: <0.1 none, 0.1–0.25 moderate, >0.25 significant) |
| — PSI, distancia_m | 0.141 | moderate |
| — PSI, viento_u_ms | 0.202 | moderate, close to the significant-drift boundary |
| — PSI, Q_emision_Bq_s | 0.090 | low |
| — PSI, tasa_dosis_uSv_h | 0.005 | negligible |
| Physical fidelity (GAN dose vs. theoretical dose from GAN air activity) | 97.1% | high |
| Structural fidelity (mean abs. Spearman correlation diff.) | 0.088 | low-moderate |

**Reading this table**: the GAN's *output* (dose, the thing conformal
certification directly checks) matches the real distribution closely. The
*input* marginals it learned — particularly wind speed and distance — drift
moderately from the real, archetype-stratified sampling scheme. Nothing in
the GAN's training objective constrains input marginals directly, only the
physical output via the conformal judge (methodology.md §6-7), so this
gap is expected rather than a defect, but it's real and worth stating
plainly rather than only quoting the flattering dose-specific PSI.

An earlier version of the dose-vs-distance diagnostic plot fit its
regression line in linear space (dose spans ~8 orders of magnitude) and
displayed it on a log axis — this made the real/synthetic curves look
divergent, an artifact of a few extreme points dominating an OLS fit. Fixed
to fit in log space; see `figures/dataset_audit_summary.png` (bottom-left
panel) and methodology.md.

## 4. NIO classifier

Trained on `temporal_scenarios.csv` (20,000 scenarios; 14,000 train / 3,000
calibration / 3,000 test).

| Target | Recall | Precision | F2 | Conformal threshold (P ≥) |
|---|---|---|---|---|
| NIO_Alerta_Temprana_30min | 97.63% | 97.52% | 97.61% | 0.883 |
| NIO_Alerta_Temprana_60min | 97.82% | 97.54% | 97.76% | 0.877 |
| NIO_Refugio_30min | 96.94% | 93.20% | 96.17% | 0.598 |
| NIO_Refugio_60min | 96.86% | 93.13% | 96.09% | 0.597 |
| NIO_Evacuacion_30min | 97.95% | 89.81% | 96.21% | 0.282 |
| NIO_Evacuacion_60min | 97.74% | 90.07% | 96.10% | 0.284 |
| NIO_Yodo_30min | 98.19% | 96.69% | 97.89% | 0.755 |
| NIO_Yodo_60min | 98.26% | 96.82% | 97.97% | 0.758 |
| NIO_Alimentos_30min | 96.76% | 97.15% | 96.84% | 0.797 |
| NIO_Alimentos_60min | 96.48% | 97.22% | 96.63% | 0.716 |
| NIO_Fuente | 99.14% | 87.05% | 96.46% | 0.774 |

All 11 targets clear the F2 ≥ 0.75 bar the training script flags as "OK".
Note the conformal threshold for Evacuación (0.28) is far lower than for
Alerta_Temprana (0.88) — exactly the intended effect of the per-severity
alpha (methodology.md §8): the model is tuned to flag evacuation-level risk
on much weaker evidence, trading precision for the recall guarantee that
scenario's cost profile demands.

See `figures/classifier_temporal_results.png` (F2 by NIO, feature
importance, SHAP panel).

## Reproducing these numbers

```bash
python -m venv .venv && .venv/Scripts/activate  # or source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline --force
```

Note: `scenario_generator.py` fixes its NumPy seed (42), so
`seed_scenarios.csv` and `temporal_scenarios.csv` are reproduced exactly.
GAN and PINN training are not seeded, so exact loss curves and the GAN
acceptance rate will vary slightly run to run; the classifier metrics above
should reproduce within a point or two.
