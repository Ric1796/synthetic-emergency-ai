# Methodology

Rationale for the non-obvious technical choices in this pipeline: why a
PINN, why a GAN, why conformal prediction, why these specific metrics and
activation functions. Each section maps to code in `src/`. For what the
system is made of, see [architecture.md](architecture.md); for how it
performed, see [experiments.md](experiments.md).

## 1. Log1p + MinMaxScaler on physical targets (`src/pinn/trainer.py`, `src/gan/trainer.py`)

Dose rate, air activity and ground contamination span several orders of
magnitude (background ≈ 0.18 µSv/h vs. evacuation scenarios > 1,000 µSv/h).
Training directly on raw values lets the loss be dominated by the largest
scenarios and starves gradient signal for the common, low-severity cases.
`log1p` compresses the dynamic range before `MinMaxScaler` puts everything
in `[0, 1]`, so the network sees a comparable gradient magnitude across the
whole severity spectrum. Predictions are inverted with `expm1` before
reporting physical units.

## 2. SiLU activation, not ReLU (`src/pinn/model.py`)

The PINN's physics loss (`src/pinn/losses.py::physics_loss_fn`) computes
`torch.autograd.grad(dosis_pred.sum(), x_tensor, create_graph=True)` — the
gradient of the output with respect to the input — and then backpropagates
*through that gradient* to update the weights. That's a second-order
derivative. ReLU's derivative is a step function (its second derivative is
zero almost everywhere, undefined at the kink), so a ReLU network gives no
usable second-order signal — the physics loss would be blind. SiLU
(`x · sigmoid(x)`) is smooth and infinitely differentiable, so the
second-order gradient is well-behaved.

Two direct consequences visible in the trainer:
- **Low learning rate (5e-4)**: second-order gradients amplify faster than
  first-order ones; the original 2e-3 caused the loss to explode.
- **Gradient clipping (`max_norm=1.0`)**: a safety net against the same
  instability, independent of the LR choice.

## 3. Physics loss terms (`src/pinn/losses.py::physics_loss_fn`)

Two soft constraints are added on top of the data loss, each encoding a
physical law the network has no other way to guarantee:

- **Shielding monotonicity** (`loss_blindaje`): dose must not *increase*
  with concrete thickness. Penalizes `relu(d(dosis)/d(espesor))` — i.e.
  only penalizes positive slopes, leaving the (physically correct)
  negative slope unconstrained.
- **Wet deposition dominance** (`loss_lluvia`): under rain, the
  ground/air activity ratio should not fall far below the expected
  wet-deposition regime. Penalizes violations scaled by the rain flag, so
  it's inactive on dry scenarios.

Both are soft penalties (`lambda_physics = 0.5`), not hard constraints —
the network can still trade off a small physics violation for a better fit
to the data if the data strongly disagrees, which is the right default
when the data itself comes from a (necessarily simplified) physics
simulator.

## 4. Weighted MSE on high-severity targets (`src/pinn/losses.py::weighted_mse_loss`)

Emergency-relevant scenarios (scaled target > 0.5, i.e. the upper half of
the log-compressed range) get 5x the weight in the data loss. Without this,
a network minimizing plain MSE over a dataset stratified towards
background/pre-alert archetypes (65% of `seed_scenarios.csv`, see
`src/simulation/scenario_generator.py::generar_dataset`) would fit the
common case well and the rare, high-consequence case poorly — exactly
backwards from what an emergency-response system needs.

## 5. CosineAnnealingLR over ReduceLROnPlateau

A cosine schedule decays the learning rate smoothly over the full training
run (`T_max=epochs`), rather than dropping it in discrete steps when a
metric plateaus. With a physics loss that produces noisy, non-monotonic
signal (see §2), plateau-based schedulers can trigger a premature drop
from a temporary plateau that isn't a real convergence signal. Cosine
annealing needs no plateau detection and never lets the LR reach exactly
zero (`eta_min=1e-6`), so late-stage training can still make small
corrections.

## 6. GAN certified by an *independent* physical judge (`src/gan/conformal.py`)

The generator is trained with a PINN-consistency loss (`loss_g_phys`) —
during training, it's rewarded for producing outputs the PINN agrees with.
Using the *same* PINN to validate the final synthetic dataset would be
circular: a GAN that has learned to fool the PINN would sail through
its own validator undetected.

Instead, certification uses `gpm_analitico_np` — a direct NumPy
implementation of the analytical GPM equations, independent of both the
GAN and the PINN. A sample is accepted only if it agrees with this
independent judge within a conformal tolerance (§7). This is the same
principle as a held-out test set, applied to generative rather than
predictive validation.

## 7. Conformal prediction instead of a fixed error threshold (`src/gan/conformal.py::calibrate`)

Rather than picking an arbitrary "close enough" cutoff, the acceptance
threshold `q_hat` is calibrated via split conformal prediction: it's the
`(1-α)`-quantile of the judge's own error on a held-out set of *real*
(physics-generated) scenarios the GAN never trained on. This gives a
distribution-free coverage guarantee — at the calibration alpha, roughly
`(1-α)` of genuinely physical scenarios would pass the same check — instead
of a threshold tuned by inspection that could silently drift as the GAN's
output distribution changes.

## 8. Per-NIO conformal alpha, calibrated by severity (`src/config.py::CONFORMAL_ALPHA_BY_NIO`)

The classifier's decision threshold per target is calibrated with inductive
conformal prediction (`src/classifier/model.py::calibrate_conformal`), with
`alpha` set by the operational cost of a false negative for that specific
NIO:

| NIO | alpha | required recall |
|---|---|---|
| Evacuación | 0.01 | ≥ 99% |
| Refugio, Yodo, Fuente | 0.05 | ≥ 95% |
| Alerta Temprana, Alimentos | 0.10 | ≥ 90% |

A missed evacuation call risks lives; a missed food-restriction call is
comparatively recoverable. A single global threshold (e.g. `P ≥ 0.5`) would
implicitly treat every NIO's false negative as equally costly, which is
not true in an emergency-response context.

## 9. F2-score, not accuracy or F1, as the primary classifier metric (`src/classifier/trainer.py`)

F2 (`fbeta_score(beta=2)`) weights recall twice as heavily as precision.
Combined with the conformal thresholds above, this keeps the whole
evaluation loop — training feedback, calibration and reporting — aligned
with the same principle: in this domain, a false alarm costs an
unnecessary precaution; a missed alert costs response time during an
actual emergency. Accuracy would also be misleading here since NIO
positives are rare by construction (severity-stratified but still a
minority class per target).

## 10. PSI and JSD for synthetic-data auditing (`src/utils/dataset_merge.py`)

Before the GAN-certified data is allowed to train the classifier,
`src/utils/dataset_merge.py` runs two distributional checks borrowed from
credit-risk model monitoring:

- **JSD (Jensen-Shannon Divergence)**: symmetric, bounded measure of how
  much the synthetic distribution's *shape* differs from the real one,
  per physical variable.
- **PSI (Population Stability Index)**: measures how much the *population
  mix* has shifted across bins — including an operational-bins variant
  (`_calcular_psi_operativo_dosis`) that bins directly on the NIO
  severity thresholds, so the audit answers the question that actually
  matters: "does the synthetic data over- or under-represent each
  emergency severity tier?", not just "is the distribution similar in
  aggregate?"

A structural check (Spearman correlation difference between real and
synthetic) and a physics fidelity check (comparing GAN dose output against
the theoretical dose from GAN-generated air activity) are also computed, so
the audit catches both distributional drift and physically inconsistent
combinations of variables.

## 11. Train / calibration / test split — three-way, not two-way

Both the GAN (§6-7) and the classifier (§8) use a three-way split rather
than the usual train/test: a held-out **calibration** set is kept separate
from training specifically so conformal calibration is measured on data
the model never optimized against. Calibrating on the training set would
underestimate the true error and produce thresholds that don't hold up
under the coverage guarantee.

## 12. `class_weight='balanced_subsample'` in the RandomForest (`src/classifier/model.py`)

NIO positives are a minority class per target by construction (most
scenarios don't cross evacuation-level thresholds). `balanced_subsample`
reweights classes at each bootstrap sample rather than once globally,
which adapts to the class balance actually present in each tree's
bootstrap draw — a closer match to how MultiOutputClassifier trains one
independent forest per target with potentially different imbalance
ratios.
