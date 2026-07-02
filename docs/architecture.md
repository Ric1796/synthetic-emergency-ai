# Architecture

What the system is made of and how the pieces connect. For *why* each
choice was made, see [methodology.md](methodology.md); for results, see
[experiments.md](experiments.md).

## Module map

```
src/
├── config.py          Central paths, feature/target lists, conformal alphas.
│                       Every other module imports from here instead of
│                       hardcoding paths — this is what lets each stage run
│                       independently of the caller's working directory.
│
├── simulation/         Physics layer (no ML)
│   ├── gpm.py           Production-oriented GPM library: evaluates one real
│   │                     station/locality from lat/lon + source parameters.
│   └── scenario_generator.py
│                        Training-oriented: generates thousands of random
│                        scenarios stratified across 5 severity archetypes.
│                        Same equations as gpm.py, vectorized for bulk
│                        generation instead of single-point evaluation.
│
├── pinn/                Digital twin (supervised + physics-constrained)
│   ├── model.py          5-input -> 3-output MLP (PINNForwardModel).
│   ├── losses.py         Data loss (weighted MSE) + physics loss (shielding
│   │                     monotonicity, wet/dry deposition ratio).
│   └── trainer.py        Loads seed_scenarios.csv, trains, saves
│                          pinn_forward_model.pth + a diagnostic plot.
│
├── gan/                 Synthetic data augmentation
│   ├── generator.py       Latent noise -> full physical scenario vector.
│   ├── discriminator.py   Real vs. generated scorer.
│   ├── conformal.py       Independent certification: an analytical GPM judge
│   │                       (not the PINN) checks every generated sample;
│   │                       conformal calibration sets the acceptance bar.
│   └── trainer.py          Orchestrates GAN training (PINN-guided loss) +
│                            certification, saves gan_certified_scenarios.csv.
│
├── classifier/           NIO forecaster
│   ├── model.py            RandomForest (MultiOutputClassifier) + conformal
│   │                        calibration, alpha set per NIO severity.
│   ├── trainer.py          Loads temporal_scenarios.csv, trains, calibrates,
│   │                        reports F2/recall/precision, saves nio_classifier.pkl.
│   ├── eda.py               Phik + mutual-information analysis on the merged
│   │                         dataset — justifies the feature set trainer.py uses.
│   └── inference.py         Thin loader for production-style single-scenario
│                             prediction (added during repo cleanup, not part
│                             of the original training scripts).
│
├── utils/
│   └── dataset_merge.py    Merges seed + GAN-certified data, re-applies NIO
│                            labels, audits distributional/physical fidelity
│                            (PSI, JSD, Spearman structure, GPM residual).
│
└── pipeline.py            Orchestrates all 5 stages in order, with
                            checkpointing (skips a stage if its output file
                            already exists) and a --force / --desde flag.
```

## Data flow

```
scenario_generator.py --> data/seed_scenarios.csv ------------------+
                      \-> data/temporal_scenarios.csv               |
                                                                     v
                                                        pinn/trainer.py
                                                                     |
                                                     models/pinn_forward_model.pth
                                                                     |
                                                                     v
data/seed_scenarios.csv --------------------------> gan/trainer.py (PINN-guided)
                                                                     |
                                                     gan/conformal.py (GPM-certified)
                                                                     |
                                                     data/gan_certified_scenarios.csv
                                                                     |
data/seed_scenarios.csv -------+                                    |
                                v                                    v
                         utils/dataset_merge.py  <-------------------+
                                |
                         data/merged_training_dataset.csv
                                |
              +-----------------+------------------+
              v                                     v
      classifier/eda.py                   classifier/trainer.py
   (feature justification)         (uses temporal_scenarios.csv directly)
                                             |
                                    models/nio_classifier.pkl
                                    models/conformal_thresholds.json
```

Two independent "judges" appear by design, not by accident:

- The **PINN** guides the GAN during training (soft physics prior).
- The **analytical GPM equations** (`gan/conformal.py::gpm_analitico_np`)
  certify the GAN's output afterward — a judge the GAN was never trained
  against, so it can't have learned to fool it. See methodology.md §6-7 for
  why this separation matters.

## Why a shared `config.py` instead of per-script constants

Every path, feature list and conformal alpha lives in one place. This is
what makes `python -m src.pipeline`, `python -m src.pinn.trainer` and
`python -m src.classifier.trainer` all work regardless of the directory
they're invoked from, and it means a NIO threshold or feature list only
needs to change in one file to propagate everywhere it's used.
