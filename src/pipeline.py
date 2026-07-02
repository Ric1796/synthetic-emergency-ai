"""
SINERGEIA RETRAINING PIPELINE ORCHESTRATOR (MLOps v2.0)
=========================================================
Automates the full retraining cycle in 5 steps:

  1. src.simulation.scenario_generator  -> seed dataset (GAN) + temporal dataset (classifier)
  2. src.pinn.trainer                   -> trains the PINN (physical validator for the GAN)
  3. src.gan.trainer                    -> GAN generates conformal-certified synthetic data
  4. src.utils.dataset_merge            -> merges seed+synthetic and audits quality
  5. src.classifier.trainer             -> temporal multi-NIO classifier (all NIOs, 30/60 min)

Produced files:
  data/seed_scenarios.csv           <- physical seed (GPM, for the GAN)
  data/temporal_scenarios.csv       <- temporal dataset (for the classifier)
  data/gan_certified_scenarios.csv  <- GAN data validated by conformal prediction
  data/merged_training_dataset.csv  <- full audited merge
  models/pinn_forward_model.pth     <- PINN (physical validator)
  models/nio_classifier.pkl         <- predictive classifier
  models/conformal_thresholds.json  <- per-severity NIO thresholds

Usage:
  python -m src.pipeline             # skips steps whose checkpoint already exists
  python -m src.pipeline --force     # forces re-running every step
  python -m src.pipeline --desde 3   # starts at step 3 (useful after a failure)
"""

import argparse
import os
import subprocess
import sys
import time

from src.config import (
    CONFORMAL_THRESHOLDS_PATH,
    DATA_DIR,
    FIGURES_DIR,
    GAN_CERTIFIED_SCENARIOS_CSV,
    MERGED_TRAINING_DATASET_CSV,
    MODELS_DIR,
    NIO_CLASSIFIER_PATH,
    PINN_FORWARD_MODEL_PATH,
    PROJECT_ROOT,
    SEED_SCENARIOS_CSV,
)

# Plots produced by each step -> opened automatically when it finishes
_PLOTS = {
    2: ['pinn_training_evaluation.png'],
    3: ['gan_training_metrics.png', 'gan_scenario_analysis.png', 'gan_conformal_trust_dashboard.png'],
    4: ['dataset_audit_summary.png'],
    5: ['classifier_temporal_results.png'],
}

# File whose existence certifies the step completed successfully
_CHECKPOINTS = {
    1: SEED_SCENARIOS_CSV,
    2: PINN_FORWARD_MODEL_PATH,
    3: GAN_CERTIFIED_SCENARIOS_CSV,
    4: MERGED_TRAINING_DATASET_CSV,
    5: NIO_CLASSIFIER_PATH,
}

PASOS = [
    (1, 'src.simulation.scenario_generator',
        '[1/5] Datasets semilla (GAN) y temporal (clasificador)'),
    (2, 'src.pinn.trainer',
        '[2/5] Entrenamiento de la PINN (validador fisico)'),
    (3, 'src.gan.trainer',
        '[3/5] GAN + Conformal Predictions (datos sinteticos)'),
    (4, 'src.utils.dataset_merge',
        '[4/5] Fusion seed + sintetico y auditoria de calidad'),
    (5, 'src.classifier.trainer',
        '[5/5] Clasificador temporal Multi-NIO (30 y 60 min)'),
]


def run_step(module: str, description: str) -> bool:
    """Runs a pipeline step as a module (python -m module) from PROJECT_ROOT."""
    sep = "-" * 62
    print(f"\n{sep}")
    print(f"  {description}")
    print(f"  python -m {module}")
    print(sep)
    t0 = time.time()
    try:
        subprocess.run(
            [sys.executable, '-m', module],
            cwd=PROJECT_ROOT,
            check=True,
        )
        print(f"  [OK] Paso completado en {time.time() - t0:.1f} s")
        return True
    except subprocess.CalledProcessError as e:
        print(f"  [ERR] Error: {e}")
        return False


def abrir_plots(num_paso: int) -> None:
    """Opens the plots produced by the given step in the OS viewer."""
    nombres = _PLOTS.get(num_paso, [])
    if not nombres:
        return
    print(f"\n  Resultados del aprendizaje (paso {num_paso}):")
    for nombre in nombres:
        ruta = os.path.join(FIGURES_DIR, nombre)
        if os.path.exists(ruta):
            print(f"    {nombre}")
            try:
                if sys.platform == 'win32':
                    os.startfile(ruta)
                elif sys.platform == 'darwin':
                    subprocess.run(['open', ruta])
                else:
                    subprocess.run(['xdg-open', ruta])
            except Exception as e:
                print(f"    (No se pudo abrir automaticamente: {e})")
                print(f"    Ruta: {ruta}")
        else:
            print(f"    No encontrado: {nombre}")


def main():
    parser = argparse.ArgumentParser(
        description='Pipeline de reentrenamiento completo SINERGEIA'
    )
    parser.add_argument(
        '--force', action='store_true',
        help='Fuerza la reejecucion de todos los pasos aunque existan checkpoints'
    )
    parser.add_argument(
        '--desde', type=int, default=1, metavar='N',
        help='Empieza desde el paso N (1-5). Util para reanudar tras un fallo.'
    )
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("\n" + "=" * 62)
    print("    SINERGEIA - PIPELINE DE REENTRENAMIENTO COMPLETO")
    print("=" * 62)
    if args.force:
        print("  Modo FORCE activado: se regeneran todos los artefactos.")
    if args.desde > 1:
        print(f"  Reanudando desde el paso {args.desde}.")
    t_total = time.time()

    for num, module, desc in PASOS:
        if num < args.desde:
            continue

        checkpoint = _CHECKPOINTS[num]
        if not args.force and os.path.exists(checkpoint):
            print(f"\n  >>  Paso {num} omitido - checkpoint encontrado:")
            print(f"     {os.path.basename(checkpoint)}")
            print(f"     (usa --force para regenerar)")
            continue

        if not run_step(module, desc):
            print(f"\n  Pipeline abortado en el paso {num}.")
            print(f"  Reanuda con:  python -m src.pipeline --desde {num}")
            sys.exit(1)

        abrir_plots(num)

    elapsed = (time.time() - t_total) / 60
    print("\n" + "=" * 62)
    print("    PIPELINE COMPLETADO CON EXITO")
    print(f"    Tiempo total: {elapsed:.1f} min")
    print("=" * 62)
    print(f"  Datasets -> {DATA_DIR}")
    print(f"  Modelos  -> {MODELS_DIR}")
    print()


if __name__ == '__main__':
    main()
