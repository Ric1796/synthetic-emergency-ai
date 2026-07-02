"""Central paths and shared feature/target definitions for the pipeline."""

import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'figures')

# --- Dataset files (data/) ---
SEED_SCENARIOS_CSV = os.path.join(DATA_DIR, 'seed_scenarios.csv')
TEMPORAL_SCENARIOS_CSV = os.path.join(DATA_DIR, 'temporal_scenarios.csv')
GAN_CERTIFIED_SCENARIOS_CSV = os.path.join(DATA_DIR, 'gan_certified_scenarios.csv')
MERGED_TRAINING_DATASET_CSV = os.path.join(DATA_DIR, 'merged_training_dataset.csv')

# --- Model artifacts (models/) ---
PINN_FORWARD_MODEL_PATH = os.path.join(MODELS_DIR, 'pinn_forward_model.pth')
NIO_CLASSIFIER_PATH = os.path.join(MODELS_DIR, 'nio_classifier.pkl')
CONFORMAL_THRESHOLDS_PATH = os.path.join(MODELS_DIR, 'conformal_thresholds.json')

# --- PINN / GAN physical feature set (5 inputs -> 3 physical outputs) ---
PHYSICAL_FEATURES = ['espesor_cm', 'distancia_m', 'viento_u_ms', 'lluvia', 'Q_emision_Bq_s']
PHYSICAL_TARGETS = ['tasa_dosis_uSv_h', 'actividad_aire_Bq_m3', 'contam_suelo_Bq_m2']

# --- Classifier feature set (production-observable only: no Q, no H) ---
CLASSIFIER_FEATURES = [
    'dosis_actual_uSv_h',
    'eta_restante_min',
    'viento_u_ms',
    'clase_estabilidad',
    'hora_del_dia',
    'distancia_m',
    'espesor_cm',
    'lluvia',
]

NIO_LEVELS = [
    'NIO_Alerta_Temprana',
    'NIO_Refugio',
    'NIO_Evacuacion',
    'NIO_Yodo',
    'NIO_Alimentos',
]
FORECAST_HORIZONS_MIN = [30, 60]

CLASSIFIER_TEMPORAL_TARGETS = [f'{nio}_{h}min' for nio in NIO_LEVELS for h in FORECAST_HORIZONS_MIN]
CLASSIFIER_STATIC_TARGET = 'NIO_Fuente'
CLASSIFIER_ALL_TARGETS = CLASSIFIER_TEMPORAL_TARGETS + [CLASSIFIER_STATIC_TARGET]

# Conformal alpha per NIO severity: stricter (lower alpha = higher required
# recall) the higher the human cost of a false negative.
CONFORMAL_ALPHA_BY_NIO = {
    'NIO_Evacuacion': 0.01,
    'NIO_Refugio': 0.05,
    'NIO_Yodo': 0.05,
    'NIO_Fuente': 0.05,
    'NIO_Alerta_Temprana': 0.10,
    'NIO_Alimentos': 0.10,
}


def conformal_alpha_for(target: str) -> float:
    """Returns the conformal alpha for a target based on which NIO it belongs to."""
    for nio, alpha in CONFORMAL_ALPHA_BY_NIO.items():
        if nio in target:
            return alpha
    return 0.10
