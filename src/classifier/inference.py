"""
Minimal inference wrapper around the trained classifier + its conformal
thresholds. Not part of the original training scripts — added so the
classifier artifacts (nio_classifier.pkl, conformal_thresholds.json) are
usable outside of the training pipeline.
"""

import json

import joblib
import pandas as pd

from src.config import CLASSIFIER_ALL_TARGETS, CLASSIFIER_FEATURES, CONFORMAL_THRESHOLDS_PATH, NIO_CLASSIFIER_PATH


def load_classifier():
    """Loads the trained MultiOutputClassifier and its conformal thresholds."""
    model = joblib.load(NIO_CLASSIFIER_PATH)
    with open(CONFORMAL_THRESHOLDS_PATH) as f:
        thresholds = json.load(f)
    return model, thresholds


def predict(model, thresholds: dict, scenario: dict) -> dict:
    """
    Predicts NIO exceedance for a single production scenario.

    Parameters
    ----------
    scenario : dict with keys matching CLASSIFIER_FEATURES (dosis_actual_uSv_h,
        eta_restante_min, viento_u_ms, clase_estabilidad, hora_del_dia,
        distancia_m, espesor_cm, lluvia)

    Returns
    -------
    dict[target] -> (probability, exceeds_threshold: bool)
    """
    X = pd.DataFrame([scenario])[CLASSIFIER_FEATURES]
    probs = model.predict_proba(X)

    result = {}
    for i, target in enumerate(CLASSIFIER_ALL_TARGETS):
        p_pos = float(probs[i][0, 1])
        result[target] = {
            'probability': p_pos,
            'exceeds': p_pos >= thresholds[target],
        }
    return result
