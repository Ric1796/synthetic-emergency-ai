"""
Trains the temporal multi-label NIO classifier: predicts whether NIO
thresholds will be exceeded in the next 30 and 60 minutes, using only
variables observable in production (no Q, no H).
"""

import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.classifier.model import build_model, calibrate_conformal
from src.config import (
    CLASSIFIER_ALL_TARGETS,
    CLASSIFIER_FEATURES,
    CONFORMAL_THRESHOLDS_PATH,
    FIGURES_DIR,
    NIO_CLASSIFIER_PATH,
    NIO_LEVELS,
    TEMPORAL_SCENARIOS_CSV,
)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[WARN] shap no instalado - panel SHAP omitido. pip install shap")


def _load_or_generate_dataset() -> pd.DataFrame:
    if not os.path.exists(TEMPORAL_SCENARIOS_CSV):
        print(f"[INFO] Dataset temporal no encontrado. Generando en {TEMPORAL_SCENARIOS_CSV}...")
        from src.simulation.scenario_generator import generar_dataset_temporal
        os.makedirs(os.path.dirname(TEMPORAL_SCENARIOS_CSV), exist_ok=True)
        df = generar_dataset_temporal(n=20_000, seed=42)
        df.to_csv(TEMPORAL_SCENARIOS_CSV, index=False)
        print(f"[OK]  Dataset generado: {len(df):,} escenarios.")
    return pd.read_csv(TEMPORAL_SCENARIOS_CSV)


def train() -> None:
    os.makedirs(os.path.dirname(NIO_CLASSIFIER_PATH), exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # 1. Dataset
    print("[1/4] Cargando dataset temporal...")
    df = _load_or_generate_dataset()
    df.columns = df.columns.str.strip()

    X = df[CLASSIFIER_FEATURES]
    y = df[CLASSIFIER_ALL_TARGETS]

    # 70 / 15 / 15 split
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_tmp, y_tmp, test_size=0.15 / 0.85, random_state=42
    )
    print(f"     Train: {len(X_train):,} | Cal: {len(X_cal):,} | Test: {len(X_test):,}")
    print(f"     Features: {CLASSIFIER_FEATURES}")
    print(f"     Targets ({len(CLASSIFIER_ALL_TARGETS)}): {CLASSIFIER_ALL_TARGETS}")

    print("\n     Prevalencia de positivos en train:")
    for t in CLASSIFIER_ALL_TARGETS:
        print(f"       {t:<35}: {y_train[t].mean():.1%}")

    # 2. Training
    print(f"\n[2/4] Entrenando clasificador ({len(CLASSIFIER_ALL_TARGETS)} targets, {len(CLASSIFIER_FEATURES)} features)...")
    model = build_model()
    model.fit(X_train, y_train)

    # 3. Conformal calibration
    print("[3/4] Calibrando umbrales conformales (cobertura variable por gravedad NIO)...")
    thresholds = calibrate_conformal(model, X_cal, y_cal)
    with open(CONFORMAL_THRESHOLDS_PATH, 'w') as f:
        json.dump(thresholds, f, indent=2)
    print(f"      Guardados en: {CONFORMAL_THRESHOLDS_PATH}")
    for t in CLASSIFIER_ALL_TARGETS:
        print(f"        {t:<35}: P >= {thresholds[t]:.3f}")

    # 4. Metrics
    y_pred = model.predict(X_test)
    recalls    = [recall_score   (y_test[t], y_pred[:, i], zero_division=0) for i, t in enumerate(CLASSIFIER_ALL_TARGETS)]
    precisions = [precision_score(y_test[t], y_pred[:, i], zero_division=0) for i, t in enumerate(CLASSIFIER_ALL_TARGETS)]
    f2s        = [fbeta_score    (y_test[t], y_pred[:, i], beta=2,          zero_division=0) for i, t in enumerate(CLASSIFIER_ALL_TARGETS)]

    print("\n" + "=" * 70)
    print("         INFORME DE CALIDAD - Clasificador Temporal SINERGEIA")
    print("=" * 70)
    print(f"{'Target':<35} {'Recall':>8} {'Precision':>10} {'F2':>8}  Nota")
    print("-" * 70)
    for t, rec, prec, f2 in zip(CLASSIFIER_ALL_TARGETS, recalls, precisions, f2s):
        nota = "OK" if f2 >= 0.75 else "REVISAR"
        print(f"{t:<35} {rec:>8.2%} {prec:>10.2%} {f2:>8.2%}  {nota}")
    print("=" * 70)

    # 5. Plots
    _plot_results(model, X_test, y_test, y_pred, f2s)

    # 6. Save model
    joblib.dump(model, NIO_CLASSIFIER_PATH)
    print(f"[4/4] Modelo guardado en: {NIO_CLASSIFIER_PATH}")


def _plot_results(model, X_test, y_test, y_pred, f2s):
    n_panels = 3 if SHAP_AVAILABLE else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(9 * n_panels, 7))
    fig.suptitle(
        'Clasificador Temporal SINERGEIA — Todos los NIOs (30 y 60 min)\n'
        'Features: solo observables en produccion',
        fontsize=12, fontweight='bold',
    )

    # Panel 1: F2-score per target, grouped by NIO
    ax = axes[0]
    x_pos = np.arange(len(NIO_LEVELS))
    ancho = 0.25
    f2_30 = [f2s[i * 2]     for i in range(len(NIO_LEVELS))]
    f2_60 = [f2s[i * 2 + 1] for i in range(len(NIO_LEVELS))]
    f2_fuente = f2s[-1]

    nios_short = [n.replace('NIO_', '') for n in NIO_LEVELS]
    ax.bar(x_pos - ancho / 2, f2_30, ancho, label='F2 — 30 min', color='#3498db', alpha=0.85)
    ax.bar(x_pos + ancho / 2, f2_60, ancho, label='F2 — 60 min', color='#e74c3c', alpha=0.85)
    ax.axhline(0.75, color='gray', linestyle='--', linewidth=0.9, label='Umbral 75%')
    ax.bar(len(NIO_LEVELS), f2_fuente, ancho, color='#9b59b6', alpha=0.85, label='F2 — Fuente')
    ax.set_xticks(list(x_pos) + [len(NIO_LEVELS)])
    ax.set_xticklabels(nios_short + ['Fuente'], rotation=20, ha='right')
    ax.set_ylim(0, 1.1); ax.set_ylabel('F2-Score (beta=2)')
    ax.set_title('F2-Score por NIO y Horizonte\n(prioriza recall sobre precision)')
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3)
    for xi, (f30, f60) in enumerate(zip(f2_30, f2_60)):
        ax.text(xi - ancho / 2, f30 + 0.02, f'{f30:.0%}', ha='center', fontsize=7)
        ax.text(xi + ancho / 2, f60 + 0.02, f'{f60:.0%}', ha='center', fontsize=7)
    ax.text(len(NIO_LEVELS), f2_fuente + 0.02, f'{f2_fuente:.0%}', ha='center', fontsize=7)

    # Panel 2: feature importance (mean across all estimators)
    ax2 = axes[1]
    importancias = np.mean([est.feature_importances_ for est in model.estimators_], axis=0)
    colores_imp = ['#e74c3c' if imp == importancias.max() else '#3498db' for imp in importancias]
    bars = ax2.barh(CLASSIFIER_FEATURES, importancias, color=colores_imp)
    ax2.set_xlabel('Importancia media (Gini)')
    ax2.set_title('Importancia de Variables\n(media sobre todos los targets)')
    ax2.invert_yaxis(); ax2.grid(axis='x', alpha=0.3)
    for bar, val in zip(bars, importancias):
        ax2.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                 f'{val:.3f}', va='center', fontsize=9)

    # Panel 3: SHAP for NIO_Alerta_Temprana_30min (most critical)
    if SHAP_AVAILABLE:
        ax3 = axes[2]
        try:
            explainer = shap.TreeExplainer(model.estimators_[0])
            X_sample = X_test.sample(min(500, len(X_test)), random_state=42)
            shap_values = explainer.shap_values(X_sample)
            if isinstance(shap_values, list):
                sv = shap_values[1]
            elif hasattr(shap_values, 'ndim') and shap_values.ndim == 3:
                sv = shap_values[:, :, 1]
            else:
                sv = shap_values
            shap_mean = np.abs(sv).mean(axis=0)
            ax3.barh(CLASSIFIER_FEATURES, shap_mean, color='#9b59b6')
            ax3.set_xlabel('|SHAP| medio')
            ax3.set_title('Explicabilidad SHAP\n(NIO_Alerta_Temprana_30min)')
            ax3.invert_yaxis(); ax3.grid(axis='x', alpha=0.3)
            for i_f, val in enumerate(shap_mean):
                ax3.text(val + 0.0002, i_f, f'{val:.4f}', va='center', fontsize=9)
        except Exception as e:
            ax3.text(0.5, 0.5, f'SHAP error:\n{e}', ha='center', va='center',
                     transform=ax3.transAxes, fontsize=9)

    plt.tight_layout()
    plot_path = os.path.join(FIGURES_DIR, 'classifier_temporal_results.png')
    plt.savefig(plot_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[OK] Plot guardado en: {plot_path}")


if __name__ == '__main__':
    train()
