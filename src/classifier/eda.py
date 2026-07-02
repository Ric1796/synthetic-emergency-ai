"""
Feature-relationship analysis (Phik + mutual information) across the merged
dataset's physical variables and the 6 NIOs. Used to justify feature
selection for the classifier.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import phik
import seaborn as sns
from sklearn.feature_selection import mutual_info_regression

from src.config import FIGURES_DIR, MERGED_TRAINING_DATASET_CSV


def combined_analysis() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print(f"[INFO] Cargando dataset: {MERGED_TRAINING_DATASET_CSV}")
    df = pd.read_csv(MERGED_TRAINING_DATASET_CSV)
    df.columns = df.columns.str.strip()

    phys_cols = [
        'espesor_cm', 'distancia_m', 'viento_u_ms', 'lluvia',
        'Q_emision_Bq_s', 'actividad_aire_Bq_m3', 'tasa_dosis_uSv_h',
        'contam_suelo_Bq_m2',
    ]
    nio_cols = [
        'NIO_Alerta_Temprana', 'NIO_Yodo', 'NIO_Refugio',
        'NIO_Evacuacion', 'NIO_Alimentos', 'NIO_Fuente',
    ]

    all_cols = phys_cols + nio_cols
    available_cols = [c for c in all_cols if c in df.columns]
    df_clean = df[available_cols].copy()

    print(f"[INFO] Calculando Matriz Phik para {len(available_cols)} variables...")
    phik_matrix = df_clean.phik_matrix()

    print("[INFO] Calculando Matriz de Informacion Mutua (MI)...")
    n = len(available_cols)
    mi_matrix = pd.DataFrame(np.zeros((n, n)), columns=available_cols, index=available_cols)

    for i, col1 in enumerate(available_cols):
        for j, col2 in enumerate(available_cols):
            if i <= j:
                score = mutual_info_regression(df_clean[[col1]], df_clean[col2], random_state=42)[0]
                mi_matrix.iloc[i, j] = score
                mi_matrix.iloc[j, i] = score

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(26, 12))
    mask = np.triu(np.ones_like(phik_matrix, dtype=bool))

    sns.heatmap(phik_matrix, mask=mask, annot=True, fmt=".2f", cmap='YlOrRd', ax=ax1,
                cbar_kws={"label": "Fuerza Phik [0-1]"}, annot_kws={"size": 8})
    ax1.set_title('Metrica Phik: Fuerza de Conexion (6 NIOs + Fisica)', fontsize=16)

    sns.heatmap(mi_matrix, mask=mask, annot=True, fmt=".2f", cmap='YlGnBu', ax=ax2,
                cbar_kws={"label": "Potencial MI (Bits)"}, annot_kws={"size": 8})
    ax2.set_title('Informacion Mutua: Potencial Predictivo (6 NIOs + Fisica)', fontsize=16)

    plt.suptitle('Analisis de Dependencia Total SINERGEIA: Vision Holistica de los 6 NIOs', fontsize=20)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    plot_path = os.path.join(FIGURES_DIR, 'classifier_phik_mi_analysis.png')
    plt.savefig(plot_path)
    print(f"[OK] Analisis de los 6 NIOs guardado en {plot_path}")

    print("\n--- FUERZA DE CONEXION (Phik) CON NIO_ALIMENTOS Y NIO_FUENTE ---")
    if 'NIO_Alimentos' in phik_matrix.columns:
        print("\n>> Relaciones con NIO_Alimentos:")
        print(phik_matrix['NIO_Alimentos'].sort_values(ascending=False).head(5))
    if 'NIO_Fuente' in phik_matrix.columns:
        print("\n>> Relaciones con NIO_Fuente:")
        print(phik_matrix['NIO_Fuente'].sort_values(ascending=False).head(5))


if __name__ == '__main__':
    combined_analysis()
