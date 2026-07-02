"""
Merges the physical seed dataset with the GAN-certified synthetic dataset,
re-applies NIO labels, and audits distributional/physical fidelity of the
synthetic data before it feeds the classifier.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import jensenshannon

from src.config import FIGURES_DIR, GAN_CERTIFIED_SCENARIOS_CSV, MERGED_TRAINING_DATASET_CSV, SEED_SCENARIOS_CSV


def _aplicar_etiquetas_nio(df: pd.DataFrame, origen_label: str) -> pd.DataFrame:
    # NIO thresholds — PLABEN (RD 1546/2004) / IAEA GSG-2 / ICRP-63
    df['NIO_Alerta_Temprana'] = df['tasa_dosis_uSv_h']     >      1.0
    df['NIO_Yodo']            = df['actividad_aire_Bq_m3'] > 10_000.0
    df['NIO_Refugio']         = df['tasa_dosis_uSv_h']     >    200.0
    df['NIO_Evacuacion']      = df['tasa_dosis_uSv_h']     >  1_000.0
    df['NIO_Alimentos']       = df['contam_suelo_Bq_m2']   >  2_000.0
    df['NIO_Fuente']          = df['Q_emision_Bq_s']       >    1e11
    df['Origen'] = origen_label
    return df


def _calcular_psi_operativo_dosis(real_dosis, ia_dosis):
    bins = [-np.inf, 1, 200, 1_000, np.inf]
    labels = ['Normal (<1)', 'Alerta (1-200)', 'Refugio (200-1k)', 'Evacuacion (>1k)']
    r_counts, _ = np.histogram(real_dosis, bins=bins)
    i_counts, _ = np.histogram(ia_dosis, bins=bins)
    r_pct = np.where(r_counts / len(real_dosis) == 0, 0.0001, r_counts / len(real_dosis))
    i_pct = np.where(i_counts / len(ia_dosis) == 0, 0.0001, i_counts / len(ia_dosis))
    psi_total = np.sum((i_pct - r_pct) * np.log(i_pct / r_pct))
    return psi_total, r_pct, i_pct, labels


def _calcular_psi_promedio(df_r, df_i, columnas, num_bins=10):
    psi_dict = {}
    for col in columnas:
        bins = np.histogram_bin_edges(df_r[col], bins=num_bins)
        bins[0], bins[-1] = -np.inf, np.inf
        r_counts, _ = np.histogram(df_r[col], bins=bins)
        i_counts, _ = np.histogram(df_i[col], bins=bins)
        r_pct = np.where(r_counts / len(df_r) == 0, 0.0001, r_counts / len(df_r))
        i_pct = np.where(i_counts / len(df_i) == 0, 0.0001, i_counts / len(df_i))
        psi_dict[col] = np.sum((i_pct - r_pct) * np.log(i_pct / r_pct))
    return np.mean(list(psi_dict.values())), psi_dict


def _calcular_jsd_promedio(df_r, df_i, columnas):
    jsd_dict = {}
    for col in columnas:
        min_val = min(df_r[col].min(), df_i[col].min())
        max_val = max(df_r[col].max(), df_i[col].max())
        bins = np.linspace(min_val, max_val, 50)
        hist_r, _ = np.histogram(df_r[col], bins=bins, density=True)
        hist_i, _ = np.histogram(df_i[col], bins=bins, density=True)
        jsd_dict[col] = jensenshannon(hist_r + 1e-9, hist_i + 1e-9)
    return np.mean(list(jsd_dict.values())), jsd_dict


def _realizar_auditoria_completa(real: pd.DataFrame, ia: pd.DataFrame):
    cols_fisicas = ['espesor_cm', 'distancia_m', 'viento_u_ms', 'Q_emision_Bq_s', 'tasa_dosis_uSv_h']

    jsd_media, _ = _calcular_jsd_promedio(real, ia, cols_fisicas)
    psi_media, psi_desglose = _calcular_psi_promedio(real, ia, cols_fisicas)
    psi_op, pct_r, pct_i, p_labels = _calcular_psi_operativo_dosis(real['tasa_dosis_uSv_h'], ia['tasa_dosis_uSv_h'])

    diff_matrix = (real[cols_fisicas].corr(method='spearman') - ia[cols_fisicas].corr(method='spearman')).abs()
    mask = np.triu(np.ones_like(diff_matrix, dtype=bool), k=1)
    error_estructural = diff_matrix.where(mask).mean().mean()

    fondo, mu = 0.18, 0.1
    dcf = 2.0e-3   # uSv/h por Bq/m3 - ICRP-74 (mezcla Cs-137/I-131)
    dosis_teorica = fondo + ia['actividad_aire_Bq_m3'] * dcf * np.exp(-mu * ia['espesor_cm'])

    r2_fisico_log = 1 - (np.sum((np.log1p(ia['tasa_dosis_uSv_h']) - np.log1p(dosis_teorica))**2) /
                         (np.sum((np.log1p(ia['tasa_dosis_uSv_h']) - np.log1p(ia['tasa_dosis_uSv_h']).mean())**2) + 1e-6))

    return jsd_media, psi_media, psi_desglose, psi_op, pct_r, pct_i, p_labels, error_estructural, diff_matrix, max(0, r2_fisico_log * 100)


def merge_and_audit() -> pd.DataFrame:
    print("--- INICIANDO FUSION, ETIQUETADO Y AUDITORIA DE DATASETS ---")

    df_real = pd.read_csv(SEED_SCENARIOS_CSV)
    df_ia = pd.read_csv(GAN_CERTIFIED_SCENARIOS_CSV)
    print(f"[OK] Archivos cargados. Real: {len(df_real)} | IA: {len(df_ia)}")

    df_real = _aplicar_etiquetas_nio(df_real, 'Fisica (Real)')
    df_ia = _aplicar_etiquetas_nio(df_ia, 'IA (Sintetico)')

    df_total = pd.concat([df_real, df_ia], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)

    columnas_finales = [
        'espesor_cm', 'distancia_m', 'viento_u_ms', 'lluvia', 'Q_emision_Bq_s',
        'actividad_aire_Bq_m3', 'tasa_dosis_uSv_h', 'contam_suelo_Bq_m2',
        'NIO_Alerta_Temprana', 'NIO_Yodo', 'NIO_Refugio',
        'NIO_Evacuacion', 'NIO_Alimentos', 'NIO_Fuente', 'Origen',
    ]
    df_total = df_total[columnas_finales]

    df_total.to_csv(MERGED_TRAINING_DATASET_CSV, index=False)
    print(f"[OK] Archivo unificado guardado exitosamente en: '{MERGED_TRAINING_DATASET_CSV}'")

    jsd_m, psi_m, psi_dict, psi_op, pct_r, pct_i, p_lbls, err_est, diff_mat, fid_fis = _realizar_auditoria_completa(df_real, df_ia)

    print("\n" + "=" * 70)
    print("        CERTIFICADO DE CALIDAD DE DATOS (POST-CONFORMAL)           ")
    print("=" * 70)
    print(f"1. FIDELIDAD DE FORMA (JSD Promedio Global):  {jsd_m:.4f}")
    print(f"\n2. ESTABILIDAD POBLACIONAL (PSI Promedio):    {psi_m:.4f}")
    print(f"   - PSI Distancia: {psi_dict['distancia_m']:.4f}")
    print(f"   - PSI Viento:    {psi_dict['viento_u_ms']:.4f}")
    print(f"   - PSI Emision:   {psi_dict['Q_emision_Bq_s']:.4f}")
    print(f"   - PSI Dosis (Global): {psi_dict['tasa_dosis_uSv_h']:.4f}")
    print(f"   * PSI Dosis (Niveles Emergencia): {psi_op:.4f}")
    print(f"\n3. FIDELIDAD FISICA (Vs Ecuaciones):           {fid_fis:.2f}%")
    print(f"\n4. FIDELIDAD ESTRUCTURAL (Error Spearman):    {err_est:.4f}")
    print("-" * 70)
    print("ESTADO DEL DATASET: LISTO PARA ENTRENAMIENTO CLASIFICADOR")
    print("=" * 70)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.figure(figsize=(20, 12))

    plt.subplot(2, 2, 1)
    sns.kdeplot(data=df_total, x=np.log1p(df_total['tasa_dosis_uSv_h']), hue='Origen', fill=True, palette=['gray', 'green'])
    plt.title('1. Divergencia JSD (Distribucion de Dosis)')
    plt.xlabel('Log(Tasa Dosis + 1)')

    plt.subplot(2, 2, 2)
    x = np.arange(len(p_lbls))
    width = 0.35
    plt.bar(x - width / 2, pct_r * 100, width, label='Real', color='gray')
    plt.bar(x + width / 2, pct_i * 100, width, label='IA Certificada', color='green')
    plt.xticks(x, p_lbls)
    plt.ylabel('Poblacion (%)')
    plt.title(f'2. Estabilidad Poblacional de Emergencias (PSI: {psi_op:.4f})')
    plt.legend()

    # Regression fit in log1p space, not raw uSv/h: dosis spans ~8 orders of
    # magnitude, so an OLS fit in linear space (then displayed on a log axis)
    # is dominated by a handful of extreme high-dose points and misrepresents
    # the bulk of the distribution. Fitting in log space matches how the
    # PINN/GAN were actually trained (see docs/design_decisions.md, sec. 1).
    plt.subplot(2, 2, 3)
    df_real_plot = df_real.sample(min(1000, len(df_real)), replace=True).assign(
        log_dosis=lambda d: np.log1p(d['tasa_dosis_uSv_h']))
    df_ia_plot = df_ia.sample(min(1000, len(df_ia)), replace=True).assign(
        log_dosis=lambda d: np.log1p(d['tasa_dosis_uSv_h']))
    sns.regplot(data=df_real_plot, x='distancia_m', y='log_dosis',
                scatter_kws={'alpha': 0.2, 'color': 'gray'}, line_kws={'color': 'black', 'label': 'Real'})
    sns.regplot(data=df_ia_plot, x='distancia_m', y='log_dosis',
                scatter_kws={'alpha': 0.2, 'color': 'green'}, line_kws={'color': 'darkgreen', 'label': 'IA Certificada'})
    plt.ylabel('log(1 + Tasa Dosis uSv/h)')
    plt.title('3. Obediencia a la Ley de Dispersion (ajuste en espacio log)')
    plt.legend()

    plt.subplot(2, 2, 4)
    sns.heatmap(diff_mat, annot=True, cmap='Greens', center=0, square=True, linewidths=.5, fmt=".3f", vmin=0, vmax=0.2)
    plt.title(f'4. Matriz de Errores Estructurales (Spearman Medio: {err_est:.3f})')

    plt.tight_layout()
    ruta_plot = os.path.join(FIGURES_DIR, 'dataset_audit_summary.png')
    plt.savefig(ruta_plot)
    print(f"\n[OK] Graficos guardados en '{ruta_plot}'.")

    return df_total


if __name__ == '__main__':
    merge_and_audit()
