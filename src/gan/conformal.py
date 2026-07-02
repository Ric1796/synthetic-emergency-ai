"""
Conformal certification of GAN-generated scenarios.

DESIGN: the GAN trains to imitate the PINN (loss_g_phys), but conformal
validation uses an INDEPENDENT judge: the analytical GPM formulas from
src/simulation/scenario_generator.py. This breaks the circularity
GAN -> imitates PINN -> validated by PINN.

Flow:
  1. Generate N GAN scenarios (X_gen, Y_gen)
  2. Compute Y_gpm = GPM(X_gen) directly from the physical equations
  3. Calibrate q_hat on the held-out seed dataset (never seen by the PINN
     in full, and known to satisfy the physics)
  4. Accept a GAN sample if |Y_gen - Y_gpm| <= q_hat  (classic conformal prediction)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.simulation.scenario_generator import DCF_MIXTO, FONDO_NAT, MU_HORMIG, T_ACUM_S, V_DEP_HUM, V_DEP_SECA, _chi, _sy, _sz


def gpm_analitico_np(X_phys: np.ndarray) -> np.ndarray:
    """
    Computes [tasa_dosis, actividad_aire, contam_suelo] with the same
    formulas as scenario_generator.py, from X_phys = [espesor_cm,
    distancia_m, viento_u_ms, lluvia, Q_emision_Bq_s] in physical
    (unscaled) space. Returns shape (N, 3).
    """
    esp = X_phys[:, 0]
    x   = np.maximum(X_phys[:, 1], 1.0)   # distance >= 1 m to avoid /0
    u   = np.maximum(X_phys[:, 2], 0.1)   # wind >= 0.1 m/s
    llu = X_phys[:, 3]
    Q   = np.maximum(X_phys[:, 4], 1.0)

    # Class D (index 3) as central value when there is no stability info
    ci  = np.full(len(x), 3, dtype=np.intp)
    sy  = _sy(x, ci)
    sz  = _sz(x, ci)
    chi = _chi(Q, x, np.zeros_like(x), u, sy, sz, np.zeros_like(x))  # y=0, H=0 -> max

    atten = np.exp(-MU_HORMIG * esp)
    dosis = FONDO_NAT + chi * DCF_MIXTO * atten
    v_dep = np.where(llu > 0.5, V_DEP_HUM, V_DEP_SECA)
    suelo = chi * v_dep * T_ACUM_S
    return np.stack([dosis, chi, suelo], axis=1)


def calibrate(df_cal: pd.DataFrame, features_cols: list, target_cols: list, alpha: float = 0.05) -> np.ndarray:
    """
    Calibrates q_hat on the held-out seed subset (physically certain data),
    distinct from the PINN's training subset, so q_hat reflects the real
    error of the physical model on unseen data.
    """
    X_cal_phys = df_cal[features_cols].values
    Y_cal_phys = df_cal[target_cols].values

    Y_gpm_cal = gpm_analitico_np(X_cal_phys)

    # Non-conformity scores in LOG space (same scale as the GAN's targets)
    scores_cal = np.abs(np.log1p(Y_cal_phys) - np.log1p(np.maximum(Y_gpm_cal, 0)))

    n_cal = len(X_cal_phys)
    q_level = min(np.ceil((n_cal + 1) * (1 - alpha)) / n_cal, 1.0)
    q_hat = np.quantile(scores_cal, q=q_level, axis=0)

    print(f"[OK] Calibracion sobre {n_cal} muestras held-out (juez: GPM analitico).")
    print(f"     q_hat (escala log): dosis={q_hat[0]:.4f} | actividad={q_hat[1]:.4f} | suelo={q_hat[2]:.4f}")
    return q_hat


def certify(gen_phys: np.ndarray, features_cols: list, q_hat: np.ndarray) -> tuple:
    """
    Scores each GAN-generated scenario against the analytical GPM judge and
    returns (valid_mask, Y_gpm_gen, Y_gen_phys, errors_gen).

    A sample passes if its error on all 3 physical outputs is <= q_hat.
    """
    n_features = len(features_cols)
    X_gen_phys = gen_phys[:, :n_features]
    Y_gen_phys = gen_phys[:, n_features:]

    Y_gpm_gen = gpm_analitico_np(X_gen_phys)
    errors_gen = np.abs(np.log1p(np.maximum(Y_gen_phys, 0))
                        - np.log1p(np.maximum(Y_gpm_gen, 0)))

    valid_mask = (errors_gen <= q_hat).all(axis=1)

    total_valid = valid_mask.sum()
    total = len(gen_phys)
    print(f"-> Escenarios aceptados (fisica GPM correcta): {total_valid} / {total}  ({100*total_valid/total:.1f}%)")
    print(f"-> Escenarios descartados (alucinaciones GAN):  {total - total_valid} / {total}  ({100*(total-total_valid)/total:.1f}%)")

    return valid_mask, Y_gpm_gen, Y_gen_phys, errors_gen


def plot_trust_dashboard(df_train: pd.DataFrame, Y_gen_phys: np.ndarray, Y_gpm_gen: np.ndarray,
                          errors_gen: np.ndarray, q_hat: np.ndarray, valid_mask: np.ndarray,
                          figures_dir: str) -> str:
    """Renders the conformal acceptance rate, GAN-vs-GPM comparison and error distribution panels."""
    total_valid = int(valid_mask.sum())
    total = len(valid_mask)

    log_dosis_gen = np.log1p(np.maximum(Y_gen_phys[:, 0], 0))
    log_dosis_gpm = np.log1p(np.maximum(Y_gpm_gen[:, 0], 0))
    errors_dosis = errors_gen[:, 0]

    plt.figure(figsize=(20, 6))

    plt.subplot(1, 3, 1)
    labels = ['Aceptados (GPM OK)', 'Rechazados (Alucinacion GAN)']
    sizes = [total_valid, total - total_valid]
    colors = ['#4CAF50', '#F44336']
    plt.pie(sizes, explode=(0.05, 0), labels=labels, autopct='%1.1f%%',
            colors=colors, startangle=140, shadow=True)
    plt.title('Tasa de Aceptacion Conformal (alpha=5%)\nJuez: GPM Analitico')

    plt.subplot(1, 3, 2)
    sample_idx = np.random.choice(total, min(50, total), replace=False)
    gpm_vals = log_dosis_gpm[sample_idx]
    gan_vals = log_dosis_gen[sample_idx]

    plt.errorbar(range(len(sample_idx)), gpm_vals, yerr=q_hat[0],
                 fmt='o', color='gray', alpha=0.5, label='GPM analitico +/- q_hat', markersize=3)
    plt.scatter(range(len(sample_idx)), gan_vals, color='red', marker='x', label='GAN generado', zorder=5, s=20)
    plt.title('GAN vs Fisica Analitica (50 muestras)\nLog(Tasa Dosis)')
    plt.xlabel('Muestra')
    plt.ylabel('log(1 + Dosis)')
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.hist(errors_dosis, bins=50, color='purple', alpha=0.7, label='Error GAN vs GPM')
    plt.axvline(x=q_hat[0], color='red', linestyle='--', linewidth=2.5,
                label=f'q_hat = {q_hat[0]:.3f}')
    x_max = max(errors_dosis.max(), q_hat[0] * 1.5)
    plt.axvspan(q_hat[0], x_max, color='red', alpha=0.1, label='Zona rechazada')
    plt.title('Distribucion de Errores (log Dosis)\nQue se acepta vs rechaza')
    plt.xlabel('|log(GAN) - log(GPM)|')
    plt.ylabel('Frecuencia')
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(figures_dir, 'gan_conformal_trust_dashboard.png')
    plt.savefig(plot_path, dpi=120, bbox_inches='tight')
    print(f"\n[OK] Dashboard de confianza conformal guardado en '{plot_path}'")
    return plot_path
