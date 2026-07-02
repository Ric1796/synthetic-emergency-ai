"""
Trains the GAN to generate synthetic physical scenarios, guided by the PINN
(as a soft physics prior) and certified against the analytical GPM model
via conformal prediction (see src/gan/conformal.py).
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler

from src.config import FIGURES_DIR, GAN_CERTIFIED_SCENARIOS_CSV, PHYSICAL_FEATURES, PHYSICAL_TARGETS, PINN_FORWARD_MODEL_PATH, SEED_SCENARIOS_CSV
from src.gan.conformal import calibrate, certify, plot_trust_dashboard
from src.gan.discriminator import Discriminator
from src.gan.generator import Generator
from src.pinn.model import PINNForwardModel

LATENT_DIM = 20


def train(epochs: int = 5000, batch_size: int = 64, lambda_pinn: float = 0.5,
          n_generate: int = 10_000) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    all_cols = PHYSICAL_FEATURES + PHYSICAL_TARGETS
    data_dim = len(all_cols)

    df_full = pd.read_csv(SEED_SCENARIOS_CSV)

    # 80/20 split with a fixed seed: df_train feeds the GAN, df_cal is the
    # held-out conformal calibration set (never seen during training).
    rng_split = np.random.default_rng(42)
    n_total = len(df_full)
    idx_all = np.arange(n_total)
    idx_cal = rng_split.choice(idx_all, size=int(n_total * 0.20), replace=False)
    idx_train = np.setdiff1d(idx_all, idx_cal)

    df = df_full.iloc[idx_train].reset_index(drop=True)
    df_cal = df_full.iloc[idx_cal].reset_index(drop=True)

    data_raw = df[all_cols].values
    data_log = np.log1p(data_raw)
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data_log)

    # Load the physical validator ("the judge")
    pinn_validator = PINNForwardModel()
    if os.path.exists(PINN_FORWARD_MODEL_PATH):
        pinn_validator.load_state_dict(torch.load(PINN_FORWARD_MODEL_PATH))
    pinn_validator.eval()

    netG = Generator(LATENT_DIM, data_dim)
    netD = Discriminator(data_dim)
    optimizerG = optim.Adam(netG.parameters(), lr=0.0001, betas=(0.5, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=0.0001, betas=(0.5, 0.999))
    criterion_gan = nn.BCELoss()
    criterion_phys = nn.MSELoss()

    history = {'d_loss': [], 'g_loss': [], 'phys_error': []}

    print("Entrenando Phys-GAN de Alta Resolucion con metricas...")
    for epoch in range(epochs):
        netD.zero_grad()
        idx = np.random.randint(0, data_scaled.shape[0], batch_size)
        real_data = torch.tensor(data_scaled[idx], dtype=torch.float32)
        label_real = torch.full((batch_size, 1), 0.9)
        label_fake = torch.zeros(batch_size, 1)

        output_real = netD(real_data)
        lossD_real = criterion_gan(output_real, label_real)

        noise = torch.randn(batch_size, LATENT_DIM)
        fake_data = netG(noise)
        output_fake = netD(fake_data.detach())
        lossD_fake = criterion_gan(output_fake, label_fake)

        lossD = lossD_real + lossD_fake
        lossD.backward()
        optimizerD.step()

        netG.zero_grad()
        output = netD(fake_data)
        loss_g_gan = criterion_gan(output, torch.ones(batch_size, 1))

        with torch.no_grad():
            pinn_pred = pinn_validator(fake_data[:, :5])

        loss_g_phys = criterion_phys(fake_data[:, 5:], pinn_pred)

        total_g_loss = loss_g_gan + lambda_pinn * loss_g_phys
        total_g_loss.backward()
        optimizerG.step()

        history['d_loss'].append(lossD.item())
        history['g_loss'].append(loss_g_gan.item())
        history['phys_error'].append(loss_g_phys.item())

        if epoch % 500 == 0:
            print(f"Epoch {epoch:4d} | D Loss: {lossD.item():.4f} | G Loss: {loss_g_gan.item():.4f} | Phys Error: {loss_g_phys.item():.6f}")

    _plot_gan_metrics(history, netG, data_scaled)

    print(f"\nGenerando {n_generate:,} escenarios sinteticos con IA...")
    noise = torch.randn(n_generate, LATENT_DIM)
    gen_scaled = netG(noise).detach().numpy()
    gen_log = scaler.inverse_transform(gen_scaled)
    gen_final = np.expm1(gen_log)

    df_ia = pd.DataFrame(gen_final, columns=all_cols)
    _print_nio_report(df_ia)
    _plot_scientific_validation(history, df, netG, scaler, all_cols)

    # --- Conformal certification (independent GPM judge) ---
    print("\n" + "=" * 60)
    print("--- CONFORMAL PREDICTIONS (juez: GPM analitico, alpha=5%) ---")
    print("=" * 60)

    q_hat = calibrate(df_cal, PHYSICAL_FEATURES, PHYSICAL_TARGETS)

    print(f"\nGenerando y validando {n_generate:,} muestras de la GAN...")
    noise = torch.randn(n_generate, LATENT_DIM)
    gen_scaled = netG(noise).detach()
    gen_log = scaler.inverse_transform(gen_scaled.numpy())
    gen_phys = np.expm1(gen_log)

    valid_mask, Y_gpm_gen, Y_gen_phys, errors_gen = certify(gen_phys, PHYSICAL_FEATURES, q_hat)
    plot_trust_dashboard(df, Y_gen_phys, Y_gpm_gen, errors_gen, q_hat, valid_mask, FIGURES_DIR)

    dataset_seguro = pd.DataFrame(gen_phys[valid_mask], columns=all_cols)
    dataset_seguro.to_csv(GAN_CERTIFIED_SCENARIOS_CSV, index=False)
    print(f"Dataset certificado guardado. Total muestras aceptadas: {len(dataset_seguro)}")


def _print_nio_report(df_ia: pd.DataFrame) -> None:
    # NIO thresholds (Operational Intervention Levels) — PLABEN (RD 1546/2004) / IAEA GSG-2 / ICRP-63
    df_ia['NIO_Alerta_Temprana'] = df_ia['tasa_dosis_uSv_h']     >      1.0
    df_ia['NIO_Yodo']            = df_ia['actividad_aire_Bq_m3'] > 10_000.0
    df_ia['NIO_Refugio']         = df_ia['tasa_dosis_uSv_h']     >    200.0
    df_ia['NIO_Evacuacion']      = df_ia['tasa_dosis_uSv_h']     >  1_000.0
    df_ia['NIO_Alimentos']       = df_ia['contam_suelo_Bq_m2']   >  2_000.0
    df_ia['NIO_Fuente']          = df_ia['Q_emision_Bq_s']       >    1e11

    df_emergencia = df_ia[df_ia[['NIO_Alerta_Temprana', 'NIO_Yodo', 'NIO_Refugio',
                                 'NIO_Evacuacion', 'NIO_Alimentos', 'NIO_Fuente']].any(axis=1)]

    print("\n" + "=" * 50)
    print("   --- INFORME DE GENERACION SINTETICA (IA) ---   ")
    print("=" * 50)
    print(f"Total escenarios generados: {len(df_ia)}")
    print(f"Escenarios con riesgo NIO identificado: {len(df_emergencia)}")
    print("-" * 50)
    print(f" - Alerta Temprana:  {df_emergencia['NIO_Alerta_Temprana'].sum()}")
    print(f" - Riesgo Yodo:      {df_emergencia['NIO_Yodo'].sum()}")
    print(f" - Riesgo Refugio:   {df_emergencia['NIO_Refugio'].sum()}")
    print(f" - Riesgo Evacuacion:{df_emergencia['NIO_Evacuacion'].sum()}")
    print(f" - Riesgo Alimentos: {df_emergencia['NIO_Alimentos'].sum()}")
    print(f" - Riesgo Fuente:    {df_emergencia['NIO_Fuente'].sum()}")
    print("=" * 50)


def _plot_gan_metrics(history: dict, netG: Generator, data_scaled: np.ndarray) -> None:
    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    plt.plot(history['d_loss'], label='Discrim. Loss', alpha=0.6)
    plt.plot(history['g_loss'], label='Gen. Loss', alpha=0.6)
    plt.title('Estabilidad de la GAN')
    plt.xlabel('Epoca')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(history['phys_error'], color='green')
    plt.title('Error Fisico (Consistencia PINN)')
    plt.xlabel('Epoca')
    plt.yscale('log')
    plt.grid(True, which="both", alpha=0.3)

    noise_test = torch.randn(2000, LATENT_DIM)
    fake_samples = netG(noise_test).detach().numpy()

    plt.subplot(1, 3, 3)
    plt.hist(data_scaled[:, 5], bins=30, alpha=0.5, label='Real (Log Dosis)', density=True, color='gray')
    plt.hist(fake_samples[:, 5], bins=30, alpha=0.5, label='IA (Log Dosis)', density=True, color='blue')
    plt.title('Realismo Estadistico (Dosis)')
    plt.legend()

    plt.tight_layout()
    plot_path = os.path.join(FIGURES_DIR, 'gan_training_metrics.png')
    plt.savefig(plot_path)
    print(f"\n[OK] Metricas visuales guardadas en '{plot_path}'")


def _plot_scientific_validation(history: dict, df: pd.DataFrame, netG: Generator,
                                 scaler: MinMaxScaler, all_cols: list) -> None:
    plt.figure(figsize=(20, 10))

    plt.subplot(2, 2, 1)
    plt.plot(history['d_loss'], label='Discrim. Loss', alpha=0.6)
    plt.plot(history['g_loss'], label='Gen. Loss', alpha=0.6)
    plt.title('1. Estabilidad de la GAN (Competicion)')
    plt.xlabel('Epoca')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.plot(history['phys_error'], color='green')
    plt.title('2. Error Fisico (Consistencia con PINN)')
    plt.xlabel('Epoca')
    plt.yscale('log')
    plt.grid(True, which="both", alpha=0.3)

    noise_test = torch.randn(2000, LATENT_DIM)
    fake_samples_scaled = netG(noise_test).detach().numpy()
    fake_samples_phys = np.expm1(scaler.inverse_transform(fake_samples_scaled))

    plt.subplot(2, 2, 3)
    plt.hist(np.log1p(df['tasa_dosis_uSv_h']), bins=30, alpha=0.5, label='Real', density=True, color='gray')
    plt.hist(np.log1p(fake_samples_phys[:, 5]), bins=30, alpha=0.5, label='IA (Sintetico)', density=True, color='blue')
    plt.title('3. Comparacion de Distribucion (Log Dosis)')
    plt.legend()

    # Panel 4: SCIENTIFIC VALIDATION (dose vs distance in the AI-generated data)
    # Shows whether the GAN learned that dose decreases with distance.
    plt.subplot(2, 2, 4)
    plt.scatter(fake_samples_phys[:, 1], fake_samples_phys[:, 5], alpha=0.5, color='darkorange', s=10)
    plt.title('4. Comportamiento Fisico de la IA: Dosis vs Distancia')
    plt.xlabel('Distancia (m)')
    plt.ylabel('Tasa de Dosis (uSv/h)')
    plt.yscale('log')
    plt.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(FIGURES_DIR, 'gan_scenario_analysis.png')
    plt.savefig(plot_path)
    print(f"\n[OK] Panel de analisis completo guardado en '{plot_path}'")


if __name__ == '__main__':
    train()
