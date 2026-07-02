"""
Trains the PINN forward model (digital twin) on the seed dataset.
Acts as the physical validator ("judge") used later by the GAN.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.config import FIGURES_DIR, PHYSICAL_FEATURES, PHYSICAL_TARGETS, PINN_FORWARD_MODEL_PATH, SEED_SCENARIOS_CSV
from src.pinn.losses import physics_loss_fn, weighted_mse_loss
from src.pinn.model import PINNForwardModel


def train(epochs: int = 5000, lr: float = 0.0005, lambda_physics: float = 0.5,
          early_stopping_patience: int = 300) -> PINNForwardModel:
    os.makedirs(os.path.dirname(PINN_FORWARD_MODEL_PATH), exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # 1. Load and prepare data
    df = pd.read_csv(SEED_SCENARIOS_CSV)

    X_raw = df[PHYSICAL_FEATURES].values
    y_raw = df[PHYSICAL_TARGETS].values

    # Log transform stabilizes training over several orders of magnitude
    y_raw_log = np.log1p(y_raw)

    X_train_raw, X_test_raw, y_train_log, y_test_log = train_test_split(
        X_raw, y_raw_log, test_size=0.2, random_state=42
    )

    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train_scaled = scaler_x.fit_transform(X_train_raw)
    X_test_scaled = scaler_x.transform(X_test_raw)
    y_train_scaled = scaler_y.fit_transform(y_train_log)
    y_test_scaled = scaler_y.transform(y_test_log)

    X_train = torch.tensor(X_train_scaled, dtype=torch.float32, requires_grad=True)
    y_train = torch.tensor(y_train_scaled, dtype=torch.float32)
    X_test = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_test = torch.tensor(y_test_scaled, dtype=torch.float32)

    # 2. Train
    model = PINNForwardModel()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Low LR because physics_loss uses second-order autograd
    # (create_graph=True): amplified gradients explode at LR=0.002
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_loss = float('inf')
    epochs_sin_mejora = 0
    history = {'total': [], 'phys': []}

    print("Entrenando PINN (gemelo digital de alta fidelidad)...")

    for epoch in range(epochs):
        optimizer.zero_grad()
        y_pred = model(X_train)

        l_data = weighted_mse_loss(y_pred, y_train)
        l_phys = physics_loss_fn(X_train, y_pred)
        total_loss = l_data + lambda_physics * l_phys

        total_loss.backward()
        # Gradient clipping: avoids explosions from the second-order physics term
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        history['total'].append(total_loss.item())
        history['phys'].append(l_phys.item())

        if total_loss.item() < best_loss and l_phys.item() < 0.5:
            best_loss = total_loss.item()
            epochs_sin_mejora = 0
            torch.save(model.state_dict(), PINN_FORWARD_MODEL_PATH)
        else:
            epochs_sin_mejora += 1

        if epoch % 500 == 0:
            curr_lr = optimizer.param_groups[0]['lr']
            print(f"Ep {epoch} | Loss: {total_loss.item():.6f} | Phys: {l_phys.item():.6f} | LR: {curr_lr:.2e} | Sin mejora: {epochs_sin_mejora}")

        if epochs_sin_mejora >= early_stopping_patience:
            print(f"\n[Early Stopping] {early_stopping_patience} epocas sin mejorar. Parando en epoca {epoch}.")
            break

    # 3. Evaluate and plot
    if os.path.exists(PINN_FORWARD_MODEL_PATH):
        model.load_state_dict(torch.load(PINN_FORWARD_MODEL_PATH))
    model.eval()

    with torch.no_grad():
        y_test_pred = model(X_test)
        real_log = scaler_y.inverse_transform(y_test.numpy())
        pred_log = scaler_y.inverse_transform(y_test_pred.numpy())

        real_original = np.expm1(real_log[:, 0])
        pred_original = np.expm1(pred_log[:, 0])

    _plot_training(history, real_original, pred_original, best_loss)
    return model


def _plot_training(history, real_original, pred_original, best_loss):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('PINN Sinergeia — Evaluacion de Entrenamiento', fontsize=13, fontweight='bold')

    ax = axes[0]
    ax.plot(history['total'], color='steelblue', linewidth=0.8, label='Total Loss')
    ax.set_yscale('log')
    ax.set_title('Curva de Aprendizaje (Total)')
    ax.set_xlabel('Epoca')
    ax.legend(); ax.grid(True, which='both', ls='-', alpha=0.4)

    # Physics loss — signal of the model's physical health.
    # Should decrease or stabilize; if it grows, data and physics are in tension.
    ax2 = axes[1]
    ax2.plot(history['phys'], color='tomato', linewidth=0.8, label='Physics Loss')
    ax2.axhline(0.5, color='gray', linestyle='--', linewidth=1, label='Umbral checkpoint (0.5)')
    ax2.set_title('Physics Loss\n(debe estabilizarse, no crecer)')
    ax2.set_xlabel('Epoca')
    ax2.legend(); ax2.grid(True, which='both', ls='-', alpha=0.4)

    ax3 = axes[2]
    ax3.scatter(real_original, pred_original, alpha=0.4, color='darkcyan', s=10)
    max_val = max(real_original.max(), pred_original.max())
    ax3.plot([real_original.min(), max_val], [real_original.min(), max_val], 'r--', lw=2)
    ax3.set_title('Fidelidad del Gemelo Digital (uSv/h)\n(puntos sobre diagonal = buena prediccion)')
    ax3.set_xscale('log'); ax3.set_yscale('log')
    ax3.set_xlabel('Dosis Real (Ley Fisica)'); ax3.set_ylabel('Dosis Predicha (IA)')
    ax3.grid(True, which='both', ls='-', alpha=0.4)

    plt.tight_layout()
    plot_path = os.path.join(FIGURES_DIR, 'pinn_training_evaluation.png')
    plt.savefig(plot_path, dpi=120, bbox_inches='tight')
    print("\n[OK] Entrenamiento completado.")
    print(f"Mejor perdida equilibrada: {best_loss:.6f}")
    print(f"Verifica el grafico en '{plot_path}' para confirmar la alineacion.")


if __name__ == '__main__':
    train()
