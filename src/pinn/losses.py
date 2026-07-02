"""Data + physics losses for PINN training."""

import torch


def weighted_mse_loss(pred, target):
    """MSE with 5x weight on high-severity (scaled) targets."""
    weights = torch.ones_like(target)
    weights[target > 0.5] *= 5.0
    return torch.mean(weights * (pred - target) ** 2)


def physics_loss_fn(x_tensor, y_pred):
    """
    Penalizes physically inconsistent predictions:
      - loss_blindaje: dose must not increase with shielding thickness
        (d(dosis)/d(espesor) should be <= 0)
      - loss_lluvia: under rain, ground deposition should not fall far
        below air activity (wet deposition should dominate dry)
    """
    dosis_pred = y_pred[:, 0]
    aire_pred = y_pred[:, 1]
    suelo_pred = y_pred[:, 2]

    grad_espesor = torch.autograd.grad(dosis_pred.sum(), x_tensor, create_graph=True)[0][:, 0]
    loss_blindaje = torch.mean(torch.relu(grad_espesor))

    lluvia = x_tensor[:, 3]
    ratio_suelo_aire = suelo_pred / (aire_pred + 1e-6)
    loss_lluvia = torch.mean(lluvia * torch.relu(0.1 - ratio_suelo_aire))

    return loss_blindaje + 0.5 * loss_lluvia
