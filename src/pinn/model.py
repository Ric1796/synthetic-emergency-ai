"""PINN forward model: 5 physical inputs -> 3 physical outputs."""

import torch.nn as nn


class PINNForwardModel(nn.Module):
    """Digital twin of the GPM physics: predicts dose rate, air activity and
    ground contamination from (thickness, distance, wind, rain, emission rate)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 3),
        )

    def forward(self, x):
        return self.net(x)
