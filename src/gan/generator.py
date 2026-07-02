"""GAN generator network: latent noise -> full physical scenario vector."""

import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim: int, data_dim: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 512),
            nn.SiLU(),
            nn.Linear(512, data_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.main(x)
