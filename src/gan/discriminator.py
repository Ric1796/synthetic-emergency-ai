"""GAN discriminator network: scores a scenario vector as real vs. generated."""

import torch.nn as nn


class Discriminator(nn.Module):
    def __init__(self, data_dim: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(data_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.main(x)
