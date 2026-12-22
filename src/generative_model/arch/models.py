"""Fully convolutional WGAN-GP pair (spatial GAN, Jetchev et al. 2016; Laloy et al. 2018)."""

import torch.nn as nn

SCALE = 32  # output pixels per latent cell (five 2x upsamplings)

class GeneratorModel(nn.Module):
    def __init__(self, z_ch: int = 64, dims: tuple = (256, 128, 64, 32, 32)):
        super().__init__()
        def block(c_in, c_out, up=True):
            ops = [nn.Upsample(scale_factor=2)] if up else []
            return nn.Sequential(*ops, nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))
        self.z_ch = z_ch
        self.net = nn.Sequential(
            block(z_ch, dims[0], up=False), block(dims[0], dims[0]),
            *[block(a, b) for a, b in zip(dims, dims[1:])],
            nn.Conv2d(dims[-1], 1, 3, padding=1), nn.Tanh(),
        )
    def forward(self, z):
        return self.net(z)

class CriticModel(nn.Module):
    """Five stride-2 convs (no norm layers: WGAN-GP penalty is per sample)."""
    def __init__(self, dims: tuple = (32, 64, 128, 256, 256)):
        super().__init__()
        layers = [m for a, b in zip((1, *dims), dims) for m in (nn.Conv2d(a, b, 5, stride=2, padding=2), nn.LeakyReLU(0.2, inplace=False))]
        self.net = nn.Sequential(*layers, nn.Conv2d(dims[-1], 1, 1))
    def forward(self, x):
        return self.net(x).mean(dim=(1, 2, 3))
