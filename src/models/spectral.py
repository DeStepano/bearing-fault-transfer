"""Independent spectral correction of 512-sample sensor blocks before Mantis."""
import math

import torch
from torch import nn


class SpectralAdapter(nn.Module):
    """Map [batch, channels, 512] to float32 of the same shape.

    A shared MLP sees only one channel at a time. At 12 kHz, each band
    contains 16 consecutive bins (375 Hz), starting after DC.
    By default the adapter preserves phase and loads the original S weights.
    Set phase=True for an experimental phase head, initially the identity.
    """

    def __init__(self, *, phase=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.phase_head = nn.Linear(16, 16) if phase else None
        if self.phase_head is not None:
            nn.init.zeros_(self.phase_head.weight)
            nn.init.zeros_(self.phase_head.bias)

    def forward(self, x, present=None, return_gains=False):
        if x.ndim != 3 or x.shape[-1] != 512 or not x.shape[1]:
            raise ValueError("Expected [batch, channels, 512]")
        if present is None:
            present = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if present.shape != x.shape[:2] or present.device != x.device:
            raise ValueError("Expected [batch, channels] mask on the input device")
        if present.dtype != torch.bool or not present.any(1).all():
            raise ValueError("Each example needs a valid channel")
        x = x.float().masked_fill(~present[..., None], 0)
        spectrum = torch.fft.rfft(x, norm="ortho")
        bands = spectrum[..., 1:].unflatten(-1, (16, 16))
        energy = (bands.abs().square().mean(-1) + 1e-8).log()
        features = energy - energy.mean(-1, keepdim=True)
        gains = torch.exp(math.log(2) * self.net(features).float().tanh())
        gains = gains.masked_fill(~present[..., None], 1)
        corrected = (bands * gains[..., None]).flatten(-2)
        if self.phase_head is not None:
            angles = (math.pi / 4) * self.phase_head(features).float().tanh()
            angles = angles.repeat_interleave(16, dim=-1)[..., :-1]
            # The Nyquist coefficient, like DC, must stay real for a real signal.
            rotated = corrected[..., :-1] * torch.polar(torch.ones_like(angles), angles)
            corrected = torch.cat([rotated, corrected[..., -1:]], -1)
        corrected = torch.cat([spectrum[..., :1], corrected], -1)
        out = torch.fft.irfft(corrected, n=512, norm="ortho")
        return (out, gains) if return_gains else out


def masked_mean(z, present):
    if not present.any(1).all():
        raise ValueError("No valid channels")
    return z.masked_fill(~present[..., None], 0).sum(1) / present.sum(1, keepdim=True)
