"""Offline inference for the B/S pilot checkpoints. Input is preprocessed at 12 kHz."""
from pathlib import Path
import sys

import torch
from torch import nn
from safetensors.torch import load_file

from .spectral import SpectralAdapter, masked_mean


class BearingPredictor(nn.Module):
    def __init__(self, encoder, head, adapter=None, fusion=masked_mean):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.adapter = adapter
        self.fusion = fusion
        self.eval()

    @classmethod
    def load(cls, checkpoint, deps=Path("outputs/deps"), device="cpu"):
        wheel = deps / "mantis_tsfm-1.1.0-py3-none-any.whl"
        if str(wheel) not in sys.path:
            sys.path.insert(0, str(wheel))
        from mantis.architecture import Mantis8M
        encoder = Mantis8M(device=device)
        weights = load_file(str(deps / "model.safetensors"))
        for j in range(2):
            key = f"tokgen_unit.scalar_encoders.{j}.scales"
            weights.setdefault(key, dict(encoder.named_buffers())[key])
        encoder.load_state_dict(weights, strict=True)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, 3))
        head.load_state_dict(state["head"])
        adapter = None
        if state["adapter"] is not None:
            adapter = SpectralAdapter()
            adapter.load_state_dict(state["adapter"])
        return cls(encoder, head, adapter).to(device).requires_grad_(False)

    @torch.inference_mode()
    def forward(self, x, present):
        if x.ndim != 3 or x.shape[1] not in (1, 3) or x.shape[2] != 512 or not len(x):
            raise ValueError("Expected [blocks, 1 or 3, 512]")
        if present.dtype != torch.bool or present.shape != x.shape[:2] or not present.any(1).all():
            raise ValueError("Expected a nonempty boolean mask for every block")
        if not torch.isfinite(x[present]).all():
            raise ValueError("Non-finite values in a present channel")
        x = x.float()
        if self.adapter is not None:
            x = self.adapter(x, present)
        z = self.encoder(x[present].unsqueeze(1))
        channels = z.new_zeros((*present.shape, z.shape[-1]))
        channels[present] = z
        return self.head(self.fusion(channels, present))

    def predict_record(self, x, present):
        return self(x, present).softmax(-1).mean(0)
