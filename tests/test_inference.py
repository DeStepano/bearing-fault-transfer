import csv
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.models.inference import BearingPredictor
from src.models.spectral import SpectralAdapter


class InferenceTests(unittest.TestCase):
    def test_masks(self):
        model = BearingPredictor(nn.Flatten(), nn.Linear(512, 3), SpectralAdapter())
        mask = torch.tensor([[bool(n & k) for k in (4, 2, 1)] for n in range(1, 8)])
        x = torch.randn(7, 3, 512)
        out = model(x, mask)
        torch.testing.assert_close(out, model(x.masked_fill(~mask[..., None], float("nan")), mask))
        for i in range(7):
            torch.testing.assert_close(out[i:i+1], model(x[i:i+1], mask[i:i+1]))
        with self.assertRaises(ValueError):
            model(x, ~torch.ones_like(mask))
        with self.assertRaises(ValueError):
            model(x.fill_(float("nan")), mask)

    def test_kaggle_parity(self):
        root = Path("outputs/kaggle")
        dev = Path("outputs/upload/paderborn_dev.npz")
        if not dev.exists() or not (root / "main_S_42.pt").exists():
            self.skipTest("Download the reviewed pilot first")
        with np.load(dev) as data:
            idx = next(i for i, rid in enumerate(data["ids"]) if ":KI05:" in rid)
            rid = data["ids"][idx]
            x = torch.from_numpy(data["x"][idx])
        for name in ("main_B_42", "main_S_42"):
            model = BearingPredictor.load(root / (name + ".pt"))
            with (root / (name + ".csv")).open() as f:
                row = next(r for r in csv.DictReader(f) if r["record_id"] == rid)
            actual = model.predict_record(x, torch.ones(16, 3, dtype=torch.bool))
            expected = [float(row[k]) for k in ("p_normal", "p_inner", "p_outer")]
            np.testing.assert_allclose(actual.numpy(), expected, atol=2e-5, rtol=0)
            mask = torch.tensor([[bool(n & k) for k in (4, 2, 1)] for n in range(1, 8)])
            hidden = x[:7].masked_fill(~mask[..., None], float("nan"))
            torch.testing.assert_close(model(x[:7], mask), model(hidden, mask))
