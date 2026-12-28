import unittest
import torch
from src.models.spectral import SpectralAdapter, masked_mean


class SpectralTests(unittest.TestCase):
    def test_masks(self):
        adapter = SpectralAdapter()
        mask = torch.tensor([[bool(n & k) for k in (4,2,1)] for n in range(1,8)])
        x = torch.randn(7,3,512)
        hidden = x.masked_fill(~mask[..., None], float("nan"))
        out, gains = adapter(hidden, mask, True)
        torch.testing.assert_close(out, x.masked_fill(~mask[..., None], 0), atol=1e-5, rtol=0)
        torch.testing.assert_close(gains, torch.ones_like(gains))
        torch.testing.assert_close(masked_mean(hidden, mask), masked_mean(out, mask))
        with self.assertRaises(ValueError):
            adapter(x, mask & False)

    def test_bands(self):
        model = SpectralAdapter()
        with torch.no_grad():
            model.net[-1].bias[0] = 10
        t = torch.arange(512) * (2*torch.pi/512)
        x = (3 + t.sin() + (35*t).sin())[None,None]
        out = model(x, torch.ones(1,1,dtype=torch.bool))
        torch.testing.assert_close(out, x+t.sin(), atol=1e-5, rtol=0)

    def test_all_bins_and_bounds(self):
        model = SpectralAdapter()
        with torch.no_grad():
            model.net[-1].bias.copy_(torch.linspace(-10, 10, 16))
        # An impulse has nonzero amplitude in all bins, including Nyquist.
        x = torch.zeros(1, 1, 512)
        x[..., 0] = 1
        out, g = model(x, return_gains=True)
        self.assertTrue(((g >= .5) & (g <= 2)).all())
        fft = torch.fft.rfft(out)
        torch.testing.assert_close(fft[..., 0].real, torch.ones(1, 1))
        torch.testing.assert_close(fft[..., 1:].real, g.repeat_interleave(16, -1))
        torch.testing.assert_close(fft.imag, torch.zeros_like(fft.imag))

    def test_phase_preserves_magnitude(self):
        model = SpectralAdapter(phase=True)
        x = torch.randn(2, 3, 512)
        torch.testing.assert_close(model(x), x, atol=1e-5, rtol=0)
        with torch.no_grad():
            model.phase_head.bias.fill_(1.)
        before = torch.fft.rfft(x)
        after = torch.fft.rfft(model(x))
        torch.testing.assert_close(after.abs(), before.abs(), atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(after[..., [0, -1]], before[..., [0, -1]])
        angle = (torch.pi / 4) * torch.tensor(1.).tanh()
        torch.testing.assert_close(after[..., 1:-1], before[..., 1:-1] * torch.exp(1j * angle),
                                   atol=3e-5, rtol=1e-5)

    def test_channel_independence(self):
        model = SpectralAdapter(phase=True)
        with torch.no_grad():
            model.net[-1].weight.fill_(.02)
            model.phase_head.weight.fill_(.03)
        x = torch.randn(3, 3, 512)
        x[:, 1] = 0
        x[:, 2] = 2
        y = model(x)
        torch.testing.assert_close(y[:, 1:], x[:, 1:], atol=1e-5, rtol=0)
        torch.testing.assert_close(y[:, :1], model(x[:, :1]), atol=1e-5, rtol=0)
        with self.assertRaises(ValueError):
            model(x[..., :-1])
