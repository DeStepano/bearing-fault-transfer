"""Detect periodic impacts from one vibration record, without fitted weights."""
import numpy as np
from scipy.signal import resample_poly
from src.models.harmonic import spectra

# (bore, outside diameter, ball diameter, ball count) from Hong & Thuan.
GEOMETRY = {4:(20,47,7.6,8), 6:(30,62,9.,9), 7:(35,72,11.,9), 8:(40,80,12.,9)}
# Rounded midpoint of the gap observed on the two 6205 development subsets.
CUTOFF = .28


def modulation(raw, rpm, size):
    if size == 6205:
        orders, width = (5.4152, 3.5848), .04
    else:
        bore, outside, ball, count = GEOMETRY[size-6200]
        ratio = 2 * ball / (bore + outside)
        orders = (count/2*(1+ratio), count/2*(1-ratio))
        width = .12  # pitch diameter approximated by mean of bore and OD
    candidates = np.array(orders)[:, None, None] + np.linspace(-width, width, round(width*1000)+1)[None, :, None]
    bins = np.rint(candidates * np.arange(1, 7) * rpm * 3.5 / 60).astype(int)
    s = raw[:6]
    peaks = np.maximum.reduce([s[:, bins + offset] for offset in (-1, 0, 1)])
    return peaks.mean(axis=0).mean(axis=2).max(axis=1)


def predict(signal, sample_rate, rpm, size):
    """Return class (0 normal, 1 inner, 2 outer) and two modulation amplitudes."""
    if size not in range(6204, 6209) or not 1300 <= rpm <= 1810:
        raise ValueError("Expected bearing 6204–6208 and speed 1300–1810 rpm")
    if sample_rate not in (48000, 51200, 64000):
        raise ValueError("Expected 48000, 51200 or 64000 Hz")
    n = int(3.5 * sample_rate)
    x = np.asarray(signal, dtype=float)[:n]
    if x.shape != (n,) or not np.isfinite(x).all() or np.ptp(x) == 0:
        raise ValueError("Expected at least 3.5 seconds of finite, nonconstant vibration")
    if sample_rate != 64000:
        x = resample_poly(x, 64000, sample_rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = spectra(x)
    if not np.isfinite(raw).all():
        raise ValueError("Insufficient spectral energy")
    score = modulation(raw, rpm, size)
    return (int(score.argmax()+1) if score.max() > CUTOFF else 0), score
