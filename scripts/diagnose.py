"""Compare each bearing's spectrum with training bearings at the same load."""
import csv
from pathlib import Path

import numpy as np
from src.data import catalog as c


def spectral_features(x):
    # Same bins and centering as the adapter. Pool within recording, then bearing.
    x = x.astype(np.float64)
    rms = np.sqrt(np.mean(x**2, axis=(1, 3)))
    fft = np.fft.rfft(x, norm="ortho")[..., 1:]
    power = np.mean(np.abs(fft.reshape(*fft.shape[:-1], 16, 16))**2, axis=-1)
    logp = np.log(power + 1e-8)
    return rms, (logp - logp.mean(-1, keepdims=True)).mean(1)


def main():
    with np.load("outputs/upload/paderborn_dev.npz") as data:
        groups = np.array([r.split(":")[1] for r in data["ids"]])
        conditions = data["condition"]
        assert set(groups) == set(c.TRAIN_BEARINGS + c.VAL_BEARINGS)
        assert set(conditions) == set(c.CONDITIONS) - {c.SPEED_SHIFT_CONDITION}
        rms, profile = spectral_features(data["x"])
    rows = []
    for condition in sorted(set(conditions)):
        for i, channel in enumerate(c.CHANNELS):
            stats = {}
            for b in sorted(set(groups)):
                mask = (groups == b) & (conditions == condition)
                stats[b] = (np.median(rms[mask, i]), np.median(profile[mask, i], axis=0))
            for b, (level, shape) in stats.items():
                distances = {k: np.linalg.norm(shape - stats[k][1])
                             for k in c.TRAIN_BEARINGS if k != b}
                nearest = min(distances, key=distances.get)
                row = dict(condition=condition, channel=channel, bearing=b, rms=level, nearest=nearest)
                for label in c.LABELS:
                    row[label] = min(d for k, d in distances.items() if c.BEARINGS[k] == label)
                rows.append(row)
                if b == "KI05":
                    print(condition, channel, nearest, np.round([row[k] for k in c.LABELS], 3))
    with Path("outputs/spectra.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
