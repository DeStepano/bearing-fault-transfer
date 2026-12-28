"""Validate bearing classifiers on held-out CWRU loads."""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ["normal", "inner", "outer"]
# Columns correspond to motor loads 0, 1, 2, 3 HP. Outer faults at 6 o'clock.
FILES = {
    "normal": [(97, 98, 99, 100)],
    "inner": [(109, 110, 111, 112), (213, 214, 215, 217)],
    "outer": [(135, 136, 137, 138), (238, 239, 240, 241)],
}


def cwru(number):
    path = Path(f"data/{number}.mat")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(f"https://engineering.case.edu/sites/default/files/{path.name}", tmp)
        tmp.replace(path)
    key = f"X{int(number):03d}_DE_time"
    mat = loadmat(path, variable_names=[key])
    return mat[key].ravel()


def windows(signal, fs):
    x = resample_poly(signal, 12000, fs)
    if len(x) < 2048 or not np.isfinite(x).all():
        raise ValueError("Invalid or short vibration signal")
    return x[:len(x) // 2048 * 2048].reshape(-1, 2048)


def features(x):
    x = x - x.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(x**2, axis=1))
    z = x / np.maximum(rms[:, None], 1e-12)
    power = abs(np.fft.rfft(z * np.hanning(x.shape[1]))[:, 1:])**2
    bands = power.reshape(len(x), 16, -1).sum(axis=2)
    return np.column_stack((rms, abs(z).max(axis=1), (z**4).mean(axis=1),
                            np.log1p(bands)))


def main():
    import torch
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Training requires Kaggle T4")
    records = [(load, label, features(windows(cwru(row[load]), 48000)))
               for label, rows in FILES.items() for row in rows for load in range(3)]
    print(len(records), "records,", sum(len(x) for _, _, x in records), "windows")
    for model in [DummyClassifier(strategy="prior"),
                  make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                  RandomForestClassifier(n_estimators=200, random_state=42)]:
        truth, pred, scores = [], [], []
        for held in range(3):
            train = [(y, x) for load, y, x in records if load != held]
            # Equal number of windows per class and equal contribution per file.
            n = min(len(x) for _, x in train) // 2 * 2
            def sample(y, x):
                count = n // len(FILES[y])
                return x[np.linspace(0, len(x)-1, count, dtype=int)]
            batches = [(y, sample(y, x)) for y, x in train]
            model.fit(np.vstack([x for _, x in batches]),
                      np.concatenate([np.repeat(y, len(x)) for y, x in batches]))
            actual, guesses = [], []
            for load, y, x in records:
                if load == held:
                    actual.append(y)
                    guesses.append(model.classes_[model.predict_proba(x).mean(0).argmax()])
            scores.append(f1_score(actual, guesses, average="macro"))
            truth.extend(actual)
            pred.extend(guesses)
        print(type(model).__name__, np.round(scores, 3), "mean", round(float(np.mean(scores)), 3))
        print(confusion_matrix(truth, pred, labels=LABELS))


if __name__ == "__main__":
    main()
