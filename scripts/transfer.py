"""Evaluate the modulation detector and an optional Paderborn contrast baseline."""
from src.models.modulation import predict, CUTOFF
import json
from src.models.harmonic import spectra
from baseline import cwru, FILES, LABELS
from zipfile import ZipFile
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.io import loadmat
from sklearn.metrics import f1_score, confusion_matrix


def contrast(raw, rpm, orders):
    # Compare each impact frequency to nearby background in the same recording.
    s = raw[:6, :4200].astype(float)
    s /= np.repeat(np.median(s.reshape(6, 56, 75), axis=2), 75, axis=1).clip(1e-10)
    candidates = np.array(orders)[:, None, None] + np.linspace(-.04, .04, 41)[None, :, None]
    bins = np.rint(candidates * np.arange(1, 7) * rpm * 3.5 / 60).astype(int)
    peaks = np.maximum.reduce([s[:, bins + offset] for offset in (-1, 0, 1)])
    return np.log1p(peaks).mean(axis=3).max(axis=2).mean(axis=0)


def external():
    for label, series in FILES.items():
        for row in series:
            for n in row:
                key = f"X{n:03d}RPM"
                x = resample_poly(cwru(n)[:168000], 4, 3)
                d = loadmat(f"data/{n}.mat", variable_names=[key])
                rpm = d[key].item() if key in d else {98:1772, 99:1750}[n]
                yield "CWRU", str(n), LABELS.index(label), x, rpm
    with ZipFile("outputs/hust.zip") as archive:
        files = {Path(path).name: path for path in archive.namelist()}
        for name, digest in json.loads(Path('scripts/hust_checksums.json').read_text()).items():
            raw = archive.read(files[name])
            if sha256(raw).hexdigest() != digest:
                raise ValueError(name)
            d = loadmat(BytesIO(raw))
            x = resample_poly(d["data"].ravel()[:179200].astype(float), 5, 4)
            yield "HUST", name, "NIO".index(name[0]), x, d["fs"].item()*60


def source_threshold():
    from scripts.bag_check import CACHE, OUT
    with np.load(OUT/"regimes.npz") as d:
        dev = (d["split"] != "test") & (d["y"] == 0)
        speeds = dict(zip(d["ids"][dev], d["rpm"][dev]))
    healthy = []
    for g in sorted({key.split(":")[1] for key in speeds}):
        with np.load(CACHE/f"{g}.npz") as cache:
            for key, s in zip(cache["ids"], cache["x"]):
                if key in speeds:
                    healthy.append(contrast(s, speeds[key], (4.9469, 3.0530)).max())
    assert len(healthy) == len(speeds)
    threshold = np.quantile(healthy, .99)
    print(len(healthy), np.quantile(healthy,[0,.50,.9,.95,.99,1]))
    return threshold


def evaluate():
    threshold = source_threshold() if Path("outputs/order/regimes.npz").exists() else None
    rows = []
    for dataset, name, label, x, rpm in external():
        size = 5 if dataset == "CWRU" else int(name[1])
        pred, score = predict(x, 64000, rpm, 6200+size)
        reference = None
        if size == 5 and threshold is not None:
            v = contrast(spectra(x), rpm, (5.4152, 3.5848))
            reference = int(v.argmax()+1) if v.max() > threshold else 0
        rows.append((dataset, 6200+size, name, label, *score, CUTOFF, pred, reference))
    df = pd.DataFrame(rows, columns="dataset size file true inner outer threshold pred contrast_pred".split())
    assert len(df) == 65 and df.file.is_unique
    for dataset, t in df.groupby(["dataset", "size"]):
        print(dataset, confusion_matrix(t.true, t.pred), f1_score(t.true,t.pred,average="macro"))
    t = df[df["size"] != 6205]
    print("new", confusion_matrix(t.true, t.pred), f1_score(t.true,t.pred,average="macro"))
    df.to_csv("reports/transfer.csv",index=False)


if __name__ == "__main__":
    evaluate()
