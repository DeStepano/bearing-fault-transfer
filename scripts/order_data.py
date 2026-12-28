"""Extract vibration features without fitting anything or using class labels."""
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.fft import rfft, irfft
from src.data import catalog as c, paderborn as p

OUT = Path("outputs/order")
ROOT = Path("data/paderborn")
BANDS = ((500, 30000), (500, 5000), (5000, 12000), (12000, 20000), (20000, 30000))


def features(vibration, rpm):
    """Envelope harmonics, inner first then outer, in shaft orders on a 64 kHz grid."""
    if not 800 < rpm < 1600 or len(vibration) < 224000 or not np.isfinite(vibration).all():
        raise ValueError("Invalid speed or waveform")
    x = vibration[:224000].astype(float)
    x -= x.mean()
    spectrum = rfft(x)
    hz = np.arange(len(spectrum)) / 3.5
    order = hz[:4200] * 60 / rpm
    rows = []
    for lo, hi in BANDS:
        band = irfft(spectrum * ((hz >= lo) & (hz < hi)))
        # Low-frequency part of squared envelope, with a Hann taper.
        power = band**2
        rms = power.mean()**.5
        if rms < 1e-12:
            raise ValueError("Empty vibration band")
        power /= rms**2
        amp = abs(rfft((power-1)*np.hanning(len(x)))[:len(order)]) * (4/len(x))
        row = []
        for center in (4.946, 3.054):
            for harmonic in range(1, 7):
                distance = abs(order - harmonic*center)
                peak = amp[distance <= .045*harmonic].max()
                noise = np.median(amp[(distance > .3) & (distance < .8)])
                row.extend([peak, peak/(noise+1e-9)])
        rows.append(row + [rms, power.std(), power.max()**.5])
    return np.asarray(rows)


def extract(task):
    bearing, keep = task
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        folder = p.extract_archive(ROOT/"archives"/f"{bearing}.rar", Path(tmp), bearing)
        rows = []
        for path in sorted(folder.glob("*.mat")):
            rid = p.parse_record_path(path).record_id
            if rid not in keep:
                continue
            try:
                record = p.load_record(path)
            except ValueError as exc:
                if bearing in c.TEST_BEARINGS or "invalid time axis" not in str(exc):
                    raise
                print("Excluded", rid, flush=True)
                continue
            t = record["time_axis"]
            x = np.interp(t[0]+np.arange(224000)/64000, t, record["signals"][0])
            rpm = record["speed_mean_rpm"]
            rows.append((rid, features(x, rpm), rpm))
        print(bearing, len(rows), rows[0][-1], flush=True)
        return rows


def build():
    OUT.mkdir(exist_ok=True, parents=True)
    with np.load("outputs/upload/paderborn_dev.npz") as dev, np.load("outputs/final-input/paderborn_test.npz") as test:
        ids = np.r_[dev["ids"], test["ids"]]
        y = np.r_[dev["y"], test["y"]]
        split = np.r_[dev["split"], np.repeat("test",len(test["ids"]))]
    assert len(set(ids)) == len(ids) == 1829
    with ProcessPoolExecutor(2) as pool:
        data = {rid:(x,rpm) for rows in pool.map(extract, [(b,set(ids)) for b in c.BEARINGS]) for rid,x,rpm in rows}
    keep = np.isin(ids,list(data))
    assert keep[split=="test"].all() and keep.sum() >= 1750
    ids,y,split = ids[keep],y[keep],split[keep]
    x, rpm = zip(*(data[rid] for rid in ids))
    np.savez_compressed(OUT/"orders.npz", ids=ids, y=y, split=split, x=x, rpm=rpm)


if __name__ == "__main__":
    build()
