"""Extract envelope spectra from Paderborn archives without fitting a model."""
import os
for key in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import uniform_filter1d
from scripts.order_data import ROOT, OUT, p, c

CACHE = OUT/"cyclic"
from src.models.harmonic import N, spectra


def extract(task):
    bearing,keep = task
    dest = CACHE/f"{bearing}.npz"
    if dest.exists():
        return
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        folder = p.extract_archive(ROOT/"archives"/f"{bearing}.rar",Path(tmp),bearing)
        rows = {}
        for path in sorted(folder.glob("*.mat")):
            rid = p.parse_record_path(path).record_id
            if rid not in keep:
                continue
            rec = p.load_record(path)
            t = rec["time_axis"]
            x = np.interp(t[0]+np.arange(N)/64000,t,rec["signals"][0])
            rows[rid] = spectra(x)
        assert set(rows)==keep
        np.savez(dest,ids=list(rows),x=np.stack(list(rows.values())))
        print(bearing,len(rows),flush=True)


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    ids = np.load(OUT/"regimes.npz")["ids"]
    tasks = [(b,{i for i in ids if i.split(":")[1]==b}) for b in c.TRAIN_BEARINGS+c.VAL_BEARINGS+c.TEST_BEARINGS]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(extract,tasks))
