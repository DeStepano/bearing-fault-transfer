"""Create local demo inputs from two validation records without publishing raw data."""
import tempfile
from pathlib import Path

import numpy as np

from src.data import catalog as c, paderborn as p
from scripts.prepare import ROOT


def example(bearing):
    if bearing not in c.VAL_BEARINGS:
        raise ValueError(bearing)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = p.extract_archive(ROOT / "archives" / f"{bearing}.rar", Path(tmp), bearing)
        record = p.load_record(folder / f"{c.BASELINE_CONDITION}_{bearing}_1.mat")
    t = record["time_axis"]
    grid = t[0] + np.arange(4 * c.FS_NOMINAL) / c.FS_NOMINAL
    x = p.to_12khz(np.stack([np.interp(grid, t, ch) for ch in record["signals"]]))
    out = Path("outputs/examples")
    out.mkdir(exist_ok=True, parents=True)
    np.savetxt(out / f"{bearing}.csv", x.T, fmt="%.9g", delimiter=",",
               header=",".join(c.CONTRACT_CHANNELS), comments="")


if __name__ == "__main__":
    for b in ("K004", "KI05", "KI17"):
        example(b)
