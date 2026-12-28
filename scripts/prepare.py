"""Prepare development records only. Run python -m scripts.prepare."""
import tempfile
from pathlib import Path

import numpy as np

from src.data import catalog as c, paderborn as p
from src.data.splits import assign_paderborn_role

ROOT = Path("data/paderborn")


# These exact development records were interpolated in the original Mantis run.
# Keep the stricter default for every other record and all new experiments.
LEGACY_GAPS = {
    "paderborn:K001:N15_M07_F04:18",
    "paderborn:K001:N15_M07_F04:19",
    "paderborn:K001:N15_M07_F10:10",
    "paderborn:K001:N15_M07_F10:17",
    "paderborn:K003:N15_M01_F10:02",
    "paderborn:K003:N15_M01_F10:14",
    "paderborn:K003:N15_M07_F04:16",
    "paderborn:K004:N15_M01_F10:15",
    "paderborn:K004:N15_M01_F10:17",
    "paderborn:KI01:N15_M01_F10:01",
    "paderborn:KI01:N15_M07_F04:10",
    "paderborn:KI01:N15_M07_F10:13",
    "paderborn:KI04:N15_M07_F04:06",
    "paderborn:KI04:N15_M07_F04:09",
    "paderborn:KI04:N15_M07_F10:08",
}


def prepare(b, *, test=False):
    if b not in (c.TEST_BEARINGS if test else c.TRAIN_BEARINGS + c.VAL_BEARINGS):
        raise ValueError(b)
    cache = ROOT / "blocks"
    cache.mkdir(exist_ok=True)
    out = cache / f"{b}.npz"
    if out.exists():
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = p.extract_archive(ROOT / "archives" / f"{b}.rar", Path(tmp), b)
        blocks, ids, hashes, conditions, rates, flags = [], [], [], [], [], []
        rejected = []
        for path in sorted(folder.glob("*.mat")):
            rp = p.parse_record_path(path)
            if rp.bearing_id != b or not 1 <= rp.repeat <= c.REPEATS:
                raise ValueError(path)
            if assign_paderborn_role(b, rp.condition) not in (("test",) if test else ("train", "val")):
                continue
            try:
                # Reproduce legacy development blocks, interpolated across gaps.
                # The test and new order experiments use the strict 1 ms limit.
                record = p.load_record(path, max_gap_s=float("inf") if rp.record_id in LEGACY_GAPS else .001)
            except ValueError as exc:
                if not test or "invalid time axis" not in str(exc):
                    raise
                rejected.append(rp.record_id)
                print("Rejected", rp.record_id, str(exc).split("invalid time axis")[-1])
                continue
            q = p.signal_quality(record["signals"])
            if q["constant"] or q["has_nan"]:
                raise ValueError(path)
            t = record["time_axis"]
            grid = np.arange(t[0], min(t[-1], t[0] + c.DURATION_S), 1 / c.FS_NOMINAL)
            x = p.to_12khz(np.stack([np.interp(grid, t, ch) for ch in record["signals"]]))
            starts = p.select_intervals(x.shape[-1] // 2048)
            if len(starts) != 4:
                raise ValueError(path)
            blocks.append(np.stack([x[:, i:i+512] for i in p.block_indices_512(x.shape[-1], starts)]))
            ids.append(rp.record_id)
            conditions.append(rp.condition)
            hashes.append(q["signal_sha256"])
            rates.append(record["fs_effective_time_axis"])
            flags.append(q["clipped_channels"])
        if len(ids + rejected) != (80 if test else 60) or len(set(ids + rejected)) != len(ids + rejected):
            raise ValueError((b, len(ids)))
        np.savez(out, rejected=np.array(rejected, dtype=str), x=blocks, ids=ids, hashes=hashes, condition=conditions,
                 rates=rates, clipped=flags, y=np.full(len(ids), c.LABEL_TO_INDEX[c.BEARINGS[b]]),
                 split=np.repeat("test" if test else ("train" if b in c.TRAIN_BEARINGS else "val"), len(ids)))
        print(b, len(ids), flush=True)


if __name__ == "__main__":
    for bearing in c.TRAIN_BEARINGS + c.VAL_BEARINGS:
        if (ROOT / "archives" / f"{bearing}.rar").exists():
            prepare(bearing)
        else:
            print("Missing", bearing)
