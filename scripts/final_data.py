"""Prepare only previously held-out Paderborn windows and the CWRU corpus."""
import hashlib
import json
from pathlib import Path
import numpy as np
from baseline import FILES, cwru, windows
from scripts.prepare import ROOT, prepare
from src.data import catalog as c

OUT = Path("outputs/final-input")


def save(name, xs, ids, labels, modes, train):
    x = np.concatenate(xs).astype(np.float32)
    offsets = np.cumsum([0] + list(map(len, xs)))
    assert len(set(ids)) == len(xs) == len(modes) == len(labels) == len(train)
    assert np.isfinite(x).all() and x.shape[-1] == 512
    hashes = [hashlib.sha256(row.tobytes()).digest() for row in x]
    assert len(set(hashes)) == len(x), "duplicate block"
    np.savez(OUT / name, x=x, offsets=offsets, ids=ids, y=labels, modes=modes, train=train)
    print(name, x.shape, len(ids))


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, sequences in FILES.items():
        for seq in sequences:
            for load, number in enumerate(seq):
                blocks = windows(cwru(number), 48000).reshape(-1, 1, 512)
                rows.append((blocks, f"cwru:{number}", c.LABEL_TO_INDEX[label], f"{load}HP", load < 3))
    save("cwru.npz", *zip(*rows))
    rows = []
    with np.load("outputs/upload/paderborn_dev.npz") as dev:
        seen = dict(zip(dev["hashes"], dev["ids"]))
        dev_blocks = {hashlib.sha256(x.tobytes()).digest() for x in dev["x"].reshape(-1, 3, 512)}
    excluded = {}
    for b in c.TEST_BEARINGS:
        prepare(b, test=True)
        with np.load(ROOT / "blocks" / f"{b}.npz") as f:
            excluded.update({rid:"invalid time axis" for rid in f["rejected"]})
            assert set(f["split"]) == {"test"}
            for x, rid, y, mode, h in zip(f["x"], f["ids"], f["y"], f["condition"], f["hashes"]):
                assert rid.split(":")[1:3] == [b, mode] and y == c.LABEL_TO_INDEX[c.BEARINGS[b]]
                if h in seen:
                    if seen[h].split(":")[:3] != rid.split(":")[:3]:
                        raise ValueError((seen[h],rid))
                    excluded[rid] = "duplicate of " + seen[h]
                    continue
                seen[h] = rid
                assert not any(hashlib.sha256(block.tobytes()).digest() in dev_blocks for block in x)
                rows.append((x, rid, y, mode, False))
    assert len(rows) + len(excluded) == 640
    print(excluded)
    Path("outputs/final-excluded.json").write_text(json.dumps(excluded,indent=2))
    save("paderborn_test.npz", *zip(*rows))
    (OUT / "dataset-metadata.json").write_text(json.dumps(dict(
        title="Bearing paired holdouts", id="stepandem/bearing-paired-holdouts", licenses=[{"name":"other"}])))


if __name__ == "__main__":
    build()
