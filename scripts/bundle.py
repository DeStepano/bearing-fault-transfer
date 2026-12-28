"""Bundle only development blocks and pinned public dependencies for a private Kaggle dataset."""
from pathlib import Path
import json
import shutil
import zipfile
import numpy as np
from src.data import catalog as c
from scripts.prepare import ROOT


def build():
    out = Path("outputs/upload")
    out.mkdir(parents=True, exist_ok=True)
    arrays = []
    for b in c.TRAIN_BEARINGS + c.VAL_BEARINGS:
        with np.load(ROOT / "blocks" / f"{b}.npz") as data:
            assert data["x"].shape == (60, 16, 3, 512)
            assert all(r.split(":")[1] == b for r in data["ids"])
            assert set(data["condition"]) == set(c.CONDITIONS) - {c.SPEED_SHIFT_CONDITION}
            assert set(data["split"]) == ({"train"} if b in c.TRAIN_BEARINGS else {"val"})
            assert set(data["y"]) == {c.LABEL_TO_INDEX[c.BEARINGS[b]]}
            arrays.append(dict(data))
    merged = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    assert len(set(merged["ids"])) == 1200
    keep = {}
    for idx in np.argsort(merged["ids"]):
        h = merged["hashes"][idx]
        first = keep.setdefault(h, idx)
        if first != idx:
            pair = [r.split(":") for r in merged["ids"][[first, idx]]]
            if pair[0][:3] != pair[1][:3]:
                raise ValueError(f"Cross-group duplicate {pair}")
            print("Duplicate", merged["ids"][idx], "kept", merged["ids"][first])
    indices = sorted(keep.values())
    merged = {k: v[indices] for k,v in merged.items()}
    assert np.isfinite(merged["x"]).all()
    np.savez(out / "paderborn_dev.npz", **merged)
    with zipfile.ZipFile(next(Path("outputs/deps").glob("mantis_tsfm-1.1.0-*.whl"))) as wheel:
        assert "mantis/architecture/version1.py" in wheel.namelist()
    for name in ["model.safetensors", "config.json", "mantis_tsfm-1.1.0-py3-none-any.whl"]:
        shutil.copyfile(Path("outputs/deps") / name, out / name)
    meta = dict(title="Bearing development windows 512", id="stepandem/bearing-development-windows-512",
                licenses=[{"name":"other"}])
    (out / "dataset-metadata.json").write_text(json.dumps(meta))
    print(merged["x"].shape, merged["rates"].min(), merged["rates"].max())


if __name__ == "__main__":
    build()
