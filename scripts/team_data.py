"""Recover the team's exact historical CSV without committing a second copy."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np

SOURCE = "7257a1979f66f4c1d3948b6d6da098f126890d06:paderborn.csv"
DIGEST = "87d3f0824dd1f409d273c54842395145834bdd4c53e71f81a3eb30130082e55e"
PLUS = "4106cf64e46a42ddb61c87669dd7b3fdbde1a9876bb11e6919cfc1f5e5861f18"
OUT = Path("outputs/team-input")
CSV = Path("data/team_paderborn.csv")


def restore():
    if not CSV.exists():
        raw = subprocess.check_output(["git","show",SOURCE])
        assert hashlib.sha256(raw).hexdigest() == DIGEST
        CSV.parent.mkdir(exist_ok=True)
        CSV.write_bytes(raw)
    assert hashlib.sha256(CSV.read_bytes()).hexdigest() == DIGEST
    return CSV


def load():
    with restore().open() as f:
        reader = csv.reader(f)
        assert next(reader) == ["bearing","condition","label","measurement","start"] + [
            f"{name}_{i}" for name in ("vibration_1","phase_current_1","phase_current_2") for i in range(512)]
        rows = list(reader)
    x = np.array([r[5:] for r in rows],dtype=np.float32).reshape(1240,3,512)
    y = np.array([int(r[2]) for r in rows])
    modes = np.array([r[1] for r in rows])
    ids = np.array([":".join((r[0],r[1],r[3],r[4])) for r in rows])
    assert len(set(ids)) == 1240 and np.isfinite(x).all()
    assert len({v.tobytes() for v in x}) == len(x)
    assert all({"K0":0,"KA":1,"KI":2,"KB":3}[r[0][:2]] == label for r,label in zip(rows,y))
    for mode in set(modes):
        assert np.bincount(y[modes==mode]).tolist() == [60,110,110,30]
    return dict(ids=ids,x=x,y=y,modes=modes)


def build():
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez(OUT / "team.npz", **load())
    weights = OUT / "plus-model.safetensors"
    if not weights.exists():
        subprocess.run(["curl","-fsSL","--retry","3","-o",str(weights),
                        "https://huggingface.co/paris-noah/MantisPlus/resolve/c379ffe7c68dd1eb35afbc9b2c8e112425b01db4/model.safetensors"],check=True)
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==PLUS
    (OUT/"dataset-metadata.json").write_text(json.dumps(dict(id="stepandem/bearing-team-plus",
        title="Bearing team plus",licenses=[{"name":"other"}])))


if __name__ == "__main__":
    build()
