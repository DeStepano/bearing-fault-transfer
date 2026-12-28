"""Check a Colab result archive in isolation before making weights available to the demo."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import pandas as pd
import torch

from scripts.colab_metrics import summarize
from scripts.final_review import review as check_control
from scripts.team_review import review as check_team

SEEDS = (42,123,2026)


def allowed_files():
    names = {"metrics.csv","masks.png","outputs/team/device.json","outputs/final/run.json"}
    for corpus in ("cwru","paderborn"):
        names.add(f"outputs/team/{corpus}_team.csv")
        for seed in SEEDS:
            for name in ("joint","channel"):
                names.add(f"outputs/team/{corpus}_{name}_{seed}.pt")
            for name in ("B","S"):
                for suffix in ("csv","pt"):
                    names.add(f"outputs/final/{corpus}_{name}_{seed}.{suffix}")
    return names


def stage(archive, dest):
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist())!=sorted(allowed_files()):
            raise ValueError("Unexpected archive contents")
        for name in sorted(allowed_files()):
            if z.getinfo(name).file_size>16*1024**2:
                raise ValueError(name)
            path=dest/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,path.open("wb") as out:
                shutil.copyfileobj(src,out)
    for path in (dest/"outputs").glob("*/*.pt"):
        state=torch.load(path,map_location="cpu",weights_only=True)
        expected=("model","adapter","epoch","score","mean","std","zm","zs") if path.parent.name=="team" else ("head","adapter")
        if set(state)!=set(expected):
            raise ValueError(path.name)
        if (state["adapter"] is not None) != any(t in path.name for t in ("_joint_","_S_")):
            raise ValueError(path.name)
        for value in state.values():
            for item in value.values() if isinstance(value,dict) else [value]:
                if torch.is_tensor(item) and not torch.isfinite(item).all():
                    raise ValueError(path.name)
    for meta in ("team/device.json","final/run.json"):
        info=json.loads((dest/"outputs"/meta).read_text())
        if tuple(info["seeds"])!=SEEDS or not info["gpu"]:
            raise ValueError(meta)
    inputs=dest/"inputs"
    inputs.mkdir()
    for p in [Path("outputs/team-input/team.npz"),Path("outputs/final-input/cwru.npz"),
              Path("outputs/final-input/paderborn_test.npz")]:
        (inputs/p.name).symlink_to(p.resolve(strict=True))
    computed=summarize(inputs,dest/"outputs")
    claimed=pd.read_csv(dest/"metrics.csv",dtype={"mask":str})
    keys=["group","corpus","condition","model","seed","mask"]
    pd.testing.assert_frame_equal(computed.sort_values(keys).reset_index(drop=True),
                                  claimed.sort_values(keys).reset_index(drop=True),
                                  check_dtype=False,rtol=1e-7,atol=1e-8)


def install(archive):
    out=Path("outputs")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        dest=Path(tmp)
        stage(archive,dest)
        sources=[(dest/"outputs"/s,out/s) for s in ("team","final")]
        for _,target in sources:
            if target.exists():
                raise FileExistsError(f"Existing results preserved in {target}. Move them before importing.")
        for src,target in sources:
            src.rename(target)
    check_control()
    check_team()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    install(parser.parse_args().archive)
