"""Validate notebook setup, real encoders and export. Never fit a model here."""
import csv
import json
import tempfile
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import torch

from scripts.colab_bundle import BUNDLE, NOTEBOOK
from scripts.import_colab import stage
from src.models.spectral import SpectralAdapter
from src.models.joint import ResidualHead


def fixtures(inputs, outputs):
    # Deliberately constant synthetic predictions and placeholder files, only in TemporaryDirectory.
    for group in ("team","final"):
        root = outputs / group
        (root/("device.json" if group=="team" else "run.json")).write_text(json.dumps(
            dict(gpu="offline fixture",seeds=[42,123,2026],epochs=5)))
        for corpus in ("paderborn","cwru"):
            source = "cwru" if corpus=="cwru" else ("team" if group=="team" else "paderborn_test")
            with np.load(inputs/(source+".npz")) as d:
                take = d["modes"]=="N09_M07_F10" if source=="team" else ~d["train"]
                rows = list(zip(d["ids"][take],d["modes"][take],d["y"][take]))
            if group=="team":
                k = 4 if source=="team" else 3
                with (root/f"{corpus}_team.csv").open("w") as f:
                    w = csv.writer(f)
                    w.writerow(["model","seed","epoch","mask","id","true","pred",*[f"p{i}" for i in range(k)]])
                    for model in ("LR","channel","joint"):
                        for seed in ((42,) if model=="LR" else (42,123,2026)):
                            if model!="LR":
                                channels=3 if k==4 else 1
                                torch.save(dict(model=ResidualHead(channels,k).state_dict(),epoch=1,score=0.,
                                    adapter=SpectralAdapter().state_dict() if model=="joint" else None,
                                    mean=torch.zeros(1,channels,1),std=torch.ones(1,channels,1),
                                    zm=torch.zeros(1,channels,512),zs=torch.ones(1,channels,512)),
                                    root/f"{corpus}_{model}_{seed}.pt")
                            for mask in ([f"{i:03b}" for i in range(1,8)] if k==4 else ["1"]):
                                for rid,_,label in rows:
                                    w.writerow([model,seed,0 if model=="LR" else 1,mask,rid,label,0,1,*([0]*(k-1))])
            else:
                for model in ("B","S"):
                    for seed in (42,123,2026):
                        stem = f"{corpus}_{model}_{seed}"
                        head=torch.nn.Sequential(torch.nn.Linear(256,128),torch.nn.GELU(),torch.nn.Dropout(.1),torch.nn.Linear(128,3))
                        torch.save(dict(head=head.state_dict(),adapter=SpectralAdapter().state_dict() if model=="S" else None),
                                   root/(stem+".pt"))
                        with (root/(stem+".csv")).open("w") as f:
                            w = csv.writer(f)
                            w.writerow(["id","mode","true","pred","normal","inner","outer"])
                            w.writerows([*r,0,1,0,0] for r in rows)


def check():
    notebook = nbformat.read(NOTEBOOK,as_version=4)
    nbformat.validate(notebook)
    cells = [c.source for c in notebook.cells]
    for i,c in enumerate(notebook.cells):
        if c.cell_type=="code":
            compile(c.source,f"cell-{i}","exec")
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        inputs=base/"inputs"
        inputs.mkdir()
        ns={"BASE":base,"INPUT":inputs,"GPU":"offline verification","SEEDS":(42,123,2026)}
        exec(cells[1].split("USE_DRIVE =")[0],ns)
        exec(cells[3].split("archive = next")[0],ns)
        ns["extract_inputs"](BUNDLE,inputs)
        for i in (4,6,7,8,10,16):
            exec(cells[i],ns)
        exec(cells[14].split("control=control_encoder")[0],ns)
        with torch.inference_mode():
            enc=ns["load_plus"](inputs/"plus-model.safetensors","cpu")
            control=ns["control_encoder"]("cpu")
            for corpus in ("paderborn","cwru"):
                ids,x,y,split,*_=ns["load_corpus"](inputs,corpus)
                assert np.isfinite(x).all() and len(set(split))==3
                signal=torch.tensor(x[:2])
                z,_=ns["features_plus"](enc,signal,ns["SpectralAdapter"]())
                assert z.shape==(*x[:2].shape[:2],512) and torch.isfinite(z).all()
                assert control(signal[:,:1]).shape==(2,256)
        fixtures(inputs,ns["OUT"])
        ns["display"]=lambda *args:None
        ns["print"]=lambda *args:None
        exec(cells[17],ns)
        assert len(ns["metrics"])==86
        exec(cells[19].split('result=Path(')[0],ns)
        ns["export_results"](ns["RUN"],base/"dry.zip")
        with zipfile.ZipFile(base/"dry.zip") as z:
            assert len(z.namelist())==42
        stage(base/"dry.zip",base/"staged")
        print("Notebook, real input, encoder inference, test metrics and temporary ZIP passed.")


if __name__=="__main__":
    check()
