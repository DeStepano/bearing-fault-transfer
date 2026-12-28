"""Recompute every mask and seed from raw held-out predictions."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, confusion_matrix
from scripts.team_data import load
from scripts.final_review import manifest

ROOT = Path("outputs/team")


def review():
    assert json.loads((ROOT/"device.json").read_text())["gpu"]
    scores = []
    for corpus,channels,k in (("paderborn",3,4),("cwru",1,3)):
        if corpus=="paderborn":
            data=load()
            take=data["modes"]=="N09_M07_F10"
            expected=dict(zip(data["ids"][take],data["y"][take]))
        else:
            expected={rid:y for rid,(_,y) in manifest(corpus).items()}
        with (ROOT/f"{corpus}_team.csv").open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(expected)*7*(2**channels-1)
        for tag in ("LR","channel","joint"):
            for seed in ((42,) if tag=="LR" else (42,123,2026)):
                if tag!="LR":
                    assert (ROOT/f"{corpus}_{tag}_{seed}.pt").stat().st_size>0
                for mask in range(1,2**channels):
                    bits=format(mask,f"0{channels}b")
                    a=[r for r in rows if r["model"]==tag and int(r["seed"])==seed and r["mask"]==bits]
                    assert len(a)==len(expected) and {r["id"]:int(r["true"]) for r in a}==expected
                    assert len({r["epoch"] for r in a})==1
                    p=np.array([[float(r[f"p{i}"]) for i in range(k)] for r in a])
                    assert np.isfinite(p).all() and p.min()>=0
                    np.testing.assert_allclose(p.sum(1),1.,atol=2e-5)
                    pred=p.argmax(1)
                    np.testing.assert_array_equal(pred,[int(r["pred"]) for r in a])
                    y=np.array([int(r["true"]) for r in a])
                    scores.append(dict(corpus=corpus,model=tag,seed=seed,mask=bits,epoch=a[0]["epoch"],
                                       n=len(a),accuracy=np.mean(y==pred),macro_f1=f1_score(y,pred,average="macro"),
                                       missed=np.mean(pred[y!=0]==0),matrix=confusion_matrix(y,pred).tolist()))
            for m in range(1,2**channels):
                a=[r for r in scores if r["model"]==tag and r["corpus"]==corpus and int(r["mask"],2)==m]
                print(corpus,tag,a[0]["mask"],round(np.mean([r["accuracy"] for r in a]),4),
                      round(np.mean([r["macro_f1"] for r in a]),4),[round(r["macro_f1"],4) for r in a])
    with Path("reports/team_metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)


if __name__=="__main__":
    review()
