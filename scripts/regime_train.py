"""Compare operating-point-aware models on out-of-fold predictions only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from scripts.order_train import folds, design, fit


def transform(x, mode, healthy):
    ref = {m:x[healthy & (mode==m)].mean(0) for m in np.unique(mode)}
    return x-np.stack([ref[m] for m in mode]), ref


def decision(p, threshold):
    return np.where(p[:,0]>=threshold,0,1+p[:,1:].argmax(1))


def metrics(y, pred, mode):
    rows = []
    for m in np.unique(mode):
        i = mode==m
        a = confusion_matrix(y[i],pred[i],labels=[0,1,2])
        rows.append(dict(mode=str(m),specificity=float(a[0,0]/a[0].sum()),
                         sensitivity=float(1-a[1:,0].sum()/a[1:].sum()),
                         macro_f1=float(f1_score(y[i],pred[i],average="macro",labels=[0,1,2])),
                         matrix=a.tolist()))
    return rows


def rank(rows):
    sp = min(r["specificity"] for r in rows)
    se = min(r["sensitivity"] for r in rows)
    f = min(r["macro_f1"] for r in rows)
    return (min(.90,sp,se),f,(sp+se)/2)


def run(path):
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Выберите GPU T4")
    with np.load(path) as d:
        ids,y,dev,raw = d["ids"],d["y"],d["split"]!="test",d["x"]
    mode = np.array([i.split(":")[2] for i in ids])
    groups = np.array([i.split(":")[1] for i in ids])
    assert (~dev).sum()==632 and set(groups[dev]).isdisjoint(groups[~dev])
    assert len(np.unique(raw,axis=0))==len(ids) and np.isfinite(raw).all()
    fold = folds(groups[dev],y[dev])
    seeds = [42,123,2026]
    short = design(raw,"mlp")
    inputs = {"compact":short,"full":design(raw,"wide"),
              "impact":np.c_[short,np.log(raw[:,:,24:].reshape(len(raw),-1))],
              "linear":short}
    choices = []
    for kind,features in inputs.items():
        prob = np.zeros((dev.sum(),3))
        for i in range(4):
            print(kind,i+1,"/ 4",flush=True)
            train = fold!=i
            x,_ = transform(features[dev],mode[dev],train & (y[dev]==0))
            prob[~train] = np.mean([fit(x,y[dev],train,~train,kind,s)[0] for s in seeds],0)
        assert np.isfinite(prob).all()
        pd.DataFrame(dict(id=ids[dev],fold=fold,true=y[dev],normal=prob[:,0],
                          inner=prob[:,1],outer=prob[:,2])).to_csv(kind+"_cv.csv",index=False)
        for t in np.arange(1,40)/40:
            rows = metrics(y[dev],decision(prob,t),mode[dev])
            choices.append(dict(kind=kind,threshold=float(t),cv=rows))
    winner = max(choices,key=lambda item:rank(item["cv"]))
    kind = winner["kind"]
    print("Выбор по валидации",winner,flush=True)
    x,ref = transform(inputs[kind],mode,dev & (y==0))
    np.savez("centers.npz",**ref)
    probs = []
    for s in seeds:
        prob,state = fit(x,y,dev,~dev,kind,s)
        torch.save(state,f"regime_{s}.pt")
        probs.append(prob)
    p = np.mean(probs,0)
    assert np.isfinite(p).all()
    pred = decision(p,winner["threshold"])
    pd.DataFrame(dict(id=ids[~dev],true=y[~dev],pred=pred,normal=p[:,0],
                      inner=p[:,1],outer=p[:,2])).to_csv("test.csv",index=False)
    results = metrics(y[~dev],pred,mode[~dev])
    print(pd.DataFrame(results).to_string(index=False))
    Path("results.json").write_text(json.dumps(dict(winner=winner,test=results,seeds=seeds,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)),indent=2))
