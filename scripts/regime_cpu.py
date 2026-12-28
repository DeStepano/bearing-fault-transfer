"""Small sequential CPU experiment. Run as python -m scripts.regime_cpu."""
import os
for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "2"

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from scripts.regime_train import design, folds, transform, fit, rank, decision, metrics

OUT = Path("outputs/order/cpu")
SEEDS = (42,123,2026)
NETS = ("linear","compact","impact","full")
TREES = ("forest","extra","svm","xgb","cat")
VOTE = ("compact","extra","svm","xgb","cat")


def features(raw, name):
    short = design(raw,"mlp")
    if name=="full":
        return design(raw,"wide")
    if name=="impact":
        return np.c_[short,np.log(raw[:,:,24:].reshape(len(raw),-1))]
    return short


def estimate(name, raw, mode, y, train, valid, save=False):
    x,ref = transform(features(raw,name),mode,train & (y==0))
    if save:
        np.savez(OUT/f"{name}_centers.npz",**ref)
    if name in NETS:
        runs = []
        for seed in SEEDS:
            prob,state = fit(x,y,train,valid,name,seed,device="cpu")
            if save:
                torch.save(state,OUT/f"{name}_{seed}.pt")
            runs.append(prob)
        return np.mean(runs,axis=0)
    import joblib
    if name=="cat":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(iterations=140,depth=5,learning_rate=.07,verbose=False,
                                   random_seed=42,thread_count=2,allow_writing_files=False)
    elif name=="xgb":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.07,
                              random_state=42,n_jobs=2,tree_method="hist")
    elif name=="svm":
        model = SVC(C=3,kernel="rbf")
    else:
        cls = {"forest":RandomForestClassifier,"extra":ExtraTreesClassifier}[name]
        model = cls(n_estimators=240,min_samples_leaf=3,random_state=42,n_jobs=1)
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x)
    model.fit(z[train],y[train],sample_weight=compute_sample_weight("balanced",y[train]))
    if save:
        joblib.dump((scaler,model),OUT/f"{name}.joblib")
    if name=="svm":
        return softmax(model.decision_function(z[valid]),axis=1)
    if name=="cat":
        return model.predict_proba(z[valid],thread_count=2)
    return model.predict_proba(z[valid])


def choose(p,y,mode):
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    options = [(float(t),metrics(y,decision(p,t),mode)) for t in np.arange(1,40)/40]
    return max(options,key=lambda v:rank(v[1]))


def run():
    start = time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load("outputs/order/regimes.npz") as d:
        ids,y,dev,raw = d["ids"],d["y"],d["split"]!="test",d["x"]
    mode = np.array([i.split(":")[2] for i in ids])
    group = np.array([i.split(":")[1] for i in ids])
    assert dev.sum()==1576 and (~dev).sum()==632 and set(group[dev]).isdisjoint(group[~dev])
    assert len(np.unique(raw,axis=0))==len(ids) and np.isfinite(raw).all()
    fold = folds(group[dev],y[dev])
    scores,choices = {},{}
    rows = []
    for name in NETS+TREES+("ensemble",):
        if name=="ensemble":
            p = np.mean([scores[k] for k in VOTE],axis=0)
        else:
            p = np.zeros((dev.sum(),3))
            for i in range(4):
                p[fold==i] = estimate(name,raw[dev],mode[dev],y[dev],fold!=i,fold==i)
        scores[name] = p
        t,cv = choose(p,y[dev],mode[dev])
        choices[name] = (t,cv)
        print(name,t,rank(cv),round(time.monotonic()-start,1),flush=True)
        rows.extend(dict(model=name,threshold=t,stage="cv",**r) for r in cv)
    np.savez_compressed(OUT/"cv.npz",ids=ids[dev],fold=fold,**scores)
    winner = max(choices,key=lambda k:rank(choices[k][1]))
    threshold = choices[winner][0]
    print("Selected",winner,threshold,flush=True)
    members = VOTE if winner=="ensemble" else (winner,)
    p = np.mean([estimate(k,raw,mode,y,dev,~dev,True) for k in members],axis=0)
    assert np.isfinite(p).all()
    pred = decision(p,threshold)
    df = pd.DataFrame(dict(id=ids[~dev],mode=mode[~dev],bearing=group[~dev],true=y[~dev],
                           pred=pred,normal=p[:,0],inner=p[:,1],outer=p[:,2]))
    df["batch"] = [(int(i.split(":")[-1])-1)//5 for i in df.id]
    df.to_csv(OUT/"test.csv",index=False)
    pooled = df.groupby(["mode","bearing","batch"])[["true","normal","inner","outer"]].median().reset_index()
    pooled["pred"] = decision(pooled[["normal","inner","outer"]].to_numpy(),threshold)
    pooled.to_csv(OUT/"series.csv",index=False)
    for stage,frame in [("test",df),("series",pooled)]:
        results = metrics(frame.true.to_numpy(),frame.pred.to_numpy(),frame["mode"].to_numpy())
        print(stage,pd.DataFrame(results).to_string(index=False))
        rows.extend(dict(model=winner,threshold=threshold,stage=stage,**r) for r in results)
    pd.DataFrame(rows).to_csv("reports/cpu_metrics.csv",index=False)
    (OUT/"selection.json").write_text(json.dumps(dict(winner=winner,threshold=threshold,members=members)))
    print("Seconds",round(time.monotonic()-start,1))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        run()
