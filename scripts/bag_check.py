"""Average several training subsets. Never mix records of one bearing across folds."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from scripts.cyclic_data import CACHE, OUT
from scripts.regime_train import metrics
from src.models.harmonic import ring_inputs, extract_features, vote


def inputs():
    with np.load(OUT/"regimes.npz") as d:
        ids,y,rpm,test = d["ids"],d["y"],d["rpm"],d["split"]=="test"
    groups = np.array([k.split(":")[1] for k in ids])
    modes = np.array([k.split(":")[2] for k in ids])
    assert len(np.unique(ids))==len(ids)==2208 and test.sum()==632
    assert set(groups[test]).isdisjoint(groups[~test])
    features = np.empty((len(ids),348))
    for g in np.unique(groups):
        with np.load(CACHE/f"{g}.npz") as d:
            idx = np.where(groups==g)[0]
            lookup = {k:i for i,k in enumerate(d["ids"])}
            raw = d["x"][[lookup[k] for k in ids[idx]]]
            features[idx] = extract_features(raw,rpm[idx])
    assert np.isfinite(features).all()
    return ids,y,groups,modes,test,{"all":features}


def grouped(g,y,seed):
    rng = np.random.default_rng(seed)
    fold = np.full(len(y),-1)
    for k in range(3):
        keys = rng.permutation(np.unique(g[y==k]))
        for j,key in enumerate(keys):
            fold[g==key] = j%6
    assert np.all(fold>=0)
    return fold


def train(x,y,train,ring):
    keep = train & ((y==0)|(y==ring))
    data = np.log1p(np.maximum(x[keep],0))
    scaler = StandardScaler().fit(data)
    z = scaler.transform(data).clip(-3,3)
    labels = (y[keep]==ring).astype(int)
    model = LogisticRegression(alpha=100,class_weight="balanced",max_iter=500).fit(z,labels)
    trees = ExtraTreesClassifier(n_estimators=128,min_samples_leaf=4,random_state=42,
        n_jobs=1,class_weight="balanced").fit(z,labels)
    return scaler,model,trees


def subsets(g,y,mask):
    groups = np.unique(g[mask&(y==0)])
    inner = np.full(len(y),-1)
    for label in (0,1,2):
        for i,k in enumerate(np.unique(g[mask&(y==label)])):
            inner[g==k] = i%len(groups)
    yield mask
    for i in range(len(groups)):
        yield mask&(inner!=i)


def run():
    ids,y,g,m,test,f = inputs()
    x = [ring_inputs(f,r)["extended"] for r in (1,2)]
    rows = []
    for seed in (None,42,123,2026):
        fold = grouped(g,y,seed) if seed is not None else test.astype(int)
        scores = np.zeros((len(y),2))
        for k in (range(6) if seed is not None else [1]):
            valid = fold==k
            train_mask = ~valid
            assert set(g[valid]).isdisjoint(g[train_mask])
            for j in (0,1):
                bundles = [train(x[j],y,subset,j+1) for subset in subsets(g,y,train_mask)]
                scores[valid,j] = vote(bundles,x[j][valid])
                if seed is None:
                    joblib.dump(bundles,CACHE/f"bag_{j}.joblib",compress=3)
        use = test if seed is None else np.ones(len(y),bool)
        label = "original" if seed is None else str(seed)
        pred = np.where(scores.max(1)>.5,1+scores.argmax(1),0)
        df = pd.DataFrame(dict(id=ids[use],mode=m[use],bearing=g[use],true=y[use],
                           inner=scores[use,0],outer=scores[use,1],pred=pred[use],fold=fold[use]))
        df.to_csv(CACHE/f"bag_{label}.csv",index=False)
        result = metrics(y[use],pred[use],m[use])
        print(label,pd.DataFrame(result).to_string(index=False),flush=True)
        rows.extend(dict(split=label,**r) for r in result)
    pd.DataFrame(rows).to_csv("reports/bag_metrics.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(2):
        run()
