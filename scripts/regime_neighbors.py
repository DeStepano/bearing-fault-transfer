"""Distance-based inference against a library of labelled reference signals."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scripts.regime_train import metrics, rank, folds, design
from scripts.order_review import ROOT


def compare(query, library, labels, groups):
    # One distance per bearing. Median of the five closest repeats reduces outlier influence.
    distances = cdist(query,library)
    keys = np.unique(groups)
    scores = np.stack([np.sort(distances[:,groups==k],axis=1)[:,2] for k in keys],axis=1)
    classes = np.array([labels[groups==k][0] for k in keys])
    by_class = np.stack([scores[:,classes==j].min(1) for j in range(3)],axis=1)
    return by_class


def evaluate():
    with np.load(ROOT/"regimes.npz") as d:
        ids,y,raw,dev = d["ids"],d["y"],d["x"],d["split"]!="test"
    groups = np.array([i.split(":")[1] for i in ids])
    mode = np.array([i.split(":")[2] for i in ids])
    assert set(groups[dev]).isdisjoint(groups[~dev])
    fold = np.full(len(ids),-1)
    fold[dev] = folds(groups[dev],y[dev])
    inputs = dict(harmonics=design(raw,"mlp"),full=design(raw,"wide"),
                  amplitudes=np.log(raw[:,:,:24:2].reshape(len(raw),-1)),
                  impact=np.log(raw[:,:,24:].reshape(len(raw),-1)))
    def infer(x,part):
        distances = np.zeros((len(x),3))
        for i in np.unique(fold[part]):
            for m in np.unique(mode):
                q = (mode==m)&(fold==i)
                lib = (mode==m)&dev&(fold!=i)
                distances[q] = compare(x[q],x[lib],y[lib],groups[lib])
        return distances[part]
    scores = {}
    for name,x in inputs.items():
        pred = infer(x,dev).argmin(1)
        result = metrics(y[dev],pred,mode[dev])
        scores[name] = rank(result)
        print(name,scores[name])
    best = max(scores,key=scores.get)
    rows = []
    for part,stage in [(dev,"cv"),(~dev,"test")]:
        dist = infer(inputs[best],part)
        df = pd.DataFrame(dict(id=ids[part],mode=mode[part],bearing=groups[part],true=y[part],
                               normal=dist[:,0],inner=dist[:,1],outer=dist[:,2]))
        df["pred"] = dist.argmin(1)
        df["batch"] = [(int(i.split(":")[-1])-1)//5 for i in df.id]
        df.to_csv(ROOT/f"neighbors_{stage}.csv",index=False)
        batches = df.groupby(["mode","bearing","batch"])
        assert batches.true.nunique().max()==1
        pooled = batches[["normal","inner","outer"]].median().reset_index()
        pooled["true"] = batches.true.first().to_numpy()
        pooled["pred"] = pooled[["normal","inner","outer"]].to_numpy().argmin(1)
        pooled["n"] = batches.size().to_numpy()
        pooled.to_csv(ROOT/f"batches_{stage}.csv",index=False)
        for unit,frame in [("record",df),("series",pooled)]:
            for row in metrics(frame.true.to_numpy(),frame.pred.to_numpy(),frame["mode"].to_numpy()):
                rows.append(dict(method=best,stage=stage,unit=unit,**row))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv("reports/neighbor_metrics.csv",index=False)
    assert best=="harmonics"
    np.savez_compressed(ROOT/"library.npz",x=inputs[best][dev],y=y[dev],mode=mode[dev],group=groups[dev])


if __name__=="__main__":
    evaluate()
