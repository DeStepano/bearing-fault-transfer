"""Bearing-disjoint evaluation. Choose on development records only."""
from scripts.regime_cpu import folds, metrics, torch, threadpool_limits, compute_sample_weight
from scripts.cyclic_features import load, make, CACHE
import numpy as np
import pandas as pd
import json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
import joblib

MODELS = ("logistic","extra","cat","binary")
GRID = np.arange(1,100)/100


def model_fit(x,y,train,valid,kind,save=False):
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x).clip(-6,6)
    def fit(idx,target,tag):
        if kind=="logistic":
            model = LogisticRegression(alpha=10,max_iter=500)
        elif kind=="extra":
            model = ExtraTreesClassifier(n_estimators=180,min_samples_leaf=3,n_jobs=1,random_state=42)
        else:
            model = CatBoostClassifier(iterations=110,depth=4,learning_rate=.09,
                random_seed=42,thread_count=2,allow_writing_files=False,verbose=False)
        labels = target[idx]
        model.fit(z[idx],labels,sample_weight=compute_sample_weight("balanced",labels))
        if save:
            joblib.dump((scaler,model),CACHE/f"{tag}.joblib")
        kw = dict(thread_count=2) if kind in ("cat","binary") else {}
        return model.predict_proba(z[valid],**kw)
    if kind!="binary":
        return fit(train,y,"classifier")
    normal = fit(train,(y!=0).astype(int),"alarm")[:,0]
    ring = fit(train&(y!=0),y,"ring")
    return np.c_[normal,(1-normal[:,None])*ring]


def predict(p,t):
    return np.where(p[:,0]>=t,0,1+p[:,1:].argmax(1))


def score(y,p,mode):
    stats = []
    for m in np.unique(mode):
        healthy = (mode==m)&(y==0)
        faulty = (mode==m)&(y!=0)
        sp = (p[healthy,0,None]>=GRID).mean(0)
        se = (p[faulty,0,None]<GRID).mean(0)
        stats.extend([sp,se])
    return np.array(stats)


def choose(y,p,mode):
    a = score(y,p,mode)
    i = max(range(len(GRID)),key=lambda j:(a[:,j].min(),a[:,j].mean()))
    rows = metrics(y,predict(p,GRID[i]),mode)
    return (float(a[:,i].min()),min(r["macro_f1"] for r in rows)),float(GRID[i]),rows


def validate():
    ids,y,groups,mode,rpm,test,spec = load(True)
    assert not test.any() and len(ids)==1576
    fold = folds(groups,y)
    scores = {}
    for adjust in (False,True):
        if not adjust:
            x = make(spec,mode,rpm,None,False)
        for k in range(4):
            print("background",adjust,"fold",k,flush=True)
            train = fold!=k
            if adjust:
                x = make(spec,mode,rpm,train&(y==0),True)
            for dim in (36,132):
                for kind in MODELS:
                    key = f"{int(adjust)}_{dim}_{kind}"
                    scores.setdefault(key,np.zeros((len(ids),3)))[~train] = model_fit(
                        x[:,:dim],y,train,~train,kind)
    np.savez_compressed(CACHE/"cv.npz",ids=ids,fold=fold,**scores)
    rows = []
    options = {}
    for key,p in scores.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
        rank,t,cv = choose(y,p,mode)
        print(key,rank,t,flush=True)
        options[key] = (rank,t)
        rows.extend(dict(model=key,threshold=t,**r) for r in cv)
    winner = max(options,key=options.get)
    print("Selected",winner,options[winner],flush=True)
    pd.DataFrame(rows).to_csv("reports/cyclic_cv.csv",index=False)
    (CACHE/"selection.json").write_text(json.dumps(dict(model=winner,threshold=options[winner][1])))


def evaluate():
    params = json.loads((CACHE/"selection.json").read_text())
    adjust,dim,kind = params["model"].split("_")
    ids,y,groups,mode,rpm,test,spec = load()
    assert set(groups[test]).isdisjoint(groups[~test]) and test.sum()==632
    x = make(spec,mode,rpm,(~test)&(y==0),bool(int(adjust)))
    p = model_fit(x[:,:int(dim)],y,~test,test,kind,True)
    df = pd.DataFrame(dict(id=ids[test],bearing=groups[test],mode=mode[test],true=y[test],
                           normal=p[:,0],inner=p[:,1],outer=p[:,2]))
    df["batch"] = [(int(i.split(":")[-1])-1)//5 for i in df.id]
    pooled = df.groupby(["mode","bearing","batch"])[["true","normal","inner","outer"]].median().reset_index()
    rows = []
    for unit,frame in [("record",df),("series",pooled)]:
        frame["pred"] = predict(frame[["normal","inner","outer"]].to_numpy(),params["threshold"])
        frame.to_csv(CACHE/f"{unit}.csv",index=False)
        result = metrics(frame.true.to_numpy(),frame.pred.to_numpy(),frame["mode"].to_numpy())
        rows.extend(dict(unit=unit,**params,**r) for r in result)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv("reports/cyclic_test.csv",index=False)


if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        if sys.argv[1:]==["--test"]:
            evaluate()
        else:
            validate()
