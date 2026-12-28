"""High-order detection from the raw vibration spectrum and envelope."""
from scripts.cyclic_train import (CACHE, torch, threadpool_limits, np, pd, json, folds, choose,
                                  model_fit, metrics, predict, make, MODELS)
from scipy.ndimage import uniform_filter1d
from scripts.cyclic_features import OUT


from src.models.harmonic import comb


def data():
    with np.load(OUT/"regimes.npz") as d:
        ids,rpm = d["ids"],d["rpm"]
    groups = np.array([k.split(":")[1] for k in ids])
    blocks,index = [],[]
    for g in np.unique(groups):
        with np.load(CACHE/f"{g}.npz") as d:
            j = np.where(groups==g)[0]
            lookup = {k:i for i,k in enumerate(d["ids"])}
            raw = d["x"][[lookup[k] for k in ids[j]]]
            f = [comb(raw[:,i],rpm[j]) for i in (8,1,5)]
            blocks.append(np.column_stack(f))
            index.extend(j)
    np.savez(CACHE/"comb.npz",ids=ids,x=np.concatenate(blocks)[np.argsort(index)])


def inputs():
    from scripts.cyclic_features import load
    ids,y,g,m,rpm,test,s = load()
    assert set(g[test]).isdisjoint(g[~test])
    with np.load(CACHE/"comb.npz") as d:
        assert np.array_equal(ids,d["ids"])
        combs = d["x"]
    x = make(s,m,rpm,None,False)
    return ids,y,g,m,test,dict(raw=combs[:,:72],joint=np.c_[x,combs[:,:72]],all=np.c_[x,combs])


def run():
    ids,y,g,m,test,features = inputs()
    dev = ~test
    fold = folds(g[dev],y[dev])
    scores,options,rows = {},{},[]
    for name,x in features.items():
        for kind in MODELS:
            key = name+"_"+kind
            p = np.empty((dev.sum(),3))
            for k in range(4):
                p[fold==k] = model_fit(x[dev],y[dev],fold!=k,fold==k,kind)
            scores[key] = p
            rank,t,cv = choose(y[dev],p,m[dev])
            options[key] = rank,t
            rows.extend(dict(model=key,threshold=t,**r) for r in cv)
            print(key,rank,t,flush=True)
    np.savez(CACHE/"comb_cv.npz",ids=ids[dev],fold=fold,**scores)
    pd.DataFrame(rows).to_csv("reports/comb_cv.csv",index=False)
    best = max(options,key=options.get)
    print(best,options[best])
    (CACHE/"comb_selection.json").write_text(json.dumps(dict(model=best,threshold=options[best][1])))


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if not (CACHE/"comb.npz").exists():
            data()
        run()
