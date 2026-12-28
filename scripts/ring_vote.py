"""Pool specialist detectors before applying a shared alarm rule across modes."""
from scripts.ring_train import detector, ring_inputs
from scripts.comb_train import (inputs, folds, np, pd, CACHE, torch, threadpool_limits,
                               metrics, json)

# Each detector sees one ring versus normal. Equal weights for each learner.
LEARNERS = ("lr","extra","cat")


def estimate(features,y,train,valid,ring,save=False):
    from pathlib import Path
    import os
    x = ring_inputs(features,ring)
    rows = []
    for kind in LEARNERS:
        for name in ("extended","comb","base"):
            if ring==1 and name=="comb":
                continue
            rows.append(detector(x[name],y,train,valid,ring,kind,save))
            if save:
                os.replace(CACHE/f"detector_{ring}.joblib",CACHE/f"vote_{ring}_{kind}_{name}.joblib")
    return np.column_stack(rows)


def predict(scores,cut):
    return np.where((scores>cut).any(1),scores.argmax(1)+1,0)


def optimize(y,m,scores):
    grid = np.arange(10,91)/100
    stats = []
    for mode in np.unique(m):
        for normal in (True,False):
            p = scores[(m==mode)&((y==0)==normal)]
            # Fraction with neither detector triggered for each threshold pair.
            tn = (p[:,0,None]<=grid).astype(float).T @ (p[:,1,None]<=grid)/len(p)
            stats.append(tn if normal else 1-tn)
    stats = np.stack(stats)
    # Optimize the weakest measurement. Break ties by mean and balanced thresholds.
    minimum = stats.min(0)
    i,j = max(zip(*np.where(minimum==minimum.max())),
              key=lambda ij:(stats[:,ij[0],ij[1]].mean(),-abs(ij[0]-ij[1])))
    return grid[[i,j]]


def pool(scores,method):
    return np.column_stack([getattr(np,method)(v,axis=1) for v in scores])


def run():
    ids,y,g,m,test,features = inputs()
    dev = ~test
    fold = folds(g[dev],y[dev])
    training = np.full(len(ids),-1)
    training[dev] = fold
    cache = CACHE/"vote_cv.npz"
    if not cache.exists():
        outputs = []
        for ring in (1,2):
            for k in range(4):
                print(ring,k,flush=True)
                valid = training==k
                p = estimate(features,y,dev&~valid,valid,ring)
                if k==0:
                    outputs.append(np.zeros((len(ids),p.shape[1])))
                outputs[-1][valid] = p
        np.savez(cache,ids=ids[dev],inner=outputs[0][dev],outer=outputs[1][dev])
    with np.load(cache) as d:
        assert np.array_equal(ids[dev],d["ids"])
        outputs = [d["inner"],d["outer"]]
    choices = {}
    rows = []
    for method in ("mean","median"):
        scores = pool(outputs,method)
        cut = optimize(y[dev],m[dev],scores)
        result = metrics(y[dev],predict(scores,cut),m[dev])
        choices[method] = (min(min(r["specificity"],r["sensitivity"]) for r in result),
                            min(r["macro_f1"] for r in result)),cut
        rows.extend(dict(method=method,stage="cv",inner=cut[0],outer=cut[1],**r) for r in result)
    print(choices,flush=True)
    method = max(choices,key=lambda k:choices[k][0])
    cut = choices[method][1]
    (CACHE/"vote_selection.json").write_text(json.dumps(dict(method=method,cut=cut.tolist())))
    scores = pool([estimate(features,y,dev,test,r,True) for r in (1,2)],method)
    df = pd.DataFrame(dict(id=ids[test],bearing=g[test],mode=m[test],true=y[test],inner=scores[:,0],outer=scores[:,1]))
    df["batch"] = [int((int(i.split(":")[-1])-1)//5) for i in df.id]
    batches = df.groupby(["mode","bearing","batch"])[["true","inner","outer"]].median().reset_index()
    for stage,frame in [("test",df),("series",batches)]:
        frame["pred"] = predict(frame[["inner","outer"]].to_numpy(),cut)
        frame.to_csv(CACHE/f"vote_{stage}.csv",index=False)
        result = metrics(frame.true.to_numpy(),frame.pred.to_numpy(),frame["mode"].to_numpy())
        rows.extend(dict(method=method,stage=stage,inner=cut[0],outer=cut[1],**r) for r in result)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv("reports/vote_metrics.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run()
