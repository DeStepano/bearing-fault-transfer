"""Exploratory speed-based routing plus stratified sensitivity checks by bearing."""
from scripts.ring_train import detector, ring_inputs
from scripts.comb_train import inputs, np, pd, CACHE, torch, threadpool_limits, metrics, model_fit
from scripts.cyclic_train import predict
from src.data.catalog import SPEED_SHIFT_CONDITION


def decide(p,a,b,mode):
    ring = np.column_stack([a/.55,b/.42])
    slow = np.where(ring.max(1)>1,ring.argmax(1)+1,0)
    return np.where(mode==SPEED_SHIFT_CONDITION,slow,predict(p,.19))


from scripts.bag_check import grouped


def run():
    ids,y,g,m,test,f = inputs()
    x1 = ring_inputs(f,1)["extended"]
    x2 = ring_inputs(f,2)["comb"]
    x3 = f["joint"][:,:132]
    rows = []
    summary = []
    for seed in (None,42,123,2026):
        fold = grouped(g,y,seed) if seed is not None else test.astype(int)
        pred = np.full(len(y),-1)
        for k in (range(6) if seed is not None else [1]):
            valid = fold==k
            train = ~valid
            assert set(g[valid]).isdisjoint(g[train])
            p = model_fit(x3,y,train,valid,"cat")
            a = detector(x1,y,train,valid,1,"lr")
            b = detector(x2,y,train,valid,2,"cat")
            pred[valid] = decide(p,a,b,m[valid])
        use = test if seed is None else np.ones(len(y),bool)
        if seed is None:
            ca = pd.read_csv(CACHE/"record.csv")
            ri = pd.read_csv(CACHE/"rings_test.csv")
            assert np.array_equal(ids[test],ca.id) and np.array_equal(ids[test],ri.id)
            assert np.array_equal(pred[test],np.where(m[test]==SPEED_SHIFT_CONDITION,ri.pred,ca.pred))
        label = "original" if seed is None else str(seed)
        df = pd.DataFrame(dict(id=ids[use],mode=m[use],bearing=g[use],true=y[use],pred=pred[use],fold=fold[use]))
        df.to_csv(CACHE/f"speed_{label}.csv",index=False)
        result = metrics(y[use],pred[use],m[use])
        print(label,pd.DataFrame(result).to_string(index=False),flush=True)
        rows.extend(dict(split=label,**r) for r in result)
        for (mode,b),t in df.groupby(["mode","bearing"]):
            summary.append(dict(split=label,mode=mode,bearing=b,true=t.true.iloc[0],n=len(t),
                                alarms=int((t.pred!=0).sum()),correct=int((t.pred==t.true).sum())))
    pd.DataFrame(rows).to_csv("reports/speed_metrics.csv",index=False)
    pd.DataFrame(summary).to_csv("reports/speed_bearings.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run()
