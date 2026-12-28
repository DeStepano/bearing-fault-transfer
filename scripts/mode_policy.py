"""Select an alarm rule for each operating point on OOF records only."""
from scripts.ring_vote import (CACHE, np, pd, torch, threadpool_limits, pool,
                              optimize, predict, metrics, json)
from scripts.cyclic_train import choose, predict as classify
from scripts.cyclic_features import OUT


def select():
    with np.load(OUT/"regimes.npz") as d:
        dev = d["split"]!="test"
        ids,y = d["ids"][dev],d["y"][dev]
    modes = np.array([i.split(":")[2] for i in ids])
    with np.load(CACHE/"cv.npz") as d:
        assert np.array_equal(d["ids"],ids)
        cat = d["0_132_cat"]
    with np.load(CACHE/"vote_cv.npz") as d:
        assert np.array_equal(d["ids"],ids)
        mean = pool([d["inner"],d["outer"]],"mean")
    rings = pd.read_csv(CACHE/"rings_cv.csv")
    assert np.array_equal(ids,rings.id)
    specs = rings[["inner","outer"]].to_numpy()
    policy = {}
    rows = []
    for m in np.unique(modes):
        i = modes==m
        _,t,cv = choose(y[i],cat[i],modes[i])
        candidates = {"cyclic":(cv[0],[t])}
        for name,scores in [("specialists",specs),("mean",mean)]:
            cut = optimize(y[i],modes[i],scores[i])
            row = metrics(y[i],predict(scores[i],cut),modes[i])[0]
            candidates[name] = row,cut.tolist()
        def key(k):
            r = candidates[k][0]
            return min(r["specificity"],r["sensitivity"]),r["macro_f1"]
        best = max(candidates,key=key)
        policy[m] = dict(name=best,cut=candidates[best][1])
        rows.append(dict(stage="cv",name=best,**candidates[best][0]))
    (CACHE/"policy.json").write_text(json.dumps(policy,indent=2))
    return policy,rows


def evaluate():
    policy,rows = select()
    data = {k:pd.read_csv(CACHE/f"{file}.csv") for k,file in
            [("cyclic","record"),("specialists","rings_test"),("mean","vote_test")]}
    df = data["cyclic"][["id","mode","bearing","true","batch"]].copy()
    for frame in data.values():
        assert np.array_equal(df.id,frame.id) and np.array_equal(df.true,frame.true)
    for m,rule in policy.items():
        i = df["mode"]==m
        name,cut = rule["name"],rule["cut"]
        if name=="cyclic":
            pred = classify(data[name].loc[i,["normal","inner","outer"]].to_numpy(),cut[0])
        else:
            pred = predict(data[name].loc[i,["inner","outer"]].to_numpy(),np.array(cut))
        df.loc[i,"pred"] = pred
        rows.append(dict(stage="test",name=name,**metrics(df.true.to_numpy()[i],pred,df["mode"].to_numpy()[i])[0]))
    df["pred"] = df.pred.astype(int)
    df.to_csv(CACHE/"policy_test.csv",index=False)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv("reports/mode_policy.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        evaluate()
