"""Separate defect-vs-normal detectors for the inner and outer ring."""
from scripts.comb_train import (inputs, folds, np, pd, CACHE, torch, threadpool_limits,
                               choose, metrics, predict, model_fit, json)


def detector(x,y,train,valid,ring,kind,save=False):
    import joblib
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from catboost import CatBoostClassifier
    mask = train & ((y==0)|(y==ring))
    scaler = StandardScaler().fit(x[mask])
    z = scaler.transform(x).clip(-6,6)
    model = {"cat":CatBoostClassifier(iterations=100,depth=4,learning_rate=.09,
                 random_seed=42,thread_count=2,allow_writing_files=False,verbose=False,
                 auto_class_weights="Balanced"),
             "lr":LogisticRegression(alpha=10,class_weight="balanced"),
             "extra":ExtraTreesClassifier(n_estimators=200,n_jobs=1,random_state=42,
                                          min_samples_leaf=3,class_weight="balanced")}[kind]
    model.fit(z[mask],(y[mask]==ring).astype(int))
    if save:
        joblib.dump((scaler,model),CACHE/f"detector_{ring}.joblib")
    return model.predict_proba(z[valid],**({"thread_count":2} if kind=="cat" else {}))[:,1]


from src.models.harmonic import ring_inputs


def joint(a,b):
    return np.column_stack([1-np.maximum(a,b),a,b])


def run():
    ids,y,g,m,test,features = inputs()
    dev = ~test
    fold = folds(g[dev],y[dev])
    training = np.full(len(ids),-1)
    training[dev] = fold
    choices = {}
    summary = []
    for ring in (1,2):
        candidates = {}
        for name,x in ring_inputs(features,ring).items():
            for kind in ("lr","extra","cat"):
                p = np.zeros(len(ids))
                for k in range(4):
                    valid = training==k
                    p[valid] = detector(x,y,dev&~valid,valid,ring,kind)
                grid = np.arange(1,100)/100
                stats = []
                for mode in np.unique(m):
                    keep = dev&(m==mode)
                    stats.extend([(p[keep&(y==0),None]<=grid).mean(0),
                                  (p[keep&(y==ring),None]>grid).mean(0)])
                a = np.array(stats)
                i = max(range(len(grid)),key=lambda j:(a[:,j].min(),a[:,j].mean()))
                rank = (float(a[:,i].min()),float(a[:,i].mean()))
                candidates[(name,kind)] = (rank,float(grid[i]),p[dev])
                summary.append(dict(ring=ring,name=name,kind=kind,minimum=rank[0],mean=rank[1],cut=grid[i]))
                print(ring,name,kind,rank,grid[i],flush=True)
        best = max(candidates,key=lambda key:candidates[key][0])
        choices[ring] = best,candidates[best][1],candidates[best][2]
    pd.DataFrame(summary).to_csv("reports/rings_cv.csv",index=False)
    saved = {r:choices[r][:2] for r in choices}
    print(saved)
    (CACHE/"rings.json").write_text(json.dumps(saved))
    rows = []
    for stage,part in [("cv",dev),("test",test)]:
        probabilities = []
        for r,((name,kind),cut,p) in choices.items():
            if stage=="test":
                p = detector(ring_inputs(features,r)[name],y,dev,test,r,kind,True)
            probabilities.append(p)
        a,b = probabilities
        ratios = np.column_stack([a/choices[1][1],b/choices[2][1]])
        pred = np.where(ratios.max(1)>1,1+ratios.argmax(1),0)
        result = metrics(y[part],pred,m[part])
        print(stage,pd.DataFrame(result).to_string(index=False))
        rows.extend(dict(stage=stage,**row) for row in result)
        pd.DataFrame(dict(id=ids[part],true=y[part],inner=a,outer=b,pred=pred)).to_csv(
            CACHE/f"rings_{stage}.csv",index=False)
    pd.DataFrame(rows).to_csv("reports/rings.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run()
