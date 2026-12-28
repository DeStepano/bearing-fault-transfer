"""Evaluate separate ring scores under repeated bearing-level splits."""
from scripts.speed_check import inputs, grouped, ring_inputs, torch, threadpool_limits, np, pd, CACHE, metrics
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from scipy.special import expit
import joblib


from scripts.bag_check import train


from src.models.harmonic import infer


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
                bundle = train(x[j],y,train_mask,j+1)
                scores[valid,j] = infer(bundle,x[j][valid])
                if seed is None:
                    joblib.dump(bundle,CACHE/f"robust_{j}.joblib")
        use = test if seed is None else np.ones(len(y),bool)
        label = "original" if seed is None else str(seed)
        df = pd.DataFrame(dict(id=ids[use],mode=m[use],bearing=g[use],true=y[use],
                           inner=scores[use,0],outer=scores[use,1],fold=fold[use]))
        df.to_csv(CACHE/f"robust_{label}.csv",index=False)
        pred = np.where(scores.max(1)>.5,1+scores.argmax(1),0)
        result = metrics(y[use],pred[use],m[use])
        print(label,pd.DataFrame(result).to_string(index=False),flush=True)
        rows.extend(dict(split=label,**r) for r in result)
    pd.DataFrame(rows).to_csv("reports/robust_metrics.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run()
