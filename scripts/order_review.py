"""Fixed envelope detector, and independent recomputation of T4 results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from scripts.order_train import folds, design

ROOT = Path("outputs/order")


def detector(x):
    # Require at least two harmonics over 6x the local median in a common band.
    peaks = x[:, :, 1:24:2].reshape(-1,5,2,6)
    strength = np.sort(peaks,axis=-1)[:,:,:,-2].max(1)
    return np.where(strength.max(1) >= 6, strength.argmax(1)+1, 0)


def report(ids, y, pred, method):
    df = pd.DataFrame(dict(id=ids,true=y,pred=pred,mode=[i.split(":")[2] for i in ids]))
    rows = []
    for mode, group in df.groupby("mode"):
        mat = confusion_matrix(group.true, group.pred, labels=[0,1,2])
        result = dict(method=method,mode=mode,n=len(group),
            macro_f1=f1_score(group.true,group.pred,average="macro"),
            recall_inner=mat[1,1]/mat[1].sum(),recall_outer=mat[2,2]/mat[2].sum(),
            false_alarm=1-mat[0,0]/mat[0].sum(),miss=mat[1:,0].sum()/mat[1:].sum(),
            matrix=json.dumps(mat.tolist()))
        print(method,mode,round(result["macro_f1"],4),mat.tolist())
        rows.append(result)
    return rows


def review():
    with np.load(ROOT/"orders.npz") as d:
        dev = d["split"]!="test"
        x,y,ids = d["x"],d["y"],d["ids"]
    test = ~dev
    with np.load("outputs/final-input/paderborn_test.npz") as old:
        assert np.array_equal(ids[test],old["ids"]) and np.array_equal(y[test],old["y"])
    rows = report(ids[test], y[test], detector(x[test]), "fixed")
    folder = ROOT/"trained"
    if (folder/"order_run.json").exists():
        import torch
        meta = json.loads((folder/"order_run.json").read_text())
        assert "T4" in meta["gpu"] and meta["seeds"] == [42,123,2026]
        groups = np.array([i.split(":")[1] for i in ids[dev]])
        scores = {}
        for kind in ("linear","mlp","wide"):
            df = pd.read_csv(folder/(kind+"_oof.csv"))
            assert np.array_equal(df.id,ids[dev]) and np.array_equal(df.true,y[dev])
            assert np.array_equal(df.fold,folds(groups,y[dev]))
            scores[kind] = f1_score(df.true,df.pred,average="macro")
            assert np.isclose(scores[kind],meta["scores"][kind])
        winner = max(scores,key=scores.get)
        assert winner==meta["winner"]
        df = pd.read_csv(folder/"order_predictions.csv")
        assert np.array_equal(df.id,ids[test]) and np.array_equal(df.true,y[test])
        z = torch.tensor(design(x[test],winner),dtype=torch.float32)
        probs = []
        for seed in meta["seeds"]:
            obj = torch.load(folder/f"order_{seed}.pt",map_location="cpu",weights_only=True)
            a = ((z-obj["mu"])/obj["std"]).clamp(-5,5)
            state = obj["state"]
            for prefix in ([""] if winner=="linear" else ["0.","3."]):
                a = torch.nn.functional.linear(a,state[prefix+"weight"],state[prefix+"bias"])
                if prefix=="0.":
                    a = torch.nn.functional.gelu(a)
            probs.append(a.softmax(1).numpy())
        p = np.mean(probs,0)
        np.testing.assert_allclose(p,df[["normal","inner","outer"]],atol=1e-4)
        assert np.array_equal(p.argmax(1),df.pred)
        rows += report(ids[test],y[test],df.pred.to_numpy(),winner)
    pd.DataFrame(rows).to_csv("reports/order_metrics.csv",index=False)


if __name__=="__main__":
    review()
