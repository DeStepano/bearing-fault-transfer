"""Inference only. Correct the shift from a reference set of known healthy sensors."""
import numpy as np
import pandas as pd
import torch
from scripts.order_train import design
from scripts.order_review import ROOT, report
from src.data import catalog as c


def offsets(x, mode, healthy):
    # Match the reference mean of the training speed, without using evaluation signals.
    ref = x[healthy & (mode != c.SPEED_SHIFT_CONDITION)].mean(0)
    return {m: ref-x[healthy & (mode == m)].mean(0) for m in c.CONDITIONS}


def predict(x):
    probabilities = []
    for seed in (42,123,2026):
        obj = torch.load(ROOT/"trained"/f"order_{seed}.pt",map_location="cpu",weights_only=True)
        z = ((torch.tensor(x,dtype=torch.float32)-obj["mu"])/obj["std"]).clamp(-5,5)
        state = obj["state"]
        for prefix in ("0.","3."):
            z = torch.nn.functional.linear(z,state[prefix+"weight"],state[prefix+"bias"])
            if prefix=="0.":
                z = torch.nn.functional.gelu(z)
        probabilities.append(z.softmax(1).numpy())
    return np.mean(probabilities,0)


def review():
    with np.load(ROOT/"regimes.npz") as data:
        ids,y,test = data["ids"],data["y"],data["split"]=="test"
        x = design(data["x"],"mlp")
    mode = np.array([i.split(":")[2] for i in ids])
    group = np.array([i.split(":")[1] for i in ids])
    assert np.array_equal(test,np.isin(group,c.TEST_BEARINGS))
    healthy = (~test) & (y==0)
    delta = offsets(x,mode,healthy)
    assert np.isfinite(list(delta.values())).all()
    old = pd.read_csv(ROOT/"trained/order_predictions.csv")
    assert np.array_equal(old.id,ids[test]) and np.array_equal(old.true,y[test])
    raw = predict(x[test])
    np.testing.assert_allclose(raw,old[["normal","inner","outer"]],atol=1e-4)
    calibrated = predict(x[test]+np.stack([delta[m] for m in mode[test]]))
    rows = []
    for name,prob in [("original",raw),("calibrated",calibrated)]:
        rows += report(ids[test],y[test],prob.argmax(1),name)
    frame = pd.DataFrame(rows)
    frame["specificity"] = 1-frame.false_alarm
    frame["sensitivity"] = 1-frame.miss
    frame.to_csv("reports/regime_metrics.csv",index=False)
    np.savez(ROOT/"reference.npz",**delta)
    df = pd.DataFrame(dict(id=ids[test],bearing=group[test],mode=mode[test],true=y[test],
                           pred=calibrated.argmax(1),normal=calibrated[:,0],
                           inner=calibrated[:,1],outer=calibrated[:,2]))
    df.to_csv(ROOT/"calibrated.csv",index=False)
    print(df.groupby(["mode","bearing"]).apply(lambda g:(g.true==g.pred).mean()).unstack())


if __name__=="__main__":
    review()
