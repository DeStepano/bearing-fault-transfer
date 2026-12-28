"""Validate held-out IDs, labels and probabilities before calculating any scores."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score


def summarize(inputs, outputs):
    results = []
    for corpus in ("paderborn", "cwru"):
        for group in ("team", "final"):
            directory = outputs/group
            source = "cwru" if corpus == "cwru" else ("team" if group == "team" else "paderborn_test")
            with np.load(inputs/(source+".npz")) as data:
                pick = data["modes"] == "N09_M07_F10" if source == "team" else ~data["train"]
                expected = dict(zip(data["ids"][pick], data["y"][pick]))
                modes = dict(zip(data["ids"][pick], data["modes"][pick]))
            assert len(expected) == {"cwru":5,"team":310,"paderborn_test":632}[source]
            k = 4 if source=="team" else 3
            if group=="team":
                data = pd.read_csv(directory/(corpus+"_team.csv"),dtype={"mask":str})
                prob = [f"p{i}" for i in range(k)]
                masks = {format(i,"03b") for i in range(1,8)} if k==4 else {"1"}
                models = ("channel","joint")
                assert (data["epoch"].between(0,30)).all()
            else:
                frames = []
                masks = {"111" if corpus=="paderborn" else "1"}
                models = ("B","S")
                for seed in (42,123,2026):
                    for model in models:
                        df = pd.read_csv(directory/f"{corpus}_{model}_{seed}.csv")
                        assert (df["mode"]==df["id"].map(modes)).all()
                        frames.append(df.assign(model=model,seed=seed,mask=next(iter(masks))))
                data = pd.concat(frames,ignore_index=True)
                prob = ["normal","inner","outer"]
            wanted = {(m,s,mask) for m in models for s in (42,123,2026) for mask in masks}
            if group=="team":
                wanted.update(("LR",42,mask) for mask in masks)
            assert len(data)==len(expected)*len(wanted)
            groups=data.groupby(["model","seed","mask"])
            assert set(groups.groups)==wanted
            for (model,seed,mask),frame in groups:
                assert len(frame)==len(expected) and dict(zip(frame["id"],frame["true"]))==expected
                if model!="LR":
                    assert (directory/f"{corpus}_{model}_{seed}.pt").stat().st_size>0
                p=frame[prob].to_numpy()
                assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
                np.testing.assert_allclose(p.sum(1),1,atol=2e-5)
                np.testing.assert_array_equal(p.argmax(1),frame["pred"])
                for mode,batch in frame.groupby(frame["id"].map(modes)):
                    y=batch["true"].to_numpy()
                    pred=batch["pred"].to_numpy()
                    assert set(y)==set(range(k))
                    results.append(dict(group=group,corpus=corpus,condition=mode,model=model,
                                        seed=seed,mask=mask,n=len(y),macro_f1=f1_score(y,pred,average="macro"),
                                        accuracy=np.mean(y==pred),missed=np.mean(pred[y!=0]==0),
                                        matrix=json.dumps(confusion_matrix(y,pred).tolist())))
    return pd.DataFrame(results)
