"""Exploratory fusion. Only evaluate a blend on test if it wins validation."""
from scripts.regime_cpu import OUT, decision, metrics, rank, choose, torch, threadpool_limits
import numpy as np
import pandas as pd
from scipy.special import softmax


def align(stage):
    frame = pd.read_csv(OUT.parent/f"neighbors_{stage}.csv")
    if stage=="cv":
        with np.load(OUT/"cv.npz") as d:
            p = d["cat"]
            assert np.array_equal(d["ids"],frame.id)
            assert frame.groupby("bearing").size().shape[0]==20
            assert pd.DataFrame({"bearing":frame.bearing,"fold":d["fold"]}).groupby("bearing").fold.nunique().max()==1
    else:
        other = pd.read_csv(OUT/"test.csv")
        assert np.array_equal(other.id,frame.id) and np.array_equal(other.true,frame.true)
        p = other[["normal","inner","outer"]].to_numpy()
    dist = frame[["normal","inner","outer"]].to_numpy()
    return frame,p,dist


def blend(p,dist,w):
    # Relative distance scores. Exponent fixed before validation.
    return p*(1-w)+w*softmax(-8*np.log(np.maximum(dist,1e-10)),axis=1)


def run():
    frame,p,d = align("cv")
    rows = []
    options = []
    for w in [0,.25,.5,.75,1]:
        t,cv = choose(blend(p,d,w),frame.true.to_numpy(),frame["mode"].to_numpy())
        rows.extend(dict(stage="cv",weight=w,threshold=t,**r) for r in cv)
        options.append((w,t,rank(cv)))
        print(w,t,rank(cv))
    w,t,_ = max(options,key=lambda item:item[2])
    if w>0:
        df,p,d = align("test")
        df[["normal","inner","outer"]] = blend(p,d,w)
        df["pred"] = decision(blend(p,d,w),t)
        df.to_csv(OUT/"blend.csv",index=False)
        pooled = df.groupby(["mode","bearing","batch"])[["true","normal","inner","outer"]].median().reset_index()
        pooled["pred"] = decision(pooled[["normal","inner","outer"]].to_numpy(),t)
        for stage,data in [("test",df),("series",pooled)]:
            results = metrics(data.true.to_numpy(),data.pred.to_numpy(),data["mode"].to_numpy())
            print(stage,pd.DataFrame(results).to_string(index=False))
            rows.extend(dict(stage=stage,weight=w,threshold=t,**r) for r in results)
    pd.DataFrame(rows).to_csv("reports/fusion_metrics.csv",index=False)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run()
