"""Summarize lines coherent in shaft orders, with optional background compensation."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from scripts.cyclic_data import CACHE, OUT

from src.models.harmonic import ORDERS


def load(dev_only=False):
    with np.load(OUT/"regimes.npz") as d:
        part = (d["split"]!="test") if dev_only else np.ones(len(d["ids"]),bool)
        ids,y,rpm,test = d["ids"][part],d["y"][part],d["rpm"][part],d["split"][part]=="test"
    groups = np.array([i.split(":")[1] for i in ids])
    mode = np.array([i.split(":")[2] for i in ids])
    spec = np.empty((len(ids),9,3000),dtype="f")
    for b in np.unique(groups):
        with np.load(CACHE/f"{b}.npz") as data:
            index = {k:i for i,k in enumerate(data["ids"])}
            spec[groups==b] = data["x"][[index[k] for k in ids[groups==b]],:,:3000]
    assert np.isfinite(spec).all() and np.all(spec>=0)
    # Median noise in non-overlapping intervals of ~21 Hz.
    noise = np.median(spec.reshape(len(ids),9,40,75),axis=3)
    spec /= np.repeat(noise.clip(1e-10),75,axis=2)
    return ids,y,groups,mode,rpm,test,spec


from src.models.harmonic import describe


def make(spec,mode,rpm,train_healthy,adjust):
    result = []
    idx = []
    for m in np.unique(mode):
        ids = np.where(mode==m)[0]
        if adjust:
            ref = np.median(spec[(mode==m)&train_healthy],axis=0)
            scale = maximum_filter1d(ref,3,axis=-1).clip(min=1.5)/1.5
        else:
            scale = 1.
        for start in range(0,len(ids),32):
            j = ids[start:start+32]
            result.append(describe(spec[j]/scale,rpm[j]))
            idx.extend(j)
    return np.concatenate(result)[np.argsort(idx)]
