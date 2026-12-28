"""Add 900 rpm development measurements, keeping the original test intact."""
import numpy as np
from scripts.order_data import OUT, extract, ProcessPoolExecutor, c


def build():
    with np.load(OUT/"orders.npz") as data:
        base = dict(data)
    dev = c.TRAIN_BEARINGS + c.VAL_BEARINGS
    tasks = [(b, {f"paderborn:{b}:{c.SPEED_SHIFT_CONDITION}:{i:02d}" for i in range(1,21)}) for b in dev]
    with ProcessPoolExecutor(2) as pool:
        rows = [row for batch in pool.map(extract, tasks) for row in batch]
    ids, x, rpm = map(np.asarray, zip(*rows))
    y = np.array([c.LABEL_TO_INDEX[c.BEARINGS[i.split(':')[1]]] for i in ids])
    extra = dict(ids=ids,x=x,rpm=rpm,y=y,split=np.repeat("dev",len(y)))
    all_data = {k:np.concatenate([base[k],extra[k]]) for k in extra}
    assert len(set(all_data["ids"])) == len(all_data["ids"])
    assert set(i.split(':')[1] for i in ids)==set(dev)
    save_unique(all_data)


def save_unique(all_data):
    _, first = np.unique(all_data["x"],axis=0,return_index=True)
    keep = np.sort(first)
    removed = set(all_data["ids"])-set(all_data["ids"][keep])
    assert removed == {"paderborn:KA04:N09_M07_F10:18"}, removed
    np.savez_compressed(OUT/"regimes.npz",**{k:v[keep] for k,v in all_data.items()})


if __name__ == "__main__":
    build()
