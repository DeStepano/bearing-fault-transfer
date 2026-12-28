"""Check manifests, predictive probabilities and paired metrics on downloaded results."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from src.data import catalog as c
from baseline import FILES

ROOT = Path("outputs/final")
INPUT = Path("outputs/final-input")
SEEDS = (42,123,2026)


def checked(path, expected):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(expected)
    assert {r["id"]:(r["mode"],int(r["true"])) for r in rows} == expected
    rows.sort(key=lambda r:r["id"])
    p = np.array([[float(r[k]) for k in c.LABELS] for r in rows])
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    np.testing.assert_allclose(p.sum(1),1,atol=2e-5)
    np.testing.assert_array_equal(p.argmax(1),[int(r["pred"]) for r in rows])
    return rows


def manifest(corpus):
    if corpus == "cwru":
        return {f"cwru:{s[3]}":("3HP",c.LABEL_TO_INDEX[label])
                for label,seqs in FILES.items() for s in seqs}
    ids = {f"paderborn:{b}:{m}:{i:02}":(m,c.LABEL_TO_INDEX[c.BEARINGS[b]])
           for b in c.TEST_BEARINGS for m in c.CONDITIONS for i in range(1,21)}
    rejected = json.loads(Path("outputs/final-excluded.json").read_text())
    for rid in rejected:
        del ids[rid]
    assert len(ids) == 632
    return ids


def review():
    run = json.loads((ROOT/"run.json").read_text())
    assert run["gpu"] and run["epochs"] == 5 and tuple(run["seeds"]) == SEEDS
    result = []
    for corpus in ("cwru","paderborn"):
        expected = manifest(corpus)
        for seed in SEEDS:
            for name in ("B","S"):
                stem = f"{corpus}_{name}_{seed}"
                assert (ROOT/(stem+".pt")).stat().st_size > 0
                rows = checked(ROOT/(stem+".csv"),expected)
                for mode in sorted(set(r["mode"] for r in rows)):
                    batch = [r for r in rows if r["mode"]==mode]
                    y,p = [np.array([int(r[k]) for r in batch]) for k in ("true","pred")]
                    assert set(y)=={0,1,2}
                    result.append(dict(corpus=corpus,mode=mode,model=name,seed=seed,n=len(y),
                                       macro_f1=f1_score(y,p,average="macro"),accuracy=np.mean(y==p),
                                       missed=np.mean(p[y!=0]==0),false_alarm=np.mean(p[y==0]!=0),
                                       matrix=confusion_matrix(y,p).tolist()))
    with Path("reports/final_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    for mode in sorted(set(r["mode"] for r in result)):
        for name in ("B","S"):
            sample=[r for r in result if r["mode"]==mode and r["model"]==name]
            a=np.array([[r[k] for k in ("macro_f1","accuracy","missed","false_alarm")] for r in sample])
            print(mode,name,sample[0]["n"],a.mean(0).round(4),a[:,0].round(4))


if __name__ == "__main__":
    review()
