"""Independently recompute validation metrics for a downloaded Kaggle run."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path("outputs/kaggle")
CONDITIONS = ["N15_M07_F10","N15_M01_F10","N15_M07_F04"]


def check():
    with np.load("outputs/upload/paderborn_dev.npz") as data:
        valid = data["split"] == "val"
        expected = dict(zip(data["ids"][valid], data["y"][valid]))
    out = []
    for protocol in ["main_", "shift_"]:
        rows = json.loads((ROOT / (protocol+"results.json")).read_text())
        assert len(rows) == 12
        seen = set()
        for result in rows:
            name, seed = result["model"], result["seed"]
            assert (name,seed) not in seen
            seen.add((name,seed))
            with open(ROOT / f"{protocol}{name}_{seed}.csv") as f:
                predictions = list(csv.DictReader(f))
            assert len(predictions) == len(expected) == 300
            assert {p["record_id"]: int(p["true"]) for p in predictions} == expected
            probabilities = np.array([[float(p[k]) for k in ["p_normal","p_inner","p_outer"]]
                                      for p in predictions])
            assert np.isfinite(probabilities).all() and probabilities.min() >= 0
            np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-5)
            y = np.array([expected[p["record_id"]] for p in predictions])
            pred = probabilities.argmax(1)
            np.testing.assert_array_equal(pred, [int(p["pred"]) for p in predictions])
            np.testing.assert_array_equal(confusion_matrix(y,pred), result["matrix"])
            cond = np.array([p["record_id"].split(":")[2] for p in predictions])
            row = dict(protocol=protocol[:-1], model=name, seed=seed)
            for mode in ["all"]+CONDITIONS:
                take = cond == mode if mode != "all" else np.ones(len(y), bool)
                ref = result["f1"] if mode == "all" else result["by_condition"][mode]
                row[mode] = f1_score(y[take], pred[take], average="macro")
                np.testing.assert_allclose(row[mode], ref)
            row["defect_as_normal"] = int(((pred==0) & (y!=0)).sum())
            if name in ("V","B","S"):
                assert "T4" in result["gpu"]
            if name == "S":
                assert result["gradient"] > 0 and np.isfinite(result["gradient"])
            out.append(row)
        for model in ("V","B","S"):
            assert {s for n,s in seen if n==model} == {42,123,2026}
    with open(ROOT/"verified.csv","w") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    for protocol in ["main","shift"]:
        for name in dict.fromkeys(r["model"] for r in out):
            sample = [r for r in out if r["protocol"]==protocol and r["model"]==name]
            a = np.array([[r[k] for k in ["all"]+CONDITIONS+["defect_as_normal"]] for r in sample])
            print(protocol, name, a.mean(0).round(4), a.std(0).round(4))


if __name__ == "__main__":
    check()
