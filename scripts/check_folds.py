"""Validate every prediction against the development manifest and pool out-of-fold rows."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, confusion_matrix
from src.data import catalog as c
from src.data.folds import FOLDS

ROOT = Path("outputs/folds")
SEEDS = (42, 123, 2026)
MODELS = [name + f"{mask:03b}" for name in "BS" for mask in range(1, 8)]
CLASSICAL = ["DummyClassifier", "Pipeline", "RandomForestClassifier"]


def verify(folder=ROOT):
    with np.load("outputs/upload/paderborn_dev.npz") as data:
        manifest = dict(zip(data["ids"], data["y"]))
        assert len(manifest) == len(set(data["hashes"])) == 1197
    pooled = defaultdict(dict)
    expected = {(name, seed) for name in MODELS for seed in SEEDS}
    expected.update((name, 42) for name in CLASSICAL)
    for fold, bearings in enumerate(FOLDS, 1):
        prefix = f"fold{fold}_"
        records = {k: v for k, v in manifest.items() if k.split(":")[1] in bearings}
        results = json.loads((folder / (prefix + "results.json")).read_text())
        assert len(results) == len(expected)
        assert {(r["model"], r["seed"]) for r in results} == expected
        for result in results:
            name, seed = result["model"], result["seed"]
            assert result["protocol"] == prefix
            if name in MODELS:
                assert "T4" in result["gpu"] and result["best_epoch"] == 5
                if name.startswith("S"):
                    assert np.isfinite(result["gradient"]) and result["gradient"] > 0
            with (folder / f"{prefix}{name}_{seed}.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == len(records)
            assert {r["record_id"]: int(r["true"]) for r in rows} == records
            prob = np.array([[float(r["p_" + label]) for label in c.LABELS] for r in rows])
            assert np.isfinite(prob).all() and prob.min() >= 0
            np.testing.assert_allclose(prob.sum(1), 1., atol=1e-5)
            y = np.array([int(r["true"]) for r in rows])
            pred = prob.argmax(1)
            np.testing.assert_array_equal(pred, [int(r["pred"]) for r in rows])
            np.testing.assert_array_equal(confusion_matrix(y, pred), result["matrix"])
            cond = np.array([r["record_id"].split(":")[2] for r in rows])
            assert set(cond) == set(c.CONDITIONS) - {c.SPEED_SHIFT_CONDITION}
            for mode in set(cond) | {"all"}:
                take = cond == mode if mode != "all" else np.ones(len(y), bool)
                ref = result["f1"] if mode == "all" else result["by_condition"][mode]
                np.testing.assert_allclose(f1_score(y[take], pred[take], average="macro"), ref)
            target = pooled[name, seed]
            assert not target.keys() & records.keys()
            target.update((r["record_id"], int(r["pred"])) for r in rows)
    assert all(set(p) == set(manifest) for p in pooled.values())
    return manifest, pooled


def metrics(y, p):
    return dict(n=len(y), macro_f1=f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0),
                missed=np.mean(p[y != 0] == 0), false_alarm=np.mean(p[y == 0] != 0),
                inner_recall=np.mean(p[y == 1] == 1), outer_recall=np.mean(p[y == 2] == 2))


def summarize(manifest, pooled):
    groups = np.array([r.split(":")[1] for r in manifest])
    conditions = np.array([r.split(":")[2] for r in manifest])
    y = np.array(list(manifest.values()))
    rows, details = [], []
    for (name, seed), predictions in sorted(pooled.items()):
        p = np.array([predictions[r] for r in manifest])
        for mode in sorted(set(conditions)):
            mask = conditions == mode
            for i, bearings in enumerate([sum(FOLDS, ()), *FOLDS]):
                take = mask & np.isin(groups, bearings)
                rows.append(dict(model=name, seed=seed, condition=mode, fold=i or "pooled",
                                 **metrics(y[take], p[take])))
            for b in sorted(set(groups)):
                take = mask & (groups == b)
                details.append(dict(model=name, seed=seed, condition=mode, bearing=b,
                                    label=c.BEARINGS[b], n=int(take.sum()),
                                    **dict(zip(c.LABELS, np.bincount(p[take], minlength=3)))))
    return rows, details


if __name__ == "__main__":
    scores, bearings = summarize(*verify())
    for path, rows in [("scores.csv", scores), ("bearings.csv", bearings)]:
        with (ROOT / path).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for model in CLASSICAL + MODELS:
        sample = [r for r in scores if r["model"] == model and r["fold"] == "pooled"
                  and r["condition"] == c.FORCE_SHIFT_CONDITION]
        a = np.array([[r[k] for k in ("macro_f1", "missed", "false_alarm", "inner_recall", "outer_recall")]
                      for r in sample])
        print(model, a.mean(0).round(4), "F1 by seed", a[:, 0].round(4))
