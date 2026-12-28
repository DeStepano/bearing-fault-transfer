"""Recalculate defense tables without training. Add --local to verify raw OOF outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("reports")
OOF = R / "harmonic_decisions.csv"
CACHE = Path("outputs/order/cyclic")


def metrics(matrix):
    a = np.asarray(matrix)
    return np.array(
        [
            a[0, 0] / a[0].sum(),
            a[1:, 1:].sum() / a[1:].sum(),
            (2 * a.diagonal() / (a.sum(0) + a.sum(1))).mean(),
        ]
    )


def check(row, matrix):
    for key, value in zip(("specificity", "sensitivity", "macro_f1"), metrics(matrix)):
        if key in row:
            np.testing.assert_allclose(row[key], value, atol=1e-9)
    if "matrix" in row:
        np.testing.assert_array_equal(json.loads(row["matrix"]), matrix)
    if "n" in row:
        assert row["n"] == matrix.sum()
    for key, value in (
        ("accuracy", matrix.trace() / matrix.sum()),
        ("missed", 1 - metrics(matrix)[1]),
        ("false_alarm", 1 - metrics(matrix)[0]),
    ):
        if key in row:
            np.testing.assert_allclose(row[key], value, atol=1e-9)


def matrix(d, column="pred"):
    return np.bincount(3 * d.true + d[column], minlength=9).reshape(3, 3)


def export():
    from scripts.bag_check import grouped, subsets

    with np.load(CACHE.parent / "regimes.npz") as raw:
        ids, y, split = (raw[k] for k in ("ids", "y", "split"))
    g = np.array([i.split(":")[1] for i in ids])
    parts = [set(g[split == s]) for s in ("train", "val", "test")]
    assert [len(p) for p in parts] == [15, 5, 8] and len(set.union(*parts)) == 28
    result = []
    for label in ("original", "42", "123", "2026"):
        use = split == "test" if label == "original" else np.ones(len(y), bool)
        fold = use.astype(int) if label == "original" else grouped(g, y, int(label))
        for k in np.unique(fold[use]):
            fit = fold != k
            assert set(g[fit]).isdisjoint(g[~fit])
            validations = []
            for part in list(subsets(g, y, fit))[1:]:
                v = fit & ~part
                assert not (part & ~fit).any() and set(g[part]).isdisjoint(g[v])
                validations.append(v)
            np.testing.assert_array_equal(np.sum(validations, axis=0), fit)
        d = pd.DataFrame(dict(id=ids[use], split=label, fold=fold[use], true=y[use]))
        scores = {}
        for model in ("bag", "mlp", "mlp_regularized", "double_holdout"):
            if model == "double_holdout" and label != "42":
                continue
            stem = model if model == "double_holdout" else f"{model}_{label}"
            p = pd.read_csv(CACHE / f"{stem}.csv")
            assert p.id.is_unique and len(p) == len(d)
            p = p.set_index("id").loc[d.id].reset_index()
            for key in ("fold", "true"):
                np.testing.assert_array_equal(p[key], d[key])
            np.testing.assert_array_equal(p.bearing, g[use])
            np.testing.assert_array_equal(p["mode"], d.id.str.split(":").str[2])
            s = scores[model] = p[["inner", "outer"]].to_numpy()
            assert ((s >= 0) & (s <= 1)).all()
            d[model] = np.where(s.max(1) > 0.5, 1 + s.argmax(1), 0)
            np.testing.assert_array_equal(
                d[model], p["fixed" if model == "mlp_regularized" else "pred"]
            )
            if model == "mlp_regularized":
                d["adaptive"] = p.pred
        s = (scores["bag"] + scores["mlp"]) / 2
        d["hybrid"] = np.where(s.max(1) > 0.5, 1 + s.argmax(1), 0)
        result.append(d)
    return (
        pd.concat(result, ignore_index=True).fillna(-1).astype({"double_holdout": int})
    )


def audit(data):
    for file in ("final_metrics", "team_metrics", "qualification", "bag_metrics"):
        for _, row in pd.read_csv(R / f"{file}.csv").iterrows():
            check(row, np.array(json.loads(row.matrix)))
    data = data.assign(
        mode=data.id.str.split(":").str[2], bearing=data.id.str.split(":").str[1]
    )
    assert not data.duplicated(["id", "split"]).any()
    assert data.groupby(["split", "bearing"]).fold.nunique().max() == 1
    assert data.groupby("bearing").true.nunique().max() == 1
    assert data.groupby("split").size().to_dict() == {
        "original": 632,
        "42": 2208,
        "123": 2208,
        "2026": 2208,
    }
    assert data.groupby("id").size().size == 2208
    models = {
        "MLP": "mlp",
        "Classical ensemble": "bag",
        "Equal score average (exploratory)": "hybrid",
        "Compact MLP ensemble, fixed 0.5": "mlp_regularized",
        "Compact MLP ensemble, inner threshold": "adaptive",
    }
    tables = pd.concat(
        [
            pd.read_csv(R / f"harmonic_mlp{suffix}_metrics.csv")
            for suffix in ("", "_regularized")
        ]
    )
    assert (
        len(tables) == 80 and not tables.duplicated(["split", "method", "mode"]).any()
    )
    for _, row in tables.iterrows():
        d = data[(data.split == row.split) & (data["mode"] == row["mode"])]
        check(row, matrix(d, models[row.method]))
    for _, row in pd.read_csv(R / "bag_metrics.csv").iterrows():
        check(
            row,
            matrix(
                data[(data.split == row.split) & (data["mode"] == row["mode"])], "bag"
            ),
        )
    for _, row in (
        pd.read_csv(R / "qualification.csv").query("method == 'ensemble'").iterrows()
    ):
        d = data[(data.split == "42") & (data["mode"] == row["mode"])]
        check(row, matrix(d, "bag" if row.protocol == "bag_42" else "double_holdout"))
    print(
        tables[tables.split != "original"]
        .groupby(["method", "mode"])[["specificity", "sensitivity", "macro_f1"]]
        .mean()
        .round(5).to_string()
    )
    for file in ("cwru_external", "hust_external", "transfer"):
        d = pd.read_csv(R / f"{file}.csv")
        assert d.file.is_unique
        if file == "cwru_external":
            np.testing.assert_array_equal(d.local_pred, d.true)
        if file == "transfer":
            assert (d.threshold == 0.28).all() and (d["size"] == 6205).sum() == 29
            d = d[d["size"] != 6205]
        s = d[["inner", "outer"]].to_numpy()
        np.testing.assert_array_equal(
            d.pred,
            np.where(
                s.max(1) > (0.28 if file == "transfer" else 0.5), 1 + s.argmax(1), 0
            ),
        )
        expected = {
            "cwru_external": [[0, 0, 4], [0, 8, 0], [0, 5, 3]],
            "hust_external": [[0, 3, 0], [0, 3, 0], [0, 0, 3]],
            "transfer": [[12, 0, 0], [2, 10, 0], [5, 0, 7]],
        }
        np.testing.assert_array_equal(matrix(d), expected[file])
        print(file, matrix(d).tolist(), metrics(matrix(d)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    decisions = pd.read_csv(OOF)
    if args.local:
        pd.testing.assert_frame_equal(decisions, export())
    audit(decisions)
