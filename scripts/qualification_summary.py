"""Compare matched out-of-fold predictions and bootstrap physical units."""
from scripts.bag_check import CACHE, inputs, grouped
from scripts.regime_train import metrics
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits


def interval(d, rng):
    # Resample bearings within each class, retaining all their measurements.
    tab = d.assign(correct=(d.true > 0) == (d.pred > 0)).groupby(
        ["true", "bearing"]).correct.agg(["sum", "size"])
    draws = []
    for label in range(3):
        v = tab.loc[label].to_numpy()
        draws.append(v[rng.integers(len(v), size=(10000, len(v)))].sum(axis=1))
    out = {}
    for key, a in zip(("sp", "se"), (draws[0], draws[1]+draws[2])):
        out[key+"_low"], out[key+"_high"] = np.quantile(a[:, 0]/a[:, 1], [.025, .975])
    return out


def run():
    ids, y, g, m, _, f = inputs()
    fold = grouped(g, y, 42)
    rows = []
    for source in ("bag_42", "double_holdout"):
        d = pd.read_csv(CACHE/f"{source}.csv").set_index("id").loc[ids]
        for key, v in zip(["true", "bearing", "mode", "fold"], [y, g, m, fold]):
            np.testing.assert_array_equal(d[key], v)
        assert d.index.is_unique and d.pred.isin([0, 1, 2]).all()
        simple = np.full(len(y), -1)
        x = np.log1p(f["all"].clip(min=0))
        for mode in np.unique(m):
            for k in range(6):
                use = (fold == k) & (m == mode)
                fit = (fold != k)
                if source == "double_holdout":
                    fit &= m != mode
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    class_weight="balanced", max_iter=1000))
                simple[use] = model.fit(x[fit], y[fit]).predict(x[use])
        assert (simple >= 0).all()
        for method, data in [("ensemble", d), ("logistic", d.assign(pred=simple))]:
            rng = np.random.default_rng(42)
            for row in metrics(y, data.pred.to_numpy(), m):
                sub = data[data["mode"] == row["mode"]]
                rows.append(dict(protocol=source, method=method, **row, **interval(sub, rng)))
    result = pd.DataFrame(rows)
    result.to_csv("reports/qualification.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
