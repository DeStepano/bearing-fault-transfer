"""Hold out both physical bearings and an entire operating condition."""
from scripts.bag_check import inputs, grouped, train, subsets, vote, ring_inputs, CACHE
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits


def run():
    ids, y, g, m, _, features = inputs()
    fold = grouped(g, y, 42)
    scores = np.full((len(y), 2), np.nan)
    for mode in np.unique(m):
        for k in range(6):
            valid = (fold == k) & (m == mode)
            fit = (fold != k) & (m != mode)
            assert not set(g[valid]).intersection(g[fit])
            assert not set(m[valid]).intersection(m[fit])
            for j in range(2):
                x = ring_inputs(features, j+1)["extended"]
                models = [train(x, y, part, j+1) for part in subsets(g, y, fit)]
                scores[valid, j] = vote(models, x[valid])
        use = m == mode
        assert np.isfinite(scores[use]).all()
        pred = np.where(scores.max(1) > .5, 1+scores.argmax(1), 0)
        print(mode, (pred[use & (y == 0)] == 0).mean(),
              (pred[use & (y != 0)] != 0).mean(),
              f1_score(y[use], pred[use], average="macro"), flush=True)
    pd.DataFrame(dict(id=ids, mode=m, bearing=g, true=y, inner=scores[:, 0],
                      outer=scores[:, 1], pred=pred, fold=fold)).to_csv(
                          CACHE/"double_holdout.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
