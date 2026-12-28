from pathlib import Path
import unittest
import numpy as np
import pandas as pd


class CpuResults(unittest.TestCase):
    @unittest.skipUnless(Path("outputs/order/cpu/cat.joblib").exists(),"Run scripts.regime_cpu first")
    def test_replay(self):
        import importlib.util
        if not importlib.util.find_spec("catboost"):
            self.skipTest("Install requirements-cpu.txt")
        from scripts.regime_cpu import OUT, features, decision, folds, metrics, rank
        import joblib
        with np.load(OUT.parent/"regimes.npz") as d:
            ids,y,raw,test = d["ids"],d["y"],d["x"],d["split"]=="test"
        group = np.array([i.split(":")[1] for i in ids])
        mode = np.array([i.split(":")[2] for i in ids])
        self.assertFalse(set(group[test]) & set(group[~test]))
        with np.load(OUT/"cv.npz") as cv:
            np.testing.assert_array_equal(cv["ids"],ids[~test])
            np.testing.assert_array_equal(cv["fold"],folds(group[~test],y[~test]))
            table = pd.read_csv("reports/cpu_metrics.csv")
            scores = {}
            for name,rows in table[table.stage=="cv"].groupby("model"):
                pred = decision(cv[name],rows.threshold.iloc[0])
                result = metrics(y[~test],pred,mode[~test])
                scores[name] = rank(result)
                for k in ("specificity","sensitivity","macro_f1"):
                    np.testing.assert_allclose(rows[k],[r[k] for r in result])
            self.assertEqual(max(scores,key=scores.get),"cat")
        x = features(raw,"cat")
        with np.load(OUT/"cat_centers.npz") as ref:
            for m in np.unique(mode):
                np.testing.assert_allclose(ref[m],x[(mode==m)&(~test)&(y==0)].mean(0))
            z = x[test]-np.stack([ref[m] for m in mode[test]])
        scaler,model = joblib.load(OUT/"cat.joblib")
        p = model.predict_proba(scaler.transform(z),thread_count=2)
        df = pd.read_csv(OUT/"test.csv")
        np.testing.assert_array_equal(df.id,ids[test])
        np.testing.assert_array_equal(df.true,y[test])
        np.testing.assert_allclose(p,df[["normal","inner","outer"]],atol=1e-7)
        np.testing.assert_array_equal(decision(p,.15),df.pred)
