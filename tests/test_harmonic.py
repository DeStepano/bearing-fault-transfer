import unittest
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from scripts.bag_check import CACHE, OUT, grouped, subsets
from src.models.harmonic import extract_features, classify, diagnose


class HarmonicTests(unittest.TestCase):
    def test_6205_sidebands_at_1500(self):
        from scripts.cwru_external import SHIFT
        x = extract_features(np.ones((1, 9, 4200)), np.array([1500.]), SHIFT)
        self.assertEqual(x.shape, (1, 348))
        self.assertTrue(np.isfinite(x).all())

    def test_groups(self):
        y = np.repeat([0,1,2],[12,22,22])
        g = np.repeat(np.arange(28),2)
        fold = grouped(g,y,42)
        for k in range(6):
            for keep in subsets(g,y,fold!=k):
                self.assertFalse(set(g[keep]) & set(g[fold==k]))
                self.assertEqual(set(y[keep]),{0,1,2})
                self.assertTrue(np.array_equal(keep[::2],keep[1::2]))

    def test_invalid(self):
        for x in (np.ones(224000),np.arange(1200),np.full(224000,np.nan)):
            with self.assertRaises(ValueError):
                diagnose(x,900)

    @unittest.skipUnless((CACHE/"bag_original.csv").exists(),"Run scripts.bag_check")
    def test_replay_reports(self):
        with np.load(OUT/"regimes.npz") as d:
            test = d["split"]=="test"
            ids,y,rpm = d["ids"],d["y"],d["rpm"]
        table = pd.read_csv("reports/bag_metrics.csv")
        for split,rows in table.groupby("split"):
            df = pd.read_csv(CACHE/f"bag_{split}.csv")
            keep = test if split=="original" else np.ones(len(y),bool)
            np.testing.assert_array_equal(ids[keep],df.id)
            np.testing.assert_array_equal(y[keep],df.true)
            self.assertEqual(df.groupby("bearing").fold.nunique().max(),1)
            scores = df[["inner","outer"]].to_numpy()
            np.testing.assert_array_equal(df.pred,np.where(scores.max(1)>.5,1+scores.argmax(1),0))
            for _,r in rows.iterrows():
                frame = df[df["mode"]==r["mode"]]
                mat = confusion_matrix(frame.true,frame.pred)
                np.testing.assert_array_equal(mat,json.loads(r.matrix))
                self.assertAlmostEqual(r.specificity,mat[0,0]/mat[0].sum())
                self.assertAlmostEqual(r.sensitivity,1-mat[1:,0].sum()/mat[1:].sum())
                self.assertAlmostEqual(r.macro_f1,f1_score(frame.true,frame.pred,average="macro"))
            if split=="original":
                blocks = []
                for b,frame in df.groupby("bearing",sort=False):
                    with np.load(CACHE/f"{b}.npz") as raw:
                        lookup = {k:i for i,k in enumerate(raw["ids"])}
                        spec = raw["x"][[lookup[k] for k in frame.id]]
                        blocks.append((frame.index,extract_features(spec,rpm[test][frame.index])))
                x = np.empty((test.sum(),348))
                for index,data in blocks:
                    x[index] = data
                np.testing.assert_allclose(classify(x),scores,atol=1e-7)

    @unittest.skipUnless((CACHE/"bag_original.csv").exists() and
        (OUT/"examples/K005_1.csv").exists(),"Generate examples and train models")
    def test_app(self):
        from app import harmonic_demo,LABELS
        df = pd.read_csv(CACHE/"bag_original.csv").set_index("id")
        for b in ("K005","KI08","KA30"):
            paths = sorted((OUT/"examples").glob(f"{b}_*.csv"))
            rows = harmonic_demo(paths,"N09_M07_F10")
            self.assertEqual(len(rows),5)
            for i,label,a,bscore in rows:
                row = df.loc[f"paderborn:{b}:N09_M07_F10:{i:02d}"]
                self.assertEqual(label,LABELS[int(row.pred)])
                np.testing.assert_allclose([a,bscore],[row.inner,row.outer],atol=1e-5)
