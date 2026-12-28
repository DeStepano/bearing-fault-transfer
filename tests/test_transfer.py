import unittest
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import confusion_matrix, f1_score

from src.models.modulation import CUTOFF, predict


class TransferTests(unittest.TestCase):
    def test_protocol(self):
        df = pd.read_csv("reports/transfer.csv")
        self.assertEqual(df.file.nunique(), 65)
        self.assertTrue((df.threshold == CUTOFF).all())
        scores = df[["inner", "outer"]].to_numpy()
        np.testing.assert_array_equal(df.pred, np.where(scores.max(1) > CUTOFF, scores.argmax(1)+1, 0))
        dev = df[df["size"] == 6205]
        self.assertEqual(len(dev), 29)
        strength = dev[["inner", "outer"]].max(axis=1)
        self.assertEqual(round((strength[dev.true == 0].max()+strength[dev.true > 0].min())/2, 2), CUTOFF)
        t = df[df["size"] != 6205]
        self.assertEqual(t.groupby("size").size().to_dict(), {6204:9, 6206:9, 6207:9, 6208:9})
        np.testing.assert_array_equal(confusion_matrix(t.true,t.pred), [[12,0,0],[2,10,0],[5,0,7]])
        self.assertAlmostEqual(f1_score(t.true,t.pred,average="macro"), .8067088542)

    def test_invalid(self):
        for x in (np.zeros(224000), np.arange(500), np.full(224000, np.nan)):
            with self.assertRaises(ValueError):
                predict(x, 64000, 1500, 6205)

    @unittest.skipUnless(Path("outputs/hust.zip").exists(), "Requires HUST V3")
    def test_hust_raw(self):
        df = pd.read_csv("reports/transfer.csv")
        with ZipFile("outputs/hust.zip") as z:
            paths = {Path(s).name:s for s in z.namelist()}
            for row in df[df.dataset == "HUST"].itertuples():
                d = loadmat(BytesIO(z.read(paths[row.file])))
                pred, score = predict(d["data"].ravel(), 51200, d["fs"].item()*60, row.size)
                self.assertEqual(pred, row.pred)
                np.testing.assert_allclose(score, [row.inner, row.outer], atol=1e-5)
