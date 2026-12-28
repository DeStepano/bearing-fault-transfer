import unittest
from pathlib import Path
import numpy as np
from scripts.regime_train import transform, decision, rank
from scripts.regime_neighbors import compare
from src.models.reference import series


class RegimeTests(unittest.TestCase):
    def test_training_reference(self):
        x = np.array([[2],[3],[100],[200]])
        mode = np.array(["a","b","a","b"])
        z,_ = transform(x,mode,np.array([True,True,False,False]))
        np.testing.assert_array_equal(z[:,0],[0,0,98,197])

    def test_selection(self):
        np.testing.assert_array_equal(decision(np.array([[.4,.55,.05],[.39,.2,.41]]),.4),[0,2])
        self.assertGreater(rank([dict(specificity=.86,sensitivity=.85,macro_f1=.75)]),
                           rank([dict(specificity=.4,sensitivity=.99,macro_f1=.8)]))

    def test_reference(self):
        x = np.arange(15)[:,None]
        y = np.repeat(np.arange(3),5)
        np.testing.assert_array_equal(compare([[0]],x,y,y),[[2,7,12]])

    @unittest.skipUnless(Path("outputs/order/examples/K005_1.csv").exists(),"Generate local series first")
    def test_real_series(self):
        import pandas as pd
        base = Path("outputs/order")
        df = pd.read_csv(base/"neighbors_test.csv").set_index("id")
        for b in ("K005","KI08","KA30"):
            paths = sorted((base/"examples").glob(f"{b}_*.csv"))
            ids = [f"paderborn:{b}:N09_M07_F10:{i:02d}" for i in range(1,6)]
            d = series(paths,"N09_M07_F10")
            np.testing.assert_allclose(d,df.loc[ids,["normal","inner","outer"]],atol=1e-6)
            with self.assertRaises(ValueError):
                series(paths,"N15_M07_F10")
            with self.assertRaises(ValueError):
                series([paths[0]]*3,"N09_M07_F10")
