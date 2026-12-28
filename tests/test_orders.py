import unittest
import numpy as np
from scripts.order_data import features
from scripts.order_review import detector
from scripts.order_train import folds,design
from src.data import catalog as c


class OrderTests(unittest.TestCase):
    def test_split(self):
        groups = np.repeat(c.TRAIN_BEARINGS+c.VAL_BEARINGS,3)
        y = np.array([c.LABEL_TO_INDEX[c.BEARINGS[g]] for g in groups])
        fold = folds(groups,y)
        for i in range(4):
            self.assertFalse(set(groups[fold==i]) & set(groups[fold!=i]))
            np.testing.assert_array_equal(np.bincount(y[fold==i]),[3,6,6])

    def test_impulses(self):
        t = np.arange(224000)/64000
        rng = np.random.default_rng(42)
        rows = []
        for rpm in (900,1500):
            for order in (4.946,3.054):
                phase = 2*np.pi*order*rpm/60*t
                v = (1+.4*np.cos(phase)+.3*np.cos(2*phase))*np.sin(2*np.pi*7900*t)
                rows.append(features(v+rng.normal(size=len(t))*.1,rpm))
        x = np.array(rows)
        np.testing.assert_array_equal(detector(x),[1,2,1,2])
        for kind, size in zip(("linear","mlp","wide"),(4,24,135)):
            data = design(x,kind)
            self.assertEqual(data.shape,(4,size))
            self.assertTrue(np.isfinite(data).all())

    def test_missing(self):
        for x,rpm in [(np.zeros(224000),900),(np.ones(100),1500),(np.ones(224000),np.nan)]:
            with self.assertRaises(ValueError):
                features(x,rpm)
