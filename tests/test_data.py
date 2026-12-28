import unittest
from pathlib import Path

from src.data import catalog as c
from src.data.paderborn import load_record, parse_record_path, select_intervals, block_indices_512
from src.data.splits import assign_paderborn_role, split_label


class DataTests(unittest.TestCase):
    def test_split(self):
        c.verify_catalogue()
        for b in c.TRAIN_BEARINGS + c.VAL_BEARINGS:
            self.assertEqual(split_label(assign_paderborn_role(b, c.SPEED_SHIFT_CONDITION)), "excluded")
        for b in c.TEST_BEARINGS:
            for condition in c.CONDITIONS:
                self.assertEqual(assign_paderborn_role(b, condition), "test")
        self.assertEqual(split_label(assign_paderborn_role("K004", c.BASELINE_CONDITION, "dev_force")), "excluded")
        with self.assertRaises(ValueError):
            assign_paderborn_role("K001", "bad")

    def test_folds(self):
        from src.data.folds import FOLDS
        from collections import Counter
        ids = sum(FOLDS, ())
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), set(c.TRAIN_BEARINGS + c.VAL_BEARINGS))
        for group in FOLDS:
            self.assertEqual(Counter(c.BEARINGS[b] for b in group),
                             {"normal": 1, "inner": 2, "outer": 2})

    def test_paths(self):
        self.assertEqual(parse_record_path(Path("N15_M07_F10_KI01_1.mat")).bearing_id, "KI01")
        with self.assertRaises(ValueError):
            parse_record_path(Path("N15_M07_F10_KB23_1.mat"))

    def test_intervals(self):
        starts = block_indices_512(48000, select_intervals(48000 // 2048))
        self.assertEqual(len(starts), 16)
        self.assertTrue(all(b-a >= 512 for a,b in zip(starts, starts[1:])))
        self.assertLessEqual(starts[-1]+512, 48000)

    def test_real_record(self):
        path = next(Path("data/paderborn/extracted/K001").glob("N15*.mat"), None)
        if not path:
            self.skipTest("No extracted pilot")
        row = load_record(path)
        self.assertEqual(row["label"], "normal")
        self.assertEqual(row["signals"].shape, (3, len(row["time_axis"])))
