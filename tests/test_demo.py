import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from app import read_record, predictor


class DemoTests(unittest.TestCase):
    def test_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            for bad in ["", "vibration,vibration", "unknown", "vibration\n1", "vibration\nx", "vibration\n1,2"]:
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    read_record(path, 12000)
            path.write_text("current_2,vibration\n" + "1,2\n3,4\n"*24000)
            x, mask = read_record(path, 12000)
            self.assertEqual(x.shape, (16, 3, 512))
            self.assertEqual(mask[0].tolist(), [True, False, True])
            self.assertEqual(x[0,:,0].tolist(), [2, 0, 1])
            with self.assertRaises(ValueError):
                read_record(path, 100)
            path.write_text("vibration\n" + "nan\n"*48000)
            with self.assertRaises(ValueError):
                read_record(path, 12000)

    def test_reference_examples(self):
        root = Path("outputs/examples")
        if not (root / "KI17.csv").exists():
            self.skipTest("Run scripts.examples and download Kaggle outputs")
        with open("outputs/kaggle/main_S_42.csv") as f:
            refs = {r["record_id"]: r for r in csv.DictReader(f)}
        for b in ("KI05", "KI17", "K004"):
            x, mask = read_record(root / (b + ".csv"), 12000)
            ref = refs[f"paderborn:{b}:N15_M07_F10:01"]
            p = predictor().predict_record(x, mask)
            np.testing.assert_allclose(p.numpy(), [float(ref[k]) for k in
                                       ("p_normal", "p_inner", "p_outer")], atol=2e-5, rtol=0)

    def test_cwru(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            path.write_text("vibration\n" + "1\n2\n"*6000)
            x, mask = read_record(path, 12000, "CWRU")
            self.assertEqual(tuple(x.shape), (20, 1, 512))
            self.assertTrue(mask.all())
            with self.assertRaises(ValueError):
                read_record(path, 64000, "CWRU")
            path.write_text("current_1\n" + "1\n2\n"*6000)
            with self.assertRaises(ValueError):
                read_record(path, 12000, "CWRU")

    def test_team_labels_and_rates(self):
        import torch
        from unittest.mock import patch
        from app import predict, allowed_rates, LABELS
        self.assertEqual(allowed_rates("CWRU",True),[12000,48000])
        self.assertEqual(allowed_rates("Paderborn",True),[64000])
        self.assertEqual(allowed_rates("Paderborn",False),[12000,64000])
        with tempfile.TemporaryDirectory() as tmp,patch("app.predictor") as stub:
            path=Path(tmp)/"sensor.csv"
            path.write_text("current_2,vibration\n"+"1,3\n2,4\n"*256)
            x,mask=read_record(path,64000,"Paderborn",True)
            self.assertEqual(x.shape,(1,3,512))
            self.assertEqual(mask.tolist(),[[True,False,True]])
            self.assertEqual(x[0,:,0].tolist(),[3,0,1])
            stub.return_value.predict_record.return_value=torch.tensor([.1,.6,.2,.1])
            scores,names=predict(path,64000,"Paderborn",True)
            self.assertEqual(max(scores,key=scores.get),LABELS[2])
            self.assertEqual(names,"vibration, current_2")
            path.write_text("vibration\n"+"1\n2\n"*6000)
            stub.return_value.predict_record.return_value=torch.tensor([.2,.7,.1])
            for joint in (True,False):
                scores,names=predict(path,12000,"CWRU",joint)
                self.assertEqual(max(scores,key=scores.get),LABELS[1])
                self.assertEqual(names,"vibration")
