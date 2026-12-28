import unittest
from pathlib import Path
import numpy as np
from src.data import catalog as c


class HoldoutTests(unittest.TestCase):
    @unittest.skipUnless(Path("outputs/final-input/paderborn_test.npz").exists(),"Prepare holdouts first")
    def test_holdouts(self):
        with np.load("outputs/final-input/paderborn_test.npz") as data:
            self.assertEqual(set(i.split(":")[1] for i in data["ids"]),set(c.TEST_BEARINGS))
            self.assertFalse(data["train"].any())
            self.assertEqual(len(data["ids"]),632)
            self.assertEqual(data["x"].shape,(632*16,3,512))
            self.assertEqual(set(data["modes"]),set(c.CONDITIONS))
            for m in c.CONDITIONS:
                self.assertEqual(set(data["y"][data["modes"]==m]),{0,1,2})
        with np.load("outputs/final-input/cwru.npz") as data:
            self.assertEqual(len(set(data["ids"])),20)
            self.assertEqual(data["x"].shape[1:],(1,512))
            np.testing.assert_array_equal(data["train"],data["modes"]!="3HP")
            self.assertEqual(data["train"].sum(),15)
            self.assertEqual(np.diff(data["offsets"]).sum(),len(data["x"]))

    @unittest.skipUnless(Path("outputs/team/paderborn_team.csv").exists(),"Download joint results first")
    def test_joint_replay(self):
        import csv
        from app import predictor,read_record
        for corp,path,rate,rid in [("Paderborn","team_0.csv",64000,"K001:N09_M07_F10:10:194641"),
                                   ("CWRU","cwru_112.csv",48000,"cwru:112")]:
            x,mask=read_record(Path("outputs/examples")/path,rate,corp,True)
            with open(f"outputs/team/{corp.lower()}_team.csv") as f:
                refs=[r for r in csv.DictReader(f) if r["model"]=="joint" and r["id"]==rid and r["seed"]=="42"]
            self.assertEqual(len(refs),2**x.shape[1]-1)
            for r in refs:
                model=predictor(corp,True)
                active=mask.clone()
                for i,bit in enumerate(r["mask"]):
                    active[:,i]=bit=="1"
                result=model.predict_record(x,active).numpy()
                expected=[float(r[f"p{i}"]) for i in range(len(result))]
                np.testing.assert_allclose(result,expected,atol=1e-4,rtol=1e-4)

    @unittest.skipUnless(Path("outputs/final/paderborn_S_42.csv").exists(),"Download paired results first")
    def test_control_replay(self):
        import csv
        import torch
        from app import predictor
        for corp,file in [("Paderborn","paderborn_test"),("CWRU","cwru")]:
            with open(f"outputs/final/{corp.lower()}_S_42.csv") as f:
                r=next(csv.DictReader(f))
            with np.load(f"outputs/final-input/{file}.npz") as data:
                i=list(data["ids"]).index(r["id"])
                a,b=data["offsets"][i:i+2]
                x=torch.tensor(data["x"][a:b])
            p=predictor(corp).predict_record(x,torch.ones(x.shape[:2],dtype=torch.bool))
            np.testing.assert_allclose(p.numpy(),[float(r[k]) for k in c.LABELS],atol=1e-4,rtol=1e-4)
