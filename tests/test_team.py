import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.team_data import load, CSV
from scripts.team_kernel import source
from src.models.joint import ResidualHead
from src.models.team import features_plus, load_plus


class TeamTests(unittest.TestCase):
    def test_notebooks(self):
        for path in ["baseline_mantis.ipynb", "mantis_ctf.ipynb", "data/use_dataset.ipynb"]:
            for cell in json.loads(Path(path).read_text())["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), path, "exec")

    @unittest.skipUnless(CSV.exists(), "Recover CSV using scripts.team_data")
    def test_records(self):
        data = load()
        modes = data["modes"]
        groups = np.array([rid.split(":")[0] for rid in data["ids"]])
        self.assertEqual(len(set(groups)),31)
        for mode in set(modes):
            self.assertEqual(set(groups[modes==mode]),set(groups))
            for b in set(groups):
                ids = data["ids"][(groups==b)&(modes==mode)]
                self.assertEqual(len(ids),10)
                self.assertEqual(len({s.split(":")[2] for s in ids}),1)
                starts = sorted(int(s.split(":")[-1]) for s in ids)
                self.assertGreaterEqual(np.diff(starts).min(),512)

    def test_residual(self):
        # Exercise the two exact definitions used by the standalone kernel.
        namespace = {"__name__":"head_test","NUM_CHANNELS":3,"NUM_CLASSES":4}
        exec(source().split('"""Run with scripts.team_kernel')[0],namespace)
        for c,k in [(1,3),(3,4)]:
            namespace.update(NUM_CHANNELS=c, NUM_CLASSES=k)
            clf = SimpleNamespace(coef_=np.ones((k,8*c)),intercept_=np.arange(k))
            model = namespace["ResidualChannelMantis"](8,clf).eval()
            z = torch.randn(4,c,8)
            with torch.no_grad():
                torch.testing.assert_close(model(z),model.base_classifier(z.flatten(1)))
                model.fc_out.weight.normal_(0,.03)
                inference=ResidualHead(c,k,8).eval()
                inference.load_state_dict(model.state_dict())
                for n in range(1,2**c):
                    mask = torch.tensor([[bool(n & 2**i) for i in range(c)]]).expand(4,c)
                    torch.testing.assert_close(model(z,mask),inference(z,mask),atol=1e-5,rtol=1e-5)
                    torch.testing.assert_close(model(z,mask),model(z.masked_fill(~mask[...,None],float("nan")),mask))

    @unittest.skipUnless(Path("outputs/team-input/plus-model.safetensors").exists(),"Needs MantisPlus")
    def test_plus(self):
        sys.path.insert(0,str(next(Path("outputs/deps").glob("mantis*.whl"))))
        enc = load_plus(Path("outputs/team-input/plus-model.safetensors"),"cpu")
        with torch.no_grad():
            z,_ = features_plus(enc,torch.randn(2,3,512))
        self.assertEqual(z.shape,(2,3,512))
        self.assertTrue(torch.isfinite(z).all())
