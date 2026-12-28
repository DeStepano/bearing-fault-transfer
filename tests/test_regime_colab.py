import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch, Mock
import zipfile
import numpy as np
import torch


class RegimeNotebookTest(unittest.TestCase):
    @unittest.skipUnless(Path("Regime_T4.ipynb").exists() and Path("outputs/order/regimes.npz").exists(),"Generate Order_T4 first")
    def test_upload_and_export(self):
        import nbformat
        book = nbformat.read("Regime_T4.ipynb",as_version=4)
        nbformat.validate(book)
        cells = [c.source for c in book.cells if c.cell_type=="code"]
        self.assertLess(max(len(l) for c in cells for l in c.splitlines()),300)
        payload = Path("outputs/order/regimes.npz").read_bytes()
        google = ModuleType("google")
        colab = ModuleType("google.colab")
        colab.files = Mock()
        colab.files.upload.return_value={"regimes (1).npz":payload}
        google.colab = colab
        original = Path.cwd()
        ns = {}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,{"google":google,"google.colab":colab}), patch.object(torch.cuda,"is_available",return_value=True), patch.object(torch.cuda,"get_device_name",return_value="T4"):
            try:
                os.chdir(tmp)
                for cell in cells[:-2]:
                    exec(cell,ns)
                exec(cells[1],ns)
                colab.files.upload.assert_called_once()
                ns["fit"] = lambda x,y,train,valid,kind,seed: (np.full((valid.sum(),3),1/3),{})
                for cell in cells[-2:]:
                    exec(cell,ns)
                colab.files.download.assert_called_once_with("regime_results.zip")
                with zipfile.ZipFile("regime_results.zip") as z:
                    self.assertEqual(len(z.namelist()),10)
                    self.assertEqual(len(z.read("test.csv").splitlines()),633)
            finally:
                os.chdir(original)
