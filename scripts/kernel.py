"""Assemble the Kaggle script from an explicit allowlist."""
import json
import sys
from pathlib import Path

cv = "--folds" in sys.argv
slug = "bearing-spectral-folds" if cv else "bearing-spectral-review"
folder = Path("kaggle") / slug
folder.mkdir(parents=True, exist_ok=True)
code = Path("baseline.py").read_text().split("def main():")[0]
code += Path("src/models/spectral.py").read_text()
tests = Path("tests/test_spectral.py").read_text()
train = Path("scripts/train.py").read_text()
for chunk in [Path("src/data/folds.py").read_text(), tests, train]:
    code += "\n".join(line for line in chunk.splitlines()
                      if not line.startswith(("from src.", "from baseline "))) + "\n"
code = code.replace("    run()\n", """    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SpectralTests)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise RuntimeError("Spectral unit tests failed")
    run()
""")
if cv:
    code = code.replace("    run()\n    run(force_shift=True)", "    for index in range(4):\n        run(force_shift=True, fold=index)")
    assert "fold=index" in code
compile(code, "experiment.py", "exec")
(folder / "experiment.py").write_text(code)
meta = dict(id="stepandem/" + slug, title=slug.replace("-", " ").title(),
            code_file="experiment.py", language="python", kernel_type="script",
            is_private=True, enable_gpu=True, enable_internet=False,
            dataset_sources=["stepandem/bearing-development-windows-512"],
            competition_sources=[], kernel_sources=[])
(folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
