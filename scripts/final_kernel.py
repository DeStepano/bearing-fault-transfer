"""Build a private standalone Kaggle script using only the paired experiment."""
import json
from pathlib import Path

out = Path("kaggle/bearing-paired-final")
out.mkdir(parents=True,exist_ok=True)
source = Path("src/models/spectral.py").read_text() + "\n" + Path("scripts/final_train.py").read_text().replace(
    "from src.models.spectral import SpectralAdapter\n","")
compile(source,"experiment.py","exec")
(out/"experiment.py").write_text(source)
(out/"kernel-metadata.json").write_text(json.dumps(dict(
    id="stepandem/bearing-paired-final",title="Bearing Paired Final",language="python",
    kernel_type="script", code_file="experiment.py", is_private=True,enable_internet=False,enable_gpu=True,
    dataset_sources=["stepandem/bearing-development-windows-512","stepandem/bearing-paired-holdouts"],
    competition_sources=[],kernel_sources=[]),indent=2))
