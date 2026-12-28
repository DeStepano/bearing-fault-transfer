"""Download the development archives and pin the exact offline Mantis package."""
import hashlib
import subprocess
from pathlib import Path
from src.data import catalog as c, paderborn as p
from scripts.prepare import ROOT

HF = "https://huggingface.co/paris-noah/Mantis-8M/resolve/bc7d5ab40c02133386a28e2c127f35c17c86901d/"
WHEEL = "https://files.pythonhosted.org/packages/b8/59/aaa4576d17097bc1b4c34cdedcee56ad8daffa06e857c972db54350daee3/mantis_tsfm-1.1.0-py3-none-any.whl"
SOURCES = {
    HF+"model.safetensors": "d5077b60438c477a627feeef0e7365588bdb351eaa5b5bcfb0b3d5fc5804f8c8",
    HF+"config.json": "c9e8b1e5d9b95510c7d446d1e1ef46d5d36c3eae0c7a9b409c8d3c6c7ce7837c",
    WHEEL: "accdaf2e44d263b23913fc914e00d5d0d37d41d70590ba34d70883f21b40a55f",
}

if __name__ == "__main__":
    for url, digest in SOURCES.items():
        dest = Path("outputs/deps") / url.split("/")[-1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            subprocess.run(["curl","-fsSL","--retry","3",url,"-o",str(dest)],check=True)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(dest)
    for bearing in c.TRAIN_BEARINGS + c.VAL_BEARINGS:
        p.download_archive(bearing, ROOT / "archives")
