"""Prepare a local upload directory. No uploads, training or credentials."""
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp


def build():
    hashes = {}
    for j in range(2):
        path = Path(f"outputs/order/cyclic/bag_{j}.joblib")
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    folder = Path(mkdtemp(dir="outputs", prefix="space-"))
    for file in ("src/__init__.py", "src/data/__init__.py", "src/data/catalog.py",
                 "src/models/__init__.py", "src/models/reference.py", "src/models/harmonic.py"):
        (folder/file).parent.mkdir(parents=True, exist_ok=True)
        copyfile(file, folder/file)
    copyfile("scripts/space_app.py", folder/"app.py")
    (folder/"checksums.json").write_text(json.dumps(hashes, indent=2))
    (folder/"requirements.txt").write_text(Path("requirements.txt").read_text().strip()
        + "\nhuggingface-hub==2.8.0\n")
    (folder/"README.md").write_text("""---
title: Bearing Fault Diagnosis
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
---

Учебная диагностика по вибрации Paderborn. [Код и ограничения](https://github.com/DeStepano/bearing-fault-transfer).
""")
    print(folder)


if __name__ == "__main__":
    build()
