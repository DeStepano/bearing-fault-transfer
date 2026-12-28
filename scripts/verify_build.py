"""Test packaging in a fresh checkout with no local raw data, weights or outputs."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def verify():
    repo = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory)/"checkout"
        subprocess.run(["git","clone","--quiet","--no-hardlinks",str(repo),str(target)],check=True)
        for name in ("src","scripts","tests","reports"):
            shutil.copytree(name,target/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("README.md",".gitignore","baseline.py","app.py","requirements-demo.txt","requirements-check.txt","Bearing_Colab.ipynb",
                     "data/use_dataset.ipynb","baseline_mantis.ipynb","mantis_ctf.ipynb"):
            shutil.copyfile(name,target/name)
        for args in [["-c","from scripts.team_data import load;print(load()['x'].shape)"],
                     ["-m","scripts.kernel"],["-m","scripts.kernel","--folds"],
                     ["-m","scripts.final_kernel"],["-m","scripts.team_kernel"],
                     ["-m","unittest","discover","-s","tests","-q"]]:
            subprocess.run([sys.executable,*args],cwd=target,check=True)
        for file in sorted((target/"kaggle").glob("*/experiment.py")):
            print(file.parent.name,hashlib.sha256(file.read_bytes()).hexdigest())
            original=repo/file.relative_to(target)
            if original.exists():
                assert file.read_bytes()==original.read_bytes()
        files=subprocess.check_output(["git","ls-files","--others","--exclude-standard"],cwd=target,text=True)
        assert "team_paderborn.csv" not in files and "kaggle/" not in files


if __name__=="__main__":
    verify()
