"""Create local demo CSVs only. Do not distribute raw observations."""
from pathlib import Path

import numpy as np
from scripts.team_data import load
from src.data.catalog import CONTRACT_CHANNELS
from baseline import cwru


def build():
    data = load()
    root = Path("outputs/examples")
    root.mkdir(parents=True,exist_ok=True)
    for label in range(4):
        i = np.flatnonzero((data["y"]==label)&(data["modes"]=="N09_M07_F10"))[0]
        print(label,data["ids"][i])
        np.savetxt(root/f"team_{label}.csv",data["x"][i].T,fmt="%.9g",delimiter=",",
                   header=",".join(CONTRACT_CHANNELS),comments="")
    np.savetxt(root/"cwru_112.csv",cwru(112),fmt="%.15g",header="vibration",comments="")


if __name__=="__main__":
    build()
