"""Classify one measurement or a series against a same-condition reference library."""
from pathlib import Path
import numpy as np
from src.data.catalog import CONDITION_SETTINGS


def read_signals(paths,mode):
    if not paths or len(paths) not in (1,3,4,5) or mode not in CONDITION_SETTINGS:
        raise ValueError("Выберите режим и одну запись либо серию из 3–5 записей.")
    rows = []
    for path in paths:
        if Path(path).stat().st_size>16*1024**2:
            raise ValueError("Файл превышает 16 МБ.")
        with open(path,encoding="utf-8-sig") as f:
            header = f.readline().strip()
            if not header.startswith("rpm=") or f.readline().strip()!="vibration":
                raise ValueError("Первые две строки должны содержать rpm=… и vibration.")
            speed = float(header[4:])
            x = np.loadtxt(f,comments=None)
        if x.ndim!=1 or not 224000<=len(x)<=256000 or abs(speed-CONDITION_SETTINGS[mode]["speed_rpm"])>30:
            raise ValueError("Проверьте скорость и длину сигнала для выбранного режима.")
        if not np.isfinite(x).all() or not np.isfinite(speed):
            raise ValueError("Проверьте данные на NaN и Inf.")
        rows.append((x,speed))
    return rows


def series(paths,mode,library="outputs/order/library.npz"):
    from scripts.order_data import features
    from scripts.order_train import design
    from scripts.regime_neighbors import compare
    rows = [features(x,speed) for x,speed in read_signals(paths,mode)]
    if len(np.unique(rows,axis=0))!=len(rows):
        raise ValueError("В серии есть повторные записи.")
    with np.load(library) as d:
        lib = d["mode"]==mode
        distances = compare(design(np.stack(rows),"mlp"),d["x"][lib],d["y"][lib],d["group"][lib])
    return distances
