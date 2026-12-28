"""External evaluation of frozen Paderborn weights. One decision per CWRU file."""
import os
for key in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.metrics import confusion_matrix, f1_score
from baseline import FILES, LABELS, cwru
from src.models.harmonic import spectra, extract_features, classify

# CWRU Bearing Information, drive end 6205 versus Paderborn 6203.
SHIFT = (5.4152-4.9469,3.5848-3.0530)


def evaluate():
    rows, raw = [], []
    for label,sequences in FILES.items():
        for seq in sequences:
            for hp,n in enumerate(seq):
                signal = cwru(n)[:168000]
                assert len(signal)==168000 and np.isfinite(signal).all()
                key = f"X{n:03d}RPM"
                data = loadmat(Path(f"data/{n}.mat"),variable_names=[key])
                rpm = float(data[key].item()) if key in data else {98:1772,99:1750}[n]
                assert 1700<rpm<1810
                raw.append(spectra(resample_poly(signal,4,3)))
                rows.append(dict(file=n,hp=hp,rpm=rpm,source="MAT" if key in data else "nominal",
                                 true=LABELS.index(label),sha256=hashlib.sha256(signal.tobytes()).hexdigest()))
    df = pd.DataFrame(rows)
    assert len(df)==df.sha256.nunique()==20
    x = extract_features(np.stack(raw),df.rpm.to_numpy(),SHIFT)
    assert x.shape==(20,348) and np.isfinite(x).all()
    scores = classify(x)
    df["inner"],df["outer"] = scores.T
    df["pred"] = np.where(scores.max(1)>.5,1+scores.argmax(1),0)
    # Separately fit the same algorithm within CWRU. Every load is held out once.
    from scripts.bag_check import train, subsets, vote, ring_inputs
    y = df.true.to_numpy()
    hp = df.hp.to_numpy()
    estimates = np.zeros((len(df),2))
    for h in range(4):
        valid = hp==h
        for j in (0,1):
            z = ring_inputs({"all":x},j+1)["extended"]
            models = [train(z,y,part,j+1) for part in subsets(df.file.to_numpy(),y,~valid)]
            estimates[valid,j] = vote(models,z[valid])
    df["local_pred"] = np.where(estimates.max(1)>.5,1+estimates.argmax(1),0)
    print("Within CWRU",confusion_matrix(df.true,df.local_pred),f1_score(df.true,df.local_pred,average="macro"))
    df.to_csv("reports/cwru_external.csv",index=False)
    print(df.drop(columns="sha256").to_string(index=False))
    print(confusion_matrix(df.true,df.pred),f1_score(df.true,df.pred,average="macro"))


if __name__=="__main__":
    evaluate()
