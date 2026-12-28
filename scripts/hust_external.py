"""Evaluate unchanged Paderborn weights on the HUST 6205 subset."""
import os
for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.metrics import confusion_matrix, f1_score
from scripts.cwru_external import SHIFT
from src.models.harmonic import spectra, extract_features, classify

# Mendeley Data cbv7jyx4p9 V3, all 6205 single-ring faults and healthy files
CHECKSUMS = {
    "I500.mat": "8662c57cc5fc830830f20941c28b317f8367dee10963d95a28c0de9159467dd9",
    "I502.mat": "21fda74c0005a35892feedb87cbfba0277ae7202efd00435d3fb31dd00edee65",
    "I504.mat": "3fbb31bfb819ba149e0b2ade72a10ad4ce8e95f24397108b9190b2fa55d9023a",
    "N500.mat": "6c7bc695b1287c7c20e229de8befb5026e20cdacf3b39266df171b1d64f0978a",
    "N502.mat": "9b79af8fb8d1e99aad54fb483488a68f7ee372e148fdf83595a7a6a78342f295",
    "N504.mat": "2665eeafdabc4e457c5a8c0bab913cd38f08987d672cccacef7ff6f46c27cfdb",
    "O500.mat": "61ad505a0bec7a4fb0fb78f390836410e295e29e25043906969899bd0913d272",
    "O502.mat": "cd986f335e34b5313643cc119f521f58c8c6e5e29c9b217ca1a3da8bbcaac8c3",
    "O504.mat": "548b34c60b0a781d745431f611497cb704db637122dda190d09f5a3ffddf2260",
}


def evaluate():
    rows = []
    with ZipFile("outputs/hust.zip") as archive:
        files = {Path(path).name: path for path in archive.namelist()}
        for name, digest in CHECKSUMS.items():
            raw = archive.read(files[name])
            if sha256(raw).hexdigest() != digest:
                raise ValueError(name)
            data = loadmat(BytesIO(raw))
            signal = data["data"].ravel()
            rpm = float(data["fs"].item()) * 60
            assert len(signal) >= 179200 and 500 < rpm < 3000
            x = resample_poly(signal[:179200].astype(float), 5, 4)
            features = extract_features(spectra(x)[None], np.array([rpm]), SHIFT)
            assert np.isfinite(features).all()
            scores = classify(features)[0]
            rows.append(dict(file=name, watts=int(name[3])*100, rpm=rpm,
                             true="NIO".index(name[0]), inner=scores[0], outer=scores[1],
                             pred=int(scores.argmax()+1) if scores.max() > .5 else 0))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(confusion_matrix(df.true, df.pred), f1_score(df.true, df.pred, average="macro"))
    df.to_csv("reports/hust_external.csv", index=False)


if __name__ == "__main__":
    evaluate()
