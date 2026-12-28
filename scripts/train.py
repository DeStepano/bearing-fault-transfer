"""Kaggle T4 only. Build the self-contained kernel with scripts/kernel.py."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from src.models.spectral import SpectralAdapter, masked_mean
from baseline import features
from src.data.folds import FOLDS


def run(force_shift=False, fold=None):
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Requires Kaggle T4")
    root = next(Path("/kaggle/input").rglob("paderborn_dev.npz")).parent
    sys.path.insert(0, str(next(root.glob("mantis*.whl"))))
    from mantis.architecture import Mantis8M
    with np.load(root / "paderborn_dev.npz") as f:
        x, y, ids, split, conditions = (f[k] for k in ("x", "y", "ids", "split", "condition"))
        assert len(set(f["hashes"])) == len(ids)
    tr, va = split == "train", split == "val"
    groups = np.array([r.split(":")[1] for r in ids])
    assert not set(groups[tr]) & set(groups[va])
    assert not any(s.startswith("N09") for s in conditions)
    assert len(set(groups[tr])) == 15 and len(set(groups[va])) == 5
    prefix = "shift_" if force_shift else "main_"
    if fold is not None:
        assert force_shift and set(groups) == set(sum(FOLDS, ()))
        va = np.isin(groups, FOLDS[fold])
        tr = ~va
        assert len(set(groups[tr])) == 15 and len(set(groups[va])) == 5
        prefix = f"fold{fold+1}_"
    select = sorted(set(conditions))
    if force_shift:
        tr &= conditions != "N15_M07_F04"
        select.remove("N15_M07_F04")
    results = []
    def report(name, seed, probs, **extra):
        pred = probs.argmax(1)
        scores = {s: float(f1_score(y[va][conditions[va] == s], pred[conditions[va] == s],
                                     average="macro")) for s in sorted(set(conditions))}
        row = dict(protocol=prefix, model=name, seed=seed, f1=float(f1_score(y[va], pred, average="macro")),
                   by_condition=scores, matrix=confusion_matrix(y[va], pred).tolist(), **extra)
        print(row, flush=True)
        results.append(row)
        with open(f"{prefix}{name}_{seed}.csv", "w") as out:
            writer = csv.writer(out)
            writer.writerow(["record_id", "true", "pred", "p_normal", "p_inner", "p_outer"])
            writer.writerows(zip(ids[va], y[va], pred, *probs.T))
        Path(prefix + "results.json").write_text(json.dumps(results, indent=2))

    # Same four vibration intervals as the neural models, aggregated by recording.
    feats = features(x[:, :, 0].reshape(-1, 2048)).reshape(len(y), 4, -1)
    for clf in (DummyClassifier(strategy="prior"),
                make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1500)),
                RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")):
        clf.fit(feats[tr].reshape(-1, 19), y[tr].repeat(4))
        probs = clf.predict_proba(feats[va].reshape(-1, 19)).reshape(-1, 4, 3).mean(1)
        report(type(clf).__name__, 42, probs)
    enc = Mantis8M(device="cuda")
    state = load_file(str(root / "model.safetensors"))
    # The original checkpoint predates registration of these deterministic buffers.
    for j in range(2):
        key = f"tokgen_unit.scalar_encoders.{j}.scales"
        state.setdefault(key, dict(enc.named_buffers())[key])
    enc.load_state_dict(state, strict=True)
    enc.eval().requires_grad_(False)
    train_x = torch.tensor(x[tr], device="cuda")
    valid_x = torch.tensor(x[va], device="cuda").flatten(0, 1)
    target = torch.tensor(y[tr], device="cuda", dtype=torch.long)
    weights = target.bincount().float().reciprocal()
    def embed(batch, adapter):
        mask = torch.ones(batch.shape[:2], device=batch.device, dtype=torch.bool)
        if adapter is not None:
            batch, g = adapter(batch, mask, return_gains=True)
        z = enc(batch.reshape(-1, 1, 512)).reshape(len(batch), 3, 256)
        return masked_mean(z, mask), (g.log().square().mean() if adapter is not None else 0.)

    with torch.no_grad():
        def cache(xx):
            return torch.cat([enc(chunk.reshape(-1,1,512)).reshape(len(chunk),3,256)
                              for chunk in xx.split(128)])
        all_train = cache(train_x.flatten(0, 1)).reshape(len(target), 16, 3, 256)
        all_val = cache(valid_x)
    for seed in (42, 123, 2026):
        for name in (("V", "B", "S") if fold is None else ("B", "S")):
            base_train = all_train[:, :, 0] if name == "V" else all_train.mean(2)
            base_val = all_val[:, 0] if name == "V" else all_val.mean(1)
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, 3)).cuda()
            adapter = SpectralAdapter().cuda() if name == "S" else None
            params = list(head.parameters()) + (list(adapter.parameters()) if adapter is not None else [])
            opt = torch.optim.AdamW(params, lr=.001, weight_decay=.0001)
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(seed)
            best, grad = -1., None
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            for epoch in range(5):
                head.train()
                # Draw four blocks per record per epoch, one per interval.
                rec = torch.arange(len(target)).repeat_interleave(4)
                block = 4 * (torch.arange(len(rec)) % 4) + torch.randint(4, (len(rec),), generator=rng)
                for idx in torch.randperm(len(rec), generator=rng).split(64):
                    i, j = rec[idx].cuda(), block[idx].cuda()
                    if adapter is None:
                        z, penalty = base_train[i, j], 0.
                    else:
                        z, penalty = embed(train_x[i, j], adapter)
                    loss = nn.functional.cross_entropy(head(z), target[i], weight=weights) + .001 * penalty
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if adapter is not None and grad is None:
                        grad = adapter.net[-1].weight.grad.norm().item()
                        assert np.isfinite(grad) and grad > 0 and all(p.grad is None for p in enc.parameters())
                    opt.step()
                if fold is not None and epoch < 4:
                    continue
                head.eval()
                with torch.no_grad():
                    if fold is not None:
                        # Both adapter and encoder process each channel independently.
                        # Pool only present channels. No dropout training in this control.
                        channels = all_val
                        if adapter is not None:
                            channels = cache(torch.cat([
                                adapter(chunk, torch.ones(chunk.shape[:2], device="cuda", dtype=torch.bool))
                                for chunk in valid_x.split(128)]))
                        for mask_id in range(1, 8):
                            bits = f"{mask_id:03b}"
                            mask = torch.tensor([b == "1" for b in bits], device="cuda").expand(len(channels), -1)
                            zv = masked_mean(channels, mask)
                            p = head(zv).softmax(-1).reshape(-1, 16, 3).mean(1).cpu().numpy()
                            report(name + bits, seed, p, best_epoch=epoch+1, gradient=grad,
                                   gpu=torch.cuda.get_device_name())
                        continue
                    zv = base_val if adapter is None else torch.cat(
                        [embed(chunk, adapter)[0] for chunk in valid_x.split(128)])
                    p = head(zv).softmax(-1).reshape(-1, 16, 3).mean(1).cpu().numpy()
                    score = np.mean([f1_score(y[va][conditions[va] == s],
                                              p[conditions[va] == s].argmax(1), average="macro")
                                     for s in select])
                    if score > best:
                        best, best_p, best_epoch = score, p, epoch+1
                        torch.save(dict(head=head.state_dict(), adapter=adapter.state_dict()
                                        if adapter is not None else None), f"{prefix}{name}_{seed}.pt")
            if fold is not None:
                continue
            report(name, seed, best_p, best_epoch=best_epoch, gradient=grad,
                   seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                   gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__))


if __name__ == "__main__":
    run()
    run(force_shift=True)
