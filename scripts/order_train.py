"""GPU comparison with reusable CPU-compatible fit. Select by bearing-disjoint out-of-fold predictions on development."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score


def folds(groups, y):
    fold = np.full(len(y), -1)
    for k in range(3):
        keys = np.unique(groups[y == k])
        assert len(keys) in (4, 8)
        for i, key in enumerate(keys):
            fold[groups == key] = i % 4
    assert min(fold) >= 0
    return fold


def design(raw, kind):
    snr = raw[:, :, 1:24:2].reshape(-1, 5, 2, 6)
    summary = np.stack([snr.max(1), snr.mean(1)], 1)
    if kind == "linear":
        return np.log(summary.mean(-1).reshape(len(raw), -1))
    if kind == "mlp":
        return np.log(summary.reshape(len(raw), -1))
    return np.log(raw.reshape(len(raw), -1).clip(1e-10))


def fit(x, y, train, valid, kind, seed, device="cuda"):
    torch.manual_seed(seed)
    a = torch.as_tensor(x, dtype=torch.float32, device=device)
    b = torch.as_tensor(y[train], dtype=torch.long, device=device)
    train = torch.as_tensor(train, dtype=torch.bool, device=a.device)
    valid = torch.as_tensor(valid, dtype=torch.bool, device=a.device)
    mu, std = a[train].mean(0), a[train].std(0).clamp_min(1e-5)
    z = ((a-mu)/std).clamp(-5,5)
    if kind == "linear":
        net = torch.nn.Linear(a.shape[1], 3).to(device)
    else:
        net = torch.nn.Sequential(torch.nn.Linear(a.shape[1],32),torch.nn.GELU(),
                                  torch.nn.Dropout(.25),torch.nn.Linear(32,3)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.025 if kind=="linear" else .005, weight_decay=.05)
    criterion = torch.nn.CrossEntropyLoss(weight=b.bincount().float().reciprocal())
    inputs = z[train]
    for _ in range(120):
        opt.zero_grad()
        loss = criterion(net(inputs), b)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        probs = net(z[valid]).softmax(1).cpu().numpy()
    return probs, dict(mu=mu.cpu(),std=std.cpu(),state=net.cpu().state_dict())


def run(path):
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Select GPU T4")
    with np.load(path) as data:
        ids, raw, y, split = (data[k] for k in ("ids","x","y","split"))
    groups = np.array([i.split(":")[1] for i in ids])
    modes = np.array([i.split(":")[2] for i in ids])
    dev = split != "test"
    test = ~dev
    assert 1118<=dev.sum()<=1197 and test.sum()==632 and np.isfinite(raw).all()
    assert set(groups[dev]).isdisjoint(groups[test]) and all(i.startswith("N15") for i in modes[dev])
    fold = folds(groups[dev], y[dev])
    scores = {}
    seeds = [42,123,2026]
    for kind in ("linear","mlp","wide"):
        x = design(raw[dev], kind)
        prob = np.zeros((len(x),3))
        for i in range(4):
            print(f"{kind} · группа {i+1}/4", flush=True)
            prob[fold==i] = np.mean([fit(x,y[dev],fold!=i,fold==i,kind,s)[0] for s in seeds],0)
        assert np.isfinite(prob).all()
        scores[kind] = f1_score(y[dev],prob.argmax(1),average="macro")
        print(kind, scores[kind], flush=True)
        pd.DataFrame(dict(id=ids[dev],fold=fold,true=y[dev],pred=prob.argmax(1))).to_csv(kind+"_oof.csv",index=False)
    winner = max(scores,key=scores.get)
    print("Selected",winner,flush=True)
    x = design(raw,winner)
    runs = []
    for s in seeds:
        p, state = fit(x,y,dev,test,winner,s)
        torch.save(state,f"order_{s}.pt")
        runs.append(p)
    prob = np.mean(runs,0)
    assert np.isfinite(prob).all()
    frame = pd.DataFrame(dict(id=ids[test],mode=modes[test],true=y[test],pred=prob.argmax(1),
                              normal=prob[:,0],inner=prob[:,1],outer=prob[:,2]))
    frame.to_csv("order_predictions.csv",index=False)
    for mode, rows in frame.groupby("mode"):
        print(mode, f1_score(rows.true,rows.pred,average="macro"), confusion_matrix(rows.true,rows.pred))
    Path("order_run.json").write_text(json.dumps(dict(winner=winner,scores=scores,seeds=seeds,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)),indent=2))


if __name__ == "__main__":
    run(next(Path("/kaggle/input").rglob("orders.npz")))
