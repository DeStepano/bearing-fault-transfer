"""Run with scripts.team_kernel. Notebook definitions are inserted at build time."""
import csv
import json
import sys
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score


def load_corpus(root, name):
    if name == "paderborn":
        with np.load(next(root.rglob("team.npz"))) as data:
            ids, x, y, mode = (data[k] for k in ("ids","x","y","modes"))
        split = np.select([np.isin(mode,["N15_M07_F10","N15_M01_F10"]),
                           mode=="N15_M07_F04", mode=="N09_M07_F10"],[0,1,2],default=-1)
        assert np.bincount(split).tolist()==[620,310,310]
    else:
        with np.load(next(root.rglob("cwru.npz"))) as data:
            count = np.diff(data["offsets"])
            ids = np.repeat(data["ids"],count)
            x = data["x"]
            y = np.repeat(data["y"],count)
            split = np.repeat([max(0,int(m[0])-1) for m in data["modes"]],count)
    assert not set(ids[split==0]) & set(ids[split==2])
    mean = x[split==0].mean((0,2),keepdims=True)
    std = x[split==0].std((0,2),keepdims=True)
    x = (x-mean)/(std+1e-8)
    return ids,x,y,split,mean,std


def run_team(root, enc, name, seeds=(42,123,2026)):
    global NUM_CHANNELS, NUM_CLASSES
    ids,x,y,split,mu,sd = load_corpus(root,name)
    tr,va,te = [np.flatnonzero(split==i) for i in range(3)]
    NUM_CHANNELS, NUM_CLASSES = x.shape[1],len(set(y[tr]))
    xt = torch.tensor(x,device="cuda")
    yt = torch.tensor(y,device="cuda",dtype=torch.long)

    @torch.no_grad()
    def embed(data,adapter=None):
        return torch.cat([features_plus(enc,batch,adapter)[0] for batch in data.split(64)])

    z = embed(xt)
    dim = z.shape[2]
    assert dim == 512
    scaler = StandardScaler().fit(z[tr].flatten(1).cpu().numpy())
    zm,zs = [torch.tensor(a,device="cuda",dtype=torch.float32).reshape(1,NUM_CHANNELS,dim)
             for a in (scaler.mean_,scaler.scale_)]
    base = scaled(z,zm,zs)
    clf = LogisticRegression(max_iter=1000,random_state=42).fit(base[tr].flatten(1).cpu().numpy(),y[tr])
    assert np.array_equal(clf.classes_,np.arange(NUM_CLASSES))
    print(name,len(tr),len(va),len(te),dim,flush=True)
    records = []

    @torch.no_grad()
    def report(model,adapter,tag,seed,epoch):
        model.eval()
        features = base[te] if adapter is None else scaled(embed(xt[te],adapter),zm,zs)
        for k in range(1,2**NUM_CHANNELS):
            bits = format(k,f"0{NUM_CHANNELS}b")
            mask = torch.tensor([v=="1" for v in bits],device="cuda").expand(len(te),-1)
            logits = model(features,mask=mask)
            p = logits.softmax(1).cpu().numpy()
            assert np.isfinite(p).all()
            for rid in np.unique(ids[te]):
                take = ids[te]==rid
                labels = y[te][take]
                assert len(set(labels))==1
                prob = p[take].mean(0)
                records.append([tag,seed,epoch,bits,rid,labels[0],prob.argmax(),*prob])
        print(name,tag,seed,epoch,flush=True)

    for seed in seeds:
        for joint in (False,True):
            torch.manual_seed(seed)
            model = ResidualChannelMantis(dim,clf).cuda()
            if seed == 42 and not joint:
                report(model,None,"LR",seed,0)
            adapter = SpectralAdapter().cuda() if joint else None
            params = list(model.parameters()) + (list(adapter.parameters()) if joint else [])
            opt = torch.optim.AdamW(params,lr=1e-3)
            rng = torch.Generator().manual_seed(seed)
            torch.manual_seed(seed)
            best = -1.
            for epoch in range(1,31):
                model.train()
                for perm in torch.randperm(len(tr),generator=rng).split(32):
                    idx = tr[perm.numpy()]
                    inp,reg = base[idx],0.
                    if joint:
                        tmp,reg = features_plus(enc,xt[idx],adapter)
                        inp = scaled(tmp,zm,zs)
                    loss = nn.functional.cross_entropy(model(inp),yt[idx]) + .001*reg
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if joint and epoch == 1:
                        norm = adapter.net[-1].weight.grad.norm()
                        assert norm > 0 and torch.isfinite(norm)
                    opt.step()
                model.eval()
                with torch.no_grad():
                    zv = scaled(embed(xt[va],adapter),zm,zs) if joint else base[va]
                    pred = model(zv).argmax(1).cpu().numpy()
                    score = f1_score(y[va],pred,average="macro")
                if epoch == 1 or epoch % 5 == 0:
                    print(f"{name} {seed} joint={joint}  {epoch}/30  val F1={score:.4f}",flush=True)
                if score > best:
                    best = score
                    state = dict(model=deepcopy(model.state_dict()),adapter=deepcopy(adapter.state_dict()) if joint else None,
                                 epoch=epoch,score=float(score),mean=torch.tensor(mu),std=torch.tensor(sd),zm=zm,zs=zs)
            model.load_state_dict(state["model"])
            if joint:
                adapter.load_state_dict(state["adapter"])
            tag = "joint" if joint else "channel"
            torch.save(state,f"{name}_{tag}_{seed}.pt")
            report(model,adapter,tag,seed,state["epoch"])
    with open(name+"_team.csv","w") as f:
        writer = csv.writer(f)
        writer.writerow(["model","seed","epoch","mask","id","true","pred",*[f"p{i}" for i in range(NUM_CLASSES)]])
        writer.writerows(records)


if __name__ == "__main__":
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Kaggle T4 required")
    root = Path("/kaggle/input")
    sys.path.insert(0,str(next(root.rglob("mantis*.whl"))))
    enc = load_plus(next(root.rglob("plus-model.safetensors")),"cuda")
    for corpus in ("paderborn","cwru"):
        run_team(root,enc,corpus)
    Path("device.json").write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))))
