"""Fixed protocol for paired adapter ablation, executed only on Kaggle T4."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file
from src.models.spectral import SpectralAdapter


def experiment(root, extra, enc, corpus, seeds=(42,123,2026)):
    with np.load(extra / ("cwru.npz" if corpus == "cwru" else "paderborn_test.npz")) as data:
        ids, y, modes, train, offsets, x = (data[k] for k in ("ids","y","modes","train","offsets","x"))
    if corpus == "paderborn":
        assert not train.any()
        with np.load(root / "paderborn_dev.npz") as d:
            assert not set(i.split(":")[1] for i in d["ids"]) & set(i.split(":")[1] for i in ids)
            assert all(m.startswith("N15") for m in d["condition"])
            xt, yt = d["x"], d["y"]
        assert xt.shape == (1197,16,3,512)
    else:
        assert np.array_equal(train, modes != "3HP") and train.sum() == 15
        n = min(np.diff(offsets)[train])
        # Uniform coverage across the file and equal counts per training record.
        xt = np.stack([x[np.linspace(a,b-1,n,dtype=int)]
                       for a,b,t in zip(offsets,offsets[1:],train) if t])
        yt = y[train]
    valid = ~train
    sizes = np.diff(offsets)[valid]
    test = torch.tensor(x[np.repeat(valid, np.diff(offsets))],device="cuda")
    xt = torch.tensor(xt,device="cuda")
    target = torch.tensor(yt,dtype=torch.long,device="cuda")
    weight = target.bincount().float().reciprocal()
    print(corpus,xt.shape,test.shape,flush=True)

    def encode(batch, adapter):
        penalty = 0.
        if adapter is not None:
            batch, gains = adapter(batch,return_gains=True)
            penalty = gains.log().square().mean()
        z = enc(batch.reshape(-1,1,512)).reshape(len(batch),batch.shape[1],256)
        return z.mean(1), penalty

    for seed in seeds:
        for name in ("B","S"):
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Linear(256,128), nn.GELU(), nn.Dropout(.1), nn.Linear(128,3)).cuda()
            adapter = SpectralAdapter().cuda() if name == "S" else None
            params = list(head.parameters()) + (list(adapter.parameters()) if adapter is not None else [])
            opt = torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(seed)
            grad = None
            for epoch in range(5):
                if corpus == "cwru":
                    i = torch.arange(len(xt)).repeat_interleave(xt.shape[1])
                    j = torch.arange(xt.shape[1]).repeat(len(xt))
                else:
                    i = torch.arange(len(xt)).repeat_interleave(4)
                    j = 4*(torch.arange(len(i))%4) + torch.randint(4,(len(i),),generator=rng)
                for idx in torch.randperm(len(i),generator=rng).split(64):
                    a,b = i[idx].cuda(),j[idx].cuda()
                    z, penalty = encode(xt[a,b],adapter)
                    loss = nn.functional.cross_entropy(head(z),target[a],weight=weight) + .001*penalty
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if adapter is not None and grad is None:
                        grad = adapter.net[-1].weight.grad.norm().item()
                        assert np.isfinite(grad) and grad > 0
                    opt.step()
                print(f"{corpus} {seed} {name}  {epoch+1}/5",flush=True)
                assert torch.isfinite(loss) and all(p.grad is None for p in enc.parameters())
            head.eval()
            with torch.no_grad():
                p = torch.cat([head(encode(chunk,adapter)[0]).softmax(-1) for chunk in test.split(128)])
                probs = torch.stack([v.mean(0) for v in p.split(sizes.tolist())]).cpu().numpy()
            assert np.isfinite(probs).all()
            stem = f"{corpus}_{name}_{seed}"
            with open(stem+".csv","w") as f:
                writer = csv.writer(f)
                writer.writerow(["id","mode","true","pred","normal","inner","outer"])
                writer.writerows(zip(ids[valid],modes[valid],y[valid],probs.argmax(1),*probs.T))
            torch.save(dict(head=head.state_dict(),adapter=adapter.state_dict() if adapter else None),stem+".pt")
            print(stem,grad,flush=True)


def main():
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Kaggle T4 required")
    root = next(Path("/kaggle/input").rglob("paderborn_dev.npz")).parent
    extra = next(Path("/kaggle/input").rglob("paderborn_test.npz")).parent
    sys.path.insert(0,str(next(root.glob("mantis*.whl"))))
    from mantis.architecture import Mantis8M
    enc = Mantis8M(device="cuda")
    state = load_file(str(root / "model.safetensors"))
    for j in range(2):
        k = f"tokgen_unit.scalar_encoders.{j}.scales"
        state.setdefault(k,dict(enc.named_buffers())[k])
    enc.load_state_dict(state,strict=True)
    enc.eval().requires_grad_(False)
    for corpus in ("cwru","paderborn"):
        experiment(root,extra,enc,corpus)
    Path("run.json").write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                                               numpy=np.__version__,epochs=5,seeds=[42,123,2026])))


if __name__ == "__main__":
    main()
