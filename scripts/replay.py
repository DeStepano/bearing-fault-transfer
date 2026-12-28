"""Replay Colab checkpoints on CPU without fitting. Verify probabilities and decisions."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.models.inference import BearingPredictor
from src.models.joint import JointPredictor
from src.data.catalog import LABELS

SEEDS = (42,123,2026)


def check(ref, p, columns):
    delta = np.abs(ref[columns].to_numpy()-p)
    np.testing.assert_allclose(p,ref[columns],atol=1e-4,rtol=1e-4)
    np.testing.assert_array_equal(p.argmax(1),ref.pred)
    return float(delta.max())


@torch.inference_mode()
def replay():
    count,peak=0,0.
    for corpus in ("paderborn","cwru"):
        single=corpus=="cwru"
        for group in ("team","final"):
            root=Path("outputs")/group
            src = "final-input/cwru" if single else ("team-input/team" if group=="team" else "final-input/paderborn_test")
            with np.load(f"outputs/{src}.npz") as d:
                take=d["modes"]=="N09_M07_F10" if group=="team" and not single else ~d["train"]
                ids=d["ids"][take]
                sizes=np.diff(d["offsets"]) if "offsets" in d else np.ones(len(take),int)
                x=torch.from_numpy(d["x"][np.repeat(take,sizes)])
                sizes=sizes[take]
            if group=="team":
                data=pd.read_csv(root/f"{corpus}_team.csv",dtype={"mask":str})
                for seed in SEEDS:
                    model=JointPredictor("CWRU" if single else "Paderborn",seed)
                    for tag in ("channel","joint"):
                        state=torch.load(root/f"{corpus}_{tag}_{seed}.pt",map_location="cpu",weights_only=True)
                        model.head.load_state_dict(state["model"])
                        if state["adapter"] is not None:
                            model.adapter.load_state_dict(state["adapter"])
                        for key in ("mean","std","zm","zs"):
                            torch.testing.assert_close(getattr(model,key),state[key])
                        z=(x-model.mean)/(model.std+1e-8)
                        if tag=="joint":
                            z=model.adapter(z)
                        embeds=torch.cat([model.enc(b) for b in z.reshape(-1,1,512).split(64)]).reshape(len(x),x.shape[1],512)
                        embeds=(embeds-model.zm)/model.zs
                        tags=[tag,"LR"] if seed==42 and tag=="channel" else [tag]
                        for t in tags:
                            for bits,frame in data[(data.seed==seed)&(data.model==t)].groupby("mask"):
                                mask=torch.tensor([b=="1" for b in bits]).expand(len(x),-1)
                                if t=="LR":
                                    logits=model.head.base_classifier(embeds.masked_fill(~mask[...,None],0).flatten(1))
                                else:
                                    logits=model.head(embeds,mask)
                                p=torch.stack([a.mean(0) for a in logits.softmax(1).split(sizes.tolist())]).numpy()
                                peak=max(peak,check(frame.set_index("id").loc[ids],p,[f"p{i}" for i in range(p.shape[1])]))
                                count+=len(ids)
            else:
                for seed in SEEDS:
                    for name in ("B","S"):
                        stem=f"{corpus}_{name}_{seed}"
                        net=BearingPredictor.load(root/(stem+".pt"))
                        frame=pd.read_csv(root/(stem+".csv")).set_index("id").loc[ids]
                        probs=torch.cat([net(b,torch.ones(b.shape[:2],dtype=torch.bool)).softmax(1)
                                         for b in x.split(48)])
                        p=torch.stack([a.mean(0) for a in probs.split(sizes.tolist())]).numpy()
                        peak=max(peak,check(frame,p,list(LABELS)))
                        count+=len(ids)
                        print(stem,count,peak,flush=True)
            print(corpus,group,count,peak,flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    replay()
