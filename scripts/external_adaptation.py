"""Exploratory few-shot transfer. Fixed protocols, no target-test tuning.

CWRU: load 0 HP for adaptation, 1–3 HP for test (physical specimens may recur).
HUST: 6205 for adaptation, four different sizes for test. Features only use
metadata and vibrations; no target test labels in fitting or scaling.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="2"
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scripts.bag_check import inputs, train
from scripts.transfer import external
from src.models.harmonic import spectra, extract_features, classify, ring_inputs, infer
from src.models.modulation import GEOMETRY
from scripts.cwru_external import SHIFT
from baseline import FILES

torch.set_num_threads(2)
def xform(x): return np.log1p(np.maximum(x,0))
def choose(s): return np.where(s.max(1)>.5,s.argmax(1)+1,0)
def architecture(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(174,64),nn.ReLU(),nn.Dropout(.2),
                         nn.Linear(64,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))
def fit(net,scaler,x,y,r,seed,epochs):
    use=(y==0)|(y==r)
    z=torch.tensor(scaler.transform(xform(x[use])).clip(-3,3),dtype=torch.float32)
    t=torch.tensor((y[use]==r).astype(np.float32))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(t)-t.sum())/t.sum()))
    gen=torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    net.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(t),generator=gen).split(64):
            opt.zero_grad(); loss(net(z[idx]).squeeze(1),t[idx]).backward(); opt.step()
    return net
def predict(net,scaler,x):
    z=torch.tensor(scaler.transform(xform(x)).clip(-3,3),dtype=torch.float32)
    net.eval()
    with torch.no_grad(): return torch.sigmoid(net(z).squeeze(1)).numpy()
def shift(size):
    if size==6205:return SHIFT
    bore,od,ball,n=GEOMETRY[size-6200]; ratio=2*ball/(bore+od)
    return (n/2*(1+ratio)-4.9469,n/2*(1-ratio)-3.0530)
def trial():
    rows=[]; xs=[]
    hp={str(n):i for seqs in FILES.values() for seq in seqs for i,n in enumerate(seq)}
    for ds,name,y,x,rpm in external():
        size=6205 if ds=="CWRU" else 6200+int(name[1])
        adapt=(hp[name]==0) if ds=="CWRU" else size==6205
        rows.append(dict(dataset=ds,file=name,size=size,adapt=adapt,true=y))
        xs.append(extract_features(spectra(x)[None],np.array([rpm]),shift(size))[0])
    d=pd.DataFrame(rows); X=np.stack(xs)
    assert len(d)==65 and np.isfinite(X).all()
    assert d.groupby(["dataset","adapt"]).size().to_dict()=={("CWRU",False):15,("CWRU",True):5,("HUST",False):36,("HUST",True):9}
    print("External features ready",flush=True)
    ids,sy,g,m,stest,sf=inputs()
    sx=[ring_inputs(sf,r)["extended"][~stest] for r in (1,2)]; sy=sy[~stest]
    tx=[ring_inputs({"all":X},r)["extended"] for r in (1,2)]
    source=[]
    for r in (1,2):
        a=sx[r-1]; keep=(sy==0)|(sy==r)
        scaler=StandardScaler().fit(xform(a[keep]))
        net=fit(architecture(42+r),scaler,a,sy,r,42+r,60)
        source.append((net,scaler))
    print("MLP source trained",flush=True)
    classical=classify(X)
    neural=np.column_stack([predict(net,scaler,tx[i]) for i,(net,scaler) in enumerate(source)])
    results=[]
    for ds in ("CWRU","HUST"):
        a=(d.dataset==ds).to_numpy() & d.adapt.to_numpy()
        b=(d.dataset==ds).to_numpy() & ~d.adapt.to_numpy()
        y=d.true.to_numpy()
        predictions={}
        predictions["LR+ET / direct"]=choose(classical[b])
        predictions["MLP / direct"]=choose(neural[b])
        # Calibration is not fine-tuning: only a target multinomial LR on two frozen log-odds.
        # Regularization constant fixed in advance, no optimization using target-test metrics.
        logits=np.log(np.clip(classical,1e-6,1-1e-6)/np.clip(1-classical,1e-6,1))
        calibrator=LogisticRegression(C=1.,class_weight="balanced",max_iter=500)
        calibrator.fit(logits[a],y[a])
        predictions["LR+ET / calibration"]=calibrator.predict(logits[b])
        scratch=[]; ft=[]; cs=[]
        for r in (1,2):
            x=tx[r-1]; keep=a&((y==0)|(y==r))
            # Same source architecture, one pair instead of source subset bagging:
            # only a handful of target examples; no meaningful extra held-out subsets.
            cs.append(infer(train(x,y,a,r),x[b]))
            sc=StandardScaler().fit(xform(x[keep]))
            scratch.append(predict(fit(architecture(42+r),sc,x[a],y[a],r,42+r,60),sc,x[b]))
            net,scale=source[r-1]
            ft.append(predict(fit(copy.deepcopy(net),scale,x[a],y[a],r,42+r,60),scale,x[b]))
        predictions["LR+ET / scratch"]=choose(np.column_stack(cs))
        predictions["MLP / scratch"]=choose(np.column_stack(scratch))
        predictions["MLP / fine-tune"]=choose(np.column_stack(ft))
        for meth,p in predictions.items():
            truth=y[b]; normal=truth==0; fault=~normal
            results.append(dict(dataset=ds,method=meth,adapt_n=int(a.sum()),test_n=int(b.sum()),
                specificity=float(np.mean(p[normal]==0)),sensitivity=float(np.mean(p[fault]!=0)),
                macro_f1=f1_score(truth,p,average="macro",labels=[0,1,2],zero_division=0),
                correct=int((p==truth).sum())))
            for f,t,pr in zip(d.file[b],truth,p): yield ds,meth,f,int(t),int(pr)
        print(pd.DataFrame([v for v in results if v["dataset"]==ds]).to_string(index=False),flush=True)
    pd.DataFrame(results).to_csv("reports/external_adaptation_metrics.csv",index=False)
if __name__=="__main__":
    pd.DataFrame(list(trial()),columns=["dataset","method","file","true","pred"]).to_csv("reports/external_adaptation_predictions.csv",index=False)
