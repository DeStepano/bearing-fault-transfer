"""Harmonic feature extraction and single-record inference without training dependencies."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import joblib
from scipy.fft import rfft, irfft
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from threadpoolctl import threadpool_limits

N = 224000
WINDOW = np.hanning(N).astype("f")
HZ = np.arange(N//2+1)/3.5


def spectra(signal):
    x = signal.astype("f")
    spec = rfft(x-x.mean())
    power = abs(spec)**2
    smooth = uniform_filter1d(power,701)
    whitened = spec / np.sqrt(smooth.clip(min=power.mean()*1e-4))
    rows = []
    for s,lo,hi in [(spec,500,12000),(spec,500,4000),(spec,4000,9000),
                    (spec,9000,16000),(whitened,500,16000),(whitened,500,8000),
                    (whitened,8000,30000),(spec,16000,30000)]:
        wave = irfft(s*((HZ>=lo)&(HZ<hi)))
        energy = wave**2
        energy /= energy.mean()
        rows.append(abs(rfft((energy-1)*WINDOW)[:4200])*(4/N))
    rows.append(abs(rfft(x*WINDOW)[:4200])*(4/N))
    return np.stack(rows)



# h=1..6. Inner-ring impacts may be modulated by shaft rotation.
H = np.arange(1,7)
SLIP = np.arange(.032,.101,.003)
CENTERS = np.stack([5-SLIP,3+SLIP])
ORDERS = CENTERS[:,:,None,None]*H[:,None]+np.array([0,-1,1,-2,2])



def describe(spec,rpm,orders=ORDERS):
    # Aggregate across possible slip, harmonics and carrier bands. Preserve the
    # same characteristic order for every harmonic of a candidate.
    peaks = maximum_filter1d(spec,3,axis=-1)
    index = np.rint(orders[None,:,:,:,:]*(rpm[:,None,None,None,None]*3.5/60)).astype(int)
    v = peaks[np.arange(len(spec))[:,None,None,None,None],:,index]
    # batch, ring, slip, harmonic, sideband, carrier
    v = np.log1p(v)
    main = v[:,:,:,:,0,:]
    side = v[:,:,:,:,1:,:]
    out = []
    for sub in [main,side.mean(4),side.max(4)]:
        first = sub[:,:,:,0]
        out.extend([first.max(2).max(2),first.max(2).mean(2),
                    sub.mean(3).max(2).max(2),sub[:,:,:,:3].mean(3).max(2).max(2),
                    sub.mean(4).mean(3).max(2),sub[:,:,:,:3].mean(4).mean(3).max(2)])
    core = np.stack(out,axis=2)
    wide = [core.reshape(len(v),-1)]
    for sub in [main,side.mean(4)]:
        wide.extend([sub[:,:,:,0].max(2).reshape(len(v),-1),
                     sub.mean(3).max(2).reshape(len(v),-1),
                     sub.max(2).max(3).reshape(len(v),-1)])
    return np.concatenate(wide,axis=1)



def comb(s,rpm,shift=(0.,0.)):
    # Each candidate order defines a comb. Compare its teeth with background.
    s = s[:,:4200]
    amp = s/np.repeat(np.median(s.reshape(len(s),56,75),axis=2),75,axis=1).clip(1e-10)
    columns = []
    for x in (np.log1p(amp),amp.clip(max=5)):
        for width in (1,3,7):
            v = uniform_filter1d(x,width,axis=1)
            v = v-uniform_filter1d(v,41,axis=1)
            for center,sign in [(3+shift[1],1),(5+shift[0],-1)]:
                base = center+sign*np.arange(.03,.106,.001)
                for upper in (600,1150):
                    n = (upper/((center+.12)*rpm/60)).astype(int)
                    h = np.arange(1,n.max()+1)
                    i = (base[None,:,None]*rpm[:,None,None]*(3.5/60)*h).round().astype(int)
                    mask = h<=n[:,None,None]
                    value = v[np.arange(len(s))[:,None,None],i.clip(max=v.shape[1]-1)]*mask
                    energy = value.sum(2)/np.sqrt(n[:,None])
                    columns.extend([energy.max(1),np.percentile(energy,85,axis=1),
                                    energy.max(1)-np.median(energy,axis=1)])
    return np.stack(columns,axis=1)



def ring_inputs(features,ring):
    x = features["all"]
    core = x[:,:36].reshape(len(x),2,18)[:,ring-1]
    bands = np.concatenate([x[:,36:54],x[:,54:72],x[:,72:84],
                            x[:,84:102],x[:,102:120],x[:,120:132]],axis=1)
    extra = np.concatenate([v.reshape(len(x),2,-1)[:,ring-1] for v in
                            np.split(bands,[18,36,48,66,84],axis=1)],axis=1)
    lines = x[:,132:].reshape(len(x),3,6,2,6)[:,:,:,2-ring,:].reshape(len(x),-1)
    return dict(base=np.c_[core,extra],extended=np.c_[core,extra,lines],
                raw=lines[:,:36],comb=lines)



def infer(bundle,x):
    scaler,model,trees = bundle
    z = scaler.transform(np.log1p(np.maximum(x,0))).clip(-3,3)
    return (model.predict_proba(z)[:,1]+trees.predict_proba(z)[:,1])/2



def vote(ensemble,x):
    return np.mean([infer(bundle,x) for bundle in ensemble],axis=0)


def extract_features(raw,rpm,shift=(0.,0.)):
    # Preserve the same 75-bin noise windows, allowing higher orders at CWRU speeds.
    # The 6205's upper sidebands can exceed 3000 bins even at 1500 rpm.
    bins = 4200 if np.max(rpm)>1530 or np.any(shift) else 3000
    spec = raw[:,:,:bins].copy()
    noise = np.median(spec.reshape(len(spec),9,bins//75,75),axis=3)
    spec /= np.repeat(noise.clip(1e-10),75,axis=2)
    orders = ORDERS + np.asarray(shift)[:,None,None,None]*H[:,None]
    features = [describe(spec,rpm,orders)] + [comb(raw[:,i],rpm,shift) for i in (8,1,5)]
    return np.column_stack(features)


@lru_cache(maxsize=2)
def weights(j):
    return joblib.load(Path("outputs/order/cyclic")/f"bag_{j}.joblib")


def classify(features):
    with threadpool_limits(2):
        return np.column_stack([vote(weights(j),ring_inputs({"all":features},j+1)["extended"])
                                for j in (0,1)])


def diagnose(signal,rpm):
    if not 870<=rpm<=1530 or len(signal)<N or not np.isfinite(signal).all() or np.ptp(signal[:N])==0:
        raise ValueError("Проверьте скорость и сигнал вибрации.")
    spec = spectra(signal[:N])
    if not np.isfinite(spec).all():
        raise ValueError("Не удалось вычислить спектр.")
    scores = classify(extract_features(spec[None],np.array([rpm])))[0]
    return (int(scores.argmax()+1) if scores.max()>.5 else 0),scores
