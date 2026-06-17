#!/usr/bin/env python
# Day-over-day continuity (#3a): does the published lead-15 PERSISTENCE nowcast
# jitter from one day to the next, or is it as smooth as the true (finalized) series?
# For a run of CONSECUTIVE past dates D and ~200 CONUS pixels:
#   nowcast_SMI(D)   = persistence lead-15 nowcast (band 165), scored vs D's DOY climatology
#   finalized_SMI(D) = recorded center-60, scored vs the same climatology
# Compare day-to-day deltas: |Dnowcast| vs |Dfinalized|, and corr(Dnowcast, Dfinalized).
import os, sys, math, datetime as dt, numpy as np, torch, rasterio
sys.path.insert(0,"py"); import model_config, define_hyperparams as HP
ROOT=os.environ["HHP_OPS_DATA_ROOT"]
HIST="/data/ssd4/soil-moisture-ml-inference/inference-rasters/historical-forcing-data-normalized"
DEPTH=os.environ.get("DEPTH","middle"); HMED=f"{ROOT}/inference-history/{DEPTH}/median"
D0=dt.date(2024,5,25); NDAY=7                          # 7 consecutive days
def betacf(a,b,x):
    F=1e-300; qab=a+b; qap=a+1; qam=a-1; c=1.0; d=1-qab*x/qap
    if abs(d)<F: d=F
    d=1/d; h=d
    for m in range(1,300):
        m2=2*m; aa=m*(b-m)*x/((qam+m2)*(a+m2)); d=1+aa*d
        if abs(d)<F: d=F
        c=1+aa/c
        if abs(c)<F: c=F
        d=1/d; h*=d*c
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2)); d=1+aa*d
        if abs(d)<F: d=F
        c=1+aa/c
        if abs(c)<F: c=F
        d=1/d; e=d*c; h*=e
        if abs(e-1)<3e-16: break
    return h
def betai(a,b,x):
    if x<=0: return 0.0
    if x>=1: return 1.0
    lb=math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b); bt=math.exp(lb+a*math.log(x)+b*math.log(1-x))
    return bt*betacf(a,b,x)/a if x<(a+1)/(a+b+2) else 1-bt*betacf(b,a,1-x)/b
def ndtri(p):
    a=[-3.969683028665376e1,2.209460984245205e2,-2.759285104469687e2,1.383577518672690e2,-3.066479806614716e1,2.506628277459239e0]
    b=[-5.447609879822406e1,1.615858368580409e2,-1.556989798598866e2,6.680131188771972e1,-1.328068155288572e1]
    c=[-7.784894002430293e-3,-3.223964580411365e-1,-2.400758277161838e0,-2.549732539343734e0,4.374664141464968e0,2.938163982698783e0]
    d=[7.784695709041462e-3,3.224671290700398e-1,2.445134137142996e0,3.754408661907416e0]; pl=0.02425
    if p<pl: q=math.sqrt(-2*math.log(p)); return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p<=1-pl: q=p-0.5; r=q*q; return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    q=math.sqrt(-2*math.log(1-p)); return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
def smi(clim,x):
    clim=np.clip(np.asarray(clim,float),1e-6,1-1e-6)
    if len(np.unique(clim))<3: return np.nan
    m=clim.mean(); v=clim.var(ddof=1)
    if v<=0: return np.nan
    t=max(m*(1-m)/v-1,2); a,b=m*t,(1-m)*t
    cdf=min(max(betai(a,b,float(np.clip(x,1e-6,1-1e-6))),1e-12),1-1e-12)
    return float(np.clip(ndtri(cdf),-3.09,3.09))
with rasterio.open(f"{HIST}/normalized-data-{D0.isoformat()}.tif") as s:
    arr=s.read(1); H,W=arr.shape; tr=s.transform
coords=[(tr*(c+0.5,r+0.5)) for r in range(0,H,45) for c in range(0,W,45) if np.isfinite(arr[r,c])]
NP=len(coords)
def samp(p):
    if not os.path.exists(p): return None
    with rasterio.open(p) as s: return np.array(list(s.sample(coords)),dtype=np.float32)
mods=[]
for k in range(1,11):
    m=model_config.TemporalUNet(HP.num_classes,HP.input_size,HP.max_channels,HP.dropout)
    m.load_state_dict(torch.load(f"{ROOT}/weights/{DEPTH}/fold_{k}/model.pt",map_location="cpu")); m.eval(); mods.append(m)
dates=[D0+dt.timedelta(days=i) for i in range(NDAY)]
# cache real forcing over [min-164 .. max]
cache={}
for d in [dates[0]+dt.timedelta(days=k) for k in range(-164, NDAY)]:
    cache[d]=samp(f"{HIST}/normalized-data-{d.isoformat()}.tif")
def nowcast(D):                                   # persistence lead-15, band 165
    days=[D+dt.timedelta(days=i) for i in range(-164,1)]
    if any(cache.get(d) is None for d in days): return None
    base=np.stack([cache[d] for d in days],axis=1)
    cube=np.clip(np.concatenate([base, np.repeat(base[:,-1:,:],15,axis=1)],axis=1),0,1)
    with torch.no_grad(): return np.median(np.stack([mm(torch.from_numpy(cube))[:,164,0].numpy() for mm in mods]),axis=0)
NC=[]; FN=[]
for D in dates:
    md=D.strftime("%m-%d"); yr=int(D.strftime("%Y"))
    nc=nowcast(D); fin=samp(f"{HMED}/vwc_{D.isoformat()}.tif")
    C=np.stack([c for c in (samp(f"{HMED}/vwc_{Y}-{md}.tif") for Y in range(yr-29,yr+1)) if c is not None],axis=1)
    NC.append(np.array([smi(C[i],nc[i]) for i in range(NP)]))
    FN.append(np.array([smi(C[i],fin[i]) for i in range(NP)]))
NC=np.array(NC); FN=np.array(FN)                  # [NDAY, NP]
dN=np.abs(np.diff(NC,axis=0)); dF=np.abs(np.diff(FN,axis=0))   # day-to-day |change|
ok=np.isfinite(dN)&np.isfinite(dF)
print(f"DEPTH={DEPTH}  {dates[0]}..{dates[-1]}  pixels={NP}")
print(f"  nowcast day-to-day |dSMI|:   mean={dN[ok].mean():.3f}  p95={np.percentile(dN[ok],95):.3f}  max={dN[ok].max():.3f}")
print(f"  finalized day-to-day |dSMI|: mean={dF[ok].mean():.3f}  p95={np.percentile(dF[ok],95):.3f}  max={dF[ok].max():.3f}")
print(f"  excess jitter (nowcast-finalized, signed delta) sd: {np.std((np.diff(NC,axis=0)-np.diff(FN,axis=0))[ok]):.3f}")
fd=np.isfinite(np.diff(NC,axis=0))&np.isfinite(np.diff(FN,axis=0))
print(f"  corr(dNowcast, dFinalized): {np.corrcoef(np.diff(NC,axis=0)[fd], np.diff(FN,axis=0)[fd])[0,1]:.3f}")
print("  (nowcast |dSMI| ~ finalized |dSMI| => as smooth as reality; >> => adds jitter)")
