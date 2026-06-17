#!/usr/bin/env python
# Wet-day stress test: does PERSISTENCE over-predict on storm days (freezing a wet
# day's precip/rolling bands -> "15 more wet days"), and is CLIMATOLOGY safer there?
# For several dates x ~200 pixels: persist & clim lead-15 nowcast SMI vs finalized SMI,
# stratified by day-T daily precip (band `pr`) — the wettest pixels are the worry.
import os, sys, math, datetime as dt, numpy as np, torch, rasterio
sys.path.insert(0,"py"); import model_config, define_hyperparams as HP
ROOT=os.environ["HHP_OPS_DATA_ROOT"]
HIST="/data/ssd4/soil-moisture-ml-inference/inference-rasters/historical-forcing-data-normalized"
CLIM=os.environ.get("CLIM_FUTURE_DIR","/data/ssd3/hhp-kgml-soil-moisture-ops-outputs/clim-future-forcing")
DEPTH=os.environ.get("DEPTH","middle"); HMED=f"{ROOT}/inference-history/{DEPTH}/median"
PR_IDX=4; YEAR_IDX=9; Y0,Y1=1979,2023
DATES=[dt.date(2024,1,10),dt.date(2024,3,20),dt.date(2024,5,31),dt.date(2024,7,20),
       dt.date(2024,9,10),dt.date(2024,11,15),dt.date(2025,1,15),dt.date(2025,3,25)]
def betacf(a,b,x):
    F=1e-300; qab=a+b;qap=a+1;qam=a-1;c=1.0;d=1-qab*x/qap
    if abs(d)<F:d=F
    d=1/d;h=d
    for m in range(1,300):
        m2=2*m;aa=m*(b-m)*x/((qam+m2)*(a+m2));d=1+aa*d
        if abs(d)<F:d=F
        c=1+aa/c
        if abs(c)<F:c=F
        d=1/d;h*=d*c;aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2));d=1+aa*d
        if abs(d)<F:d=F
        c=1+aa/c
        if abs(c)<F:c=F
        d=1/d;e=d*c;h*=e
        if abs(e-1)<3e-16:break
    return h
def betai(a,b,x):
    if x<=0:return 0.0
    if x>=1:return 1.0
    lb=math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b);bt=math.exp(lb+a*math.log(x)+b*math.log(1-x))
    return bt*betacf(a,b,x)/a if x<(a+1)/(a+b+2) else 1-bt*betacf(b,a,1-x)/b
def ndtri(p):
    a=[-3.969683028665376e1,2.209460984245205e2,-2.759285104469687e2,1.383577518672690e2,-3.066479806614716e1,2.506628277459239e0]
    b=[-5.447609879822406e1,1.615858368580409e2,-1.556989798598866e2,6.680131188771972e1,-1.328068155288572e1]
    c=[-7.784894002430293e-3,-3.223964580411365e-1,-2.400758277161838e0,-2.549732539343734e0,4.374664141464968e0,2.938163982698783e0]
    d=[7.784695709041462e-3,3.224671290700398e-1,2.445134137142996e0,3.754408661907416e0];pl=0.02425
    if p<pl:q=math.sqrt(-2*math.log(p));return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p<=1-pl:q=p-0.5;r=q*q;return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    q=math.sqrt(-2*math.log(1-p));return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
def smi(clim,x):
    clim=np.clip(np.asarray(clim,float),1e-6,1-1e-6)
    if len(np.unique(clim))<3:return np.nan
    m=clim.mean();v=clim.var(ddof=1)
    if v<=0:return np.nan
    t=max(m*(1-m)/v-1,2);a,b=m*t,(1-m)*t
    cdf=min(max(betai(a,b,float(np.clip(x,1e-6,1-1e-6))),1e-12),1-1e-12)
    return float(np.clip(ndtri(cdf),-3.09,3.09))
with rasterio.open(f"{HIST}/normalized-data-{DATES[2].isoformat()}.tif") as s:
    arr=s.read(1);H,W=arr.shape;tr=s.transform
coords=[(tr*(c+0.5,r+0.5)) for r in range(0,H,45) for c in range(0,W,45) if np.isfinite(arr[r,c])];NP=len(coords)
def samp(p):
    if not os.path.exists(p):return None
    with rasterio.open(p) as s:return np.array(list(s.sample(coords)),dtype=np.float32)
mods=[]
for k in range(1,11):
    m=model_config.TemporalUNet(HP.num_classes,HP.input_size,HP.max_channels,HP.dropout)
    m.load_state_dict(torch.load(f"{ROOT}/weights/{DEPTH}/fold_{k}/model.pt",map_location="cpu"));m.eval();mods.append(m)
def b165(cube):
    cube=np.clip(cube,0,1)
    with torch.no_grad():return np.median(np.stack([mm(torch.from_numpy(cube))[:,164,0].numpy() for mm in mods]),axis=0)
PR=[];EP=[];EC=[]            # day-T precip, persist err, clim err  (per pixel, pooled)
for T in DATES:
    real=[samp(f"{HIST}/normalized-data-{(T+dt.timedelta(days=i)).isoformat()}.tif") for i in range(-164,1)]
    fin=samp(f"{HMED}/vwc_{T.isoformat()}.tif"); md=T.strftime("%m-%d");yr=int(T.strftime("%Y"))
    if any(v is None for v in real) or fin is None: continue
    base=np.stack(real,axis=1); prT=base[:,164,PR_IDX].copy()
    cube_p=np.concatenate([base,np.repeat(base[:,-1:,:],15,axis=1)],axis=1)
    fc=[]
    for j in range(1,16):
        fd=T+dt.timedelta(days=j);v=samp(f"{CLIM}/clim-future-{fd.strftime('%m-%d')}.tif")
        v=v.copy();v[:,YEAR_IDX]=min((int(fd.strftime('%Y'))-Y0)/(Y1-Y0),1.0);fc.append(v)
    cube_c=np.concatenate([base,np.stack(fc,axis=1)],axis=1)
    np_=b165(cube_p);nc=b165(cube_c)
    C=np.stack([c for c in (samp(f"{HMED}/vwc_{Y}-{md}.tif") for Y in range(yr-29,yr+1)) if c is not None],axis=1)
    for i in range(NP):
        st=smi(C[i],fin[i])
        if not np.isfinite(st):continue
        sp=smi(C[i],np_[i]);scl=smi(C[i],nc[i])
        if np.isfinite(sp) and np.isfinite(scl): PR.append(prT[i]);EP.append(sp-st);EC.append(scl-st)
PR=np.array(PR);EP=np.array(EP);EC=np.array(EC)
q=np.quantile(PR,[0,.5,.75,.9,1.0])
print(f"DEPTH={DEPTH}  pooled pixel-days={len(PR)}   (error = nowcast SMI - finalized SMI)")
print(f"{'pr(T) band bin':<22}{'n':>6}{'persist bias':>14}{'persist RMSE':>14}{'clim bias':>12}{'clim RMSE':>11}")
bins=[("all",PR>=q[0]),("driest 50%",PR<=q[1]),("wet 50-75%",(PR>q[1])&(PR<=q[2])),
      ("wet 75-90%",(PR>q[2])&(PR<=q[3])),("WETTEST 10%",PR>q[3])]
for name,msk in bins:
    if msk.sum()<5: continue
    print(f"{name:<22}{msk.sum():>6}{EP[msk].mean():>+14.3f}{np.sqrt(np.mean(EP[msk]**2)):>14.3f}{EC[msk].mean():>+12.3f}{np.sqrt(np.mean(EC[msk]**2)):>11.3f}")
print("\nIf persist bias/RMSE balloon (esp. + bias) in the WETTEST bin while clim stays flat -> the wet-day worry is real.")
