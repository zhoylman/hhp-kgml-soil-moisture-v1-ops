#!/usr/bin/env python
# Hindcast (#1) + fill comparison (#2): how close is the lead-15 NOWCAST to the
# value a day actually FINALIZES to, at the SMI level, across CONUS — and is a
# CLIMATOLOGY future-fill better or worse than a PERSISTENCE fill?
# For each past finalized date T and ~200 CONUS pixels:
#   nowcast_VWC(T, fill) = band 165 of [T-164..T real | T+1..T+15 <fill>], clamped, fold-median
#   finalized_VWC(T)     = recorded center-60 finalized value (the truth)
#   SMI vs a common 30-yr center-60 climatology (Beta MoM, +/-3.09 cap)
#   error = SMI_nowcast - SMI_true   (for fill in {climatology, persistence})
import os, sys, math, datetime as dt, numpy as np, torch, rasterio
sys.path.insert(0, "py"); import model_config, define_hyperparams as HP
ROOT = os.environ["HHP_OPS_DATA_ROOT"]
HIST = "/data/ssd4/soil-moisture-ml-inference/inference-rasters/historical-forcing-data-normalized"
CLIM = os.environ.get("CLIM_FUTURE_DIR", "/data/ssd3/hhp-kgml-soil-moisture-ops-outputs/clim-future-forcing")
DEPTH = os.environ.get("DEPTH", "middle")
HMED = f"{ROOT}/inference-history/{DEPTH}/median"
YEAR_IDX = 9; Y0, Y1 = 1979, 2023
DATES = [dt.date(y,m,15) for y in range(2021,2026) for m in (1,3,5,7,9,11)]   # 30 dates, 2021-2025, all seasons
DEV   = os.environ.get("HINDCAST_DEVICE", "cpu")
ST    = int(os.environ.get("HINDCAST_STRIDE", "45"))

def betacf(a,b,x):
    F=1e-300; qab=a+b; qap=a+1; qam=a-1; c=1.0; d=1.0-qab*x/qap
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
def smi(clim, x):
    clim=np.clip(np.asarray(clim,float),1e-6,1-1e-6)
    if len(np.unique(clim))<3: return np.nan
    m=clim.mean(); v=clim.var(ddof=1)
    if v<=0: return np.nan
    t=max(m*(1-m)/v-1,2); a,b=m*t,(1-m)*t
    cdf=min(max(betai(a,b,float(np.clip(x,1e-6,1-1e-6))),1e-12),1-1e-12)
    return float(np.clip(ndtri(cdf),-3.09,3.09))
# USDM (+ pluvial) classes via percentile breaks -> SMI(z) thresholds
# D4 D3 D2 D1 D0 | Normal | W0 W1 W2 W3 W4  (11 classes; 0=D4 driest .. 10=W4 wettest)
BREAKS_Z=np.array([ndtri(p) for p in (0.02,0.05,0.10,0.20,0.30,0.70,0.80,0.90,0.95,0.98)])
def klass(z): return np.searchsorted(BREAKS_Z, z)                 # 0..10
def bucket(z): return np.where(z<BREAKS_Z[4],0,np.where(z>BREAKS_Z[5],2,1))  # drought/normal/wet

with rasterio.open(f"{HIST}/normalized-data-{DATES[0].isoformat()}.tif") as s:
    arr=s.read(1); H,W=arr.shape; tr=s.transform
coords=[(tr*(c+0.5,r+0.5)) for r in range(0,H,ST) for c in range(0,W,ST) if np.isfinite(arr[r,c])]
NP=len(coords)
def samp(path):
    if not os.path.exists(path): return None
    with rasterio.open(path) as s: return np.array(list(s.sample(coords)),dtype=np.float32)
mods=[]
for k in range(1,11):
    m=model_config.TemporalUNet(HP.num_classes,HP.input_size,HP.max_channels,HP.dropout)
    m.load_state_dict(torch.load(f"{ROOT}/weights/{DEPTH}/fold_{k}/model.pt",map_location="cpu")); m.eval(); m.to(DEV); mods.append(m)
def band165(cube):
    cube=np.clip(cube,0,1)
    with torch.no_grad():
        return np.median(np.stack([mm(torch.from_numpy(cube).to(DEV))[:,164,0].cpu().numpy() for mm in mods]),axis=0)

res={"clim":{"n":[],"t":[]}, "persist":{"n":[],"t":[]}}
print(f"DEPTH={DEPTH}  pixels={NP}")
for T in DATES:
    md=T.strftime("%m-%d"); yr=int(T.strftime("%Y"))
    real=[samp(f"{HIST}/normalized-data-{(T+dt.timedelta(days=i)).isoformat()}.tif") for i in range(-164,1)]
    fin=samp(f"{HMED}/vwc_{T.isoformat()}.tif")
    if any(v is None for v in real) or fin is None: print(f"skip {T}"); continue
    base=np.stack(real,axis=1)                       # [NP,165,61]
    vT=base[:,164,:]                                 # day-T forcing (for persistence)
    # climatology fill
    fut_c=[]
    for j in range(1,16):
        fd=T+dt.timedelta(days=j); v=samp(f"{CLIM}/clim-future-{fd.strftime('%m-%d')}.tif")
        if v is None: break
        v=v.copy(); v[:,YEAR_IDX]=min((int(fd.strftime('%Y'))-Y0)/(Y1-Y0),1.0); fut_c.append(v)
    cube_c=np.concatenate([base, np.stack(fut_c,axis=1)],axis=1)
    cube_p=np.concatenate([base, np.repeat(vT[:,None,:],15,axis=1)],axis=1)   # persistence
    nc_c=band165(cube_c); nc_p=band165(cube_p)
    clim_layers=[samp(f"{HMED}/vwc_{Y}-{md}.tif") for Y in range(yr-29,yr+1)]
    C=np.stack([c for c in clim_layers if c is not None],axis=1)
    for fill,nc in (("clim",nc_c),("persist",nc_p)):
        sn=np.array([smi(C[i],nc[i]) for i in range(NP)]); st=np.array([smi(C[i],fin[i]) for i in range(NP)])
        ok=np.isfinite(sn)&np.isfinite(st); res[fill]["n"].append(sn[ok]); res[fill]["t"].append(st[ok])
    e_c=res["clim"]["n"][-1]-res["clim"]["t"][-1]; e_p=res["persist"]["n"][-1]-res["persist"]["t"][-1]
    print(f"{T}: clim RMSE={np.sqrt(np.mean(e_c**2)):.3f} bias={e_c.mean():+.3f} | persist RMSE={np.sqrt(np.mean(e_p**2)):.3f} bias={e_p.mean():+.3f}")

print(f"\n=== OVERALL ({DEPTH}, {sum(len(x) for x in res['clim']['n'])} pixel-days): nowcast SMI vs finalized SMI ===")
for fill in ("clim","persist"):
    sn=np.concatenate(res[fill]["n"]); st=np.concatenate(res[fill]["t"]); e=sn-st
    cn=klass(sn); ct=klass(st); dc=cn-ct; bn=bucket(sn); bt=bucket(st)
    print(f"  [{fill:7s}] bias={e.mean():+.3f}  RMSE={np.sqrt(np.mean(e**2)):.3f}  corr={np.corrcoef(sn,st)[0,1]:.3f}")
    print(f"            USDM class: exact={100*np.mean(dc==0):.0f}%  within-1={100*np.mean(np.abs(dc)<=1):.0f}%  "
          f"mean|Dcat|={np.mean(np.abs(dc)):.2f}  | drought/normal/wet bucket agree={100*np.mean(bn==bt):.0f}%  "
          f"(misclass to WETTER:{100*np.mean(dc>0):.0f}% / DRIER:{100*np.mean(dc<0):.0f}%)")
print("  (USDM class agreement = the operational accuracy; bucket = coarse drought-vs-wet call)")
