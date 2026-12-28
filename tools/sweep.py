"""Grid shape / warp / out-of-gamut weight sweep. Same metric as approx.py on a pixel subset; also splits in-gamut and out-of-gamut pixels."""
from lab import *
V={}
for g in [(33,33),(17,33),(9,33),(17,49),(17,65),(9,65)]: V['grid %dx%d'%g]=dict(nyL=g[0],ncL=g[1],nyC=g[0],ncC=g[1])
b=dict(nyL=17,ncL=33,nyC=17,ncC=33)
for a in (0,.4,.85,1.): V['17x33 adapt %.2f'%a]=dict(b,adapt=a)
for w,f in ((1.,5.),(1.,10.),(.1,20.)): V['17x33 oog %.1f/%d'%(w,f)]=dict(b,ow=w,of=f)
for fl in (31-1-2-4,31-2-4,31-2): V['17x33 flags %d'%fl]=dict(b,flags=fl)
R={k:[] for k in list(V)+['RGB33']}
KM={'709':(.2126,.0722),'2020':(.2627,.0593)}
for c,(n,pre,mi,mo,k) in CASES.items():
    f=np.concatenate([a.reshape(3,-1)[:,::13] for _,a in frames444(pre)],1)>>3
    h=lut(n,mi,mo); y=norm(f.astype(np.float32),13); r=ref(h,y)
    kr,kb=KM[mi]; rr=y[0]+2*(1-kr)*y[2]; bb=y[0]+2*(1-kb)*y[1]; gg=(y[0]-kr*rr-kb*bb)/(1-kr-kb)
    oog=np.maximum.reduce([rr-1,bb-1,gg-1,-rr,-gg,-bb])>.004
    for name in R:
        if name=='RGB33': o=ev(lut(n,mi,mo,33),1,f)
        else: m=fit(h,**V[name]); o=ev(m,0,f); D.lab_free_model(m)
        e=np.abs(o-r)*SC; c2=np.maximum(e[1],e[2]); i=~oog
        q=lambda z:np.partition(z,int(z.size*.999))[int(z.size*.999)] if z.size else 0
        R[name].append([e[0].mean(),c2.mean(),q(e[0]),q(c2),e[0][i].max(),c2[i].max(),c2[oog].max() if oog.any() else 0,c2[oog].mean() if oog.any() else 0])
    print(c,'out-of-gamut pixels: %.3f%%'%(100*oog.mean()))
print('%-20s'%'geo-mean over 8 LUTs','meanY meanC p99.9Y p99.9C maxY_in maxC_in maxC_oog meanC_oog')
for n,v in R.items(): print('%-20s'%n,' '.join('%7.3f'%x for x in np.exp(np.log(np.array(v)+.01).mean(0))-.01))
