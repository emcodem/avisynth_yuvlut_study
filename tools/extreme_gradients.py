"""Does exact=... make visible steps in smooth gradients? Slow ramps between two colours, 16 bit in and out, 4:2:0, 1920 pixels long.
The error against the .cube is taken along the ramp; a step is its change within 2 chroma samples (4 pixels), in 10 bit codes. A cell border that is visible
would be such a step. Kinds: 'sky' = neighbouring colours (at most 15 % apart per channel), 'wide' = any two colours, 'saturated' = one channel stays at 0 or 100 %.
Writes work/extreme/gradients.json"""
from extreme import *
N=H//8                                              # ramps per picture, 8 rows each
def ramps(kind,seed):
    r=np.random.default_rng(seed); a=r.random((3,N)); b=r.random((3,N))
    if kind=='sky': b=np.clip(a+r.uniform(-.15,.15,(3,N)),0,1)
    if kind=='saturated': c=r.integers(0,3,N); v=r.integers(0,2,N); i=np.arange(N); a[c,i]=b[c,i]=v
    t=np.linspace(0,1,W); return (a[:,:,None]*(1-t)+b[:,:,None]*t).astype(np.float64)
def main(c):
    n,_,mi,mo,_=CASES[c]; h=lut(n,mi,mo); V={'off':fit_legal(h,bits=16)}; J={}
    for t in (32,16,8,4): V['exact=%d'%t]=exact(h,fit_legal(h,bits=16),t)[0]
    for kind in ('sky','wide','saturated'):
        R={k:[] for k in V}
        for seed in range(4):
            p=ramps(kind,seed); y=yuv(p,mi); u16=lambda z,s,o:np.clip(np.rint((z*s+o)*256),0,65535).astype(np.uint16); row=lambda q:np.repeat(q,8,0).ravel(); rc=lambda q:np.repeat(q[:,::2],4,0).ravel()
            b=np.concatenate([row(u16(y[0],219,16)),rc(u16(y[1],224,128)),rc(u16(y[2],224,128))]); tr=ref(h,np.stack([y[i].ravel() for i in range(3)]).astype(np.float32)).reshape(3,N,W)
            for k,m in V.items():
                o=np.empty_like(b); D.lab_420(m,0,0,0,ptr(b),ptr(o),W,H,16,16,0,1); f=o.astype(np.float64)/256; q=W*H; Y=f[:q].reshape(H,W)[4::8]; U=f[q:q+q//4].reshape(H//2,W//2)[2::4]; X=f[q+q//4:].reshape(H//2,W//2)[2::4]
                ey=(Y-16)/219*876-tr[0]*876; eu=(U-128)/224*896-tr[1][:,::2]*896; ev_=(X-128)/224*896-tr[2][:,::2]*896
                R[k].append((np.abs(ey[:,4:]-ey[:,:-4]),np.maximum(np.abs(eu[:,2:]-eu[:,:-2]),np.abs(ev_[:,2:]-ev_[:,:-2]))))
        J[kind]={k:dict(y=[R1(np.max([a.max() for a,_ in v]),1),R1(100*np.mean([(a.max(1)>2).mean() for a,_ in v]),1)],c=[R1(np.max([a.max() for _,a in v]),1),R1(100*np.mean([(a.max(1)>2).mean() for _,a in v]),1)]) for k,v in R.items()}
    return J
if __name__=='__main__':
    O={c:main(c) for c in A or CASES}
    if not A: json.dump(O,open(os.path.join(OUT,'gradients.json'),'w'))
    print('step within 4 pixels, 10 bit codes: luma max (ramps with a step > 2) | chroma max (ramps > 2)')
    for c,j in O.items():
        for kind,v in j.items(): print('%-18s %-9s '%(c,kind),'   '.join('%s %5.1f (%4.1f%%) | %5.1f (%4.1f%%)'%(k,*x['y'],*x['c']) for k,x in v.items()))
