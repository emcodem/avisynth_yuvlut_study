"""What exact=... costs and brings, per LUT and tolerance: marked cells, share of real pixels in them, colour error, ms per UHD frame (also 8 threads).
Also the error with bigger grids. Writes work/extreme/exact.json. Run it alone: it measures time."""
from extreme import *
def main():
    fs=sorted(f for f in glob.glob(os.path.join(ROOT,'work','frames','*.yuv')) if os.path.getsize(f)==3840*2160*3); J={}; N=(H//8)*(W//8)
    for c,(n,pre,mi,mo,_) in CASES.items():
        h=lut(n,mi,mo); r=np.random.default_rng(7); s=r.random((3,N)); f=r.integers(0,3,N); s[f,np.arange(N)]=r.integers(0,2,N); z=code(yuv(s,mi)); b=patches(z); tr=rgb(*ref(h,norm(z.T.astype(np.float32),10)),mo)
        fr=np.concatenate([a.reshape(3,-1)[:,::5] for _,a in frames444(pre)],1)>>3; bs=[np.fromfile(p,np.uint16) for p in fs if os.path.basename(p).startswith(pre)][:3]; J[c]={}
        for tol in (0,32,16,8,4,2):
            m=fit_legal(h); t,sh,ht=0,np.zeros(2),np.zeros(2)
            if tol: m,t,sh=exact(h,m,tol); ht=hits(m,fr)
            o=np.empty_like(b); D.lab_420(m,0,0,0,ptr(b),ptr(o),W,H,10,10,0,1); e=100*np.abs(rgb(*centre(o),mo)-tr).max(0); ms=[[],[]]
            for q in bs:
                o=np.empty_like(q)
                for k,th in enumerate((1,8)): ms[k].append(1e3*D.lab_420(m,0,0,0,ptr(q),ptr(o),3840,2160,10,10,th,5))
            J[c][tol]=dict(p999=R1(np.quantile(e,.999),2),max=R1(e.max(),2),cells=[R1(100*v,1) for v in sh],px=[R1(100*v,2) for v in ht],mark=R1(t,3),ms=[R1(v,1) for v in ms[0]],ms8=[R1(v,1) for v in ms[1]]); print(c,tol,J[c][tol],flush=True)
    # would bigger grids do? PQ to BT.709, tables in float, colours on the surface of legal RGB
    n,pre,mi,mo,_=CASES['PQ_to_709']; h=lut(n,mi,mo); K=300000; r=np.random.default_rng(7); s=r.random((3,K)); f=r.integers(0,3,K); s[f,np.arange(K)]=r.integers(0,2,K); q=yuv(s,mi); G=[]
    z=np.clip(np.rint(np.stack([(q[0]*219+16)*32,(q[1]*224+128)*32,(q[2]*224+128)*32])),0,8191).astype(np.uint16); tr=rgb(*ref(h,norm(z.astype(np.float32),13)),mo)
    for a,b in ((17,49),(33,49),(17,65),(33,65),(65,65),(65,129)): e=100*np.abs(rgb(*ev(fit(h,a,b,a,b),0,z),mo)-tr).max(0); G.append([a,b,R1(e.mean(),2),R1(np.quantile(e,.999),1),R1(e.max(),1)]); print(G[-1],flush=True)
    J['grids']=G; J['black']={p:R1(100*np.mean([(a[0]<=64*64).mean() for _,a in frames444(p)]),2) for p in {v[1] for v in CASES.values()}}; print(J['black'])
    json.dump(J,open(os.path.join(OUT,'exact.json'),'w'))
if __name__=='__main__': main()
