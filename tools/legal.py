"""How to avoid clipping: share of pixels outside legal RGB, and what each way to avoid it costs in accuracy and speed.
legal.py [case ...]       real frames and the same frames with 1.8x saturation, 4:2:0 left and 4:2:2, 10 bit; truth as in e2e.py
legal.py speed            ms per UHD 4:2:0 frame, 1 thread
legal.py sweep [case ...] weights of the penalty"""
import sys; from lab import *
K={'709':(.2126,.0722),'2020':(.2627,.0593)}; W,H=1920,1080
PL=LSQ|WARP|64|128                                  # fitted, shared axes, nodes clipped to legal RGB
def rgb(y,u,v,m): r,b=K[m]; R=y+2*(1-r)*v; B=y+2*(1-b)*u; return np.stack([R,(y-r*R-b*B)/(1-r-b),B])
def yuv(c,m): r,b=K[m]; y=r*c[0]+(1-r-b)*c[1]+b*c[2]; return np.stack([y,(c[2]-y)/(2*(1-b)),(c[0]-y)/(2*(1-r))])
def over(y,u,v,m): c=rgb(y,u,v,m); return np.maximum(-c,c-1).max(0)
def down(c,s):
    p=np.pad(c,1,'edge'); v=p[1:-1] if s==2 else .5*(p[1:-1:2]+p[2::2]); return .25*(v[:,0:-2:2]+v[:,2::2])+.5*v[:,1:-1:2]
def up(c,s):                                        # bilinear, as a player would do it
    if s==0: p=np.pad(c,((1,1),(0,0)),'edge'); o=np.empty((H,c.shape[1]),np.float32); o[0::2]=.75*c+.25*p[:-2]; o[1::2]=.75*c+.25*p[2:]; c=o
    n=np.concatenate([c[:,1:],c[:,-1:]],1); o=np.empty((H,W),np.float32); o[:,0::2]=c; o[:,1::2]=.5*(c+n); return o
def split(b,s):
    f=b.astype(np.float32); n=W*H; q=(f.size-n)//2; cs=(H>>(s==0),W//2); return (f[:n].reshape(H,W)-64)/876,(f[n:n+q].reshape(cs)-512)/896,(f[n+q:].reshape(cs)-512)/896
def methods(n,mi,mo,sweep):                         # name -> handle, is rgb, limiter
    h=lut(n,mi,mo); d=fit_legal(h)
    if sweep: return h,{'YuvLut':(d,0,0),**{'penalty %g x%d'%(w,i):(fit_legal(h,weight=w,iters=i),0,0) for w,i in ((10,6),(100,2),(100,6),(300,6),(1000,6))}}
    p=fit_legal(h,weight=100.,iters=2); x=exact(h,fit_legal(h))[0]
    return h,{'RGB':(h,1,0),'YuvLut':(d,0,0),'YuvLut exact':(x,0,0),'exact + strict':(x,0,3),'1a limit chroma':(d,0,1),'1b limit strict':(d,0,2),'1c strict, RGB clip':(d,0,3),'2a plain 65':(fit_legal(h,65,65,0),0,0),'2b legal fit 17x49':(fit_legal(h,17,49,PL),0,0),
     '2c legal fit 65':(fit_legal(h,65,65,PL),0,0),'2c + strict':(fit_legal(h,65,65,PL),0,2),'3 penalty':(p,0,0),'3 + strict':(p,0,2),'RGB + strict':(h,1,2)}
def run(c,sweep):
    n,pre,mi,mo,_=CASES[c]; h,M=methods(n,mi,mo,sweep); R={}; rng=np.random.default_rng(1)
    q=yuv(rng.random((3,1000000)),mi); f=np.clip(np.rint(np.stack([(q[0]*219+16)*32,(q[1]*224+128)*32,(q[2]*224+128)*32])),0,8191).astype(np.uint16); F={k:over(*ev(m,r,f),mo) for k,(m,r,l) in M.items() if not l}
    for _,a in frames444(pre):
        x=norm(a.reshape(3,-1).astype(np.float32),16)
        for kind in ('real','saturated'):
            if kind=='saturated': x=np.stack([x[0],x[1]*1.8,x[2]*1.8]); x=yuv(np.clip(rgb(*x,mi),0,1),mi)
            t=ref(h,x.astype(np.float32)); P=[x[i].reshape(H,W) for i in range(3)]
            for s in (0,2):
                b=np.concatenate([np.clip(np.rint(z),0,1023).astype(np.uint16).ravel() for z in (P[0]*876+64,down(P[1],s)*896+512,down(P[2],s)*896+512)]); T=[down(t[i].reshape(H,W),s) for i in (1,2)]
                for k,(m,r,l) in M.items():
                    o=np.empty_like(b); D.lab_420_limit(m,r,s,r,ptr(b),ptr(o),W,H,10,10,0,1,l); y,u,v=split(o,s)
                    e=over(y,up(u,s),up(v,s),mo); es=over(down(y,s),u,v,mo)
                    R.setdefault((kind,s,k),[]).append([100*(e>.01).mean(),100*(e>.05).mean(),100*e.max(),100*(es>.01).mean(),((y.ravel()-t[0])**2).mean()*876**2,(((u-T[0])**2).mean()+((v-T[1])**2).mean())/2*896**2])
    out='== %s\n%-20s %-28s | then per source and format: pixels >1%% / >5%% outside, max; at chroma position >1%%; PSNR Y / C\n'%(c,'','4:4:4 random: >1%, max')
    for k in M:
        out+='%-20s %s\n'%(k,'%.3f%% %.1f%%'%(100*(F[k]>.01).mean(),100*F[k].max()) if k in F else '-')
        for kind in ('real','saturated'):
            for s in (0,2): z=np.array(R[(kind,s,k)]); v=z.mean(0); out+='     %-9s %s  %.4f%% / %.4f%%  max %5.1f%%  at chroma %.4f%%   %.2f / %.2f dB\n'%(kind,('4:2:0','','4:2:2')[s],v[0],v[1],z[:,2].max(),v[3],*(10*np.log10(1023**2/v[4:])))
    print(out,flush=True)
if __name__=='__main__':
    a=sys.argv[1:]
    if a[:1]==['speed']:
        f=sorted(f for f in glob.glob(os.path.join(ROOT,'work','frames','hlg_*.yuv')) if os.path.getsize(f)==3840*2160*3)[0]; b=np.fromfile(f,np.uint16); o=np.empty_like(b)
        _,M=methods('HLG_BT2020_to_Linear_BT709','2020','709',False); best={k:9. for k in M}
        for _ in range(6):                          # interleaved, so that a slow moment hits all of them
            for k,(m,r,l) in M.items(): best[k]=min(best[k],D.lab_420_limit(m,r,0,0 if not r else 1,ptr(b),ptr(o),3840,2160,10,10,1,2,l))
        for k,(m,r,l) in M.items(): print('%-20s %6.2f ms %6.1f fps%s'%(k,best[k]*1e3,1/best[k],'' if r else '   load %.2f s, integer path %s'%(D.lab_fit_seconds(m),bool(D.lab_fast_ok(m)))))
    else:
        sw=a[:1]==['sweep']; a=a[1:] if sw else a
        for c in a or CASES: run(c,sw)
