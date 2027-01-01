"""Extreme values: how every way to avoid clipping (tools/legal.py) reacts to them. 10 bit, 4:2:0 left, 1920x1080, integer path.
extreme.py [case ...]   writes work/extreme/<case>.json
  flat    flat patches: the surface of legal RGB, its inside, and YUV codes that are no legal RGB; grey from code 4 to 1019
  sat     colours from grey to 150 % saturation, 24 hues x 5 levels
  edges   9 colours against each other: edges, 1 and 2 pixel lines at both chroma phases, 1 pixel chequers; also with other chroma upscalers
  r103    share of the picture outside the ranges of EBU R 103 v3.0, before and after its measuring filter (ranges, filter and tolerance as in
          uconvert_studies/Scaling/Down/tools/r103.py); scenes: real, saturation x 1.8, ScalerChart (work/extreme/chart.raw), edges, colour noise
  seen    in every scene: PSNR of the R'G'B' picture after a screen has clipped it to 0..100 %, against the LUT at 4:4:4
  depth   output at 8, 10 and 16 bit
Excursion = how far R, G or B lies outside 0..100 %, in % of the range."""
import sys,json; A=sys.argv[1:]; sys.argv=sys.argv[:1]; from legal import *
OUT=os.path.join(ROOT,'work','extreme')
NAMES={'RGB':'rgb','YuvLut':'yuv','YuvLut exact':'ex','exact + strict':'exlim','1a limit chroma':'lim1','1b limit strict':'lim2','1c strict, RGB clip':'lim3','2a plain 65':'plain','2c legal fit 65':'fit','3 penalty':'pen','RGB + strict':'rgblim'}
COL={'black':(0,0,0),'white':(1,1,1),'grey':(.5,.5,.5),'red':(1,0,0),'green':(0,1,0),'blue':(0,0,1),'cyan':(0,1,1),'magenta':(1,0,1),'yellow':(1,1,0)}
def pack(y,u,v): return np.concatenate([np.clip(np.rint(z),0,1023).astype(np.uint16).ravel() for z in (y*876+64,down(u,0)*896+512,down(v,0)*896+512)])
def apply(M,b,bo=10):
    m,r,l=M; o=np.empty(b.size,np.uint8 if bo==8 else np.uint16); D.lab_420_limit(m,r,0,r,ptr(b),ptr(o),W,H,10,bo,0,1,l); return o
def planes(o,bo=10):
    f=o.astype(np.float32)/2.**(bo-8); n=W*H; q=n//4; cs=(H//2,W//2); return (f[:n].reshape(H,W)-16)/219,(f[n:n+q].reshape(cs)-128)/224,(f[n+q:].reshape(cs)-128)/224
def kern(k,x):
    x=np.abs(x)
    if k=='nearest': return ((x<.5)|(x==.5)).astype(float)
    if k=='bilinear': return np.maximum(0,1-x)
    if k=='bicubic': return np.where(x<1,1.5*x**3-2.5*x**2+1,np.where(x<2,-.5*x**3+2.5*x**2-4*x+2,0))
    return np.where(x<3,np.sinc(x)*np.sinc(x/3),0)
def up1(c,k,ax):                                     # left siting: across the chroma lies on even pixels, down between two lines
    n=c.shape[ax]; p=np.pad(c,[(3,3) if i==ax else (0,0) for i in (0,1)],'edge'); sh=list(c.shape); sh[ax]*=2; o=np.empty(sh,np.float32)
    for ph,f in enumerate((0.,.5) if ax else (-.25,.25)):
        t=np.arange(-3,4); w=kern(k,t-f)
        if k=='nearest': w=(t==0).astype(float)
        w=w/w.sum(); z=sum(w[i]*np.take(p,np.arange(i,i+n),ax) for i in range(7) if w[i]); o[(slice(None),slice(ph,None,2)) if ax else (slice(ph,None,2),slice(None))]=z
    return o
def upk(c,k): return up1(up1(c,k,0),k,1)
def torgb(o,mo,k='bilinear',bo=10): y,u,v=planes(o,bo); return rgb(y,upk(u,k),upk(v,k),mo)
exc=lambda c:np.maximum(-c,c-1).max(0)
R1=lambda x,n=3:round(float(x),n)
# ---- R 103
PREF=(-11/219,230/219); TOT=(-15/219,238/219); TOL=.5/219; HF=np.array([1,2,3,4,3,2,1])/16; VF=np.array([1,2,1])/4
def filt(a,k,ax):
    r=len(k)//2; p=np.pad(a,[(r,r) if i==ax else (0,0) for i in range(a.ndim)],'edge'); n=a.shape[ax]; return sum(c*np.take(p,np.arange(i,i+n),ax) for i,c in enumerate(k.astype(np.float32)))
def shares(c):
    lo,hi=c.min(0),c.max(0); s=lambda a,b:R1(100*((lo<a)|(hi>b)).mean(),4); return dict(nom=s(-TOL,1+TOL),pref=s(*PREF),tot=s(*TOT),lo=R1(100*lo.min(),1),hi=R1(100*hi.max(),1))
def r103(c): return dict(raw=shares(c),filt=shares(filt(filt(c,HF,2),VF,1)))
# ---- pictures, all as R'G'B' of the source signal
T=32; GEO=['edge |, chroma on it','edge |, chroma beside it','edge -, chroma on it','edge -, chroma beside it','1 px line | on chroma','1 px line | beside','1 px line - a','1 px line - b','2 px line |','2 px line -','1 px chequer']
PAIRS=[(a,b) for a in COL for b in COL if a!=b]
def tiles():
    x=np.zeros((3,H,W),np.float32); Y,X=np.mgrid[0:T,0:T]
    MK=[X>=16,X>=17,Y>=16,Y>=17,X==16,X==17,Y==16,Y==17,(X==17)|(X==18),(Y==17)|(Y==18),(X+Y)%2==0]; pos=[]
    for g,m in enumerate(MK):
        for p,(a,b) in enumerate(PAIRS):
            i=g*len(PAIRS)+p; r,c=divmod(i,W//T); pos.append((g,p,r*T,c*T)); x[:,r*T:r*T+T,c*T:c*T+T]=np.where(m,np.array(COL[b])[:,None,None],np.array(COL[a])[:,None,None])
    return x,pos
def noise(px,seed=3):
    r=np.random.default_rng(seed); c=r.integers(0,2,(3,H//px+1,W//px+1)).astype(np.float32); return np.repeat(np.repeat(c,px,1),px,2)[:,:H,:W]
def truth(h,c,mi): x=yuv(c,mi).astype(np.float32); return x,ref(h,x.reshape(3,-1)).reshape(3,H,W)
def patches(f):                                     # N x 3 input codes (10 bit) -> 8x8 patches
    n=(H//8)*(W//8); g=np.resize(f,(n,3)).reshape(H//8,W//8,3); q=np.zeros((H//8+1,W//8,3)); q[:-1]=g; q[-1]=g[-1]; r=lambda k:np.repeat(np.repeat(q[:,:,k],8 if k==0 else 4,0),8 if k==0 else 4,1)[:H if k==0 else H//2]
    return np.concatenate([r(k).astype(np.uint16).ravel() for k in range(3)])
def centre(o): y,u,v=planes(o); n=H//8; return np.stack([y[4::8,4::8][:n].ravel(),u[2::4,2::4][:n].ravel(),v[2::4,2::4][:n].ravel()])
code=lambda x:np.clip(np.rint(np.stack([x[0]*876+64,x[1]*896+512,x[2]*896+512],-1)),0,1023)
def run(c):
    n,pre,mi,mo,_=CASES[c]; h,M0=methods(n,mi,mo,False); M={NAMES[k]:v for k,v in M0.items() if k in NAMES}; r=np.random.default_rng(7); J={'case':c,'mi':mi,'mo':mo}; N=(H//8)*(W//8)
    # flat
    s=r.random((3,N)); f=r.integers(0,3,N); s[f,np.arange(N)]=r.integers(0,2,N); inside=.02+.96*r.random((3,N))
    any_=np.stack([r.integers(4,1020,6*N) for _ in range(3)],-1); oi=100*over(*norm(any_.T.astype(np.float32),10),mi)
    sets={'inside':code(yuv(inside,mi)),'surface':code(yuv(s,mi))}; 
    for a,b in ((0,5),(5,15),(15,40),(40,999)): z=any_[(oi>a+(.3 if a==0 else 0))&(oi<=b)]; sets['input %d-%d'%(a,b) if b<999 else 'input >%d'%a]=z[:N]
    J['flat']={}
    for k,z in sets.items():
        z=np.resize(z,(N,3)); b=patches(z); t=ref(h,norm(z.T.astype(np.float32),10)); tr=rgb(*t,mo); J['flat'][k]={}
        for q,m in M.items(): x=rgb(*centre(apply(m,b)),mo); e=100*exc(x); d=100*np.abs(x-tr).max(0); J['flat'][k][q]=dict(share=R1(100*(e>1).mean()),p999=R1(np.quantile(e,.999),2),max=R1(e.max(),2),dmean=R1(d.mean()),d999=R1(np.quantile(d,.999),2),dmax=R1(d.max(),2))
    g=np.stack([np.arange(4,1020),np.full(1016,512),np.full(1016,512)],-1); b=patches(g); t=ref(h,norm(g.T.astype(np.float32),10)); J['grey']={'ref':[R1(x*876+64,2) for x in t[0]]}
    for q,m in M.items(): x=centre(apply(m,b))[:,:1016]; dy=(x[0]-t[0])*876; dc=np.abs((x[1:]-t[1:])*896).max(0); J['grey'][q]=dict(err=[R1(v,2) for v in dy],ymax=R1(np.abs(dy).max(),2),ymean=R1(np.abs(dy).mean()),cmax=R1(dc.max(),2))
    # saturation
    SAT=np.arange(0,151,5)/100; hue=np.arange(24)/24*6; pure=np.stack([np.clip(np.abs((hue+o)%6-3)-1,0,1) for o in (0,4,2)],-1)
    z=np.array([[lv*(1+sa*(p-1)) for p in pure for lv in (.1,.3,.5,.75,1.)] for sa in SAT]); k=z.shape[1]; b=patches(code(yuv(z.reshape(-1,3).T,mi))); J['sat']={'x':[int(v*100+.5) for v in SAT]}
    for q,m in M.items(): e=100*exc(rgb(*centre(apply(m,b)),mo))[:len(SAT)*k].reshape(len(SAT),k); J['sat'][q]=[R1(max(0,v),2) for v in e.max(1)]
    # edges
    x,pos=tiles(); inp,t=truth(h,x,mi); b=pack(*inp); J['edges']={'colours':list(COL),'geo':GEO}; J['scenes']={}
    tb=pack(*[t[0],t[1],t[2]]); M2=dict(M); J['edges']['ideal']=None
    def edge(o,full=True):
        d={}
        for kn in ('bilinear','nearest','bicubic','lanczos') if full else ('bilinear',):
            e=100*exc(torgb(o,mo,kn)); w=np.array([e[y+6:y+26,z+6:z+26].max() for _,_,y,z in pos]).reshape(len(GEO),-1); d[kn]=dict(max=R1(w.max(),1),mean=R1(w.mean(),2),geo=[R1(v,1) for v in w.max(1)])
            if kn=='bilinear':
                mat=w.max(0); d['pair']=[R1(v,1) for v in mat]; dy=np.abs(planes(o)[0]-t[0])*100
                ly=np.array([dy[y+6:y+26,z+6:z+26].max() for _,_,y,z in pos]).reshape(len(GEO),-1); d['dy']=dict(max=R1(ly.max(),1),mean=R1(dy.mean(),3),pair=[R1(v,1) for v in ly[:4].max(0)],geo=[R1(v,1) for v in ly.max(1)])
        return d
    J['edges']['ideal']=edge(tb)                    # the LUT at 4:4:4, subsampled once: what no LUT can beat
    O={q:apply(m,b) for q,m in M.items()}
    for q in M: J['edges'][q]=edge(O[q])
    # R 103
    S_={'edges':[x]}; S_['noise 2 px']=[noise(2)]; S_['noise 8 px']=[noise(8)]
    p=os.path.join(OUT,'chart.raw')
    if os.path.exists(p): a=np.fromfile(p,np.uint16).reshape(3,H,W).astype(np.float32); S_['EBU chart']=[rgb((a[0]/256-16)/219,(a[1]/256-128)/224,(a[2]/256-128)/224,'709')]
    real=[norm(a.astype(np.float32).reshape(3,-1),16).reshape(3,H,W) for _,a in frames444(pre)]; S_['real']=[rgb(*a,mi) for a in real]
    S_['real x1.8']=[np.clip(rgb(a[0],1.8*a[1],1.8*a[2],mi),0,1) for a in real]
    for k,l in S_.items():
        acc={}; see={}
        for a in l:
            inp,t=truth(h,a,mi); b=pack(*inp); acc.setdefault('source',[]).append(r103(torgb(b,mi))); acc.setdefault('ideal',[]).append(r103(torgb(pack(*t),mo)))
            tc=np.clip(rgb(*t,mo),0,1); sq=lambda c:float(((np.clip(c,0,1)-tc)**2).mean()); see.setdefault('ideal',[]).append(sq(torgb(pack(*t),mo)))
            for q,m in M.items(): pic=torgb(apply(m,b),mo); acc.setdefault(q,[]).append(r103(pic)); see.setdefault(q,[]).append(sq(pic))
        J['scenes'][k]={q:{f:{z:R1((min if z=='lo' else max if z=='hi' else np.mean)([i[f][z] for i in v]),4) for z in ('nom','pref','tot','lo','hi')} for f in ('raw','filt')} for q,v in acc.items()}
        for q,v in see.items(): J['scenes'][k][q]['seen']=R1(-10*np.log10(np.mean(v)),2)
    # depth
    b=pack(*truth(h,noise(2),mi)[0]); J['depth']={q:{bo:R1(100*exc(torgb(apply(M[q],b,bo),mo,bo=bo)).max(),3) for bo in (8,10,16)} for q in ('yuv','lim2','lim3','rgblim')}
    json.dump(J,open(os.path.join(OUT,c+'.json'),'w')); print('done',c,flush=True)
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    for c in A or CASES: run(c)
