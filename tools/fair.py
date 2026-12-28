"""Does the chroma lead survive better RGB resampling? top-left 4:2:0, two truth subsampling filters, three RGB chroma upsamplers.
The RGB path always gets the truth's own downsampler, i.e. its best case."""
import sys; from lab import *
DN={'121':[.25,.5,.25],'halfband7':[-1/32,0,9/32,.5,9/32,0,-1/32]}
UP={'bilinear':[.5,.5],'bicubic(CR)':[-1/16,9/16,9/16,-1/16],'lanczos3':[.0117,-.0977,.5859,.5859,-.0977,.0117]}
def f1(a,k,ax):
    r=len(k)//2; p=np.pad(a,[(r,r) if i==ax else (0,0) for i in (0,1)],'edge'); n=a.shape[ax]
    return sum(w*np.take(p,range(i,i+n,1),ax)[(slice(None,None,2),slice(None)) if ax==0 else (slice(None),slice(None,None,2))] for i,w in enumerate(k) if w)
def down(a,k): return f1(f1(a,k,0),k,1)
def up1(a,k,ax):
    r=len(k)//2; n=a.shape[ax]; p=np.pad(a,[(r-1,r) if i==ax else (0,0) for i in (0,1)],'edge')
    o=sum(w*np.take(p,range(i,i+n),ax) for i,w in enumerate(k)); s=np.stack([a,o],ax+1); sh=list(a.shape); sh[ax]*=2; return s.reshape(sh)
def up(a,k): return up1(up1(a,k,0),k,1)
W,H=1920,1080; psnr=lambda m:10*np.log10(1023**2/m)
for c in sys.argv[1:]:
    n,pre,mi,mo,_=CASES[c]; h=lut(n,mi,mo); m=fit(h,17,49,17,49); R={}
    for name,a in frames444(pre)[:3]:
        t=ref(h,norm(a.reshape(3,-1).astype(np.float32),16)); ty=t[0]*876+64; af=a.astype(np.float32)/64
        for dn,k in DN.items():
            q=[np.clip(np.rint(x),0,1023) for x in (af[0],down(af[1],k),down(af[2],k))]
            tr=[down(t[i].reshape(H,W)*896+512,k) for i in (1,2)]
            b=np.concatenate([x.astype(np.uint16).ravel() for x in q]); o=np.empty_like(b); D.lab_420(m,0,1,0,ptr(b),ptr(o),W,H,10,10,0,1)
            o=o.astype(np.float32); s=W*H; R.setdefault((dn,'new 17x49 int'),[]).append([((o[:s]-ty)**2).mean(),(((o[s:s+s//4]-tr[0].ravel())**2).mean()+((o[s+s//4:]-tr[1].ravel())**2).mean())/2])
            for un,u in UP.items():
                f=np.stack([q[0].ravel()*8,*(np.clip(np.rint(up(x,u)*8),0,8191).ravel() for x in q[1:])]).astype(np.uint16); r=ev(h,1,f)
                e=[((np.rint(r[0]*876+64)-ty)**2).mean(),np.mean([((np.rint(down(r[i].reshape(H,W)*896+512,k))-tr[i-1])**2).mean() for i in (1,2)])]
                R.setdefault((dn,'RGB '+un),[]).append(e)
    print(c); [print('   %-10s %-18s Y %.2f  C %.2f dB'%(*k,*psnr(np.mean(v,0)))) for k,v in R.items()]
