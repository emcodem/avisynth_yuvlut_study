"""End to end on 4:2:0 (left, topleft) and 4:2:2, 10-bit. Truth = LUT on genuine 4:4:4, then subsampled. All methods get the same subsampled input."""
from lab import *
def down(c,s):      # [1 2 1]/4 horizontally; LEFT: 2-row mean, TOPLEFT: [1 2 1]/4 vertically
    p=np.pad(c,((1,1),(1,1)),'edge')
    v=p[1:-1] if s==2 else .5*(p[1:-1:2]+p[2::2]) if s==0 else .25*(p[0:-2:2]+p[2::2])+.5*p[1:-1:2]
    return .25*(v[:,0:-2:2]+v[:,2::2])+.5*v[:,1:-1:2]
W,H=1920,1080
def run(h,rgb,s,taps,buf):
    o=np.empty_like(buf); D.lab_420(h,rgb,s,taps,ptr(buf),ptr(o),W,H,10,10,0,1); n=W*H; q=(o.size-n)//2
    return o[:n].astype(np.float32),o[n:n+q].astype(np.float32),o[n+q:].astype(np.float32)
R={}
import sys
SS=(0,1,2)
if '422' in sys.argv: SS=(2,); sys.argv.remove('422')
CASES={k:v for k,v in CASES.items() if len(sys.argv)<2 or k in sys.argv[1:]}
for c,(n,pre,mi,mo,k) in CASES.items():
    h=lut(n,mi,mo); M={'RGB original LUT':(h,1,1),'RGB 33':(lut(n,mi,mo,33),1,1)}
    for g in ((17,49),):
        m=fit(h,g[0],g[1],g[0],g[1]); assert D.lab_fast_ok(m)
        M['new %dx%d int'%g]=(m,0,0)
        if g==(17,49): M['new %dx%d float'%g]=(m,0,1); M['31 %dx%d float'%g]=(fit(h,g[0],g[1],g[0],g[1],flags=31),0,1)
    m=fit(h,33,33,33,33,0); M['YUV33 plain']=(m,0,1)
    for name,a in frames444(pre):
        t=ref(h,norm(a.reshape(3,-1).astype(np.float32),16)); 
        ty=t[0]*876+64; tu,tv=[t[i].reshape(H,W)*896+512 for i in (1,2)]; af=a.astype(np.float32)/64
        for s in SS:
            b=np.concatenate([np.clip(np.rint(x),0,1023).astype(np.uint16).ravel() for x in (af[0],down(af[1],s),down(af[2],s))])
            du,dv=down(tu,s).ravel(),down(tv,s).ravel()
            for q,(hh,rgb,taps) in M.items():
                y,u,v=run(hh,rgb,s,taps,b); ey=np.abs(y-ty); ec=np.maximum(np.abs(u-du),np.abs(v-dv))
                p=lambda z:np.partition(z,int(z.size*.999))[int(z.size*.999)]
                R.setdefault((s,c,q),[]).append([ey.mean(),ec.mean(),p(ey),p(ec),(ey**2).mean(),((u-du)**2+(v-dv)**2).mean()/2])
for s in SS:
    print('=== siting',('4:2:0 left','4:2:0 topleft','4:2:2')[s],'  mean|err| Y / C, p99.9 Y / C, PSNR Y / C')
    for c in CASES:
        print(c)
        for q in M:
            v=np.mean(R[(s,c,q)],0); print('   %-18s %6.3f %6.3f | %6.2f %6.2f | %5.2f %5.2f'%(q,*v[:4],*(10*np.log10(1023**2/v[4:]))))
