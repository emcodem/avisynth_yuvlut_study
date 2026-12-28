"""Speed on one UHD 4:2:0 10-bit frame per source (in memory, no decode)."""
from lab import *; import sys
W,H=3840,2160
F={p:sorted(f for f in glob.glob(os.path.join(ROOT,'work','frames',p+'*.yuv')) if os.path.getsize(f)==W*H*3)[0] for p in ('hlg_','pq_','sdr_')}
print('fps: threads 1 / 8 / 24')
for c in ('HLG_to_PQ','PQ_to_709','709_to_HLG'):
    n,pre,mi,mo,k=CASES[c]; b=np.fromfile(F[pre],np.uint16); o=np.empty_like(b); h=lut(n,mi,mo); print(c)
    L=[('RGB original',h,1,1),('RGB 33',lut(n,mi,mo,33),1,1)]
    for g in ((17,33),(17,49),(17,57)): m=fit(h,g[0],g[1],g[0],g[1]); L+=[('new %dx%d float'%g,m,0,1),('new %dx%d int'%g,m,0,0)]
    for q,hh,rgb,t in L: print('   %-16s'%q,' '.join('%7.1f'%(1/D.lab_420(hh,rgb,0,t,ptr(b),ptr(o),W,H,10,10,th,r)) for th,r in ((1,6),(8,20),(24,30))))
