"""Pure function-approximation error (no subsampling): each variant vs. float tetrahedral RGB LUT, real 4:4:4 pixels, 10-bit codes."""
import sys; from lab import *
V=[('RGB 33 tetra','rgb',33),('RGB 17 tetra','rgb',17),
 ('YUV 33 plain','fit',(33,33,33,33,0)),('YUV 65 plain','fit',(65,65,65,65,0)),
 ('33x17 +curve','fit',(33,17,33,17,CURVE)),('33x17 +linear','fit',(33,17,33,17,7)),('33x17 +lsq','fit',(33,17,33,17,15)),
 ('33x17 all','fit',(33,17,33,17,31)),('17x17 all','fit',(17,17,17,17,31)),('33x33 all','fit',(33,33,33,33,31)),('65x33 all','fit',(65,33,65,33,31))]
print('mean|err| Y / C , p99.9 Y / C , max Y / C   (10-bit codes)')
for c,(n,pre,mi,mo,k) in CASES.items():
    f=np.concatenate([a.reshape(3,-1)[:,::3] for _,a in frames444(pre)],1)>>3
    h=lut(n,mi,mo); r=ref(h,norm(f.astype(np.float32),13)); print('==',c,f.shape[1])
    for name,t,a in V:
        if t=='rgb': m=lut(n,mi,mo,a); o=ev(m,1,f); x=''
        else: m=fit(h,*a); o=ev(m,0,f); x='%.2fs %.1fMB'%(D.lab_fit_seconds(m),D.lab_bytes(m)/1e6); D.lab_free_model(m)
        e=np.abs(o-r)*SC; c2=np.maximum(e[1],e[2])
        q=lambda z:np.partition(z,int(z.size*.999))[int(z.size*.999)]
        print('%-14s %6.3f %6.3f | %6.2f %6.2f | %6.1f %6.1f  %s'%(name,e[0].mean(),c2.mean(),q(e[0]),q(c2),e[0].max(),c2.max(),x))
    m=lut(n,mi,mo); o=ev(m,1,f); print('   selfcheck AVX2 RGB vs scalar ref, max codes: %.4f'%(np.abs(o-r)*SC).max())
