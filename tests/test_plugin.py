"""AviSynth plugin test: bit-exact against the lab DLL, fast vs precise path, depths, sizes, frame properties, error messages."""
import sys,subprocess; sys.path.insert(0,'tools'); from lab import *
from concurrent.futures import ThreadPoolExecutor
SRC=local('pq_420_mp4'); DLL=os.path.join(ROOT,'build','YuvLut.dll'); CU=os.path.join(LUTS,'PQ_to_BT709_v1.cube')
PRE='LoadPlugin("%s")\nLoadPlugin("%s")\nLSMASHVideoSource("%s").Trim(100,-1)\n'%(local('lsmash_dll'),DLL,SRC)
L='YuvLut("%s", matrix_out="709"'%CU
def run(name,body,fmt=None):
    os.makedirs(os.path.join(ROOT,'work','avs'),exist_ok=True); p=os.path.join(ROOT,'work','avs',name+'.avs'); open(p,'w').write(PRE+body)
    r=subprocess.run(['ffmpeg','-v','error','-i',p,'-f','rawvideo','-'],capture_output=True); return r.stdout,r.stderr.decode(errors='replace')
J={'src':'','fast':L+')','thr':L+',threads=8)','prec':L+',precise=true)','left':L+',siting="left")','to8':L+',bits=8)',
 'odd_src':'Crop(0,0,1930,1078)','odd':'Crop(0,0,1930,1078)\n'+L+')','small':'Crop(1200,800,6,4)\n'+L+')','small_src':'Crop(1200,800,6,4)',
 'mt':L+')\nLoop(8)\nPrefetch(8)',
 **{'in%d'%b:'ConvertBits(%d)\n'%b+L+',bits=10)' for b in (8,12,14,16)},
 's422':'ConvertToYUV422()','f422':'ConvertToYUV422()\n'+L+')','p422':'ConvertToYUV422()\n'+L+',precise=true)','t422':'ConvertToYUV422()\n'+L+',bits=8,threads=8)',
 'o422_src':'ConvertToYUV422().Crop(0,0,1930,1077)','o422':'ConvertToYUV422().Crop(0,0,1930,1077)\n'+L+')',
 'i422_16':'ConvertToYUV422().ConvertBits(16)\n'+L+',bits=10)','i422_8':'ConvertToYUV422().ConvertBits(8)\n'+L+')',
 'props':L+')\nScriptClip("",x=0)' if 0 else L+')\npropShow()\nConvertBits(8)'}
SAT='Tweak(sat=1.8,coring=false)\n'; T422='ConvertToYUV422()\n'+SAT; ODD='Crop(0,0,1930,1078)\n'     # saturated, so that there is something to limit
J.update({'x_src':SAT,'x0':SAT+L+')','x1':SAT+L+',limit=1)','x2':SAT+L+',limit=2)','x2thr':SAT+L+',limit=2,threads=8)','x2left':SAT+L+',limit=2,siting="left")','x2to8':SAT+L+',limit=2,bits=8)',
 'x2odd':ODD+SAT+L+',limit=2)','x2f422':T422+L+',limit=2)','x0f422':T422+L+')','x2to16':SAT+L+',limit=2,bits=16)'})
E=L+',exact=4'
J.update({'ex':SAT+E+')','exthr':SAT+E+',threads=8)','exprec':SAT+E+',precise=true)','exleft':SAT+E+',siting="left")','exleftp':SAT+E+',siting="left",precise=true)','ex422':T422+E+')','ex422p':T422+E+',precise=true)','ex16':SAT+'ConvertBits(16)\n'+E+',bits=10)','ex16p':SAT+'ConvertBits(16)\n'+E+',bits=10,precise=true)',
 'ex8':SAT+E+',bits=8)','exodd':ODD+SAT+E+')','exoddp':ODD+SAT+E+',precise=true)','exlim':SAT+E+',limit=2)','ex0':SAT+L+',exact=0)'})
ERR={'e_exact':L+',exact=-1)','e_422tl':'ConvertToYUV422()\n'+L+',siting="topleft")','e_file':'YuvLut("nope.cube", matrix_out="709")','e_mat':'YuvLut("%s")'%CU,'e_444':'ConvertToYUV444()\n'+L+')','e_grid':L+',nc=64,ny=33)','e_full':'propSet("_ColorRange",0)\n'+L+')','e_limit':L+',limit=3)','e_nomat':'propDelete("_Matrix")\n'+L+')'}
with ThreadPoolExecutor(6) as ex: R=dict(zip(J,ex.map(lambda k:run(k,J[k]),J))); X=dict(zip(ERR,ex.map(lambda k:run(k,ERR[k]),ERR)))
bad=0
def ck(n,ok,info=''):
    global bad; bad+=not ok; print('PASS' if ok else 'FAIL',n,info)
for k,(o,e) in R.items():
    if not o or e: ck('runs: '+k,False,e[:200])
g=lambda k,t=np.uint16:np.frombuffer(R[k][0],t).copy()
def lab(src,w,h,s,bits=10,bo=10):
    H=lut('PQ_to_BT709_v1','2020','709'); m=fit(H,17,49,17,49,bits=bits); o=np.empty(src.size,np.uint8 if bo==8 else np.uint16); D.lab_420(m,0,s,0,ptr(src),ptr(o),w,h,bits,bo,0,1); return o
s=g('src'); W,H=3840,s.size*2//3//3840; print('source',W,H)
f=g('fast'); ck('plugin == lab (topleft picked from frame property)',np.array_equal(f,lab(s,W,H,1)))
ck('siting="left" == lab left',np.array_equal(g('left'),lab(s,W,H,0))); ck('threads=8 identical',np.array_equal(g('thr'),f))
ck('8 bit output == lab',np.array_equal(g('to8',np.uint8),lab(s,W,H,1,10,8)))
m=g('mt').reshape(-1,f.size); ck('Prefetch(8): %d frames identical'%len(m),all(np.array_equal(x,f) for x in m))
d=np.abs(g('prec').astype(int)-f); ck('integer vs float path: max diff <= 2 codes',d.max()<=2,'max %d, differing %.2f%%'%(d.max(),100*(d>0).mean()))
o=g('odd_src'); ck('width 1930 (not a multiple of 16) == lab',np.array_equal(g('odd'),lab(o,1930,1078,1)))
ck('6x4 clip == lab',np.array_equal(g('small'),lab(g('small_src'),6,4,1)))
for b in (12,14,16): d=np.abs(g('in%d'%b).astype(int)-f); ck('%d bit input agrees with 10 bit'%b,d.max()<=3,'max %d mean %.3f'%(d.max(),d.mean()))
d=np.abs(g('in8').astype(int)-f); ck('8 bit input near 10 bit',d.mean()<2.5,'mean %.3f'%d.mean())
q=g('s422'); r=g('f422'); ck('4:2:2 == lab',np.array_equal(r,lab(q,W,H,2)))
ck('4:2:2 to 8 bit, threads=8 == lab',np.array_equal(g('t422',np.uint8),lab(q,W,H,2,10,8)))
ck('4:2:2 luma/chroma sizes',r.size==W*H*2)
d=np.abs(g('p422').astype(int)-r); ck('4:2:2 integer vs float path <= 2 codes',d.max()<=2,'max %d'%d.max())
ck('4:2:2 1930x1077 (odd height) == lab',np.array_equal(g('o422'),lab(g('o422_src'),1930,1077,2)))
d=np.abs(g('i422_16').astype(int)-r); ck('4:2:2 16 bit input agrees with 10 bit',d.max()<=3,'max %d'%d.max())
ck('4:2:2 8 bit runs',g('i422_8',np.uint8).size==W*H*2)
# limiter: legality is checked here with its own bilinear chroma scaling, not with the code of the plugin
def over(b,w,h,s,bits=10):
    k=2.**(bits-8); n=w*h; c2=(b.size-n)//2; f=b.astype(np.float64); cs=(h if s==2 else h//2,w//2); y=(f[:n].reshape(h,w)/k-16)/219; c=[]
    for p in (f[n:n+c2],f[n+c2:]):
        p=(p.reshape(cs)/k-128)/224
        if s!=2:
            q=np.pad(p,((1,1),(0,0)),'edge'); o=np.empty((h,w//2))
            if s==0: o[0::2]=.75*p+.25*q[:-2]; o[1::2]=.75*p+.25*q[2:]
            else: o[0::2]=p; o[1::2]=.5*(p+q[2:])
            p=o
        o=np.empty((h,w)); o[:,0::2]=p; o[:,1::2]=.5*(p+np.concatenate([p[:,1:],p[:,-1:]],1)); c.append(o)
    r=y+2*(1-.2126)*c[1]; bl=y+2*(1-.0722)*c[0]; gr=(y-.2126*r-.0722*bl)/.7152; return np.maximum.reduce([-r,-gr,-bl,r-1,gr-1,bl-1])
a=over(g('x0'),W,H,1); ck('limit: test picture has illegal pixels without it',(a>.005).sum()>100,'%d, max %.1f%%'%((a>.005).sum(),100*a.max()))
for k,w,h,s,b in (('x2',W,H,1,10),('x2left',W,H,0,10),('x2to8',W,H,1,8),('x2odd',1930,1078,1,10),('x2f422',W,H,2,10),('x2to16',W,H,1,16)):
    o=over(g(k,np.uint8 if b==8 else np.uint16),w,h,s,b); ck('limit=2 legal: '+k,o.max()<1e-3,'max %.4f%%'%(100*o.max()))
ck('limit=2 threads=8 identical',np.array_equal(g('x2thr'),g('x2')))
n=W*H; d=(g('x2')[:n]!=g('x0')[:n]); bad0=(over(g('x0'),W,H,1)>0).mean(); ck('limit=2 changes luma of few pixels',0<d.mean()<2*bad0,'%.3f%% of the pixels, %.3f%% were illegal'%(100*d.mean(),100*bad0))
H_=lut('PQ_to_BT709_v1','2020','709'); m_=fit(H_,17,49,17,49); xs=g('x_src'); o_=np.empty_like(xs); D.lab_420_limit(m_,0,1,0,ptr(xs),ptr(o_),W,H,10,10,0,1,3); ck('limit=2 == lab',np.array_equal(o_,g('x2')))
# any flat colour, legal or not: the integer path has to agree with the float path (corrections above 58 % once did not fit 16 bit)
q_=np.random.default_rng(5).integers(4,1020,(3,H//8,W//8)).astype(np.uint16); b_=np.concatenate([np.repeat(np.repeat(q_[i],k,0),k,1).ravel() for i,k in ((0,8),(1,4),(2,4))])
for x_ in (0,1):
    M_=fit_legal(H_); x_ and exact(H_,M_); z=[np.empty_like(b_) for _ in (0,1)]; [D.lab_420(M_,0,1,p,ptr(b_),ptr(z[p]),W,H,10,10,0,1) for p in (0,1)]
    c_=[np.stack([a[:n].reshape(H,W)[4::8,4::8],a[n:n+n//4].reshape(H//2,W//2)[2::4,2::4],a[n+n//4:].reshape(H//2,W//2)[2::4,2::4]]).astype(int) for a in z]; d=np.abs(c_[0]-c_[1]); lim_=2; ck('integer vs float path on any flat colour <= %d codes'%lim_+', exact'*x_,d.max()<=lim_,'max %d'%d.max())
# exact must not make steps in smooth gradients: error against the cube may change by less than 1 code within 4 pixels (16 bit, sky-like ramps)
q_=np.random.default_rng(1); K_=(.2627,.0593); a_=q_.random((3,H//8,1))*.6+.1; t_=np.linspace(0,1,W); p_=a_+(q_.random((3,H//8,1))-.5)*.2*t_; y_=K_[0]*p_[0]+(1-sum(K_))*p_[1]+K_[1]*p_[2]; yc=np.stack([y_,(p_[2]-y_)/(2*(1-K_[1])),(p_[0]-y_)/(2*(1-K_[0]))]); u16=lambda z,s,o:np.clip(np.rint((z*s+o)*256),0,65535).astype(np.uint16)
b_=np.concatenate([np.repeat(u16(yc[0],219,16),8,0).ravel()]+[np.repeat(u16(yc[i],224,128)[:,::2],4,0).ravel() for i in (1,2)]); t_=ref(H_,np.stack([c.ravel() for c in yc]).astype(np.float32))[0].reshape(-1,W)
M_=fit_legal(H_,bits=16); exact(H_,M_,4.); z=np.empty_like(b_); D.lab_420(M_,0,0,0,ptr(b_),ptr(z),W,H,16,16,0,1); e=(z[:n].reshape(H,W)[4::8]/256.-16)*4-t_*876; d=np.abs(e[:,4:]-e[:,:-4]).max(); ck('exact: no steps in gradients',d<1,'max %.2f codes'%d)
# exact: cells that are too far off are computed from the cube
ck('exact=0 is the default output',np.array_equal(g('ex0'),g('x0'))); ck('exact threads=8 identical',np.array_equal(g('exthr'),g('ex')))
for a,b in (('ex','exprec'),('exleft','exleftp'),('ex422','ex422p'),('ex16','ex16p'),('exodd','exoddp')): d=np.abs(g(a).astype(int)-g(b)); ck('exact integer vs float path <= 2 codes: '+a,d.max()<=2,'max %d, differing %.2f%%'%(d.max(),100*(d>0).mean()))
o=over(g('exlim'),W,H,1); ck('exact + limit=2 legal',o.max()<1e-3,'max %.4f%%'%(100*o.max()))
exact(H_,m_,4.); D.lab_420_limit(m_,0,1,0,ptr(xs),ptr(o_),W,H,10,10,0,1,0); ck('exact == lab',np.array_equal(o_,g('ex')))
d=np.abs(g('ex8',np.uint8)*4.-g('ex')); ck('exact 8 bit output agrees with 10 bit',d.max()<=3,'max %.1f'%d.max())
r_=np.empty_like(xs); D.lab_420_limit(H_,1,1,1,ptr(xs),ptr(r_),W,H,10,10,0,1,0); e=[np.abs(z[:n].astype(int)-r_[:n]).max() for z in (g('x0'),g('ex'))]; ck('exact: luma close to the cube itself (same chroma scaling)',e[1]<=6 and e[1]<e[0],'max %d codes, without exact %d'%(e[1],e[0]))
old=os.path.join(ROOT,'work','avs','o_YuvLut.yuv')
if os.path.exists(old): ck('4:2:0 output unchanged since before 4:2:2',np.array_equal(np.fromfile(old,np.uint16),f))
for k,(o,e) in X.items(): ck('error '+k,'YuvLut:' in e,e.strip().splitlines()[0][:150] if e else 'no error!')
print('failed:',bad); sys.exit(bad>0)
