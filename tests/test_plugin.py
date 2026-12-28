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
ERR={'e_422tl':'ConvertToYUV422()\n'+L+',siting="topleft")','e_file':'YuvLut("nope.cube", matrix_out="709")','e_mat':'YuvLut("%s")'%CU,'e_444':'ConvertToYUV444()\n'+L+')','e_grid':L+',nc=64,ny=33)','e_full':'propSet("_ColorRange",0)\n'+L+')','e_nomat':'propDelete("_Matrix")\n'+L+')'}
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
old=os.path.join(ROOT,'work','avs','o_YuvLut.yuv')
if os.path.exists(old): ck('4:2:0 output unchanged since before 4:2:2',np.array_equal(np.fromfile(old,np.uint16),f))
for k,(o,e) in X.items(): ck('error '+k,'YuvLut:' in e,e.strip().splitlines()[0][:150] if e else 'no error!')
print('failed:',bad); sys.exit(bad>0)
