"""ctypes binding to yuvlut_lab.dll plus shared helpers."""
import ctypes as C, numpy as np, os, glob
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D=C.CDLL(os.path.join(ROOT,'build','yuvlut_lab.dll')); P=C.c_void_p
D.lab_lut.restype=P; D.lab_lut.argtypes=[C.c_char_p]*3+[C.c_int]
D.lab_ref444.argtypes=[P,P,P,C.c_int]; D.lab_ref444.restype=None
D.lab_fit.restype=P; D.lab_fit.argtypes=[P]+[C.c_int]*7+[C.c_float]*3
D.lab_free_model.argtypes=[P]; D.lab_free_model.restype=None
D.lab_fit_seconds.restype=C.c_double; D.lab_fit_seconds.argtypes=[P]
D.lab_bytes.restype=C.c_double; D.lab_bytes.argtypes=[P]
D.lab_eval444.argtypes=[P,C.c_int]+[P]*6+[C.c_int]; D.lab_eval444.restype=None
D.lab_420.restype=C.c_double; D.lab_420.argtypes=[P,C.c_int,C.c_int,C.c_int,P,P]+[C.c_int]*6
D.lab_fit_legal.restype=P; D.lab_fit_legal.argtypes=[P]+[C.c_int]*4+[C.c_float,C.c_int]
D.lab_420_limit.restype=C.c_double; D.lab_420_limit.argtypes=D.lab_420.argtypes+[C.c_int]
CURVE,LUMALIN,CHROMAMAT,LSQ,WARP=1,2,4,8,16
LUTS=os.path.join(ROOT,'third_party','LinearTransformation')
# name -> (source prefix, matrix in, matrix out, output kind)
CASES={'BT2020_HLG_to_709':('HLG_BT2020_to_Linear_BT709','hlg_','2020','709','sdr'),
 'HLG_to_PQ':('HLG_to_PQ','hlg_','2020','2020','pq'),
 'PQ_to_709':('PQ_to_BT709_v1','pq_','2020','709','sdr'),
 'PQ_to_HLG':('PQ_to_HLG','pq_','2020','2020','hlg'),
 'PQ_to_2020SDR':('BT2100_HDR_PQ_to_BT2020_SDR','pq_','2020','2020','sdr'),
 '709_to_HLG':('BT709_to_HLG','sdr_','709','2020','hlg'),
 '709_to_PQ':('BT709_to_PQ','sdr_','709','2020','pq'),
 '709_to_2020':('BT709_to_BT2020','sdr_','709','2020','sdr')}
def lut(name,mi,mo,resample=0):
    h=D.lab_lut(os.path.join(LUTS,name+'.cube').encode(),mi.encode(),mo.encode(),resample); assert h,name; return h
def fit(h,nyL=33,ncL=17,nyC=33,ncC=17,flags=61,bits=10,samples=0,adapt=.7,ow=.5,of=20.): return D.lab_fit(h,nyL,ncL,nyC,ncC,flags,bits,samples,adapt,ow,of)
def fit_legal(h,ny=17,nc=49,flags=61,bits=10,weight=0.,iters=6): return D.lab_fit_legal(h,ny,nc,flags,bits,weight,iters)
D.lab_exact.restype=C.c_double; D.lab_exact.argtypes=[P,P,C.c_float,P]; D.lab_hits.restype=None; D.lab_hits.argtypes=[P]*4+[C.c_int,P]
def exact(h,m,tol=4.): s=np.zeros(2); t=D.lab_exact(m,h,tol,s.ctypes.data); return m,t,s
def hits(m,f): f=np.ascontiguousarray(f); s=np.zeros(2); D.lab_hits(m,*[f[i].ctypes.data for i in range(3)],f.shape[1],s.ctypes.data); return s
def ptr(a): return a.ctypes.data
def ev(h,rgb,f):
    o=np.empty((3,f.shape[1]),np.float32); f=np.ascontiguousarray(f)
    D.lab_eval444(h,rgb,*[ptr(f[i]) for i in range(3)],*[ptr(o[i]) for i in range(3)],f.shape[1]); return o
def ref(h,yuv):
    i=np.ascontiguousarray(yuv.T,np.float32); o=np.empty_like(i); D.lab_ref444(h,ptr(i),ptr(o),len(i)); return o.T
def norm(f,bits): s=2.0**(bits-8); return np.stack([(f[0]/s-16)/219,(f[1]/s-128)/224,(f[2]/s-128)/224])
def frames444(prefix): return [(os.path.basename(p)[:-4],np.fromfile(p,np.uint16).reshape(3,1080,1920)) for p in sorted(glob.glob(os.path.join(ROOT,'work','f444',prefix+'*.yuv')))]
SC=np.array([876.,896.,896.])[:,None]
D.lab_fast_ok.argtypes=[P]
def local(key):
    """Paths of this PC, from tests/local.txt (key=value lines, see tests/local.txt.example)."""
    p=os.path.join(ROOT,'tests','local.txt')
    if not os.path.exists(p): raise SystemExit('copy tests/local.txt.example to tests/local.txt and fill it in')
    d=dict(x.strip().split('=',1) for x in open(p,encoding='utf8') if '=' in x and x[0]!='#'); return d[key]
