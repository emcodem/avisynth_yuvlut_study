"""EBU Tech 3384 chart through YuvLut with a neutral LUT, judged by ScalerAnalyze: what the filter itself and the limiter do to detail, edges and levels.
Needs ScalerChart.dll (path as argument or SCALERCHART_DLL). Writes work/extreme/identity_<subsampling>.json"""
import json,subprocess,sys; A=sys.argv[1:]; sys.argv=sys.argv[:1]; from lab import *; from concurrent.futures import ThreadPoolExecutor
DLL=(A or [os.environ.get('SCALERCHART_DLL','')])[0]; O=os.path.join(ROOT,'work','extreme'); os.makedirs(O,exist_ok=True); CU=os.path.join(O,'identity.cube')
open(CU,'w').write('LUT_3D_SIZE 17\n'+''.join('%.6f %.6f %.6f\n'%(r/16,g/16,b/16) for b in range(17) for g in range(17) for r in range(17)))
V={'chart only':'','limit=0':'YuvLut("%s",matrix_out="709")'%CU,'limit=1':'YuvLut("%s",matrix_out="709",limit=1)'%CU,'limit=2':'YuvLut("%s",matrix_out="709",limit=2)'%CU,'exact':'YuvLut("%s",matrix_out="709",exact=4)'%CU,'exact limit=2':'YuvLut("%s",matrix_out="709",exact=4,limit=2)'%CU,
 'RGB':'z_ConvertFormat(pixel_type="RGBP16",colorspace_op="709:709:709:l=>rgb:709:709:f",chromaloc_op="left=>left")\nCube("%s")\nz_ConvertFormat(pixel_type="@",colorspace_op="rgb:709:709:f=>709:709:709:l",chromaloc_op="left=>left")'%CU}   # the real RGB way: avsresize and vscube
def one(a):
    ss,k=a; t='%s_%s'%(ss,k.replace(' ','_').replace('=','')); p=os.path.join(O,t+'.avs'); j=os.path.join(O,t+'.json')
    open(p,'w').write('LoadPlugin("%s")\nLoadPlugin("%s")\nLoadPlugin("%s")\nLoadPlugin("%s")\nScalerChart(width=1920,height=1080,length=8,bits=10,subsampling="%s")\n%s\nScalerAnalyze(src_width=1920,src_height=1080,report="%s")\n'%(DLL,os.path.join(ROOT,'build','YuvLut.dll'),local('vscube_dll'),local('avsresize_dll'),ss,V[k].replace('@','YUV%sP10'%ss),j))
    r=subprocess.run(['ffmpeg','-v','error','-i',p,'-frames:v','1','-f','null','-'],capture_output=True,text=True); assert not r.returncode and not r.stderr,r.stderr[:400]; return json.load(open(j))
J=[(s,k) for s in ('420','422') for k in V]
with ThreadPoolExecutor(4) as ex: R=dict(zip(J,ex.map(one,J)))
for s in ('420','422'):
    json.dump({k:R[(s,k)] for k in V},open(os.path.join(O,'identity_%s.json'%s),'w')); print('==',s,{k:R[(s,k)]['summary'] for k in V}); base={r['id']:r for r in R[(s,'chart only')]['rows']}
    for k in list(V)[1:]:
        for r in R[(s,k)]['rows']:
            b=base[r['id']]
            for n,v in r['values'].items():
                w=b['values'].get(n)
                if isinstance(v,str) or isinstance(w,str) or v is None or w is None: continue
                a,c=np.ravel(np.array(v,float)),np.ravel(np.array(w,float))
                if a.shape==c.shape and np.nanmax(np.abs(a-c),initial=0)>.05: i=int(np.nanargmax(np.abs(a-c))); print('  ',k,r['id'],r['title'][:40],n,'%.2f -> %.2f'%(c[i],a[i]),b['result'],'->',r['result'])
