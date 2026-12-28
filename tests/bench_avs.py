"""YuvLut vs. the real vscube.dll toolchain in AviSynth+, same UHD HDR10 frame held in cache. fps corrected for host overhead."""
import subprocess,time,os,sys; sys.path.insert(0,'tools'); from lab import *
SRC=local('pq_420_mp4'); CU=os.path.join(LUTS,'PQ_to_BT709_v1.cube')
PRE='\n'.join('LoadPlugin("%s")'%p for p in (local('lsmash_dll'),os.path.join(ROOT,'build','YuvLut.dll'),local('vscube_dll'),local('avsresize_dll')))+'\nLSMASHVideoSource("%s").Trim(100,-1)\n'%SRC
V={'null':'','YuvLut':'YuvLut("%s",matrix_out="709")'%CU,
 'vscube script':'ConvertBits(16).ConvertToPlanarRGB()\nCube("%s")\nConvertToYUV420(matrix="Rec709").ConvertBits(10)'%CU,
 'vscube avsresize':'z_ConvertFormat(pixel_type="RGBP16",colorspace_op="2020ncl:st2084:2020:l=>rgb:st2084:2020:f",chromaloc_op="top_left=>top_left")\nCube("%s")\nz_ConvertFormat(pixel_type="YUV420P10",colorspace_op="rgb:709:709:f=>709:709:709:l",chromaloc_op="top_left=>top_left")'%CU}
def path(n,b): os.makedirs(os.path.join(ROOT,'work','avs'),exist_ok=True); p=os.path.join(ROOT,'work','avs','b_%s.avs'%n.replace(' ','_')); open(p,'w').write(PRE+b); return p
def t(n,b,fr,pf):
    p=path(n,'Loop(%d)\n'%fr+b+('\nPrefetch(%d)'%pf if pf else '')); best=9e9
    for _ in range(2):
        a=time.perf_counter(); r=subprocess.run(['ffmpeg','-v','error','-i',p,'-f','null','-'],capture_output=True,text=True); best=min(best,time.perf_counter()-a)
        if r.stderr: print(n,r.stderr[:300]); break
    return best
if len(sys.argv)<2:
  for pf,n1,n2 in ((0,20,100),(8,60,360)):
    print('Prefetch',pf)
    nul=(t('null','',n2,pf)-t('null','',n1,pf))/(n2-n1)
    for n,b in V.items():
        s=nul if n=='null' else (t(n,b,n2,pf)-t(n,b,n1,pf))/(n2-n1)
        print('   %-18s %.2f ms/frame'%(n,s*1e3)+('' if n=='null' else '   filter alone %.2f ms = %.0f fps'%((s-nul)*1e3,1/(s-nul)) if s>nul*1.15 else '   limited by the host, filter time not measurable'))
else:
  O={n:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',path(n,b),'-f','rawvideo','-'],capture_output=True).stdout,np.uint16).astype(int) for n,b in V.items()}
  s=3840*2160
  for n in list(V)[2:]:
    d=np.abs(O[n]-O['YuvLut']); print('YuvLut vs %-18s mean |diff| Y %.3f C %.3f, p99.9 Y %d C %d'%(n,d[:s].mean(),d[s:].mean(),*[int(np.quantile(x,.999)) for x in (d[:s],d[s:])]))
  for n in V: O[n].astype(np.uint16).tofile(os.path.join(ROOT,'work','avs','o_%s.yuv'%n.replace(' ','_')))
