"""Cuts the test frames out of UHD videos:  make_frames.py <name> <video> <seconds> [<seconds> ...]
<name> starts with hlg_, pq_ or sdr_: it selects the LUTs a frame is used for (CASES in lab.py).
work/frames: UHD 4:2:0 10 bit (speed). work/f444: 1080p 4:4:4 16 bit, scaled down from UHD, so its chroma is real (accuracy)."""
import subprocess,sys,os
from concurrent.futures import ThreadPoolExecutor
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); name,video,*sec=sys.argv[1:]
assert name.startswith(('hlg_','pq_','sdr_')),'name must start with hlg_, pq_ or sdr_'
def cut(a):
    s,(d,vf)=a; os.makedirs(os.path.join(ROOT,'work',d),exist_ok=True)
    subprocess.run(['ffmpeg','-v','error','-y','-ss',s,'-i',video,'-map','0:v:0','-frames:v','1','-vf',vf,'-f','rawvideo',os.path.join(ROOT,'work',d,'%s_%s.yuv'%(name,s))],check=True)
with ThreadPoolExecutor(4) as e: list(e.map(cut,[(s,k) for s in sec for k in (('frames','zscale=chromal=left,format=yuv420p10le'),('f444','zscale=w=1920:h=1080:f=spline36,format=yuv444p16le'))]))
