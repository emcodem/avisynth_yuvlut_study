"""Pictures for the study of extreme values: enlarged edges and a crop of a real frame, per method, with a map of the illegal pixels."""
from extreme import *; from PIL import Image
DST=os.path.join(ROOT,'docs','extreme_values','images'); os.makedirs(DST,exist_ok=True)
Q={'rgb':'RGB','yuv':'YuvLut','lim3':'1c strict, RGB clip','plain':'2a plain 65'}
SHOW=[('black','blue',0),('white','red',0),('yellow','blue',1),('red','cyan',1),('green','magenta',2),('black','yellow',5),('white','blue',5),('magenta','green',10)]
img=lambda c:np.rint(np.clip(c,0,1)*255).astype(np.uint8).transpose(1,2,0)
def mark(c):                                         # grey picture, illegal by more than 1 % orange, more than 5 % red
    g=np.clip(.2126*c[0]+.7152*c[1]+.0722*c[2],0,1)*.55*255; o=np.stack([g]*3,-1); e=exc(c); o[e>.01]=(231,150,36); o[e>.05]=(235,60,60); return o.astype(np.uint8)
big=lambda a,z:np.repeat(np.repeat(a,z,0),z,1)
def main():
    meta={}
    for c,tag in (('PQ_to_709','pq'),('BT2020_HLG_to_709','hlg')):
        n,pre,mi,mo,_=CASES[c]; h,M=methods(n,mi,mo,False); x,pos=tiles(); inp,t=truth(h,x,mi); b=pack(*inp); w={(g,PAIRS[p]):(y,z) for g,p,y,z in pos}
        P={'truth':np.clip(rgb(*t,mo),0,1),**{q:torgb(apply(M[k],b),mo) for q,k in Q.items()}}
        for q,im in P.items():
            for f,nm in ((img,''),(mark,'_map')):
                row=np.full((20*10,(20*10+8)*len(SHOW)-8,3),25,np.uint8); a=f(im)
                for i,(p0,p1,g) in enumerate(SHOW): y,z=w[(g,(p0,p1))]; row[:,i*208:i*208+200]=big(a[y+6:y+26,z+6:z+26],10)
                Image.fromarray(row).save(os.path.join(DST,'edges_%s_%s%s.png'%(tag,q,nm)),optimize=True)
        if tag=='hlg':
            best=None
            for name,a in frames444(pre):
                x=rgb(*norm(a.astype(np.float32).reshape(3,-1),16).reshape(3,H,W),mi); inp,t=truth(h,x,mi); b=pack(*inp); e=exc(torgb(apply(M['YuvLut'],b),mo))>.05
                s=e[:H//90*90].reshape(H//90,90,W//160,160).sum((1,3)); i=np.unravel_index(s.argmax(),s.shape)
                if best is None or s.max()>best[0]: best=(s.max(),name,i[0]*90,i[1]*160,b,t)
            _,name,y,z,b,t=best; meta['crop']=dict(frame=name,x=int(z),y=int(y)); P={'truth':np.clip(rgb(*t,mo),0,1),**{q:torgb(apply(M[k],b),mo) for q,k in Q.items()}}
            for q,im in P.items():
                for f,nm in ((img,''),(mark,'_map')): Image.fromarray(big(f(im)[y:y+90,z:z+160],6)).save(os.path.join(DST,'real_%s%s.png'%(q,nm)),optimize=True)
                e=exc(im[:,y:y+90,z:z+160]); meta['crop'][q]=[R1(100*(e>.01).mean(),2),R1(100*e.max(),1)]
    json.dump(meta,open(os.path.join(OUT,'pictures.json'),'w')); print(meta)
if __name__=='__main__': main()
