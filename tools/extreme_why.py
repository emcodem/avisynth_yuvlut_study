"""Why: pictures and numbers that explain the two weak points in the study of extreme values, and what exact=4 does about the second.
Writes docs/extreme_values/images/why_*.png and work/extreme/why.json. Needs work/extreme/identity.cube (identity_chart.py)."""
from extreme_pictures import *
fine=lambda q:np.clip(np.rint(np.stack([(q[0]*219+16)*32,(q[1]*224+128)*32,(q[2]*224+128)*32])),0,8191).astype(np.uint16)
RAMP=np.array([[34,43,53],[14,61,126],[23,87,172],[35,112,205],[51,140,237],[106,171,241],[157,200,247]],float)
def three(h,m,x,s,mi,mo): c=fine(yuv(s,mi)); return [rgb(*z,mo) for z in (ref(h,norm(c.astype(np.float32),13)),ev(m,0,c),ev(x,0,c))]   # cube, YuvLut, exact
def save(a,n): Image.fromarray(a).save(os.path.join(DST,'why_%s.png'%n),optimize=True)
def heat(e,top=.5): v=np.clip(e/top,0,1)*(len(RAMP)-1); i=np.minimum(v.astype(int),len(RAMP)-2); f=(v-i)[...,None]; return (RAMP[i]*(1-f)+RAMP[i+1]*f).astype(np.uint8)
def main():
    J={}; n,pre,mi,mo,_=CASES['PQ_to_709']; h=lut(n,mi,mo); m=fit_legal(h); x=exact(h,fit_legal(h))[0]
    # the cliff in the LUT: red from 70 to 100 %, green and blue at 100 %
    t=np.linspace(.7,1,61); a,b,d=three(h,m,x,np.stack([t,t*0+1,t*0+1]),mi,mo); J['line']=dict(x=[R1(100*v,1) for v in t],cube=[R1(100*v,2) for v in a[0]],yuv=[R1(100*v,2) for v in b[0]],ex=[R1(100*v,2) for v in d[0]])
    # plane of the RGB cube with green at 100 %: red to the right, blue upwards
    N=300; g=np.linspace(0,1,N); s=np.stack([np.tile(g,(N,1)),np.ones((N,N)),np.tile(g[::-1,None],(1,N))]).reshape(3,-1); P=[z.reshape(3,N,N) for z in three(h,m,x,s,mi,mo)]
    for z,k in zip(P,('cube','yuv','ex')): save(img(z),'plane_'+k)
    J['plane']={}
    for z,k in zip(P[1:],('yuv','ex')): e=np.abs(np.clip(z,0,1)-P[0]).max(0); save(heat(e),'plane_%s_err'%k); J['plane'][k]=[R1(100*e.max(),1),R1(100*(e>.05).mean(),2)]
    # steepness: the largest step of an output channel between two nodes of a 65 cube
    J['steep']={}
    for c,(n2,_,i2,o2,_) in CASES.items():
        q=np.stack(np.meshgrid(*[np.linspace(0,1,65)]*3,indexing='ij')).reshape(3,-1); o=rgb(*ref(lut(n2,i2,o2),yuv(q,i2).astype(np.float32)),o2).reshape(3,65,65,65); J['steep'][c]=R1(100*max(np.abs(np.diff(o,axis=k)).max() for k in (1,2,3)),1)
    # neutral LUT: corners of legal RGB, and the same colours moved 10 % towards grey
    hi=lut(os.path.join(OUT,'identity')[:],'709','709'); mi_=fit_legal(hi); xi=exact(hi,fit_legal(hi))[0]; c=np.array([v for k,v in COL.items() if k not in('black','white','grey')],float).T; J['neutral']={}
    for k,q in (('corner',c),('10 % inside',.5+.9*(c-.5)*1.)):
        cc=fine(yuv(q,'709')); T=ref(hi,norm(cc.astype(np.float32),13)); J['neutral'][k]=[R1(np.abs((ev(z,0,cc)-T)*SC).max(),2) for z in (mi_,xi)]
    # real frames, 4:4:4: does the cliff matter there?
    J['real']={}
    for c in ('PQ_to_709','BT2020_HLG_to_709'):
        n2,p2,i2,o2,_=CASES[c]; H2=lut(n2,i2,o2); m2=fit_legal(H2); x2=exact(H2,fit_legal(H2))[0]; r=[]
        for _,f in frames444(p2): cc=(f.reshape(3,-1)>>3); T=rgb(*ref(H2,norm(cc.astype(np.float32),13)),o2); r.append([[100*np.abs(np.clip(rgb(*ev(z,0,cc),o2),0,1)-T).max(0)] for z in (m2,x2)])
        J['real'][c]=[dict(max=R1(max(f[k][0].max() for f in r),2),over2=R1(np.mean([(f[k][0]>2).mean() for f in r])*100,4)) for k in (0,1)]
    # halo: 1 pixel yellow line on black
    _,M=methods(n,mi,mo,False); px,pos=tiles(); inp,tr=truth(h,px,mi); bb=pack(*inp); y,z=[(y,z) for g,p,y,z in pos if g==4 and PAIRS[p]==('black','yellow')][0]; J['halo']={}
    L={'truth':np.clip(rgb(*tr,mo),0,1),**{q:torgb(apply(M[k],bb),mo) for q,k in (('yuv','YuvLut'),('lim3','1c strict, RGB clip'),('exlim','exact + strict'))}}
    for q,im in L.items(): save(big(img(im[:,y+10:y+22,z+8:z+24]),20),'halo_'+q); J['halo'][q]=[[R1(100*v,1) for v in im[:,y+16,z+i]] for i in range(14,19)]
    # dark texture: the 48 x 36 pixels of the crop of extreme_pictures.py where the limiter changes most
    crop=json.load(open(os.path.join(OUT,'pictures.json')))['crop']; n2,p2,i2,o2,_=CASES['BT2020_HLG_to_709']; H2,M2=methods(n2,i2,o2,False); f=dict(frames444(p2))[crop['frame']]
    a=rgb(*norm(f.astype(np.float32).reshape(3,-1),16).reshape(3,H,W),i2); inp,tr=truth(H2,a,i2); bb=pack(*inp); L={'truth':np.clip(rgb(*tr,o2),0,1),**{q:np.clip(torgb(apply(M2[k],bb),o2),0,1) for q,k in (('yuv','YuvLut'),('lim3','1c strict, RGB clip'))}}
    y0,x0=crop['y'],crop['x']; d=np.abs(L['lim3']-L['yuv']).mean(0)[y0:y0+90,x0:x0+160]; y,z=max(((i,j) for i in range(0,55,3) for j in range(0,113,4)),key=lambda q:d[q[0]:q[0]+36,q[1]:q[1]+48].mean()); y+=y0; z+=x0; J['leaves']=dict(y=int(y),x=int(z))
    for q,im in L.items():
        w=im[:,y:y+36,z:z+48]; lu=.2126*w[0]+.7152*w[1]+.0722*w[2]; save(big(img(w),8),'leaves_'+q); J['leaves'][q]=dict(mean=R1(100*lu.mean(),2),std=R1(100*lu.std(),2),p5=R1(100*np.quantile(lu,.05),2))
    json.dump(J,open(os.path.join(OUT,'why.json'),'w')); print(json.dumps({k:v for k,v in J.items() if k!='line'},indent=0))
if __name__=='__main__': main()
