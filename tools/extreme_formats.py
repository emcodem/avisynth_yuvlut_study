"""The extreme patterns in 4:4:4, 4:2:2 and 4:2:0: what subsampling adds to the illegal pixels, and which ways stay legal. 10 bit.
4:4:4 is not a format of the plugin: its tables in float, rounded to 10 bit, and as limiter a clip in R'G'B'.
extreme_formats.py [case ...]   writes work/extreme/formats_<case>.json"""
from extreme import *
Q={'rgb':('RGB',),'yuv':('YuvLut',),'ex':('YuvLut exact',),'plain':('2a plain 65',),'lim3':('1c strict, RGB clip',),'exlim':('exact + strict',)}
HOR=(2,3,6,7,9)                                     # shapes of GEO whose colours change only from row to row
r10=lambda o:np.stack([np.clip(np.rint(o[0]*876+64),0,1023)/876-64/876,np.clip(np.rint(o[1]*896+512),0,1023)/896-512/896,np.clip(np.rint(o[2]*896+512),0,1023)/896-512/896])
def pk(x,s): return np.concatenate([np.clip(np.rint(z),0,1023).astype(np.uint16).ravel() for z in (x[0]*876+64,down(x[1],s)*896+512,down(x[2],s)*896+512)])
def main(c):
    n,pre,mi,mo,_=CASES[c]; h,M=methods(n,mi,mo,False); M={q:M[k[0]] for q,k in Q.items()}; E,pos=tiles(); J={}
    S={'edges':[E],'noise 2 px':[noise(2)],'real':[rgb(*norm(a.astype(np.float32).reshape(3,-1),16).reshape(3,H,W),mi) for _,a in frames444(pre)]}
    for k,pics in S.items():
        R={}
        for a in pics:
            x,t=truth(h,a,mi); tc=np.clip(rgb(*t,mo),0,1)
            def add(f,q,im):
                e=100*exc(im); d=dict(max=float(e.max()),share=100*float((e>1).mean()),mse=float(((np.clip(im,0,1)-tc)**2).mean()))
                if k=='edges': w=np.array([e[y+6:y+26,z+6:z+26].max() for _,_,y,z in pos]).reshape(len(GEO),-1).max(1); d['rows']=float(w[list(HOR)].max()); d['cols']=float(np.delete(w,HOR).max())
                R.setdefault((f,q),[]).append(d)
            i10=r10(x); fine=np.clip(np.rint(np.stack([(i10[0]*219+16)*32,(i10[1]*224+128)*32,(i10[2]*224+128)*32])),0,8191).astype(np.uint16).reshape(3,-1)
            add('444','ideal',rgb(*r10(t),mo)); add('444','rgb',rgb(*r10(t),mo))
            for q in ('yuv','ex','plain'):
                o=ev(M[q][0],0,fine).reshape(3,H,W); add('444',q,rgb(*r10(o),mo))
                if q!='plain': z=yuv(np.clip(rgb(*o,mo),0,1),mo); add('444',{'yuv':'lim3','ex':'exlim'}[q],rgb(*r10(z),mo))
            for f,s in (('422',2),('420',0)):
                b=pk(x,s); sp=lambda o:(lambda y,u,v:rgb(y,up(u,s),up(v,s),mo))(*split(o,s)); add(f,'ideal',sp(pk(t,s)))
                for q,(m,r,l) in M.items(): o=np.empty_like(b); D.lab_420_limit(m,r,s,r,ptr(b),ptr(o),W,H,10,10,0,1,l); add(f,q,sp(o))
        J[k]={f:{q:{**{z:R1(max(d[z] for d in v),2) for z in v[0] if z not in('share','mse')},'share':R1(np.mean([d['share'] for d in v]),4),'seen':R1(-10*np.log10(np.mean([d['mse'] for d in v])),2)} for (g,q),v in R.items() if g==f} for f in ('444','422','420')}
    json.dump(J,open(os.path.join(OUT,'formats_%s.json'%c),'w')); print('done',c,flush=True)
if __name__=='__main__':
    for c in A or CASES: main(c)
