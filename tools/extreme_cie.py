"""The introduction of the study: how an RGB LUT and a YUV LUT work, as SVG. CIE 1931 diagrams with the real grid points, and with what the .cube for PQ to BT.709 does.
Writes work/extreme/intro.json (SVG parts and numbers) and docs/extreme_values/images/cie.png (the coloured background)"""
from extreme import *; from PIL import Image
LOCUS=np.array([(.1741,.0050),(.1733,.0048),(.1714,.0051),(.1689,.0069),(.1644,.0109),(.1566,.0177),(.1440,.0297),(.1241,.0578),(.1096,.0868),(.0913,.1327),(.0687,.2007),(.0454,.2950),(.0235,.4127),(.0082,.5384),(.0039,.6548),(.0139,.7502),(.0389,.8120),(.0743,.8338),(.1142,.8262),(.1547,.8059),(.1929,.7816),(.2296,.7543),(.3016,.6923),(.3731,.6245),(.4441,.5547),(.5125,.4866),(.5752,.4242),(.6270,.3725),(.6658,.3340),(.6915,.3083),(.7079,.2920),(.7190,.2809),(.7260,.2740),(.7347,.2653)])   # CIE 1931, 380 to 700 nm
PRIM={'2020':((.708,.292),(.170,.797),(.131,.046)),'709':((.64,.33),(.30,.60),(.15,.06))}; WP=(.3127,.3290)
def toxyz(g):
    P=np.array([[x/y,1,(1-x-y)/y] for x,y in PRIM[g]]).T; w=np.array([WP[0]/WP[1],1,(1-sum(WP))/WP[1]]); return P*np.linalg.solve(P,w)
def pq(v): a=np.abs(v)**(1/78.84375); return np.sign(v)*(np.maximum(a-.8359375,0)/(18.8515625-18.6875*np.minimum(a,1.0)))**(1/.1593017578125)   # linear; below 0 mirrored
def pqx(v): return np.where(np.abs(v)<=1,pq(v),np.sign(v)*np.abs(v)**8)                     # above 1 there is no PQ, only the direction matters
def xy(lin,g): X=toxyz(g)@lin; s=X.sum(0); s=np.where(np.abs(s)<1e-12,np.nan,s); return X[:2]/s
SX,SY,X0,Y0=640,560,44,14; VW,VH=(-.08,.82),(-.08,.90)                                      # part of the plane that is drawn
px=lambda x:X0+(x-VW[0])/(VW[1]-VW[0])*SX; py=lambda y:Y0+(VH[1]-y)/(VH[1]-VH[0])*SY
inside=lambda x,y:(x>VW[0])&(x<VW[1])&(y>VH[0])&(y<VH[1])
def background():
    w,h=SX,SY; x,y=np.meshgrid(VW[0]+(np.arange(w)+.5)/w*(VW[1]-VW[0]),VH[1]-(np.arange(h)+.5)/h*(VH[1]-VH[0])); yy=np.maximum(y,1e-4); L=np.linalg.solve(toxyz('709'),np.stack([x/yy,np.ones_like(x),(1-x-y)/yy]).reshape(3,-1))
    L=np.maximum(L,0); L/=L.max(0); c=(L**(1/2.2)).reshape(3,h,w); m=np.zeros((h,w),bool); q=LOCUS; j=len(q)-1
    for i in range(len(q)): (a,b),(u,v)=q[i],q[j]; m^=((b>y)!=(v>y))&(x<(u-a)*(y-b)/(v-b+1e-12)+a); j=i
    bg=np.array([25,25,25])/255.; o=np.where(m,c*.50,bg[:,None,None]); Image.fromarray((o*255).astype(np.uint8).transpose(1,2,0)).save(os.path.join(ROOT,'docs','extreme_values','images','cie.png'),optimize=True)
def frame(body,label):
    tri=lambda g,c,d='':'<path d="M%sz" fill="none" stroke="%s" stroke-width="2"%s/>'%('L'.join('%.1f %.1f'%(px(x),py(y)) for x,y in PRIM[g]),c,d)
    ax=''.join('<text x="%.1f" y="%d" text-anchor="middle">%.1f</text>'%(px(v),Y0+SY+18,v) for v in (0,.2,.4,.6,.8))+''.join('<text x="%d" y="%.1f" text-anchor="end">%.1f</text>'%(X0-6,py(v)+4,v) for v in (0,.2,.4,.6,.8))
    return '<svg viewBox="0 0 %d %d" role="img" aria-label="%s"><image href="images/cie.png" x="%d" y="%d" width="%d" height="%d"/><rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#303030"/>%s%s%s%s<text class="v" x="%.1f" y="%.1f">BT.2020</text><text class="v" x="%.1f" y="%.1f">BT.709</text></svg>'%(X0+SX+6,Y0+SY+26,label,X0,Y0,SX,SY,X0,Y0,SX,SY,ax,tri('2020','#efefef'),tri('709','#efefef',' stroke-dasharray="6 5"'),body,px(.17)+10,py(.797)-4,px(.30)+8,py(.60)-4)
def dots(p,ok):
    o=[];seen=set()
    for bad in (1,0):
        for x,y,k in zip(p[0],p[1],ok):
            if k==bad or not np.isfinite(x) or not inside(x,y): continue
            q=(round(float(px(x))),round(float(py(y))),bool(k))
            if q in seen: continue
            seen.add(q); o.append('<circle cx="%d" cy="%d" r="2.6" fill="#fff" stroke="#191919"/>'%q[:2] if k else '<path d="M%d %dl6 6m0-6l-6 6" stroke="#ff8a3d" stroke-width="1.8"/>'%(q[0]-3,q[1]-3))
    return ''.join(o)
# ---- the two cubes, drawn from the same 8 corners
COR=np.array([[r,g,b] for r in (0,1) for g in (0,1) for b in (0,1)],float).T; EDGE=[(i,j) for i in range(8) for j in range(i) if np.abs(COR[:,i]-COR[:,j]).sum()==1]
def iso(p,cx,cy,s): a,b,c=p; return cx+s*(.80*a-.62*b),cy+s*(.26*a+.34*b-.92*c)            # a right, b to the front, c up; all from -.5 to .5
def wire(P,cx,cy,s,col,w,dash=''): X,Y=iso(P,cx,cy,s); return ''.join('<path d="M%.1f %.1fL%.1f %.1f" stroke="%s" stroke-width="%s"%s/>'%(X[i],Y[i],X[j],Y[j],col,w,dash) for i,j in EDGE)
def balls(P,cx,cy,s): X,Y=iso(P,cx,cy,s); return ''.join('<circle cx="%.1f" cy="%.1f" r="6" fill="rgb(%d,%d,%d)" stroke="#9c9c9c"/>'%(X[i],Y[i],*(255*COR[:,i])) for i in range(8))
def lattice(x,y,full,rgbs=False):                     # 4 x 4 pixels; chroma for each or for 2 x 2
    o='';C=['#6f7f3a','#3a7f74','#7f3a6c','#3a4f7f']
    for i in range(4):
        for j in range(4): o+='<rect x="%d" y="%d" width="22" height="22" fill="%s" stroke="#555"/>'%(x+24*i,y+24*j,('#4a5a6a' if rgbs else '#2c2c2c'))
    if rgbs:
        for i in range(4):
            for j in range(4):
                for k,c in enumerate(('#dc3c3d','#0aac23','#338ced')): o+='<rect x="%d" y="%d" width="5" height="14" fill="%s"/>'%(x+24*i+2+6.5*k,y+24*j+4,c)
    else:
        for i in range(4):
            for j in range(4):
                if full or (i%2==0 and j%2==0): o+='<circle cx="%.1f" cy="%.1f" r="%s" fill="#e76624"/>'%(x+24*i+11,y+24*j+(11 if full else 23),4 if full else 6)
    return o
def view(Y):                                          # which way to look at the YUV cube: corners as far apart as possible
    best=None
    for a,b in ((Y[1],Y[2]),(Y[2],Y[1])):
        for i in (1,-1):
            for j in (1,-1):
                P=np.stack([i*a,j*b,Y[0]-.5]); X,Z=iso(P,0,0,1); d=min(np.hypot(X[k]-X[l],Z[k]-Z[l]) for k in range(8) for l in range(k))
                if best is None or d>best[0]: best=(d,P)
    return best[1]
EYE=np.array([.62,.80,.471])                          # direction towards the viewer in iso()
def grid(pos,cx,cy,s,lines=7,seg=12):
    """The three front faces of the R'G'B' cube as grid, each piece in the colour it has before the LUT. pos: R'G'B' (3,n) -> place in the drawing"""
    o='';t=np.linspace(0,1,lines);f=np.linspace(0,1,seg+1); c0=PLACE(np.full((3,1),.5))
    for ax in range(3):
        for side in (0,1):
            m=np.full((3,1),.5); m[ax]=side
            e=[np.array(m) for _ in (0,1)]; u,v=[k for k in range(3) if k!=ax]; q=[np.array(m),np.array(m)]; q[0][u]+=.5; q[1][v]+=.5
            N=np.cross((PLACE(q[0])-PLACE(m))[:,0],(PLACE(q[1])-PLACE(m))[:,0]); N=N*np.sign(N@(PLACE(m)-c0)[:,0])
            if N@EYE<=0: continue
            for a,b in ((u,v),(v,u)):
                for k in t:
                    c=np.zeros((3,seg+1)); c[ax]=side; c[a]=k; c[b]=f; X,Y=iso(pos(c),cx,cy,s); C=(255*(.25+.75*(c[:,1:]+c[:,:-1])/2)).astype(int)
                    for n in range(seg):
                        if abs(X[n+1]-X[n])+abs(Y[n+1]-Y[n])>.6: o+='<path d="M%.1f %.1fL%.1f %.1f" stroke="#%02x%02x%02x"/>'%(X[n],Y[n],X[n+1],Y[n+1],*C[:,n])
    return '<g stroke-width="1.6" stroke-linecap="round">'+o+'</g>'
PLACE=None
def hlg(e): e=np.maximum(e,0); return np.where(e<=1/12,np.sqrt(3*e),.17883277*np.log(np.maximum(12*e-.28466892,1e-9))+.55991073)
SDRWHITE=.203; LUMA=np.array([.2627,.6780,.0593])      # ITU-R BT.2408: SDR white is 203 of 1000 cd/m2, that is HLG 75 %
TO2020=np.linalg.inv(toxyz('2020'))@toxyz('709')
def insrc(c):                                          # BT.709 R'G'B' -> the same light on the screen as BT.2020 HLG R'G'B' (BT.2100, 1000 cd/m2, inverse OOTF 1.2)
    F=SDRWHITE*(TO2020@(np.clip(c,0,1)**2.4).reshape(3,-1)); return hlg(F*np.maximum(LUMA@F,1e-12)**(1/1.2-1)).reshape(c.shape)
def flow():
    global PLACE
    W_,H_=1140,690; n,_,mi,mo,_=CASES['BT2020_HLG_to_709']; h=lut(n,mi,mo); after=lambda c:insrc(rgb(*ref(h,yuv(c,mi).astype(np.float32)),mo))
    o='<svg viewBox="-34 0 %d %d" role="img" aria-label="Way of a picture through an RGB LUT and through a YUV LUT, with the colours before and after the LUT"><defs><marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L8 4L0 8z" fill="#9c9c9c"/></marker></defs>'%(W_+68,H_)
    T=lambda x,y,s,c='',a='middle':'<text%s x="%d" y="%d" text-anchor="%s">%s</text>'%(' class="v"' if c else '',x,y,a,s); A=lambda x,u,y:'<path d="M%d %dL%d %d" stroke="#9c9c9c" stroke-width="2" marker-end="url(#ar)"/>'%(x,y,u,y)
    HD=lambda y,t:'<text x="0" y="%d" style="font-size:16px;font-weight:600;fill:#efefef">%s</text>'%(y,t); D=' stroke-dasharray="5 4"'; IN_,OUT_=505,755
    def lat(cx,cy,f,r,a,b): return lattice(cx-47,cy-47,f,r)+T(cx,cy+71,a,1)+T(cx,cy+89,b)
    cy=150; s=130; PLACE=lambda c:c-.5
    o+=HD(22,'RGB LUT')+lat(47,cy,0,0,'YUV 4:2:0','shared chroma')+lat(190,cy,1,0,'1. chroma scaled up','new values, blended')+lat(333,cy,0,1,"2. to R'G'B'",'matrix')+lat(945,cy,1,0,'4. back to YUV','matrix')+lat(1092,cy,0,0,'5. chroma scaled down','blended a second time')
    o+=A(100,137,cy)+A(243,280,cy)+A(386,408,cy)+A(602,656,cy)+A(852,892,cy)+A(998,1039,cy)+T(629,cy-10,'3. LUT',1)
    o+=wire(COR-.5,IN_,cy,s,'#777',1.2)+grid(PLACE,IN_,cy,s)+balls(COR-.5,IN_,cy,s)+T(IN_,cy+124,'before the LUT',1)+T(IN_,cy+142,'BT.2020 HLG fills the whole cube')
    o+=wire(COR-.5,OUT_,cy,s,'#bbb',1.2,D)+grid(lambda c:PLACE(after(c)),OUT_,cy,s)+balls(PLACE(after(COR)),OUT_,cy,s)+T(OUT_,cy+124,'after the LUT',1)+T(OUT_,cy+142,'BT.709 is smaller; dashed: the cube before')
    cy=520; s=150; Y=yuv(COR,mo); V=view(Y); ref_=np.stack([Y[1],Y[2],Y[0]-.5]); k=[(a,g) for a in (0,1) for g in (1,-1)]
    pick=[next((a,g) for a,g in k if np.allclose(V[r],g*ref_[a])) for r in (0,1)]
    def box(c,m): y=yuv(c,m); q=(y[1],y[2]); return np.stack([pick[0][1]*q[pick[0][0]],pick[1][1]*q[pick[1][0]],y[0]-.5])
    PLACE=lambda c:box(c,mi); cube=COR-.5
    o+='<path d="M0 318H%dM%d 318H%d" stroke="#303030"/>'%(IN_-20,IN_+200,W_)+'<path d="M%d 304V%d" stroke="#9c9c9c" stroke-width="2" marker-end="url(#ar)"/>'%(IN_,cy-118)+T(IN_+12,322,'the same colours, seen in YUV',0,'start')
    o+=HD(350,'YUV LUT')+lat(47,cy,0,0,'YUV 4:2:0','the same picture')+lat(1092,cy,0,0,'YUV 4:2:0','chroma never scaled')+A(100,388,cy)+A(622,640,cy)+A(872,1039,cy)+T(244,cy-10,'no conversion')+T(630,cy-14,'LUT',1)
    o+=wire(cube,IN_,cy,s,'#777',1.2,' stroke-dasharray="2 4"')+wire(PLACE(COR),IN_,cy,s,'#777',1.2)+grid(PLACE,IN_,cy,s)+balls(PLACE(COR),IN_,cy,s)+T(IN_,cy+138,'before the LUT',1)+T(IN_,cy+156,'dotted: all YUV values, the rest is no colour')
    o+=wire(cube,OUT_,cy,s,'#777',1.2,' stroke-dasharray="2 4"')+wire(PLACE(COR),OUT_,cy,s,'#bbb',1.2,D)+grid(lambda c:box(after(c),mi),OUT_,cy,s)+balls(box(after(COR),mi),OUT_,cy,s)+T(OUT_,cy+138,'after the LUT',1)+T(OUT_,cy+156,'BT.709 is smaller; dashed: the box before')
    return o+'</svg>'
LEVEL=.40
def main():
    background(); J={}
    N=9; g=np.linspace(0,1,N); q=np.stack(np.meshgrid(g,g,g,indexing='ij')).reshape(3,-1); r=q[:,q.max(0)>0]; J['rgb']=frame(dots(xy(pqx(r),'2020'),np.ones(r.shape[1],bool)),'CIE diagram with the grid points of an RGB LUT')
    c=rgb(q[0],q[1]-.5,q[2]-.5,'2020'); ok=(c.min(0)>=-1e-9)&(c.max(0)<=1+1e-9); p=xy(pqx(c),'2020');
    J['yuv']=frame(dots(p,ok),'CIE diagram with the grid points of a YUV LUT'); J['n']=dict(points=int(len(ok)),legal=int(ok.sum()),negative=int((c.min(0)<-1e-9).sum()),offplot=int((~np.nan_to_num(inside(*p))&~ok).sum()))
    # what the LUT does: 24 hues, 3 saturations, brightest channel at PQ 40 % (32 cd/m2), below the part where the LUT compresses highlights
    n,_,mi,mo,_=CASES['PQ_to_709']; h=lut(n,mi,mo); hue=np.arange(24)/4; pure=np.stack([np.clip(np.abs((hue+k)%6-3)-1,0,1) for k in (0,4,2)]); M709=np.linalg.inv(toxyz('709'))@toxyz('2020'); o=''; st=[10000*float(pq(np.array([LEVEL]))[0])]
    top=float(pq(np.array([LEVEL]))[0]); inv=lambda l:((.8359375+18.8515625*l**.1593017578125)/(1+18.6875*l**.1593017578125))**78.84375
    for s in (1.,.8,.5):
        lin=top*(1+s*(pure-1)); a=xy(lin,'2020'); out=np.clip(rgb(*ref(h,yuv(inv(np.maximum(lin,0)),mi).astype(np.float32)),mo),0,1); b=xy(out**2.4,'709'); wide=(M709@lin).min(0)<-1e-6; st.append([s,int(wide.sum()),R1(out.min(0)[wide].max() if wide.any() else 0,3)])
        for i in range(24):
            x0,y0,x1,y1=px(a[0,i]),py(a[1,i]),px(b[0,i]),py(b[1,i]); far=np.hypot(x1-x0,y1-y0)>7
            o+=('<path d="M%.1f %.1fL%.1f %.1f" stroke="#fff" stroke-width="1.6" marker-end="url(#aw)"/>'%(x0,y0,x1,y1) if far else '')+'<circle cx="%.1f" cy="%.1f" r="3.2" fill="%s" stroke="#191919"/>'%(x0,y0,'#ff8a3d' if wide[i] else '#fff')
    J['map']=frame('<defs><marker id="aw" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8z" fill="#fff"/></marker></defs>'+o,'CIE diagram, arrows from the colour before to the colour after the LUT'); J['st']=st
    g_=np.linspace(0,1,201); m_=(np.stack(np.meshgrid(g_,g_,g_,indexing='ij')).reshape(3,-1)); e_=np.where(m_<=.5,m_**2/3,(np.exp((m_-.55991073)/.17883277)+.28466892)/12); e_=e_*np.maximum(LUMA@e_,1e-12)**.2/SDRWHITE; l_=np.linalg.inv(TO2020)@e_; J['vol']=dict(cube=R1(100*((l_.min(0)>=0)&(l_.max(0)<=1)).mean(),1),gamut=R1(100*np.linalg.det(TO2020),1)); k_=CASES['BT2020_HLG_to_709']; J['grey75']=R1(100*rgb(*ref(lut(k_[0],k_[2],k_[3]),yuv(np.full((3,1),.75),k_[2]).astype(np.float32)),k_[3])[0,0],1); print(J['vol'],'HLG 75 % grey ->',J['grey75'])
    o_=insrc(rgb(*ref(lut(k_[0],k_[2],k_[3]),yuv(COR,k_[2]).astype(np.float32)),k_[3])); t_=insrc(COR); J['corners']=[[R1(100*v,1) for v in o_[:,i]] for i in range(8)]; print('corners after the LUT',J['corners'],'largest distance to the real BT.709 corner',R1(100*np.abs(o_-t_).max(),1))
    J['flow']=flow(); json.dump(J,open(os.path.join(OUT,'intro.json'),'w')); print(J['n'],st,{k:len(v)//1024 for k,v in J.items() if isinstance(v,str)},'KB')
if __name__=='__main__': main()
