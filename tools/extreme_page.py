"""Builds docs/extreme_values/index.html from work/extreme/*.json (extreme.py, identity_chart.py, extreme_pictures.py). Texts: tools/extreme_text.html"""
import json,os,re
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W=os.path.join(R,'work','extreme'); D=os.path.join(R,'docs','extreme_values')
L=[('PQ_to_709','PQ to BT.709'),('BT2020_HLG_to_709','HLG to BT.709'),('PQ_to_2020SDR','PQ to BT.2020 SDR'),('PQ_to_HLG','PQ to HLG'),('HLG_to_PQ','HLG to PQ'),('709_to_HLG','BT.709 to HLG'),('709_to_PQ','BT.709 to PQ'),('709_to_2020','BT.709 to BT.2020')]
M=[('rgb','RGB way'),('yuv','YuvLut'),('ex','YuvLut, exact=4'),('lim1','1a limit chroma'),('lim2','1b strict, towards grey'),('lim3','1c strict, RGB clip'),('plain','2a plain 65 LUT'),('fit','2b fitted 65 LUT'),('pen','3 penalty in the fit'),('exlim','exact=4 + 1c strict'),('rgblim','RGB way + strict')]
J={c:json.load(open(os.path.join(W,c+'.json'))) for c,_ in L}; I={s:json.load(open(os.path.join(W,'identity_%s.json'%s))) for s in ('420','422')}; P=json.load(open(os.path.join(W,'pictures.json'))); Y=json.load(open(os.path.join(W,'why.json')))
mx=lambda f:max(f(j) for j in J.values()); mean=lambda f:sum(f(j) for j in J.values())/len(J)
def table(head,rows,cls=''):                         # cell: text or (text, class)
    c=lambda x,t='td':'<%s%s>%s</%s>'%(t,' class="%s"'%x[1] if isinstance(x,tuple) else '',x[0] if isinstance(x,tuple) else x,t)
    return '<div class="tw"><table class="%s"><tr>%s</tr>%s</table></div>'%(cls,''.join('<th>%s</th>'%h for h in head),''.join('<tr>%s</tr>'%''.join(c(x) for x in r) for r in rows))
n=lambda v,d=1:('%.*f'%(d,v),'n')
ok=lambda good,t:('<span class="%s">%s</span> %s'%(('ok','&#10003;') if good else ('bad','&#10007;'))+(t,) if 0 else '<span class="%s">%s</span> %s'%('ok' if good else 'bad','&#10003;' if good else '&#10007;',t),'n')
LEG=('inside','surface')
def overview():
    r=[]
    for q,nm in M:
        ex=mx(lambda j:max(j['flat'][s][q]['max'] for s in j['flat'])); ce=mx(lambda j:max(j['flat'][s][q]['d999'] for s in LEG)); ed=mx(lambda j:max(0,j['edges'][q]['bilinear']['max'])); gr=mx(lambda j:j['grey'][q]['ymax'])
        r.append([nm,ok(ex<=1,'%.1f %%'%ex),ok(ed<=1,'%.1f %%'%ed),n(ce),n(gr),n(mean(lambda j:j['scenes']['real'][q]['seen']),2),n(mean(lambda j:j['scenes']['real x1.8'][q]['seen']),2),n(mean(lambda j:j['scenes']['edges'][q]['seen']),2)])
    return table(['way','flat colours: largest excursion','edges and lines: largest excursion','flat legal colours: colour error (99.9 %), % of range','grey: largest error, 10 bit codes','seen on a screen, real frames, dB','the same, saturation x 1.8, dB','the same, edges and lines, dB'],r)
SC=[('real','real frames'),('real x1.8','real, saturation x 1.8'),('EBU chart','EBU chart'),('edges','edges and lines'),('noise 2 px','colour noise, 2 px'),('noise 8 px','colour noise, 8 px')]
def r103(f,z,lim):
    rows=[]
    for q,nm in [('source','source signal'),('ideal','LUT at 4:4:4, subsampled once')]+M:
        rows.append([nm]+[ok(v<=lim,'%.3f %%'%v) for v in (mx(lambda j:j['scenes'][s][q][f][z]) for s,_ in SC)])
    return table(['']+[x for _,x in SC],rows)
def seen(): return table(['']+[x for _,x in SC],[[nm]+[n(mean(lambda j:j['scenes'][s][q]['seen']),2) for s,_ in SC] for q,nm in [('ideal','LUT at 4:4:4, subsampled once')]+M])
UP=[('bilinear','bilinear'),('nearest','nearest (none)'),('bicubic','bicubic'),('lanczos','Lanczos, 3 lobes')]
def ups(): return table(['largest excursion, % of range']+[x for _,x in UP],[[nm]+[ok(v<=1,'%.1f'%v) for v in (mx(lambda j:max(0,j['edges'][q][k]['max'])) for k,_ in UP)] for q,nm in M])
def chart():
    g=lambda s,k,i,v:{r['id']:r for r in I[s][k]['rows']}[i]['values'][v]; res=lambda s,k:', '.join(I[s][k]['summary']['failed']) or 'none'; rows=[]
    for k,nm in (('chart only','chart, no filter'),('RGB','RGB way (Cube, avsresize)'),('limit=0','YuvLut'),('limit=1','YuvLut, limit=1'),('limit=2','YuvLut, limit=2'),('exact','YuvLut, exact=4'),('exact limit=2','YuvLut, exact=4, limit=2')):
        rows.append([nm]+[n(g('420',k,*a),2) for a in (('U3','max_error_codes'),('U6','max_rgb_error_pct'),('K2','dx'),('K2','white_pixels_pct'),('K2','black_pixels_pct'),('K3','max_all_edges'))]+[res('420',k),res('422',k)])
    return table(['neutral LUT, 4:2:0','level error at the squares, codes (U3, max 1)','colour error, % (U6, max 1)','chroma offset, px (K2, max 0.25)','bright pixels at colour edges, % (K2, max 5)','dark pixels at colour edges, % (K2, max 5)','chroma ringing, % (K3, max 10)','failed rows 4:2:0','failed rows 4:2:2'],rows)
def halo():
    c=lambda v:'%.0f / %.0f / %.0f'%tuple(v)
    return table(["R' / G' / B' in %",'2 px left','1 px left','the line','1 px right','2 px right'],[[nm]+[(c(v).replace('-0','0'),'n') for v in Y['halo'][q]] for q,nm in (('truth','LUT at 4:4:4'),('yuv','YuvLut'),('lim3','YuvLut, limit=2'))])
def steep(): return table(['LUT','steepest step between two grid points, % of range','YuvLut: colour error (99.9 %)','with exact=4'],[[nm,n(Y['steep'][c]),n(max(J[c]['flat'][s]['yuv']['d999'] for s in LEG)),n(max(J[c]['flat'][s]['ex']['d999'] for s in LEG))] for c,nm in sorted(L,key=lambda a:-Y['steep'][a[0]])])
E=json.load(open(os.path.join(W,'exact.json')))
def tols():
    rg=lambda v,d=1:'%.*f to %.*f'%(d,min(v),d,max(v)); md=lambda v:sorted(v)[len(v)//2]; r=[]
    for t,nm in (('0','off'),('32','exact=32'),('16','exact=16'),('8','exact=8'),('4','exact=4'),('2','exact=2')):
        q=[E[c][t] for c,_ in L]; r.append([nm,n(max(v['p999'] for v in q)),n(max(v['max'] for v in q))]+[(x,'n') for x in ((rg([v['cells'][0] for v in q],0),rg([v['cells'][1] for v in q],0),rg([v['px'][0] for v in q]),rg([v['px'][1] for v in q])) if t!='0' else ('-',)*4)]+[(rg([md(v['ms']) for v in q],0),'n'),(rg([md(v['ms8']) for v in q]),'n')])
    return table(['','colour error, 99.9 %, % of range','largest error, %','cells that need the cube, luma, %','the same, chroma, %','real luma pixels in them, %','real chroma pixels in them, %','ms per UHD frame, 1 thread','8 threads'],r)
GR=json.load(open(os.path.join(W,'gradients.json')))
def grads():
    g=lambda k,v,z:max(GR[c][k][v][z][0] for c,_ in L)
    return table(['largest step within 4 pixels, 10 bit codes']+[a+b for a in ('similar colours, ','any two colours, ','saturated colours, ') for b in ('luma','chroma')],[[nm]+[n(g(k,v,z)) for k in ('sky','wide','saturated') for z in 'yc'] for v,nm in (('off','YuvLut'),('exact=32','exact=32'),('exact=16','exact=16'),('exact=8','exact=8'),('exact=4','exact=4'))])
def each(): md=lambda v:sorted(v)[len(v)//2]; return table(['LUT','off: largest error, %','ms']+[x for t in (16,8,4) for x in ('exact=%d: error'%t,'ms')],[[nm]+[n(x) for t in ('0','16','8','4') for x in (E[c][t]['max'],md(E[c][t]['ms']))] for c,nm in L])
def grids(): return table(['grid, Y x U x V','points','mean error, % of range','99.9 %','largest'],[['%d x %d x %d'%(a,b,b)+(' (YuvLut)' if (a,b)==(17,49) else ''),('{:,}'.format(a*b*b).replace(',',' '),'n'),n(x,2),n(y),n(z)] for a,b,x,y,z in E['grids']])
FJ=[json.load(open(os.path.join(W,'formats_%s.json'%c))) for c,_ in L]
def formats():
    v=lambda k,f,q,z:max(0,max(j[k][f][q][z] for j in FJ)); c=lambda x:ok(x<=1,'%.1f'%x); rows=[]
    for q,nm in (('ideal','perfect LUT (at 4:4:4, subsampled once)'),('rgb','RGB way'),('yuv','YuvLut'),('ex','YuvLut, exact=4'),('plain','2a plain 65 LUT'),('lim3','1c strict, RGB clip'),('exlim','exact=4 + 1c strict')):
        rows.append([nm]+[c(v('edges',*a)) for a in (('444',q,'max'),('422',q,'cols'),('422',q,'rows'),('420',q,'cols'),('420',q,'rows'))]+[n(v('real',f,q,'share'),3) for f in ('444','422','420')])
    return table(['largest excursion, % of range','4:4:4, all patterns','4:2:2, colours side by side','4:2:2, colours above each other','4:2:0, side by side','4:2:0, above each other','real frames, illegal pixels: 4:4:4, %','4:2:2, %','4:2:0, %'],rows)
IN=json.load(open(os.path.join(W,'intro.json')))
def data():
    o={}
    for c,_ in L:
        j=J[c]; o[c]=dict(flat={s:{q:[v['max'],v['d999'],v['dmax'],v['share']] for q,v in x.items()} for s,x in j['flat'].items()},sat=j['sat'],grey={q:j['grey'][q]['err'][::4] for q in ('yuv','plain','fit')},
          edges={q:dict(pair=j['edges'][q]['pair'],dy=j['edges'][q]['dy']['pair'],geo=j['edges'][q]['bilinear']['geo']) for q in ['ideal']+[a for a,_ in M]})
    return json.dumps(dict(luts=L,methods=M,d=o,col=J[L[0][0]]['edges']['colours'],geo=J[L[0][0]]['edges']['geo'],crop=P['crop'],line=Y['line']),separators=(',',':'))
t=open(os.path.join(R,'tools','extreme_text.html'),encoding='utf8').read()
F=dict(OVERVIEW=overview,R103F=lambda:r103('filt','pref',1.),R103N=lambda:r103('raw','nom',1.),SEEN=seen,UPS=ups,CHART=chart,DATA=data,HALO=halo,STEEP=steep,TOLS=tols,GRIDS=grids,FORMATS=formats,GRADS=grads,EACH=each,FLOW=lambda:IN['flow'],VOL=lambda:'%.0f'%IN['vol']['cube'],CIERGB=lambda:IN['rgb'],CIEYUV=lambda:IN['yuv'],CIEMAP=lambda:IN['map'],NPOINTS=lambda:str(IN['n']['points']),NLEGAL=lambda:str(IN['n']['legal']))
t=re.sub(r'\{\{(\w+)\}\}',lambda m:F[m[1]](),t); os.makedirs(D,exist_ok=True); open(os.path.join(D,'index.html'),'w',encoding='utf8',newline='\n').write(t); print(len(t)//1024,'KB')
if __name__=='__main__': print(re.sub('<[^>]+>',' ',overview().replace('</tr>','\n')))
