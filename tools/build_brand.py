"""Builds the PokéVault Prism brand files in docs/assets: wordmark.svg, logo.svg, icon.svg and the PNG icons.

Needs: pip install shapely fonttools brotli pillow playwright, and the Passion One Black font
(npm i @fontsource/passion-one, file passion-one-latin-900-normal.woff2; SIL Open Font License).

    python tools/build_brand.py path/to/passion-one-latin-900-normal.woff2
"""
import colorsys,io,math,random,sys
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen
from shapely.geometry import Polygon,Point,box
from shapely.ops import unary_union
from shapely import affinity as A

OUT=str(Path(__file__).resolve().parent.parent/'docs'/'assets')+'/'
INK='#120a24'

def glyph(f,ch,seg=10):
    gs=f.getGlyphSet();g=f.getBestCmap()[ord(ch)];p=DecomposingRecordingPen(gs);gs[g].draw(p);rings=[];cur=[]
    for op,a in p.value:
        if op=='moveTo':cur=[a[0]]
        elif op=='lineTo':cur.append(a[0])
        elif op=='qCurveTo':
            pts=list(a)
            if pts[-1] is None:
                pts=pts[:-1];m=((pts[-1][0]+pts[0][0])/2,(pts[-1][1]+pts[0][1])/2);cur=[m];pts.append(m)
            s=cur[-1]
            for i in range(len(pts)-1):
                c=pts[i];e=pts[i+1] if i==len(pts)-2 else ((pts[i][0]+pts[i+1][0])/2,(pts[i][1]+pts[i+1][1])/2)
                for t in range(1,seg+1):
                    t/=seg;cur.append(((1-t)**2*s[0]+2*t*(1-t)*c[0]+t*t*e[0],(1-t)**2*s[1]+2*t*(1-t)*c[1]+t*t*e[1]))
                s=e
        elif op=='curveTo':
            s=cur[-1];b,c,e=a
            for t in range(1,seg+1):
                t/=seg;u=1-t;cur.append(tuple(u**3*s[i]+3*u*u*t*b[i]+3*u*t*t*c[i]+t**3*e[i] for i in(0,1)))
        elif op in('closePath','endPath'):
            if len(cur)>2:rings.append(cur)
            cur=[]
    out=Polygon()
    for r in rings:out=out.symmetric_difference(Polygon(r).buffer(0))
    return A.scale(out,1,-1,origin=(0,0)),gs[g].width


def word(txt,f,size,track=0,fn=None):
    """List of letter shapes on baseline y=0, starting at x=0."""
    k=size/f['head'].unitsPerEm;x=0;L=[]
    for i,ch in enumerate(txt):
        g,w=glyph(f,ch);g=A.translate(A.scale(g,k,k,origin=(0,0)),x,0);L.append(g);x+=w*k+track
    return L,x-track


def path(g,tol=.35):
    if g.is_empty:return ''
    g=g.simplify(tol);ps=[g] if isinstance(g,Polygon) else [q for q in getattr(g,'geoms',[]) if isinstance(q,Polygon)]
    f=lambda v:('%.1f'%v).rstrip('0').rstrip('.')
    r=lambda c:'M'+'L'.join(f(x)+','+f(y) for x,y in list(c)[:-1])+'Z'
    return ''.join(r(p.exterior.coords)+''.join(r(h.coords) for h in p.interiors) for p in ps if p.area>1.5)


def P(g,fill,extra=''):
    d=path(g);return f'<path d="{d}" fill="{fill}" {extra}/>' if d else ''


def grow(g,d,sharp=True):return g.buffer(d,join_style=2 if sharp else 1,mitre_limit=2.6)


def pol(cx,cy,r,a):a=math.radians(a);return(cx+r*math.cos(a),cy+r*math.sin(a))


def star(cx,cy,R,r,n,rot=0,jit=0,rnd=None):
    rnd=rnd or random.Random(1);return Polygon([pol(cx,cy,(R*(1-jit*rnd.random()) if i%2==0 else r),rot+i*180/n) for i in range(2*n)])


def fit(txt,f,w,h=None,track=0,skew=0):
    L,_=word(txt,f,200,track);U=unary_union(L);a,b,c,d=U.bounds;sx=w/(c-a);sy=(h/(d-b)) if h else sx
    out=[]
    for g in L:
        g=A.scale(A.translate(g,-(a+c)/2,-d),sx,sy,origin=(0,0))
        if skew:g=A.skew(g,xs=-skew,origin=(0,0))
        out.append(g)
    return out          # centred on x=0, sitting on y=0


def mv(L,x,y):return [A.translate(g,x,y) for g in L]


def bevel(U,d=4):      # light edge above/left, dark edge below/right
    inner=U.buffer(-d,join_style=2);ring=U.difference(inner);hi=ring.intersection(A.translate(ring,0,0)).difference(A.translate(U,d*.9,d*.9));lo=ring.difference(A.translate(U,-d*.9,-d*.9));return hi,lo


def rays(cx,cy,R,n,w,rnd,fill,op=1,r0=0):
    s=unary_union([Polygon([pol(cx,cy,r0,a),pol(cx,cy,R*rnd.uniform(.7,1),a-w*rnd.uniform(.3,1)),pol(cx,cy,R*rnd.uniform(.7,1),a+w*rnd.uniform(.3,1))]) for a in [i*360/n+rnd.uniform(-4,4) for i in range(n)]]);return P(s,fill,f'opacity="{op}"')


def facets(U,step,seed,hue,lights=(.5,.58,.68,.8),j=.34,tol=.3):
    rnd=random.Random(seed);x0,y0,x1,y1=U.bounds;nx=int((x1-x0)/step)+3;ny=int((y1-y0)/step)+3
    G={(i,k):(x0-step+i*step+rnd.uniform(-j,j)*step,y0-step+k*step+rnd.uniform(-j,j)*step) for i in range(nx+1) for k in range(ny+1)};o=''
    by={}
    for i in range(nx):
        for k in range(ny):
            q=[G[i,k],G[i+1,k],G[i+1,k+1],G[i,k+1]]
            for t in ([(0,1,2),(0,2,3)] if rnd.random()<.5 else [(0,1,3),(1,2,3)]):
                g=Polygon([q[a] for a in t]).buffer(.35,join_style=2).intersection(U)
                if g.is_empty:continue
                cx=sum(q[a][0] for a in t)/3;cy=sum(q[a][1] for a in t)/3;h=(hue((cx-x0)/(x1-x0),(cy-y0)/(y1-y0))+rnd.uniform(-.025,.025))%1;l=rnd.choice(lights)
                r,g_,b=colorsys.hls_to_rgb(h,l,.95);c='#%02x%02x%02x'%(int(r*255),int(g_*255),int(b*255));o+=P(g,c)
    return o
def svg(vb,body,label='PokéVault',extra=''):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" role="img" aria-label="{label}">{extra}{body}</svg>\n'
def star4(x,y,s):return P(star(x,y,s,s*.16,4),'#fff')
f=TTFont(sys.argv[1])
def extrude(g,dx,dy):
    """True sweep of a shape along a vector, so slanted sides are straight."""
    out=[g,A.translate(g,dx,dy)]
    for p in ([g] if isinstance(g,Polygon) else g.geoms):
        for rg in [p.exterior,*p.interiors]:
            c=list(rg.coords)
            for a,b in zip(c,c[1:]):
                q=Polygon([a,b,(b[0]+dx,b[1]+dy),(a[0]+dx,a[1]+dy)])
                if q.area>1e-6:out.append(q.buffer(.01))
    return unary_union(out).buffer(.2).buffer(-.2)
def build(U,ex,step,seed,hue,ink=13,key=5,thin=3,bev=5,lights=(.5,.58,.68,.8)):
    hi,lo=bevel(U,bev);return P(grow(ex,ink),INK)+P(grow(ex,key),'#ffffff')+P(ex,'#2b1a66')+P(grow(U,thin),INK)+facets(U,step,seed,hue,lights)+P(hi,'#fff','opacity=".92"')+P(lo,'#2b1a66','opacity=".4"')
def vb(g,pad):x0,y0,x1,y1=g.bounds;return f'{x0-pad:.0f} {y0-pad:.0f} {x1-x0+2*pad:.0f} {y1-y0+2*pad:.0f}'
# one line, for the header: bare crystal letters, open spacing, no outline, so it stays crisp at 24px
L=fit('POKÉVAULT',f,900,None,16,7);U=unary_union(L);hue=lambda x,y:.42+.46*x+.02*y
b=facets(U,62,11,hue,(.62,.68,.74,.82),.3)+P(U.difference(A.translate(U,0,5)),'#fff','opacity=".55"')
open(OUT+'wordmark.svg','w').write(svg(vb(U,2),b))
# stacked, as chosen
T=mv(fit('POKÉ',f,520,150,4,8),-60,-34);B=mv(fit('VAULT',f,800,226,2,8),0,206);U=unary_union(T+B);ex=extrude(grow(U,3),14,20)
b=build(U,ex,58,21,lambda x,y:.34+.5*x+.13*y)+''.join(star4(*s) for s in((-300,-150,34),(330,30,42),(120,-176,26),(-390,140,24)))
open(OUT+'logo.svg','w').write(svg(vb(grow(ex,13),26),b))
# app icon: the crystal V
V=Polygon([(-176,-150),(-52,-150),(6,42),(64,-150),(182,-150),(72,150),(-66,150)]).buffer(-5,join_style=2).buffer(5,join_style=1);ex=extrude(grow(V,4),11,15);c=grow(ex,16);x0,y0,x1,y1=c.bounds;dx,dy=256-(x0+x1)/2,256-(y0+y1)/2;V=A.translate(V,dx,dy);ex=A.translate(ex,dx,dy)
bg='<defs><radialGradient id="g" cx=".5" cy=".46" r=".75"><stop stop-color="#262f63"/><stop offset=".55" stop-color="#131a35"/><stop offset="1" stop-color="#0b0e14"/></radialGradient></defs><rect width="512" height="512" fill="url(#g)"/>'
rn=random.Random(2);bg+=rays(256,256,360,22,3.2,rn,'#8fb4ff',.10,70)
b=P(grow(ex,20),INK)+P(grow(ex,11),'#ffffff')+P(ex,'#2b1a66')+P(grow(V,4),INK)+facets(V,82,12,lambda x,y:.42+.40*x+.12*y)+P(bevel(V,8)[0],'#fff','opacity=".92"')+P(bevel(V,8)[1],'#2b1a66','opacity=".35"')+star4(374,150,40)
open(OUT+'icon.svg','w').write(svg('0 0 512 512',b,'PokéVault',bg))
from playwright.sync_api import sync_playwright
from PIL import Image
with sync_playwright() as p:
    page=p.chromium.launch().new_page(viewport={'width':512,'height':512},device_scale_factor=2);page.set_content('<style>body{margin:0}svg{display:block;width:512px}</style>'+open(OUT+'icon.svg').read());shot=Image.open(io.BytesIO(page.screenshot())).convert('RGB')
for n,size in(('icon-512',512),('icon-192',192),('apple-touch-icon',180)):shot.resize((size,size),Image.LANCZOS).quantize(192,dither=0).save(OUT+n+'.png',optimize=True)
