# 글자 그리기 공용: 8배 표본 → 넓이 평균(AA), 부호 뒤 공백 제거(부호 폭에 작은 여백), 줄바꿈, 테두리
import re,numpy as np,cv2,functools
from PIL import Image,ImageDraw,ImageFont
FD='C:/claude/utils/font/nanum-gothic/'; B=FD+'NanumGothicBold.ttf'; XB=FD+'NanumGothicExtraBold.ttf'; S=8
P=re.escape(',.!?:;)]}\'"~、。，．！？：；）］｝」』】〉》”’…‥・·～〜')
PAD={',':.10,'.':.10,'?':.10,'!':.10,'…':.10,':':.12,')':.08,'"':.06,'」':.0,'・':0}
def squeeze(t): return re.sub('(['+P+'])[ 　](?![ 　])',r'\1',t)
def fixq(t):
    "여는 따옴표 앞 공백은 남기고, 닫는 부호 뒤만 지움(ASCII 따옴표는 짝으로 셈)"
    o='';q=0;i=0
    while i<len(t):
        c=t[i]
        if c=='"': q^=1
        o+=c
        if re.match('['+P+']',c) and not(c=='"' and q) and i+1<len(t) and t[i+1]==' ' and t[i+2:i+3]!=' ': i+=1
        i+=1
    return o
@functools.lru_cache(None)
def font(f,z): return ImageFont.truetype(f,round(z*S))
def adv(c,f,z,trk=0):
    if c=='―': return z*.95
    w=font(f,z).getlength(c)/S
    if c==' ': w=z*.30
    return w+PAD.get(c,0)*z+trk
def width(t,f,z,trk=0): return sum(adv(c,f,z,trk) for c in t)
NOHEAD=set(',.!?:;)」』…・”’')
def wrap(t,f,z,W,trk=0,balance=True):
    "낱말 단위 줄바꿈. 부호 뒤도 끊을 수 있음. balance = 줄 수를 유지하면서 폭을 고르게"
    def cut(p,W):
        U=re.findall(r' ?[^ ]*?[,.!?…」)]+(?![,.!?…」)"])| ?[^ ]+|"',p); L=[];cur=''
        # 따옴표 등은 앞 조각에 붙임
        V=[]
        for u in U:
            if V and not u.startswith(' ') and (u[0] in NOHEAD or len(u)<=2 or u[0]=='"' and V[-1].count('"')%2): V[-1]+=u
            else: V.append(u)
        for u in V:
            if cur and width(cur+u,f,z,trk)>W: L.append(cur); cur=u.lstrip()
            else: cur+=u
        return L+[cur] if cur.strip() or not L else L
    R=[]
    for p in t.split('/'):
        p=p.strip()
        if not p: R.append(''); continue
        L=cut(p,W)
        if balance=='tail' and len(L)>1 and width(L[-1],f,z,trk)<W*.38:
            for w in np.arange(W,W*.8,-2):
                Q=cut(p,w)
                if len(Q)>len(L): break
                if width(Q[-1],f,z,trk)>=W*.38: L=Q; break
        elif balance is True and len(L)>1:
            lo=W*.45
            for w in np.arange(lo,W,3):
                Q=cut(p,w)
                if len(Q)==len(L) and max(width(q,f,z,trk) for q in Q)<=W: L=Q; break
        R+=L
    return R
def alpha(L,f,z,H,W,sl=0,trk=0,sw=0,ss=S):
    "L = [(글, x, 가운데 y, 정렬)] → 화소별 덮은 넓이(0~1). sl = 기울기"
    im=Image.new('L',(W*S,H*S)); 
    for t,x,y,al in L:
        w=width(t,f,z,trk); x0=x-(w/2 if al=='c' else w if al=='r' else 0); h=int(z*S*2); o=Image.new('L',(int((w+z*2)*S),h)); d=ImageDraw.Draw(o); px=z*S
        i=0
        while i<len(t):
            c=t[i]
            if c=='―':
                j=i
                while j<len(t) and t[j]=='―': j+=1
                a=(j-i)*adv('―',f,z)*S; d.rectangle([px+.15*z*S,h/2-.5*S,px+a,h/2+.5*S-1],fill=255); px+=a; i=j; continue
            d.text((px,h/2+.36*z*S),c,font=font(f,z),fill=255,anchor='ls',stroke_width=round(sw*S),stroke_fill=255); px+=adv(c,f,z,trk)*S; i+=1
        if sl: o=o.transform(o.size,Image.AFFINE,(1,sl,-sl*h/2,0,1,0),Image.BICUBIC)
        im.paste(255,(round((x0-z)*S),round(y*S-h/2)),o)
    a=np.asarray(im,'f4')/255; return a.reshape(H,S,W,S).mean((1,3))
def over(bg,a,col,edge=0,soft=.6,ecol=(0,0,0),k=1.0,dx=0,dy=0):
    "테두리(edge px, 부드럽게) 깔고 글자 올리기"
    o=bg.astype('f4')
    if edge:
        m=np.minimum(a*1.6,1); r=int(np.ceil(edge)); Y,X=np.mgrid[-r:r+1,-r:r+1]; D=np.zeros_like(a)
        for y,x in zip(Y.ravel(),X.ravel()):
            q=np.clip(edge+.5-np.hypot(y,x),0,1)
            if q>0: D=np.maximum(D,q*np.roll(m,(y+dy,x+dx),(0,1)))
        if soft: D=np.maximum(D,cv2.GaussianBlur(D,(0,0),soft))
        D=np.clip(D*k,0,1)[...,None]; o=o*(1-D)+np.array(ecol,'f4')*D
    A=a[...,None]; return (o*(1-A)+np.array(col,'f4')*A).clip(0,255)
def load(p):
    R={}
    for l in open(p,encoding='utf8'):
        l=l.rstrip('\n')
        if l.strip(): k,t=l.split(' ',1); assert k not in R,k; R[k]=fixq(t)
    return R
def q15(rgb): return np.clip(np.round(rgb*31/255),0,31).astype(int)
