# 메뉴·설명 화면 + SAYING·FLASH 머리말 + 책 쪽 → work/kr/menu.pkl, work/kr/page.pkl
import sys,json,pickle,numpy as np,cv2;sys.path.insert(0,'tools');import draw as D,iso,page
from PIL import Image
im=lambda k:np.array(Image.open(f'work/img/{k}.png').convert('RGB'))
V=np.load('work/menuv.npz'); BASE={'M':V['TOPMENU_MAIN_MAN'][1].astype('f4'),'E':V['TOPMENU_MAIN_SF'][1].astype('f4')}
def tmask(a,r,th=165):
    x0,y0,x1,y1=r; g=a.astype(int); m=np.zeros(g.shape[:2],'u1'); q=(g.min(2)>=th); m[y0:y1,x0:x1]=q[y0:y1,x0:x1]
    g=cv2.dilate(m,np.ones((4,4),'u1'),anchor=(1,1)); g|=np.roll(np.roll(cv2.dilate(m,np.ones((3,3),'u1')),2,0),2,1); k=np.zeros_like(g); k[y0:y1,x0:x1]=g[y0:y1,x0:x1]; return k>0
def wipe(a,r,base,full=False):
    "글자 가림 → 빈 판을 이 자리 밝기에 1차식으로 맞춰 채움"
    x0,y0,x1,y1=r; m=tmask(a,r); s=(slice(y0,y1),slice(x0,x1)); ok=~m[s]; o=a.astype('f4').copy()
    for c in range(3):
        X=np.stack([base[s][...,c][ok],np.ones(ok.sum())],1); w,*_=np.linalg.lstsq(X,a[s][...,c][ok].astype('f4'),rcond=None); w[0]=np.clip(w[0],0,1.2); w[1]=np.median(a[s][...,c][ok]-w[0]*X[:,0]); o[s][...,c][m[s]]=(base[s][...,c]*w[0]+w[1])[m[s]]
    if full:
        # 문단 자리는 통째로: 맞춘 빈 판 + 안 가린 화소와의 느린 차이
        big=cv2.dilate(m.astype('u1'),np.ones((5,5),'u1'))>0; F=np.zeros((y1-y0,x1-x0,3),'f4'); w8=(~big[s]).astype('f4')
        for c in range(3):
            X=np.stack([base[s][...,c][~big[s]],np.ones((~big[s]).sum())],1); w,*_=np.linalg.lstsq(X,a[s][...,c][~big[s]].astype('f4'),rcond=None); F[...,c]=base[s][...,c]*w[0]+w[1]
        d=(a[s]-F)*w8[...,None]; F+=np.stack([cv2.GaussianBlur(d[...,c],(0,0),7) for c in range(3)],2)/np.maximum(cv2.GaussianBlur(w8,(0,0),7),.05)[...,None]; e=np.zeros(w8.shape,'f4'); e[3:-3,3:-3]=1; e=np.maximum(cv2.GaussianBlur(e,(0,0),1.5),m[s])[...,None]; o[s]=F*e+a[s]*(1-e)
    return o.clip(0,255)
def put(a,L,z,sl=.2,sw=.2,sh=True):
    al=D.alpha(L,D.B,z,224,320,sl=sl,sw=sw); 
    if sh:
        d=np.roll(np.roll(al,2,0),2,1); d=np.maximum(d,cv2.GaussianBlur(d,(0,0),.8))[...,None]*.85; a=a*(1-d)
    return D.over(a,al,(255,255,255),.6,.4,k=.7)
def para(items,x,ind,y,P,z,W):
    "items = [(머리, 글)]"
    L=[]
    for h,t in items:
        L.append((h,x,y,'l'))
        for l in D.wrap(D.fixq(t),D.B,z,W,balance='tail'): 
            assert D.width(l,D.B,z)<=W,(l,D.width(l,D.B,z)); L.append((l,x+ind,y,'l')); y+=P
    return L
def rocks(a,m):
    "돌밭: 원문 글자·그림자에 걸친 돌은 통째로 지우고 빈 바탕(원본의 돌 없는 자리 결)으로, 안 걸친 돌은 그대로"
    m=cv2.dilate(m.astype('u1'),np.ones((5,5),'u1'))>0; r=((a.max(2)>34)|m).astype('u1'); r=cv2.morphologyEx(r,cv2.MORPH_CLOSE,np.ones((2,2),'u1')); n,l=cv2.connectedComponents((r&~m).astype('u1'),connectivity=8); near=cv2.dilate(m.astype('u1'),np.ones((3,3),'u1'))>0
    kill=np.isin(l,np.setdiff1d(np.unique(l[near]),[0]))|m; out=cv2.dilate(kill.astype('u1'),np.ones((3,3),'u1'))>0; keep=(r>0)&~kill; out&=~keep; dark=a[a.max(2)<20]; o=a.copy(); o[out]=np.median(dark,0); return o
def menu():
    o={}; M=BASE['M']
    def go(k,rs,base,Ls):
        a=im('TOPMENU/'+k+'.PCC').astype('f4')
        for r in rs: a=wipe(a.round().astype('u1'),r,base,(r[2]-r[0])>200)
        for L,z in Ls: a=put(a,L,z)
        o['TOPMENU/'+k+'.PCC']=np.round(a).astype('u1')
    go('ST_MAN',[(36,54,278,107),(94,172,226,193)],M,[(para([('◆','조작 방법을 해설합니다./알고 싶은 항목에 커서를 맞추고/A 버튼을 눌러 주세요.')],40,15,63,17,14.5,215),14.5),([('각 버튼의 기능',160,183,'c')],14.5)])
    nx,first=[('다음 페이지로',160,181,'c')],[('첫 페이지로',160,181,'c')]; box=(113,172,208,193)
    for k,n,t,b in (('M_BOOK1','1/','고른 책에 커서를 맞추고/A 버튼을 누릅니다.',nx),('M_BOOK2','2/','방향키 좌우로 페이지를 고릅니다. A 버튼을 누르면 동영상 재생, B 버튼으로 책을 닫습니다.',nx),('M_BOOK3','3/','B 버튼으로 인터뷰를 중지합니다. 마크가 있는 곳에서 START 버튼을 누르면 주석이 표시됩니다.',first),('M_SAY1','1/','고른 책에 커서를 맞추고/A 버튼을 누릅니다.',nx),('M_SAY2','2/','B 버튼으로 동영상 재생을 중지합니다. ※이미지 영상 중에 A를 누르면 그 말이 나오는 장면을 재생합니다(SAYING).',first)):
        go(k,[(44,99,292,169),box],M,[([(l if i else n.strip('/')+'/',)+(x,y,al) for i,(l,x,y,al) in enumerate(para([(n,t)],48,18,108,15.5,14.2,212))],14.2),(b,14)])
    B=[(182,27,294,54),(182,59,294,86),(182,91,294,118),(182,123,294,150),(182,155,294,182)]; bt=[(t,238,y,'c') for t,y in zip(('A, C 버튼','B 버튼','L(R) 버튼','START 버튼','방향키'),(40,71.5,104,135,167.5))]
    bt=[(D.fixq(t),x,y,a) for t,x,y,a in bt]
    X=[[('◆','기능을 확인할 항목에 커서를 맞추고 A 버튼을 눌러 주세요.')],[('◆','항목 결정'),('◆','동영상 재생 시작')],[('◆','항목 취소'),('◆','동영상 재생 중지'),('◆','책 닫기')],[('◆','페이지를 왼쪽/(오른쪽)으로 넘기기')],[('◆','동영상 일시 정지/(주석 표시)')],[('◆','커서 이동'),('◆','페이지를 왼쪽/(오른쪽)으로 넘기기')]]
    for i,it in enumerate(X):
        L=para(it,30,14,0,15.5,13.6,128); n=max(l[2] for l in L)/15.5+1; y=152.5-(n-1)*15.5/2; L=[(t,x,yy+y,a) for t,x,yy,a in L]
        go(f'M_BUT{i+1}',B+[(29,123,172,182)],M,[(bt,14),(L,13.6)])
    go('ST_EARTH',[(45,53,279,141),(131,164,190,186)],BASE['E'],[(para([('◆','「재생」에 커서를 맞추고/A 버튼을 누르면 스태프 롤이 시작됩니다.'),('◆','도중에 멈추려면 B 버튼을 눌러 주세요.')],47,15,62,17,14.3,205),14.3),([('재생',160,175,'c')],15)])
    import pages
    Q=D.load('data/q.txt'); O=json.load(open('work/O.json'))+json.load(open('work/S.json'))
    for n,y,k in (('S870102',44,0),('FCOMMENT',62,1)):
        kk=[x for x in O if n in x][0]; a=im(kk); m=tmask(a,(36,34,290,186),150); m=cv2.dilate(m.astype('u1'),np.ones((3,3),'u1'))>0; b=pages.tex(a,m) if not k else rocks(a,m); L=D.wrap(Q[n],D.B,14.6,236,balance='tail'); print(n,len(L)); y=y+(8*19-len(L)*19)/2*(not k); al=D.alpha([(l,42,y+i*19,'l') for i,l in enumerate(L)],D.B,14.6,224,320,sl=.2,sw=.2); o[kk]=np.round(D.over(b,al,(255,255,255),1.5,.7)).astype('u1')
    pickle.dump(o,open('work/kr/menu.pkl','wb')); return o
def book():
    d=iso.Disc(); R=json.load(open('work/pageR.json')); T=D.load('data/p.txt'); S=np.stack([np.hstack(page.split(d.get(k))) for k in R]).astype(int); c=np.stack([S&31,S>>5&31,S>>10&31],3); q=np.sort(c.sum(3)*64+np.arange(len(c))[:,None,None],0)[int(len(c)*.93)]%64 if 0 else np.argsort(c.sum(3),0,kind='stable')[int(len(c)*.93)]; md=np.take_along_axis(c,q[None,...,None],0)[0].astype(float); o={}
    diff=np.abs(c-md).max(3); print('책 쪽: 글자 밖 다른 화소 평균',[(k[-11:-4],int(v)) for k,v in zip(R,(diff[:,150:186,130:]>1).sum((1,2))) if v>30][:9])
    col=np.sort(c[:,45:140,20:130].reshape(-1,3).sum(1))[200]; bad=[]
    for i,k in enumerate(R):
        n=k[-11:-4]; a=c[i].astype('f4')*255/31; auto=n not in T; bg=md*255/31; reg=np.zeros(a.shape[:2],bool); reg[42:186,14:142]=1; a[reg]=bg[reg]; z=13.6
        if auto: y='19'+n[1:3]; L=[(l,21,55+20*j,'l') for j,l in enumerate((y+'년 퍼스널','토크 전체를','연속 재생합니다.'))]; L2=[('A',23,135,'l'),('B',21+D.width('(재생 중 ',D.B,z),155,'l')]; L+=[('-재생 시작',23+D.width('A',D.B,z)+1,135,'l'),('(재생 중 ',21,155,'l'),('로 중지)',21+D.width('(재생 중 B',D.B,z)+1,155,'l')]
        else:
            ln=D.wrap(T[n],D.B,z,116,balance='tail'); L=[(l,21,55+20*j,'l') for j,l in enumerate(ln)]; L2=[]
            if len(ln)>7 or max(D.width(l,D.B,z) for l in ln)>118: bad.append((n,ln))
        a=D.over(a,D.alpha(L,D.B,z,196,144,sl=.2,sw=.15),(41,33,8))
        if L2: a=D.over(a,D.alpha(L2,D.XB,z,196,144,sl=.2),(16,16,222))
        v=np.round(a.clip(0,255)*31/255).astype(int); h=S[i]&0x8000; w=np.where(reg,v[...,0]|v[...,1]<<5|v[...,2]<<10|h,S[i]).astype('>u2'); o[k]=b''.join(w[:,x0:x1].tobytes() for x0,x1 in [(0,32)]+[(32+16*j,48+16*j) for j in range(7)]); assert len(o[k])==56448
    print('책 쪽',len(o),'넘침',bad); pickle.dump(o,open('work/kr/page.pkl','wb')); return o
if __name__=='__main__':
    o=menu(); K=list(o); W=Image.new('RGB',(5*384,3*269))
    for i,k in enumerate(K): W.paste(Image.fromarray(o[k]).resize((384,269),3),(i%5*384,i//5*269))
    W.save('work/t4.png'); p=book(); K=list(p); W=Image.new('RGB',(10*190,3*260))
    for i,k in enumerate(K[::3]): W.paste(Image.fromarray(page.rgb(np.hstack(page.split(p[k])))).resize((190,258),3),(i%10*190,i//10*260))
    W.save('work/t5.png')
