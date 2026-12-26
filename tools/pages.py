# 해설(파란 판)·머리말·어록·플래시·책 쪽 그리기 → work/kr/*.npy (이름→그림 사전)
import sys,json,re,os,glob,collections,pickle,numpy as np;sys.path.insert(0,'tools');import draw as D,iso,page
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
num=lambda k:re.sub(r'^\d_','',k.split('/')[-1]).split('.')[0]
im=lambda k:np.array(Image.open(f'work/img/{k}.png').convert('RGB'))
rep=[]
def chk(n,L,z,W,H,pitch,f=D.B):
    w=max(D.width(l,f,z) for l in L)
    if w>W+.5 or len(L)*pitch>H+.5: rep.append((n,len(L),round(w)))
def com(a):
    n,t,bg=a; Z=14.6; L=D.wrap(t,D.B,Z,244,balance='tail'); P=16 if len(L)<=10 else 15; chk(n,L,Z,244,170,P)
    y=105-(len(L)-1)*P/2; al=D.alpha([(l,43,y+i*P,'l') for i,l in enumerate(L)],D.B,Z,224,320,sw=.17); return n,np.round(D.over(bg,al,(255,255,255))).astype('u1'),len(L),rep[:]
def intro(a):
    n,t,bg,y0,x0,W,P,Z,H=a; L=D.wrap(t,D.B,Z,W,balance='tail'); P=P if len(L)<9 else 18.3; y0=y0 if len(L)<9 else 23; chk(n,L,Z,W,H,P); al=D.alpha([(l,x0,y0+i*P,'l') for i,l in enumerate(L)],D.B,Z,224,320,sl=.2,sw=.2); return n,np.round(D.over(bg,al,(255,255,255),1.5,.7)).astype('u1'),len(L),rep[:]
def cen(a):
    n,t,bg,P,Z,edge,yc=a; L=t.split('/'); w=max(D.width(l,D.B,Z) for l in L); z=Z*min(1,300/w); chk(n,L,z,300,190,P)
    al=D.alpha([(l,160,yc-(len(L)-1)*P/2+i*P,'c') for i,l in enumerate(L)],D.B,z,224,320,sw=.2); return n,np.round(D.over(bg,al,(255,255,255),edge,.7)).astype('u1'),len(L),rep[:]
def tex(b,m):
    "메울 자리: 낮은 결은 둘레에서, 잔결은 같은 그림의 다른 자리에서"
    cv=D.cv2; lo=cv.inpaint(b,cv.dilate(m.astype('u1'),np.ones((3,3),'u1')),3,cv.INPAINT_TELEA).astype('f4'); lf=cv.GaussianBlur(lo,(0,0),6); hf=b-cv.GaussianBlur(lo,(0,0),6); o=b.astype('f4'); need=m.copy(); ok=~cv.dilate(m.astype('u1'),np.ones((3,3),'u1')).astype(bool); ok[175:216,250:310]=0
    for dy,dx in ((31,0),(0,37),(-31,0),(0,-37),(43,29),(-43,29),(57,-23),(-57,-23),(71,11),(-71,11),(89,0),(-89,0),(11,97),(-13,-101),(100,60),(-100,-60)):
        g=need&np.roll(ok,(dy,dx),(0,1)); o[g]=(lf+np.roll(hf,(dy,dx),(0,1)))[g]; need&=~g
    o[need]=lo[need]; print('  남은 메움',int(need.sum())); return o.clip(0,255).astype('u1')
def main():
    J=[];out={}
    T={}
    for i in range(7): T.update(D.load(f'data/c{i}.txt'))
    C=json.load(open('work/C.json')); K={num(k).lstrip('C'):k for k in C if '/E_' not in k and not re.search(r'\d_E_',k)}
    blue=[k for n,k in K.items() if num(k)[0]=='C']; intr=[k for k in K.values() if num(k)[0]!='C']; assert len(K)==278,len(K)
    S=np.stack([im(k) for k in blue]); bg=np.median(S,0); 
    # 파란 판 안은 민무늬 한 색
    blu=np.median(bg[40:180,60:260].reshape(-1,3),0); ins=(np.abs(bg-blu).max(2)<14); bg[ins]=blu; bg[34:192,36:284]=blu; Image.fromarray(bg.astype('u1')).save('work/bg_blue.png'); print('해설 판 색',blu,'장',len(blue))
    for k in blue: n=num(k).lstrip('C'); J.append((com,(k,T[n],bg)))
    Y=collections.defaultdict(list)
    for k in intr: Y[num(k)[:2]].append(k)
    for y,ks in Y.items():
        S=np.stack([im(k) for k in ks]).astype(int); s=S.sum(3); 
        # 글자(흰+검은 테두리)를 뺀 값들의 가운데
        md=np.median(S,0); lo=S.max(3)<12; hi=S.min(3)>105; bad=np.stack([D.cv2.dilate((h).astype('u1'),np.ones((7,7),'u1'))>0 for h in hi]); V=np.ma.masked_array(S,np.repeat(bad[...,None],3,3)); g=np.ma.median(V,0); m=np.ma.getmaskarray(g).any(2); b=g.filled(0).astype('u1'); 
        if m.any(): b=tex(b,m)
        print(y,'머리말',len(ks),'메움',int(m.sum())); Image.fromarray(b).save(f'work/bg_{y}.png')
        for k in ks:
            q=b.copy(); a=im(k); q[183:212,255:305]=a[183:212,255:305]; t=T[num(k)]; J.append((intro,(k,t,q,29,25,268,20,15.4,170)))
    Q=D.load('data/q.txt'); SS=json.load(open('work/S.json')); O=json.load(open('work/O.json'))
    for k in SS+O:
        n=num(k)
        if n in Q and n not in('S870102','FCOMMENT'): J.append((cen,(k,Q[n],np.zeros((224,320,3)),22,15.4,0,113)))
    fl=np.load('work/flash.npy'); FT=D.load('data/f.txt')
    G=[(0,23),(23,44),(44,57),(57,86)]
    for a,b in G:
        S=fl[a:b].astype(int); hi=S.min(3)>120; r=np.zeros_like(hi); r[:,55:178,8:312]=1; bad=np.stack([D.cv2.dilate((h&q).astype('u1'),np.ones((7,7),'u1'))>0 for h,q in zip(hi,r)]); 
        star=np.zeros(hi.shape[1:],bool); star[108:152,62:120]=1; 
        g=np.median(S,0); z=np.sort(S,0)[int((b-a)*.22)]; w=np.zeros(hi.shape[1:],bool); w[55:180,20:300]=1; w[118:150,66:114]=0; g[w]=z[w]; g=g.astype('u1'); Image.fromarray(g).save(f'work/bg_f{a}.png')
        for i in range(a,b): J.append((cen,(f'F{i}',FT[str(i)],g,22,15.4,1.5,130)))
    with ProcessPoolExecutor(10) as ex: F=[ex.submit(f,a) for f,a in J]; R=[f.result() for f in F]
    al=[]; 
    for n,g,l,rp in R: out[n]=g; al+=[x for x in rp if x not in al]
    print('그림',len(out),'넘침',al); print('해설 줄 수',sorted(collections.Counter(r[2] for r in R if '/C' in r[0] or '_C' in r[0]).items()))
    pickle.dump(out,open('work/kr/pages.pkl','wb'))
if __name__=='__main__': main()
