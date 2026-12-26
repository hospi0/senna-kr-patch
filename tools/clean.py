# 대사 그림(APT 320×224)에서 자막만 지운 빈 판: 글자·테두리만 가리고, 같은 사진이 있으면 그쪽 화소를, 없으면 획 둘레만 메움
import json,numpy as np,cv2,collections
from concurrent.futures import ProcessPoolExecutor
K3=np.ones((3,3),'u1'); E5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)); Y0,Y1=150,222
def thr(mx):
    "테두리로 볼 어두움: 둘레 밝기의 0.68배(75~165)"
    return np.clip(cv2.blur(mx.astype('f4'),(41,25))*.68,75,165)
def comps(im,th=90,frac=.62,top=(150,212)):
    "검은 테두리 고리로 둘러싸인 밝은 덩어리 = 글자"
    g=im.astype(int); mn=g.min(2); mx=g.max(2); H=np.zeros(mn.shape,'u1'); H[top[0]:top[1]]=1
    T=thr(mx); dkm=mx<=T; th2=np.where(T>110,185,th)
    n,L,st,_=cv2.connectedComponentsWithStats(((mn>=th2)&(mx-mn<=60)).astype('u1')*H,connectivity=4); out=np.zeros(mn.shape,'u1')
    for c in range(1,n):
        x,y,w,h,ar=st[c]
        if h>17 or w>80 or ar<2 or (w>18 and h>4 and ar>w*h*.75): continue
        ya,yb,xa,xb=max(0,y-3),y+h+3,max(0,x-3),x+w+3; m=(L[ya:yb,xa:xb]==c).astype('u1')
        ring=(cv2.dilate(m,K3)>0)&(m==0); ring2=(cv2.dilate(m,E5)>0)&(cv2.dilate(m,K3)==0)
        v=mx[ya:yb,xa:xb]; pk=mn[ya:yb,xa:xb][m>0].max()
        if pk<150: continue
        # 바깥 1~2px 가운데 어두운 비율(옆 획의 밝은 화소는 빼고)
        o=ring2&(mn[ya:yb,xa:xb]<th+40); dv=dkm[ya:yb,xa:xb]
        if dv[ring2].mean()>=frac or (o.sum()>4 and dv[o].mean()>=.85): out[ya:yb,xa:xb]|=m
    return out
def mask(im):
    c=comps(im); r=c.sum(1).astype(int); best=None
    for s in (189,192,188,190,191,193):
        v=sum(r[s-16*k-1:s-16*k+14].sum() for k in range(3))-3*sum(r[s-16*k-2]+r[s-16*k+14] for k in range(3))-(s not in (189,192))*40
        if best is None or v>best[0]: best=(v,s)
    s=best[1]; g=im.astype(int); mn=g.min(2).astype('u1'); mx=g.max(2)
    hat=mn.astype(int)-cv2.morphologyEx(mn,cv2.MORPH_OPEN,np.ones((9,9),'u1')); st=((mn>=85)&(hat>=45)&(mx-mn<=70))
    dkm=mx<=thr(mx); near=cv2.dilate(dkm.astype('u1'),np.ones((9,9),'u1'))>0; st&=near                       # 곁에 검은 테두리
    out=np.zeros(mn.shape,bool); ext=[]
    for k in range(3):
        a,b=s-16*k-2,s-16*k+15; q=c[a:b].sum(0); xs=np.where(q>0)[0]
        if q.sum()<(40 if k<2 else 90): ext.append(None); continue
        G=[[xs[0]]]
        for x in xs[1:]:
            if x-G[-1][-1]>60: G.append([])
            G[-1].append(x)
        G=[z for z in G if q[z].sum()>=max(8,.05*q.sum())]; x0,x1=G[0][0],G[-1][-1]
        # 양옆으로 더: 13px 안에 획(흰 화소 6개 이상)이 있으면 글자가 이어진 것
        w=(st[a:b]&(mn[a:b]>=200)).sum(0)
        dk=dkm[a:b].mean(0)
        for W in (16,30):
            while x0>14 and w[max(0,x0-W):x0-1].sum()>=(6 if W==16 else 14) and dk[max(0,x0-W):x0-1].mean()>.09: x0=max(12,x0-W+2)
            while x1<306 and w[x1+2:x1+W].sum()>=(6 if W==16 else 14) and dk[x1+2:x1+W].mean()>.09: x1=min(306,x1+W-2)
        x0=max(8,x0-8); x1=min(312,x1+12)
        # 긴 줄표
        L=(mn[a+5:b-4]>=85)&(mn[a+5:b-4].astype(int)-np.maximum(mn[a+3:b-6],mn[a+7:b-2])>=35)&(np.maximum(mx[a+3:b-6],mx[a+7:b-2])<=110)&(mx[a+5:b-4]-mn[a+5:b-4]<=40); L=L.any(0); x=x1
        while x+3<316 and L[x+1:x+4].any(): x+=1
        x1=max(x1,x) if x-x1>10 else x1
        out[a:b,x0-1:x1+2]|=(st[a:b,x0-1:x1+2]); 
        if x1==x: out[a+5:b-4,x-60 if x>60 else 0:x+2]|=((mn[a+5:b-4]>=85)&(mn[a+5:b-4].astype(int)-np.maximum(mn[a+3:b-6],mn[a+7:b-2])>=30)&(np.maximum(mx[a+3:b-6],mx[a+7:b-2])<=110))[:,x-60 if x>60 else 0:x+2]
        ext.append((int(x0),int(x1)))
    return out,s,ext,mx,thr(mx)+20
def grow(r):
    m=r[0].astype('u1'); d=cv2.distanceTransform(1-m,cv2.DIST_L2,5) if m.any() else np.full(m.shape,99.); return (d<=2.3)|((d<=3.8)&(r[3]<=r[4]))|(d<=2.9)|((d<=4.3)&(r[4]>125))
def _m(i): r=mask(i); return grow(r),r[1],r[2]
def _p(a): return cv2.inpaint(a[0],a[1].astype('u1'),3,cv2.INPAINT_TELEA) if a[1].any() else a[0]
def run(ims):
    ex=ProcessPoolExecutor(10); R=list(ex.map(_m,ims,chunksize=16)); M=np.stack([r[0] for r in R]); json.dump([(r[1],r[2]) for r in R],open('work/rows.json','w')); out=ims.copy(); G=collections.defaultdict(list); n=[0,0]
    for i in range(len(ims)): G[ims[i,40:150].tobytes()].append(i)
    rest=M.copy()
    for v in G.values():
        if len(v)<2: continue
        S=ims[v].astype(float); W=~M[v]
        # 아래쪽까지 같은 사진끼리 다시 나눔
        lab=[-1]*len(v)
        for a in range(len(v)):
            if lab[a]>=0: continue
            lab[a]=a
            for b in range(a+1,len(v)):
                both=W[a]&W[b]; both[:Y0]=0
                if lab[b]<0 and both.sum()>500 and np.abs(S[a][both]-S[b][both]).mean()<=1: lab[b]=a
        for c in set(lab):
            t=[a for a in range(len(v)) if lab[a]==c]; n=len(t)
            if n<3: continue
            Q=ims[[v[a] for a in t]]; md=np.sort(Q.astype(int)@np.array([65536,256,1]),0); 
            # 화소마다 가장 많이 나온 값과 횟수
            best=np.zeros(md.shape[1:],int); val=md[0].copy(); cur=np.ones(md.shape[1:],int); best[:]=1
            for q in range(1,n):
                cur=np.where(md[q]==md[q-1],cur+1,1); up=cur>best; val=np.where(up,md[q],val); best=np.maximum(best,cur)
            rgb=np.stack([val>>16,val>>8&255,val&255],2); ext=(rgb.min(2)>=165)|(rgb.max(2)<=125)
            ok=(best>=np.where(ext,max(4,int(n*.88+.99)),max(2,int(n*.45+.99)))); ok[:Y0]=0; u=(W[t].sum(0)==0)|ok; k=cv2.morphologyEx(ok.astype('u1'),cv2.MORPH_OPEN,np.ones((2,2),'u1'))>0; ok=k   # 외톨이 점 버림
            for a in t: 
                g=ok&M[v[a]]; out[v[a]][g]=rgb[g].astype('u1'); W[a]|=ok; M[v[a]]&=~ok
        for a,i in enumerate(v):
            # 아래쪽이 정말 같은 사진인지: 서로 안 가린 화소 비교
            need=M[i].copy(); S[a]=out[i]
            for b,j in enumerate(v):
                if a==b or not need.any(): continue
                both=W[a]&W[b]; both[:Y0]=0
                if np.abs(S[a][both]-S[b][both]).mean()>1.0: continue
                t=need&W[b]&~M[j]; out[i][t]=out[j][t]; need&=~t
            rest[i]=need
    out=np.stack(list(ex.map(_p,zip(out,rest),chunksize=16))); ex.shutdown()
    return out,M,rest
if __name__=='__main__':
    ims=np.load('work/A.npy'); out,M,rest=run(ims); np.save('work/clean.npy',out); np.save('work/M.npy',M); np.save('work/rest.npy',rest)
    print('가린 화소',M.sum((1,2)).mean(),'메운 화소',rest.sum((1,2)).mean(),'전부 진짜 배경',int((rest.sum((1,2))==0).sum()))
    print('가린 화소 적은 장',[(int(i),int(M[i].sum())) for i in np.argsort(M.sum((1,2)))[:12]],'많은 장',[(int(i),int(M[i].sum())) for i in np.argsort(-M.sum((1,2)))[:12]])
