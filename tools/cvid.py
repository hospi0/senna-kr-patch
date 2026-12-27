# 시네팩 정지화면 압축기(새턴식 띠 2개). ffmpeg 압축기는 드문 획 모양을 버려 글자가 파이므로 직접 만듦:
#  코드북(2×2 화소 묶음 256개씩)을 «오차가 큰 칸일수록 무겁게» 다시 학습, 칸마다 1바이트/4바이트 방식을 크기 한도 안에서 고름
import struct,numpy as np
W,H,SH=320,224,112
# y+2v, y-u/2-v, y+2u → 오차가 RGB 거리와 같아지는 자리로 옮기는 행렬
_A=np.zeros((12,6))
for i in range(4):
    _A[3*i,i]=1;_A[3*i,5]=2;_A[3*i+1,i]=1;_A[3*i+1,4]=-.5;_A[3*i+1,5]=-1;_A[3*i+2,i]=1;_A[3*i+2,4]=2
_L=np.linalg.cholesky(_A.T@_A).T
def quads(p):
    "p: (n,4,3) RGB → 가장 가까운 (y0..y3,u,v)"
    return p.reshape(len(p),12)@np.linalg.pinv(_A).T
def rgb(c): return np.clip(np.stack([c[:,:4]+2*c[:,5:6],np.floor(c[:,:4]-c[:,4:5]/2-c[:,5:6]),c[:,:4]+2*c[:,4:5]],2),0,255)
def rnd(c): c=np.rint(c);c[:,:4]=c[:,:4].clip(0,255);c[:,4:]=c[:,4:].clip(-128,127);return c
def near(X,C):
    d=(X*X).sum(1)[:,None]+(C*C).sum(1)[None]-2*X@C.T;j=d.argmin(1);return j,np.maximum(d[np.arange(len(X)),j],0)
TAU=300.
def train(q,cnt,C=None,K=256,it=14):
    "q=(n,6), cnt=무게. 오차를 e+e²/TAU 로 봄"
    u,inv=np.unique(np.rint(q),axis=0,return_inverse=True);inv=inv.ravel();w=np.bincount(inv,cnt,len(u));X=u@_L.T
    if len(u)<=K: return rnd(np.vstack([u,u[-1:]]) if len(u)%2 else u)   # 길이를 4의 배수로
    if C is None:
        # 멀리 떨어진 것부터 고름(무게는 약하게)
        j=[int(w.argmax())];d=((X-X[j[0]])**2).sum(1)
        for _ in range(K-1): k=int((d*np.sqrt(w)).argmax());j.append(k);d=np.minimum(d,((X-X[k])**2).sum(1))
        C=X[j].copy()
    else: C=C@_L.T
    best=None;iL=np.linalg.inv(_L.T)
    for t in range(it):
        j,e=near(X,C);co=w*(e+e*e/TAU);s=co.sum()
        if best is None or s<best[0]: best=(s,C.copy())
        g=w*(1+e/TAU);S=np.bincount(j,g,K);N=np.stack([np.bincount(j,g*X[:,c],K) for c in range(6)],1);ok=S>0;C[ok]=N[ok]/S[ok,None]
        # 거의 안 쓰는 칸을 가장 나쁜 묶음 자리로
        use=np.bincount(j,co,K);cheap=np.argsort(np.where(ok,np.bincount(j,w*0+1,K)*1e3+np.bincount(j,w,K),-1))
        bad=np.argsort(-co);k=0;tk=set()
        for z in cheap[:max(2,int(sum(~ok)))] if t<it-3 else np.nonzero(~ok)[0]:
            while k<len(bad) and j[bad[k]] in tk:k+=1
            if k<len(bad) and (not ok[z] or co[bad[k]]>4*co[j==z].sum()+1e3): C[z]=X[bad[k]];tk.add(j[bad[k]]);k+=1
    j,e=near(X,C);s=(w*(e+e*e/TAU)).sum()
    if s<best[0]: best=(s,C)
    return rnd(best[1]@iL)
class Strip:
    def __init__(s,a,wt):
        b=a.astype(float).reshape(SH//4,4,W//4,4,3).transpose(0,2,1,3,4).reshape(-1,4,4,3);s.n=len(b);s.w=wt.reshape(-1)
        s.b=b;q=np.stack([b[:,y:y+2,x:x+2].reshape(-1,4,3) for y in(0,2) for x in(0,2)],1);s.q=q;s.q4=quads(q.reshape(-1,4,3)).reshape(s.n,4,6)
        s.q1=quads(q.mean(2));   # 4×4 를 2×2 로 줄인 것
        s.C4=s.C1=None;s.use4=((np.repeat(q.mean(2)[:,:,None],4,2)-q)**2).sum((1,2,3))>400
    def fit(s,it):
        k4=s.use4 if s.use4.any() else np.ones(s.n,bool);k1=~s.use4 if (~s.use4).any() else np.ones(s.n,bool)
        s.C4=train(s.q4[k4].reshape(-1,6),np.repeat(s.w[k4],4),s.C4 if s.C4 is not None and len(s.C4)==256 else None,it=it)
        s.C1=train(s.q1[k1],s.w[k1],s.C1 if s.C1 is not None and len(s.C1)==256 else None,it=it)
        j,_=near(s.q4.reshape(-1,6)@_L.T,s.C4@_L.T);s.j4=j.reshape(-1,4);e4=((rgb(s.C4)[s.j4]-s.q)**2).sum((2,3));s.e4=(e4+e4*e4/TAU/1).sum(1)*s.w
        # 1바이트 방식: 정확한 오차로 고름(앞 후보 6개)
        X=s.q1@_L.T;C=s.C1@_L.T;d=(X*X).sum(1)[:,None]+(C*C).sum(1)[None]-2*X@C.T;c=np.argsort(d,1)[:,:min(6,len(C))];R=np.repeat(rgb(s.C1)[:,:,None],4,2)   # (K,4묶음,4점,3)
        e=((R[c]-s.q[:,None])**2).sum((3,4));e=(e+e*e/TAU).sum(2);k=e.argmin(1);s.j1=c[np.arange(s.n),k];s.e1=e[np.arange(s.n),k]*s.w
    def pick(s,lam): s.use4=s.e1-s.e4>lam*3
    def size(s): return 12+4+6*len(s.C4)+4+6*len(s.C1)+4+4*-(-s.n//32)+int(np.where(s.use4,4,1).sum())+3
    def data(s,first):
        bk=lambda i,C:struct.pack('>HH',i,4+6*len(C))+np.concatenate([C[:,:4].astype('u1'),C[:,4:].astype('i1').view('u1')],1).tobytes()
        o=b''
        for i in range(0,s.n,32):
            u=s.use4[i:i+32];o+=struct.pack('>I',sum(1<<31-k for k,x in enumerate(u) if x))
            for k in range(i,min(i+32,s.n)): o+=bytes(s.j4[k].tolist()) if s.use4[k] else bytes([int(s.j1[k])])
        o+=bytes(-len(o)%4);b=bk(0x2000,s.C4)+bk(0x2200,s.C1)+struct.pack('>HH',0x3000,4+len(o))+o
        return struct.pack('>HHHHHH',0x1000 if first else 0x1100,12+len(b),0,0,SH,W)+b
def encode(a,lim,rounds=4):
    "a=(224,320,3) → 새턴식 프레임 바이트(lim 이하)"
    lim-=8;g=a.astype(float).reshape(56,4,80,4,3);hi=g.max((1,3)).min(2);S=[Strip(a[i*SH:i*SH+SH],1+2*(hi[i*28:i*28+28]>200)) for i in(0,1)]
    def rate():
        lo,up=-1.,1e9
        for s in S:s.pick(0.)
        if sum(s.size() for s in S)+12<=lim: return
        lo=0.;up=1e8
        for _ in range(40):
            m=np.sqrt((lo+1)*(up+1))-1
            for s in S:s.pick(m)
            if sum(s.size() for s in S)+12<=lim: up=m
            else: lo=m
        for s in S:s.pick(up)
        assert sum(s.size() for s in S)+12<=lim
    for r in range(rounds):
        for s in S:s.fit(14 if r==0 else 8)
        rate()
    b=b''.join(s.data(i==0) for i,s in enumerate(S));o=bytearray(struct.pack('>IHHH',0,W,H,2)+b'\0\0'+b);o[1:4]=(len(o)-8).to_bytes(3,'big');assert len(o)<=lim+8 and len(o)%4==0,(len(o),lim);return bytes(o)
