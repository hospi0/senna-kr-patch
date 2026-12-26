# 지운 자막 자리를 같은 구도의 다른 장면(그 자리가 안 가려진 장면)의 진짜 화소로 채움: work/clean.npy → work/clean2.npy
import sys,json,re,numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor
Y0,Y1=140,216; TH=10; K9=np.ones((9,9),'u1')
def load():
    global C,M,A,G
    C=np.load('work/clean.npy',mmap_mode='r'); O=np.load('work/A.npy',mmap_mode='r'); A=json.load(open('work/A.json'))
    G=np.array([re.search(r'(87|88|90|93)\d{4}',k.split('/')[-1]).group(1) if re.search(r'(87|88|90|93)\d{4}',k.split('/')[-1]) else '?' for k in A])
def band(ix):
    c=np.asarray(C[ix][:,Y0:Y1]).astype('i2'); o=np.load('work/A.npy',mmap_mode='r'); m=(np.asarray(o[ix][:,Y0:Y1])!=c).any(3); 
    return c,m
def init(g):
    global B,m,bad,ix
    load(); ix=np.nonzero(G==g)[0]; B,m=band(ix); k=np.ones((3,3),'u1'); bad=np.stack([cv2.dilate(x.astype('u1'),k)>0 for x in m])
def one(j):
    out=B[j].astype('f4').copy(); need=bad[j].copy(); tot=int(need.sum()); W=need.shape[1]
    if not tot: return j,out,0,0
    got=np.zeros(need.shape,bool); w=20
    for x0 in range(0,W,w):
        t=slice(x0,x0+w)
        if not need[:,t].any(): continue
        e=slice(max(0,x0-14),min(W,x0+w+14)); ys=np.nonzero(need[:,t].any(1))[0]; r=slice(max(0,ys[0]-12),min(need.shape[0],ys[-1]+13))
        r2=slice(r.start,r.stop,2); e2=slice(e.start,e.stop,2); v=~bad[j][r2,e2]; V=v[None]&~bad[:,r2,e2]; n=V.sum((1,2)); df=(B[j][r2,e2][None]-B[:,r2,e2]).astype('f4'); 
        nn=np.maximum(n,1); off=(df*V[...,None]).sum((1,2))/nn[:,None]; off=np.clip(off,-14,14); s=(np.abs(df-off[:,None,None])*V[...,None]).sum((1,2,3))/nn/3
        s[n<max(15,.45*v.sum())]=1e9; s[j]=1e9
        for q in np.argsort(s)[:14]:
            if s[q]>TH: break
            g=need[:,t]&~bad[q][:,t]
            if not g.any(): continue
            # 이음매: 채울 자리 둘레 4px 의 차이를 8px 묶음마다 봄
            full=np.zeros(need.shape,'u1'); full[:,t]=g; rg=(cv2.dilate(full,K9)>0)&~bad[j]&~bad[q]; yy,xx=np.nonzero(rg)
            if len(yy)<20: continue
            dd=np.abs(B[j][yy,xx]-B[q][yy,xx]-off[q]).mean(1); bn=(yy//8)*64+xx//8; cn=np.bincount(bn); av=np.bincount(bn,dd)/np.maximum(cn,1)
            if dd.mean()>TH or av[cn>=6].max(initial=0)>26: continue
            out[:,t][g]=(B[q][:,t]+off[q])[g]; got[:,t]|=g; need[:,t]&=~g
            if not need[:,t].any(): break
    # 이음매: 채운 화소를 바깥과 1px 만 부드럽게
    if need.any() and got.any():
        near=cv2.dilate(got.astype('u1'),np.ones((13,13),'u1'))>0; need&=near; a=out.clip(0,255).astype('u1'); f=cv2.inpaint(a,need.astype('u1'),3,cv2.INPAINT_TELEA); out=np.where(need[...,None],f,out)
    return j,out.clip(0,255),tot,int(got.sum())
def main():
    load(); R=np.array(C); T=[0,0]; per={}
    for g in sorted(set(G)):
        ix=np.nonzero(G==g)[0]
        with ProcessPoolExecutor(16,initializer=init,initargs=(g,)) as ex:
            for j,o,a,b in ex.map(one,range(len(ix)),chunksize=8): R[ix[j],Y0:Y1]=np.round(o).astype('u1'); T[0]+=a;T[1]+=b; per[int(ix[j])]=(b/a if a else 1)
        print(g,len(ix),flush=True)
    # 움직이는 얼굴 장면은 절반 넘게 채운 것만, 고정 구도인 1990년은 0.2 부터 씀
    n=0
    for i,v in per.items():
        if v<(.2 if G[i]=='90' else .65): R[i]=C[i]; n+=1
    print('기존 메움 유지',n)
    np.save('work/clean2.npy',R); json.dump(per,open('work/donor.json','w')); print('가린 화소',T[0],'진짜 화소로 채움',round(T[1]/T[0],3))
if __name__=='__main__': main()
