# 대사 자막 그리기: work/clean.npy + data/s*.txt → work/kr/A.npy
import sys,json,re,glob,os,numpy as np;sys.path.insert(0,'tools');import draw as D
from concurrent.futures import ProcessPoolExecutor
A=json.load(open('work/A.json'));Z=15.2;MAXW=288
def num(k): return re.sub(r'^\d_','',k.split('/')[-1]).split('.')[0]
def lay(t):
    L=D.wrap(t,D.B,Z,MAXW); return L
def one(a):
    bg,t,s=a
    if t is None: return bg
    L=lay(t); w=max(D.width(l,D.B,Z) for l in L); x=max(14,160-w/2); y=s+6.5 if len(L)<4 else s+6.5
    al=D.alpha([(l,x,y-16*(len(L)-1-i),'l') for i,l in enumerate(L)],D.B,Z,224,320,sw=.17)
    return np.round(D.over(bg,al,(255,255,255),1.6,.7)).astype('u1')
if __name__=='__main__':
    T={}
    for f in sorted(glob.glob('data/s*.txt')): T.update(D.load(f))
    N=[num(k) for k in A]; print('빠짐',[n for n in N if n not in T],'남음',set(T)-set(N))
    bad=[(n,len(lay(T[n])),round(max(D.width(l,D.B,Z) for l in lay(T[n])))) for n in N if n in T]
    print('줄 수',{k:sum(b[1]==k for b in bad) for k in(1,2,3,4)},'넘침',[b for b in bad if b[1]>3 or b[2]>MAXW])
    print('3줄',[(n,lay(T[n])) for n,k,_ in bad if k==3 and T[n].count('/')<2][:40])
    C=np.load('work/clean3.npy');R=json.load(open('work/rows.json')); os.makedirs('work/kr',exist_ok=True)
    with ProcessPoolExecutor(10) as ex: o=np.stack(list(ex.map(one,[(c,T.get(n),r[0]) for c,n,r in zip(C,N,R)],chunksize=16)))
    np.save('work/kr/A.npy',o)
