# 빌드한 트랙 2 를 원본과 되읽어 대조: 바뀐 섹터는 고친 파일 안에만, EDC/ECC 전부, 내용 = 의도한 그림
import sys,json,pickle,struct,subprocess,numpy as np;sys.path.insert(0,'tools');import iso,ext,form1,build,draw
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
N=234060
def cmp(r):
    a=open(iso.P[1],'rb');b=open(build.OUT,'rb');o=[];bad=[]
    a.seek(r[0]*2352);b.seek(r[0]*2352);x=np.frombuffer(a.read((r[1]-r[0])*2352),'u1').reshape(-1,2352);y=np.frombuffer(b.read((r[1]-r[0])*2352),'u1').reshape(-1,2352)
    for i in np.nonzero((x!=y).any(1))[0]:
        s=y[i].tobytes(); o.append(r[0]+int(i)+316)
        if s[:24]!=x[i].tobytes()[:24] or bytes(form1.fix(bytearray(s)))!=s: bad.append(r[0]+int(i)+316)
    return o,bad
def main():
    import os; assert os.path.getsize(build.OUT)==os.path.getsize(iso.P[1])==N*2352,'크기'
    with ProcessPoolExecutor(14) as ex: R=list(ex.map(cmp,[(i,min(N,i+3000)) for i in range(0,N,3000)]))
    ch=[l for o,_ in R for l in o]; bad=[l for _,b in R for l in b]; print('바뀐 섹터',len(ch),'EDC/ECC·머리 이상',len(bad))
    d=iso.Disc(); U={v[0]:v for v in json.load(open('work/uniq.json'))}
    E=pickle.load(open('work/kr/enc.pkl','rb'));P=pickle.load(open('work/kr/page.pkl','rb'));A=json.load(open('work/A.json'));kr=np.load('work/kr/A.npy',mmap_mode='r')
    M=pickle.load(open('work/kr/menu.pkl','rb')); T=set()
    for k in [*E,*P,*[n for a in A for n in U[a]],*[n for k in M for n in U.get(k,[k])]]: T.add(k.split('.PMG/')[0]+'.PMG' if '.PMG/' in k else k)
    ok=np.zeros(300000,bool)
    for k in T: v=d.files[k]; ok[v[0]:v[0]+(v[1]+2047)//2048]=1
    print('고친 파일',len(T),'고친 파일 밖에서 바뀐 섹터',sum(not ok[l] for l in ch))
    f=open(build.OUT,'rb')
    def get(k):
        l,n=d.files[k][:2]; f.seek((l-316)*2352); c=(n+2047)//2048; return np.frombuffer(f.read(c*2352),'u1').reshape(c,2352)[:,24:2072].tobytes()[:n]
    C={}
    def item(n):
        if '.PMG/' not in n: return get(n)
        p,m=n.split('.PMG/');p+='.PMG'
        if p not in C: C[p]=ext.pmg(get(p))[0]
        return C[p][int(m.split('_')[0])][1]
    e=[n for n,x in E.items() if item(n)!=x]+[n for n,x in P.items() if get(n)!=x]; print('시네팩·책 쪽',len(E)+len(P),'다름',len(e),e[:5])
    w=0;c=0
    for i,k in enumerate(A):
        for n in U[k]:
            b=item(n);a=np.frombuffer(b[4:4+143360],'>u2').reshape(224,320).astype(int);g=np.stack([a&31,a>>5&31,a>>10&31],2); q=draw.q15(np.asarray(kr[i]).astype(float)); c+=1; w+=np.abs(g-q).max()>1
    print('대사 그림',c,'의도와 다름',w)
    S=[n for n in E if n!='FLASH/FLASH.CPK']; X=[item(n) for n in S]
    with ThreadPoolExecutor(16) as ex: Z=list(ex.map(lambda b:len(ext.film(b).stdout),X))
    print('정지화면 풀기',len(Z),'크기 이상',sum(z!=215040 for z in Z),'플래시 장면',len(ext.film(get('FLASH/FLASH.CPK')).stdout)/215040)
if __name__=='__main__': main()
