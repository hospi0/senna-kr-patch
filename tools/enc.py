# 시네팩 정지화면·플래시 부호화 → work/kr/enc.pkl {이름: 새 바이트(원래 크기)}
import os
for _v in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(_v,'1')
import sys,json,pickle,subprocess,struct,numpy as np;sys.path.insert(0,'tools');import iso,ext,cvid,filmcpk as F
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
def best(a,lim,tag=None): return 0,cvid.encode(a,lim)
def still(b,a,tag):
    f=F.read(b); q,k=best(a,len(f['chunks'][0]),tag); o=F.write(f,[k],[f['stab'][0][2]]); return q,o.ljust(len(b),b'\0')
def _s(t): n,b,a=t; return (n,)+still(b,a,0)
def _f(t): return best(*t)
def main():
    os.makedirs('work/enc',exist_ok=True); d=iso.Disc(); G=pickle.load(open('work/kr/pages.pkl','rb')); G.update(pickle.load(open('work/kr/menu.pkl','rb')))
    U={v[0]:v for v in json.load(open('work/uniq.json'))}; J=[];pm={}
    def src(k):
        if '.PMG/' in k:
            p,m=k.split('.PMG/'); p+='.PMG'
            if p not in pm: pm[p]=ext.pmg(d.get(p))[0]
            return pm[p][int(m.split('_')[0])][1]
        return d.get(k)
    for k,a in G.items():
        if k[0]=='F' and k[1:].isdigit(): continue
        for n in U[k]:
            b=src(n)
            if b[:4]==b'FILM': J.append((n,b,a))
    fl=F.read(d.get('FLASH/FLASH.CPK')); fb=d.get('FLASH/FLASH.CPK')
    with ProcessPoolExecutor(14) as ex:
        R=list(ex.map(_s,J,chunksize=4)); K=list(ex.map(_f,[(G[f'F{i}'],len(fl['chunks'][i])) for i in range(86)],chunksize=4))
    o={n:b for n,q,b in R}; c=F.write(fl,[k for _,k in K],[e[2] for e in fl['stab']]); o['FLASH/FLASH.CPK']=c.ljust(len(fb),b'\0')
    # 되풀어 화질
    def psnr(t): n,b,a=t; x=np.frombuffer(ext.film(o[n]).stdout,'u1').reshape(224,320,3).astype(float); e=((x-a)**2).mean(2).reshape(56,4,80,4).mean((1,3)); return round(10*np.log10(65025/max(1e-9,e.mean())),1),int(e.max()),int((e>1200).sum()),n
    with ThreadPoolExecutor(16) as ex: P=sorted(ex.map(psnr,J))
    print('화질 낮은 순',P[:8],'가운데',P[len(P)//2][0]); print('가장 나쁜 칸',sorted(P,key=lambda t:-t[1])[:6],'뭉개진 칸 있는 장',sum(t[2]>0 for t in P)); pickle.dump(o,open('work/kr/enc.pkl','wb'))
if __name__=='__main__': main()
