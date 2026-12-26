# 시네팩 정지화면·플래시 부호화 → work/kr/enc.pkl {이름: 새 바이트(원래 크기)}
import sys,os,json,pickle,subprocess,struct,numpy as np;sys.path.insert(0,'tools');import iso,ext,filmcpk as F
from concurrent.futures import ThreadPoolExecutor
def ff(a,q,tag):
    p=f'work/enc/{tag}_{q}.avi'; subprocess.run([ext.FF,'-v','error','-y','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s','320x224','-r','15','-i','-','-c:v','cinepak','-min_strips','2','-max_strips','2','-q:v',str(q),p],input=a.tobytes(),check=True)
    d=open(p,'rb').read(); os.remove(p); return F.to_saturn(F.avi_packets(d)[0],True)
def best(a,lim,tag):
    lo,hi=1,2000; r=None
    while lo<hi:
        m=(lo+hi)//2; k=ff(a,m,tag)
        if len(k)<=lim: hi=m; r=(m,k)
        else: lo=m+1
    if r is None: r=(lo,ff(a,lo,tag)); assert len(r[1])<=lim,(tag,len(r[1]),lim)
    return r
def still(b,a,tag):
    f=F.read(b); q,k=best(a,len(f['chunks'][0]),tag); o=F.write(f,[k],[f['stab'][0][2]]); return q,o.ljust(len(b),b'\0')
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
    with ThreadPoolExecutor(18) as ex:
        R=list(ex.map(lambda t:(t[1][0],)+still(t[1][1],t[1][2],f's{t[0]}'),enumerate(J)))
        K=list(ex.map(lambda i:best(G[f'F{i}'],len(fl['chunks'][i]),f'f{i}'),range(86)))
    o={n:b for n,q,b in R}; c=F.write(fl,[k for _,k in K],[e[2] for e in fl['stab']]); o['FLASH/FLASH.CPK']=c.ljust(len(fb),b'\0')
    Q=[q for _,q,_ in R]; print('정지',len(R),'q 가운데·최대',np.median(Q),max(Q),'플래시 q',max(q for q,_ in K)); 
    # 되풀어 화질
    def psnr(t): n,b,a=t; x=np.frombuffer(ext.film(o[n]).stdout,'u1').reshape(224,320,3).astype(float); return round(10*np.log10(65025/max(1e-9,((x-a)**2).mean())),1),n
    with ThreadPoolExecutor(16) as ex: P=sorted(ex.map(psnr,J))
    print('화질 낮은 순',P[:8],'가운데',P[len(P)//2][0]); pickle.dump(o,open('work/kr/enc.pkl','wb'))
if __name__=='__main__': main()
