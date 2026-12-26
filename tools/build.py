# 트랙 2 빌드: 원본 사본 → APT(대사)·PCC/PMG/CPK(시네팩)·DAT(책 쪽) 제자리 쓰기, 파일 크기·위치 그대로
import sys,os,json,pickle,shutil,struct,hashlib,numpy as np;sys.path.insert(0,'tools');import iso,ext,form1,draw
from concurrent.futures import ProcessPoolExecutor
OUT='work/build/'+iso.N+' (Track 2).bin'
def files(d):
    o={}; U={v[0]:v for v in json.load(open('work/uniq.json'))}; A=json.load(open('work/A.json')); kr=np.load('work/kr/A.npy'); og=np.load('work/A.npy'); bufs={}
    def buf(p):
        if p not in bufs: bufs[p]=bytearray(d.get(p))
        return bufs[p]
    def loc(n):
        if '.PMG/' in n:
            p,m=n.split('.PMG/'); p+='.PMG'; b=buf(p); r=ext.pmg(bytes(b))[0]; i=int(m.split('_')[0]); return p,r[i][2],len(r[i][1])
        return n,0,len(buf(n))
    def raw(n,new,old):
        p,q,l=loc(n); b=bufs[p]; w,h=struct.unpack('>HH',b[q:q+4]); h&=0x7fff; assert (h,w)==new.shape[:2],(n,h,w); a=np.frombuffer(bytes(b[q+4:q+4+2*w*h]),'>u2').reshape(h,w).astype(int)
        v=draw.q15(new.astype(float)); x=v[...,0]|v[...,1]<<5|v[...,2]<<10|(a&0x8000); ch=(new!=old).any(2); x=np.where(ch,x,a); b[q+4:q+4+2*w*h]=x.astype('>u2').tobytes()
    cnt=0
    for i,k in enumerate(A):
        for n in U[k]: raw(n,kr[i],og[i]); cnt+=1
    M=pickle.load(open('work/kr/menu.pkl','rb')); from PIL import Image
    for k,v in M.items():
        if k.endswith('.APT'):
            for n in U[k]: raw(n,v,np.array(Image.open(f'work/img/{k}.png').convert('RGB'))); cnt+=1
    E=pickle.load(open('work/kr/enc.pkl','rb'))
    for n,x in E.items(): p,q,l=loc(n); assert len(x)==l,(n,len(x),l); bufs[p][q:q+l]=x
    for n,x in pickle.load(open('work/kr/page.pkl','rb')).items(): assert len(x)==len(buf(n)); bufs[n][:]=x
    print('생 화소',cnt,'시네팩',len(E),'고친 파일',len(bufs)); return bufs
def work(a):
    L=a; f=open(iso.P[1],'rb'); r=[]
    for l,x in L:
        f.seek((l-316)*2352); s=bytearray(f.read(2352)); assert s[15]==2 and not s[18]&0x20
        if s[24:2072]!=x: s[24:2072]=x; r.append((l,bytes(form1.fix(s))))
    return r
def main():
    d=iso.Disc(); B=files(d) if '--null' not in sys.argv else {k:d.get(k) for k in [k for k,v in d.files.items() if v[0]>=316 and v[0]+(v[1]+2047)//2048<=234376 and not d.raw(v[0])[18]&0x20 and k.endswith(('APT','PCC','PMG','DAT','FLASH.CPK'))][::3]}; J=[]
    for k,b in B.items():
        lba,n=d.files[k][:2]; assert len(b)==n; 
        for i in range((n+2047)//2048):
            x=bytes(b[i*2048:i*2048+2048]); 
            if len(x)<2048: x+=d.sec(lba+i)[len(x):]
            J.append((lba+i,x))
    J.sort(); assert len({l for l,_ in J})==len(J)
    with ProcessPoolExecutor(16) as ex: R=[y for r in ex.map(work,[J[i:i+1500] for i in range(0,len(J),1500)]) for y in r]
    print('섹터',len(J),'바뀐',len(R))
    if '--null' in sys.argv: assert not R; print('무변경 왕복 통과'); return
    os.makedirs('work/build',exist_ok=True); shutil.copyfile(iso.P[1],OUT)
    with open(OUT,'r+b') as f:
        for l,s in R: f.seek((l-316)*2352); f.write(s)
    print('md5',hashlib.md5(open(OUT,'rb').read()).hexdigest().upper())
if __name__=='__main__': main()
