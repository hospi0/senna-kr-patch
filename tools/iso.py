# 원본 디스크 읽기(읽기 전용): 트랙 1 = ISO9660, 이어지는 데이터 트랙 2 까지 LBA 로 읽는다
import struct,glob,os
D='D:/hospi/My Documents/한글패치/SS/ss/'; N='Ayrton Senna Personal Talk - Message for the Future (Japan)'
P=[f'{D}{N}/{N} (Track {k}).bin' for k in(1,2,3)]
class Disc:
    def __init__(s,paths=P):
        s.t=[]; l=0; s.files={}
        for p in paths: n=os.path.getsize(p)//2352; s.t.append((l,n,open(p,'rb'))); l+=n
        r=s.sec(16)[156:190]; s.walk(struct.unpack('>I',r[6:10])[0],struct.unpack('>I',r[14:18])[0],'')
    def raw(s,l):
        for a,n,f in s.t:
            if a<=l<a+n: f.seek((l-a)*2352); return f.read(2352)
    def sec(s,l): b=s.raw(l); return b[24:2072] if b[15]==2 else b[16:2064]
    def read(s,l,n): return b''.join(s.sec(l+i) for i in range((n+2047)//2048))[:n]
    def walk(s,l,n,p):
        d=s.read(l,n)
        for o in range(0,n,2048):
            while o<n and d[o]:
                L=d[o]; e=d[o:o+L]; lba,=struct.unpack('>I',e[6:10]); sz,=struct.unpack('>I',e[14:18]); nm=e[33:33+e[32]]
                if nm not in(b'\0',b'\1'):
                    nm=p+nm.decode('ascii').split(';')[0]
                    if e[25]&2: s.walk(lba,sz,nm+'/')
                    else: s.files[nm]=(lba,sz,e[25],e[:33].hex(),e[33+e[32]:].hex())
                o+=L
                if o%2048==0: break
    def get(s,n): return s.read(*s.files[n][:2])
if __name__=='__main__':
    d=Disc(); print([(a,n) for a,n,_ in d.t]); print(d.sec(0)[:0x100])
    for k,v in sorted(d.files.items(),key=lambda x:x[1][0]): print(k,v[0],v[1],v[2],v[4])
