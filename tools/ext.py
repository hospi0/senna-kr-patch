# 디스크의 모든 그림을 PNG 로(work/img/<폴더>/<이름>.png): APT 생 15비트, PCC·CPI 시네팩 한 장, PMG 꾸러미 속 그림
import sys,os,struct,subprocess,numpy as np; sys.path.insert(0,'tools'); import iso
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
FF='C:/claude/utils/ffmpeg-9.0.1-essentials_build/bin/ffmpeg.exe'
def apt(b):
    w,h=struct.unpack('>HH',b[:4]); h&=0x7fff; a=np.frombuffer(b,'>u2',w*h,4).reshape(h,w).astype(int); r=np.stack([a&31,a>>5&31,a>>10&31],2); return ((r<<3)|(r>>2)).astype('u1')
def film(b):
    return subprocess.run([FF,'-v','error','-f','film_cpk','-i','-','-an','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-'],input=b,capture_output=True)
def pmg(b):
    n,=struct.unpack('>I',b[0x20:0x24]); E=[(b[0x24+16*i:0x30+16*i].split(b'\0')[0].decode(),struct.unpack('>I',b[0x30+16*i:0x34+16*i])[0]) for i in range(n)]; o=0x24+16*n; L=[x[1] for x in E]+[len(b)-o]
    return [(m,b[o+p:o+L[i+1]],o+p) for i,(m,p) in enumerate(E)],len(b)
def out(k,b):
    p='work/img/'+k+'.png'; os.makedirs(os.path.dirname(p),exist_ok=True)
    try:
        if b[:4]==b'FILM':
            r=film(b); h,w=struct.unpack('>II',b[0x20:0x28]) if 0 else struct.unpack('>II',b[28:36]); a=np.frombuffer(r.stdout,'u1').reshape(h,w,3)
        else: a=apt(b)
        Image.fromarray(a).save(p); return
    except Exception as e: return k,len(b),b[:40].hex(),str(e)[:80]
if __name__=='__main__':
    d=iso.Disc(); J=[]
    for k in d.files:
        e=k.rsplit('.',1)[-1]
        if e in('APT','PCC'): J.append((k,d.get(k)))
        if e=='PMG':
            b=d.get(k); 
            try: r,o=pmg(b); assert o==len(b),(o,len(b))
            except Exception as x: print('PMG',k,x,b[0x20:0x60]); continue
            for i,(m,c,_) in enumerate(r): J.append((f'{k}/{i}_{m}',c))
    print(len(J))
    with ThreadPoolExecutor(10) as ex: R=[x for x in ex.map(lambda a:out(*a),J) if x]
    print('실패',len(R)); [print(x) for x in R[:25]]
