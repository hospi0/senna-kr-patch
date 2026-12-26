# PAGE??/*.DAT (56,448바이트) = 15비트 생 화소 띠: 폭 32×196 한 개 + 폭 16×196 일곱 개. 오른쪽 띠부터 들어 있다(화면 순서 = 뒤집기)
import numpy as np
from PIL import Image
def split(b):
    a=np.frombuffer(b,'>u2'); S=[a[:6272].reshape(196,32)]; p=6272
    for _ in range(7): S.append(a[p:p+3136].reshape(196,16)); p+=3136
    assert p==len(a); return S
def rgb(a): a=a.astype(int); r=np.stack([a&31,a>>5&31,a>>10&31],2); return ((r<<3)|(r>>2)).astype('u1')
def join(S): return np.hstack(S[::-1])
