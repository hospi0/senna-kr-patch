"MODE 2 Form 1 섹터 EDC/ECC (트랙 2)"
import struct; from cdmode1 import edc,_ecc_block
def fix(s):
    h=bytes(s[12:16]); s[2072:2076]=struct.pack('<I',edc(s[16:2072])); s[12:16]=bytes(4); _ecc_block(s,86,24,2,86,2076); _ecc_block(s,52,43,86,88,2248); s[12:16]=h; return s
