# 원문 줄표(―) 잔상 지우기: 줄 기준 s 에서 s+6 행이 밝고 s+4,5,7,8 행이 어두운 고정 띠. work/clean2.npy → work/clean3.npy
import json,sys,numpy as np,cv2
def runs(img,s):
    L=img.astype(int).sum(2)/3; o=[]
    for b in (s-32,s-16,s):
        if b<140: continue
        c=L[b+6]; d=np.maximum(L[b+5],L[b+7]); far=np.minimum(L[b+2],L[b+10]); q=(c-d>=8)&(c-np.maximum(L[b+4],L[b+8])>=5)
        # 3px 이하 끊김은 잇고 10px 이상만
        k=cv2.morphologyEx(q.astype('u1')[None],cv2.MORPH_CLOSE,np.ones((1,5),'u1'))[0]; x=0
        while x<320:
            if k[x]:
                e=x
                while e<320 and k[e]: e+=1
                if e-x>=10 and q[x:e].mean()>.7 and L[b+6,x:e].std()<22: o.append((b,x,e))
                x=e
            x+=1
    return o
SP=[]
def main():
    C=np.load('work/clean2.npy');R=json.load(open('work/rows.json'));H=[]
    for i in range(len(C)):
        r=runs(C[i],R[i][0])
        if not r: continue
        H.append((i,r)); m=np.zeros((224,320),'u1')
        for b,x,e in r: m[b+3:b+10,max(0,x-6):min(320,e+6)]=1
        C[i]=cv2.inpaint(C[i],m,3,cv2.INPAINT_TELEA)
    # 원문 테두리 조각: 자막 줄 범위 안의 외딴 검은 점(4px 이하 두께, 둘레보다 45 이상 어두움)
    ns=0; npx=0
    for i in range(len(C)):
        s0=R[i][0]; y0,y1=s0-36,min(224,s0+16); g=C[i][y0:y1]; L=(g.astype(int).sum(2)//3).astype('u1'); bh=cv2.morphologyEx(L,cv2.MORPH_CLOSE,np.ones((5,5),'u1')).astype(int)-L
        q=((bh>45)&(L<48)).astype('u1'); n,lab,st,_=cv2.connectedComponentsWithStats(q,connectivity=8); ok=np.zeros(n,bool); ok[1:]=(st[1:,4]<=14)&(st[1:,3]<=3); q=ok[lab].astype('u1')
        if q.sum()<6: continue
        ns+=1; npx+=int(q.sum()); C[i][y0:y1]=cv2.inpaint(g.copy(),cv2.dilate(q,np.ones((3,3),'u1')),2,cv2.INPAINT_TELEA); SP.append((int(q.sum()),i))
    print('검은 점 정리',ns,'장',npx,'화소')
    left=[i for i in range(len(C)) if runs(C[i],R[i][0])]
    np.save('work/clean3.npy',C);json.dump(H,open('work/dash.json','w'));json.dump(sorted(SP,reverse=True),open('work/spk.json','w'));print('줄표 잔상',len(H),'장, 지운 뒤',len(left))
if __name__=='__main__': main()
