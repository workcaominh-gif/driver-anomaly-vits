import sys,os,re,json,glob,cv2,csv,numpy as np,torch,torch.nn as nn
sys.path.insert(0,'work/dad'); from posefeat import *
W=16;STR=4; EX='data/DAD'; OUT='work/dad/pose_errors'; os.makedirs(OUT,exist_ok=True)
res=json.load(open('work/dad/result_pose.json')); roles={}
for t in res['train_testers']: roles[t]='train'
roles[res['val_tester']]='val'; roles[res['test_tester']]='test'
class Head(nn.Module):
    def __init__(s,fd=92,h=48):
        super().__init__(); s.gru=nn.GRU(fd,h,batch_first=True); s.fc=nn.Sequential(nn.Dropout(0.2),nn.Linear(h,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,9))
    def forward(s,x): o,_=s.gru(x); return torch.softmax(s.fc(o[:,-1]),1)
h=Head(); h.load_state_dict(torch.load('work/dad/head_best.pt',map_location='cpu')); h.eval()
rows=[];tw=[]
for f in sorted(glob.glob('work/dad/raw_feats/*.npz')):
    t,a=os.path.basename(f)[:-4].split('__'); d=np.load(f); k=d['k']; kp=d['kp']; ob=d['ob']
    if not a.startswith('normal'): k=k[9:-9]; kp=kp[9:-9]; ob=ob[9:-9]
    if len(k)<W: continue
    Fe=frame_features(kp,ob)
    for s in range(0,len(Fe)-W+1,STR):
        rows.append((roles.get(t,'unused'),t,a,s,int(k[s]),int(k[s+W-1]),cls_of(a)))
        if t==res['test_tester']: tw.append((a,s,k,kp,ob,Fe[s:s+W]))
with open('work/dad/splits_windows.csv','w',newline='') as fo:
    w=csv.writer(fo); w.writerow(['split','tester','clip','window_start_sample','first_frame','last_frame','true_class']); w.writerows(rows)
X=torch.tensor(np.stack([x[5] for x in tw])); 
with torch.no_grad(): P=h(X).numpy()
y=np.array([cls_of(x[0]) for x in tw]); pr=P.argmax(1); wrong=np.where(pr!=y)[0]; print('wrong',len(wrong),'of',len(y))
# pick 12 spread across true classes (round robin), then evenly in time
by={}
for i in wrong: by.setdefault(y[i],[]).append(i)
pick=[]; 
while len(pick)<12 and any(by.values()):
    for c in sorted(by):
        if by[c] and len(pick)<12: pick.append(by[c].pop(len(by[c])//2))
SK=[(5,7),(7,9),(6,8),(8,10),(5,6),(0,5),(0,6),(0,1),(0,2)]
for n,i in enumerate(pick):
    a,s,k,kp,ob,_=tw[i]; m=s+8; g=cv2.imread(f'{EX}/{res["test_tester"]}/{a}/front_IR/img_{int(k[m])}.png',0); im=cv2.cvtColor(cv2.resize(g,(640,488),interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR); sc=640/224
    q=kp[m]
    for u,v in SK:
        if q[u,2]>.3 and q[v,2]>.3: cv2.line(im,tuple((q[u,:2]*sc).astype(int)),tuple((q[v,:2]*sc).astype(int)),(0,255,0),2)
    for u in range(11):
        if q[u,2]>.3: cv2.circle(im,tuple((q[u,:2]*sc).astype(int)),4,(0,200,255),-1)
    for ci,nm in enumerate(['cell phone','cup','bottle']):
        if ob[m,ci,0]>0:
            x1,y1,x2,y2=(ob[m,ci,2:]*sc).astype(int); cv2.rectangle(im,(x1,y1),(x2,y2),(0,0,255),2); cv2.putText(im,f'{nm} {ob[m,ci,1]:.2f}',(x1,max(14,y1-5)),0,0.55,(0,0,255),2)
    cv=np.full((488,980,3),24,np.uint8); cv[:,:640]=im
    cv2.putText(cv,f'TRUE: {CLASSES[y[i]]}',(650,30),0,0.55,(0,255,0),2); cv2.putText(cv,f'PRED: {CLASSES[pr[i]]}',(650,60),0,0.55,(0,0,255),2)
    cv2.putText(cv,f'{res["test_tester"]} {a} frame {int(k[m])}',(650,85),0,0.45,(255,255,255),1)
    for c in range(9):
        yy=110+c*38; cv2.rectangle(cv,(650,yy),(650+int(300*P[i,c]),yy+20),(0,165,255),-1); cv2.rectangle(cv,(650,yy),(950,yy+20),(90,90,90),1); cv2.putText(cv,f'{CLASSES[c][:22]} {P[i,c]:.2f}',(654,yy+15),0,0.45,(255,255,255),1)
    cv2.imwrite(f'{OUT}/err{n+1:02d}_true-{CLASSES[y[i]]}_pred-{CLASSES[pr[i]]}.png',cv)
json.dump(dict(n_test_windows=len(y),n_wrong=int(len(wrong)),shown=len(pick)),open(OUT+'/summary.json','w')); print('ERR DONE',len(pick))
