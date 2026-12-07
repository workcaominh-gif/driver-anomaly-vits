# YOLO11 pose + detect on every 5th front_IR frame of every recovered tester -> work/dad/raw_feats/<tester>__<clip>.npz
import os,re,sys,time,cv2,numpy as np
from ultralytics import YOLO
EX='data/DAD'; OUT='work/dad/raw_feats'; os.makedirs(OUT,exist_ok=True)
pose=YOLO('yolo11s-pose.pt'); det=YOLO('yolo11n.pt'); WANT=[67,41,39]  # phone,cup,bottle
T0=time.time(); LOG=open('work/jobs/pose.log','a')
def log(*a):
    s=f'[{time.time()-T0:6.0f}s] '+' '.join(map(str,a)); print(s,flush=True); LOG.write(s+'\n'); LOG.flush()
def stretch(g):
    lo,hi=np.percentile(g,1),np.percentile(g,99.5); return np.clip((g.astype(np.float32)-lo)/max(hi-lo,1)*255,0,255).astype(np.uint8)
def num(t): return int(re.findall(r'\d+',t)[0])
only=sys.argv[1:]  # optional testers
for t in sorted([t for t in os.listdir(EX) if t.startswith('Tester')],key=num):
    if only and t not in only: continue
    for a in sorted(os.listdir(f'{EX}/{t}')):
        d=f'{EX}/{t}/{a}/front_IR'; fo=f'{OUT}/{t}__{a}.npz'
        if not os.path.isdir(d) or os.path.exists(fo): continue
        ks=sorted(int(re.findall(r'img_(\d+)',f)[0]) for f in os.listdir(d) if f.endswith('.png')); ks=[k for k in ks if k%5==0]
        if a.startswith('normal'): ks=ks[200:200+900]   # time cap: 900 samples (100 s) per normal clip
        imgs=[];kk=[]
        for k in ks:
            g=cv2.imread(f'{d}/img_{k}.png',0)
            if g is None or g.size==0: continue
            imgs.append(cv2.cvtColor(stretch(g),cv2.COLOR_GRAY2BGR)); kk.append(k)
        if not kk: continue
        n=len(kk); KP=np.zeros((n,17,3),np.float32); PB=np.zeros((n,5),np.float32); OB=np.zeros((n,3,6),np.float32)  # per class: present,conf,x1,y1,x2,y2
        for i in range(0,n,32):
            b=imgs[i:i+32]
            for j,(rp,rd) in enumerate(zip(pose(b,verbose=False,conf=0.25),det(b,verbose=False,conf=0.25,classes=WANT))):
                if rp.keypoints is not None and len(rp.boxes):
                    q=int(rp.boxes.conf.argmax()); KP[i+j,:,:2]=rp.keypoints.xy[q].cpu().numpy(); KP[i+j,:,2]=rp.keypoints.conf[q].cpu().numpy(); PB[i+j]=[1,*rp.boxes.xyxy[q].cpu().numpy()[:4]]
                    PB[i+j,0]=float(rp.boxes.conf[q])
                for bx,c,cf in zip(rd.boxes.xyxy.cpu().numpy(),rd.boxes.cls.cpu().numpy(),rd.boxes.conf.cpu().numpy()):
                    ci=WANT.index(int(c))
                    if cf>OB[i+j,ci,1]: OB[i+j,ci]=[1,cf,*bx]
        np.savez_compressed(fo,k=np.array(kk),kp=KP,pb=PB,ob=OB)
        pr=(PB[:,0]>0).mean(); sh=KP[:,[5,6],2].mean(); wr=KP[:,[9,10],2].mean(); no=KP[:,0,2].mean()
        log(f'{t} {a} n={n} person={pr:.3f} conf nose={no:.2f} shoulders={sh:.2f} wrists={wr:.2f} phone={OB[:,0,0].mean():.3f} cup={OB[:,1,0].mean():.3f} bottle={OB[:,2,0].mean():.3f}')
log('RAW DONE')
