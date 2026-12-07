import sys,os,re,json,time,glob,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0,'work/dad'); from posefeat import *
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score,confusion_matrix
T0=time.time(); LOG=open('work/jobs/train_pose.log','a')
def log(*a):
    s=f'[{time.time()-T0:6.0f}s] '+' '.join(map(str,a)); print(s,flush=True); LOG.write(s+'\n'); LOG.flush()
EPMAX=int(sys.argv[2]) if len(sys.argv)>2 else 150; W=16; STR=4; CAP=float(sys.argv[1])*60 if len(sys.argv)>1 else 600
def num(t): return int(re.findall(r'\d+',t)[0])
clips={}
for f in sorted(glob.glob('work/dad/raw_feats/*.npz')):
    t,a=os.path.basename(f)[:-4].split('__'); d=np.load(f); Fe=frame_features(d['kp'],d['ob']); k=d['k']
    if not a.startswith('normal'): Fe=Fe[9:-9]; k=k[9:-9]
    if len(Fe)>=W: clips[(t,a)]=Fe
order=[t for t in ['Tester1','Tester10','Tester11','Tester12','Tester13','Tester14','Tester15'] if any(x[0]==t for x in clips)]
def complete(t): return sum(1 for (tt,a) in clips if tt==t and a.startswith('normal'))>=5 and sum(1 for (tt,a) in clips if tt==t and not a.startswith('normal'))>=8
comp=[t for t in order if complete(t)]; test_t=comp[-1]; val_t=comp[-2]; train_t=[t for t in order if t not in (test_t,val_t)]
log('testers',order,'complete',comp,'| train',train_t,'val',val_t,'test',test_t,'(closed-set, 9 classes)')
def windows(tset):
    X=[];Y=[];G=[]
    for (t,a),Fe in clips.items():
        if t not in tset: continue
        for s in range(0,len(Fe)-W+1,STR): X.append(Fe[s:s+W]); Y.append(cls_of(a)); G.append((t,a,s))
    return np.stack(X),np.array(Y),G
Xtr,ytr,_=windows(train_t); Xva,yva,_=windows([val_t]); Xte,yte,Gte=windows([test_t])
log('windows train',Xtr.shape,np.bincount(ytr,minlength=9).tolist(),'val',Xva.shape,np.bincount(yva,minlength=9).tolist(),'test',Xte.shape,np.bincount(yte,minlength=9).tolist())
dev='cuda'
class Head(nn.Module):
    def __init__(s,fd=92,h=48):
        super().__init__(); s.gru=nn.GRU(fd,h,batch_first=True); s.fc=nn.Sequential(nn.Dropout(0.2),nn.Linear(h,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,9))
    def forward(s,x): o,_=s.gru(x); return s.fc(o[:,-1])
m=Head().to(dev); log('params',sum(p.numel() for p in m.parameters()))
opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=1e-3)
cnt=np.bincount(ytr,minlength=9).astype(np.float32); wcls=torch.tensor((cnt.sum()/(9*np.maximum(cnt,1))),device=dev)
Xt=torch.tensor(Xtr,device=dev); yt=torch.tensor(ytr,device=dev)
def aug(x):
    x=x.clone(); B=x.shape[0]
    x[:,:,:34]*=torch.empty(B,1,1,device=dev).uniform_(0.9,1.1); x[:,:,:34]+=0.02*torch.randn_like(x[:,:,:34])
    drop=(torch.rand(B,1,17,device=dev)<0.1)  # drop a keypoint for whole window
    xy=x[:,:,:34].view(B,W,17,2); xy.mul_((~drop).unsqueeze(-1).float()); x[:,:,34:51]*=(~drop).float(); x[:,:,51:68]=torch.maximum(x[:,:,51:68],drop.float())
    return x
@torch.no_grad()
def probs(X):
    m.eval(); p=torch.softmax(m(torch.tensor(X,device=dev)),1).cpu().numpy(); m.train(); return p
best=-1; ep=0
while time.time()-T0<CAP and ep<EPMAX:
    for g in opt.param_groups: g['lr']=3e-3*0.5*(1+np.cos(np.pi*ep/EPMAX))+1e-5
    perm=torch.randperm(len(Xt),device=dev)
    for i in range(0,len(perm),128):
        b=perm[i:i+128]; loss=F.cross_entropy(m(aug(Xt[b])),yt[b],weight=wcls); opt.zero_grad(); loss.backward(); opt.step()
    ep+=1
    if ep%5==0:
        pv=probs(Xva); f1=f1_score(yva,pv.argmax(1),average='macro'); log(f'ep {ep} loss {loss.item():.3f} val acc {(pv.argmax(1)==yva).mean():.3f} macroF1 {f1:.3f}')
        if f1>best: best=f1; torch.save(m.state_dict(),'work/dad/head_best.pt')
m.load_state_dict(torch.load('work/dad/head_best.pt'))
pv=probs(Xva); pt=probs(Xte)
res=dict(note='closed-set (same 8 actions in train/val/test), tester-held-out; NOT the official open-set test',train_testers=train_t,val_tester=val_t,test_tester=test_t,epochs=ep,train_seconds=time.time()-T0,
         windows=dict(train=len(Xtr),val=len(Xva),test=len(Xte)))
res['test_acc']=float((pt.argmax(1)==yte).mean()); res['test_macro_f1']=float(f1_score(yte,pt.argmax(1),average='macro')); res['val_macro_f1']=float(best)
res['per_class_test_windows']=np.bincount(yte,minlength=9).tolist()
sv=1-pv[:,0]; st=1-pt[:,0]; yb=(yte>0).astype(int)
res['bin_auroc']=float(roc_auc_score(yb,st)); res['bin_ap']=float(average_precision_score(yb,st)); res['bin_ap_prevalence']=float(yb.mean())
thr=float(np.quantile(sv[yva==0],0.97)); res['thr_val_normal_q97']=thr
pred=st>thr; res['bin_precision']=float((pred&(yb==1)).sum()/max(1,pred.sum())); res['bin_recall']=float((pred&(yb==1)).sum()/(yb==1).sum())
fa=0; mins=0.0
for (t,a) in sorted({(g[0],g[1]) for g in Gte}):
    if not a.startswith('normal'): continue
    idx=[i for i,g in enumerate(Gte) if g[1]==a]; s=np.convolve(st[idx],np.ones(3)/3,mode='same')>thr; prev=False
    for v in s:
        if v and not prev: fa+=1
        prev=v
    mins+=(len(idx)*STR*5/45.0)/60  # clip duration approx. = windows * stride
res['false_alarms']=int(fa); res['normal_minutes_test']=mins; res['fa_per_min']=float(fa/mins)
cm=confusion_matrix(yte,pt.argmax(1),labels=list(range(9))); res['confusion']=cm.tolist()
json.dump(res,open('work/dad/result_pose.json','w'),indent=1); log('RESULT',json.dumps({k:v for k,v in res.items() if k!='confusion'}))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,7)); ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(9)); ax.set_yticks(range(9)); ax.set_xticklabels(CLASSES,rotation=60,ha='right'); ax.set_yticklabels(CLASSES)
for i in range(9):
    for j in range(9): ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=8)
ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(f'{test_t} (held-out), closed-set, 9 classes'); plt.tight_layout(); plt.savefig('work/dad/confusion.png',dpi=130)
log('TRAIN DONE')
