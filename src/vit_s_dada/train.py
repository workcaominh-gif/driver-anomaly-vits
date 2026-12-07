import sys,os,time,pickle,math,numpy as np,pandas as pd,torch,torch.nn.functional as F
sys.path.insert(0,'.'); from model import AnomalyViT
from sklearn.metrics import roc_auc_score,average_precision_score
CAP=float(sys.argv[1])*60; T0=time.time(); dev='cuda'
def log(*a): print(f'[{time.time()-T0:6.0f}s]',*a,flush=True)
fr=pickle.load(open('work/data/frames.pkl','rb'))
x=pd.read_excel('data/ann/dada_text_annotations.xlsx',sheet_name='Sheet1',header=None).iloc[1:]
ann={}
for r in x.itertuples(index=False):
    try: ann[(int(r[5]),int(r[0]))]=dict(acc=int(r[6]),a0=int(r[7]),ac=int(r[8]),a1=int(r[9]),light=int(r[2]))
    except Exception: pass
log('ann',len(ann))
def split(cat,seq):
    h=(cat*131+seq)
    return 'test' if h%5==0 else ('val' if h%11==0 else 'train')
S={'train':[],'val':[],'test':[]}; X={'train':[],'val':[],'test':[]}; miss=0; seqs={'train':set(),'val':set(),'test':set()}
for key,d in fr.items():
    cat,seq=map(int,key.split('_')); a=ann.get((cat,seq))
    if a is None: miss+=1; continue
    sp=split(cat,seq); seqs[sp].add(key)
    for idx,im in d.items():
        if a['acc']==1 and a['ac']-15<=idx<=a['a1']: y=1
        elif idx<a['a0']-15: y=0
        else: continue
        X[sp].append(im[:,:,::-1]); S[sp].append(y)
log('missing ann',miss,{k:(len(v),len(seqs[k]),int(sum(S[k]))) for k,v in X.items()})
D={k:(torch.from_numpy(np.ascontiguousarray(np.stack(X[k]))),torch.tensor(S[k]).float()) for k in X}; del X,fr
def dark(x,g=None):
    gen=torch.Generator(device=x.device).manual_seed(0)
    x=(x*0.15).clamp(0,1)**2.2
    return (x+0.02*torch.randn(x.shape,generator=gen,device=x.device)).clamp(0,1)
def aug(x):
    B=x.shape[0]; dv=x.device
    flip=torch.rand(B,device=dv)<0.5; x=torch.where(flip.view(-1,1,1,1),x.flip(3),x)
    sc=np.random.uniform(0.8,1.0); c=int(224*sc); i,j=np.random.randint(0,224-c+1,2)
    x=F.interpolate(x[:,:,i:i+c,j:j+c],size=224,mode='bilinear',align_corners=False)
    ll=torch.rand(B,device=dv)<0.6
    b=torch.where(ll,torch.empty(B,device=dv).uniform_(0.05,1),torch.ones(B,device=dv)).view(-1,1,1,1)
    gm=torch.where(ll,torch.empty(B,device=dv).uniform_(0.5,4),torch.ones(B,device=dv)).view(-1,1,1,1)
    mb=(torch.rand(B,device=dv)<0.3).view(-1,1,1,1)
    k=torch.ones(3,1,1,5,device=dv)/5; xb=F.conv2d(F.pad(x,(2,2,0,0),mode='replicate'),k,groups=3); x=torch.where(mb,xb,x)
    x=(x*b).clamp(0,1)**gm
    sig=torch.empty(B,1,1,1,device=dv).uniform_(0,0.04)*ll.view(-1,1,1,1)
    pois=torch.poisson(x*200)/200  # shot noise
    x=torch.where((torch.rand(B,device=dv)<0.3).view(-1,1,1,1)&ll.view(-1,1,1,1),pois,x)
    return (x+sig*torch.randn_like(x)).clamp(0,1)
model=AnomalyViT().to(dev)
head=[p for n,p in model.named_parameters() if 'head' in n]; hid={id(p) for p in head}
opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if id(p) not in hid],'lr':5e-5},{'params':head,'lr':1e-3}],weight_decay=0.05)
base=[5e-5,1e-3]; scaler=torch.amp.GradScaler()
@torch.no_grad()
def evaluate(sp,mode='normal'):
    model.eval(); Xs,ys=D[sp]; ps=[]
    for i in range(0,len(Xs),128):
        xb=Xs[i:i+128].to(dev).permute(0,3,1,2).float()/255
        if mode=='dark': xb=dark(xb)
        with torch.autocast('cuda',dtype=torch.float16): ps.append(model(xb).float().squeeze(1).cpu())
    p=torch.cat(ps).numpy(); y=ys.numpy(); model.train()
    return roc_auc_score(y,p),average_precision_score(y,p)
Xt,yt=D['train']; N=len(Xt); pos=yt.sum().item(); w=torch.where(yt==1,0.5/pos,0.5/(N-pos))
BS=64; step=0; best=-1; est_steps=None; model.train()
while True:
    done=False
    for _ in range(150):
        el=time.time()-T0
        if el>CAP: done=True;break
        fr_=el/CAP; sc=min(1,step/100)*0.5*(1+math.cos(math.pi*fr_))
        for g,b in zip(opt.param_groups,base): g['lr']=b*sc
        idx=torch.multinomial(w,BS,replacement=True)
        xb=Xt[idx].to(dev,non_blocking=True).permute(0,3,1,2).float()/255; yb=yt[idx].to(dev)
        xb=aug(xb)
        with torch.autocast('cuda',dtype=torch.float16):
            p=model(xb).float().squeeze(1)
        loss=F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),yb)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); step+=1
        if step%50==0: log('step',step,'loss',round(loss.item(),4))
    au,ap=evaluate('val'); au2,_=evaluate('val','dark'); score=au+au2
    log(f'VAL step {step} auroc {au:.4f} ap {ap:.4f} dark_auroc {au2:.4f}')
    if score>best: best=score; torch.save(model.state_dict(),'work/best.pt'); log('saved best')
    if done: break
model.load_state_dict(torch.load('work/best.pt'))
res={}
for m in ['normal','dark']:
    res[m]=evaluate('test',m); log('TEST',m,'AUROC %.4f AP %.4f'%res[m])
import json; json.dump(dict(res=res,steps=step,train_seconds=time.time()-T0,n={k:(len(v[1]),int(v[1].sum())) for k,v in D.items()},seqs={k:len(v) for k,v in seqs.items()},test_keys=sorted(seqs['test'])),open('work/result.json','w'))
log('FINISHED')
