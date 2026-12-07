import sys,os,json,shutil,torch,torch.nn as nn,numpy as np,coremltools as ct
sys.path.insert(0,'work/dad'); from posefeat import CLASSES
from ultralytics import YOLO
OUT='work/dad/pose_export'; os.makedirs(OUT,exist_ok=True)
for name,kw in (('yolo11s-pose',dict(nms=False)),('yolo11n',dict(nms=True))):
    try:
        p=YOLO(name+'.pt').export(format='coreml',imgsz=640,half=True,**kw); print('exported',name,p,flush=True)
        dst=f'{OUT}/{os.path.basename(str(p))}'; shutil.rmtree(dst,ignore_errors=True); shutil.copytree(str(p),dst)
    except Exception as e: print('EXPORT FAIL',name,repr(e)[:400],flush=True)
class Head(nn.Module):
    def __init__(s,fd=92,h=48):
        super().__init__(); s.gru=nn.GRU(fd,h,batch_first=True); s.fc=nn.Sequential(nn.Dropout(0.2),nn.Linear(h,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,9))
    def forward(s,x): o,_=s.gru(x); return torch.softmax(s.fc(o[:,-1]),1)
h=Head(); h.load_state_dict(torch.load('work/dad/head_best.pt',map_location='cpu')); h.eval()
ex=torch.randn(1,16,92); tr=torch.jit.trace(h,ex)
ml=ct.convert(tr,inputs=[ct.TensorType(name='pose_seq',shape=(1,16,92))],outputs=[ct.TensorType(name='probs')],convert_to='mlprogram',compute_precision=ct.precision.FLOAT32,minimum_deployment_target=ct.target.iOS16)
ml.user_defined_metadata['labels']=json.dumps(CLASSES); ml.short_description='Driver distraction head: 16x92 pose/object feature window -> 9 class probs (closed-set DAD)'
ml.save(f'{OUT}/DriverPoseHead.mlpackage')
xs=np.random.RandomState(0).randn(4,16,92).astype(np.float32)
with torch.no_grad(): ref=h(torch.tensor(xs)).numpy()
np.save(f'{OUT}/head_ref_in.npy',xs); np.save(f'{OUT}/head_ref_out.npy',ref); print('HEAD EXPORTED',ref[0].round(3))
