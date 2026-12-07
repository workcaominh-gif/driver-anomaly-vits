import sys,torch,json,numpy as np,coremltools as ct,os
sys.path.insert(0,'.'); from model import AnomalyViT
m=AnomalyViT(pretrained=False); m.load_state_dict(torch.load('work/best.pt')); m.eval()
ex=torch.rand(1,3,224,224)
tr=torch.jit.trace(m,ex)
ml=ct.convert(tr,inputs=[ct.ImageType(name='image',shape=(1,3,224,224),scale=1/255.,color_layout=ct.colorlayout.RGB)],outputs=[ct.TensorType(name='anomaly')],convert_to='mlprogram',compute_precision=ct.precision.FLOAT16,minimum_deployment_target=ct.target.iOS16)
ml.save('work/AnomalyViTS.mlpackage')
xs=torch.rand(4,3,224,224)
with torch.no_grad(): ref=m(xs).squeeze(1).tolist()
json.dump(ref,open('work/ref.json','w')); np.save('work/refx.npy',(xs*255).round().byte().numpy())
print('exported',ref)
