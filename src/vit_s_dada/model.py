import torch,torch.nn as nn,torch.nn.functional as F,timm
class AnomalyViT(nn.Module):
    def __init__(s,pretrained=True):
        super().__init__()
        s.vit=timm.create_model('vit_small_patch16_224.augreg_in21k_ft_in1k',pretrained=pretrained,num_classes=1)
        for b in s.vit.blocks: b.attn.fused_attn=False
        pe=s.vit.patch_embed.proj; w=pe.weight.data
        new=nn.Conv2d(4,w.shape[0],16,16); 
        with torch.no_grad():
            new.weight[:,:3]=w; new.weight[:,3:]=w.mean(1,keepdim=True)*0.5; new.bias.copy_(pe.bias)
        s.vit.patch_embed.proj=new
        g=torch.tensor([1.,2.,1.]); g=(g[:,None]*g[None])/16
        s.register_buffer('gk',g.view(1,1,3,3))
        s.register_buffer('sx',torch.tensor([[-1.,0,1],[-2,0,2],[-1,0,1]]).view(1,1,3,3))
        s.register_buffer('sy',torch.tensor([[-1.,-2,-1],[0,0,0],[1,2,1]]).view(1,1,3,3))
        s.register_buffer('mean',torch.tensor([0.485,0.456,0.406]).view(1,3,1,1))
        s.register_buffer('std',torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
        s.register_buffer('lum',torch.tensor([0.299,0.587,0.114]).view(1,3,1,1))
    def forward(s,x):  # x RGB [0,1] Bx3xHxW
        gray=(x*s.lum).sum(1,keepdim=True)
        gray=F.conv2d(F.pad(gray,(1,1,1,1),mode='replicate'),s.gk)
        p=F.pad(gray,(1,1,1,1),mode='replicate')
        e=torch.sqrt(F.conv2d(p,s.sx)**2+F.conv2d(p,s.sy)**2+1e-8)
        m=e.mean((1,2,3),keepdim=True); sd=((e-m)**2).mean((1,2,3),keepdim=True).sqrt()
        e=(e-m)/(sd+1e-4)
        z=torch.cat([(x-s.mean)/s.std,e],1)
        return torch.sigmoid(s.vit(z))
