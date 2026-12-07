import numpy as np
CLASSES=['normal','adjusting_radio','drinking','messaging_left','messaging_right','reaching_behind','talking_with_passenger','talking_with_phone_left','talking_with_phone_right']
def cls_of(a): return 0 if a.startswith('normal') else CLASSES.index(a)
def frame_features(kp,ob):
    """kp (n,17,3) x,y,conf in 224x171 px; ob (n,3,6) [present,conf,x1,y1,x2,y2] classes phone,cup,bottle. returns (n,92)"""
    n=len(kp); F=np.zeros((n,92),np.float32); cen=np.array([112.,85.]); sc=80.
    for i in range(n):
        xy=kp[i,:,:2]; c=kp[i,:,2]; v=c>0.3
        if v[5] and v[6]: cen=(xy[5]+xy[6])/2; sc=float(np.clip(np.linalg.norm(xy[5]-xy[6]),20,200))
        elif v[5]: cen=xy[5].copy()
        elif v[6]: cen=xy[6].copy()
        q=np.where(v[:,None],(xy-cen)/sc,0).clip(-6,6)
        F[i,:34]=q.reshape(-1); F[i,34:51]=c; F[i,51:68]=(~v).astype(np.float32)
        nose=xy[0] if v[0] else cen; wr=[xy[j] for j in (9,10) if v[j]]
        for ci in range(3):
            p,cf,x1,y1,x2,y2=ob[i,ci]
            if p>0:
                m=np.array([(x1+x2)/2,(y1+y2)/2]); d=(m-nose)/sc; w=np.array([(x2-x1),(y2-y1)])/sc
                dw=((m-min(wr,key=lambda a:np.linalg.norm(a-m)))/sc) if wr else np.zeros(2)
                F[i,68+ci*8:68+ci*8+8]=[1,cf,*d.clip(-6,6),*w.clip(0,6),*dw.clip(-6,6)]
    return F
