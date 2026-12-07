# streams DADA2000 parts -> frames. run: python extract.py NPARTS
import sys,os,tarfile,subprocess,io,json,time
import numpy as np,cv2
from multiprocessing import Pool
N=int(sys.argv[1]); OUT='work/data'; os.makedirs(OUT+'/hi',exist_ok=True)
from huggingface_hub import hf_hub_url,get_token
tok=get_token()
def is_test(cat,seq): return (int(cat)*131+int(seq))%5==0
def work(a):
    key,idx,b,keephi=a
    im=cv2.imdecode(np.frombuffer(b,np.uint8),1)
    if im is None: return None
    sm=cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA)
    if keephi:
        hi=cv2.resize(im,(640,int(640*im.shape[0]/im.shape[1])//2*2),interpolation=cv2.INTER_AREA)
        os.makedirs(f'{OUT}/hi/{key}',exist_ok=True); cv2.imwrite(f'{OUT}/hi/{key}/{idx:04d}.jpg',hi,[cv2.IMWRITE_JPEG_QUALITY,85])
    return key,idx,sm
def gen(tf):
    for m in tf:
        if not m.isfile() or '/images/' not in m.name or not m.name.endswith('.png'): continue
        p=m.name.split('/'); cat,seq=p[-4],p[-3]; idx=int(p[-1][:-4])
        t=is_test(cat,seq)
        if idx%(3 if t else 6)!=1 and idx%6!=1: continue
        b=tf.extractfile(m).read()
        yield (f'{cat}_{seq}',idx,b,t and idx%3==1)
cmd=' ; '.join(f"curl -sL -H 'Authorization: Bearer {tok}' '{hf_hub_url('JeffreyChou/MM-AU',f'DADA-2000_chunks/DADA2000.part_{chr(97+i//26)}{chr(97+i%26)}',repo_type='dataset')}'" for i in range(N))
pr=subprocess.Popen(cmd,shell=True,stdout=subprocess.PIPE)
tf=tarfile.open(fileobj=pr.stdout,mode='r|gz')
frames={}; t0=time.time(); n=0
with Pool(3) as pool:
    try:
        for r in pool.imap(work,gen(tf),chunksize=8):
            if r is None: continue
            key,idx,sm=r; frames.setdefault(key,{})[idx]=sm; n+=1
            if time.time()-t0>240: print('time cap',flush=True); break
            if n%500==0: print(n,len(frames),int(time.time()-t0),flush=True)
    except Exception as e: print('stream end',repr(e)[:200],flush=True)
import pickle
pickle.dump(frames,open(OUT+'/frames.pkl','wb'),protocol=4)
print('DONE',n,len(frames),int(time.time()-t0),flush=True)
