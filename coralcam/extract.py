"""Optional pixel replay with the original v4 calibration assets in an external directory.
Usage: python extract.py WORK_DIR PATH_TO_V4. No source photographs or pretrained weights in Git.
"""
import os,hashlib,csv,sys,numpy as np
from pathlib import Path
from scipy.special import softmax
import cv2
cv2.setNumThreads(1)
R=Path(__file__).resolve().parent
W,V=[Path(u).resolve() for u in sys.argv[1:3]]
sys.path[:0]=[str(R),str(W)]
import download
download.model=W/'cache/model.safetensors'
import backbone
import marine
marine.model=W/'cache/fish.onnx'
def unit(x):return x/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def crop(im,box):
    x,y,u,v=box;p=.10*(u-x);q=.10*(v-y)
    l=max(0,int(np.floor(x-p)));r=min(im.shape[1],int(np.ceil(u+p)))
    a=max(0,int(np.floor(y-q)));b=min(im.shape[0],int(np.ceil(v+q)))
    return cv2.resize(im[a:b,l:r],(84,84),interpolation=cv2.INTER_CUBIC)[:,:,::-1]
def loadrows():
    p=W/'sample.csv'
    rows=list(csv.DictReader(p.open()))
    assert len({r['digest']for r in rows})==len(rows)
    if (R/'sample.csv').exists():assert digest(p)==digest(R/'sample.csv')
    return rows
def features(rows):
    y=marine.session(1)
    crops=[];bboxes=[]
    for n,row in enumerate(rows):
        p=W/'photos'/f"{int(row['photo'])}.jpg"
        assert digest(p)==row['digest']
        im=cv2.imread(str(p));assert im is not None
        h,w=im.shape[:2]
        boxes=marine.boxes(y,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),'whole')
        if boxes:b=boxes[0]
        else:b=[0,0,w,h,-1.]
        crops.append(crop(im,[0,0,w,h]))
        crops.append(crop(im,b[:4]))
        bboxes.append(b)
        if not (n+1)%12:print(n+1,'photographs',flush=True)
    m=backbone.Dino()
    z=np.vstack([m(np.stack(crops[i:i+24]))for i in range(0,len(crops),24)])
    return z.reshape(len(rows),2,-1),np.array(bboxes)
names=['Thalassoma bifasciatum','Halichoeres garnoti','Acanthurus coeruleus']
labels=['thbi_bluehead_wrasse','haga_yellowheaded_wrasse','acco_blue_tang']
def run():
    rows=loadrows();z,b=features(rows)
    np.savez_compressed(W/'representations.npz',z=z,b=b)
    path=V/'input/head.npz'
    print('Head SHA-256',digest(path))
    h=np.load(path)
    assert len(h['names'])==7
    cols=list(h['names'])
    dev=np.array([r['region']=='florida' for r in rows])
    truth=np.array([names.index(r['species'])for r in rows])
    results=[]
    for j,name in enumerate(['image','proposal']):
        x=z[:,j,:]
        f=unit(np.clip((x-h['mu'])/h['sd'],-5,5).astype(float))
        scores=softmax(f@h['coef'].T+h['intercept'],axis=1)
        f=unit(x.astype(float))
        means=unit(np.stack([f[dev&(truth==k)].mean(0) for k in range(3)]))
        sims=f@means.T
        for i in np.flatnonzero(~dev):
            r=dict(photo=rows[i]['photo'],input=name,fallback=int(b[i,-1]<0))
            r.update({'p_'+s:scores[i,k]for k,s in enumerate(cols)})
            r.update({'cos_'+s:sims[i,k]for k,s in enumerate(labels)})
            results.append(r)
    with (W/'heldout.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
if __name__=='__main__':run()

