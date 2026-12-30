"""Frozen external detector. Input files are frames only. Do not read any truth tables."""
from pathlib import Path
import hashlib,csv,gzip,time,sys,os,subprocess
import numpy as np
import cv2
cv2.setNumThreads(1)
model=Path('cache/fish.onnx')
url="https://huggingface.co/akridge/yolo11-fish-detector-grayscale/resolve/ee89537a26ba73122c1ca99c58ff23a91b361fda/train/weights/yolo11n-fish-detector-grayscale.onnx"
sha="afadfaaf185894b4ca53a59c6ab36215f60d7bb66cd029bc6456e205be14a7e1"
def session(threads):
    if not model.is_file():raise FileNotFoundError(model)
    assert model.stat().st_size==10564655 and hashlib.sha256(model.read_bytes()).hexdigest()==sha
    cv2.setNumThreads(threads)
    m=cv2.dnn.readNetFromONNX(str(model))
    m.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    m.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return m
def predict(m,img):
    H,W=img.shape
    r=640/max(H,W)
    h=round(H*r);w=round(W*r)
    top=(640-h)//2;left=(640-w)//2
    a=np.full((640,640),114,dtype=np.uint8)
    a[top:top+h,left:left+w]=cv2.resize(img,(w,h),interpolation=cv2.INTER_LINEAR)
    z=np.tile(a.astype('f')[None,None]/255.,(1,3,1,1))
    m.setInput(z)
    y=m.forward()[0].T
    assert y.shape==(8400,5)
    assert np.isfinite(y).all() and (y[:,4]>=0).all() and (y[:,4]<=1).all()
    u=y[(y[:,4]>0)&(y[:,0]>=left)&(y[:,1]>=top)&(y[:,0]<left+w)&(y[:,1]<top+h)].astype('d')
    center=u[:,0:2].copy()
    u[:,0:2]=center-u[:,2:4]/2
    u[:,2:4]=center+u[:,2:4]/2
    u[:,[0,2]]=np.clip((u[:,[0,2]]-left)*W/w,0,W)
    u[:,[1,3]]=np.clip((u[:,[1,3]]-top)*H/h,0,H)
    u=u[(u[:,2]>u[:,0])&(u[:,3]>u[:,1])]
    return u
def boxes(m,g,kind):
    h,w=g.shape
    if kind=='tiles': tw=round(w*.60);th=round(h*.60);ids=[(x,y) for y in [0,h-th] for x in [0,w-tw]]
    else:tw,th=w,h;ids=[(0,0)]
    data=[]
    for x,y in ids:
        p=predict(m,g[y:y+th,x:x+tw])
        p+=np.array([x,y,x,y,0])
        data.append(p)
    q=np.vstack(data)
    q=q[np.argsort(-q[:,4],kind='stable')]
    # Exact top-100 NMS. No label-specific or test-specific confidence cutoffs.
    out=[]
    while len(q) and len(out)<100:
        best=q[0];out.append(best)
        q=q[1:]
        inside=np.maximum(0,np.minimum(q[:,2:4],best[2:4])-np.maximum(q[:,:2],best[:2]))
        inter=inside[:,0]*inside[:,1]
        areas=(q[:,2]-q[:,0])*(q[:,3]-q[:,1])
        area=(best[2]-best[0])*(best[3]-best[1])
        q=q[inter<=.50*(area+areas-inter)]
    return out
