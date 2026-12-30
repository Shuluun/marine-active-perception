"""Frozen DINOv2 ViT-S/14 features on normalized crops. No model code or pickle loading."""
from download import sha,model
import hashlib,math,time,numpy as np,torch,torch.nn.functional as F
from safetensors.torch import load_file
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
S=84
class Dino:
 def __init__(self,sz=S):
    assert hashlib.sha256(model.read_bytes()).hexdigest()==sha
    self.w=load_file(model,device='cpu');self.qkv=[]
    for i in range(12):
        p=f'encoder.layer.{i}.attention.attention.'
        self.qkv.append(tuple(torch.cat([self.w[p+j+'.'+k] for j in ['query','key','value']]) for k in ('weight','bias')))
    a=self.w['embeddings.position_embeddings']
    pos=F.interpolate(a[:,1:].reshape(1,37,37,384).permute(0,3,1,2),size=(sz//14,sz//14),mode='bicubic',align_corners=False).flatten(2).transpose(1,2)
    self.pos=torch.cat([a[:,:1],pos],dim=1)
    self.mean=torch.tensor([.485,.456,.406]);self.std=torch.tensor([.229,.224,.225])
 @torch.inference_mode()
 def __call__(self,batch):
    w=self.w
    p='embeddings.patch_embeddings.projection.'
    x=(torch.from_numpy(batch).float()/255.-self.mean)/self.std
    x=F.conv2d(x.permute(0,3,1,2),w[p+'weight'],w[p+'bias'],stride=14).flatten(2).transpose(1,2)
    x=torch.cat([w['embeddings.cls_token'].expand(len(x),-1,-1),x],dim=1)+self.pos
    def ln(x,k):return F.layer_norm(x,(384,),w[k+'.weight'],w[k+'.bias'],1e-6)
    def fc(x,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
    for i in range(12):
        p=f'encoder.layer.{i}.'
        q,k,v=F.linear(ln(x,p+'norm1'),*self.qkv[i]).reshape(len(x),x.size(1),3,6,64).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(x.shape)
        x=x+fc(z,p+'attention.output.dense')*w[p+'layer_scale1.lambda1']
        z=F.gelu(fc(ln(x,p+'norm2'),p+'mlp.fc1'))
        x=x+fc(z,p+'mlp.fc2')*w[p+'layer_scale2.lambda1']
    x=ln(x,'layernorm')
    z=torch.cat([F.normalize(x[:,0],dim=1),F.normalize(x[:,1:].mean(dim=1),dim=1)],dim=1)
    return z.numpy()
if __name__=='__main__':
 b=np.random.default_rng(97).integers(0,256,(64,S,S,3),dtype=np.uint8)
 d=Dino()
 for _ in range(2):
    t=time.monotonic();y=d(b);print(y.shape,np.mean(y[:,0]),time.monotonic()-t,flush=True)

