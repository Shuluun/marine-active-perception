"""Independent threshold sensitivity audit of one CUREE visual survey."""
from pathlib import Path
import gzip, hashlib, itertools, math, sys
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
PREFIX='js_vanilla_mfd_v0_yolov5m_epoch50_1280p_js_full_detections_conf'
SHA='a2054659fd3a49f8dc29d480eddc904ff802b867bd9bc42a44310b1ce005f0c1'
FILE=D/'observations.csv.gz'
# experiments.yaml and src/utils.py in scripts.zip define local position and rotation.
THETA=np.deg2rad(-85)
ROT=np.array([[np.cos(THETA),-np.sin(THETA)],[np.sin(THETA),np.cos(THETA)]])
ORIGIN=(np.array(list(itertools.product([-9,8],[-21,-1])))@ROT.T).min(0)
FIELDS=['conf001','conf025']

def derive(raw):
    if hashlib.sha256(raw.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Unexpected upstream CSV hash')
    df=pd.read_csv(raw,float_precision='round_trip')
    assert (df[PREFIX+'0.25']==0).all()  # different all-zero column, excluded
    out=df[['bag_time','x','y',PREFIX+'001',PREFIX+'025']].copy()
    out.columns=['t','x','y']+FIELDS
    assert np.isfinite(out.values).all() and len(out)==10026
    assert (out[FIELDS].values%1==0).all()
    out[FIELDS]=out[FIELDS].astype(int)
    FILE.write_bytes(gzip.compress(out.to_csv(index=False).encode(),compresslevel=7,mtime=0))

def observations():
    t=pd.read_csv(FILE,float_precision='round_trip')
    assert len(t)==10026 and np.isfinite(t.values).all()
    assert np.all(np.diff(t.t)>0) and (t.conf001>=t.conf025).all()
    coords=t[['x','y']].values@ROT.T
    return t,coords,t[FIELDS].values

def weights(score):
    k=math.ceil(len(score)/10)
    cut=np.sort(score)[-k]
    gt=score>cut
    return gt+(score==cut)*((k-gt.sum())/(score==cut).sum())

def compare(coords,counts,w,m,fx,fy):
    origin=ORIGIN+w*np.array([fx,fy])
    ix=np.floor((coords-origin)/w).astype(int)
    cells,inv,n=np.unique(ix,axis=0,return_inverse=True,return_counts=True)
    use=n>=m
    pos=origin+w*(cells[use]+.5)
    means=np.stack([np.bincount(inv.ravel(),v)[use]/n[use] for v in counts.T])
    a,b=map(weights,means)
    k=int(round(a.sum()))
    assert np.isclose(b.sum(),k)
    overlap=float(np.minimum(a,b).sum())
    offset=np.linalg.norm((a-b)@pos/k)
    detail=pd.DataFrame(dict(x=pos[:,0],y=pos[:,1],records=n[use],
                             mean001=means[0],mean025=means[1],top001=a,top025=b))
    assert sum(means[0]==max(means[0]))==sum(means[1]==max(means[1]))==1
    leader_distance=np.linalg.norm(pos[means[0].argmax()]-pos[means[1].argmax()])
    result=dict(width_m=w,min_records=m,x_offset_cells=fx,y_offset_cells=fy,
                observed_cells=len(n),eligible_cells=int(use.sum()),retained_records=int(n[use].sum()),
                quota=k,intersection=overlap,shared=overlap/k,jaccard=overlap/(2*k-overlap),
                shift_m=offset,leader_shift_m=leader_distance,partial_weights=int((((a>0)&(a<1))|((b>0)&(b<1))).sum()),
                min_hot001=means[0,a>0].min(),min_hot025=means[1,b>0].min())
    return result,detail

def run():
    t,coords,counts=observations()
    print('Rotation-adjusted origin:',ORIGIN)
    print('Seconds:',t.t.iloc[-1]-t.t.iloc[0],'records:',len(t))
    print('Totals',counts.sum(0),'relative change',counts[:,1].sum()/counts[:,0].sum()-1)
    print('Changed rows',int((t.conf001!=t.conf025).sum()))
    rows=[]
    for w,m,fx,fy in itertools.product((1,2,4),(1,5,10),(0,.5),(0,.5)):
        obs,grid=compare(coords,counts,w,m,fx,fy)
        rows.append(obs)
        if (w,m,fx,fy)==(2,5,0,0):
            grid.to_csv(D/'primary_cells.csv',index=False)
            print('Primary',obs)
            print(grid[(grid.top001+grid.top025)>0].round(3).to_string(index=False))
    results=pd.DataFrame(rows)
    results.to_csv(D/'sensitivity.csv',index=False)
    print(results.groupby('width_m')[['shared','jaccard','shift_m']].agg(['min','median','max']))
    print('Exact agreement',int(results.shared.eq(1).sum()),'of',len(results))
    print('Partial tie counts',results.partial_weights.sum())
if __name__=='__main__':
    if len(sys.argv)>1: derive(Path(sys.argv[1]))
    run()

