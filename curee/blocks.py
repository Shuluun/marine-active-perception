"""Post hoc leave-one-time-block-out check. All blocks use identical spatial coordinates."""
import csv
import numpy as np
import pandas as pd
from audit import D,observations,ORIGIN

def rank(v,k):
    thresh=np.sort(v)[-k]
    gt=v>thresh
    return gt+(v==thresh)*((k-gt.sum())/(v==thresh).sum())

def execute():
    t,xy,c=observations()
    elapsed=t.t.to_numpy()-t.t.iat[0]
    ix=np.floor((xy-ORIGIN)/2).astype(int)
    cells,inv=np.unique(ix,axis=0,return_inverse=True)
    inv=inv.ravel()
    def res(take):
        idx=inv[take]
        n=np.bincount(idx,minlength=len(cells))
        num=np.stack([np.bincount(idx,weights=z,minlength=len(cells)) for z in c[take].T])
        mean=np.where(n>=5,num/np.maximum(n,1),-np.inf)
        assert (n>=5).sum()>=7
        order=np.stack([np.argsort(-a,kind='stable')for a in mean])
        assert np.all(np.take_along_axis(mean,order[:,:2],1)[:,0]>np.take_along_axis(mean,order[:,:2],1)[:,1])
        return n,mean,order,np.stack([rank(v,7)for v in mean])
    n0,val0,o0,w0=res(np.ones(len(xy),dtype=bool))
    assert np.array_equal(w0[0],w0[1])
    a,b=o0[0,:2]
    assert np.array_equal(o0[1,:2],[b,a])
    print('Top pair A and B:',cells[[a,b]])
    for j in (a,b):
        q=elapsed[inv==j]
        print('Cell',j,'time bounds',q.min(),q.max(),'long gaps',sum(np.diff(q)>1))
    rows=[]
    for sec in (30,60,120):
        bidx=np.floor(elapsed/sec).astype(int)
        for h in np.unique(bidx):
            keep=bidx!=h
            n,val,order,w=res(keep)
            shared=float(np.minimum(w[0],w[1]).sum())
            old=np.minimum(w,w0).sum(1)
            both=n[a]>=5 and n[b]>=5
            rows.append(dict(seconds=sec,block=h,from_s=h*sec,to_s=min((h+1)*sec,elapsed[-1]),
                removed=int((~keep).sum()),eligible=int((n>=5).sum()),all_cells=int((n>=5).all()),
                both_leaders=int(both),all_original_top7=int((n[w0[0]>0]>=5).all()),
                left_A=int(n[a]),left_B=int(n[b]),
                first001_row_index=int(order[0,0]),first025_row_index=int(order[1,0]),
                first_different=int(order[0,0]!=order[1,0]),
                original_first_both=int(order[0,0]==a and order[1,0]==b),
                original_swapped_pair=int(np.array_equal(order[:,:2],o0[:,:2])),
                top7_shared=shared,top7_agree=int(shared==7),
                original_overlap001=old[0],original_overlap025=old[1],
                original_top7_both=int(min(old)==7),original_order7_both=int(np.array_equal(order[:,:7],o0[:,:7]))))
    q=pd.DataFrame(rows)
    q.to_csv(D/'delete_blocks.csv',index=False)
    cols=['all_cells','both_leaders','all_original_top7','first_different','original_first_both',
          'original_swapped_pair','top7_agree','original_top7_both','original_order7_both']
    out=[]
    for label,portion in [('all',q),('both_leaders',q[q.both_leaders==1]),
                          ('all_original_top7',q[q.all_original_top7==1]),('all_cells',q[q.all_cells==1])]:
        for sec,z in portion.groupby('seconds'):
            out.append(dict(condition=label,sec=sec,blocks=len(z),min_eligible=z.eligible.min(),max_eligible=z.eligible.max(),**z[cols].sum().to_dict()))
    out=pd.DataFrame(out)
    out.to_csv(D/'delete_summary.csv',index=False)
    print(out.to_string(index=False))
if __name__=='__main__': execute()

