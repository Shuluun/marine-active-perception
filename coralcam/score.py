"""Offline results replay. Inputs are model scores on observations and prototype cosine similarities."""
import csv,math,sys
from pathlib import Path
D=Path(__file__).resolve().parent
NAMES=['Thalassoma bifasciatum','Halichoeres garnoti','Acanthurus coeruleus']
LABELS=['thbi_bluehead_wrasse','haga_yellowheaded_wrasse','acco_blue_tang']
def read(n):
    with (D/n).open()as f:return list(csv.DictReader(f))
def output(name,rows):
    if '--write' in sys.argv:
        with (D/name).open('w')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    else:assert read(name)==[{k:str(v)for k,v in r.items()}for r in rows]
def run():
    sample=read('sample.csv')
    assert len({r['digest'] for r in sample})==len(sample)==len({r['observation']for r in sample})
    m={r['photo']:LABELS[NAMES.index(r['species'])]for r in sample if r['region']=='antilles'}
    pairs=read('heldout.csv');assert len(pairs)==2*len(m)
    totals=[];details=[]
    for view in ['image','proposal']:
        src=[r for r in pairs if r['input']==view]
        assert len(src)==len(m) and set(r['photo']for r in src)==set(m)
        for size in [3,7]:
            tab=[]
            for r in src:
                truth=m[r['photo']]
                p={k[2:]:float(x)for k,x in r.items() if k.startswith('p_')}
                assert len(p)==7 and abs(sum(p.values())-1)<1e-6
                w={s:math.exp(float(r['cos_'+s])/0.05)for s in LABELS}
                if size==3:p={k:p[k]for k in LABELS}
                tgt=sum(p[k]for k in LABELS)
                q={**p,**{s:w[s]/sum(w.values())*tgt for s in LABELS}}
                assert abs(sum(p.values())-sum(q.values()))<1e-6
                before=max(p,key=p.get);after=max(q,key=q.get)
                rec=dict(photo=r['photo'],view=view,classes=size,label=truth,frozen=before,adapted=after,base=int(before==truth),adapt=int(after==truth))
                tab.append(rec);details.append(rec)
            for g in ['all']+LABELS:
                chunk=[r for r in tab if g=='all' or r['label']==g]
                totals.append(dict(view=view,classes=size,group=g,n=len(chunk),frozen=sum(r['base']for r in chunk),adapted=sum(r['adapt']for r in chunk),gained=sum(r['adapt']>r['base']for r in chunk),lost=sum(r['adapt']<r['base']for r in chunk)))
        print(view,len(src),'examples, missing-box fallbacks',sum(int(r['fallback'])for r in src))
    output('predictions.csv',details);output('summary.csv',totals)
    print('view / options / correct before and after Florida prototype adaptation')
    for r in totals:
        if r['group']=='all':print(r['view'],r['classes'],r['frozen'],r['adapted'],'of',r['n'])
if __name__=='__main__':run()

