"""Standard-library check, independently recalculating all grid and deletion scores."""
import csv, gzip, math, random
from collections import defaultdict
from pathlib import Path
from fractions import Fraction

D=Path(__file__).resolve().parent
def read(name):
    with open(D/name,encoding='utf-8') as f:
        return list(csv.DictReader(f))

with gzip.open(D/'observations.csv.gz','rt',encoding='utf-8') as f:
    data=list(csv.DictReader(f))

theta=85*math.pi/180
ca,sa=math.cos(theta),math.sin(theta)
def transform(x,y):return x*ca+y*sa,-x*sa+y*ca
x0=transform(-9,-21)[0]
y0=transform(8,-21)[1]
t0=float(data[0]['t'])
pts=[(*transform(float(d['x']),float(d['y'])),float(d['t'])-t0,
      int(d['conf001']),int(d['conf025'])) for d in data]
assert len(pts)==10026
assert sum(p[3] for p in pts)==21221 and sum(p[4] for p in pts)==18651
assert all(p[3]>=p[4] for p in pts)
random.Random(42).shuffle(pts)
def grid(w,m,dx=0,dy=0,sec=None,block=None):
    g=defaultdict(lambda:[0,0,0])
    for x,y,t,a,b in pts:
        if sec and math.floor(t/sec)==block:continue
        k=math.floor((x-x0)/w-dx),math.floor((y-y0)/w-dy)
        g[k][0]+=1
        g[k][1]+=a
        g[k][2]+=b
    valid={k:v for k,v in g.items() if v[0]>=m}
    top=7 if sec else (len(valid)+9)//10
    ranks=[]
    for i in (1,2):
        z={k:Fraction(row[i],row[0]) for k,row in valid.items()}
        keys=sorted(z,key=z.get,reverse=True)
        assert z[keys[top-1]]>z[keys[top]]
        ranks.append(keys[:top])
    return valid,ranks

def distance(u,v,w):
    return w*math.dist([sum(x)/len(x) for x in zip(*u)],
                       [sum(y)/len(y) for y in zip(*v)])

sens=read('sensitivity.csv')
assert len(sens)==36
for r in sens:
    w,m=int(r['width_m']),int(r['min_records'])
    valid,(a,b)=grid(w,m,float(r['x_offset_cells']),float(r['y_offset_cells']))
    assert len(valid)==int(r['eligible_cells'])
    assert sum(s[0] for s in valid.values())==int(r['retained_records'])
    assert len(set(a)&set(b))==float(r['intersection'])
    assert math.isclose(len(set(a)&set(b))/len(set(a)|set(b)),float(r['jaccard']))
    assert math.isclose(distance(a,b,w),float(r['shift_m']),abs_tol=1.e-9)
    assert math.isclose(distance(a[:1],b[:1],w),float(r['leader_shift_m']),abs_tol=1.e-9)

p,(a0,b0)=grid(2,5)
cells=sorted(p)
assert a0[0]==b0[1] and a0[1]==b0[0] and set(a0)==set(b0)
tab=read('primary_cells.csv')
assert len(tab)==len(p)==63
for k,r in zip(cells,tab):
    n,s,t=p[k]
    assert math.isclose(x0+2*k[0]+1,float(r['x']))
    assert math.isclose(y0+2*k[1]+1,float(r['y']))
    assert n==int(r['records'])
    assert math.isclose(s/n,float(r['mean001'])) and math.isclose(t/n,float(r['mean025']))
    assert float(r['top001'])==int(k in a0) and float(r['top025'])==int(k in b0)
z=read('delete_blocks.csv')
assert len(z)==98
for r in z:
    v,(a,b)=grid(2,5,sec=int(r['seconds']),block=int(r['block']))
    assert len(v)==int(r['eligible'])
    assert (set(a0)<=set(v))==bool(int(r['all_original_top7']))
    assert a[0]==cells[int(r['first001_row_index'])] and b[0]==cells[int(r['first025_row_index'])]
    assert int(r['original_swapped_pair'])==int(a[:2]==a0[:2] and b[:2]==b0[:2])
    assert int(r['top7_agree'])==int(set(a)==set(b))
    assert int(r['original_top7_both'])==int(set(a)==set(b)==set(a0))
    assert int(r['original_order7_both'])==int(a==a0 and b==b0)
print('PASS. Independently checked 63 cell means, 36 grid settings and 98 block omissions.')

