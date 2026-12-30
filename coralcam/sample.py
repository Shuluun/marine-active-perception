"""Optional sample construction using dated iNaturalist API snapshots stored separately.
Each public observer account contributes at most one observation in the entire panel."""
import hashlib,pathlib,json,csv,sys
from scipy.optimize import linear_sum_assignment
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]).resolve()
NAMES=['Thalassoma bifasciatum','Halichoeres garnoti','Acanthurus coeruleus']
def finger(v):return hashlib.sha256(('reef5|'+str(v['id'])).encode()).hexdigest()
def draw(region,excluded):
    lookup={}
    for i,species in enumerate(NAMES):
        pool=json.loads((ROOT/f'{region}{i}v2.json').read_text())['results']
        for a in sorted(pool,key=finger):
            who=a['user']['id']
            if who in excluded or a.get('obscured') or not a.get('location') or a['taxon']['name']!=species:continue
            ph=a['photos'][0]
            if ph.get('license_code') not in ('cc0','cc-by','cc-by-nc','cc-by-sa','cc-by-nc-sa'):continue
            if not ph['url'].endswith('/square.jpg') or not ph['url'].startswith('https://inaturalist-open-data.s3.amazonaws.com/photos/'):continue
            if a['quality_grade']!='research':continue
            lookup.setdefault((i,who),a)
    users=sorted({u for _,u in lookup})
    for n in range(18,0,-1):
        cost=np.array([[int(finger(lookup[(i%nclass,u)])[:8],16) if (i%nclass,u) in lookup else 10**14 for u in users]for i in range(n*3)])
        r,c=linear_sum_assignment(cost)
        if len(r)==3*n and np.max(cost[r,c])<10**14:break
    assert len(r)==3*n and np.max(cost[r,c])<10**14
    rows=[]
    for j,q in zip(r,c):
        i=j%3;user=users[q];a=lookup[i,user];ph=a['photos'][0]
        assert user not in excluded
        excluded.add(user)
        row=dict(region=region,species=NAMES[i],observation=a['id'],photo=ph['id'],license=ph['license_code'])
        rows.append(row)
    return rows
nclass=3
used=set()
rows=draw('antilles',used)+draw('florida',used)
assert len(used)==len(rows)==len({r['photo']for r in rows})
with (ROOT/'draw.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),'observations from',len(used),'distinct observer accounts')

