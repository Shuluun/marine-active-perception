"""Audit the published CoralCam metadata and construct a split by source video.
Default is an offline replay of the aggregate record. --source PATH or --fetch verifies upstream data."""
from pathlib import Path
import urllib.request,sys,hashlib,csv,json,collections
D=Path(__file__).resolve().parent
REV='3e5d6b6b2e9ea28b7dca828206a4ad4691c015e5'
URL='https://raw.githubusercontent.com/team-wildfin/wildfin-mini/'+REV+'/data/organization/splits/coralcam.json'
SHA='2bace0459afcfeb4a3e18948caf29ffa5e355f3477447f2f5a7ce70a6ae8f2ec'
def load():
    if '--fetch' in sys.argv:
        with urllib.request.urlopen(URL,timeout=45) as f:raw=f.read(30000)
    elif '--source' in sys.argv:raw=Path(sys.argv[sys.argv.index('--source')+1]).read_bytes()
    else:
        with (D/'by_video.csv').open() as f:
            return {r['video']:{k:int(r[k]) for k in ('train','val','test')}for r in csv.DictReader(f)}
    assert hashlib.sha256(raw).hexdigest()==SHA
    c=collections.defaultdict(collections.Counter)
    for key,split in json.loads(raw).items():
        video,tid=key.rsplit('_',1)
        assert tid.isdigit() and split in ('train','val','test')
        c[video][split]+=1
    return c
def audit():
    counts=load();rows=[]
    for i,v in enumerate(sorted(counts,key=lambda v:hashlib.sha256(('coralcam-v1/'+v).encode()).hexdigest())):
        rows.append(dict(video=v,train=counts[v]['train'],val=counts[v]['val'],test=counts[v]['test'],grouped='train' if i<7 else 'val' if i<9 else 'test'))
    assert [sum(y[t]for y in rows)for t in ['train','val','test']]==[129,21,63]
    assert sum(y['test']for y in rows if y['train'])==63
    assert sum(all(y[k]>0 for k in ('train','val','test'))for y in rows)==len(rows)==12
    if '--write' in sys.argv:
        with (D/'by_video.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    else:
        with (D/'by_video.csv').open() as f:assert list(csv.DictReader(f))==[{k:str(v)for k,v in r.items()}for r in rows]
    print('CoralCam. 12/12 source-video IDs in all three official partitions. 63/63 test keys share video with train.')
    print('Proposed 7/2/3 video grouping, track counts', {s:sum(y['train']+y['val']+y['test']for y in rows if y['grouped']==s)for s in ['train','val','test']})
if __name__=='__main__':audit()

