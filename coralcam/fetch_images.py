import hashlib,pathlib,csv,subprocess,time,sys,concurrent.futures
from pathlib import Path
ROOT=Path(sys.argv[1]).resolve()
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def fetch(r):
    p=ROOT/'photos'/f"{int(r['photo'])}.jpg";p.parent.mkdir(exist_ok=True)
    if not p.exists():
        url=f"https://inaturalist-open-data.s3.amazonaws.com/photos/{int(r['photo'])}/medium.jpg"
        cmd=['curl','-fsSL','--max-time','36','--retry','1','--max-filesize','1600000',url,'-o',str(p)]
        if subprocess.run(cmd).returncode: return False
    assert p.read_bytes().startswith(b'\xff\xd8')
    if 'digest' in r:assert r['digest']==sha(p)
    r['digest']=sha(p)
    return True
if __name__=='__main__':
    start='--initial' in sys.argv
    source=ROOT/'draw.csv' if start else Path(__file__).parent/'sample.csv'
    rows=list(csv.DictReader(source.open()))
    assert len(rows)<=108
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results=list(ex.map(fetch,rows))
    keep=[r for r,k in zip(rows,results) if k]
    assert len(keep)==len({r['digest']for r in keep})
    print(len(keep),'distinct images of',len(rows),'selected')
    if not start:assert all(results)
    with (ROOT/'sample.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(keep[0]));w.writeheader();w.writerows(keep)

