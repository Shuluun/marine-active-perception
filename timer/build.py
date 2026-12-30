"""Build a local pilot from complete crops. No raw frame, model output or policy enters the page."""
from pathlib import Path
import argparse, base64, csv, hashlib, json
from collections import defaultdict

HERE = Path(__file__).resolve().parent

def table(path):
    with path.open(newline="", encoding="utf8") as h:
        return list(csv.DictReader(h))

def key(r):
    return int(r["clip"]), tuple(map(int, r["indices"].split()))

def token(k):
    clip, ids = k
    return hashlib.sha256(f"reef-v5-order:{clip}:{' '.join(map(str, ids))}".encode()).hexdigest()

def assemble(folder, outfile, crosswalk):
    from PIL import Image
    rows = [r for r in table(HERE.parent/'selection/queues.csv') if 1009 <= int(r["clip"]) <= 1012]
    queues = defaultdict(dict)
    for r in rows:
        k = key(r)
        assert r["rule"] not in queues[k]
        queues[k][r["rule"]] = int(r["rank"]) + 1
    manifest = defaultdict(list)
    for r in table(folder / 'manifest.csv'):
        manifest[key(r)].append(r)
    assert set(queues) == set(manifest) and len(queues) == 57
    for method, pair in [('diversity',(27,65)),('confidence',(26,66)),('v4',(21,72))]:
        keys = [k for k in queues if method in queues[k]]
        assert (len(keys), sum(len(k[1]) for k in keys)) == pair
    deck, links = [], []
    for k in sorted(queues, key=token):
        views = sorted(manifest[k],key=lambda r:int(r["view"]))
        assert [int(r["index"]) for r in views] == list(k[1])
        assert [int(r["frame"]) for r in views] == list(range(int(views[0]["frame"]),int(views[0]["frame"])+len(views)))
        imgs = []
        for v in views:
            path = folder / v['crop']
            assert path.resolve().parent == folder.resolve()
            with Image.open(path) as img:
                assert img.format=='PNG' and max(img.size)<=320
                img.verify()
            imgs.append(base64.b64encode(path.read_bytes()).decode('ascii'))
        rid = token(k)[-12:]
        deck.append([rid, imgs])
        links.append([rid,k[0],' '.join(map(str,k[1])),*[queues[k].get(m,'') for m in ('diversity','confidence','v4')]])
    assert len(set(d[0] for d in deck))==57 and sum(len(d[1]) for d in deck)==159
    page = (HERE/'pilot.html.in').read_text(encoding="utf8").replace('@@DECK@@', json.dumps(deck,separators=(',',':')))
    outfile.write_text(page,encoding="utf8")
    if crosswalk:
        with crosswalk.open('w',newline='',encoding="utf8") as h:
            out=csv.writer(h)
            out.writerow(['item','clip','indices','diversity_rank','confidence_rank','v4_rank'])
            out.writerows(links)
    print(f"Verified {len(rows)} queue entries, {len(deck)} distinct reports, 159 views. Built {outfile.name}.")

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--crosswalk", type=Path, help="Optional analyst-only key. Keep away from reviewers.")
    args=parser.parse_args()
    assemble(args.folder,args.output,args.crosswalk)
