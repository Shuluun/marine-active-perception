"""Carry the Florida crop centroids to the old Gulf set. Default is a score replay.

To recompute scores from the original v4 features use
python gulf.py --extract WORK V4 [--write]
No v4 image, weight, or feature array is distributed here.
"""
import collections
import csv
import gzip
import hashlib
import math
from pathlib import Path
import sys
from score import LABELS, NAMES, read, output

def optional_extract(work, v4):
    import numpy as np
    from scipy.special import softmax

    def unit(x):
        return x/np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))

    sample = read('sample.csv')
    assert sample == list(csv.DictReader((work/'sample.csv').open()))
    dev = np.array([r['region']=='florida' for r in sample])
    tax = np.array([NAMES.index(r['species']) for r in sample])
    # The second of the two views is the highest-ranking proposal.
    z = unit(np.load(work/'representations.npz')['z'][:, 1, :].astype(float))
    means = unit(np.stack([z[dev & (tax==k)].mean(0) for k in range(3)]))
    head = v4/'input/head.npz'
    sha = hashlib.sha256(head.read_bytes()).hexdigest()
    assert sha == '25d2433ac9cdea08be5db0de8f20e4142fd2a604b29ae4c9964c2c86d0beb6e5'
    h = np.load(head)
    cols = list(h['names'])

    def score(x):
        f = unit(np.clip((x-h['mu'])/h['sd'], -5, 5).astype(float))
        posterior = softmax(f@h['coef'].T + h['intercept'], axis=1)
        sim = unit(x.astype(float)) @ means.T
        return posterior, sim

    records = []
    def record(src, clip, track, chain, view, label, pred, p, s):
        row = dict(source=src, clip=clip, track=track, chain=chain, view=view,
                   label=label, original_prediction=pred)
        row.update({'p_'+name:v for name, v in zip(cols, p)})
        row.update({'cos_'+name:v for name, v in zip(LABELS, s)})
        records.append(row)

    a = np.load(v4/'sea/oracle33.npz')
    loc = {tuple(key):i for i,key in enumerate(a['keys'])}
    assert len(loc)==len(a['keys'])
    pp, ss = score(a['X'])
    with (v4/'sea/oracle33_tracks.csv').open() as f:
        truth = {(r['clip'], r['track']):r for r in csv.DictReader(f) if r['panel']=='original'}
    assert len(truth)==10
    with (v4/'sea/oracle33_frames.csv').open() as f:
        for r in csv.DictReader(f):
            if r['panel']!='original':
                continue
            i = loc[tuple(int(r[k]) for k in ('clip','frame','track'))]
            ref = truth[r['clip'],r['track']]
            assert a['digest'][i]==r['crop_sha256']
            assert r['label']==ref['label'] and cols[pp[i].argmax()]==r['pred']
            record('reference', r['clip'], r['track'], r['track'], r['frame'],
                   r['label'], ref['pred'], pp[i], ss[i])
    assert len(records)==74
    with gzip.open(v4/'stress/chains.csv.gz', 'rt') as f:
        rows = [r for r in csv.DictReader(f)
                if r['panel']=='old' and r['method']=='motion'
                and float(r['shift'])==0 and float(r['tau'])==0.50]
    for proto, cap, total in [('pooled','2',28), ('nested','10',176)]:
        tracks = [r for r in rows if r['protocol']==proto and r['cap']==cap]
        assert len(tracks)==total
        for cid, r in enumerate(tracks):
            # Do not use annotation fields to pick crops or calculate scores.
            x = np.load(v4/('emb/motion_'+r['clip']+'.npz'))['X']
            indices = [int(i) for i in r['indices'].split()]
            pp, ss = score(x[indices])
            assert len(indices)==int(r['n'])
            assert cols[pp.mean(0).argmax()]==r['pred']
            if r['truth']:
                assert r['truth']==truth[r['clip'],r['track']]['label']
                assert float(r['min_iou'])>=0.5
            for i, p, s in zip(indices, pp, ss):
                record(proto+cap, r['clip'], r['track'], cid, i, r['truth'], r['pred'], p, s)
    output('gulf_inputs.csv', records)

def aggregate(seq, size):
    base, adapted = collections.Counter(), collections.Counter()
    for r in seq:
        p = {k[2:]:float(v) for k,v in r.items() if k.startswith('p_')}
        assert len(p)==7 and abs(sum(p.values())-1)<1e-6
        w = {s:math.exp(float(r['cos_'+s])/0.05) for s in LABELS}
        mass = sum(p[s] for s in LABELS)
        if size==3:
            p = {k:p[k]/mass for k in LABELS}
            mass = 1.
        q = {**p, **{k:w[k]/sum(w.values())*mass for k in LABELS}}
        assert abs(sum(q.values())-1)<1e-6
        base.update(p)
        adapted.update(q)
    return max(base, key=base.get), max(adapted, key=adapted.get)

def replay():
    rows = read('gulf_inputs.csv')
    totals, details = [], []
    for src, n in [('reference',10), ('pooled2',28), ('nested10',176)]:
        groups = collections.defaultdict(list)
        for r in rows:
            if r['source']==src:
                groups[r['clip'],r['chain']].append(r)
        assert len(groups)==n
        if src=='reference':
            assert sum(map(len,groups.values()))==74
        for size in ([3,7] if src=='reference' else [7]):
            eligible, old, new = set(), set(), set()
            for (clip, chain), seq in groups.items():
                r = seq[0]
                assert all(len({v[k] for v in seq})==1 for k in ('label','track','original_prediction'))
                assert len({v['view'] for v in seq})==len(seq)
                before, after = aggregate(seq, size)
                if size==7:
                    assert before==r['original_prediction']
                if not r['label']:
                    continue
                key = (clip, r['track'])
                eligible.add(key)
                if r['label']==before:
                    old.add(key)
                if r['label']==after:
                    new.add(key)
                details.append(dict(source=src, classes=size, clip=clip, chain=chain, track=r['track'],
                                    label=r['label'], n=len(seq), frozen=before, adapted=after))
            totals.append(dict(source=src, classes=size, groups=n, targets=10, eligible=len(eligible),
                               frozen=len(old), adapted=len(new), gained=len(new-old), lost=len(old-new)))
    output('gulf_eligible.csv', details)
    output('gulf_summary.csv', totals)
    assert [r['frozen'] for r in totals if r['classes']==7]==[3,1,2]
    for row in totals:
        print(row)

if __name__=='__main__':
    if '--extract' in sys.argv:
        i = sys.argv.index('--extract')
        optional_extract(Path(sys.argv[i+1]), Path(sys.argv[i+2]))
    replay()
