"""Cross-check local source metadata without storing names, observer IDs or coordinates here."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import sys
from score import NAMES, read

REGIONS = {'antilles': (11.75, -70.31, 12.78, -67.94),
           'florida': (24.4, -82., 26.99, -79.87)}

def audit(work):
    sample = read('sample.csv')
    users, photos, obs, digests = set(), set(), set(), set()
    totals = []
    for region, (south, west, north, east) in REGIONS.items():
        for i, name in enumerate(NAMES):
            p = work / f'{region}{i}v2.json'
            pool = json.loads(p.read_bytes())['results']
            lookup = {str(r['id']): r for r in pool}
            selection = [r for r in sample if r['region']==region and r['species']==name]
            assert len(selection)==18
            counts = Counter()
            for item in selection:
                r = lookup[item['observation']]
                assert r['taxon']['name']==name
                assert r['quality_grade']=='research' and not r['captive']
                assert not r['obscured'] and not r.get('geoprivacy')
                lat, lon = [float(x) for x in r['location'].split(',')]
                assert south<=lat<=north and west<=lon<=east
                assert '2024-01-01'<=r['observed_on']<='2026-12-15'
                ph = r['photos'][0]
                assert str(ph['id'])==item['photo'] and ph['license_code']==item['license']
                assert r['user']['id'] not in users
                users.add(r['user']['id'])
                photos.add(ph['id'])
                obs.add(r['id'])
                digests.add(item['digest'])
                counts['multiple_photos'] += int(len(r['photos'])>1)
                counts[r['observed_on'][:4]] += 1
            totals.append(dict(region=region, species=name, queried=len(pool),
                               observations=len(selection), multi_photo=counts['multiple_photos'],
                               year2024=counts['2024'], year2025=counts['2025'], year2026=counts['2026']))
    assert len(users)==len(photos)==len(obs)==len(digests)==len(sample)==108
    print('Distinct accounts, observation IDs, photo IDs, JPEG digests', len(users))
    if '--write' in sys.argv:
        out = Path(__file__).resolve().parent / 'sample_audit.csv'
        with out.open('w',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(totals[0]))
            writer.writeheader()
            writer.writerows(totals)
    else:
        assert read('sample_audit.csv')==[{k:str(v) for k,v in row.items()} for row in totals]

if __name__=='__main__':
    audit(Path(sys.argv[1]))
