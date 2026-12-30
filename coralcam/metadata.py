import sys
import json,subprocess,pathlib,collections,time
work=pathlib.Path(sys.argv[1])
work.mkdir(exist_ok=True,parents=True)
names=['Thalassoma bifasciatum','Halichoeres garnoti','Acanthurus coeruleus']
regions=dict(antilles=(11.75,-70.31,12.78,-67.94),florida=(24.4,-82.,26.99,-79.87))
for r,(s,w,n,e) in regions.items():
 for i,k in enumerate(names):
    f=work/pathlib.Path(r+str(i)+'v2.json');url='https://api.inaturalist.org/v1/observations?quality_grade=research&taxon_name='+k.replace(' ','%20')+'&photo_license=cc-by,cc0,cc-by-nc,cc-by-sa,cc-by-nc-sa&per_page=111&order_by=id&order=desc&d1=2024-01-01&d2=2026-12-15&swlat='+str(s)+'&swlng='+str(w)+'&nelat='+str(n)+'&nelng='+str(e)
    if not f.exists():
        subprocess.run(['curl','-LfsS','--max-time','40','--max-filesize','18000000',url,'-o',str(f)])
        time.sleep(1)
    if not f.exists():continue
    a=json.loads(f.read_text());b=[v for v in a['results'] if v['taxon']['name']==k and v['photos'][0]['license_code'] in ('cc-by','cc0','cc-by-nc','cc-by-sa','cc-by-nc-sa')]
    print(r,k,a['total_results'],len(b),len(set(v['user']['id'] for v in b)),len(set((v['user']['id'],v['observed_on']) for v in b)),flush=True)
