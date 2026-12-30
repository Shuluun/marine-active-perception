"""Read the CUREE JS_grid_survey census member only from Zenodo 16995714."""
from pathlib import Path
import hashlib
import io
import sys
import urllib.request as http
import zipfile

URL = "https://zenodo.org/records/16995714/files/data.zip"
SIZE = 5263779791

class Reader(io.RawIOBase):
    """Small seekable byte window for zipfile. No 5 GB archive download."""
    def __init__(self,url):
        self.url=url
        self.pos=0
        self.start=0
        self.buf=b""
        self.bytes=0
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,n,w=0):
        self.pos=(0,self.pos,SIZE)[w]+n
        return self.pos
    def read(self,k=-1):
        a=self.pos
        end=SIZE if k<0 else min(SIZE,a+k)
        self.pos=end
        if a>=end:return b""
        if a<self.start or end>self.start+len(self.buf):
            lo=max(0,a-200) if end==SIZE else a
            hi=min(SIZE,max(lo+65536,end))-1
            if hi-lo>7_800_000:raise ValueError("Unexpected member size")
            req=http.Request(self.url,headers={"Range":f"bytes={lo}-{hi}","Accept-Encoding":"identity"})
            with http.urlopen(req,timeout=45) as r:
                if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {lo}-{hi}/{SIZE}":
                    raise ValueError((r.status,r.headers.get("Content-Range")))
                d=r.read(hi-lo+2)
                if len(d)!=hi-lo+1:raise ValueError("Length mismatch")
            self.start=lo
            self.buf=d
            self.bytes+=len(d)
        return self.buf[a-self.start:end-self.start]

def fetch():
    for url in [URL,"https://zenodo.org/api/records/16995714/files/data.zip/content",URL+"?download=1"]:
        try:
            f=Reader(url)
            with zipfile.ZipFile(f) as z:
                m,=[m for m in z.infolist() if m.filename.endswith("JS_grid_survey/fish_census.csv") and "__MACOSX" not in m.filename]
                if m.file_size>50_000_000: raise ValueError("Unexpected CSV size")
                data=z.read(m)
            if hashlib.sha256(data).hexdigest()!="a2054659fd3a49f8dc29d480eddc904ff802b867bd9bc42a44310b1ce005f0c1":
                raise ValueError("Unexpected CSV hash")
            print("Downloaded",f.bytes,"bytes.",m.filename,len(data),hex(m.CRC),hashlib.sha256(data).hexdigest())
            return data
        except Exception as ex:
            print(type(ex).__name__,ex,file=sys.stderr)
    raise RuntimeError("No valid ZIP range response")
if __name__=="__main__":
    Path(sys.argv[1]).write_bytes(fetch())

