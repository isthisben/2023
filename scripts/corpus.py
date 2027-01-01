"""Pin independent calibration and validation prose. Never access a benchmark."""
import hashlib
from pathlib import Path
import urllib.request
import json

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/".cache"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
BASE = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"+REVISION+"/wikitext-2-raw-v1/"
FILES = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}

def corpus(name):
    import pyarrow.parquet as pq
    CACHE.mkdir(exist_ok=True,parents=True)
    file=CACHE/("wikitext-"+name+".parquet")
    expected=FILES[name]
    if not file.exists():
        with urllib.request.urlopen(BASE+name+"-00000-of-00001.parquet",timeout=75) as remote:
            data=remote.read(8<<20)
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError("WikiText digest does not match")
        file.write_bytes(data)
    if hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
        raise ValueError("WikiText cache differs from pinned archive")
    rows=pq.read_table(file,columns=["text"])["text"].to_pylist()
    return [s.strip() for s in rows if s.strip()]

if __name__=="__main__":
    for key in FILES:
        print(key,len(corpus(key)),"nonempty WikiText-2 rows")
