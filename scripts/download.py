"""Public files only, no runtime code imported from the checkpoint."""
from pathlib import Path
import hashlib, json, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[1]
def verify(p,spec):
    if p.stat().st_size!=spec['bytes']:return False
    if spec['sha256']:
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==spec['sha256']
    return hashlib.sha1(f"blob {spec['bytes']}\0".encode()+p.read_bytes()).hexdigest()==spec['oid']
def obtain(size,meta):
    lock=json.loads((ROOT/'scripts'/f'{size}.lock.json').read_text())
    target=ROOT/'models'/size
    target.mkdir(exist_ok=True,parents=True)
    for name,spec in lock['files'].items():
        if name.endswith('.safetensors')==meta:continue
        p=target/name
        if p.exists():
            if not verify(p,spec):raise ValueError(p)
            continue
        part=p.with_suffix(p.suffix+'.part')
        url=f"https://huggingface.co/{lock['repo']}/resolve/{lock['revision']}/{name}"
        start=time.time()
        print('Downloading',size,name,spec['bytes'],flush=True)
        if not part.exists() or part.stat().st_size!=spec['bytes']:
            subprocess.run(['curl','-fsSL','--connect-timeout','20','--speed-time','90','--speed-limit','4096','--max-time','3600','--max-filesize',str(spec['bytes']),'--retry','3','--proto','=https','--proto-redir','=https','-C','-','-o',str(part),url],check=True)
        if not verify(part,spec):raise ValueError('digest: '+name)
        part.rename(p)
        print('Verified',size,name,round(time.time()-start,1),'s',flush=True)
if __name__=='__main__':
    for meta in [True,False]:
        for size in sys.argv[1:]:
            assert size in ('4B','9B')
            obtain(size,meta)
