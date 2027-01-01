"""Lossless HTML envelope. Every chunk is independently entropy coded and verified."""
from pathlib import Path
import ctypes, hashlib, json, os, sys, time
from itertools import accumulate
import numpy as np
from weights import ROOT,CACHE,sha
from entropy import frequencies
RESERVED={0,10,13,27,38,45,60,62,129,141,143,144,157}
ALPHABET=bytes(i for i in range(256) if i not in RESERVED)
assert len(ALPHABET)==243==len(set(ALPHABET.decode('cp1252')))
START=b'<!--'
END=b'--><script>feed()</script>\n'
FOOTER=b'<script>seal()</script>\n</body></html>\n'
HEADER=512*1024
BLOCK=512*1024
lib=ctypes.CDLL(str(CACHE/'test/rans.dylib'))
lib.encode.argtypes=[ctypes.c_char_p,ctypes.c_uint32,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint32]
lib.decode.argtypes=[ctypes.c_uint32]
for name in ['input','output']:getattr(lib,name).restype=ctypes.c_void_p
out=ctypes.create_string_buffer(2*BLOCK+1024)

def encode(data):
    hist=np.bincount(np.frombuffer(data,'u1'),minlength=256)
    freq=np.array(frequencies(hist.tolist()),'<u4')
    n=lib.encode(data,len(data),freq.ctypes.data,out,len(out))
    if n<=0:raise ValueError(('encode',n))
    ctypes.memmove(lib.input(),out,n)
    if lib.decode(n)!=len(data) or ctypes.string_at(lib.output(),len(data))!=data:raise ValueError('rANS verification failed')
    return out[:n].translate(ALPHABET+bytes(13))

def pack(folder):
    cache=CACHE/folder
    spec=json.loads((cache/'quant.json').read_text())
    tensors=spec.pop('tensors')
    tmp=cache/'payload.partial'
    records=[];chunks=[];checks=[]
    state=hashlib.sha256()
    start=time.monotonic()
    with tmp.open('wb',buffering=8<<20) as f:
        f.seek(HEADER)
        for key,meta in tensors.items():
            src=cache/'raw'/key
            if sha(src)!=meta['sha256'] or src.stat().st_size!=meta['bytes']:raise ValueError('Incorrect tensor '+key)
            total=0
            if key!='bpe':assert meta['bytes']%4==0 and meta['bytes']<=128<<20
            with src.open('rb') as raw:
                while data:=raw.read(BLOCK):
                    block=encode(data)
                    chunks.append(len(block))
                    for part in (START,block,END):state.update(part);f.write(part)
                    if len(chunks)%16==0:checks.append(state.hexdigest());state=hashlib.sha256()
                    total+=1
            records.append([key,meta['bytes'],total])
            if len(records)%20==0:print(key,f.tell(),round(time.monotonic()-start,1),'s',flush=True)
        if len(chunks)%16:checks.append(state.hexdigest())
        f.write(FOOTER)
        total=f.tell()
    spec.update(records=records,chunks=chunks,checks=checks,bytes=sum(r[1] for r in records),
                htmlBytes=total,headerBytes=HEADER,overhead=len(START+END),quantSHA=sha(cache/'quant.json'))
    tmp.replace(cache/'payload.bin')
    (cache/'layout.json').write_text(json.dumps(spec,separators=(',',':')))
    print(folder,spec['params'],'params',len(chunks),'blocks',spec['bytes'],'decoded bytes',total,'HTML bytes',flush=True)
if __name__=='__main__':pack(sys.argv[1])
