"""Build both CPU paths with the minimum practical fixed-size memory."""
from pathlib import Path
import os,json,subprocess,sys
from weights import ROOT,CACHE,config
size=sys.argv[1]
spec=config(size)
dest=CACHE/size
dest.mkdir(exist_ok=True,parents=True)
env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(CACHE/'zig-global'),ZIG_LOCAL_CACHE_DIR=str(CACHE/'zig-local'))
# Tensor payload plus 128 MiB of KV, 48 MiB of GDN and scratch space.
cap=(2144 if size=='4B' else 4064)*1048576
for relaxed in (False,True):
    result=dest/('dot.wasm' if relaxed else 'portable.wasm')
    cmd=[sys.executable,'-m','ziglang','cc','-target','wasm32-freestanding','-O3',
         '-DV='+str(spec['vocab']),'-DD='+str(spec['dim']),'-DFF='+str(spec['width']),'-DTIED='+str(int(spec['tied'])),
         '-msimd128','-mbulk-memory','-ffast-math','-nostdlib','-fno-builtin','-fno-stack-protector',
         '-Wl,--no-entry','-Wl,--export-memory','-Wl,--strip-all',
         '-Wl,--initial-memory='+str(cap),'-Wl,--max-memory='+str(cap)]
    if relaxed:cmd.extend(['-mrelaxed-simd','-DRELAXED'])
    cmd.extend([str(ROOT/'src/cpu.c'),'-o',str(result)])
    subprocess.run(cmd,check=True,env=env)
    print(size,result.name,result.stat().st_size,cap,flush=True)
