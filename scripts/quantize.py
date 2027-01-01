"""Quantize the Qwen text stack on clean prose and synthetic instructions.

No benchmark task, item, answer, or output is read by this program. Calibration
uses original transformer activations. One contiguous band of the damped
second moment and one matrix are resident at a time. Corrected rounding
depends only on prior columns of the current band.
"""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VECLIB_MAXIMUM_THREADS='6')
from pathlib import Path
import ctypes, sys, json, time, signal, hashlib
import numpy as np
from scipy.linalg.lapack import spotrf,strtri
from weights import Source,config,vocab_plan,tokenizer,ROOT,CACHE,sha,layer_names,trimmed_tokenizer,dequant
from corpus import corpus
from chat_calibration import samples
from tokenizers import Tokenizer
Q=ctypes.CDLL(str(CACHE/'test/quant.dylib'))
Q.solve.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*3
Q.solve.restype=ctypes.c_int

def solve(w,imp,feedback):
    w=w.copy(order='C')
    rows,d=w.shape
    assert w.dtype==np.float32 and d%128==0 and rows*d<2**31
    imp=np.ascontiguousarray(imp,dtype='<f4')
    assert imp.shape==(d,) and np.all(imp>=0) and np.isfinite(imp).all() and np.isfinite(w).all()
    if feedback is not None:
        assert feedback.flags.c_contiguous and feedback.dtype==np.float32 and feedback.shape==(d,d)
    arrays=(w,feedback,imp,np.empty((rows,d//2),'u1'),np.empty((rows,d//64),'<f2'),np.empty((rows,128),'<f4'))
    if Q.solve(*(x.ctypes.data if x is not None else None for x in arrays),rows,d,int(feedback is not None)):
        raise ValueError('Invalid tile')
    assert np.isfinite(arrays[4]).all() and (arrays[4]!=0).all()
    return arrays[3:5]

def precondition(x,damp=.025):
    # H = U U^T, U upper triangular via reverse Cholesky. T = U^-1,
    # scaled to unit diagonal, supplies the same feedback as factoring H^-1.
    d=x.shape[1]
    h=x.T@x/np.float32(len(x))
    diag=h.diagonal().copy()
    avg=np.mean(diag)
    floor=max(float(avg)*damp,1e-14)
    h.ravel()[::d+1]+=floor
    L,status=spotrf(np.asfortranarray(h[::-1,::-1]),lower=True,overwrite_a=True)
    if status:raise ValueError(('Cholesky',status,d,avg,diag.max()))
    diagL=L.diagonal().copy()
    inv,status=strtri(L,lower=True,overwrite_c=True)
    if status:raise ValueError(('inverse',status))
    T=np.ascontiguousarray(inv[::-1,::-1])
    T*=diagL[::-1,None]
    assert np.allclose(T.diagonal(),1) and np.isfinite(T).all()
    return np.sqrt((diag+floor)/(avg+floor)),T

def quant(w,x=None,band=4096):
    n,d=w.shape
    if x is None:
        return solve(w,np.ones(d,np.float32),None)
    assert x.shape[1]==d and d%128==0
    parts=[]
    for j in range(0,d,band):
        values=w[:,j:j+band]
        imp,T=precondition(np.ascontiguousarray(x[:,j:j+band]))
        parts.append(solve(values,imp,T))
        del T
    return tuple(np.concatenate(a,axis=1) for a in zip(*parts))

def calibration(root,rows):
    reference=Tokenizer.from_str(json.dumps(trimmed_tokenizer(root/'tokenizer.json',rows),ensure_ascii=False))
    train=corpus('train')
    rng=np.random.default_rng(34905)
    text=['\n\n'.join(train[start:start+16]) for start in rng.integers(10,len(train)-16,24)]
    prose=[a.ids[:512] for a in reference.encode_batch(text,add_special_tokens=False) if len(a.ids)>=512][:20]
    chat=[]
    for p,r in samples():chat.extend(reference.encode(p+r).ids)
    assert len(prose)==20 and len(chat)>12*512
    return np.vstack([np.asarray(prose),np.array(chat[:12*512]).reshape(12,512)])

def serialize(path,*parts):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        for part in parts:f.write(memoryview(part).cast('B'))
    tmp.replace(path)

def memory():
    import mlx.core as mx
    return round(mx.get_peak_memory()/1e6)

def run_layer(i,cfg,tensors,hidden):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.qwen3_5 import DecoderLayer,TextModelArgs
    args=TextModelArgs.from_dict(json.loads((ROOT/'models'/cfg['model']/'config.json').read_text())['text_config'])
    layer=DecoderLayer(args,i)
    params=[]
    for k,v in tensors.items():
        data=mx.array(v)
        if 'conv1d.weight' in k:data=data.moveaxis(2,1)
        if not k.endswith('A_log'):data=data.astype(mx.bfloat16)
        params.append((k,data))
    layer.load_weights(params,strict=True)
    layer.eval()
    class Trace(nn.Module):
        def __init__(self,module):
            super().__init__()
            self.module=module
        def __call__(self,x):
            self.inputs=x
            return self.module(x)
    if layer.is_linear:
        a=layer.linear_attn
        a.out_proj=out=Trace(a.out_proj)
        a.in_proj_qkv=proj=Trace(a.in_proj_qkv)
    else:
        a=layer.self_attn
        a.o_proj=out=Trace(a.o_proj)
        a.q_proj=proj=Trace(a.q_proj)
    layer.mlp.gate_proj=gate=Trace(layer.mlp.gate_proj)
    layer.mlp.down_proj=down=Trace(layer.mlp.down_proj)
    inputs={k:[] for k in ('proj','out','gate','down')}
    nexts=[]
    for b in range(0,len(hidden),4):
        h=mx.array(hidden[b:b+4]).astype(mx.bfloat16)
        y=layer(h,None if layer.is_linear else 'causal')
        mx.eval(y,proj.inputs,out.inputs,gate.inputs,down.inputs)
        nexts.append(np.asarray(y.astype(mx.float32)))
        for key,mod in zip(inputs,(proj,out,gate,down)):
            x=mod.inputs
            inputs[key].append(np.asarray(x.astype(mx.float16).reshape(-1,x.shape[-1])))
    stacked={k:np.concatenate(v) for k,v in inputs.items()}
    assert all(np.isfinite(v).all() for v in stacked.values())
    return np.concatenate(nexts),stacked

def build(size,limit=32):
    signal.alarm(300)
    import mlx.core as mx
    mx.set_cache_limit(256<<20)
    mx.set_memory_limit(3900<<20)
    t0=time.monotonic()
    cfg=config(size)
    root=ROOT/'models'/size
    dest=CACHE/size/'raw'
    dest.mkdir(exist_ok=True,parents=True)
    revision=hashlib.sha256(''.join(sha(ROOT/'scripts'/name) for name in ['quantize.py','quant.c','weights.py','corpus.py','chat_calibration.py',size+'.lock.json']).encode()).hexdigest()
    marker=dest.parent/'quant-revision'
    if marker.exists() and marker.read_text()!=revision:raise ValueError('Quantizer changed. Use a fresh cache.')
    marker.write_text(revision)
    source=Source(size)
    rows=vocab_plan(cfg['vocab'])
    ids=calibration(root,rows)
    hidden=source.tensor('embed_tokens.weight',rows[ids])
    print(size,'checked source',source.params,'calibration tokens',ids.size,'t',round(time.monotonic()-t0,1),flush=True)
    cfg.update(sha=source.lock['revision'],params=source.params-(248320-len(rows))*cfg['dim']*(1 if cfg['tied'] else 2),
               sourceParams=source.params,quantRevision=revision,calibrationSHA=hashlib.sha256(ids.astype('<u4').tobytes()).hexdigest())
    serialize(dest/'bpe',tokenizer(root/'tokenizer.json',rows))
    for k,stem in [('embed_tokens.weight','head' if cfg['tied'] else 'embed')]+([] if cfg['tied'] else [('lm_head.weight','head')]):
        for j,slice_ids in enumerate(np.split(rows,4)):
            target=dest/f'{stem}.{j}'
            if target.exists():
                source.used.add(k)
                continue
            raw=source.tensor(k,slice_ids)
            serialize(target,*quant(raw))
            del raw
        print(stem,round(time.monotonic()-t0,1),'s',flush=True)
    serialize(dest/'norm',source.tensor('norm.weight'))
    for i in range(limit):
        signal.alarm(300)
        if (CACHE/'PAUSE').exists():raise SystemExit('Paused')
        layer=source.layer(i)
        names,matrices=layer_names(i)
        serialize(dest/f'{i}.norm',*[np.ascontiguousarray(layer[k]) for k in names])
        if i%4!=3:
            ab=np.concatenate([layer[f'linear_attn.in_proj_{s}.weight'] for s in ('a','b')]).view(np.uint32)
            assert not (ab&65535).any()
            serialize(dest/f'{i}.ab',(ab>>16).astype('<u2'))
        hidden,activations=run_layer(i,cfg,layer,hidden)
        mx.clear_cache()
        stats=[]
        for kind,names in matrices.items():
            slot='in' if kind=='proj' else kind
            target=dest/f'{i}.{slot}'
            if target.exists():continue
            w=np.concatenate([layer.pop(k) for k in names])
            x=activations.pop(kind).astype(np.float32)
            assert np.isfinite(x).all()
            codes,scales=quant(w,x)
            serialize(target,codes,scales)
            # Calibration reconstruction error for implementation checks only.
            err=dequant(codes[:256],scales[:256])-w[:256]
            relative=np.mean((x[:256]@err.T)**2)/np.mean((x[:256]@w[:256].T)**2)
            stats.append(round(float(relative),6))
            del w,x,codes,scales
        print('layer',i+1,stats,'mx peak MB',memory(),'total',round(time.monotonic()-t0,1),'s',flush=True)
        del layer,activations
    signal.alarm(0)
    if limit==32:
        assert set(source.mapping)==source.used,set(source.mapping)-source.used
        keys=['bpe']+([] if cfg['tied'] else [f'embed.{i}' for i in range(4)])+[f'head.{i}' for i in range(4)]+['norm']
        for i in range(32):
            keys.extend([f'{i}.{slot}' for slot in ('in','out','norm','gate','down','ab') if slot!='ab' or i%4!=3])
        cfg['tensors']={k:{'bytes':(dest/k).stat().st_size,'sha256':sha(dest/k)} for k in keys}
        assert set(keys)=={p.name for p in dest.iterdir()}
        (dest.parent/'quant.json').write_text(json.dumps(cfg,indent=2)+'\n')
        print(size,cfg['params'],'params',sum(x['bytes'] for x in cfg['tensors'].values()),'bytes',round(time.monotonic()-t0,1),'s')
if __name__=='__main__':build(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 32)
