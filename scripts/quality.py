"""Small independent MLX reference. Does not read evaluation prompts or labels.

Run one layer at a time with the original library's DecoderLayer. Compare
identical text, vocabulary and FP32 arithmetic for source, round-to-nearest
and calibrated models. Save reference logits for direct HTML testing.
"""
from pathlib import Path
import os,json,sys,time,signal,hashlib
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VECLIB_MAXIMUM_THREADS='5')
import numpy as np
from tokenizers import Tokenizer
from weights import Source,config,vocab_plan,ROOT,CACHE,sha,layer_names,trimmed_tokenizer,read_matrix,dequant
from corpus import corpus
from quantize import quant
import mlx.core as mx
from mlx_lm.models.qwen3_5 import DecoderLayer,TextModelArgs
mx.set_cache_limit(256<<20)
mx.set_memory_limit(3900<<20)
PROBES=[
    'What is the capital of France? Reply with the city only.',
    'What is 17 times 12? Give just the number.',
    'Write a Python function to reverse the words in a sentence. Include one example.',
    'Which planet is closest to the Sun?\nA. Venus\nB. Mercury\nC. Earth\nD. Mars\nAnswer with the letter only.',
    'Finish this sentence in three words. The moon appears to change shape because',
    'Read this passage.\n\n'+('Marta stood by the canal, watching the yellow boats drift past. '*45)+'\nWhat color are the boats? Give only the color.',
]
def load_params(mats,base,src,i,kind):
    # Load the small, unquantized tensors directly from the original release.
    layer=src.layer(i)
    for group,names in mats.items():
        w=[layer[k] for k in names]
        n=sum(a.shape[0] for a in w);d=w[0].shape[1]
        if kind=='source':continue
        if kind=='nearest':c,s=quant(np.concatenate(w))
        else:
            c,s=read_matrix(base/f"{i}.{'in' if group=='proj' else group}",n,d)
        p=0
        for k,a in zip(names,w):
            r=len(a)
            layer[k]=dequant(c[p:p+r],s[p:p+r])
            p+=r
    return [(k,mx.array(v.transpose(0,2,1) if 'conv1d.weight' in k else v)) for k,v in layer.items()]

def run(size,kind):
    t0=time.monotonic()
    cfg=config(size)
    base=CACHE/size/'raw'
    source=Source(size,check=False)
    D,V=cfg['dim'],cfg['vocab']
    rows=vocab_plan(V)
    tok=Tokenizer.from_str(json.dumps(trimmed_tokenizer(source.root/'tokenizer.json',rows),ensure_ascii=False))
    args=TextModelArgs.from_dict(json.loads((source.root/'config.json').read_text())['text_config'])
    # Non-overlapping windows in the held-out WikiText-2 validation split.
    text='\n\n'.join(corpus('validation'))
    allids=tok.encode(text).ids
    examples=np.stack([allids[start:start+385] for start in range(0,64000,8000)])
    def content(q):return tok.encode('<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n').ids
    probes=[content(q) for q in PROBES] if kind=='calibrated' else []
    ids=[examples[:,:-1]]
    if probes:
        ids.append(np.asarray([x+[0]*(max(map(len,probes))-len(x)) for x in probes]))
    def embed(seq):
        if kind=='source':
            return mx.array(source.tensor('embed_tokens.weight',rows[seq]))
        stem='head' if cfg['tied'] else 'embed'
        codes=[];scales=[]
        for i in range(4):
            w,s=read_matrix(base/f'{stem}.{i}',V//4,D)
            codes.append(w);scales.append(s)
        a=np.concatenate(codes)[seq.ravel()]
        b=np.concatenate(scales)[seq.ravel()]
        return mx.array(dequant(a,b).reshape(*seq.shape,D))
    xs=[embed(x) for x in ids]
    mx.eval(xs)
    for i in range(32):
        signal.alarm(120)
        layer=DecoderLayer(args,i)
        params=load_params(layer_names(i)[1],base,source,i,kind)
        layer.load_weights(params,strict=True)
        layer.eval()
        xs=[layer(x,None if layer.is_linear else 'causal') for x in xs]
        mx.eval(xs)
        if i%8==7:print(size,kind,i+1,round(time.monotonic()-t0,1),'s',flush=True)
        del layer,params
        mx.clear_cache()
    norm=mx.array(source.tensor('norm.weight'))
    xs=[mx.fast.rms_norm(x,norm,1.e-6) for x in xs]
    out=xs[0].reshape(-1,D)
    if probes:out=mx.concatenate([out,mx.stack([xs[1][i,len(p)-1] for i,p in enumerate(probes)])])
    mx.eval(out)
    split=V//4
    wr=[]
    for j in range(4):
        if kind=='source':
            name='embed_tokens.weight' if cfg['tied'] else 'lm_head.weight'
            w=source.tensor(name,rows[j*split:(j+1)*split])
        else:w=dequant(*read_matrix(base/f'head.{j}',split,D))
        wr.append(mx.array(w));del w
    mx.eval(wr)
    labels=examples[:,1:].ravel()
    total=0.
    for p in range(0,len(labels),128):
        scores=mx.concatenate([out[p:p+128]@w.T for w in wr],axis=1)
        nll=mx.logsumexp(scores,axis=1)-scores[mx.arange(128),mx.array(labels[p:p+128])]
        total+=float(nll.sum().item())
    cross=total/len(labels)
    info=dict(model=size,variant=kind,vocab=V,sourceRevision=source.lock['revision'],predictions=len(labels),
              idSHA256=hashlib.sha256(examples.astype('<u4').tobytes()).hexdigest(),
              natsPerToken=cross,perplexity=float(np.exp(cross)),seconds=round(time.monotonic()-t0,1))
    if probes:
        scores=np.asarray(mx.concatenate([out[-len(probes):]@w.T for w in wr],axis=1))
        assert np.isfinite(scores).all()
        scores.tofile(CACHE/size/'logits.bin')
        info.update(probeSHA=sha(CACHE/size/'logits.bin'),top1=[tok.decode([int(i)]) for i in np.argmax(scores,axis=1)])
        (CACHE/size/'probes.json').write_text(json.dumps([dict(prompt=s,ids=x) for s,x in zip(PROBES,probes)]))
    print(info,flush=True)
    (CACHE/size/f'quality-{kind}.json').write_text(json.dumps(info,indent=2)+'\n')
    signal.alarm(0)
if __name__=='__main__':
    for kind in (sys.argv[2:] or ['calibrated','source','nearest']):run(sys.argv[1],kind)
