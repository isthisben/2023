"""Proof that the model can read every demonstration + question without truncation."""
from pathlib import Path
import hashlib,json,re,subprocess,sys
from prompts import BASE,build,rank,SEED,save
from datasets import ROOT,CACHE
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def audit(size,key):
    assert re.fullmatch('[a-z]+-[a-z-]+',key)
    task,style=key.split('-',1)
    cfg=BASE[task]
    path=CACHE/'inputs'/'official'/(key+'.json')
    data,_=build(task,style,'official')
    checksum=save(path,data)
    result=ROOT/'results'/size/'checks'/(key+'.json')
    proof_path=CACHE/size/'integrity.json'
    proof=json.loads(proof_path.read_bytes())
    quant=CACHE/size/'quant.json'
    assert sha(quant)==proof['quantSHA256']
    identity=dict(key=key,count=cfg["count"],split=cfg['split'],shots=cfg['shots'],fileSHA=proof["fileSHA256"],
        inputSHA=checksum,tokenizerSHA=sha(ROOT/'src/tokenizer.js'),bpeSHA=sha(CACHE/size/'raw/bpe'),
        auditorSHA=sha(ROOT/'test/audit_tokens.mjs'))
    if result.exists():
        existing=json.loads(result.read_bytes())
        assert all(existing[k]==v for k,v in identity.items())
        return existing
    assert data['shots']==cfg['shots'] and data['split']==cfg['split']
    assert len(data['items'])==cfg['count'] and data['stages'][-1]==cfg['count']
    assert all(set(r)<=set(['id','subject','prompt','options','views']) for r in data['items'])
    if task=='mmlu':assert len(data['prefixes'])==57
    ids=[item['id'] for item in data['items']]
    ordered=sorted(ids,key=lambda uid:rank(SEED,task,uid))
    assert len(set(ids))==cfg['count']
    samples={}
    for n in data['stages']:
        assert set(ids[:n])==set(ordered[:n])
        samples[str(n)]=hashlib.sha256(('\n'.join(ids[:n])+'\n').encode()).hexdigest()
    info=json.loads(subprocess.check_output(['node','test/audit_tokens.mjs',size,'official',key],cwd=ROOT,timeout=420))
    assert info['verifiedPrompts']==sum(len(r.get('views',[1])) for r in data['items'])
    report=dict(**identity,orderedIDHashes=samples,stages=data['stages'],lengths=info)
    result.parent.mkdir(parents=True,exist_ok=True)
    with result.open("x") as f:f.write(json.dumps(report,indent=2,sort_keys=True)+"\n")
    return report
if __name__=="__main__":
    size,*jobs=sys.argv[1:]
    assert size in ('4B','9B') and jobs
    for job in jobs:
        out=audit(size,job)
        info=out['lengths']
        print(job,info['verifiedPrompts'],info['maxPrompt'],info['limit'],info['perStage'][-1],flush=True)
