"""One immutable model and seven prompt policies per primary experiment."""
from pathlib import Path
import hashlib,json,re,sys,time
from datasets import ROOT,CACHE
from prompts import BASE,SEED
SHARED=("test/freeze.py","test/prompts.py","test/disjoint.py","test/separation.py","test/preflight.py",
    "test/prepare_fewshot.py","test/prepare_generation.py","test/datasets.py","test/datasets.lock.json",
    "test/generation.mjs","test/decoding.mjs","test/chrome.mjs","test/audit_tokens.mjs","test/metrics.py",
    "test/wasi.py","test/grade.py","test/scoreboard.py","test/screen_calibration.py","test/dev_choice.py",
    "docs/development.md","results/selection.json",
    "results/calibration-screen.json","src/tokenizer.js","docs/protocol.md","docs/selection.md",
    "docs/baselines.json","requirements.txt","package-lock.json","results/overlap.json")
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def get(size):
    assert re.fullmatch('(4B|9B)(-[a-zA-Z0-9]+)?',size)
    return ROOT/'results'/size/'protocol-lock.json'
def content(size):
    dest=get(size).parent
    proof=load(dest/'integrity.json')
    assert load(CACHE/size/'integrity.json')==proof
    assert proof['quantSHA256']==sha(CACHE/size/'quant.json')
    run=load(dest/'plan.json')
    assert run['fileSHA']==proof['fileSHA256'] and run['model']==size
    assert set(run['tasks'])==set(BASE)
    assert run['selectionSHA256']==sha(ROOT/'results'/'selection.json')
    decisions=load(ROOT/'results'/'selection.json')
    for t in ('wino','hella'):assert run['tasks'][t]['style']==decisions[t]['selected']
    files=list(SHARED)+[f'scripts/{proof["model"]}.lock.json',f'results/{size}/integrity.json',
                        f'results/{size}/plan.json',f'results/{size}/roundtrip.json',f'results/{size}/parity.json']
    rt=load(dest/'roundtrip.json')
    gpu=load(dest/'parity.json')
    assert rt["everyTensorMatched"] and rt["rawAndDOMMatched"] and rt["fileSHA256"]==proof["fileSHA256"]
    assert gpu["fileSHA256"]==proof["fileSHA256"] and gpu["ready"]["engine"]=="webgpu" and not gpu["denied"]
    assert len(gpu["runs"])==6 and min(r["cosine"] for r in gpu["runs"])>.999
    prompts={}
    for task,policy in run['tasks'].items():
        key=task+'-'+policy['style']
        name=f'results/{size}/checks/{key}.json'
        pre=load(ROOT/name)
        assert pre['fileSHA']==proof['fileSHA256']
        assert pre['key']==key and pre['shots']==BASE[task]['shots'] and pre['split']==BASE[task]['split']
        assert policy['minimum'] in pre['stages'] and pre['count']==pre['stages'][-1]==BASE[task]['count']
        assert pre['bpeSHA']==sha(CACHE/size/'raw/bpe')
        assert pre['auditorSHA']==sha(ROOT/'test/audit_tokens.mjs') and pre['tokenizerSHA']==sha(ROOT/'src/tokenizer.js')
        assert pre['inputSHA']==sha(CACHE/'inputs'/'official'/(key+'.json'))
        files.append(name)
        prompts[key]=pre['inputSHA']
    return dict(model=size,fileSHA=proof['fileSHA256'],seed=SEED,prompts=prompts,files={p:sha(ROOT/p) for p in files})
def check(size):
    p=get(size)
    data=load(p)
    assert data.pop('frozenUTC').endswith('Z')
    if data!=content(size):raise RuntimeError('Frozen experiment inputs changed')
    return sha(p)
if __name__=="__main__":
    size,*flags=sys.argv[1:]
    if flags==['--create']:
        if any((CACHE/size/'official').glob('*.jsonl*')):raise RuntimeError('Cannot freeze after predictions')
        data=content(size)
        proof=load(CACHE/size/'integrity.json')
        assert sha(ROOT/'dist'/proof['file'])==data['fileSHA']
        data.update(frozenUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        with get(size).open("x") as f:f.write(json.dumps(data,indent=2,sort_keys=True)+"\n")
    else:assert not flags
    print(size,'verified lock',check(size))
