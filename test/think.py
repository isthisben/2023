"""Separate paired Think analysis. Never updates either primary experiment."""
import csv,hashlib,io,json,math,subprocess,sys,time
from pathlib import Path
from datasets import ROOT,CACHE
from freeze import sha,load
from grade import digest,reference,predict,write,write_json
from prompts import BASE,SEED,rank,save

FOLDER='9B-think'
PRIMARY=ROOT/'results'/'9B'
DEST=ROOT/'results'/FOLDER
STORE=CACHE/FOLDER
LOCK=DEST/'protocol-lock.json'
TASKS={'wino':'swap','hella':'balanced'}
STAGES=[200,512]

def primary_lock():
    p=PRIMARY/'protocol-lock.json'
    assert sha(p)=='47f0ce64c2c356df7aee4cf04c4825913e5c0fb8c082f17288f6dc83490990a2'
    lock=load(p)
    for path,expected in lock['files'].items():assert sha(ROOT/path)==expected,path
    return lock

def inputs(task,primary):
    source_key=task+'-'+TASKS[task]
    source=CACHE/'inputs/official'/(source_key+'.json')
    assert sha(source)==primary['prompts'][source_key]
    data=load(source)
    assert not data['thinking'] and data['phase']=='official' and data['limit']==1
    assert data['shots']==BASE[task]['shots'] and data['split']==BASE[task]['split']
    ordered=sorted(data['items'],key=lambda x:rank(SEED,task,x['id']))
    protected={row['id'] for row in data['items'][:200]}
    assert protected=={row['id'] for row in ordered[:200]}
    items=ordered[200:200+max(STAGES)]
    assert len(items)==len({r['id'] for r in items})==max(STAGES)
    assert protected.isdisjoint(r['id'] for r in items)
    assert all(len(r.get('views',[r['prompt']]))==(2 if task=='wino' else 1) for r in items)
    data.update(style='draft',items=items,thinking=True,stages=STAGES)
    return data

def prepare():
    primary=primary_lock()
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/'checks').mkdir(exist_ok=True)
    (STORE/'raw').mkdir(exist_ok=True,parents=True)
    for name in ('integrity.json','quant.json'):
        content=(PRIMARY/name).read_bytes()
        write(DEST/name,content);write(STORE/name,content)
    bpe=(CACHE/'9B/raw/bpe').read_bytes()
    assert digest(bpe)==load(DEST/'quant.json')['tensors']['bpe']['sha256']
    write(STORE/'raw/bpe',bpe)
    outputs={}
    for t in TASKS:
        key=t+'-draft'
        data=inputs(t,primary)
        h=save(CACHE/'inputs/official'/(key+'.json'),data)
        audit=json.loads(subprocess.check_output(['node','test/audit_tokens.mjs',FOLDER,'official',key],cwd=ROOT,timeout=120))
        assert audit['maxPrompt']<=2560 and audit['verifiedPrompts']==len(data['items'])*(2 if t=='wino' else 1)
        ids=[r['id'] for r in data['items']]
        sample={str(n):digest(('\n'.join(ids[:n])+'\n').encode()) for n in STAGES}
        obj=dict(key=key,inputSHA=h,orderedIDHashes=sample,lengths=audit,shots=data['shots'],stages=STAGES)
        write_json(DEST/'checks'/(key+'.json'),obj)
        outputs[key]=h
        print(key,'max prompt',audit['maxPrompt'],'views',audit['verifiedPrompts'],'sha',h[:16])
    files=dict(primary['files'])
    for path in [PRIMARY/'protocol-lock.json',ROOT/'docs/think.md',ROOT/'test/think.py',ROOT/'test/trace.mjs',
                 DEST/'integrity.json',DEST/'quant.json',*(DEST/'checks'/(k+'.json') for k in outputs)]:
        files[str(path.relative_to(ROOT))]=sha(path)
    lock=dict(fileSHA=primary['fileSHA'],source='9B',model=FOLDER,seed=SEED,prompts=outputs,files=files,
              tasks=TASKS,excluded=200,stages=STAGES,maxDraft=768)
    if LOCK.exists():
        old=load(LOCK)
        assert old.pop('frozenUTC').endswith('Z') and old==lock
    else:
        assert not any((STORE/'official').glob('*.jsonl*'))
        # Seal the extension before any primary runs beyond the first sample.
        for task,style in TASKS.items():
            path=CACHE/'9B/official'/(task+'-'+style+'.jsonl')
            assert sum(1 for _ in path.open())==200
            assert sha(path)==load(PRIMARY/'scores'/(task+'-'+style+'.200.json'))['traceSHA']
        lock['frozenUTC']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        write_json(LOCK,lock)
    print('Supplementary lock',sha(LOCK))

def checked(task,n,lock):
    key=task+'-draft'
    path=STORE/'official'/(key+'.jsonl')
    stage=load(path.parent/(path.name+f'.{n}.json'))
    inp=CACHE/'inputs/official'/(key+'.json')
    data=load(inp)
    assert stage['inputSHA']==sha(inp)==lock['prompts'][key]
    assert stage['protocolSHA']==sha(LOCK) and stage['fileSHA']==lock['fileSHA']
    harness=digest(''.join(sha(ROOT/'test'/(k+'.mjs')) for k in ('generation','decoding','chrome')).encode())
    assert stage['harnessSHA']==harness
    revision=digest((stage['fileSHA']+stage['inputSHA']+harness+stage['protocolSHA']).encode())
    assert stage['revision']==revision and stage['count']==n and stage['population']==max(STAGES)
    for k in ('task','style','phase','shots','split','limit','thinking'):assert stage[k]==data[k]
    assert stage['thinking'] and stage['shots']==BASE[task]['shots']
    with path.open('rb') as f:raw=[f.readline() for _ in range(n)]
    assert all(line.endswith(b'\n') for line in raw) and digest(b''.join(raw))==stage['traceSHA']
    rows=[json.loads(line) for line in raw]
    ids=[r['id'] for r in rows]
    assert ids==[i['id'] for i in data['items'][:n]]
    check=load(DEST/'checks'/(key+'.json'))
    assert digest(('\n'.join(ids)+'\n').encode())==check['orderedIDHashes'][str(n)]
    assert len(set(ids))==n and all(r['revision']==revision for r in rows)
    launches=[json.loads(l) for l in Path(str(path)+'.runs').read_text().splitlines() if l]
    launches=[r for r in launches if r['starting']<n]
    assert launches and launches[0]['starting']==0
    proof=load(DEST/'integrity.json')
    for launch in launches:
        assert launch['engine']=='webgpu' and launch['offline'] and not launch['error'] and launch['protocol']=='file:'
        assert launch['fileSHA']==lock['fileSHA'] and launch['revision']==revision and launch['bytes']==proof['fileBytes']
        assert 0<=launch['starting']<n and all(0<=v['maxDiff']<1e-4 for v in rows[launch['starting']]['views'])
    views=[v for r in rows for v in r['views']]
    assert len(views)==stage['views']==n*(2 if task=='wino' else 1)
    assert sum(v['thoughts'] for v in views)==stage['thoughts']
    assert sum(v['generated'] for v in views)==stage['generated']
    assert sum(r['ms'] for r in rows)/1000==stage['seconds']
    assert all(v['generated']<=1 and all(math.isfinite(x) for x in v['logits']) for v in views)
    audit=json.loads(subprocess.check_output(['node','test/audit_tokens.mjs',FOLDER,'official',key,str(n)],cwd=ROOT,timeout=120))
    assert audit['verifiedGeneratedTokens']==stage['generated'] and audit['verifiedPrompts']==stage['views']
    stage.update(audit,launches=launches,restarts=sum(v['fallback'] for v in views))
    return data,rows,stage

def grade_task(task,n,lock):
    data,rows,report=checked(task,n,lock)
    base=load(PRIMARY/'summary.json')['results'][task]
    assert base['full'] and base['style']==TASKS[task]
    csv_path=PRIMARY/'scores'/(task+'-'+base['style']+'.'+str(base['count'])+'.csv')
    assert sha(csv_path)==base['perItemSHA256']
    with csv_path.open(newline='') as f:prior={r['id']:int(r['credit']) for r in csv.DictReader(f)}
    refs=dict(reference(task));assert len(prior)==len(refs)==BASE[task]['count']
    assert set(prior)==set(refs)
    out=io.StringIO();writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['id','first_answer_sha256','generated_tokens','outcome','first_constrained','first_free','credit','direct_credit','draft_tokens','restarts'])
    direct=right=gained=lost=first_correct=0
    for item,r in zip(data['items'][:n],rows,strict=True):
        uid=r['id'];gold,options=refs[uid]
        assert item['options']==options and all(len(v['logits'])==len(options) for v in r['views'])
        pred,first,free=predict(r['views'],options,TASKS[task])
        correct=int(pred==gold);previous=prior[uid]
        right+=correct;direct+=previous;first_correct+=int(first==gold)
        gained+=int(correct>previous);lost+=int(correct<previous)
        writer.writerow([uid,digest(r['views'][0]['answer'].encode()),sum(v['generated'] for v in r['views']),
                       pred,first,free or '',correct,previous,sum(v['thoughts'] for v in r['views']),sum(v['fallback'] for v in r['views'])])
    assert right-direct==gained-lost
    stem=task+'-draft.'+str(n);folder=DEST/'scores';folder.mkdir(exist_ok=True)
    path=folder/(stem+'.csv');write(path,out.getvalue().encode())
    report.update(name=BASE[task]['name'],score=round(100*right/n,6),sumOfCredits=right,directCorrect=direct,
                  gained=gained,lost=lost,firstCorrect=first_correct,perItemSHA256=sha(path),directCSV=base['perItemSHA256'])
    write_json(folder/(stem+'.json'),report)
    print(task,n,'paired direct',direct,'Think',right,'gained',gained,'lost',lost,'restarts',report['restarts'])
    return report

def grade():
    lock=load(LOCK);primary=primary_lock()
    for name,h in lock['files'].items():assert sha(ROOT/name)==h
    assert sha(ROOT/'dist/Pico-Pro-9B.html')==lock['fileSHA']==primary['fileSHA']
    n=max(n for n in STAGES if all((STORE/'official'/(t+f'-draft.jsonl.{n}.json')).exists() for t in TASKS))
    tasks={t:grade_task(t,n,lock) for t in TASKS}
    out=DEST/'summary.json';tmp=out.with_suffix('.writing')
    tmp.write_text(json.dumps(dict(completed=len(tasks),count=n,results=tasks,artifact=load(DEST/'integrity.json'),
        protocolSHA=sha(LOCK),exploratory=True),indent=2,sort_keys=True)+'\n')
    tmp.replace(out)

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    {'prepare':prepare,'grade':grade}[sys.argv[1]]()
