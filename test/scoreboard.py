"""Audit latest completed stages. No mixing models, settings or stale samples."""
import csv,hashlib,json,math,sys
from pathlib import Path
from datasets import ROOT,CACHE
from freeze import check,load,sha
from grade import grade
from prompts import BASE

def latest(folder,need_all=True,grade_missing=False):
    base=ROOT/'results'/folder
    plan=load(base/'plan.json')
    proof=load(base/'integrity.json')
    protocol=check(folder)
    lock=load(base/'protocol-lock.json')
    assert plan['fileSHA']==proof['fileSHA256']==lock['fileSHA']
    if grade_missing:assert sha(ROOT/'dist'/proof['file'])==plan['fileSHA']
    results={}
    for task,ref in BASE.items():
        spec=plan['tasks'][task]
        key=task+'-'+spec['style']
        pre=load(base/'checks'/(key+'.json'))
        path=CACHE/folder/'official'
        ns=[n for n in pre['stages'] if (path/(key+f'.jsonl.{n}.json')).exists()]
        if not ns or max(ns)<spec['minimum']:
            if need_all:raise ValueError('Insufficient frozen coverage for '+key)
            continue
        n=max(ns)
        stem=key+'.'+str(n)
        record=base/'scores'/(stem+'.json')
        if not record.exists() and grade_missing:grade(folder,'official',key,n)
        if not record.exists():
            if need_all:raise ValueError('Grade latest completed stage for '+key)
            continue
        data=load(record);evidence=record.with_suffix('.csv')
        assert data['phase']=='official' and data['fileSHA']==plan['fileSHA'] and data['protocolSHA']==protocol
        assert data['task']==task and data['style']==spec['style'] and data['count']==n and data['population']==ref['count']
        assert data['full']==(n==ref['count']) and data['shots']==ref['shots'] and data['split']==ref['split']
        assert data['baseline']==ref['baseline'] and data['inputSHA']==lock['prompts'][key] and data['perItemSHA256']==sha(evidence)
        marker=load(path/(key+f'.jsonl.{n}.json'))
        assert data['traceSHA']==marker['traceSHA']
        with evidence.open('r',newline='') as f:rows=list(csv.DictReader(f))
        assert n==len(rows)==len({r['id'] for r in rows})
        assert hashlib.sha256(('\n'.join(r['id'] for r in rows)+'\n').encode()).hexdigest()==pre['orderedIDHashes'][str(n)]
        assert all(0<=float(r['credit'])<=1 for r in rows)
        total=math.fsum(float(r['credit']) for r in rows)
        assert abs(total-data['sumOfCredits'])<1e-6
        score=100*total/n
        assert round(score,6)==data['score'] and round(score,1)==data['display']
        gap=round(data['display']-ref['baseline'],1)
        assert gap==data['pointGap'] and data['outcome']==('win' if gap>0 else 'loss' if gap<0 else 'tie')
        results[task]={k:data.get(k) for k in ('name','metric','split','shots','style','count','population','full','baseline',
            'score','display','pointGap','outcome','sumOfCredits','approx95','views','generated','thoughts','seconds',
            'diagnostics','perItemSHA256','traceSHA','prefixChecks','worstPrefixDifference','limit','atLimit')}
    return dict(model=folder,artifact=proof,protocolSHA=protocol,results=results,
        completed=len(results),questions=sum(d['count'] for d in results.values()),
        fullSplits=sum(d['full'] for d in results.values()),wins=sum(d['outcome']=='win' for d in results.values()),
        ties=sum(d['outcome']=='tie' for d in results.values()),losses=sum(d['outcome']=='loss' for d in results.values()))
def save(folder,info):
    assert info['completed']==7 and info['wins']+info['ties']+info['losses']==7
    path=ROOT/'results'/folder/'summary.json'
    target=path.with_suffix('.writing')
    target.write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    target.replace(path)
if __name__=="__main__":
    folder,*args=sys.argv[1:]
    assert set(args)<={'--partial','--grade'}
    info=latest(folder,'--partial' not in args,'--grade' in args)
    if info['completed']==7:save(folder,info)
    for task,d in info['results'].items():
        print(task,d['style'],d['display'],'vs',d['baseline'],d['outcome'],d['count'],'/',d['population'],d['approx95'])
    print(folder,info['questions'],'questions,',info['wins'],'above,',info['ties'],'tied,',info['losses'],'below,',info['fullSplits'],'complete splits')
