"""Measure exact overlaps without using a single evaluation key for development."""
import json,unicodedata
from datasets import ROOT,CACHE,dataset
from prompts import pilot,TASKS,drop_data,balanced_demos
from prepare_fewshot import preprocess
from disjoint import mmlu_selection,drop_exclusions

def norm(s):return ' '.join(unicodedata.normalize("NFC",s).strip().lower().split())
def raw(task,row):
    if task=='arc':return [row['question'],*row['choices']['text']]
    if task=='mmlu':return [row['question'],*row['choices']]
    if task=='wino':return [row['sentence'],row['option1'],row['option2']]
    if task=='hella':return [preprocess(row['ctx_a']+' '+row['ctx_b']),*map(preprocess,row['endings'])]
    if task=='gsm':return [row['question']]
    raise ValueError(task)
def identity(t,r):
    q,*options=map(norm,raw(t,r))
    return q,tuple(sorted(options))
def choice(t):
    shots,total,subjects,split,holdout=TASKS.get(t,(5,1319,1,'train','test'))
    if t=='mmlu':examples,pool,replaced=mmlu_selection()
    else:examples=dataset(t+'-'+split)
    if subjects==1:examples=examples[:shots]
    hold=dataset(t+'-'+holdout)
    assert len(hold)==total
    allq={identity(t,r) for r in hold}
    def overlaps(r):return int(identity(t,r) in allq)
    info=dict(demonstrations=len(examples),evaluationRows=len(hold),overlappingDemonstrations=sum(map(overlaps,examples)))
    if t=='hella':
        balanced=balanced_demos()
        info['balancedDemonstrations']=[r['ind'] for r in balanced]
        info['balancedOverlap']=sum(map(overlaps,balanced))
        assert not info['balancedOverlap']
    if t=='mmlu':
        info['excludedAndReplacedDevRows']=replaced
        info['matchingStems']=len({norm(r['question']) for r in examples+pool}&{norm(r['question']) for r in hold})
        assert not info['matchingStems']
    if t!='gsm':
        for phase in ('pilot','confirm'):
            rows=pool if t=='mmlu' else dataset(t+'-train')
            def context(r):
                if t=='hella':return r['source_id']
                if t=='wino':return r['sentence']
                return r['question']
            ix=pilot(t,rows,lambda r,i:str(r.get('id',i)),context,examples,phase)
            info[phase]=dict(rows=len(ix),overlap=sum(overlaps(rows[i]) for i in ix))
    return info
def drop_check():
    dev=drop_data("dev")
    train=drop_data("train")
    excluded=drop_exclusions(train)
    original={k:g for k,g in train.items() if k not in excluded}
    passages={norm(r['passage']) for r in dev.values()}
    prompts={(norm(r['passage']),norm(q['question'])) for r in dev.values() for q in r['qa_pairs']}
    shared=[r for r in original.values() if norm(r['passage']) in passages]
    return dict(trainPassages=len(train),excluded=len(excluded),devPassages=len(dev),sharedPassages=len(shared),
      sharedQuestions=sum((norm(r["passage"]),norm(q["question"])) in prompts for r in shared for q in r["qa_pairs"]))
if __name__=="__main__":
    data={t:choice(t) for t in (*TASKS,"gsm")}
    data["drop"]=drop_check()
    print(json.dumps(data,indent=2))
    (ROOT/"results"/"overlap.json").write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
    for t in TASKS:
        assert data[t]['pilot']['overlap']==data[t]['confirm']['overlap']==0,t
    assert all(data[t]['overlappingDemonstrations']==0 for t in (*TASKS,"gsm"))
    assert not data['drop']['sharedQuestions'] and not data['drop']['sharedPassages']
