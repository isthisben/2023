"""Generate label-free demonstration + query views for pilots and frozen runs.

The public evaluation partition is read only in the release branch. Pilot
answers go to a distinct file for use by a separate scoring process.
"""
from pathlib import Path
import sys,json,hashlib,re
from collections import defaultdict
from datasets import ROOT,CACHE,dataset
from prepare_fewshot import GUIDE,TASKS,LETTERS,preprocess,format_item,REASON,FINAL
from prepare_generation import drop_data,spans,gsm_prompts,human_prompts
from disjoint import mmlu_selection,drop_exclusions
SEED='Pico CD | March 2023 | sample 1'
PILOT='Pico Pro | development | 1'
BASE=json.loads((ROOT/'docs/baselines.json').read_text())['tasks']
FULL_ORDER=(200,512,1024,2048,4096,8192,16384)

def digest(b):return hashlib.sha256(b).hexdigest()
def rank(seed,task,uid):return digest((seed+'|'+task+'|'+uid).encode('utf-8'))
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    b=json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8')
    if path.exists() and path.read_bytes()!=b:raise ValueError('Refusing to overwrite '+str(path))
    if not path.exists():path.write_bytes(b)
    return digest(b)

def partitions(task,items):
    """Nested fixed samples. A boundary is independent of all model scores."""
    order=sorted(range(len(items)),key=lambda i:rank(SEED,task,items[i]['id']))
    result=[];stages=[]
    for n in FULL_ORDER:
        result.extend(items[i] for i in sorted(order[len(result):n]))
        stages.append(len(result))
        if len(result)==len(items):break
    assert len(result)==len(items)==len(set(i['id'] for i in result))
    return result,stages

def pilot(task,rows,uid,context,examples,phase):
    assert phase in ('pilot','confirm')
    seen={context(e) for e in examples}
    order=sorted(range(len(rows)),key=lambda i:rank(PILOT,task,uid(rows[i],i)))
    take=[]
    for i in order:
        k=context(rows[i])
        if k not in seen:
            take.append(i);seen.add(k)
            if len(take)==192:break
    assert len(take)==192
    return sorted(take[:64] if phase=='pilot' else take[64:])

DIRECT='Answer the last question with just the letter of the correct option.'
AUTHENTIC=('One choice is the actual next part of the original description. The other three are machine-generated distractors. '
           'Read the entire continuation, checking that the details, wording and sequence of events fit the original activity. '
           'For the last question respond with the correct option letter only.')
PAIRED=('Read each pair of sentences. Only one makes sense in everyday life. '
        'For the last pair, reply with just the letter of the sentence that makes sense.')
def balanced_demos():
    """Interleave two genres without using labels from any evaluated question."""
    rows=dataset('hella-train')
    reserved={r['source_id'] for r in rows[:10]}
    for phase in ('pilot','confirm'):
        ids=pilot('hella',rows,lambda r,i:str(i),lambda r:r['source_id'],rows[:10],phase)
        reserved.update(rows[i]['source_id'] for i in ids)
    heldout={r['source_id'] for r in dataset('hella-validation')}
    ordered=sorted(range(len(rows)),key=lambda i:rank('Pico Pro | diverse demos | 1','hella',str(i)))
    categories=set()
    result=[]
    for genre,label in zip('WAAWWAWWAW','1302031230',strict=True):
        source={'W':'wikihow','A':'activitynet'}[genre]
        for i in ordered:
            row=rows[i]
            if (not row['source_id'].startswith(source+'~') or str(row['label'])!=label or
                row['source_id'] in reserved or row['source_id'] in heldout or row['activity_label'] in categories):continue
            text,_,_=format_item('hella',row)
            if not 265<=len(text)<=(825 if genre=='W' else 500):continue
            result.append(row)
            reserved.add(row['source_id']);categories.add(row['activity_label'])
            break
    assert len(result)==10
    return result
def format_view(task,style,row):
    q,answer,options=format_item(task,row)
    if style=='paired':
        assert task=='wino' and row['sentence'].count('_')==1
        sentences=[row['sentence'].replace('_',row['option'+str(k)]) for k in (1,2)]
        q='A. '+sentences[0]+'\nB. '+sentences[1]+'\nAnswer:'
    return q,answer,options
FOCUS={
    'wino':"For the last problem, consider what the whole sentence would mean with each option substituted for the blank. Use common sense about cause, effect and the speaker's intent. Respond with the correct option letter only.",
    'hella':"Only one ending is a natural continuation of the original text. The other endings may initially sound plausible but add odd details or change the scene. Select the most coherent continuation. Respond with the correct option letter only.",
    'mmlu':"Choose the single best answer to the last question. Respond with the correct option letter only.",
    'arc':"Choose the single best scientific answer to the last question. Respond with the correct option letter only."
}
def choices(task,style,phase):
    nshot,total,subjects,train,split=TASKS[task]
    if task=='mmlu':demo,valid_pool,_=mmlu_selection()
    else:demo=dataset(task+'-'+train)
    if subjects==1:demo=demo[:nshot]
    original_demo=demo
    if style=='balanced':
        assert task=='hella'
        demo=balanced_demos()
    groups=defaultdict(list)
    for row in demo:
        q,a,_=format_view(task,style,row)
        groups[row.get('subject',task)].append((q,a))
    assert len(groups)==subjects and all(len(g)==nshot for g in groups.values())
    if phase!='official':split='validation' if task=='mmlu' else 'train'
    rows=valid_pool if task=='mmlu' and phase!='official' else dataset(task+'-'+split)
    reason=style in ('brief','think')
    instruction=REASON if reason else FOCUS[task] if style in ('focus','cycle','focus-think') else DIRECT
    prefixes={}
    for s,examples in groups.items():
        intro=GUIDE[task].format(subject=s.replace('_',' '))+'\n'+instruction+'\n\n'
        if style=='balanced':intro=AUTHENTIC+'\n\n'
        if style=='paired':intro=PAIRED+'\n\n'
        prefixes[s]=intro+''.join(f'{q} {a}\n\n' for q,a in examples)
    def uid(r,i):return str(r.get('id',i))
    def context(r):
        if task=='hella':return r['source_id']
        if task=='wino':return r['sentence']
        return r['question']
    ix=range(total) if phase=='official' else pilot(task,rows,uid,context,original_demo,phase)
    if phase=='official':assert len(rows)==total
    answers={};items=[]
    for i in ix:
        row=rows[i];s=row.get('subject',task)
        text,key,letters=format_view(task,style,row)
        assert not any(text==q for q,_ in groups[s])
        if reason:text=FINAL+text.removesuffix('\nAnswer:')
        item=dict(id=uid(row,i),subject=s,prompt=text,options=letters)
        if style in ('cycle','swap'):
            assert task in ('wino','hella')
            raw=[row['option1'],row['option2']] if task=='wino' else [preprocess(e) for e in row['endings']]
            lead=text.removesuffix(''.join(f'{letter}. {v}\n' for letter,v in zip(letters,raw))+'Answer:')
            assert lead!=text
            item['views']=[lead+''.join(f'{letter}. {v}\n' for letter,v in zip(letters,raw[k:]+raw[:k]))+'Answer:' for k in range(len(raw))]
            assert item['views'][0]==text
        items.append(item)
        if phase!='official':answers[item['id']]=key
    return prefixes,items,answers,split,160 if reason else 1

DROP_DIRECT=('Read the passage and answer the question with only the short answer. '
             'Use digits for quantities. For a list, separate the spans with a vertical bar (|). '
             'For dates use day month year, omitting unknown parts. Do not explain.\n\n')
DROP_FOCUS=('Give the shortest correct answer to the last question, using the passage only. '
            'When asked how many, count or calculate carefully and give just the number in digits, without units. '
            'For names or phrases, copy the exact words from the passage. Separate multiple answers with |. '
            'Write dates as day month year, leaving out unknown parts. Do not explain.\n\n')
DROP_WORK=('Answer the last question using only the passage. Briefly work out the answer, then on a separate final line write '
           '"Answer: " followed by the shortest correct answer. For quantities use just digits without units. '
           'Copy names or phrases exactly, using | between separate answers. Write dates as day month year.\n\n')
def drop(style,phase):
    train=drop_data('train')
    seen=set();exclude=drop_exclusions(train);examples=[]
    banned=exclude.copy()
    for group,g in train.items():
        if group in banned:continue
        for qa in g['qa_pairs']:
            a=qa['answer'];cat='number' if a.get('number') else 'span' if a.get('spans') else 'date'
            if cat in seen or not spans(a)[0].strip():continue
            seen.add(cat);exclude.add(group)
            examples.append((g['passage'].strip(),qa['question'].strip(),' | '.join(spans(a))))
        if len(seen)==3:break
    assert len(examples)==3
    instruction=DROP_WORK if style=='work' else DROP_FOCUS if style in ('focus','focus-think') else DROP_DIRECT
    intro=instruction+''.join(f'Passage: {p}\nQuestion: {q}\nAnswer: {a}\n\n' for p,q,a in examples)
    if phase=='official':
        split='dev';groups=drop_data(split);use=None
    else:
        split='train';groups=train
        refs=[(k,i) for k,g in groups.items() if k not in exclude for i,_ in enumerate(g['qa_pairs'])]
        ix=pilot('drop',refs,lambda r,i:r[0]+'.'+str(r[1]),lambda r:groups[r[0]]['passage'],[],phase)
        use={refs[i] for i in ix}
    prefixes={};items=[];answers={}
    for key,g in groups.items():
        passage=g['passage'].strip()
        for j,row in enumerate(g['qa_pairs']):
            if use is not None and (key,j) not in use:continue
            q=row['question'].strip()
            assert not any((p,query)==(passage,q) for p,query,a in examples)
            prefixes[key]=intro+'Passage: '+passage+'\nQuestion: '
            item=dict(id=key+'.'+str(j),subject=key,prompt=q+('\nWork briefly, then give your final answer.' if style=='work' else '\nAnswer:'))
            items.append(item)
            if phase!='official':
                answers[item['id']]=[spans(x) for x in [row['answer']]+(row.get('validated_answers') or [])]
    return prefixes,items,answers,split,192 if style=='work' else 96

def build(task,style,phase):
    assert phase in ('pilot','confirm','official')
    allowed={'direct','brief','focus','cycle','think','focus-think'} if task in TASKS else {'direct','focus','work','focus-think'} if task=='drop' else {'standard'}
    if task=='hella':allowed.add('balanced')
    if task=='wino':allowed.update(('paired','swap'))
    assert style in allowed
    if task in TASKS:prefixes,items,answers,split,limit=choices(task,style,phase)
    elif task=='drop':prefixes,items,answers,split,limit=drop(style,phase)
    else:
        assert phase=='official'
        prefixes,items=(gsm_prompts if task=='gsm' else human_prompts)()
        answers={};split='test';limit=512 if task=='gsm' else 768
    if phase=='official':
        assert len(items)==BASE[task]['count'] and split==BASE[task]['split'] and not answers
        items,stages=partitions(task,items)
    else:stages=[len(items)]
    assert len(set(i['id'] for i in items))==len(items)
    obj=dict(task=task,style=style,phase=phase,split=split,shots=BASE[task]['shots'],limit=limit,
             thinking=style in ('think','focus-think'),items=items,prefixes=prefixes,stages=stages)
    return obj,answers
def prepare(task,style,phase):
    obj,answers=build(task,style,phase)
    name=task+'-'+style
    sha=save(CACHE/'inputs'/phase/(name+'.json'),obj)
    if phase!='official':save(CACHE/'keys'/phase/(name+'.json'),answers)
    print(phase,name,len(obj['items']),len(obj['prefixes']),sha,flush=True)
if __name__=='__main__':
    phase=sys.argv[1]
    for key in sys.argv[2:]:prepare(*key.split('-',1),phase)
