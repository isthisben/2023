"""Choose the common, predeclared setting using development data only."""
import csv,json,sys
from pathlib import Path
from datasets import ROOT,CACHE
from prompts import BASE
from grade import load,checksum,write_json
STYLES={'wino':['direct','swap','paired'],'hella':['direct','balanced']}
def compare(task):
    candidates={}
    for phase,n in [('pilot',64),('confirm',128)]:
        ids=None
        for style in STYLES[task]:
            stem=ROOT/'results'/'9B'/phase/(task+'-'+style+'.'+str(n))
            path=Path(str(stem)+'.json')
            s=load(path)
            assert s['count']==n and s['phase']==phase and s['split']=='train' and s['task']==task and s['style']==style
            assert s['fileSHA']==load(ROOT/'results'/'9B'/'integrity.json')['fileSHA256']
            evidence=Path(str(stem)+'.csv')
            assert checksum(evidence)==s['perItemSHA256']
            with evidence.open('r',newline='') as f:rows=list(csv.DictReader(f))
            assert len(rows)==n and sum(int(row['credit']) for row in rows)==s['sumOfCredits']
            which=[row['id'] for row in rows]
            if ids is None:ids=which
            assert ids==which
            r=candidates.setdefault(style,{})
            r[phase]=dict(count=n,correct=int(s['sumOfCredits']),views=s['views'],elapsed=s['seconds'],evidenceSHA256=checksum(evidence))
        if phase=='pilot':first=set(ids)
        else:assert first.isdisjoint(ids)
    def order(style):
        r=candidates[style]
        return (-r['confirm']['correct'],-r['pilot']['correct'],r['confirm']['views'],style!='direct',style)
    return dict(selected=min(STYLES[task],key=order),candidates=candidates)
def main():
    choices={k:compare(k) for k in STYLES}
    print(json.dumps(choices,indent=2))
    write_json(ROOT/'results'/'selection.json',choices)
    for folder in ('4B','9B'):
        dest=ROOT/'results'/folder
        proof=load(dest/'integrity.json')
        settings={t:dict(style=choices[t]['selected'] if t in choices else 'standard' if t in ('gsm','human') else 'direct',
                          minimum=min(200,b['count'])) for t,b in BASE.items()}
        plan=dict(tasks=settings,fileSHA=proof['fileSHA256'],model=folder,
            aim='Complete all public rows, subject to time and power. Only completed stages can be reported.',
            selection='Identical settings across files, chosen without public evaluation labels. See docs/development.md.',
            selectionSHA256=checksum(ROOT/'results'/'selection.json'))
        write_json(dest/'plan.json',plan)
        print(folder,' '.join(t+'-'+policy['style'] for t,policy in settings.items()))
if __name__=='__main__':main()
