"""Use unlabelled text to screen ALL public evaluation questions out of development."""
import re,unicodedata
from collections import defaultdict
from datasets import dataset
from prepare_generation import drop_data

def norm(s):
    return ' '.join(unicodedata.normalize("NFC",s).strip().lower().split())
def mmlu_selection():
    banned={norm(r['question']) for r in dataset('mmlu-test')}
    orig=dataset('mmlu-dev')
    val=dataset('mmlu-validation')
    seen=set()
    by_subject=defaultdict(list)
    for r in val:by_subject[r["subject"]].append(r)
    for r in orig:
        k=norm(r['question'])
        if k not in banned:seen.add(k)
    final=[];replaced=[]
    for i,r in enumerate(orig):
        if norm(r['question']) in banned:
            r=next(v for v in by_subject[r["subject"]] if norm(v['question']) not in (banned|seen))
            seen.add(norm(r["question"]));replaced.append([i,r["subject"],val.index(r)])
        final.append(r)
    assert len(orig)==len(final)==285 and not (banned&seen)
    pool=[r for r in val if norm(r["question"]) not in banned|seen]
    return final,pool,replaced

def drop_exclusions(train):
    protected={norm(r['passage']) for r in drop_data('dev').values()}
    return {k for k,r in train.items() if norm(r['passage']) in protected}
