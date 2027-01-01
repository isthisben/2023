"""One-way, post-build audit of the actual quantization text. Never feed results back to weights."""
from pathlib import Path
import hashlib,json,re,sys,unicodedata
from datasets import ROOT,CACHE,dataset
from prepare_generation import drop_data
from separation import raw
sys.path.insert(0,str(ROOT/'scripts'))
from quantize import calibration
from weights import vocab_plan,trimmed_tokenizer
from tokenizers import Tokenizer
def words(text):return re.findall(r'\w+',unicodedata.normalize("NFC",text).casefold())
def windows(tokens,n):
    for i in range(len(tokens)-n+1):yield tuple(tokens[i:i+n])
def inputs(name):
    if name=='drop':
        for group in drop_data('dev').values():
            yield group['passage']
            for row in group['qa_pairs']:yield row['question']
    elif name=='human':
        for row in dataset('human-test'):yield row['prompt']
    else:
        split='validation' if name in ('hella','wino') else 'test'
        for row in dataset(name+'-'+split):
            for text in raw(name,row):yield text
def corpus(size):
    q=json.loads((CACHE/size/'quant.json').read_bytes())
    original=ROOT/'models'/size
    retained=vocab_plan(q['vocab'])
    ids=calibration(original,retained)
    assert ids.size==16384
    sha=hashlib.sha256(ids.astype('<u4').tobytes()).hexdigest()
    assert sha==q['calibrationSHA']
    tok=Tokenizer.from_str(json.dumps(trimmed_tokenizer(original/'tokenizer.json',retained),ensure_ascii=False))
    text=[tok.decode(block.tolist(),skip_special_tokens=False) for block in ids]
    return set(w for s in text for w in windows(words(s),13)),sha
if __name__=="__main__":
    result={"method":"Any exact 13 consecutive case-folded word tokens within a calibration block. Screen public inputs only. No pretraining access."}
    models={}
    for size in ('4B','9B'):
        items,sha=corpus(size);models[size]=items
        result[size]={"calibrationSHA256":sha,"uniqueFragments":len(items),"tasks":{}}
    union=models['4B']|models['9B']
    for task in ('arc','mmlu','hella','wino','human','drop','gsm'):
        counts={s:0 for s in models}
        fields=long=0
        for text in inputs(task):
            terms=words(text);fields+=1
            if len(terms)<13:continue
            long+=1
            matches={w for w in windows(terms,13) if w in union}
            if matches:
                for size,items in models.items():counts[size]+=int(bool(items&matches))
        for size in models:
            result[size]['tasks'][task]={"fields":fields,"fieldsAtLeast13Words":long,"matchedFields":counts[size]}
        print(task,fields,long,counts,flush=True)
    (ROOT/'results'/'calibration-screen.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
