"""Regrade all saved DROP rows. Keep the interrupted suffix out of the frozen score."""
import hashlib,io,csv,json,math,subprocess
from datasets import ROOT,CACHE
from freeze import sha,load,check
from grade import reference,write_json,write
from metrics import drop_score
size='9B'
p=CACHE/size/'official/drop-direct.jsonl'
base=ROOT/'results'/size
receipt=load(base/'scores/drop-direct.8192.json')
assert check(size)==receipt['protocolSHA'] and sha(CACHE/'inputs/official/drop-direct.json')==receipt['inputSHA']
inputs=load(CACHE/'inputs/official/drop-direct.json')['items']
rows=p.read_bytes().splitlines(keepends=True)
assert len(rows)==8478 and hashlib.sha256(b''.join(rows[:8192])).hexdigest()==receipt['traceSHA']
refs=dict(reference('drop'));assert len(refs)==9536
with (base/'scores/drop-direct.8192.csv').open(newline='') as f:prior=list(csv.DictReader(f))
assert len(prior)==8192
credits=[];selected=set();out=io.StringIO();w=csv.writer(out,lineterminator='\n')
w.writerow(['id','answer_sha256','credit','in_locked_stage'])
for i,b in enumerate(rows):
 r=json.loads(b);assert b.endswith(b'\n') and r['id']==inputs[i]['id'] and r['revision']==receipt['revision']
 assert r['id'] not in selected and len(r['views'])==1;selected.add(r['id'])
 v=r['views'][0];assert len(v['codes'])==v['generated']<=96 and v['n']+v['generated']<=4096
 a=v['answer'];_,c=drop_score(a,refs[r['id']]);h=hashlib.sha256(a.encode()).hexdigest()
 if i<8192:assert prior[i]['id']==r['id'] and float(prior[i]['credit'])==c and prior[i]['first_answer_sha256']==h
 credits.append(c);w.writerow([r['id'],h,c,int(i<8192)])
doc=base/'saved-drop.csv';write(doc,out.getvalue().encode())
report=dict(count=len(rows),completedStage=8192,interruptedRows=len(rows)-8192,traceSHA=sha(p),stageSHA=receipt['traceSHA'],csvSHA=sha(doc),sumOfCredits=round(math.fsum(credits),4),f1=round(100*math.fsum(credits)/len(credits),6),role='Descriptive only. The last 286 records come from an incomplete stage, ordered by source within that stage.')
write_json(base/'saved-drop.json',report);print(report)
