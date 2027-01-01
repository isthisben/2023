"""Reconstruct references independently and grade only completed, verified stages."""
from collections import Counter
import csv,hashlib,io,json,math,re,sys,time,subprocess as sp
from pathlib import Path
from datasets import ROOT,CACHE,dataset
from metrics import choice_letter,drop_score,gsm_strict,marked_number,final_number
from prepare_generation import spans,drop_data
from prompts import BASE,SEED,rank
CHOICE={"arc":"arc-test","wino":"wino-validation","hella":"hella-validation","mmlu":"mmlu-test"}
def digest(b):return hashlib.sha256(b).hexdigest()
def checksum(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(p):return json.loads(p.read_bytes())
def write(p,b):
    if p.exists():
        if p.read_bytes()!=b:raise ValueError("Refusing to overwrite "+str(p))
    else:p.write_bytes(b)
def write_json(p,value):write(p,(json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode())
def reference(task):
    if task in CHOICE:
        for i,row in enumerate(dataset(CHOICE[task])):
            if task=="arc":
                j=row["choices"]["label"].index(row["answerKey"])
                n=len(row["choices"]["text"])
                uid=row["id"]
            elif task=="wino":
                j=int(row["answer"])-1;n=2;uid=str(i)
            elif task=="hella":
                j=int(row["label"]);n=len(row["endings"]);uid=str(i)
            elif task=="mmlu":
                j=int(row["answer"]);n=len(row["choices"]);uid=str(i)
            assert 0<=j<n<=5
            yield uid,("ABCDE"[j],"ABCDE"[:n])
    elif task=="gsm":
        for i,row in enumerate(dataset("gsm-test")):
            yield str(i),row["answer"]
    elif task=="human":
        for row in dataset("human-test"):
            yield row["task_id"],row
    elif task=="drop":
        for group,passage in drop_data("dev").items():
            for i,qa in enumerate(passage["qa_pairs"]):
                refs=[qa["answer"]]+(qa.get("validated_answers") or [])
                yield group+"."+str(i),[spans(x) for x in refs]
    else:raise ValueError(task)

def checked_run(folder,phase,key,requested=None):
    trial=CACHE/folder
    path=trial/phase/(key+".jsonl")
    proof=load(trial/"integrity.json")
    inp=CACHE/"inputs"/phase/(key+".json")
    data=load(inp)
    if phase=="official":
        from freeze import check
        protocol=check(folder)
    else:protocol=phase
    stages=[n for n in data["stages"] if (path.parent/(path.name+f".{n}.json")).is_file()]
    if not stages:raise ValueError("No complete stage for "+key)
    n=requested or max(stages)
    assert n in stages
    if phase=="official":
        plan=load(ROOT/"results"/folder/"plan.json")
        policy=plan["tasks"][data["task"]]
        if policy["style"]!=data["style"] or n<policy["minimum"] or n!=max(stages):
            raise ValueError("The primary score needs the selected prompt, minimum count and latest complete stage")
    record=load(path.parent/(path.name+f".{n}.json"))
    harness=digest("".join(checksum(ROOT/("test/"+f+".mjs")) for f in ("generation","decoding","chrome")).encode())
    legacy=phase=="pilot" and record["harnessSHA"]=="c557d799e5bfd5a6a890171c7d96ba0677b78aa639d61339b27533689ef9ac2f"
    if legacy:
        # The first developmental runs predate the atomic stage writer.
        original=checksum(ROOT/"test/archive/generation-v1.mjs.txt")
        harness=digest((original+checksum(ROOT/"test/decoding.mjs")+checksum(ROOT/"test/chrome.mjs")).encode())
    assert key==data["task"]+"-"+data["style"]
    assert record["count"]==n and record["population"]==len(data["items"])
    for k in ("task","phase","style","shots","split","limit","thinking"):
        assert data[k]==record[k]
    assert record["phase"]==phase and record["harnessSHA"]==harness
    assert record["inputSHA"]==checksum(inp) and record["fileSHA"]==proof["fileSHA256"]
    assert record["protocolSHA"]==protocol
    revision=digest((record["fileSHA"]+record["inputSHA"]+harness+protocol).encode())
    assert record["revision"]==revision
    runs=[json.loads(line) for line in (path.parent/(path.name+".runs")).read_bytes().split(b"\n") if line]
    runs=[r for r in runs if r["starting"]<n]
    assert runs and runs[0]["starting"]==0 and all(r["offline"] and r["simd"] and r["engine"]=="webgpu" and
      r["protocol"]=="file:" and r["error"] is None and r["fileSHA"]==proof["fileSHA256"] and r["bytes"]==proof["fileBytes"]
      and r["revision"]==revision and r["payload"]==proof["decodedBytes"] for r in runs)
    trace=hashlib.sha256()
    rows=[]
    with path.open("rb") as f:
        for i in range(n):
            line=f.readline()
            assert line.endswith(b"\n")
            trace.update(line)
            row=json.loads(line)
            assert row["id"]==data["items"][i]["id"] and row["revision"]==revision
            assert type(row["ms"]) is int and row["ms"]>=0
            rows.append(row)
    assert len({r["id"] for r in rows})==n
    for launch in runs:
        start=launch["starting"]
        assert type(start) is int and 0<=start<n
        assert all(type(v["maxDiff"]) in (int,float) and 0<=v["maxDiff"]<1e-4 for v in rows[start]["views"])
    if not legacy:assert record["traceSHA"]==trace.hexdigest(),"Prediction bytes changed"
    views=[v for r in rows for v in r["views"]]
    assert len(views)==record["views"]
    assert sum(v["generated"] for v in views)==record["generated"]
    assert sum(v["generated"]==data["limit"] for v in views)==record["atLimit"]
    assert sum(v.get("thoughts",0) for v in views)==record["thoughts"]
    assert sum(r["ms"] for r in rows)/1000==record["seconds"]
    audit=json.loads(sp.check_output(["node","test/audit_tokens.mjs",folder,phase,key,str(n)],cwd=ROOT,timeout=420))
    assert audit["verifiedGeneratedTokens"]==record["generated"] and audit["verifiedPrompts"]==len(views)
    record.update(audit,traceSHA=trace.hexdigest(),launches=runs)
    return data,rows,record
def predict(views,letters,style):
    # Every option appears once in every position in a cyclic ensemble.
    score=[0.0]*len(letters)
    for k,v in enumerate(views):
        for j,x in enumerate(v["logits"]):score[(j+k)%len(letters)]+=x
    best=lambda arr:letters[max(range(len(letters)),key=arr.__getitem__)]
    raw=views[0]["answer"]
    emitted=raw.strip() if len(raw.strip())==1 and raw.strip() in letters else None
    if style in ("brief","think"):return choice_letter(raw,letters),None,None
    assert len(views)==(len(letters) if style in ("cycle","swap") else 1)
    return best(score),best(views[0]["logits"]),emitted
def drop_answer(raw,style):
    if style!="work":return raw
    s=raw.strip().split("\n")[-1].strip()
    match=re.fullmatch(r"(?i)answer:\s*(.+)",s.replace("**","").replace("`",""))
    return match[1].strip() if match else ""
def grade(folder,phase,key,requested=None):
    data,rows,report=checked_run(folder,phase,key,requested)
    n=len(rows)
    task,style=data["task"],data["style"]
    official=phase=="official"
    if official:
        dest=ROOT/"results"/folder/"scores"
        ref=BASE[task]
        assert data["split"]==ref["split"] and data["shots"]==ref["shots"] and len(data["items"])==ref["count"]
        refs=dict(reference(task))
        assert len(refs)==ref["count"]
        assert {r["id"] for r in rows}==set(sorted(refs,key=lambda uid:rank(SEED,task,uid))[:n])
    else:
        dest=ROOT/"results"/folder/phase
        refs=load(CACHE/"keys"/phase/(key+".json"))
        assert set(refs)=={r["id"] for r in rows}
    dest.mkdir(parents=True,exist_ok=True)
    diagnostics,counts=Counter(),Counter()
    details=[]
    runner=None
    start=time.monotonic()
    if task=="human":
        from wasi import PythonWASI,code_only,DIGEST,FUEL,LIMIT,TIMEOUT
        check=load(CACHE/"bench/wasi-check.json")
        assert check["archiveSHA256"]==DIGEST and check["canonicalPassed"]==check["canonicalTotal"]==n==164
        assert check["fuelLimit"]==FUEL and check["memoryLimit"]==LIMIT and check["timeout"]==TIMEOUT
        assert check["rejectedControl"]=="AssertionError"
        report["sandbox"]=check
        runner=PythonWASI()
    try:
        for i,row in enumerate(rows):
            if time.monotonic()-start>1800:raise TimeoutError("Grading time budget exceeded")
            uid=row["id"]
            gold=refs[uid]
            views=row["views"]
            ans=views[0]["answer"]
            outcome=free=first=""
            if data["thinking"]:diagnostics["directRestarts"]+=int(views[0]["fallback"])
            if task in CHOICE:
                letters=data["items"][i]["options"]
                if official:
                    gold,options=gold
                    assert options==letters
                assert gold in letters
                pred,first,free=predict(views,letters,style)
                outcome=pred or "invalid"
                diagnostics["valid"]+=int(bool(pred))
                if style not in ("brief","think"):
                    diagnostics["firstConstrainedCorrect"]+=int(first==gold)
                    diagnostics["firstFreeCorrect"]+=int(free==gold)
                    diagnostics["validFree"]+=int(bool(free))
                counts[outcome]+=1
                value=int(pred==gold)
            elif task=="gsm":
                expected=gsm_strict(gold)
                assert expected is not None
                strict=gsm_strict(ans)
                value=int(strict==expected)
                diagnostics["validStrict"]+=int(strict is not None)
                target=marked_number(gold)
                assert target is not None
                diagnostics["flexibleLastNumberCorrect"]+=int(final_number(ans)==target)
                diagnostics["markedNumericCorrect"]+=int(marked_number(ans)==target)
            elif task=="drop":
                short=drop_answer(ans,style)
                exact,value=drop_score(short,gold)
                diagnostics["valid"]+=int(bool(short.strip()))
                diagnostics["exactMatches"]+=exact
            elif task=="human":
                judged=runner.test(gold,code_only(ans))
                value=int(judged["passed"])
                outcome=judged["kind"]
                diagnostics[outcome]+=1
            else:raise ValueError(task)
            assert 0<=value<=1
            details.append([uid,digest(ans.encode()),sum(v["generated"] for v in views),outcome,first or "",free or "",value])
    finally:
        if runner is not None:runner.close()
    total=math.fsum(item[-1] for item in details)
    score=100*total/n
    stem=key+"."+str(n)
    out=io.StringIO()
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow(["id","first_answer_sha256","generated_tokens","outcome","first_constrained","first_free","credit"])
    writer.writerows(details)
    evidence=dest/(stem+".csv")
    write(evidence,out.getvalue().encode())
    report.update(score=round(score,6),sumOfCredits=round(total,4),display=round(score,1),
                  diagnostics=dict(diagnostics),choiceCounts=dict(counts),perItemSHA256=checksum(evidence))
    if official:
        gap=round(score,1)-ref["baseline"]
        report.update(name=ref["name"],metric=ref["metric"],baseline=ref["baseline"],full=n==ref["count"],
                      pointGap=round(gap,1),outcome="win" if gap>0 else "loss" if gap<0 else "tie")
        if n<ref["count"]:
            variance=math.fsum((item[-1]-total/n)**2 for item in details)/(n-1)
            margin=196*math.sqrt((1-n/ref["count"])*variance/n)
            report["approx95"]=[round(max(0,score-margin),1),round(min(100,score+margin),1)]
    write_json(dest/(stem+".json"),report)
    print(folder,phase,key,n,report["score"],diagnostics,"seconds",report["seconds"],flush=True)
    return report
if __name__=="__main__":
    folder,phase,*tasks=sys.argv[1:]
    assert re.fullmatch(r"(4B|9B)(-[a-zA-Z0-9]+)?",folder)
    assert phase in ("official","pilot","confirm") and tasks
    if phase=="official":
        proof=load(CACHE/folder/"integrity.json")
        assert checksum(ROOT/"dist"/proof["file"])==proof["fileSHA256"]
    for task in tasks:
        key,_,amount=task.partition(":")
        assert re.fullmatch("[a-z]+-[a-z-]+",key)
        grade(folder,phase,key,int(amount) if amount else None)
