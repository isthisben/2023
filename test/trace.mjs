// Archive prediction token IDs, timing and letter logits only. Reconstruct the
// exact original browser JSON lines from the tokenizer before any regrading.
import {readFileSync,writeFileSync,mkdirSync,existsSync} from "node:fs";
import {runInThisContext} from "node:vm";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";

const [action,size]=process.argv.slice(2);
assert.ok(["pack","restore","control"].includes(action) && ["4B","9B","9B-think"].includes(size));
const cache=".cache/"+size+"/",dest="results/"+size+"/";
const hash=b=>createHash("sha256").update(b).digest("hex");
const load=path=>JSON.parse(readFileSync(path));
const proof=load(dest+"integrity.json");
const quant=readFileSync(dest+"quant.json");
assert.equal(hash(quant),proof.quantSHA256);
const bpe=readFileSync(cache+"raw/bpe");
assert.equal(hash(bpe),JSON.parse(quant).tensors.bpe.sha256);
const Tokenizer=runInThisContext(readFileSync("src/tokenizer.js","utf8")+"\nTokenizer");
const tok=new Tokenizer(Uint8Array.from(bpe));
const line=x=>JSON.stringify(x)+"\n";
function strip(lines,checksum){
  assert.equal(hash(lines),checksum);
  return lines.trimEnd().split("\n").map(original=>{
    const r=JSON.parse(original);
    for(const v of r.views){
      assert.equal(tok.decode(v.codes),v.answer);
      v.answer=null;
    }
    return r;
  });
}
function restore(rows,checksum){
  const reconstructed=rows.map(r=>{
    for(const v of r.views){
      assert.equal(v.answer,null);
      assert.equal(v.codes.length,v.generated);
      assert.ok(v.codes.every(x=>Number.isSafeInteger(x)&&x>=0&&x<tok.count-5));
      v.answer=tok.decode(v.codes);
    }
    return line(r);
  }).join("");
  assert.equal(hash(reconstructed),checksum,"Original trace digest mismatch");
  return reconstructed;
}
const save=(name,b)=>{
  if(existsSync(name))assert.equal(readFileSync(name,"utf8"),b);
  else writeFileSync(name,b,{flag:"wx"});
};
if(action==="control"){
  for(const key of ["wino-swap","wino-direct"]){
    const path=cache+"confirm/"+key+".jsonl",source=readFileSync(path,"utf8"),sum=load(path+".128.json").traceSHA;
    const serialized=JSON.stringify(strip(source,sum));
    assert.equal(source,restore(JSON.parse(serialized),sum));
    assert.ok(!serialized.includes('"answer":"'));
    console.log("Confirmation trace round trip passed",size,key);
  }
}else{
  const summary=load(dest+"summary.json");
  assert.equal(summary.artifact.fileSHA256,proof.fileSHA256);
  assert.equal(summary.completed,size==="9B-think"?2:7);
  for(const [task,d] of Object.entries(summary.results)){
    const key=task+"-"+d.style;
    assert.match(key,/^[a-z]+-[a-z]+$/);
    const stem=key+"."+d.count,source=cache+"official/"+key+".jsonl";
    const score=load(dest+"scores/"+stem+".json");
    const prefix=action==="pack"?".cache/evidence/tokens/":"tokens/";
    const path=prefix+size+"/"+stem+".json";
    assert.equal(score.traceSHA,d.traceSHA);
    if(action==="pack"){
      const lines=readFileSync(source,"utf8").split("\n").slice(0,d.count);
      assert.equal(lines.length,d.count);
      const rows=strip(lines.join("\n")+"\n",d.traceSHA);
      const stage=load(source+"."+d.count+".json");
      assert.equal(stage.traceSHA,d.traceSHA);
      const serialized=line({stage,rows});
      assert.equal(restore(JSON.parse(serialized).rows,d.traceSHA),lines.join("\n")+"\n");
      mkdirSync(prefix+size,{recursive:true});
      save(path,serialized);
    }else{
      const {stage,rows}=load(path);
      assert.equal(rows.length,d.count);
      assert.equal(stage.traceSHA,d.traceSHA);
      for(const [k,v] of Object.entries(stage))assert.deepEqual(score[k],v);
      const data=restore(rows,d.traceSHA);
      assert.ok(!existsSync(source),"Use a separate fresh replay directory");
      mkdirSync(cache+"official",{recursive:true});
      save(source,data);
      save(source+".runs",score.launches.map(line).join(""));
      save(source+"."+d.count+".json",JSON.stringify(stage,null,2)+"\n");
    }
    console.log(action,size,stem,d.traceSHA);
  }
}
