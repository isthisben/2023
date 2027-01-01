// Retokenize every complete prompt with the file's own BPE bytes. No labels.
import { readFileSync } from "node:fs";
import { runInThisContext } from "node:vm";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
const [folder,phase,key,amount]=process.argv.slice(2);
assert.match(folder,/^(4B|9B)(-[a-zA-Z0-9]+)?$/);
assert.match(key,/^[a-z]+-[a-z-]+$/);
assert.ok(["official","pilot","confirm"].includes(phase));
const root=".cache/"+folder+"/";
const Tokenizer=runInThisContext(readFileSync("src/tokenizer.js","utf8")+"\nTokenizer");
const bpe=readFileSync(root+"raw/bpe");
const config=JSON.parse(readFileSync(root+"quant.json"));
assert.equal(createHash("sha256").update(bpe).digest("hex"),config.tensors.bpe.sha256);
const tok=new Tokenizer(Uint8Array.from(bpe));
assert.equal(tok.count,config.vocab);
const {items,prefixes,limit,thinking,stages}=JSON.parse(readFileSync(".cache/inputs/"+phase+"/"+key+".json"));
const rows=amount?readFileSync(root+phase+"/"+key+".jsonl","utf8").split("\n").slice(0,Number(amount)).map(s=>JSON.parse(s)):null;
const count=amount?Number(amount):items.length;
assert.ok(stages.includes(count));
if(rows)assert.equal(rows.length,count);
let n=0,max=0,min=Infinity,sum=0,total=0,work=0,checks=0,worst=0,active=null,common=[],groups=0;
const perStage=[];
for(let i=0;i<count;i++){
  const {id,subject,prompt,views,options}=items[i];
  if(active!==subject){
    active=subject;
    const tokens=[tok.count-4,846,198,...tok.encode(prefixes[subject])];
    common=tokens.slice(0,Math.max(0,Math.floor((tokens.length-4)/32)*32));
    groups++;work+=common.length;
  }
  if(options)for(const letter of options)assert.equal(tok.encode(letter).length,1);
  const prompts=views||[prompt];
  assert.equal(prompts[0],prompt);
  if(rows){assert.equal(rows[i].id,id);assert.equal(rows[i].views.length,prompts.length);}
  for(const [j,text] of prompts.entries()){
    const full=tok.prompt(prefixes[subject]+text,false,thinking);
    assert.ok(common.every((t,p)=>full[p]===t));
    assert.ok(full.length+limit+(thinking?770:0)<=4096,"Context overflow at "+id);
    if(thinking)assert.ok(4096-full.length>=1536);
    min=Math.min(min,full.length);max=Math.max(max,full.length);sum+=full.length;
    work+=full.length-common.length;n++;
    if(rows){
      const v=rows[i].views[j];
      assert.equal(v.cut,common.length);
      assert.equal(v.n,full.length);
      assert.ok(v.generated<=limit && v.generated>=0 && v.generated===v.codes.length);
      assert.ok(v.codes.every(c=>Number.isSafeInteger(c) && c>=0 && c<tok.count-5));
      assert.equal(tok.decode(v.codes),v.answer,"Different token text on row "+i);
      if(thinking){
        assert.ok(Number.isInteger(v.thoughts)&&v.thoughts>=0&&v.thoughts<=768);
        assert.equal(typeof v.fallback,"boolean");
      }
      if(options){
        assert.ok(v.logits.length===options.length && v.logits.every(Number.isFinite));
        if(v.generated && options.includes(tok.decode([v.codes[0]]))){
          const ch=tok.decode([v.codes[0]]);
          if(ch.length===1)assert.equal(v.logits[options.indexOf(ch)],Math.max(...v.logits));
        }
      }
      if(i<2 || i%251===0 || stages.includes(i+1) || v.maxDiff!==null){
        assert.ok(Number.isFinite(v.maxDiff) && v.maxDiff<1e-4);
        checks++;worst=Math.max(worst,v.maxDiff);
      }
      total+=v.generated;
    }
  }
  if(stages.includes(i+1))perStage.push({count:i+1,n,sum,work,groups});
}
console.log(JSON.stringify({verifiedPrompts:n,verifiedGeneratedTokens:total,minPrompt:min,maxPrompt:max,limit,
  prefixChecks:checks,worstPrefixDifference:worst,groups,perStage}));
