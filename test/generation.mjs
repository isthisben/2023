// The inference process only receives label-free prompts and local model files.
// Each task can extend a previous run up to any precommitted sample boundary.
import { inChrome } from "./chrome.mjs";
import { install } from "./decoding.mjs";
import { createReadStream,readFileSync,writeFileSync,appendFileSync,existsSync,mkdirSync,statSync,renameSync } from "node:fs";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import { resolve } from "node:path";
const [folder,phase,...jobs]=process.argv.slice(2);
assert.match(folder,/^(4B|9B)(-[a-zA-Z0-9]+)?$/);
assert.ok(["pilot","confirm","official"].includes(phase) && jobs.length);
const hash=b=>createHash("sha256").update(b).digest("hex");
const digest=f=>hash(readFileSync(f));
const root=".cache/"+folder+"/";
const base=root+phase+"/";
mkdirSync(base,{recursive:true});
const proof=JSON.parse(readFileSync(root+"integrity.json"));
const file=resolve("dist/"+proof.file);
assert.equal(statSync(file).size,proof.fileBytes);
const hasher=createHash("sha256");
for await(const chunk of createReadStream(file,{highWaterMark:4<<20}))hasher.update(chunk);
const fileSHA=hasher.digest("hex");
assert.equal(fileSHA,proof.fileSHA256);
const harnessSHA=hash(["test/generation.mjs","test/decoding.mjs","test/chrome.mjs"].map(digest).join(""));
const lock=phase==="official"?JSON.parse(readFileSync("results/"+folder+"/protocol-lock.json")):null;
const protocolSHA=lock?digest("results/"+folder+"/protocol-lock.json"):phase;
if(lock){
  assert.equal(lock.fileSHA,fileSHA);
  for(const [path,h] of Object.entries(lock.files))assert.equal(digest(path),h,"Protocol changed: "+path);
}
let stop=false;
process.on("SIGTERM",()=>{stop=true});process.on("SIGINT",()=>{stop=true});
const startedAt=Date.now();
const ac=()=>process.platform!=="darwin" || (process.env.PICO_GUARD==="1" && process.env.PICO_SHORT==="1")
  || /AC Power/.test(execFileSync("/usr/bin/pmset",["-g","batt"],{encoding:"utf8"}));
function initialPrefix(data){
  const values=Object.values(data.prefixes);
  let p=values[0];
  for(const v of values){
    let n=0;
    while(n<p.length && n<v.length && p[n]===v[n])n++;
    p=p.slice(0,n);
  }
  // With many DROP passages this saves the repeated demonstrations on device.
  if(values.length<2 || data.task!=="drop")return "";
  return p.slice(0,Math.max(0,p.lastIndexOf("Passage: ")));
}
function prepare(job){
  assert.match(job,/^[a-z]+-[a-z-]+(?::[1-9][0-9]*)?$/);
  const [key,count]=job.split(":");
  assert.match(key,/^[a-z]+-[a-z-]+$/);
  const bytes=readFileSync(".cache/inputs/"+phase+"/"+key+".json");
  const inputSHA=hash(bytes);
  const data=JSON.parse(bytes);
  const {items,stages,task,style,shots,split,limit,thinking}=data;
  assert.equal(key,task+"-"+style);
  assert.equal(data.phase,phase);
  assert.equal(new Set(items.map(item=>item.id)).size,items.length);
  assert.ok(items.every(item=>Object.keys(item).every(k=>["subject","id","options","prompt","views"].includes(k))));
  assert.equal(stages.at(-1),items.length);
  const goal=count?Number(count):items.length;
  assert.ok(stages.includes(goal));
  if(lock)assert.equal(lock.prompts[key],inputSHA);
  const revision=hash(fileSHA+inputSHA+harnessSHA+protocolSHA);
  const out=base+key+".jsonl";
  const raw=existsSync(out)?readFileSync(out,"utf8"):"";
  assert.ok(!raw || raw.endsWith("\n"),"Incomplete trailing record. Preserve the trace before recovery.");
  const lines=raw?raw.slice(0,-1).split("\n"):[];
  const rows=lines.map(s=>JSON.parse(s));
  const trace=createHash("sha256");
  assert.ok(rows.length<=items.length);
  let total=0,time=0,atLimit=0,thoughts=0,nViews=0;
  function check(row,i){
    assert.equal(row.id,items[i].id);assert.equal(row.revision,revision,"The run settings changed");
    assert.equal(row.views.length,items[i].views?.length||1);
    assert.ok(Number.isInteger(row.ms)&&row.ms>=0);
    time+=row.ms;
    for(const result of row.views){
      const {generated,n,codes,answer,maxDiff}=result;
      assert.ok(generated<=limit && n+generated+(result.thoughts||0)+(thinking?2:0)<=4096);
      if(thinking)assert.ok(Number.isInteger(result.thoughts)&&result.thoughts>=0&&result.thoughts<=768&&typeof result.fallback==="boolean");
      assert.equal(generated,codes.length);
      assert.ok(codes.every(t=>Number.isSafeInteger(t)&&t>=0&&t<proof.vocabulary-5));
      assert.equal(typeof answer,"string");
      if(items[i].options)assert.ok(result.logits.length===items[i].options.length && result.logits.every(Number.isFinite));
      if(i<2 || i%251===0 || stages.includes(i+1) || maxDiff!==null)assert.ok(Number.isFinite(maxDiff) && maxDiff<1e-4);
      total+=generated;atLimit+=Number(generated===limit);thoughts+=result.thoughts||0;nViews++;
    }
  }
  const summary=(count=rows.length)=>({task,style,phase,shots,split,limit,thinking,count,population:items.length,views:nViews,
    generated:total,atLimit,thoughts,seconds:time/1000,fileSHA,inputSHA,harnessSHA,protocolSHA,revision});
  function checkpoint(n){
    const path=out+"."+n+".json",totalAtStage={...summary(n),traceSHA:trace.copy().digest("hex")};
    if(existsSync(path)){
      assert.deepEqual(JSON.parse(readFileSync(path)),totalAtStage,"Stage marker and verified trace differ");
      return;
    }
    const tmp=path+".writing-"+process.pid;
    writeFileSync(tmp,JSON.stringify(totalAtStage,null,2)+"\n",{flag:"wx",flush:true});
    renameSync(tmp,path);
  }
  // Recover an interrupted final append without running that question again.
  rows.forEach((row,i)=>{
    check(row,i);
    trace.update(lines[i]+"\n");
    if(stages.includes(i+1))checkpoint(i+1);
  });
  assert.ok(stages.every(n=>n<=rows.length || !existsSync(out+"."+n+".json")),"Stage marker ahead of trace");
  async function run(page,ready){
    if(rows.length>=goal)return;
    const start=rows.length;
    console.log("begin",key,start,goal,JSON.stringify(summary()));
    appendFileSync(out+".runs",JSON.stringify({starting:start,utc:new Date().toISOString(),goal,...ready,fileSHA,inputSHA,harnessSHA,protocolSHA,revision})+"\n");
    await page.evaluate(prefix=>window.startTask(prefix),initialPrefix(data));
    let previous=null;
    for(let i=start;i<goal;i++){
      if(Date.now()>startedAt+11.8*3600*1000)throw Error("Wall-time bound, progress saved");
      if(stop || existsSync(".cache/PAUSE") || existsSync(out+".pause") || ((i-start)%20===0 && !ac()))throw Error("Paused, progress saved");
      const {id,subject,prompt,options,views}=items[i];
      const begin=Date.now();
      let timer;
      try{
        const infer=async()=>{
          if(previous!==subject){
            await page.evaluate(prefix=>window.setPrefix(prefix),data.prefixes[subject]);
            previous=subject;
          }
          return page.evaluate(request=>window.predict(request),{prompt,options,views,limit,thinking,verify:i<2||i===start||i%251===0||stages.includes(i+1)});
        };
        const timeout=new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error("No result in 180 s")),180000)});
        const result=await Promise.race([infer(),timeout]);
        const row={id,revision,views:result,ms:Date.now()-begin};
        check(row,i);
        const line=JSON.stringify(row)+"\n";
        appendFileSync(out,line,{flush:stages.includes(i+1)});trace.update(line);rows.push(row);
        if(i===start || (i+1)%25===0 || stages.includes(i+1))console.log(key,i+1,"/",goal,"generated",total,"draft",thoughts,"seconds",time/1000);
        if(i>=9 && rows.slice(-10).every(r=>r.views.every(v=>v.generated===0)))throw Error("Ten empty answers");
        if(stages.includes(rows.length)){
          checkpoint(rows.length);
          console.log("complete",key,rows.length,"seconds",time/1000);
        }
      }finally{clearTimeout(timer);}
    }
  }
  return {run,needed:rows.length<goal};
}
// Validate all requests up front. Re-read the current cursor at each handoff,
// including when a later job extends an earlier stage in this browser.
const needed=jobs.map(job=>prepare(job).needed);
if(needed.some(Boolean)){
  await inChrome(file,async(page,started,denied,browser)=>{
    await page.waitForFunction(()=>typeof stream!=="undefined" && (stream.error || window.model),undefined,{timeout:210_000});
    const ready=await page.evaluate(()=>({error:stream.error,ms:ui.loadMs,bytes:LAYOUT.htmlBytes,payload:stream.bytes,offline:!navigator.onLine,simd:stream.simd,protocol:location.protocol,engine:stream.device?"webgpu":"cpu"}));
    ready.chrome=browser.version();
    assert.equal(ready.error,null);assert.ok(ready.offline && ready.simd && ready.bytes===proof.fileBytes && ready.payload===proof.decodedBytes);
    assert.ok(ready.protocol==="file:" && ready.engine==="webgpu");assert.deepEqual(denied,[]);
    console.log("ready",JSON.stringify(ready));
    await page.evaluate(install);
    for(const job of jobs)await prepare(job).run(page,ready);
    assert.deepEqual(denied,[]);
  });
}
