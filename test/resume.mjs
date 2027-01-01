// Exercise the real staging, hashing and cursor code in a throwaway fixture.
// No GPU, benchmark data, real result directory or real model is accessible.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { mkdtempSync,mkdirSync,readFileSync,writeFileSync,copyFileSync,rmSync,renameSync } from "node:fs";
const root=mkdtempSync(join(tmpdir(),"pico-resume-fixture-"));
const path=f=>join(root,f);
const write=(name,data)=>writeFileSync(path(name),data);
const json=(name,data)=>write(name,JSON.stringify(data));
const read=name=>readFileSync(path(name),"utf8");
const sha=s=>createHash("sha256").update(s).digest("hex");
try{
  for(const name of ["dist","test",".cache/inputs/confirm",".cache/4B"])mkdirSync(path(name),{recursive:true});
  copyFileSync("test/generation.mjs",path("test/generation.mjs"));
  write("test/decoding.mjs","export function install(){}");
  write("test/chrome.mjs",`
    export async function inChrome(file,run){
      const page={waitForFunction:async()=>{},evaluate:async(fn,req)=>{
        if(req?.prompt)return [{codes:[1],answer:"x",generated:1,n:1,cut:0,maxDiff:0,logits:[2,1]}];
        return {error:null,offline:true,simd:true,protocol:"file:",engine:"webgpu",bytes:4,payload:4};
      }};
      await run(page,0,[],{version:()=>"fixture"});
    }
  `);
  write("dist/fixture","unit");
  json(".cache/4B/integrity.json",{file:"fixture",fileBytes:4,decodedBytes:4,vocabulary:13,fileSHA256:sha("unit")});
  const items=Array.from({length:6},(_,i)=>({id:"fixture"+i,subject:"unit",options:"AB",prompt:"unit"+i}));
  json(".cache/inputs/confirm/unit-check.json",{items,task:"unit",style:"check",phase:"confirm",stages:[2,4,6],shots:0,
    split:"synthetic",limit:1,thinking:false,prefixes:{unit:"test"}});
  const run=(...jobs)=>spawnSync(process.execPath,["test/generation.mjs","4B","confirm",...jobs],
    {cwd:root,env:{...process.env,PICO_GUARD:"1",PICO_SHORT:"1"},timeout:15000,encoding:"utf8"});
  const out=".cache/4B/confirm/unit-check.jsonl";
  const first=run("unit-check:2","unit-check:4","unit-check:4","unit-check");
  assert.equal(first.status,0,first.stderr);
  const bytes=read(out),records=bytes.trim().split("\n").map(line=>JSON.parse(line));
  assert.deepEqual(records.map(x=>x.id),items.map(x=>x.id));
  const last=out+".6.json",marker=read(last);
  assert.equal(JSON.parse(marker).traceSHA,sha(bytes));
  renameSync(path(last),path("saved-marker"));
  const again=run("unit-check");
  assert.equal(again.status,0,again.stderr);assert.equal(read(out),bytes);assert.equal(read(last),marker);
  write(out,bytes.replace('"logits":[2,1]','"logits":[3,1]'));
  const changed=run("unit-check");assert.notEqual(changed.status,0);
  assert.match(changed.stderr,/Stage marker and verified trace differ/);
  write(out,bytes+'{"id":"unfinished"');
  const torn=run("unit-check");assert.notEqual(torn.status,0);assert.match(torn.stderr,/Incomplete trailing record/);
  console.log("Repeated stages, final-marker recovery, changed-logit detection and torn-line rejection passed.");
}finally{rmSync(root,{recursive:true,force:true});}
