// Inspect only the HTML that the disposable AVD opened in Chrome from Files.
// The virtual handset is disposable. Only the exact local content URI is used.
import { execFileSync } from "node:child_process";
import { writeFileSync, appendFileSync } from "node:fs";
import assert from "node:assert/strict";
import { setTimeout as wait } from "node:timers/promises";
import { once } from "node:events";
const adb=(...cmd)=>execFileSync("adb",["-P","5057","-s","emulator-5574",...cmd],{timeout:10000,encoding:"utf8"});
assert.equal(adb("emu","avd","name").split(/\r?\n/)[0],"PicoProPixel");
const modelSize=process.env.PICO_MODEL||"4B";
assert.ok(["4B","9B"].includes(modelSize));
const root="content://com.android.externalstorage.documents/document/primary%3ADownload%2FPico-Pro-"+modelSize+".html";
assert.equal(adb("shell","settings get global airplane_mode_on").trim(),"1");
assert.equal(adb("reverse","--list").trim(),"");
let target;
const start=Date.now();
for(let attempt=0;attempt<90 && Date.now()-start<50000;attempt++){
  try {
    const tabs=await (await fetch("http://127.0.0.1:39232/json/list",{signal:AbortSignal.timeout(2000)})).json();
    target=tabs.find(t=>t.url===root);
    if(target)break;
  }catch{}
  await wait(400);
}
assert.ok(target?.webSocketDebuggerUrl?.match(/^ws:\/\/127\.0\.0\.1:39232\/devtools\/page\/\d+$/),"File tab not found");
const ws=new WebSocket(target.webSocketDebuggerUrl);
await once(ws,"open",{signal:AbortSignal.timeout(5000)});
let serial=0;
const pending=new Map();
ws.onmessage=({data})=>{
  const result=JSON.parse(data);
  pending.get(result.id)?.(result);
  pending.delete(result.id);
};
async function send(method,params={}){
  return new Promise((resolve,reject)=>{
    const id=++serial;
    const timeout=setTimeout(()=>reject(Error("CDP operation timed out: "+method)),25000);
    pending.set(id,response=>{
      clearTimeout(timeout);
      if(response.error)reject(Error(response.error.message));
      else resolve(response.result);
    });
    ws.send(JSON.stringify({id,method,params}));
  });
}
async function inspect(fn){
  const res=await send("Runtime.evaluate",{expression:"("+fn.toString()+")()",awaitPromise:true,returnByValue:true});
  if(res.exceptionDetails)throw Error(res.exceptionDetails.exception?.description||res.exceptionDetails.text);
  return res.result.value;
}
function memory(){
  const stats=adb("shell","dumpsys meminfo --package com.android.chrome");
  const processes={};
  let rss=0,pss=0,renderer=0,swapped=0;
  for(const item of stats.split("** MEMINFO in pid ").slice(1)){
    const name=item.match(/^\d+ \[([^\]]+)\]/)?.[1];
    // dumpsys varies the SWAP line label as the process starts swapping.
    const m=item.match(/TOTAL PSS:\s*(\d+)\s+TOTAL RSS:\s*(\d+)\s+TOTAL SWAP(?: PSS)?(?: \(KB\))?:\s*(\d+)/);
    if(!name||!m){writeFileSync(prefix+"-meminfo-skip.txt",stats);return null;}
    processes[name]=[+m[1],+m[2],+m[3]];
    pss+=+m[1];rss+=+m[2];swapped+=+m[3];
    if(name.includes("sandboxed_process"))renderer+=+m[1];
  }
  if(!(pss>0 && renderer>0)){
    writeFileSync(prefix+"-meminfo-skip.txt",stats);
    return null;
  }
  return {pss,rss,renderer,swapped,processes};
}
const prefix=process.argv[2]||".cache/android/local";
const {readFileSync}=await import("node:fs");
const proof=JSON.parse(readFileSync(".cache/"+modelSize+"/integrity.json","utf8"));
let previous="",updated=Date.now(),sent=false,result;
const totalKB=Number(adb("shell","cat /proc/meminfo").match(/MemTotal:\s*(\d+)/)[1]);
const peakKB={pss:0,rss:0,renderer:0,swapped:0};
let count=0,skips=0,consecutive=0;
try{
  writeFileSync(prefix+".jsonl","");
  for(let i=0;i<800 && Date.now()-start<360000;i++){
    const check=await inspect(()=>{
      if(typeof stream==="undefined")return {status:"starting"};
      return {ms:performance.now(),ready:!!window.model,error:stream.error,bytes:stream.bytes,htmlBytes:LAYOUT.htmlBytes,
        backend:stream.cpu?"wasm":stream.device?"gpu":null,simd:stream.simd,fast:stream.cpu?.fast,
        protocol:location.protocol,offline:!navigator.onLine,hosted:!!stream.hosted,userAgent:navigator.userAgent,
        requestCount:performance.getEntriesByType("resource").filter(e=>e.name.startsWith("http")).length,
        blocks:stream.blocks,load:ui.loadMs,queue:stream.maxQueue,w:innerWidth,h:innerHeight,
        answer:document.querySelector(".answer")?.innerText || "",metrics:ui.last,position:window.model?.position};
    });
    if(check.error)throw Error(check.error);
    if(check.ready && !sent){
      assert.ok(check.offline && !check.hosted && check.protocol==="content:" && check.requestCount===0);
      assert.equal(check.htmlBytes,proof.fileBytes);assert.equal(check.bytes,proof.decodedBytes);
      sent=true;
      writeFileSync(prefix+"-ready.png",execFileSync("adb",["-P","5057","-s","emulator-5574","exec-out","screencap","-p"],{timeout:10000,maxBuffer:6000000}));
      await inspect(()=>{
        const f=document.querySelector("#input");
        f.value="Why does the Moon have phases? One short sentence.";
        f.dispatchEvent(new Event("input"));
        document.querySelector("#submit").click();
      });
    }
    const progress=[check.blocks,check.position,check.answer].join("|");
    if(progress!==previous){updated=Date.now();previous=progress;}
    if(Date.now()-updated>50000)throw Error("No model progress for 50s");
    const stats=memory();
    if(!stats){
      skips++;
      assert.ok(++consecutive<5,"No live Chrome renderer for five consecutive samples");
      await wait(180);
      continue;
    }
    consecutive=0;
    for(const k in peakKB)peakKB[k]=Math.max(peakKB[k],stats[k]);
    appendFileSync(prefix+".jsonl",JSON.stringify({at:Date.now()-start,...check,...stats})+"\n");
    count++;
    if(i%15===0)console.log(i,check.blocks,check.backend,check.position,stats.pss);
    if(check.metrics){result=check;break;}
    await wait(160);
  }
  assert.ok(result?.metrics && result.answer && result.metrics.count>1);
  assert.match(result.answer,/moon|sun|lunar/i);
  assert.ok(result.offline && !result.hosted && result.requestCount===0);
  assert.equal(adb("shell","settings get global airplane_mode_on").trim(),"1");
  assert.equal(adb("reverse","--list").trim(),"");
  assert.ok(count>=10 && skips<count/4,"Insufficient memory samples");
  writeFileSync(prefix+".json",JSON.stringify({totalKB,peakKB,sampleCount:count,missedSamples:skips,airplaneMode:true,sha256:proof.fileSHA256,result},null,2)+"\n");
  console.log(peakKB,result.load,result.metrics,result.answer);
}finally{ws.close()}

