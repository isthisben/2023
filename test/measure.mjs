// Same UI and question on all platforms. Darwin process data is collected
// outside the app. No injected model, token choices, output, or fake timers.
import { inChrome } from "./chrome.mjs";
import { readFileSync, writeFileSync, openSync,closeSync,statSync,mkdirSync } from "node:fs";
import { execFileSync,spawn } from "node:child_process";
import { once } from "node:events";
import assert from "node:assert/strict";
const file=process.argv[2]||"dist/Pico-Pro-4B.html";
const out=process.argv[3]||".cache/mac";
const mode=process.argv[4]||"";
const prompt="Why does the Moon have phases? One short sentence.";
let sampler,results,session;
const roles={};
async function identify(){
  const {processInfo}=await session.send("SystemInfo.getProcessInfo");
  for(const {id,type} of processInfo){
    const t=type.toLowerCase();
    roles[id]=t==="browser"?"app":t==="renderer"?"content":t.includes("gpu")?"gpu":"other";
  }
  return processInfo;
}
mkdirSync("artifacts",{recursive:true});
try{
  await inChrome(file,async(page,started,denied,browser)=>{
    await page.locator("#input").waitFor({state:"visible",timeout:40000});
    const toInputMs=Date.now()-started;
    await page.waitForFunction(()=>stream.error || window.model,undefined,{timeout:150000});
    const info=await page.evaluate(()=>({
      error:stream.error,loadMs:ui.loadMs,byteLength:LAYOUT.htmlBytes,payload:stream.bytes,blocks:stream.blocks,
      offline:!navigator.onLine,backend:stream.cpu?"wasm":"webgpu",subgroups:stream.simd,
      vendor:stream.device?.adapterInfo?.vendor,gpuAllocations:stream.bufferCount,gpuBytes:stream.gpuBytes,
      largestGPUBuffer:stream.largest,queuedBytes:stream.maxQueue,
      wasmCapacity:stream.cpu?.capacity,protocol:location.protocol,
    }));
    assert.equal(info.error,null);
    assert.ok(info.offline && info.protocol==="file:" && info.byteLength===statSync(file).size);
    console.log("ready",JSON.stringify(info));
    const input=page.getByRole("textbox");
    const runs=[];
    for(const text of [prompt,"Explain the greenhouse effect in about 100 words."]){
      if(runs.length)await page.locator("#new").click();
      await input.fill(text);await page.locator("#submit").click();
      await page.waitForFunction(()=>stream.error || (!ui.busy && ui.last),undefined,{timeout:100000});
      const answer=await page.evaluate(()=>({message:document.querySelector(".answer")?.innerText,metrics:ui.last,error:stream.error}));
      assert.equal(answer.error,null);assert.ok(answer.message && answer.metrics.rate>0);
      runs.push({text,...answer});console.log(JSON.stringify(answer.metrics));
    }
    await page.screenshot({path:"artifacts/mac-chat.png"});
    await page.locator("#new").click();
    await page.screenshot({path:"artifacts/mac-home.png"});
    await identify();
    results={version:browser.version(),toInputMs,info,runs,denied};
  },{hash:mode?"#"+mode:"",width:1280,height:800,before:async(page,browser)=>{
    session=await browser.newBrowserCDPSession();
    const processes=await identify();
    const {id}=processes.find(p=>p.type==="browser");
    assert.ok(Number.isInteger(id) && id>1);
    const fd=openSync(out+".footprint","w");
    try{sampler=spawn(".cache/test/footprint",["chrome",String(id),"260"],{stdio:["ignore",fd,"inherit"]});}
    finally{closeSync(fd);}
    await once(sampler,"spawn");
  }});
}finally{
  if(sampler && sampler.exitCode===null){
    const done=once(sampler,"close");sampler.kill("SIGTERM");await done;
  }
}
results.memory=JSON.parse(execFileSync("python3",["test/usage.py",out+".footprint",JSON.stringify(roles)],{encoding:"utf8"}));
assert.ok(results.memory.peak.total>1e9,"Missing GPU allocation in the renderer/process measurements");
console.log(results.memory);
writeFileSync(out+".json",JSON.stringify(results,null,2)+"\n");
