// Run six independent, label-free prompts in the exact local HTML. Compare
// all vocabulary logits to an FP32 MLX implementation of the same model.
import { inChrome } from "./chrome.mjs";
import { readFileSync,writeFileSync,mkdirSync,statSync } from "node:fs";
import assert from "node:assert/strict";
const folder=process.argv[2], hash=process.argv[3]||"",root=".cache/"+folder+"/";
const proof=JSON.parse(readFileSync(root+"integrity.json"));
const probes=JSON.parse(readFileSync(root+"probes.json"));
const file="dist/"+proof.file;
const buf=readFileSync(root+"logits.bin"),all=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
assert.equal(all.length,proof.vocabulary*probes.length);
mkdirSync("artifacts/"+folder,{recursive:true});
await inChrome(file,async(page,started,denied,browser)=>{
  await page.waitForFunction(()=>typeof stream!=="undefined" && (stream.error || window.model),undefined,{timeout:210_000});
  const ready=await page.evaluate(()=>({error:stream.error,loadMs:ui.loadMs,bytes:LAYOUT.htmlBytes,payload:stream.bytes,blocks:stream.blocks,
    offline:!navigator.onLine,simd:stream.simd,protocol:location.protocol,engine:stream.cpu?"wasm":"webgpu",fast:stream.cpu?.fast,
    vendor:stream.device?.adapterInfo?.vendor,gpuBytes:stream.gpuBytes,heapBytes:stream.cpu?.capacity,remaining:stream.queue.length}));
  console.log("ready",JSON.stringify(ready));
  assert.equal(ready.error,null);assert.ok(ready.offline && ready.protocol==="file:" && ready.bytes===statSync(file).size);
  assert.equal(ready.payload,proof.decodedBytes);
  const runs=[];
  for(const [index,probe] of probes.entries()){
    if(ready.engine==="wasm" && index>=4)break;
    const run=await page.evaluate(async({prompt,index})=>{
      const m=window.model,tok=m.tokenizer;
      m.reset();
      const ids=tok.prompt(prompt),start=performance.now();
      const scores=await m.prefill(ids);
      const first=performance.now();
      const top=Array.from(scores.keys()).sort((a,b)=>scores[b]-scores[a]).slice(0,8).map(i=>[i,tok.decode([i]),scores[i]]);
      let next=sample(scores,new Set(),{greedy:true}),out=[],times=[];
      const t=performance.now();
      const limit=stream.cpu?10:index===2?72:24;
      while(out.length<limit && next!==VOCAB-3 && next!==VOCAB-5){
        out.push(next);times.push(performance.now()-t);
        if(out.length<limit)next=sample(await m.forward([next]),new Set(),{greedy:true});
      }
      const bytes=new Uint8Array(scores.buffer);
      const data=bytes.toBase64?bytes.toBase64():btoa(Array.from(bytes,x=>String.fromCharCode(x)).join(""));
      return {ids,top,firstMs:first-start,answer:tok.decode(out),out,times,data,
        tps:times.length>1?1000*(times.length-1)/(times.at(-1)-times[0]):null,error:stream.error};
    },{prompt:probe.prompt,index});
    assert.deepEqual(run.ids,probe.ids);
    const raw=Buffer.from(run.data,"base64"),web=new Float32Array(raw.buffer,raw.byteOffset,proof.vocabulary);
    delete run.data;
    const reference=all.subarray(index*proof.vocabulary,(index+1)*proof.vocabulary);
    let dot=0,mag=0,norm=0,mae=0,max=0;
    for(let i=0;i<reference.length;i++){
      const diff=Math.abs(reference[i]-web[i]);
      mae+=diff;max=Math.max(max,diff);
      dot+=web[i]*reference[i];mag+=web[i]**2;norm+=reference[i]**2;
    }
    const order=Array.from(reference.keys()).sort((a,b)=>reference[b]-reference[a]).slice(0,8);
    const same=run.top[0][0]===order[0];
    const overlap=run.top.filter(([id])=>order.includes(id)).length;
    const cosine=dot/Math.sqrt(mag*norm);
    const stats={index,top:run.top[0][1],same,overlap,cosine,mae:mae/reference.length,max,
                 input:run.ids.length,firstMs:run.firstMs,tps:run.tps,reply:run.answer};
    console.log(JSON.stringify(stats));
    assert.equal(run.error,null);
    runs.push(stats);
  }
  await page.screenshot({path:"artifacts/"+folder+"/home.png"});
  await page.locator("#details").click();
  await page.screenshot({path:"artifacts/"+folder+"/about.png"});
  await page.keyboard.press("Escape");
  const info={version:browser.version(),fileSHA256:proof.fileSHA256,mode:hash||"default",ready,runs,denied};
  writeFileSync(root+"parity"+hash+".json",JSON.stringify(info,null,2)+"\n");
  assert.ok(runs.every(r=>r.cosine>(ready.engine==="wasm"?.97:.999) && r.overlap>=(ready.engine==="wasm"?4:6)));
  assert.ok(runs[0].same && /Paris/i.test(runs[0].reply));
  assert.match(runs[1].reply,/204/);
},{hash:hash?"#"+hash:"",width:1280,height:800});
