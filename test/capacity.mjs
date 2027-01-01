// Allocate address ranges in the CPU fallback, including pointers above 2 GiB.
// No weights are copied and no browser or model inference is involved.
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
for (const size of process.argv.slice(2)){
  assert.ok(["4B","9B"].includes(size));
  const folder=".cache/"+size+"/";
  const {tensors}=JSON.parse(readFileSync(folder+"quant.json"));
  for (const variant of ["portable","dot"]){
    const {instance:{exports:engine}}=await WebAssembly.instantiate(readFileSync(folder+variant+".wasm"),{math:Math});
    const ids=engine.initialize()>>>0;
    let end=0;
    for(const [name,{bytes}] of Object.entries(tensors)){
      if(name==="bpe")continue;
      let slot;
      if(name==="norm")slot=3;
      else if(name.startsWith("embed."))slot=8+Number(name.split(".")[1]);
      else if(name.startsWith("head."))slot=4+Number(name.split(".")[1]);
      else{
        const [layer,key]=name.split(".");
        slot=12+Number(layer)*6+["norm","in","out","gate","down","ab"].indexOf(key);
      }
      const offset=engine.reserve(slot,bytes)>>>0;
      assert.ok(offset>0 && offset>=end);
      end=offset+bytes;
      assert.ok(end<=engine.memory.buffer.byteLength);
    }
    console.log(JSON.stringify({size,variant,ids,end,capacity:engine.memory.buffer.byteLength,unused:engine.memory.buffer.byteLength-end}));
  }
}
