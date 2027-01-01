// Optional CPU path. The worker owns the only WASM heap. Transferred weight
// chunks are copied straight into their final locations, never concatenated.
function cpuWorker(){
  let engine,ids,logits,vocab;
  const records=[];
  const from64=s=>{
    if(Uint8Array.fromBase64)return Uint8Array.fromBase64(s);
    const raw=atob(s);
    return Uint8Array.from(raw,c=>c.charCodeAt(0));
  };
  self.onmessage=event=>{
    const {op,id,bytes,slot,size,offset,tokens,position,needLogits}=event.data;
    try{
      if(op==="init"){
        vocab=event.data.vocab;
        const dot=from64(event.data.dot);
        const fast=WebAssembly.validate(dot) && !event.data.portable;
        const module=new WebAssembly.Module(fast?dot:from64(event.data.portableCode));
        engine=new WebAssembly.Instance(module,{math:Math}).exports;
        ids=new Int32Array(engine.memory.buffer,engine.initialize(),4);
        self.postMessage({id,fast,capacity:engine.memory.buffer.byteLength});return;
      }
      if(op==="write"){
        if(offset===0){
          const base=engine.reserve(slot,size)>>>0;
          if(!base)throw Error("Not enough memory to place the model on the CPU.");
          records[slot]=new Uint8Array(engine.memory.buffer,base,size);
        }
        records[slot].set(bytes,offset);
        return;
      }
      if(op==="forward"){
        ids.set(tokens);
        const ptr=engine.forward(position,tokens.length,needLogits?1:0);
        if(!ptr)throw Error("CPU context limit reached.");
        if(needLogits){
          logits??=new Float32Array(engine.memory.buffer,ptr,vocab);
          const scores=logits.slice();
          if(!Number.isFinite(scores[0]))throw Error("Invalid CPU inference result.");
          self.postMessage({id,scores},[scores.buffer]);return;
        }
      }
      self.postMessage({id});
    }catch(error){self.postMessage({error:String(error?.message||error)});}
  };
}

class CPU {
  static async create(){
    const src="("+cpuWorker.toString()+")()";
    const url=URL.createObjectURL(new Blob([src],{type:"text/javascript"}));
    const cpu=new CPU();
    try{
      cpu.worker=new Worker(url);
      cpu.pending=new Map();cpu.serial=0;
      cpu.worker.onerror=e=>cpu.fail(e.message||"Unable to start the CPU worker.");
      cpu.worker.onmessage=({data})=>{
        if(data.error){cpu.fail(data.error);return;}
        const cb=cpu.pending.get(data.id);
        cpu.pending.delete(data.id);cb?.resolve(data);
      };
      const result=await cpu.call({op:"init",vocab:LAYOUT.vocab,dot:"{{DOT_WASM}}",portableCode:"{{PORTABLE_WASM}}",
        portable:location.hash==="#portable"});
      cpu.fast=result.fast;cpu.capacity=result.capacity;
      return cpu;
    }catch(e){cpu.worker?.terminate();throw e;}
    finally{URL.revokeObjectURL(url);}
  }
  fail(msg){
    for(const entry of this.pending.values())entry.reject(new Error(msg));
    this.pending.clear();this.worker.terminate();failed(msg);
  }
  call(message){
    if(stream.error)return Promise.reject(new Error(stream.error));
    return new Promise((resolve,reject)=>{
      const id=++this.serial;
      this.pending.set(id,{resolve,reject});
      this.worker.postMessage({...message,id});
    });
  }
  write(name,size,offset,chunk){
    let slot;
    if(name==="norm")slot=3;
    else if(name.startsWith("embed."))slot=8+Number(name.split(".")[1]);
    else if(name.startsWith("head."))slot=4+Number(name.split(".")[1]);
    else{
      const [layer,key]=name.split(".");
      slot=12+Number(layer)*6+["norm","in","out","gate","down","ab"].indexOf(key);
    }
    const bytes=chunk.slice();
    this.worker.postMessage({op:"write",slot,size,offset,bytes},[bytes.buffer]);
  }
  reset(){this.position=0;}
  async forward(ids,needLogits=true){
    if(!ids.length || ids.length>4 || this.position+ids.length>CONTEXT)
      throw Error("Input outside the context window");
    const result=await this.call({op:"forward",tokens:ids,position:this.position,needLogits});
    this.position+=ids.length;
    return result.scores;
  }
  async prefill(ids,onStep){
    let next;
    for(let i=0;i<ids.length;i+=4){
      const tokens=ids.slice(i,i+4);
      next=await this.forward(tokens,i+tokens.length===ids.length);
      if(onStep && onStep(i+tokens.length)===false)return null;
    }
    return next;
  }
}

