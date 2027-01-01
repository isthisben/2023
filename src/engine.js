// Single-copy, four-slab embeddings and output head. All attention state is local.
const CONTEXT=LAYOUT.context, BATCH=32, VOCAB=LAYOUT.vocab;
const SLAB=VOCAB/4, WIDTH=LAYOUT.width, DIM=LAYOUT.dim;
class Model {
  static async compile(device,simd) {
    const pipelines={}, pending=Object.entries(makeKernels(simd,CONTEXT));
    async function worker(){
      while(pending.length){
        const [label,code]=pending.shift();
        const module=device.createShaderModule({label,code});
        pipelines[label]=await device.createComputePipelineAsync({
          label,layout:"auto",compute:{module,entryPoint:"main"},
        });
      }
    }
    await Promise.all([worker(),worker()]);
    return pipelines;
  }
  constructor(stream,pipelines){
    const device=this.device=stream.device,weights=stream.weights;
    this.tokenizer=new Tokenizer(weights.get("bpe"));
    this.position=0;
    this.embeddings=Array.from({length:4},(_,i)=>weights.get((LAYOUT.tied?"head.":"embed.")+i));
    const storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST;
    function alloc(label,words,usage=storage) {
      return allocate(label,words*4,usage);
    }
    const cfg=this.cfg=alloc("positions",4,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const x=alloc("residual",DIM*BATCH);
    const z=alloc("normalized",DIM*BATCH);
    const p=alloc("projection",12288*BATCH);
    const q=alloc("query or delta",4096*BATCH);
    const mix=alloc("convolution",8192*BATCH);
    const coeff=alloc("decay, beta",64*BATCH);
    const scores=alloc("attention",CONTEXT*16*BATCH);
    const values=alloc("gated values",4096*BATCH);
    const gu=alloc("gate + up",(2*WIDTH)*BATCH);
    const act=alloc("SwiGLU",WIDTH*BATCH);
    const input=this.input=alloc("input rows",(DIM/8+DIM/128)*BATCH);
    const logits=this.logits=alloc("logits",VOCAB,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    this.readback=alloc("readback",VOCAB,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);

    const bind=(key,...buffers)=>{
      const pipe=pipelines[key];
      const group=device.createBindGroup({
        label:key, layout:pipe.getBindGroupLayout(0),
        entries:buffers.map((b,binding)=>({binding,resource:b.buffer ? b : {buffer:b}})),
      });
      return (pass,nx,ny=1,nz=1)=>{
        pass.setPipeline(pipe);
        pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(nx,ny,nz);
      };
    };
    const mat=(name,rows,...buffers)=>{
      const one=bind(name+"1",...buffers),eight=bind(name+"8",...buffers);
      return (pass,n)=>n===1 ? one(pass,rows) : eight(pass,rows/4,Math.ceil(n/8));
    };
    this.embed=bind("embed",input,x);
    const swiglu=bind("swiglu",gu,act);
    const softmax=bind("softmax",scores,cfg);
    const convState=[],sequence=[];
    for (let i=0;i<32;i++){
      const w=suffix=>weights.get(i+"."+suffix),norm=w("norm");
      const pre=bind("pre",x,norm,z),post=bind("post",x,norm,z);
      const out=mat("out",DIM,w("out"),values,x);
      const gate=mat("gate",(2*WIDTH),w("gate"),z,gu);
      const down=mat("down",DIM,w("down"),act,x);
      let attention;
      if (i%4===3){
        const kv=alloc(i+".kv",CONTEXT*1024);
        const project=mat("full",10240,w("in"),z,p);
        const rope=bind("rope",p,norm,q,kv,cfg);
        const score=bind("scores",q,kv,scores,cfg);
        const attend=bind("values",scores,kv,p,values,cfg);
        attention=(pass,n,end)=>{
          project(pass,n);
          rope(pass,20,n);
          score(pass,end,16,n);
          softmax(pass,16,n);
          attend(pass,16,n);
        };
      } else {
        const history=alloc(i+".history",24576,storage|GPUBufferUsage.COPY_SRC);
        const state=alloc(i+".state",32*128*128,storage|GPUBufferUsage.COPY_SRC);
        convState.push(history,state);
        const project=mat("lin",12288,w("in"),z,p);
        const convolve=bind("conv",p,norm,history,mix,cfg);
        const decay=bind("ab",w("ab"),z,norm,coeff);
        const delta=bind("delta",mix,coeff,state,q,cfg);
        const gated=bind("gated",q,p,norm,values);
        attention=(pass,n)=>{
          project(pass,n);
          convolve(pass,64);
          decay(pass,32,n);
          delta(pass,4096);
          gated(pass,32,n);
        };
      }
      sequence.push((pass,n,end)=>{
        pre(pass,n);
        attention(pass,n,end);
        out(pass,n);
        post(pass,n);
        gate(pass,n);
        swiglu(pass,WIDTH/512,n);
        down(pass,n);
      });
    }
    this.sequence=sequence;
    this.state=convState;
    this.finalNorm=bind("pre",x,weights.get("norm"),z);
    this.heads=Array.from({length:4},(_,i)=>
      bind("head",weights.get("head."+i),z,{buffer:logits,offset:i*SLAB*4,size:SLAB*4},cfg));
  }
  reset(){
    // The causal mask excludes stale KV rows. Only the recurrent state must
    // be cleared when starting over, including after an interrupted prefill.
    if(this.position){
      const encoder=this.device.createCommandEncoder();
      for(const b of this.state)encoder.clearBuffer(b);
      this.device.queue.submit([encoder.finish()]);
    }
    this.position=0;
  }
  async forward(ids,needLogits=true){
    const n=ids.length,end=this.position+n;
    if(!n || n>BATCH || end>CONTEXT)throw Error("Input outside the context window");
    const device=this.device,queue=device.queue;
    queue.writeBuffer(this.cfg,0,new Uint32Array([this.position,n,0,0]));
    const encoder=device.createCommandEncoder();
    for(let i=0;i<n;++i){
      const id=ids[i],row=id%SLAB,slab=this.embeddings[Math.floor(id/SLAB)];
      const code=DIM/2, scale=DIM/32, pos=i*(code+scale);
      encoder.copyBufferToBuffer(slab,row*code,this.input,pos,code);
      encoder.copyBufferToBuffer(slab,SLAB*code+row*scale,this.input,pos+code,scale);
    }
    const pass=encoder.beginComputePass();
    this.embed(pass,DIM/512,n);
    for(const run of this.sequence)run(pass,n,end);
    if(needLogits){
      this.finalNorm(pass,n);
      for(const head of this.heads)head(pass,SLAB);
    }
    pass.end();
    if(needLogits)encoder.copyBufferToBuffer(this.logits,0,this.readback,0,VOCAB*4);
    queue.submit([encoder.finish()]);
    this.position=end;
    if(!needLogits){await queue.onSubmittedWorkDone();return;}
    await this.readback.mapAsync(GPUMapMode.READ);
    try{
      const scores=new Float32Array(this.readback.getMappedRange()).slice();
      if(!Number.isFinite(scores[0]))throw Error("The GPU returned invalid data. Close other tabs and reopen Pico.");
      return scores;
    }finally{this.readback.unmap();}
  }
  async prefill(ids,onStep){
    let next;
    for(let i=0;i<ids.length;i+=BATCH){
      const chunk=ids.slice(i,i+BATCH);
      next=await this.forward(chunk,i+chunk.length===ids.length);
      if(onStep && onStep(i+chunk.length)===false)return null;
    }
    return next;
  }
}

// Nucleus sampling over the 20 strongest tokens, with special tokens limited
// to the chat template's two terminators and optional end-of-reasoning marker.
function sample(scores, seen, {think=false, greedy=false, reasoning=false} = {}) {
  const best = [], values = [];
  let cutoff = -Infinity;
  for (let i=0; i<VOCAB; i++) {
    if (i>VOCAB-5 && i!==VOCAB-3 && !(reasoning && i===VOCAB-1)) continue;
    const s = scores[i];
    if (s <= cutoff) continue;
    const value = s - (!greedy && seen.has(i) ? (think ? 1.0 : 1.5) : 0);
    if (value <= cutoff) continue;
    let j = values.length;
    while (j>0 && values[j-1]<value) j--;
    values.splice(j,0,value); best.splice(j,0,i);
    if (best.length>20) { best.pop(); values.pop(); }
    if (best.length===20) cutoff=values[19];
  }
  if (greedy) return best[0];
  const weights = values.map(v => Math.exp((v-values[0])/(think ? 1.0 : 0.7)));
  const target = weights.reduce((sum,v)=>sum+v,0)*(think ? 0.95 : 0.80);
  let length=0, sum=0;
  while (length<weights.length && sum<target) sum += weights[length++];
  let draw=Math.random()*sum;
  for (let i=0; i<length; i++) if ((draw -= weights[i]) <= 0) return best[i];
  return best[0];
}
