// Functions installed only into a reviewed, offline local model tab. No labels.
// All operations call the shipped tokenizer, prefill, forward and sampler.
export function install(){
  const m=window.model,tok=m.tokenizer,device=m.device;
  const makeCache=()=>m.state.map(b=>device.createBuffer({size:b.size,usage:GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST}));
  const cache=makeCache(),baseCache=makeCache();
  function copy(from,to){
    const e=device.createCommandEncoder();
    from.forEach((b,i)=>e.copyBufferToBuffer(b,0,to[i],0,b.size));
    device.queue.submit([e.finish()]);
  }
  let cut=0,prefix="",common=[],root=[];
  const early=text=>{
    const ids=[tok.count-4,846,198,...tok.encode(text)];
    return ids.slice(0,Math.max(0,Math.floor((ids.length-4)/BATCH)*BATCH));
  };
  const aligned=(left,right)=>left.length<=right.length && left.every((v,i)=>right[i]===v);
  const preset=async(ids,start)=>{
    for(let i=start;i<ids.length;i+=BATCH)await m.forward(ids.slice(i,i+BATCH),false);
  };
  window.startTask=async text=>{
    m.reset();
    root=text?early(text):[];
    await preset(root,0);
    copy(m.state,baseCache);
    await device.queue.onSubmittedWorkDone();
    return root.length;
  };
  window.setPrefix=async text=>{
    prefix=text;
    common=early(prefix);
    cut=common.length;
    if(!aligned(root,common))throw Error("Unaligned task prefix");
    copy(baseCache,m.state);
    m.position=root.length;
    await preset(common,root.length);
    copy(m.state,cache);
    await device.queue.onSubmittedWorkDone();
    return cut;
  };
  const predict=async({prompt,limit,verify,options,thinking})=>{
    if(stream.error)throw Error(stream.error);
    const full=tok.prompt(prefix+prompt,false,thinking);
    if(full.length+limit+(thinking?770:0)>CONTEXT || !aligned(common,full))throw Error("Prefix or context");
    copy(cache,m.state);
    m.position=cut;
    let scores=await m.prefill(full.slice(cut));
    let maxDiff=null;
    if(verify){
      m.reset();
      const reference=await m.prefill(full);
      maxDiff=0;
      for(let i=0;i<reference.length;i++)maxDiff=Math.max(maxDiff,Math.abs(scores[i]-reference[i]));
      if(!(maxDiff<1e-4))throw Error("Cache mismatch "+maxDiff);
    }
    const codes=[],seen=new Set(),extra={};
    if(thinking){
      const budget=Math.min(768,Math.floor((CONTEXT-full.length)/2));
      if(budget!==768)throw Error("Insufficient draft space");
      extra.thoughts=0;extra.fallback=false;
      for(let i=0;i<=budget;i++){
        const next=sample(scores,seen,{think:true,reasoning:true,greedy:true});
        if(next===VOCAB-1){scores=await m.forward([next,271]);break;}
        if(i===budget || next===VOCAB-5 || next===VOCAB-3){
          extra.fallback=true;
          const direct=tok.prompt(prefix+prompt);
          if(!aligned(common,direct))throw Error("Restart differs");
          copy(cache,m.state);m.position=cut;
          scores=await m.prefill(direct.slice(cut));
          break;
        }
        extra.thoughts++;
        scores=await m.forward([next]);
      }
    }
    const logits=options?Array.from(options,c=>scores[tok.encode(c)[0]]):undefined;
    for(let i=0;i<limit;i++){
      const next=sample(scores,seen,{greedy:true});
      if(next===VOCAB-5 || next===VOCAB-3)break;
      codes.push(next);
      if(codes.length<limit)scores=await m.forward([next]);
    }
    return {codes,answer:tok.decode(codes),generated:codes.length,n:full.length,cut,maxDiff,logits,...extra};
  };
  window.predict=async request=>{
    const views=request.views||[request.prompt];
    const predictions=[];
    for(const text of views)predictions.push(await predict({...request,prompt:text}));
    return predictions;
  };
}
