// Pico is an ordinary HTML navigation. Each inert comment carries at most
// about 512 KiB. Local Chrome consumes comments without a fetch or a file picker.
const stream={
  blocks:0,index:0,part:0,offset:0,bytes:0,device:null,gpuBytes:0,largest:0,
  queue:[],weights:new Map(),buffer:null,error:null,sealed:false,
  bufferCount:0,waitBytes:0,maxQueue:0,
};
function failed(reason){
  if(stream.error)return;
  stream.error=String(reason?.message || reason);
  stream.queue.length=0;stream.buffer=null;
  stream.weights.clear();
  stream.device?.destroy();
  stream.cpu?.worker.terminate();
  failUI(stream.error);
  if(!stream.sealed && document.readyState==="loading")window.stop();
}
function allocate(label,size,usage){
  const b=stream.device.createBuffer({label,size,usage});
  stream.gpuBytes+=size;stream.bufferCount++;stream.largest=Math.max(size,stream.largest);
  return b;
}
function receive(chunk){
  const [name,size,parts]=LAYOUT.records[stream.index];
  const bpe=name==="bpe";
  if(!stream.part){
    if(bpe)stream.buffer=new Uint8Array(size);
    else if(!stream.cpu){
      let usage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST;
      if(name.startsWith("head.") || name.startsWith("embed."))usage|=GPUBufferUsage.COPY_SRC;
      stream.buffer=allocate(name,size,usage);
    }
  }
  if(stream.offset+chunk.length>size)throw Error("Oversized data block in "+name);
  if(bpe)stream.buffer.set(chunk,stream.offset);
  else if(stream.cpu)stream.cpu.write(name,size,stream.offset,chunk);
  else stream.device.queue.writeBuffer(stream.buffer,stream.offset,chunk);
  stream.offset+=chunk.length;
  stream.bytes+=chunk.length;
  if(++stream.part===parts){
    if(stream.offset!==size)throw Error("Incomplete weights in "+name);
    if(stream.buffer)stream.weights.set(name,stream.buffer);
    stream.index++;
    stream.part=stream.offset=0;
    stream.buffer=null;
  }
}

function decodeBlock(body,raw=false){
  if(body.length!==LAYOUT.chunks[stream.blocks])throw Error("Unexpected data length. Open the original file.");
  const chunk=ans(body,raw);
  if(stream.device || stream.cpu)receive(chunk);
  else{
    stream.waitBytes+=chunk.length;
    stream.maxQueue=Math.max(stream.maxQueue,stream.waitBytes);
    if(stream.waitBytes>64*1024*1024)throw Error("The graphics device did not start in time. Close other tabs and reopen Pico.");
    stream.queue.push(chunk.slice());
  }
  stream.blocks++;progress((stream.bytes+stream.waitBytes)/LAYOUT.bytes);
}
function feed(){
  const script=document.currentScript,block=script.previousSibling;
  try{
    if(stream.error || stream.sliced)return;
    startBackend();
    if(block?.nodeType!==Node.COMMENT_NODE)throw Error("Missing weight block");
    decodeBlock(block.data);
    // Blink may retain a speculative copy of the input document. Regular
    // parser barriers give that scanner a chance to release earlier bytes.
    if(stream.blocks%24===0 && /Chrome\//.test(navigator.userAgent)){
      document.write('<script src="data:text/javascript,document.currentScript.remove()//'+stream.blocks+'"><'+'/script>');
    }
  }catch(e){failed(e);}
  finally{block?.remove();script.remove();}
}
async function openDevice(){
  let adapter;
  if(navigator.gpu && !["#cpu","#portable"].includes(location.hash)){
    try { adapter=await navigator.gpu.requestAdapter({powerPreference:"high-performance"}); } catch {}
  }
  let device,simd,pipelines;
  if(adapter && !adapter.info?.isFallbackAdapter){
    simd=location.hash!=="#standard" && adapter.features.has("subgroups") &&
      adapter.info?.subgroupMinSize===32 && adapter.info?.subgroupMaxSize===32;
    try{
      device=await adapter.requestDevice({requiredFeatures:simd?["subgroups"]:[]});
      // On phones, check driver compatibility before transferring any weight.
      // Direct file navigation instead overlaps shader setup with the parser.
      if(stream.sliced)pipelines=await Model.compile(device,simd);
    }catch{
      device?.destroy();device=null;
    }
  }
  if(stream.error){device?.destroy();return;}
  if(device){
    device.addEventListener("uncapturederror",ev=>failed(ev.error));
    device.lost.then(info=>failed(info.message||"The GPU stopped. Close other apps and reopen Pico."));
    stream.device=device;stream.simd=simd;
    stream.pipelines=pipelines || Model.compile(device,simd).catch(failed);
  }else{
    const cpu=await CPU.create();
    if(stream.error){cpu.worker.terminate();return;}
    stream.cpu=cpu;
  }
  for(const chunk of stream.queue)receive(chunk);
  stream.queue.length=0;stream.waitBytes=0;
}
let starting;
function startBackend(){return starting??=openDevice().catch(failed);}
// WebKit can spend minutes retaining/re-copying large file navigations.
// Stop before any weights on that engine and use bounded File.slice reads.
const localFile=location.protocol==="file:" || location.protocol==="content:";
const fileSlices=localFile && (/AppleWebKit/.test(navigator.userAgent) &&
  !/(Chrom(e|ium)|Edg)\//.test(navigator.userAgent) || location.hash==="#choose");
if(localFile && !fileSlices)startBackend();
async function seal(){
  try{
    stream.sealed=true;
    await startBackend();
    if(stream.error)return;
    if(stream.blocks!==LAYOUT.chunks.length || stream.index!==LAYOUT.records.length || stream.bytes!==LAYOUT.bytes)
      throw Error("The HTML file is incomplete.");
    if(stream.cpu){
      await stream.cpu.call({op:"ready"});
      stream.cpu.tokenizer=new Tokenizer(stream.weights.get("bpe"));
      stream.cpu.reset();
      await loaded(stream.cpu);
      return;
    }
    await stream.device.queue.onSubmittedWorkDone();
    const pipelines=await stream.pipelines;
    if(stream.error)return;
    const model=new Model(stream,pipelines);
    await stream.device.queue.onSubmittedWorkDone();
    if(!stream.error)await loaded(model);
  }catch(e){failed(e);}
}
document.addEventListener("DOMContentLoaded",()=>{
  if(!stream.sealed && !stream.sliced)failed("The HTML file is incomplete. Check your download.");
},{once:true});

