// WebKit's bounded local reader. No HTTP, file fetches or hosted path.
function setupSlices(selected=null){
  stream.sliced=true;
  const panel=$("#download"),button=$("#startDownload"),note=$("#downloadNote"),picker=$("#saved");
  $("#compose").hidden=true;$("#load").hidden=true;
  panel.hidden=false;$("#new").disabled=true;
  $("#timing").textContent="Waiting for file";
  $("#foot").textContent=discSize+" · Runs on this device";
  $("#gpu").textContent="Waiting for file";
  button.onclick=()=>picker.click();
  picker.onchange=()=>{
    if(!picker.files.length)return;
    const source=picker.files[0];picker.value="";
    if(source.size!==LAYOUT.htmlBytes){
      note.textContent="Choose the original "+LAYOUT.filename+" ("+number(LAYOUT.htmlBytes)+" bytes).";
      return;
    }
    run(source).catch(failed);
  };
  if(selected)run(selected).catch(failed);
  async function run(file){
    if(file.size!==LAYOUT.htmlBytes)throw Error("Choose the original "+LAYOUT.filename+" file.");
    button.disabled=true;panel.hidden=true;$("#compose").hidden=false;$("#load").hidden=false;
    $("#timing").textContent="Loading…";ui.loadStart=now();buttons();notify();
    await startBackend();
    if(stream.error)return;
    let offset=LAYOUT.headerBytes;
    for(let i=0;i<LAYOUT.checks.length;i++){
      const end=Math.min((i+1)*16,LAYOUT.chunks.length);
      const size=LAYOUT.chunks.slice(i*16,end).reduce((a,n)=>a+n+LAYOUT.overhead,0);
      const data=new Uint8Array(await file.slice(offset,offset+size).arrayBuffer());
      const hex=globalThis.crypto?.subtle
        ?Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",data)),n=>n.toString(16).padStart(2,"0")).join("")
        :await hashwasm.sha256(data);
      if(data.length!==size || hex!==LAYOUT.checks[i])throw Error("This copy could not be verified. Reopen the original file.");
      let at=0;
      while(stream.blocks<end){
        const n=LAYOUT.chunks[stream.blocks];
        decodeBlock(data.subarray(at+4,at+4+n),true);
        at+=n+LAYOUT.overhead;
      }
      if(at!==size)throw Error("Invalid part length.");
      if(stream.cpu)await stream.cpu.call({op:"flush"});
      else await stream.device.queue.onSubmittedWorkDone();
      offset+=size;
    }
    file=null;await seal();
  }
}
if(fileSlices){
  setupSlices();
  window.stop();
}else if(location.protocol==="data:" && window.picoSource instanceof File){
  setupSlices(window.picoSource);
  delete window.picoSource;
}
