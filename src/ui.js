// Conversation state lives in this page. Responses are rendered as text.
// There are no external endpoints, storage or telemetry.
const $ = s => document.querySelector(s);
const field = $("#input"), submit = $("#submit"), thread = $("#thread");
const messages = $("#messages"), about = $("#about");
const now = () => performance.now();
const coarse=matchMedia("(pointer:coarse)");
function focusComposer(){
  if(!coarse.matches && !about.open && !ui.fatal)field.focus({preventScroll:true});
}
const ui = {
  busy:false, stop:false, queued:false, think:false, answerNow:false,
  history:[], fatal:false, loadMs:null, turns:0, stick:true,
};
const number = n => n.toLocaleString("en-US");
function element(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}
function icon(name, cls="icon") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("class",cls); svg.setAttribute("aria-hidden","true");
  const use = document.createElementNS(svg.namespaceURI,"use");
  use.setAttribute("href","#"+name);
  svg.append(use);
  return svg;
}
function connection() {
  const text = element("span","",navigator.onLine ? "Local only" : "Offline");
  $("#connection").replaceChildren(navigator.onLine ? element("i") : icon("offline"),text);
  $("#connection").title = "All messages and computation stay on this device.";
}
connection();
window.addEventListener("online",connection);
window.addEventListener("offline",connection);
$("#exact").textContent = number(LAYOUT.htmlBytes)+" bytes";
const discSize=(LAYOUT.htmlBytes/1e9).toFixed(2)+" GB";
$("#foot").textContent = discSize+" · Opening";

function copyButton(text, title="Copy response") {
  const button = element("button","copy");
  button.title = title; button.setAttribute("aria-label",title);
  button.append(icon("copy"));
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(text);
      button.replaceChildren(icon("check"));
      $("#announce").textContent="Copied";
      setTimeout(()=>button.replaceChildren(icon("copy")),1600);
    } catch { notify("Copy is unavailable here. Select the text to copy it."); }
  };
  return button;
}
function inline(parent, text) {
  const re = /(\x60[^\x60\n]+\x60|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g;
  for (const piece of text.split(re)) {
    if (!piece) continue;
    if (piece.length>=3 && piece.startsWith("\x60") && piece.endsWith("\x60"))
      parent.append(element("code","",piece.slice(1,-1)));
    else if (piece.length>=5 && piece.startsWith("**") && piece.endsWith("**"))
      parent.append(element("strong","",piece.slice(2,-2)));
    else if (piece.length>=3 && piece.startsWith("*") && piece.endsWith("*"))
      parent.append(element("em","",piece.slice(1,-1)));
    else parent.append(document.createTextNode(piece));
  }
}
function renderAnswer(root, text) {
  const fragment = document.createDocumentFragment();
  const lines = text.trim().split(/\r?\n/);
  let paragraph = [], list;
  const flush = () => {
    if (paragraph.length) {
      const p=element("p");
      inline(p,paragraph.join("\n")); fragment.append(p); paragraph=[];
    }
    list = null;
  };
  for (let i=0; i<lines.length; i++) {
    const line=lines[i], fence=line.match(/^\s*\x60\x60\x60\s*(.*)$/);
    if (fence) {
      flush();
      const chunk = [];
      while (++i<lines.length && !/^\s*\x60\x60\x60\s*$/.test(lines[i])) chunk.push(lines[i]);
      const code=chunk.join("\n"), box=element("section","code");
      const bar=element("div"), pre=element("pre");
      bar.append(element("span","",fence[1].slice(0,35) || "Code"),copyButton(code,"Copy code"));
      pre.append(element("code","",code)); box.append(bar,pre); fragment.append(box);
      continue;
    }
    const heading=line.match(/^(#{1,6})\s+(.+)/), item=line.match(/^\s*(?:([-*•])|(\d+)[.)])\s+(.+)/);
    if (heading || /^>\s/.test(line)) {
      flush();
      const h=element(heading ? (heading[1].length<3 ? "h3" : "h4") : "blockquote");
      inline(h,heading ? heading[2] : line.slice(2)); fragment.append(h);
    } else if (item) {
      const tag=item[1]?"ul":"ol";
      if (!list || list.localName!==tag) {
        flush(); list=element(tag); if (item[2]) list.start=Number(item[2]);
        fragment.append(list);
      }
      const li=element("li"); inline(li,item[3]); list.append(li);
    } else if (!line.trim()) flush();
    else { if (list) flush(); paragraph.push(line); }
  }
  flush(); root.replaceChildren(fragment);
}
function notify(text="") { $("#notice").hidden=!text; $("#notice").textContent=text; }
function updateField() {
  field.style.height="auto";
  field.style.height=field.scrollHeight+"px";
  submit.disabled = ui.fatal || (!ui.busy && !ui.queued && !field.value.trim());
}
function scrollToEnd() {
  if (ui.stick) thread.scrollTop=thread.scrollHeight;
}
thread.addEventListener("scroll",()=>{
  ui.stick = thread.scrollHeight-thread.scrollTop-thread.clientHeight<88;
},{passive:true});
function showChat(visible) {
  document.body.classList.toggle("talking",visible);
  $("#home").hidden=visible; thread.hidden=!visible;
  $("#examples").hidden=visible || !window.model;
  $("#usage").hidden=!visible;
  updateField();
}
function updateUsage() {
  // An interrupted prefill invalidates the GPU cache, but the next message
  // will replay the completed turns. Count those turns even before replay.
  const used=ui.busy ? window.model.position : ui.history.length;
  $("#tokens").textContent=number(used)+" / "+number(CONTEXT)+" tokens";
}
function buttons() {
  const running=ui.queued || ui.busy;
  submit.classList.toggle("stop",running);
  const title=ui.queued ? "Cancel queued message" : ui.busy ? "Stop generating" : "Send message";
  submit.title=title+(running?" (Esc)":" (Enter)");
  submit.setAttribute("aria-label",title);
  field.readOnly=ui.queued;
  $("#think").disabled=running || ui.fatal;
  $("#new").disabled=ui.busy || ui.fatal;
  updateField();
}
function newChat() {
  if (ui.busy || ui.fatal) return;
  window.model?.reset(); ui.history=[]; ui.turns=0; ui.queued=false;
  ui.last=null; $("#announce").textContent=""; $("#latency").hidden=true;
  messages.replaceChildren(); field.value=""; notify();
  if (!window.model) $("#stage").textContent="Loading weights…";
  buttons(); showChat(false); focusComposer();
}
function cancel() {
  if (ui.queued) {
    ui.queued=false; buttons();
    $("#stage").textContent="Loading weights…"; focusComposer();
  } else if (ui.busy) ui.stop=true;
}
function addTurn(prompt) {
  const user=element("div","user",prompt);
  const row=element("div","reply"), content=element("div","response");
  const pending=element("div","pending"), status=element("span","","Reading your message…");
  const finish=element("button","finish","Answer now");
  finish.hidden=true; finish.onclick=()=>{ ui.answerNow=true; finish.hidden=true; };
  const answer=element("div","answer live"), meta=element("div","metadata");
  meta.hidden=true;
  pending.append(status,finish); content.append(pending,answer,meta);
  row.append(icon("filemark","file"),content); messages.append(user,row);
  ui.stick=true; scrollToEnd();
  return {user,row,pending,status,finish,answer,meta};
}

async function chat() {
  const m=window.model, prompt=field.value.trim();
  if (!prompt || ui.busy || ui.queued || ui.fatal) return;
  if(coarse.matches)field.blur();
  if (!m) {
    ui.queued=true; buttons(); $("#stage").textContent="Message queued · Loading weights…"; return;
  }
  let ids=m.tokenizer.prompt(prompt,ui.turns>0,ui.think);
  const remaining=CONTEXT-ui.history.length-ids.length;
  if (remaining<24) {
    notify(ui.turns ? "This chat is full. Start a new chat or shorten your message." :
      "This message is too long. Shorten it to fit the 4,096-token context.");
    return;
  }
  notify(); ui.busy=true; ui.stop=false; ui.answerNow=false;
  field.value=""; buttons(); showChat(true); updateUsage();
  const turn=addTurn(prompt);
  const start=now(), decoder=new TextDecoder(), seen=new Set(), generated=[];
  let text="", thinking=ui.think, first=0, last=0, count=0, finalCount=0;
  let reasonTime=0,restarted=false;
  try {
    // When stopped midway through prefill, rebuild only the completed turns.
    const input=m.position===ui.history.length ? ids : [...ui.history,...ids];
    if (m.position!==ui.history.length) m.reset();
    let scores=await m.prefill(input,k=>{
      if (input.length>BATCH) turn.status.textContent=`Reading message · ${k} / ${input.length} tokens`;
      updateUsage(); return !ui.stop;
    });
    let limit=remaining;
    const thinkBudget=Math.min(stream.cpu ? 192 : 768,Math.floor(limit/2));
    while (scores && !ui.stop && generated.length<limit) {
      const id=sample(scores,seen,{think:thinking,reasoning:thinking});
      const t=now();
      const end=id===VOCAB-5 || id===VOCAB-3;
      if(thinking && id!==VOCAB-1 && (ui.answerNow || count>=thinkBudget || end)){
        // Forcing a closing tag partway through a thought can make the model
        // continue its draft in the visible response. Reissue the exact user
        // turn with the checkpoint's non-thinking template instead.
        thinking=false; restarted=true; turn.finish.hidden=true;
        turn.status.textContent="Starting a direct reply…";
        ids=m.tokenizer.prompt(prompt,ui.turns>0,false);
        limit=CONTEXT-ui.history.length-ids.length;
        m.reset(); seen.clear(); generated.length=0;
        scores=await m.prefill([...ui.history,...ids],()=>{updateUsage();return !ui.stop;});
        continue;
      }
      if(end)break;
      if(!thinking){
        if(!first)first=t;
        last=t;
      }
      count++; seen.add(id);
      // A rolling presence penalty avoids suppressing common words across
      // an entire essay. Do not penalize the hidden reasoning in the answer.
      if(generated.length>=64){
        const old=generated[generated.length-64];
        if(old!==id && generated.indexOf(old,generated.length-63)===-1)seen.delete(old);
      }
      let step=[id];
      if (thinking) {
        if (id===VOCAB-1) {
          step.push(271); // the template separates reasoning from the reply with two newlines
          thinking=false; seen.clear(); turn.finish.hidden=true;
          reasonTime=(t-start)/1000; turn.status.textContent="Writing…";
        } else {
          turn.status.textContent=`Thinking · ${Math.floor((t-start)/1000)}s`;
          turn.finish.hidden=false;
        }
      } else {
        text+=decoder.decode(m.tokenizer.piece(id),{stream:true}); finalCount++;
        if (text.trim()) {
          turn.pending.hidden=true;
          renderAnswer(turn.answer,text); scrollToEnd();
        }
      }
      generated.push(...step);
      scores=await m.forward(step,generated.length<limit);
      updateUsage();
    }
    text=(text+decoder.decode()).trim();
    if (!text) {
      m.reset(); turn.user.remove(); turn.row.remove();
      if (!field.value) field.value=prompt;
      if (!ui.turns) showChat(false);
      notify(ui.stop ? "Stopped. You can edit and resend your message." : "No reply this time. Try again or turn off Think.");
      updateUsage(); return;
    }
    ui.history.push(...ids,...generated); ui.turns++;
    turn.pending.hidden=true; turn.answer.classList.remove("live"); renderAnswer(turn.answer,text);
    const rate = finalCount>1 && last>first ? (finalCount-1)*1000/(last-first) : null;
    const details=[ui.stop ? "Stopped" : generated.length>=limit ? "Limit reached" : "",
      restarted ? "Direct reply" : reasonTime ? `Thought for ${reasonTime.toFixed(1)}s` : "",
      `${finalCount} token${finalCount===1?"":"s"}`,
      rate ? `${rate.toFixed(1)} tok/s` : ""].filter(Boolean).join("  ·  ");
    turn.meta.append(copyButton(text),element("span","",details));
    turn.meta.hidden=false; scrollToEnd();
    ui.last={count,finalCount,restarted,firstMs:first-start,decodeMs:last-first,rate,elapsedMs:now()-start,stopped:ui.stop};
    $("#firstToken").textContent=Math.round(ui.last.firstMs).toLocaleString("en-US")+" ms";
    $("#latency").hidden=false;
    $("#announce").textContent="Pico replied. "+text;
  } catch (e) {
    turn.pending.hidden=true;
    failed(e);
  } finally {
    ui.busy=false; buttons(); updateUsage();
    focusComposer();
  }
}

let lastPaint=-100;
function progress(fraction) {
  const ms=now()-(ui.loadStart||0);
  if (ms-lastPaint<90 && fraction<1) return;
  lastPaint=ms;
  const percent=Math.min(100,Math.floor(fraction*100));
  $(".track div").style.transform=`scaleX(${fraction})`;
  $(".track").setAttribute("aria-valuenow",percent);
  $("#stage").textContent=ui.queued ? "Message queued" :
    fraction>=1 ? "Starting Pico…" : "Unpacking this file…";
  $("#percent").textContent=`${Math.floor(ms/1000)}s   ·   ${percent}%`;
  document.title=`${LAYOUT.filename} · ${percent}%`;
}
async function loaded(model) {
  // Exercise the prompt and decode paths before declaring the file ready.
  // Discard the blank turn and reset both recurrent and attention positions.
  if(model.device){
    await model.forward([VOCAB-4,846,198],false);
    await model.forward([VOCAB-3]);
    model.reset();
    await model.device.queue.onSubmittedWorkDone();
  }
  if (ui.fatal) return;
  ui.loadMs=now()-(ui.loadStart||0);
  const elapsed=(ui.loadMs/1000).toFixed(1)+" s";
  $("#timing").textContent=elapsed;
  $("#gpu").textContent=stream.cpu ? "CPU · WebAssembly SIMD" : stream.simd ? "WebGPU · 32-lane subgroups" : "WebGPU · portable";
  $("#foot").textContent=`${discSize} · ${stream.cpu?"CPU":"WebGPU"} · Loaded in ${elapsed}`;
  document.title=LAYOUT.filename;
  window.model=model;
  document.body.classList.remove("loading");
  $("#load").hidden=true; $("#examples").hidden=false;
  $("#announce").textContent="The model is ready.";
  const queued=ui.queued;
  ui.queued=false; buttons();
  if (queued) await chat();
  else if (document.activeElement===document.body) focusComposer();
}
function failUI(error) {
  ui.fatal=true; ui.queued=false; ui.stop=true;
  document.body.classList.remove("loading");
  document.title=LAYOUT.filename+" · Unable to load";
  $("#load").hidden=true; $("#examples").hidden=true;
  $("#timing").textContent="Unavailable";
  field.disabled=true; buttons();
  const msg=String(error).split("\n")[0].slice(0,320);
  notify(msg);
  if(stream.device){
    $("#fallback").hidden=false;
    $("#fallback").onclick=()=>{location.hash="cpu";location.reload();};
  }
  console.error(error);
}
field.addEventListener("input",()=>{updateField();if(!ui.fatal)notify();});
field.addEventListener("keydown",ev=>{
  if (ev.key==="Enter" && !ev.shiftKey && !ev.isComposing) {
    ev.preventDefault(); if(!ui.busy && !ui.queued) chat();
  }
});
document.addEventListener("keydown",ev=>{
  if (about.open || ev.isComposing) return;
  if (ev.key==="Escape") cancel();
  if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase()==="k") { ev.preventDefault(); newChat(); }
});
submit.onclick=()=>ui.busy||ui.queued ? cancel() : chat();
$("#new").onclick=newChat;
$("#think").onclick=()=>{
  ui.think=!ui.think;
  $("#think").setAttribute("aria-pressed",ui.think);
  focusComposer();
};
$("#details").onclick=()=>about.showModal();
$("#closeAbout").onclick=()=>about.close();
about.addEventListener("click",ev=>{
  const r=about.getBoundingClientRect();
  if (ev.clientY<r.top || ev.clientY>r.bottom || ev.clientX<r.left || ev.clientX>r.right) about.close();
});
for (const button of document.querySelectorAll("[data-prompt]")) {
  button.onclick=()=>{ field.value=button.dataset.prompt; updateField(); chat(); };
}
// Safari overlays its keyboard. Android often resizes the layout viewport.
// Follow the visual viewport on both without disabling user zoom.
let frame=0;
function resizeViewport(){
  cancelAnimationFrame(frame);
  frame=requestAnimationFrame(()=>{
    const vv=window.visualViewport;
    if(vv && Math.abs(vv.scale-1)>.01)return;
    const h=Math.round(vv?.height||innerHeight);
    const keyboard=coarse.matches && document.activeElement===field && (innerHeight-h>100 || h<550);
    document.body.style.setProperty("--visible",h+"px");
    document.body.style.setProperty("--offset",Math.round(vv?.offsetTop||0)+"px");
    document.body.classList.toggle("keyboard",keyboard);
    document.body.classList.toggle("condensed",h<288);
    updateField();scrollToEnd();
  });
}
window.visualViewport?.addEventListener("resize",resizeViewport);
window.visualViewport?.addEventListener("scroll",resizeViewport);
window.addEventListener("resize",resizeViewport);
field.addEventListener("focus",resizeViewport);
field.addEventListener("blur",resizeViewport);
resizeViewport();
buttons();
