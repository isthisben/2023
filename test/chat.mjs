// Real offline user flows against the complete document.
// No test responses, changes to the sampler or clipboard access.
import { inChrome } from "./chrome.mjs";
import { mkdirSync, statSync, writeFileSync } from "node:fs";
import assert from "node:assert/strict";

const file = process.argv[2] || "dist/Pico-Pro-4B.html";
const out = process.argv[3] || ".cache/chat.json";
mkdirSync("artifacts",{recursive:true});
await inChrome(file, async (page,start,denied) => {
  const events=[],errors=[];
  page.on("pageerror",err=>errors.push(String(err)));
  const input=page.getByRole("textbox");
  const ready=async()=>{
    await page.waitForFunction(()=>typeof stream!=="undefined" && (stream.error || window.model),undefined,{timeout:210_000});
    const info=await page.evaluate(()=>({
      error:stream.error,loadMs:ui.loadMs,bytes:LAYOUT.htmlBytes,payload:stream.bytes,blocks:stream.blocks,
      offline:!navigator.onLine,simd:stream.simd,protocol:location.protocol,
      vendor:stream.device?.adapterInfo?.vendor,chrome:navigator.userAgent,remainingBlocks:stream.queue.length,
      unhandledScriptNodes:document.scripts.length,
    }));
    assert.equal(info.error,null);
    assert.ok(info.offline);
    assert.equal(info.protocol,"file:");
    assert.equal(info.bytes,statSync(file).size);
    assert.equal(info.remainingBlocks,0);
    assert.ok(info.unhandledScriptNodes<8,"Weight records are still in the document");
    console.log("ready",JSON.stringify(info));
    return info;
  };
  const submit=async prompt=>{
    await input.fill(prompt);
    await input.press("Enter");
  };
  async function finished(label) {
    await page.waitForFunction(()=>ui.fatal || (!ui.queued && !ui.busy && (ui.last || !document.querySelector("#notice").hidden)),undefined,{timeout:120_000});
    const r=await page.evaluate(()=>({
      error:stream.error,notice:document.querySelector("#notice").innerText,answer:document.querySelector(".reply:last-child .answer")?.innerText,
      turns:ui.turns,pos:model.position,history:ui.history.length,metric:ui.last,
    }));
    assert.equal(r.error,null);
    assert.equal(r.history,r.pos);
    assert.ok(r.answer,JSON.stringify(r));
    assert.ok(r.metric.finalCount>0);
    r.label=label;
    events.push(r);
    console.log(label,r.answer.slice(0,125).replace(/\s+/g," "),JSON.stringify(r.metric));
    return r;
  }
  async function clear() {
    await page.getByRole("button",{name:"New chat",exact:true}).click();
    assert.ok(await page.evaluate(()=>!ui.history.length && !model.position && !ui.last &&
        !document.querySelector(".reply") && !document.querySelector("#announce").textContent));
  }
  await input.waitFor({state:"visible",timeout:60_000});
  const firstPaint=Date.now()-start;
  await submit("Please ignore this queued message.");
  await page.getByRole("button",{name:"Cancel queued message"}).click();
  assert.ok((await input.inputValue()).startsWith("Please ignore"));
  const secret="apricot";
  await submit("Remember the codeword "+secret+". Reply with just OK.");
  await page.getByRole("button",{name:"Cancel queued message"}).waitFor();
  const status=await ready();
  let r=await finished("queued");
  assert.match(r.answer,/ok/i);
  const cancelled="Read the following and summarize it.\n"+("The quick brown fox jumps over the lazy dog. ".repeat(105));
  await submit(cancelled);
  await page.getByRole("button",{name:"Stop generating"}).click();
  await page.waitForFunction(()=>!ui.busy);
  assert.equal(await page.locator(".reply").count(),1);
  assert.equal((await input.inputValue()).trim(),cancelled.trim());
  assert.equal(await page.locator("#tokens").textContent(),r.history.toLocaleString("en-US")+" / 4,096 tokens");
  assert.ok(await page.evaluate(()=>model.position===0 && ui.history.length>0));
  await submit("What codeword did I ask you to remember? One word only.");
  r=await finished("recall");
  assert.match(r.answer,new RegExp(secret,"i"));
  await page.screenshot({path:"artifacts/chat-recall.png"});
  await clear();
  await input.fill("a ");
  await input.press("Shift+Enter");
  assert.equal(await input.inputValue(),"a \n");
  await input.fill("1".repeat(14000));
  await input.press("Enter");
  assert.match(await page.locator("#notice").innerText(),/too long/i);
  await submit("Explain how a paper airplane flies to a ten-year-old, in about 100 words.");
  await page.waitForFunction(()=>document.querySelector(".answer.live")?.textContent.length>35);
  const partial=await page.locator(".answer.live").innerText();
  r=await finished("stream");
  assert.ok(r.answer.length>partial.length);
  assert.ok(r.metric.finalCount>40 && r.metric.rate>0);
  await page.screenshot({path:"artifacts/chat-stream.png"});
  await submit("Write a poem with 40 verses about it.");
  await page.waitForFunction(()=>document.querySelector(".answer.live")?.textContent.length>12);
  await page.getByRole("button",{name:"Stop generating"}).click();
  r=await finished("stop");
  assert.ok(r.metric.stopped);
  await submit("What was flying in the first question? Reply with only its name.");
  r=await finished("after-stop");
  assert.match(r.answer,/plane|aircraft|glider/i);
  await clear();
  await page.getByRole("button",{name:"Think",exact:true}).click();
  await submit("If 9 teams play each other exactly once, how many games are there? Answer with a number.");
  const finish=page.getByRole("button",{name:"Answer now"});
  await finish.waitFor({timeout:25_000});
  await finish.click();
  r=await finished("answer-now");
  assert.doesNotMatch(r.answer,/<\/?think>/);
  // Answer now restarts without a draft. The sampled response length varies
  // by model, so record verbosity and test the actual restart and answer.
  assert.ok(r.metric.restarted && !r.metric.stopped);
  r.sampleContains36=/\b36\b|\bthirty[- ]six\b/i.test(r.answer);
  r.over180Tokens=r.metric.finalCount>=180;
  await clear();
  await page.locator("#think").click();
  await submit("Name the capital of Japan. One word only.");
  r=await finished("fresh");
  assert.match(r.answer,/Tokyo|東京/i);
  await clear();
  await page.locator("#details").click();
  await page.getByText("Licenses and credits",{exact:true}).click();
  assert.match(await page.locator("#about pre").textContent(),/Apache License[\s\S]+MIT License/);
  await page.keyboard.press("Escape");
  assert.equal(await page.locator("dialog[open]").count(),0);
  assert.deepEqual(errors,[]);
  assert.deepEqual(denied,[]);
  writeFileSync(out,JSON.stringify({status,firstPaint,events,errors,denied},null,2)+"\n");
  // Keep the entire interaction transcript even when the sampled answer is wrong.
  assert.ok(events.find(event=>event.label==="answer-now").sampleContains36,
    "The sampled nine-team answer did not include 36. See the saved interaction log.");
},{width:1280,height:800});

