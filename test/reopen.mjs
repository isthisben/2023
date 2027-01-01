// Open only the two verified standalone files. No benchmarks or live network.
import { inChrome } from './chrome.mjs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { readFileSync,writeFileSync,createReadStream,statSync } from 'node:fs';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
for(const size of ['4B','9B']){
  const proof=JSON.parse(readFileSync('results/'+size+'/integrity.json'));
  assert.equal(proof.file,'Pico-Pro-'+size+'.html');
  const file=join(homedir(),'Downloads','Pico-pro',proof.file);
  const h=createHash('sha256');for await(const chunk of createReadStream(file,{highWaterMark:4<<20}))h.update(chunk);
  assert.equal(h.digest('hex'),proof.fileSHA256); assert.equal(statSync(file).size,proof.fileBytes);
  await inChrome(file,async(page,started,denied,browser)=>{
    await page.waitForFunction(()=>typeof stream!=='undefined' && (stream.error || window.model),undefined,{timeout:130000});
    const result=await page.evaluate(()=>({error:stream.error,offline:!navigator.onLine,protocol:location.protocol,bytes:LAYOUT.htmlBytes,payload:stream.bytes,ready:!!window.model,loadMs:ui.loadMs,engine:stream.device?'WebGPU':'WASM',requests:performance.getEntriesByType('resource').filter(e=>e.name.startsWith('http')).length}));
    assert.ok(result.offline && result.ready && !result.error && result.protocol==='file:' && !result.requests);
    assert.equal(result.bytes,proof.fileBytes);assert.equal(result.payload,proof.decodedBytes);
    const input=page.getByRole('textbox');
    assert.ok(await input.isVisible() && await input.isEnabled());
    await input.fill('Reply with just OK.');await input.press('Enter');
    await page.waitForFunction(()=>stream.error || (ui.last && !ui.busy),undefined,{timeout:45000});
    const reply=await page.locator('.answer').last().innerText();
    assert.ok(reply.trim());assert.deepEqual(denied,[]);
    const check={...result,reply,chrome:browser.version(),fileSHA:proof.fileSHA256,utc:new Date().toISOString(),denied};
    writeFileSync('results/'+size+'/devices/reopened.json',JSON.stringify(check,null,2)+'\n');
    console.log(size,JSON.stringify(check));
  },{log:false});
}
