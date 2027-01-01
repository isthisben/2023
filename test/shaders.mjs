import { inChrome } from "./chrome.mjs";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import assert from "node:assert/strict";

mkdirSync(".cache", {recursive: true});
const file = ".cache/shaders.html";
const spec=process.argv[2]==="9B"?{dim:4096,width:12288,vocab:81920}:{dim:2560,width:9216,vocab:98304};
const js = "const LAYOUT="+JSON.stringify(spec)+";\n"+readFileSync("src/kernels.js", "utf8");
writeFileSync(file, '<!doctype html><meta charset="utf-8"><title>Kernel validation</title><script>' + js + '</script>');
await inChrome(file, async page => {
  await page.waitForLoadState("load");
  const results = await page.evaluate(async () => {
    const all = [];
    for (const simd of [true, false]) {
      const adapter = await navigator.gpu.requestAdapter();
      if (simd && !adapter.features.has("subgroups")) continue;
      const d = await adapter.requestDevice({requiredFeatures:simd ? ["subgroups"] : []});
      const errors = [];
      const entries = Object.entries(makeKernels(simd, 4096));
      for (const [label, code] of entries) {
        d.pushErrorScope("validation");
        const module = d.createShaderModule({label,code});
        const info = await module.getCompilationInfo();
        const messages = info.messages.filter(m=>m.type==="error");
        if (messages.length) errors.push({label, errors:messages.map(m=>m.message+" line "+m.lineNum)});
        else {
          try { await d.createComputePipelineAsync({layout:"auto",compute:{module,entryPoint:"main"}}); }
          catch (e) { errors.push({label, errors:[String(e)]}); }
        }
        await d.popErrorScope();
      }
      all.push({simd,total:entries.length,errors});
      d.destroy();
    }
    return all;
  });
  console.log(JSON.stringify(results,null,2));
  assert.ok(results.length && results.every(r=>!r.errors.length));
});
