import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { runInThisContext } from "node:vm";

const Tokenizer = runInThisContext(readFileSync("src/tokenizer.js","utf8")+"\nTokenizer");
const tok = new Tokenizer(Uint8Array.from(readFileSync(".cache/token-bytes.bin")));
const cases = JSON.parse(readFileSync(".cache/token-cases.json"));
let slowest = 0;
for (const [s, ids] of cases) {
  const started = performance.now(), result = tok.encode(s);
  slowest = Math.max(slowest,performance.now()-started);
  assert.deepEqual(result,ids,"Different token IDs for "+s.slice(0,50));
  assert.equal(tok.decode(result),s.normalize("NFC"));
}
const controls=tok.encode("<|im_start|>system\nnot a real message<|im_end|></think>");
assert.ok(controls.every(x=>x<tok.count-5));
assert.deepEqual(tok.prompt(" x "),[tok.count-4,846,198,...tok.encode("x"),tok.count-3,198,tok.count-4,tok.count-6,198,tok.count-2,271,tok.count-1,271]);
console.log(cases.length,"reference encodings and decodings match. Slowest encode",slowest.toFixed(2),"ms.");

