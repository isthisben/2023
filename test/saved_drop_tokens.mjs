import {readFileSync as read} from "node:fs";
import{runInThisContext}from"node:vm";
import assert from "node:assert/strict";
const Tokenizer=runInThisContext(read("src/tokenizer.js","utf8")+"\nTokenizer");
const tok=new Tokenizer(Uint8Array.from(read(".cache/9B/raw/bpe")));
const input=JSON.parse(read(".cache/inputs/official/drop-direct.json"));
const rows=read(".cache/9B/official/drop-direct.jsonl","utf8").trimEnd().split("\n");
for(let i=8192;i<rows.length;i++){
 const r=JSON.parse(rows[i]),v=r.views[0],item=input.items[i];
 assert.equal(r.id,item.id);assert.equal(v.answer,tok.decode(v.codes));
 assert.equal(v.n,tok.prompt(input.prefixes[item.subject]+item.prompt,false,false).length);
 assert.ok(v.maxDiff===null||v.maxDiff<1e-4);
}
console.log("Extra saved DROP prompts & responses verified",rows.length-8192);
