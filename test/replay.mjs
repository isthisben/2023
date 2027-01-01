// Prepare a fresh evaluation cache from the delivered HTML, without needing
// original model weights or executing JavaScript found in a document.
import {openSync,readSync,readFileSync,writeFileSync,mkdirSync,closeSync,statSync,existsSync,createReadStream} from "node:fs";
import {runInNewContext} from "node:vm";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";
const size=process.argv[2];
assert.ok(["4B","9B"].includes(size));
const root=".cache/"+size+"/",evidence="results/"+size+"/";
const hash=b=>createHash("sha256").update(b).digest("hex");
const identity=readFileSync(evidence+"integrity.json"),proof=JSON.parse(identity);
const q=readFileSync(evidence+"quant.json"),quant=JSON.parse(q);
assert.equal(hash(q),proof.quantSHA256);
const file="dist/Pico-Pro-"+size+".html";
assert.equal(proof.file,file.slice(5));
assert.equal(statSync(file).size,proof.fileBytes);
const all=createHash("sha256");
for await(const chunk of createReadStream(file,{highWaterMark:4<<20}))all.update(chunk);
assert.equal(all.digest("hex"),proof.fileSHA256);
const fd=openSync(file,"r");
function read(n){
  assert.ok(Number.isInteger(n) && n>0 && n<=1500000);
  const b=Buffer.allocUnsafe(n);
  assert.equal(readSync(fd,b,0,n,null),n);
  return b;
}
function save(name,b){
  if(existsSync(name))assert.deepEqual(readFileSync(name),b);
  else writeFileSync(name,b,{flag:"wx"});
}
try{
  const header=read(524288).toString("ascii");
  const layout=JSON.parse(header.match(/const LAYOUT = (\{.*?\});\n/)[1]);
  const [name,n,blocks]=layout.records[0];
  assert.equal(name,"bpe");assert.equal(n,quant.tensors.bpe.bytes);
  assert.ok(blocks>0 && blocks<10);
  const decoder=readFileSync("src/entropy.js","utf8").replace("{{RANS_WASM}}",readFileSync(".cache/test/rans.wasm").toString("base64"));
  assert.ok(header.includes(decoder));
  const decode=runInNewContext(decoder+"\nans",{WebAssembly,atob});
  const chunks=[];
  for(let k=0;k<blocks;k++){
    const length=layout.chunks[k],frame=read(length+layout.overhead);
    assert.equal(frame.toString("ascii",0,4),"<!--");
    assert.equal(frame.toString("ascii",4+length),"--><script>feed()</script>\n");
    chunks.push(Buffer.from(decode(frame.subarray(4,4+length),true)));
  }
  const bpe=Buffer.concat(chunks);
  assert.equal(bpe.length,n);assert.equal(hash(bpe),quant.tensors.bpe.sha256);
  mkdirSync(root+"raw",{recursive:true});
  save(root+"raw/bpe",bpe);save(root+"quant.json",q);save(root+"integrity.json",identity);
  console.log(size,"verified HTML and decoded tokenizer",n,"bytes",hash(bpe));
}finally{closeSync(fd);}
