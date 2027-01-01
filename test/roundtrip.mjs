// Prove the actual embedded WASM reads every record identically through
// Windows-1252 DOM text and the selected-file path. Do not execute the HTML.
import {openSync,readSync,readFileSync,writeFileSync,closeSync,statSync} from "node:fs";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {runInNewContext} from "node:vm";
const folder=process.argv[2],root=".cache/"+folder+"/";
const proof=JSON.parse(readFileSync(root+"integrity.json"));
const quant=JSON.parse(readFileSync(root+"quant.json"));
const file="dist/"+proof.file,fd=openSync(file,"r"),hash=()=>createHash("sha256"),all=hash();
const decoder=new TextDecoder("windows-1252");
function read(n){
  const b=Buffer.allocUnsafe(n);
  assert.equal(readSync(fd,b,0,n,null),n);
  all.update(b);
  return b;
}
try{
  const header=read(524288).toString("ascii");
  const layout=JSON.parse(header.match(/const LAYOUT = (\{.*?\});\n/)[1]);
  assert.equal(layout.htmlBytes,statSync(file).size);
  assert.equal(layout.filename,proof.file);
  const js=readFileSync("src/entropy.js","utf8").replace("{{RANS_WASM}}",readFileSync(".cache/test/rans.wasm").toString("base64"));
  assert.ok(header.includes(js));
  assert.ok(header.includes("connect-src 'none'")&&!header.includes("fetch("));
  const ans=runInNewContext(js+"\nans",{WebAssembly,atob});
  let part=hash(),i=0,n=0;
  const start=Date.now();
  for(const [name,size,blocks] of layout.records){
    const ref=quant.tensors[name],digest=hash();
    assert.equal(size,ref.bytes);
    let bytes=0;
    for(let k=0;k<blocks;k++){
      const len=layout.chunks[i],frame=read(len+layout.overhead);
      assert.equal(frame.toString("ascii",0,4),"<!--");
      assert.equal(frame.toString("ascii",4+len),"--><script>feed()</script>\n");
      part.update(frame);
      const data=frame.subarray(4,4+len),r=Buffer.from(ans(data,true));
      const b=Buffer.from(ans(decoder.decode(data),false));
      assert.ok(r.equals(b));digest.update(r);
      bytes+=r.length;i++;
      if(i%16===0 || i===layout.chunks.length){
        assert.equal(part.digest("hex"),layout.checks[Math.floor((i-1)/16)]);part=hash();
      }
    }
    assert.equal(digest.digest("hex"),ref.sha256);
    assert.equal(bytes,size);n+=bytes;
    if(i%300<=blocks)console.log(name,n,i);
    if(Date.now()-start>300000)throw Error("Verification budget");
  }
  assert.equal(i,layout.chunks.length);
  assert.equal(n,layout.bytes);
  const end="<script>seal()</script>\n</body></html>\n";
  assert.equal(read(end.length).toString(),end);
  assert.equal(all.digest("hex"),proof.fileSHA256);
  const info={...proof,records:layout.records.length,blocks:i,decoded:n,slices:layout.checks.length,
              everyTensorMatched:true,rawAndDOMMatched:true,elapsedSeconds:(Date.now()-start)/1000};
  console.log(info);writeFileSync(root+"roundtrip.json",JSON.stringify(info,null,2)+"\n");
}finally{closeSync(fd);}
