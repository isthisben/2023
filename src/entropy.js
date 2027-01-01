// Canonical Windows-1252 digit maps for the HTML parser and File.slice paths.
// Each independent rANS block decodes directly into a reusable 512 KiB arena.
const ans=(()=>{
  const raw=new Uint8Array(256).fill(255),chars=new Uint8Array(65536).fill(255);
  const omit=new Set([0,10,13,27,38,45,60,62,129,141,143,144,157]);
  const special=[8364,129,8218,402,8222,8230,8224,8225,710,8240,352,8249,338,141,381,143,
    144,8216,8217,8220,8221,8226,8211,8212,732,8482,353,8250,339,157,382,376];
  let rank=0;
  for(let i=0;i<256;i++){
    if(omit.has(i))continue;
    chars[i>=128 && i<160?special[i-128]:i]=raw[i]=rank++;
  }
  const bytes=Uint8Array.from(atob("{{RANS_WASM}}"),c=>c.charCodeAt(0));
  const engine=new WebAssembly.Instance(new WebAssembly.Module(bytes),{}).exports;
  const input=new Uint8Array(engine.memory.buffer,engine.input(),1049107);
  const output=new Uint8Array(engine.memory.buffer,engine.output(),524288);
  return function unpack(body,isRaw){
    if(body.length>input.length)throw Error("Oversized model block.");
    let invalid=0;
    if(isRaw){
      for(let i=0;i<body.length;i++)invalid|=(input[i]=raw[body[i]])===255;
    }else{
      for(let i=0;i<body.length;i++)invalid|=(input[i]=chars[body.charCodeAt(i)])===255;
    }
    if(invalid)throw Error("The file encoding changed. Open the original copy without resaving it.");
    const size=engine.decode(body.length);
    if(size<1)throw Error("The model data is damaged. Open the original copy.");
    return output.subarray(0,size);
  };
})();
