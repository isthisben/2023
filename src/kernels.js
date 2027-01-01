// GPU kernels for the text stack of the calibrated 4-bit checkpoints.
// A group of 32 invocations reduces one row/head. Apple GPUs expose 32-lane
// subgroups. The same code also runs with explicit workgroup reductions.
function makeKernels(simd, context) {
  const sources = {};
  const {dim:D,width:F,vocab:V}=LAYOUT;
  const reduce = simd ? `
    enable subgroups;
    fn sum4(x: vec4f, lane: u32) -> vec4f { return subgroupAdd(x); }
    fn total(x: f32, lane: u32) -> f32 { return subgroupAdd(x); }
    fn largest(x: f32, lane: u32) -> f32 { return subgroupMax(x); }
  ` : `
    var<workgroup> partial: array<vec4f, 32>;
    fn reduce4(x: vec4f, lane: u32, takeMax: bool) -> vec4f {
      partial[lane] = x;
      workgroupBarrier();
      for (var step = 16u; step > 0u; step >>= 1u) {
        if (lane < step) {
          let a = partial[lane]; let b = partial[lane + step];
          partial[lane] = select(a + b, max(a, b), takeMax);
        }
        workgroupBarrier();
      }
      let y = partial[0];
      workgroupBarrier();
      return y;
    }
    fn sum4(x: vec4f, lane: u32) -> vec4f { return reduce4(x, lane, false); }
    fn total(x: f32, lane: u32) -> f32 { return sum4(vec4f(x), lane).x; }
    fn largest(x: f32, lane: u32) -> f32 { return reduce4(vec4f(x), lane, true).x; }
  `;
  const shader = (name, args, body, width = 32, helpers = "") => {
    const declarations = args.map((spec, i) => {
      const [id, type = "f32", access = "read"] = spec.split(":");
      const binding = id === "cfg" ? "var<uniform> cfg: vec4u" :
        `var<storage, ${access}> ${id}: array<${type}>`;
      return `@group(0) @binding(${i}) ${binding};`;
    });
    sources[name] = `${reduce}
      ${declarations.join("\n")}
      ${helpers}
      fn silu(v: vec4f) -> vec4f { return v / (1.0 + exp(-v)); }
      @compute @workgroup_size(${width})
      fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
        ${body}
      }
    `;
  };

  // The nibbles store [-8,7] shifted by 8. Each group of 64 shares
  // a signed FP16 scale. Tile 4 output rows over 8 prompt positions.
  function mat(name,cols,rows,{residual=false, head=false, batch=false}={}){
    const R=batch ? 4 : 1, T=batch ? 8 : 1;
    const gen=(count,fn)=>Array.from({length:count},(_,i)=>fn(i)).join("\n");
    const groups=fn=>gen(R,r=>gen(Math.ceil(T/4),t=>fn(r,t)));
    const unpack=gen(R,r=>`
      let ix${r}=(base+${r}u)*${cols/8}u+j;
      let code${r}=w[ix${r}];
      let s${r}=unpack2x16float(w[${cols*rows/8}u+(ix${r}>>4u)])[(j>>3u)&1u];
      let lo${r}=(vec4f((vec4u(code${r})>>vec4u(0,4,8,12)) & vec4u(15))-8.0)*s${r};
      let hi${r}=(vec4f((vec4u(code${r})>>vec4u(16,20,24,28)) & vec4u(15))-8.0)*s${r};
    `);
    const dot=gen(T,t=>`
      let at${t}=(first+${t}u)*${cols/4}u+j*2u;
      let x${t}=x[at${t}];let z${t}=x[at${t}+1u];
      ${gen(R,r=>`v${r}_${t>>2}[${t%4}]+=dot(x${t},lo${r})+dot(z${t},hi${r});`)}
    `);
    const store=groups((r,t)=>`
      let o${r}_${t}=sum4(v${r}_${t},l);
      if (l==0u) {
        ${gen(Math.min(T,4),j=>{
          const index=head ? "base" : `(first+${4*t+j}u)*${rows}u+base+${r}u`;
          return `y[${index}] ${residual ? "+=" : "="} o${r}_${t}[${j}];`;
        })}
      }
    `);
    shader(name,["w:u32","x:vec4f","y:f32:read_write",...(head?["cfg"]:[])],`
      let base=g.x*${R}u;
      let first=${head?"cfg.y-1u":"g.y*"+T+"u"};
      ${groups((r,t)=>`var v${r}_${t}=vec4f(0);`)}
      for(var j=l;j<${cols/8}u;j+=32u){
        ${unpack}
        ${dot}
      }
      ${store}
    `);
  }
  for(const batch of [false,true]){
    const suffix=batch?"8":"1";
    mat("lin"+suffix,D,12288,{batch});
    mat("full"+suffix,D,10240,{batch});
    mat("out"+suffix,4096,D,{batch,residual:true});
    mat("gate"+suffix,D,F*2,{batch});
    mat("down"+suffix,F,D,{batch,residual:true});
  }
  mat("head",D,V/4,{head:true});

  shader("embed",["w:u32","x:vec4f:read_write"],`
    let j=g.x*128u+l;
    let base=g.y*${D/8+D/128}u;
    let code=w[base+(j>>1u)]>>((j&1u)*16u);
    let s=unpack2x16float(w[base+${D/8}u+(j>>5u)])[(j>>4u)&1u];
    x[g.y*${D/4}u+j]=(vec4f((vec4u(code)>>vec4u(0,4,8,12))&vec4u(15))-8.0)*s;
  `,128);
  for(const post of [false,true]){
    shader(post?"post":"pre",["x:vec4f","w:vec4f","z:vec4f:read_write"],`
      let base=g.x*${D/4}u;
      var s=0.0;
      for(var j=l;j<${D/4}u;j+=32u){let v=x[base+j];s+=dot(v,v);}
      let inv=inverseSqrt(total(s,l)/${D}.0+1e-6);
      for(var j=l;j<${D/4}u;j+=32u){z[base+j]=x[base+j]*inv*w[${post?D/4:0}u+j];}
    `);
  }
  shader("swiglu",["x:vec4f","y:vec4f:read_write"],`
    let j=g.x*128u+l;
    let start=g.y*${F/2}u+j;
    y[g.y*${F/4}u+j]=silu(x[start])*x[start+${F/4}u];
  `,128);
  // The Gated DeltaNet's decay and beta projections use the original,
  // unrotated input. Their BF16 values are stored in the upper 16 bits.
  shader("ab",["w:vec2u","z:vec4f","norm","coeff:vec2f:read_write"],`
    var a=0.0;var b=0.0;
    for(var j=l;j<${D/4}u;j+=32u){
      let x=z[g.y*${D/4}u+j];
      let u=w[g.x*${D/4}u+j];let v=w[g.x*${D/4}u+j+${D*8}u];
      let wa=bitcast<vec4f>(vec4u(u.x<<16u,u.x&0xffff0000u,u.y<<16u,u.y&0xffff0000u));
      let wb=bitcast<vec4f>(vec4u(v.x<<16u,v.x&0xffff0000u,v.y<<16u,v.y&0xffff0000u));
      a+=dot(wa,x);b+=dot(wb,x);
    }
    let h=g.x;
    let av=total(a,l)+norm[${D*2+160}u+h];
    let bv=total(b,l);
    let sp=max(0.0,av)+log(1.0+exp(-abs(av)));
    let decay=exp(-exp(norm[${D*2+128}u+h])*sp);
    if(l==0u){coeff[g.y*32u+h]=vec2f(decay,1.0/(1.0+exp(-bv)));}
  `);

  // Recurrent attention. Convolve each channel over the three preceding raw
  // projections and the new projection, then normalize Q and K by head.
  shader("conv", ["proj:vec4f","w:vec4f","history:vec4f:read_write",
                  "mix:vec4f:read_write","cfg"], `
    let j = g.x * 32u + l;
    let c = ${D/2+48}u + j * 4u;
    let filt = transpose(mat4x4f(w[c], w[c+1u], w[c+2u], w[c+3u]));
    var h0 = history[j];
    var h1 = history[2048u+j];
    var h2 = history[4096u+j];
    for (var t = 0u; t < cfg.y; t++) {
      let v = proj[t*3072u + j];
      var r = silu(h0*filt[0] + h1*filt[1] + h2*filt[2] + v*filt[3]);
      h0 = h1; h1 = h2; h2 = v;
      if (g.x < 32u) {
        let inv = inverseSqrt(total(dot(r, r), l) + 1e-6);
        r *= inv * select(1.0, 0.08838834765, g.x < 16u);
      }
      mix[t*2048u + j] = r;
    }
    history[j] = h0; history[2048u+j] = h1; history[4096u+j] = h2;
  `);
  shader("delta", ["mix:vec4f","coeff:vec2f","state:vec4f:read_write",
                   "y:f32:read_write","cfg"], `
    let h = g.x / 128u;
    let j = g.x * 32u + l;
    let qk = h / 2u * 32u + l;
    var m = state[j];
    for (var t = 0u; t < cfg.y; t++) {
      let q = mix[t*2048u+qk];
      let k = mix[t*2048u+qk+512u];
      let v = mix[t*2048u+1024u+g.x/4u][g.x%4u];
      let ab = coeff[t*32u+h];
      m *= ab.x;
      let error = (v - total(dot(m,k),l)) * ab.y;
      m += k * error;
      let result = total(dot(m,q),l);
      if (l == 0u) { y[t*4096u+g.x] = result; }
    }
    state[j] = m;
  `);
  shader("gated", ["x:vec4f","proj:vec4f","w:vec4f","y:vec4f:read_write"], `
    let j = g.x * 32u + l;
    let v = x[g.y*1024u+j];
    let inv = inverseSqrt(total(dot(v,v),l)/128.0 + 1e-6);
    let z = proj[g.y*3072u + 2048u + j];
    y[g.y*1024u+j] = v * inv * w[${D/2}u+l] * silu(z);
  `);


  // Only key/value history uses packed half precision. The matrix products,
  // softmax, rotary embeddings and recurrent update all accumulate in f32.
  const packing=`
    fn half4(v:vec4f)->vec2u{return vec2u(pack2x16float(v.xy),pack2x16float(v.zw));}
    fn single4(v:vec2u)->vec4f{return vec4f(unpack2x16float(v.x),unpack2x16float(v.y));}
  `;
  // Every fourth layer uses grouped-query attention. Rotate the first 64
  // dimensions of each normalized 256-vector, pairing halves, not neighbors.
  shader("rope", ["p:vec4f","w:vec4f","q:vec4f:read_write",
                  "cache:vec2u:read_write","cfg"], `
    let isK = g.x >= 16u;
    let h = g.x - min(g.x, 16u);
    let at = g.y*2560u + select(g.x*128u, 2048u+h*64u, isK);
    let offset = select(${D/2}u, ${D/2+64}u, isK);
    let a = p[at+l]; let b = p[at+l+32u];
    let inv = inverseSqrt(total(dot(a,a)+dot(b,b),l)/256.0 + 1e-6);
    var v = a * inv * w[offset+l];
    let u = b * inv * w[offset+l+32u];
    let pos = cfg.x + g.y;
    if (l < 16u) {
      let opposite = l ^ 8u;
      let neighbor = p[at+opposite] * inv * w[offset+opposite];
      let ix = vec4f(f32((l%8u)*4u)) + vec4f(0,1,2,3);
      let theta = f32(pos) * exp(-0.50369048909 * ix);
      v = v*cos(theta) + select(-neighbor, neighbor, l>=8u)*sin(theta);
    }
    if (isK) {
      let dst = pos * 512u + h * 64u + l;
      cache[dst] = half4(v); cache[dst+32u] = half4(u);
      let src = g.y*2560u + 2304u + h*64u + l;
      cache[dst+256u] = half4(p[src]); cache[dst+288u] = half4(p[src+32u]);
    } else {
      let dst = g.y*1024u+g.x*64u+l;
      q[dst] = v; q[dst+32u] = u;
    }
  `,32,packing);
  shader("scores", ["q:vec4f","cache:vec2u","scores:f32:read_write","cfg"], `
    if (g.x > cfg.x+g.z) { return; }
    let a = g.z*1024u + g.y*64u + l;
    let b = g.x*512u + (g.y/4u)*64u + l;
    let s = total(dot(q[a],single4(cache[b])) + dot(q[a+32u],single4(cache[b+32u])),l);
    if (l==0u) { scores[(g.z*16u+g.y)*${context}u+g.x] = s * 0.0625; }
  `,32,packing);
  shader("softmax", ["s:f32:read_write","cfg"], `
    let start = (g.y*16u+g.x)*${context}u;
    let end = cfg.x+g.y+1u;
    var m = -3.4e38;
    for (var j=l; j<end; j+=32u) { m=max(m,s[start+j]); }
    let top = largest(m,l);
    var acc = 0.0;
    for (var j=l; j<end; j+=32u) {
      let a = exp(s[start+j] - top);
      acc += a;
      s[start+j] = a;
    }
    let inv = 1.0 / total(acc,l);
    for (var j=l; j<end; j+=32u) { s[start+j] *= inv; }
  `);
  shader("values", ["s","cache:vec2u","p:vec4f","y:vec4f:read_write","cfg"], `
    let start = (g.y*16u+g.x)*${context}u;
    let end = cfg.x+g.y+1u;
    let head = 256u + (g.x/4u)*64u+l;
    var acc=vec4f(0);
    for (var j=0u; j<end; j++) { acc += s[start+j]*single4(cache[j*512u+head]); }
    let gate = p[g.y*2560u+g.x*128u+64u+l];
    y[g.y*1024u+g.x*64u+l] = acc/(1.0 + exp(-gate));
  `, 64,packing);
  return sources;
}
