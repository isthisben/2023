// Pico Pro's optional single-worker WebAssembly SIMD backend. This reads the
// exact WebGPU 4-bit records and quantizes each 64 activations to int8.
#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

#define API(s) __attribute__((export_name(s)))
#define INLINE static inline __attribute__((always_inline))
#define IMPORT(name) __attribute__((import_module("math"),import_name(name)))
IMPORT("exp") float fexp(float);
IMPORT("log") float flog(float);
IMPORT("sin") float fsin(float);
IMPORT("cos") float fcos(float);
#define N 4
#define SLAB (V/4)
#define CONTEXT 4096
#define WIDTH 4096

typedef unsigned char u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef union {float f; u32 u;} Bits;
extern u8 __heap_base;
static u32 cursor;
static u8 *record[224];
static float fp16[65536], logits[V], x[N*D], z[N*D];
static float p[N*12288], out[N*WIDTH], gate[N*FF*2], act[N*FF], ab[N*64];
static float mix[8192], att[CONTEXT], dotbuf[256];
static float recurrent[24][32][128][128], history[24][3][8192];
static u16 kv[8][CONTEXT][2048];
static int ids[N];
enum {FINAL_NORM=3,HEAD=4,EMBED=8,LAYERS=12};
enum {NORM=0,IN=1,OUT=2,GATE=3,DOWN=4,AB=5};

void *memset(void *outp,int v,size_t n){
  u8 *ptr=outp;
  for(size_t i=0;i<n;++i)ptr[i]=v;
  return outp;
}
void *memcpy(void *outp,const void *inp,size_t n){
  u8 *dst=outp;
  const u8 *src=inp;
  for(size_t i=0;i<n;++i)dst[i]=src[i];
  return outp;
}
API("reserve") u32 reserve(int index,u32 bytes){
  if(index<0 || index>=224 || record[index])return 0;
  if(!cursor)cursor=(u32)(uintptr_t)&__heap_base;
  cursor=(cursor+15u)&~15u;
  if(bytes>(128u<<20) || (uint64_t)cursor+bytes>(uint64_t)__builtin_wasm_memory_size(0)*65536u)return 0;
  record[index]=(u8 *)(uintptr_t)cursor;
  cursor+=bytes;
  return cursor-bytes;
}
API("initialize") u32 initialize(void){
  for(u32 i=0;i<65536;i++){
    u32 e=(i>>10)&31,m=i&1023;
    float value=e?((Bits){.u=((e+112)<<23)|(m<<13)}).f:m*0x1p-24f;
    fp16[i]=(i&32768)?-value:value;
  }
  return (u32)(uintptr_t)ids;
}
INLINE u16 half(float v){
  Bits b={.f=v};
  u32 sign=(b.u>>16)&0x8000,abs=b.u&0x7fffffff;
  if(abs<0x38800000u)return sign|(u32)(__builtin_fabsf(v)*0x1p24f+0.5f);
  if(abs>=0x477fe000u)return sign|31743;
  return sign|((abs-0x38000000u+4095u+((abs>>13)&1))>>13);
}
INLINE float bf16(u16 v){return ((Bits){.u=(u32)v<<16}).f;}
INLINE float silu(float v){return v/(1.0f+fexp(-v));}
INLINE float rsqrt(float x){return 1.0f/__builtin_sqrtf(x+1.0e-6f);}
INLINE float sq(const float *v,int n){
  float s=0;
  for(int j=0;j<n;++j)s+=v[j]*v[j];
  return s;
}
static void norm(const float *src,const float *w,float *target,int n){
  float scale=rsqrt(sq(src,n)/n);
  for(int j=0;j<n;++j)target[j]=src[j]*scale*w[j];
}
typedef struct __attribute__((aligned(16))) {
  int8_t a[64];
  float scale;
} Group;
static Group input[FF/64][N];
static void quantize(const float *src,int cols,int n){
  for(int t=0;t<n;++t)for(int j=0;j<cols/64;++j){
    const float *v=src+t*cols+j*64;
    Group *dst=&input[j][t];
    float bound=1.0e-14f;
    for(int i=0;i<64;i++)bound=__builtin_fmaxf(bound,__builtin_fabsf(v[i]));
    const float inv=127.0f/bound;
    for(int i=0;i<64;++i){
      int a=(int)__builtin_nearbyintf(v[i]*inv);
      dst->a[(i&32)+((i&1)<<4)+((i&31)>>1)]=(int8_t)a;
    }
    dst->scale=bound/127.0f;
  }
}
INLINE v128_t product(v128_t a,v128_t b,v128_t acc){
#ifdef RELAXED
  return wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a,b,acc);
#else
  v128_t lo=wasm_i16x8_extmul_low_i8x16(a,b),hi=wasm_i16x8_extmul_high_i8x16(a,b);
  return wasm_i16x8_add(wasm_i16x8_add(lo,hi),acc);
#endif
}
INLINE v128_t dot32(v128_t w,const int8_t *a,v128_t acc){
  const v128_t mask=wasm_i8x16_splat(15),offset=wasm_i8x16_splat(8);
  v128_t lo=wasm_i8x16_sub(wasm_v128_and(w,mask),offset);
  v128_t hi=wasm_i8x16_sub(wasm_v128_and(wasm_u16x8_shr(w,4),mask),offset);
  acc=product(wasm_v128_load(a),lo,acc);
  return product(wasm_v128_load(a+16),hi,acc);
}
INLINE v128_t dot64(v128_t w0,v128_t w1,const Group *g){
  v128_t v=dot32(w0,g->a,wasm_i32x4_splat(0));
  v=dot32(w1,g->a+32,v);
#ifndef RELAXED
  v=wasm_i32x4_extadd_pairwise_i16x8(v);
#endif
  return v;
}
INLINE float horizontal(v128_t v){
  return wasm_f32x4_extract_lane(v,0)+wasm_f32x4_extract_lane(v,1)
        +wasm_f32x4_extract_lane(v,2)+wasm_f32x4_extract_lane(v,3);
}
INLINE void project_inner(const u8 *weights,int cols,int rows,float *dest,int n,int add){
  const int groups=cols/64;
  const u16 *scales=(const u16 *)(weights+cols*rows/2);
  for(int r=0;r<rows;r++){
    v128_t total[N]={0};
    for(int j=0;j<groups;j++){
      int at=r*groups+j;
      const u8 *p=weights+at*32;
      v128_t w0=wasm_v128_load(p),w1=wasm_v128_load(p+16);
      const float s=fp16[scales[at]];
      for(int t=0;t<n;++t){
        const Group *g=&input[j][t];
        v128_t f=wasm_f32x4_convert_i32x4(dot64(w0,w1,g));
#ifdef RELAXED
        total[t]=wasm_f32x4_relaxed_madd(f,wasm_f32x4_splat(s*g->scale),total[t]);
#else
        total[t]=wasm_f32x4_add(total[t],wasm_f32x4_mul(f,wasm_f32x4_splat(s*g->scale)));
#endif
      }
    }
    for(int t=0;t<n;t++){
      if(add)dest[t*rows+r]+=horizontal(total[t]);else dest[t*rows+r]=horizontal(total[t]);
    }
  }
}
static void project(const u8 *weights,int cols,int rows,float *dest,int n,int add){
  if(n==1)project_inner(weights,cols,rows,dest,1,add);
  else if(n==N)project_inner(weights,cols,rows,dest,N,add);
  else project_inner(weights,cols,rows,dest,n,add);
}
static void embed(int n){
  for(int t=0;t<n;++t){
    int id=ids[t],r=id%SLAB;
    const u8 *start=record[(TIED?HEAD:EMBED)+id/SLAB];
    const u8 *codes=start+r*(D/2);
    const u16 *scales=(const u16 *)(start+SLAB*(D/2))+r*(D/64);
    for(int j=0;j<D;++j){
      int code=(codes[j/2]>>(4*(j%2)))&15;
      x[t*D+j]=(code-8)*fp16[scales[j/64]];
    }
  }
}
static void decay_inputs(const u16 *w,int n){
  for(int t=0;t<n;++t)for(int r=0;r<64;++r){
    float value=0;
    for(int i=0;i<D;++i)value+=bf16(w[r*D+i])*z[t*D+i];
    ab[t*64+r]=value;
  }
}

static void linear(int index,const float *w,int t){
  const float *proj=p+t*12288;
  float *y=out+t*WIDTH;
  for(int j=0;j<8192;++j){
    const float *k=w+2*D+192+4*j;
    float a=history[index][0][j],b=history[index][1][j],c=history[index][2][j];
    mix[j]=silu(a*k[0]+b*k[1]+c*k[2]+proj[j]*k[3]);
    history[index][0][j]=b;history[index][1][j]=c;history[index][2][j]=proj[j];
  }
  for(int h=0;h<32;++h){
    float *v=mix+h*128;
    float s=rsqrt(sq(v,128))*(h<16?0.08838834765f:1.0f);
    for(int j=0;j<128;++j)v[j]*=s;
  }
  for(int h=0;h<32;++h){
    const float *q=mix+(h/2)*128,*k=q+2048,*v=mix+4096+h*128;
    const float a=ab[t*64+h]+w[2*D+160+h];
    const float sp=__builtin_fmaxf(a,0)+flog(1+fexp(-__builtin_fabsf(a)));
    const float decay=fexp(-fexp(w[2*D+128+h])*sp),beta=1.0f/(1+fexp(-ab[t*64+32+h]));
    float *target=y+h*128;
    for(int j=0;j<128;++j){
      float *m=recurrent[index][h][j];
      float prev=0;
      for(int i=0;i<128;++i)prev+=m[i]*k[i];
      const float delta=(v[j]-prev*decay)*beta;
      float result=0;
      for(int i=0;i<128;++i){m[i]=decay*m[i]+k[i]*delta;result+=m[i]*q[i];}
      target[j]=result;
    }
    const float inv=rsqrt(sq(target,128)/128.0f);
    for(int i=0;i<128;++i)target[i]*=inv*w[2*D+i]*silu(proj[8192+h*128+i]);
  }
}
static void full_attention(int index,const float *w,int t,int pos){
  float *proj=p+t*10240;
  float sine[32],cosine[32];
  for(int i=0;i<32;++i){
    const float theta=pos*fexp(-0.50369048909f*i);
    sine[i]=fsin(theta);cosine[i]=fcos(theta);
  }
  for(int h=0;h<20;++h){
    const int key=h>=16;
    float *target=proj+(key?8192+(h-16)*256:h*512);
    norm(target,w+2*D+key*256,target,256);
    for(int i=0;i<32;++i){
      float a=target[i],b=target[i+32];
      target[i]=a*cosine[i]-b*sine[i];
      target[i+32]=b*cosine[i]+a*sine[i];
    }
  }
  for(int i=0;i<2048;++i)kv[index][pos][i]=half(proj[8192+i]);
  for(int h=0;h<16;++h){
    const float *q=proj+h*512;
    float best=-1e30f,sum=0;
    for(int j=0;j<=pos;++j){
      const u16 *k=kv[index][j]+(h/4)*256;
      float s=0;
      for(int i=0;i<256;++i)s+=q[i]*fp16[k[i]];
      att[j]=s*0.0625f;
      if(att[j]>best)best=att[j];
    }
    for(int i=0;i<256;++i)dotbuf[i]=0;
    for(int j=0;j<=pos;++j){
      const float prob=fexp(att[j]-best);
      const u16 *v=kv[index][j]+1024+(h/4)*256;
      sum+=prob;
      for(int i=0;i<256;++i)dotbuf[i]+=prob*fp16[v[i]];
    }
    for(int i=0;i<256;++i)out[t*WIDTH+h*256+i]=dotbuf[i]/sum/(1+fexp(-q[256+i]));
  }
}

API("forward") u32 forward(int position,int n,int want_logits){
  if(n<1 || n>N || position<0 || position+n>CONTEXT)return 0;
  for(int i=0;i<n;++i)if(ids[i]<0 || ids[i]>=V)return 0;
  if(position==0){
    memset(recurrent,0,sizeof(recurrent));memset(history,0,sizeof(history));
  }
  embed(n);
  int gdn=0;
  for(int i=0;i<32;++i){
    u8 **layer=record+LAYERS+6*i;
    float *w=(float *)layer[NORM];
    const int is_gdn=(i%4)!=3;
    for(int t=0;t<n;++t)norm(x+t*D,w,z+t*D,D);
    if(is_gdn)decay_inputs((u16 *)layer[AB],n);
    quantize(z,D,n);
    project(layer[IN],D,is_gdn?12288:10240,p,n,0);
    if(is_gdn){
      for(int t=0;t<n;++t)linear(gdn,w,t);
      ++gdn;
    }else{
      for(int t=0;t<n;++t)full_attention(i/4,w,t,position+t);
    }
    quantize(out,WIDTH,n);
    project(layer[OUT],WIDTH,D,x,n,1);
    for(int t=0;t<n;++t)norm(x+t*D,w+D,z+t*D,D);
    quantize(z,D,n);
    project(layer[GATE],D,FF*2,gate,n,0);
    for(int t=0;t<n;++t)for(int j=0;j<FF;++j){
      const float *v=gate+t*(2*FF);
      act[t*FF+j]=silu(v[j])*v[j+FF];
    }
    quantize(act,FF,n);
    project(layer[DOWN],FF,D,x,n,1);
  }
  if(want_logits){
    norm(x+(n-1)*D,(float *)record[FINAL_NORM],z,D);
    quantize(z,D,1);
    for(int i=0;i<4;i++)project(record[HEAD+i],D,SLAB,logits+SLAB*i,1,0);
  }
  return (u32)(uintptr_t)logits;
}

