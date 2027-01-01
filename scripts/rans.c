// Four interleaved byte-rANS states with radix 243. All operations fit in
// 32 bits. Decoder checks its frequency tables, state range and entire input.
#include <stddef.h>
#include <stdint.h>
#define BASE 243u
#define LOW (4096u*1024u)
#define SLOTS 4096u
#define HEADER (3+512+16)
#define BLOCK (512u*1024u)
typedef uint32_t u32;
typedef unsigned char u8;
#ifdef __wasm__
#define API(x) __attribute__((export_name(x)))
#else
#define API(x)
#endif
#ifndef __wasm__
static void store(u8 *p,u32 x,int n){for(int i=0;i<n;++i){p[i]=x%BASE;x/=BASE;}}
int encode(const u8 *src,u32 n,const u32 *freq,u8 *out,u32 cap){
    if(n==0||n>BLOCK||cap<HEADER+n*2)return -1;
    u32 start[256],max[256],sum=0;
    for(int i=0;i<256;++i){
        max[i]=freq[i]*(LOW/SLOTS)*BASE;
        start[i]=sum;sum+=freq[i];store(out+3+2*i,freq[i],2);
    }
    if(sum!=SLOTS)return -2;
    u32 s[4]={LOW,LOW,LOW,LOW},k=cap;
    for(int i=(int)n-1;i>=0;i--){
        u32 v=src[i],f=freq[v],t=s[i&3];
        if(!f)return -3;
        while(t>=max[v]){out[--k]=t%BASE;t/=BASE;}
        s[i&3]=(t/f)*SLOTS+t%f+start[v];
    }
    store(out,n,3);
    for(int i=0;i<4;i++)store(out+515+4*i,s[i],4);
    for(u32 j=0;j<cap-k;j++)out[HEADER+j]=out[k+j];
    return HEADER+cap-k;
}
#endif
static u32 lookup[4096];
static u8 digits[BLOCK*2+HEADER+8],result[BLOCK];
API("input") uintptr_t input(void){return (uintptr_t)digits;}
API("output") uintptr_t output(void){return (uintptr_t)result;}
static inline u32 read4(const u8 *p){return p[0]+BASE*(p[1]+BASE*(p[2]+BASE*p[3]));}
API("decode") int decode(u32 size){
    if(size<HEADER||size>BLOCK*2+HEADER)return -1;
    u32 n=digits[0]+BASE*(digits[1]+BASE*digits[2]);
    if(!n || n>BLOCK)return -2;
    u32 k=3,total=0;
    for(u32 v=0;v<256;v++){
        u32 f=digits[k]+BASE*digits[k+1];k+=2;
        if(total+f>SLOTS)return -3;
        for(u32 j=0;j<f;j++)lookup[total++]=v+((f-1)<<8)+(j<<20);
    }
    if(total!=SLOTS)return -4;
    u32 a=read4(digits+k),b=read4(digits+k+4),c=read4(digits+k+8),d=read4(digits+k+12);
    k+=16;
    #define VALID(x) ((x)>=LOW&&(x)<BASE*LOW)
    if(!VALID(a)||!VALID(b)||!VALID(c)||!VALID(d))return -5;
    #define STEP(x,j) { \
       u32 e=lookup[(x)&4095u]; result[i+(j)]=(u8)e; \
       (x)=(1+((e>>8)&4095u))*((x)>>12)+(e>>20); \
       if((x)<LOW){(x)=(x)*BASE+digits[k++];if((x)<LOW)(x)=(x)*BASE+digits[k++];} \
    }
    u32 i=0;
    for(;i+4<=n;i+=4){
        if(k>size)return -6;
        STEP(a,0); STEP(b,1); STEP(c,2); STEP(d,3);
    }
    if(k>size)return -6;
    if(i<n)STEP(a,0);
    if(i+1<n)STEP(b,1);
    if(i+2<n)STEP(c,2);
    if(k!=size || a!=LOW || b!=LOW || c!=LOW || d!=LOW)return -7;
    return (int)n;
}
