// Pico Pro. Local 4-bit quantizer with one signed half scale per group.
// With an inverse triangular factor, errors are fed into later columns.
// Compile on Apple silicon with clang -O3 -ffast-math -fblocks -framework Accelerate.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#define G 64
#define TILE 128
#define WORKERS 6

static inline float roundq(float x) {return fminf(7,fmaxf(-8,nearbyintf(x)));}
// Clipped, weighted least-squares search. A negative step can represent the
// largest positive coefficient exactly. The zero point remains an integer.
static inline float fit(const float *__restrict w,const float *__restrict importance){
    float lo=0,hi=0;
    for(int k=0;k<G;k++) {hi=fmaxf(hi,w[k]);lo=fminf(lo,w[k]);}
    float bound=fmaxf(hi,-lo);
    float base=copysignf(fmaxf(bound*0.125f,0x1p-22f),hi>-lo?-1.f:1.f);
    float best=1.e33f,step=base;
    for(int t=0;t<8;t++){
        float s=base*(1.09f-.045f*t);
        float denom=1.e-23f,num=0,err=0,inv=1.f/s;
        for(int k=0;k<G;k++){
            const float q=roundq(w[k]*inv);
            const float x=importance[k]*q;
            denom+=q*x;num+=w[k]*x;
        }
        float refined=num/denom;
        for(int k=0;k<G;k++){
            const float q=roundq(w[k]*inv);
            const float e=w[k]-refined*q;
            err+=importance[k]*e*e;
        }
        if(err<best && fabsf(refined)>=0x1p-24f){step=refined;best=err;}
    }
    return (float)(_Float16)step;
}

int solve(float *w,const float *feedback,const float *importance,
          unsigned char *codes,_Float16 *scales,float *scratch,int rows,int dim,int corrected){
    if(rows<=0 || dim%TILE || dim<=0)return -1;
    const int nt=rows<WORKERS ? 1:WORKERS;
    for(int first=0;first<dim;first+=TILE){
        dispatch_apply(nt,dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^(size_t part){
            int low=rows*part/nt,high=rows*(part+1)/nt;
            for(int r=low;r<high;r++){
                float *row=w+r*dim+first;
                float *errors=scratch+r*TILE;
                unsigned char *out=codes+(r*dim+first)/2;
                for(int g=0;g<TILE;g+=G){
                    float step=fit(row+g,importance+first+g);
                    scales[(r*dim+first+g)/G]=(_Float16)step;
                    const float inv=1.f/step;
                    int low4=0;
                    for(int j=g;j<g+G;j++){
                        const float q=roundq(row[j]*inv);
                        int code=(int)q+8;
                        if(j&1)out[j/2]=low4|(code<<4);else low4=code;
                        if(!corrected)continue;
                        const float err=row[j]-q*step;
                        errors[j]=err;
                        const float *f=feedback+(first+j)*dim+first;
                        for(int k=j+1;k<TILE;k++)row[k]-=err*f[k];
                    }
                }
            }
        });
        if(corrected && first+TILE<dim)
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,rows,dim-first-TILE,TILE,
                        -1.f,scratch,TILE,feedback+first*dim+first+TILE,dim,1.f,w+first+TILE,dim);
    }
    return 0;
}
