// CPU FP32 implementation of the same pinned architecture-1 inference used
// by the browser port. No environment state enters this library.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define H 2048
#define L 4
#define I 996
#define O 98
#define PARAMETERS 52580352

typedef struct {
    float *weights;
    size_t matrix[L],norm[L],decoder;
    float state[L*H],encoded[H],normalized[H],combined[3*H],output[H],logits[O];
} P6;

void* p6_create(const char* filename) {
    FILE* file=fopen(filename,"rb");if(!file)return NULL;
    P6* p=calloc(1,sizeof(*p));if(!p){fclose(file);return NULL;}
    p->weights=malloc((size_t)PARAMETERS*sizeof(float));
    if(!p->weights||fread(p->weights,sizeof(float),PARAMETERS,file)!=PARAMETERS||fgetc(file)!=EOF){
        fclose(file);free(p->weights);free(p);return NULL;
    }
    fclose(file);
    size_t at=I*H;p->decoder=at;at+=O*H;
    for(int l=0;l<L;l++){p->matrix[l]=at;at+=(size_t)3*H*H;p->norm[l]=at;at+=H;}
    if(at!=PARAMETERS){free(p->weights);free(p);return NULL;}
    return p;
}
void p6_destroy(void* pointer){P6* p=pointer;free(p->weights);free(p);}
void p6_reset(void* pointer){P6* p=pointer;memset(p->state,0,sizeof(p->state));}
static float sigmoid(float x){
    float z=(float)exp((double)-fabsf(x));
    return x>=0?1.f/(1.f+z):z/(1.f+z);
}
static float lerp(float a,float b,float w){
    float diff=b-a;
    return fabsf(w)<.5f?a+w*diff:b-diff*(1.f-w);
}
static void linear(const float* weights,const float* x,float* out,int rows,int columns){
    for(int row=0;row<rows;row++){
        const float* w=weights+(size_t)row*columns;float sum=0;
        for(int i=0;i<columns;i++)sum+=x[i]*w[i];
        out[row]=sum;
    }
}
void p6_forward(void* pointer,const float* observation,int decode,float* logits){
    P6* p=pointer;linear(p->weights,observation,p->encoded,H,I);float* x=p->encoded;
    for(int l=0;l<L;l++){
        float ss=0;for(int h=0;h<H;h++)ss+=x[h]*x[h];
        float inverse=(float)(1.0/sqrt((double)(ss/H+1e-5f)));
        for(int h=0;h<H;h++)p->normalized[h]=(x[h]*inverse)*p->weights[p->norm[l]+h];
        linear(p->weights+p->matrix[l],p->normalized,p->combined,3*H,H);
        for(int h=0;h<H;h++){
            float v=p->combined[h],z=sigmoid(p->combined[H+h]),s=sigmoid(p->combined[2*H+h]);
            float candidate=v>=0?v+.5f:sigmoid(v),next=lerp(p->state[l*H+h],candidate,z);
            p->state[l*H+h]=next;p->output[h]=s*next+(1.f-s)*x[h];
        }
        x=p->output;
    }
    if(decode){linear(p->weights+p->decoder,x,p->logits,O,H);memcpy(logits,p->logits,sizeof(p->logits));}
}
void p6_read_state(void* pointer,float* state){P6* p=pointer;memcpy(state,p->state,sizeof(p->state));}
void p6_observation(const float* fog,int color,int ply,int selected,float* out){
    memcpy(out,fog,899*sizeof(float));memset(out+899,0,(I-899)*sizeof(float));
    if(selected>=0){out[899]=1;out[900+(selected^(color==1?0:56))]=1;}
    for(int k=0;k<16;k++){
        float period=4.f*(float)pow(4096.,(double)((float)k/15.f));
        float phase=(6.283185307179586f*ply)/period;
        out[964+2*k]=(float)sin((double)phase);out[965+2*k]=(float)cos((double)phase);
    }
}
