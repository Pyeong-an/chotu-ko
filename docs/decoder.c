// Chotu KO V17 browser decoder. MIT. Weights and activations are float32.
// zig cc -target wasm32-freestanding -msimd128 -O3 -ffp-contract=off -nostdlib -Wl,--no-entry -Wl,--strip-all decoder.c -o decoder.wasm
#include <wasm_simd128.h>
#define API(name) __attribute__((export_name(#name)))
// 24 input frames + 4 pending frames on flush + 1 left context.
#define ROWS 1452
#define PARAMS (96*64+64 + 7*(192*112+112+112*64+64) + 320*6+6)
static float w[PARAMS], in[ROWS*96], a[(ROWS+18)*64], b[ROWS*112], out[ROWS*6];
API(weights) float* weights(void){return w;}
API(input) float* input(void){return in;}
API(output) float* output(void){return out;}
API(count) int count(void){return PARAMS;}
typedef v128_t V;
#define F(x) wasm_f32x4_splat(x)
#define L wasm_v128_load
#define S wasm_v128_store
#define ADD wasm_f32x4_add
#define MUL wasm_f32x4_mul
static inline V silu(V x){
    // Reduce exp(-x) to exp(r) * 2^n with |r| <= ln(2)/2.
    V z=wasm_f32x4_pmin(F(80),wasm_f32x4_pmax(F(-80),wasm_f32x4_neg(x)));
    V n=wasm_f32x4_nearest(MUL(z,F(1.44269504f)));
    V r=ADD(ADD(z,MUL(n,F(-.693359375f))),MUL(n,F(.00021219444f)));
    V t=F(1.f/5040);
    #define HORNER(c) t=ADD(F(c),MUL(t,r))
    HORNER(1.f/720); HORNER(1.f/120); HORNER(1.f/24); HORNER(1.f/6);
    HORNER(.5f); HORNER(1.f); HORNER(1.f);
    V scale=wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n),wasm_i32x4_splat(127)),23);
    return wasm_f32x4_div(x,ADD(F(1),MUL(t,scale)));
}
// Weights packed [out/16, taps, channels, 16]. Four consecutive time steps
// reuse every coefficient. Zero halo on either side of the residual stack.
static inline const float *layer(int rows,const float *x,int ic,int taps,int step,
                                 float *y,int oc,const float *p,int mode){
    const float *bias=p+ic*taps*oc;
    for(int j=0;j<oc;j+=16){
        for(int i=0;i<rows;i+=4){
            V sum[4][4]={0};
            const float *q=p+j*ic*taps;
            for(int h=0;h<taps;h++){
                const float *u=x+(i+(h-taps/2)*step)*ic;
                for(int k=0;k<ic;k++,q+=16){
                    V w0=L(q),w1=L(q+4),w2=L(q+8),w3=L(q+12);
                    #pragma clang loop unroll(full)
                    for(int m=0;m<4;m++){
                        V s=wasm_v128_load32_splat(u+k+m*ic);
                        sum[m][0]=ADD(sum[m][0],MUL(s,w0));
                        sum[m][1]=ADD(sum[m][1],MUL(s,w1));
                        sum[m][2]=ADD(sum[m][2],MUL(s,w2));
                        sum[m][3]=ADD(sum[m][3],MUL(s,w3));
                    }
                }
            }
            #pragma clang loop unroll(full)
            for(int m=0;m<4;m++){
                #pragma clang loop unroll(full)
                for(int t=0;t<4;t++){
                    float *dest=y+(i+m)*oc+j+t*4;
                    V v=ADD(sum[m][t],L(bias+j+t*4));
                    if(mode==1)v=silu(v);
                    if(mode==2)v=ADD(v,L(dest));
                    S(dest,v);
                }
            }
        }
    }
    return bias+oc;
}
API(decode) int decode(int n){
    if(n<=0 || n>ROWS)return 0;
    int rows=(n+3)&~3;
    float *x=a+9*64;
    static const int dil[]={1,3,9,1,3,9,1};
    const float *p=layer(rows,in,96,1,1,x,64,w,0);
    for(int i=0;i<7;i++){
        // n may not be divisible by four. Padded activations must stay zero.
        for(int k=n*64;k<(n+9)*64;k+=4)S(x+k,F(0));
        p=layer(rows,x,64,3,dil[i],b,112,p,1);
        p=layer(rows,b,112,1,1,x,64,p,2);
    }
    for(int k=0;k<n*64;k+=4)S(x+k,silu(L(x+k)));
    for(int k=n*64;k<(n+2)*64;k+=4)S(x+k,F(0));
    for(int i=0;i<n;i++){
        float s[6]={0};
        for(int k=0;k<320;k++){
            float v=x[(i-2)*64+k];
            #pragma clang loop unroll(full)
            for(int j=0;j<6;j++)s[j]+=v*p[k*6+j];
        }
        for(int j=0;j<6;j++)out[i*6+j]=s[j]+p[1920+j];
    }
    return n;
}
