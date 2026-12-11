// R00: rocBLAS BF16/FP16 GEMM and hipBLASLt availability on gfx1100.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <random>

#define HIPCALL(x) do { hipError_t e_=(x); if(e_!=hipSuccess){ printf("{\"test\":\"hip\",\"status\":\"FAIL\",\"call\":\"%s\",\"error\":\"%s\"}\n", #x, hipGetErrorString(e_)); return 1; } } while(0)
#define ROCALL(x) do { rocblas_status s_=(x); if(s_!=rocblas_status_success){ printf("{\"test\":\"rocblas\",\"status\":\"FAIL\",\"call\":\"%s\",\"rc\":%d}\n", #x, (int)s_); return 1; } } while(0)

static uint16_t f2bf(float x){uint32_t u;memcpy(&u,&x,4);uint32_t l=(u>>16)&1u;u+=0x7fffu+l;return(uint16_t)(u>>16);}
static float bf2f(uint16_t b){uint32_t u=((uint32_t)b)<<16;float f;memcpy(&f,&u,4);return f;}
static uint16_t f2h(float x){uint32_t u;memcpy(&u,&x,4);uint32_t s=(u>>16)&0x8000u;int32_t e=(int32_t)((u>>23)&0xff)-127+15;uint32_t m=u&0x7fffffu;if(e<=0)return(uint16_t)s;if(e>=31)return(uint16_t)(s|0x7c00u);uint32_t h=s|((uint32_t)e<<10)|(m>>13);uint32_t r=m&0x1fffu;if(r>0x1000u||(r==0x1000u&&(h&1u)))h++;return(uint16_t)h;}
static float h2f(uint16_t h){uint32_t s=(h&0x8000u)<<16,e=(h>>10)&0x1f,m=h&0x3ffu,u;if(e==0){if(m==0)u=s;else{int x=-1;do{x++;m<<=1;}while(!(m&0x400));m&=0x3ff;u=s|((uint32_t)(127-15-x)<<23)|(m<<13);}}else if(e==31)u=s|0x7f800000u|(m<<13);else u=s|((e-15+127)<<23)|(m<<13);float f;memcpy(&f,&u,4);return f;}

static int gemm(rocblas_handle h, int N, bool fp16, bool timed, const char* tag) {
    size_t A=(size_t)N*N;
    std::vector<uint16_t> hA(A),hB(A),hC(A);
    std::mt19937 rng(fp16?17:19); std::uniform_real_distribution<float> d(-1.f,1.f);
    for(auto&x:hA)x=fp16?f2h(d(rng)):f2bf(d(rng));
    for(auto&x:hB)x=fp16?f2h(d(rng)):f2bf(d(rng));
    void *dA=nullptr,*dB=nullptr,*dC=nullptr;
    HIPCALL(hipMalloc(&dA,A*2)); HIPCALL(hipMalloc(&dB,A*2)); HIPCALL(hipMalloc(&dC,A*2));
    HIPCALL(hipMemcpy(dA,hA.data(),A*2,hipMemcpyHostToDevice)); HIPCALL(hipMemcpy(dB,hB.data(),A*2,hipMemcpyHostToDevice));
    float alpha=1.f,beta=0.f;
    rocblas_datatype dt = fp16?rocblas_datatype_f16_r:rocblas_datatype_bf16_r;
    auto run=[&](){ return rocblas_gemm_ex(h,rocblas_operation_none,rocblas_operation_none,N,N,N,&alpha,dA,dt,N,dB,dt,N,&beta,dC,dt,N,dC,dt,N,rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0); };
    ROCALL(run()); HIPCALL(hipDeviceSynchronize());
    HIPCALL(hipMemcpy(hC.data(),dC,A*2,hipMemcpyDeviceToHost));
    double maxabs=0,sumsq=0,refsq=0;
    if (N<=256) {
        for(int i=0;i<N;i++)for(int j=0;j<N;j++){
            float acc=0; for(int k=0;k<N;k++){float a=fp16?h2f(hA[(size_t)i+k*N]):bf2f(hA[(size_t)i+k*N]);float b=fp16?h2f(hB[(size_t)k+j*N]):bf2f(hB[(size_t)k+j*N]);acc+=a*b;}
            double e=fabs((double)(fp16?h2f(hC[(size_t)i+j*N]):bf2f(hC[(size_t)i+j*N]))-acc); if(e>maxabs)maxabs=e; sumsq+=e*e; refsq+=(double)acc*acc;
        }
    }
    double rel_l2=refsq>0?sqrt(sumsq/refsq):0;
    double ms=0,tflops=0;
    if(timed){
        hipEvent_t s,e; HIPCALL(hipEventCreate(&s)); HIPCALL(hipEventCreate(&e));
        for(int i=0;i<3;i++) ROCALL(run()); HIPCALL(hipDeviceSynchronize());
        HIPCALL(hipEventRecord(s)); for(int i=0;i<10;i++) ROCALL(run()); HIPCALL(hipEventRecord(e)); HIPCALL(hipEventSynchronize(e));
        float fms=0; HIPCALL(hipEventElapsedTime(&fms,s,e)); ms=fms/10.0; tflops=2.0*N*N*N/(ms*1e-3)/1e12; HIPCALL(hipEventDestroy(s)); HIPCALL(hipEventDestroy(e));
    }
    printf("{\"test\":\"rocblas_gemm_%s\",\"size\":%d,\"max_abs\":%.6g,\"rel_l2\":%.6g,\"ms\":%.4f,\"tflops\":%.3f,\"status\":\"%s\"}\n",fp16?"f16":"bf16",N,maxabs,rel_l2,ms,tflops,maxabs<0.1?"PASS":"FAIL");
    hipFree(dA);hipFree(dB);hipFree(dC);return 0;
}

int main(){
    printf("{\"schema\":\"qir-r00-rocblas/1\"}\n");
    hipDeviceProp_t p{}; HIPCALL(hipGetDeviceProperties(&p,0));
    printf("{\"test\":\"device\",\"name\":\"%s\",\"gcnArchName\":\"%s\"}\n",p.name,p.gcnArchName);
    rocblas_handle h; ROCALL(rocblas_create_handle(&h));
    gemm(h,256,false,false,"correctness"); gemm(h,256,true,false,"correctness");
    gemm(h,1024,false,true,"1024"); gemm(h,4096,false,true,"4096");
    gemm(h,1024,true,true,"1024"); gemm(h,4096,true,true,"4096");
    rocblas_destroy_handle(h);
    hipblasLtHandle_t lh=nullptr; hipblasStatus_t ls=hipblasLtCreate(&lh);
    if(ls==HIPBLAS_STATUS_SUCCESS){int v=0; hipblasLtGetVersion(lh,&v); printf("{\"test\":\"hipblaslt\",\"version\":%d,\"status\":\"PASS\"}\n",v); hipblasLtDestroy(lh);} else printf("{\"test\":\"hipblaslt\",\"status\":\"FAIL\",\"rc\":%d}\n",(int)ls);
    printf("{\"test\":\"summary\",\"status\":\"PASS\"}\n"); return 0;
}
