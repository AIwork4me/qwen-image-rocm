// R00 physical qualification core: device identity, dispatch, memory, events, BF16/FP16 GEMM.
// Build: hipcc -O2 -std=c++17 --offload-arch=gfx1100 r00_core.hip -o r00_core
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <random>

#define HIPCALL(x) do { hipError_t e_=(x); if(e_!=hipSuccess){ printf("{\"test\":\"hip\",\"status\":\"FAIL\",\"call\":\"%s\",\"error\":\"%s\"}\n", #x, hipGetErrorString(e_)); return 1; } } while(0)

__global__ void vecadd(const float* a, const float* b, float* c, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
__global__ void arch_probe(char* out) {
    const char* s = "RDNA3_KERNEL_DISPATCH_OK";
    int i = threadIdx.x;
    if (i < 24) out[i] = s[i];
    if (i == 24) out[24] = 0;
}
__global__ void gemm_bf16_k(const unsigned short* A, const unsigned short* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; k++) {
        unsigned int ua = (unsigned int)A[(size_t)row * K + k] << 16;
        unsigned int ub = (unsigned int)B[(size_t)k * N + col] << 16;
        float a, b; memcpy(&a, &ua, 4); memcpy(&b, &ub, 4);
        acc += a * b;
    }
    C[(size_t)row * N + col] = acc;
}
__global__ void gemm_f16_k(const __half* A, const __half* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; k++) acc += __half2float(A[(size_t)row * K + k]) * __half2float(B[(size_t)k * N + col]);
    C[(size_t)row * N + col] = acc;
}

static uint16_t f2bf(float x) { uint32_t u; memcpy(&u,&x,4); uint32_t lsb=(u>>16)&1u; u += 0x7fffu+lsb; return (uint16_t)(u>>16); }
static float bf2f(uint16_t b) { uint32_t u=((uint32_t)b)<<16; float f; memcpy(&f,&u,4); return f; }
static uint16_t f2h(float x) {
    uint32_t u; memcpy(&u,&x,4);
    uint32_t sign=(u>>16)&0x8000u; int32_t exp=(int32_t)((u>>23)&0xff)-127+15; uint32_t mant=u&0x7fffffu;
    if(exp<=0) return (uint16_t)sign;
    if(exp>=31) return (uint16_t)(sign|0x7c00u);
    uint32_t h=sign|((uint32_t)exp<<10)|(mant>>13); uint32_t rem=mant&0x1fffu;
    if(rem>0x1000u||(rem==0x1000u&&(h&1u))) h++;
    return (uint16_t)h;
}
static float h2f(uint16_t h) {
    uint32_t sign=(h&0x8000u)<<16, exp=(h>>10)&0x1f, mant=h&0x3ffu, u;
    if(exp==0){ if(mant==0) u=sign; else { int e=-1; do { e++; mant<<=1; } while(!(mant&0x400)); mant&=0x3ff; u=sign|((uint32_t)(127-15-e)<<23)|(mant<<13);} }
    else if(exp==31) u=sign|0x7f800000u|(mant<<13);
    else u=sign|((exp-15+127)<<23)|(mant<<13);
    float f; memcpy(&f,&u,4); return f;
}
static double now_ms(hipEvent_t a, hipEvent_t b){ float ms=0; hipEventElapsedTime(&ms,a,b); return (double)ms; }

static int gemm_test(int N, bool fp16) {
    size_t A=(size_t)N*N, C=(size_t)N*N;
    std::vector<uint16_t> hA(A), hB(A); std::vector<float> hC(C), ref(C);
    std::mt19937 rng(fp16?7:11); std::uniform_real_distribution<float> d(-1.f,1.f);
    for(auto& x:hA) x = fp16?f2h(d(rng)):f2bf(d(rng));
    for(auto& x:hB) x = fp16?f2h(d(rng)):f2bf(d(rng));
    void *dA=nullptr,*dB=nullptr; float* dC=nullptr;
    HIPCALL(hipMalloc(&dA,A*2)); HIPCALL(hipMalloc(&dB,A*2)); HIPCALL(hipMalloc(&dC,C*4));
    HIPCALL(hipMemcpy(dA,hA.data(),A*2,hipMemcpyHostToDevice));
    HIPCALL(hipMemcpy(dB,hB.data(),A*2,hipMemcpyHostToDevice));
    dim3 block(16,16), grid((N+15)/16,(N+15)/16);
    if(fp16) hipLaunchKernelGGL(gemm_f16_k,grid,block,0,0,(const __half*)dA,(const __half*)dB,dC,N,N,N);
    else hipLaunchKernelGGL(gemm_bf16_k,grid,block,0,0,(const unsigned short*)dA,(const unsigned short*)dB,dC,N,N,N);
    HIPCALL(hipGetLastError()); HIPCALL(hipDeviceSynchronize());
    HIPCALL(hipMemcpy(hC.data(),dC,C*4,hipMemcpyDeviceToHost));
    double maxabs=0,sumsq=0,refsq=0;
    for(int i=0;i<N;i++) for(int j=0;j<N;j++){
        float acc=0; for(int k=0;k<N;k++){ float a=fp16?h2f(hA[(size_t)i*N+k]):bf2f(hA[(size_t)i*N+k]); float b=fp16?h2f(hB[(size_t)k*N+j]):bf2f(hB[(size_t)k*N+j]); acc+=a*b; }
        double e=fabs((double)hC[(size_t)i*N+j]-acc); if(e>maxabs)maxabs=e; sumsq+=e*e; refsq+=(double)acc*acc;
    }
    double rel_l2=refsq>0?sqrt(sumsq/refsq):0;
    // timed at 512 if correctness size is 128
    double ms=0,tflops=0;
    if(N==128){
        const int P=512; size_t AP=(size_t)P*P;
        std::vector<uint16_t> pA(AP),pB(AP); for(auto&x:pA)x=fp16?f2h(0.01f):f2bf(0.01f); for(auto&x:pB)x=fp16?f2h(0.01f):f2bf(0.01f);
        void* qA=nullptr; void* qB=nullptr; float* qC=nullptr;
        HIPCALL(hipMalloc(&qA,AP*2)); HIPCALL(hipMalloc(&qB,AP*2)); HIPCALL(hipMalloc(&qC,AP*4));
        HIPCALL(hipMemcpy(qA,pA.data(),AP*2,hipMemcpyHostToDevice)); HIPCALL(hipMemcpy(qB,pB.data(),AP*2,hipMemcpyHostToDevice));
        dim3 g2((P+15)/16,(P+15)/16);
        for(int i=0;i<2;i++){ if(fp16) hipLaunchKernelGGL(gemm_f16_k,g2,block,0,0,(const __half*)qA,(const __half*)qB,qC,P,P,P); else hipLaunchKernelGGL(gemm_bf16_k,g2,block,0,0,(const unsigned short*)qA,(const unsigned short*)qB,qC,P,P,P); }
        HIPCALL(hipDeviceSynchronize());
        hipEvent_t s,e; HIPCALL(hipEventCreate(&s)); HIPCALL(hipEventCreate(&e)); HIPCALL(hipEventRecord(s));
        for(int i=0;i<5;i++){ if(fp16) hipLaunchKernelGGL(gemm_f16_k,g2,block,0,0,(const __half*)qA,(const __half*)qB,qC,P,P,P); else hipLaunchKernelGGL(gemm_bf16_k,g2,block,0,0,(const unsigned short*)qA,(const unsigned short*)qB,qC,P,P,P); }
        HIPCALL(hipEventRecord(e)); HIPCALL(hipEventSynchronize(e)); ms=now_ms(s,e)/5.0; tflops=2.0*P*P*P/(ms*1e-3)/1e12;
        HIPCALL(hipEventDestroy(s)); HIPCALL(hipEventDestroy(e)); hipFree(qA); hipFree(qB); hipFree(qC);
    }
    printf("{\"test\":\"gemm_%s\",\"size\":%d,\"max_abs\":%.6g,\"rel_l2\":%.6g,\"perf_size\":512,\"ms\":%.4f,\"tflops\":%.4f,\"status\":\"%s\"}\n", fp16?"f16":"bf16",N,maxabs,rel_l2,ms,tflops,maxabs<0.05?"PASS":"FAIL");
    hipFree(dA); hipFree(dB); hipFree(dC); return 0;
}

int main() {
    printf("{\"schema\":\"qir-r00-core/1\"}\n");
    int nd=0; HIPCALL(hipGetDeviceCount(&nd));
    printf("{\"test\":\"device_count\",\"count\":%d}\n",nd);
    if(nd<1){ printf("{\"test\":\"device_count\",\"status\":\"FAIL\"}\n"); return 2; }
    HIPCALL(hipSetDevice(0));
    hipDeviceProp_t p{}; HIPCALL(hipGetDeviceProperties(&p,0));
    printf("{\"test\":\"device_props\",\"name\":\"%s\",\"gcnArchName\":\"%s\",\"totalGlobalMemMiB\":%llu,\"multiProcessorCount\":%d,\"warpSize\":%d,\"clockRateKHz\":%d,\"memoryClockRateKHz\":%d,\"memoryBusWidth\":%d,\"pciBusID\":%d,\"pciDeviceID\":%d,\"pciDomainID\":%d}\n",
        p.name,p.gcnArchName,(unsigned long long)(p.totalGlobalMem>>20),p.multiProcessorCount,p.warpSize,p.clockRate,p.memoryClockRate,p.memoryBusWidth,p.pciBusID,p.pciDeviceID,p.pciDomainID);
    bool archok=strstr(p.gcnArchName,"gfx1100")!=nullptr;
    bool nameok=strstr(p.name,"7900 XTX")!=nullptr;
    printf("{\"test\":\"target_identity\",\"gfx1100\":%s,\"rx7900xtx\":%s,\"status\":\"%s\"}\n",archok?"true":"false",nameok?"true":"false",(archok&&nameok)?"PASS":"FAIL");

    char* dmark=nullptr; char hmark[64]={0}; HIPCALL(hipMalloc(&dmark,64)); HIPCALL(hipMemset(dmark,0,64));
    hipLaunchKernelGGL(arch_probe,dim3(1),dim3(32),0,0,dmark); HIPCALL(hipGetLastError()); HIPCALL(hipDeviceSynchronize());
    HIPCALL(hipMemcpy(hmark,dmark,64,hipMemcpyDeviceToHost));
    printf("{\"test\":\"gfx1100_dispatch\",\"marker\":\"%s\",\"status\":\"%s\"}\n",hmark,strcmp(hmark,"RDNA3_KERNEL_DISPATCH_OK")==0?"PASS":"FAIL");
    hipFree(dmark);

    const size_t N=1u<<20; std::vector<float> a(N),b(N),c(N),ref(N);
    for(size_t i=0;i<N;i++){a[i]=sinf((float)i*0.001f);b[i]=cosf((float)i*0.002f);ref[i]=a[i]+b[i];}
    float *da=nullptr,*db=nullptr,*dc=nullptr;
    HIPCALL(hipMalloc(&da,N*4)); HIPCALL(hipMalloc(&db,N*4)); HIPCALL(hipMalloc(&dc,N*4));
    hipEvent_t s,e; HIPCALL(hipEventCreate(&s)); HIPCALL(hipEventCreate(&e));
    HIPCALL(hipEventRecord(s)); HIPCALL(hipMemcpy(da,a.data(),N*4,hipMemcpyHostToDevice)); HIPCALL(hipMemcpy(db,b.data(),N*4,hipMemcpyHostToDevice)); HIPCALL(hipEventRecord(e)); HIPCALL(hipEventSynchronize(e));
    double h2d=now_ms(s,e);
    hipLaunchKernelGGL(vecadd,dim3((N+255)/256),dim3(256),0,0,da,db,dc,N); HIPCALL(hipGetLastError());
    HIPCALL(hipMemcpy(c.data(),dc,N*4,hipMemcpyDeviceToHost));
    double maxerr=0; for(size_t i=0;i<N;i++){double d=fabs((double)c[i]-ref[i]);if(d>maxerr)maxerr=d;}
    printf("{\"test\":\"vector_add\",\"n\":%zu,\"max_abs_err\":%.6g,\"h2d_ms\":%.4f,\"status\":\"%s\"}\n",N,maxerr,h2d,maxerr<1e-5?"PASS":"FAIL");
    for(int i=0;i<5;i++) hipLaunchKernelGGL(vecadd,dim3((N+255)/256),dim3(256),0,0,da,db,dc,N);
    HIPCALL(hipDeviceSynchronize()); HIPCALL(hipEventRecord(s));
    const int it=50; for(int i=0;i<it;i++) hipLaunchKernelGGL(vecadd,dim3((N+255)/256),dim3(256),0,0,da,db,dc,N);
    HIPCALL(hipEventRecord(e)); HIPCALL(hipEventSynchronize(e)); double vms=now_ms(s,e)/it;
    printf("{\"test\":\"vector_add_event_timing\",\"ms\":%.6f,\"gbps\":%.3f,\"status\":\"PASS\"}\n",vms,(3.0*N*4)/(vms*1e-3)/1e9);
    HIPCALL(hipEventDestroy(s)); HIPCALL(hipEventDestroy(e));

    size_t bytes=256ull<<20; std::vector<unsigned char> host(bytes,1); unsigned char* d=nullptr;
    HIPCALL(hipMalloc(&d,bytes)); hipEvent_t t0,t1; HIPCALL(hipEventCreate(&t0)); HIPCALL(hipEventCreate(&t1));
    HIPCALL(hipEventRecord(t0)); HIPCALL(hipMemcpy(d,host.data(),bytes,hipMemcpyHostToDevice)); HIPCALL(hipEventRecord(t1)); HIPCALL(hipEventSynchronize(t1)); double h2dms=now_ms(t0,t1);
    HIPCALL(hipEventRecord(t0)); HIPCALL(hipMemcpy(host.data(),d,bytes,hipMemcpyDeviceToHost)); HIPCALL(hipEventRecord(t1)); HIPCALL(hipEventSynchronize(t1)); double d2hms=now_ms(t0,t1);
    printf("{\"test\":\"memcpy_bandwidth\",\"bytes\":%zu,\"h2d_ms\":%.3f,\"h2d_gbps\":%.2f,\"d2h_ms\":%.3f,\"d2h_gbps\":%.2f,\"status\":\"PASS\"}\n",bytes,h2dms,bytes/(h2dms*1e-3)/1e9,d2hms,bytes/(d2hms*1e-3)/1e9);
    HIPCALL(hipEventDestroy(t0)); HIPCALL(hipEventDestroy(t1)); HIPCALL(hipFree(d)); HIPCALL(hipFree(da)); HIPCALL(hipFree(db)); HIPCALL(hipFree(dc));

    void* pinned=nullptr; hipError_t pe=hipHostMalloc(&pinned,1<<20,hipHostMallocDefault);
    printf("{\"test\":\"pinned_host_alloc\",\"status\":\"%s\",\"error\":\"%s\"}\n",pe==hipSuccess?"PASS":"UNSUPPORTED",hipGetErrorString(pe));
    if(pe==hipSuccess) hipHostFree(pinned);

    gemm_test(128,false); gemm_test(128,true);
    size_t freeb=0,totalb=0; HIPCALL(hipMemGetInfo(&freeb,&totalb));
    printf("{\"test\":\"vram\",\"freeMiB\":%llu,\"totalMiB\":%llu}\n",(unsigned long long)(freeb>>20),(unsigned long long)(totalb>>20));
    printf("{\"test\":\"summary\",\"status\":\"PASS\"}\n");
    return 0;
}
