#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));
__global__ void gemm(const int8_t* A, const int8_t* B, float* C, int M, int N, int K) {
    const int tile_m = blockIdx.y * 16, tile_n = blockIdx.x * 16;
    const int lane = threadIdx.x;
    const int arow = tile_m + (lane & 15);
    const int bcol = tile_n + (lane & 15);
    v8i acc = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        v4i af, bf;
        const int8_t* ap = A + (size_t)arow * K + k0;
        const int8_t* bp = B + (size_t)bcol * K + k0;
        *(int4*)&af = *(const int4*)ap;
        *(int4*)&bf = *(const int4*)bp;
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, acc, false);
    }
    for (int e = 0; e < 8; ++e) {
        int m = tile_m + 2 * e + (lane >> 4);
        int n = tile_n + (lane & 15);
        if (m < M && n < N) C[(size_t)m * N + n] = (float)acc[e];
    }
}
int main() {
    const int M = 256, N = 256, K = 1024;
    std::vector<int8_t> hA((size_t)M*K), hB((size_t)N*K);
    unsigned s = 7;
    for (auto& v : hA) { s = s*1103515245+12345; v = (int8_t)((s>>16)%15-7); }
    for (auto& v : hB) { s = s*1103515245+12345; v = (int8_t)((s>>16)%15-7); }
    int8_t *dA,*dB; float* dC;
    hipMalloc(&dA,hA.size()); hipMalloc(&dB,hB.size()); hipMalloc(&dC,(size_t)M*N*4);
    hipMemcpy(dA,hA.data(),hA.size(),hipMemcpyHostToDevice);
    hipMemcpy(dB,hB.data(),hB.size(),hipMemcpyHostToDevice);
    dim3 grid(N/16, M/16);
    gemm<<<grid,32>>>(dA,dB,dC,M,N,K);
    std::vector<float> hC((size_t)M*N);
    hipMemcpy(hC.data(),dC,hC.size()*4,hipMemcpyDeviceToHost);
    long bad=0; double mx=0;
    for (int i=0;i<M;++i) for (int j=0;j<N;++j) {
        int ref=0; for(int k=0;k<K;++k) ref += hA[(size_t)i*K+k]*hB[(size_t)j*K+k];
        if (hC[(size_t)i*N+j]!=(float)ref){bad++; mx=std::max(mx,(double)std::abs(hC[(size_t)i*N+j]-ref));}
    }
    printf("K-loop probe: bad=%ld/%d max_abs=%.0f %s\n",bad,M*N,mx,bad?"FAIL":"PASS");
    return 0;
}
