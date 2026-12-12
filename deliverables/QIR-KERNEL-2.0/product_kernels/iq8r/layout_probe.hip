// layout_probe.hip — determine exact v_wmma_i32_16x16x16_iu8 fragment semantics on gfx1100.
// A[m][k] = m*1000+k (identifies m via magnitude), B[n][k] = n*1000+k.
// C[i][j] = sum_k A[i][k]*B[j][k]. Try all 4 combos of operand order x write mapping.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v4i __attribute__((ext_vector_type(4)));

__global__ void probe(const int8_t* A, const int8_t* B, int* C, int variant) {
    const int lane = threadIdx.x;
    const int arow = lane & 15, bcol = lane & 15;
    v4i af, bf;
    const int8_t* ap = A + (size_t)arow * 16;
    const int8_t* bp = B + (size_t)bcol * 16;
    *(int4*)&af = *(const int4*)ap;
    *(int4*)&bf = *(const int4*)bp;
    v8i acc;
    memset(&acc, 0, sizeof(acc));
    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, variant & 1 ? bf : af,
                                                     true, variant & 1 ? af : bf, acc, false);
    for (int e = 0; e < 8; ++e) {
        // mapping 0: row=2e+half, col=lane&15 ; mapping 1: row=lane&15, col=2e+half
        int m0 = 2 * e + (lane >> 4), n0 = lane & 15;
        int m = (variant & 2) ? n0 : m0, n = (variant & 2) ? m0 : n0;
        if (threadIdx.x < 32) C[m * 16 + n] = acc[e];
    }
}

int main() {
    int8_t hA[256], hB[256];
    unsigned seed = 12345;
    auto rnd = [&]() { seed = seed * 1103515245 + 12345; return (int8_t)((seed >> 16) % 21 - 10); };
    for (int i = 0; i < 256; ++i) { hA[i] = rnd(); hB[i] = rnd(); }
    int ref[256];
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j) {
            int s = 0;
            for (int k = 0; k < 16; ++k) s += hA[i*16+k] * hB[j*16+k];
            ref[i*16+j] = s;
        }
    int8_t *dA, *dB; int* dC;
    hipMalloc(&dA, 256); hipMalloc(&dB, 256); hipMalloc(&dC, 1024);
    hipMemcpy(dA, hA, 256, hipMemcpyHostToDevice);
    hipMemcpy(dB, hB, 256, hipMemcpyHostToDevice);
    for (int variant = 0; variant < 4; ++variant) {
        hipMemset(dC, -999999, 1024);
        probe<<<1, 32>>>(dA, dB, dC, variant);
        int hC[256];
        hipMemcpy(hC, dC, 1024, hipMemcpyDeviceToHost);
        int bad = 0;
        for (int i = 0; i < 256; ++i) if (hC[i] != ref[i]) bad++;
        printf("variant %d (swap=%d map=%d): %s (bad=%d)", variant, variant&1, (variant>>1)&1, bad==0?"MATCH":"no");
        if (bad) { printf(" C[0][0..3]=%d %d %d %d (want %d %d %d %d)", hC[0],hC[1],hC[2],hC[3],ref[0],ref[1],ref[2],ref[3]); }
        printf("\n");
    }
    return 0;
}
