// QIR-KERNEL-1.1 gfx1100 INT8 WMMA GEMM research kernel.
// Independent re-implementation derived from the design of
// Comfy-Org/comfy-kitchen comfy_kitchen/backends/hip/gemm_wmma.h
// (Apache-2.0). gfx1100-specific research variants:
//   - XOR-swizzled LDS with 128-bit aligned fragment reads
//   - row-major staging with 8-byte pad (upstream baseline)
//   - 128/256-row tiles, warp grids, BKB and L2 grouping sweep
//   - dual-M CTA sharing one staged B tile (Comfy Kitchen PR #338 method)
// Contract: C[M,N] = (A[M,K] int8 @ B[N,K]^T int8) scaled by
// scale_a[row]*scale_b[col], written as BF16. int32 accumulation.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

namespace qir {

constexpr int kWave = 32;
constexpr int kPad = 8;

__device__ __forceinline__ int acc_row(int lane, int e) { return 2 * e + (lane / 16); }

__device__ __forceinline__ v4i lds_load_aligned(const void* p) {
    return *reinterpret_cast<const v4i*>(p);
}
__device__ __forceinline__ v4i lds_load_unaligned(const void* p) {
    v4i r;
    const int* q = reinterpret_cast<const int*>(p);
    r[0] = q[0]; r[1] = q[1]; r[2] = q[2]; r[3] = q[3];
    return r;
}
__device__ __forceinline__ v8i mma_i8(v4i a, v4i b, v8i c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

// SWZ: XOR 16-byte-chunk swizzle, stride == BKB (128-byte aligned rows).
// else: row stride BKB+8, four 32-bit LDS reads per fragment.
template <int ROWS, int BKB, int THREADS, bool SWZ, bool COAL>
struct Stager {
    static constexpr int kCPR = BKB / 16;
    static constexpr int kChunks = ROWS * kCPR;
    static constexpr int kPT = kChunks / THREADS;
    static constexpr int kStride = SWZ ? BKB : BKB + kPad;
    static_assert(BKB % 16 == 0, "BKB%16");
    static_assert(kChunks % THREADS == 0, "chunks/threads");
    static_assert(!SWZ || (kCPR & (kCPR - 1)) == 0, "power-of-two chunks");

    uint4 regs[kPT];

    __device__ __forceinline__ void load(const uint8_t* __restrict__ src, int row0,
                                         int rows_total, int kbyte0, int kbytes,
                                         int tid = (int)threadIdx.x) {
        #pragma unroll
        for (int i = 0; i < kPT; ++i) {
            const int c = COAL ? tid + i * THREADS : tid * kPT + i;
            const int grow = row0 + c / kCPR;
            const int gk = kbyte0 + (c % kCPR) * 16;
            regs[i] = (grow < rows_total && gk < kbytes)
                          ? *reinterpret_cast<const uint4*>(src + (int64_t)grow * kbytes + gk)
                          : make_uint4(0, 0, 0, 0);
        }
    }
    __device__ __forceinline__ void store(uint8_t* __restrict__ lds,
                                          int tid = (int)threadIdx.x) const {
        #pragma unroll
        for (int i = 0; i < kPT; ++i) {
            const int c = COAL ? tid + i * THREADS : tid * kPT + i;
            const int row = c / kCPR;
            const int chunk = c % kCPR;
            if constexpr (SWZ) {
                const int sw = chunk ^ (row & (kCPR - 1));
                *reinterpret_cast<uint4*>(lds + row * BKB + sw * 16) = regs[i];
            } else {
                uint8_t* dst = lds + row * kStride + chunk * 16;
                *reinterpret_cast<uint2*>(dst) = make_uint2(regs[i].x, regs[i].y);
                *reinterpret_cast<uint2*>(dst + 8) = make_uint2(regs[i].z, regs[i].w);
            }
        }
    }
};

template <int BKB, bool SWZ>
__device__ __forceinline__ v4i frag(const void* lds, int row, int kbyte) {
    constexpr int stride = SWZ ? BKB : BKB + kPad;
    if constexpr (SWZ) {
        constexpr int cpr = BKB / 16;
        const int off = kbyte ^ ((row & (cpr - 1)) << 4);
        return lds_load_aligned(static_cast<const char*>(lds) + row * stride + off);
    } else {
        return lds_load_unaligned(static_cast<const char*>(lds) + row * stride + kbyte);
    }
}

struct Epi {
    const float* sa; const float* sb;
    __device__ __forceinline__ float operator()(int row, int col, int acc) const {
        float v = static_cast<float>(acc);
        v = v * sa[row];
        v = v * sb[col];
        return v;
    }
};

// BM = WM*TM*16, BN = WN*TN*16, BK = BKB bytes.
// MUT is a deliberate defect selector for autotuner mutation tests. 0 is the
// production kernel. 1 omits the weight scale, 2 omits the last K step,
// 3 skips a partial M tile, 4 removes the store/read barrier.
template <int BM, int BN, int BKB, int WM, int WN, int TM, int TN,
          bool SWZ, bool COAL, int GROUP_M, int MUT = 0>
__global__ __launch_bounds__(WM* WN* kWave) void gemm_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, __bf16* __restrict__ C,
    int M, int N, int kbytes, int ldc, Epi epi) {
    constexpr int kThreads = WM * WN * kWave;
    constexpr int kStride = SWZ ? BKB : BKB + kPad;
    constexpr int kSteps = BKB / 16;
    static_assert(BM == WM * TM * 16, "BM warp grid");
    static_assert(BN == WN * TN * 16, "BN warp grid");

    __shared__ __align__(16) uint8_t As[BM * kStride];
    __shared__ __align__(16) uint8_t Bs[BN * kStride];

    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int warp = tid / kWave;
    const int wm = warp / WN;
    const int wn = warp % WN;

    const int blocks_n = gridDim.x;
    const int blocks_m = gridDim.y;
    const int bid = blockIdx.y * blocks_n + blockIdx.x;
    const int per_group = GROUP_M * blocks_n;
    const int group = bid / per_group;
    const int idx = bid - group * per_group;
    const int group_rows = min(GROUP_M, blocks_m - group * GROUP_M);
    const int bm = group * GROUP_M + idx % group_rows;
    const int bn = idx / group_rows;
    const int m0 = bm * BM, n0 = bn * BN;
    if constexpr (MUT == 3) { if (m0 + BM > M) return; }

    v8i acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = v8i{0,0,0,0,0,0,0,0};

    const int row = lane % 16;
    Stager<BM, BKB, kThreads, SWZ, COAL> sa;
    Stager<BN, BKB, kThreads, SWZ, COAL> sb;
    sa.load(A, m0, M, 0, kbytes);
    sb.load(B, n0, N, 0, kbytes);
    sa.store(As);
    sb.store(Bs);
    __syncthreads();

    const int kend = (MUT == 2) ? (kbytes >= BKB ? kbytes - BKB : 0) : kbytes;
    for (int kb = 0; kb < kend; kb += BKB) {
        const int next = kb + BKB;
        const bool has_next = next < kend;
        if (has_next) {
            sa.load(A, m0, M, next, kbytes);
            sb.load(B, n0, N, next, kbytes);
        }
        v4i af[2][TM], bf[2][TN];
        #pragma unroll
        for (int i = 0; i < TM; ++i) af[0][i] = frag<BKB,SWZ>(As, wm*(TM*16)+i*16+row, 0);
        #pragma unroll
        for (int j = 0; j < TN; ++j) bf[0][j] = frag<BKB,SWZ>(Bs, wn*(TN*16)+j*16+row, 0);
        #pragma unroll
        for (int kk = 0; kk < kSteps; ++kk) {
            const int cur = kk & 1, nxt = cur ^ 1;
            if (kk + 1 < kSteps) {
                const int kb2 = (kk + 1) * 16;
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    af[nxt][i] = frag<BKB,SWZ>(As, wm*(TM*16)+i*16+row, kb2);
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    bf[nxt][j] = frag<BKB,SWZ>(Bs, wn*(TN*16)+j*16+row, kb2);
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = mma_i8(af[cur][i], bf[cur][j], acc[i][j]);
        }
        if (has_next) {
            __syncthreads();
            sa.store(As);
            sb.store(Bs);
            if constexpr (MUT != 4) __syncthreads();
        }
    }

    const int col_lane = lane % 16;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = m0 + wm*(TM*16) + i*16 + acc_row(lane, e);
            if (r >= M) continue;
            __bf16* crow = C + (int64_t)r * ldc;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + wn*(TN*16) + j*16 + col_lane;
                if (col >= N) continue;
                float v;
                if constexpr (MUT == 1) {
                    v = static_cast<float>(acc[i][j][e]) * epi.sa[r];
                } else {
                    v = epi(r, col, acc[i][j][e]);
                }
                crow[col] = __float2bfloat16(v);
            }
        }
    }
}

// Dual-M: two adjacent 128-row tiles share one staged B tile in a 512-thread
// CTA. Each half is an 8-wave 4x2 warp grid (TM=2, TN=4).
template <bool SWZ, int GROUP_M>
__global__ __launch_bounds__(512) void gemm_dual_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, __bf16* __restrict__ C,
    int M, int N, int kbytes, int ldc, Epi epi) {
    constexpr int BM = 128, BN = 128, BKB = 128, TM = 2, TN = 4;
    constexpr int kStride = SWZ ? BKB : BKB + kPad;
    constexpr int kSteps = BKB / 16;

    __shared__ __align__(16) uint8_t As[2][BM * kStride];
    __shared__ __align__(16) uint8_t Bs[BN * kStride];

    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int warp = tid / kWave;
    const int half = warp / 8;
    const int wl = warp % 8;
    const int wm = wl / 2;
    const int wn = wl % 2;

    const int blocks_n = gridDim.x;
    const int blocks_m = gridDim.y;
    const int bid = blockIdx.y * blocks_n + blockIdx.x;
    const int per_group = GROUP_M * blocks_n;
    const int group = bid / per_group;
    const int idx = bid - group * per_group;
    const int group_rows = min(GROUP_M, blocks_m - group * GROUP_M);
    const int bm = group * GROUP_M + idx % group_rows;
    const int bn = idx / group_rows;
    const int m_pair = bm * 2 * BM;
    const int m0 = m_pair + half * BM;
    const int n0 = bn * BN;

    v8i acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = v8i{0,0,0,0,0,0,0,0};

    const int row = lane % 16;
    const int ltid = tid & 255;
    Stager<BM, BKB, 256, SWZ, false> sa;
    Stager<BN, BKB, 256, SWZ, false> sb;
    sa.load(A, m0, M, 0, kbytes, ltid);
    sb.load(B, n0, N, 0, kbytes, ltid);
    sa.store(As[half], ltid);
    if (half == 0) sb.store(Bs, ltid);
    __syncthreads();

    for (int kb = 0; kb < kbytes; kb += BKB) {
        const int next = kb + BKB;
        const bool has_next = next < kbytes;
        if (has_next) {
            sa.load(A, m0, M, next, kbytes, ltid);
            sb.load(B, n0, N, next, kbytes, ltid);
        }
        v4i af[2][TM], bf[2][TN];
        #pragma unroll
        for (int i = 0; i < TM; ++i) af[0][i] = frag<BKB,SWZ>(As[half], wm*(TM*16)+i*16+row, 0);
        #pragma unroll
        for (int j = 0; j < TN; ++j) bf[0][j] = frag<BKB,SWZ>(Bs, wn*(TN*16)+j*16+row, 0);
        #pragma unroll
        for (int kk = 0; kk < kSteps; ++kk) {
            const int cur = kk & 1, nxt = cur ^ 1;
            if (kk + 1 < kSteps) {
                const int kb2 = (kk + 1) * 16;
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    af[nxt][i] = frag<BKB,SWZ>(As[half], wm*(TM*16)+i*16+row, kb2);
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    bf[nxt][j] = frag<BKB,SWZ>(Bs, wn*(TN*16)+j*16+row, kb2);
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = mma_i8(af[cur][i], bf[cur][j], acc[i][j]);
        }
        if (has_next) {
            __syncthreads();
            sa.store(As[half], ltid);
            if (half == 0) sb.store(Bs, ltid);
            __syncthreads();
        }
    }

    const int col_lane = lane % 16;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = m0 + wm*(TM*16) + i*16 + acc_row(lane, e);
            if (r >= M) continue;
            __bf16* crow = C + (int64_t)r * ldc;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + wn*(TN*16) + j*16 + col_lane;
                if (col >= N) continue;
                crow[col] = __float2bfloat16(epi(r, col, acc[i][j][e]));
            }
        }
    }
}

// Double-buffered LDS: one barrier per K tile instead of two. Both 128x128
// tiles live in LDS (64 KiB total), so one CTA per CU remains.
template <int BM, int BN, int BKB, int WM, int WN, int TM, int TN, int GROUP_M>
__global__ __launch_bounds__(WM* WN* kWave) void gemm_db_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, __bf16* __restrict__ C,
    int M, int N, int kbytes, int ldc, Epi epi) {
    constexpr int kThreads = WM * WN * kWave;
    constexpr int kStride = BKB;
    constexpr int kSteps = BKB / 16;
    static_assert(BM == WM * TM * 16 && BN == WN * TN * 16, "warp grid");
    __shared__ __align__(16) uint8_t As[2][BM * kStride];
    __shared__ __align__(16) uint8_t Bs[2][BN * kStride];

    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int warp = tid / kWave;
    const int wm = warp / WN, wn = warp % WN;
    const int blocks_n = gridDim.x, blocks_m = gridDim.y;
    const int bid = blockIdx.y * blocks_n + blockIdx.x;
    const int per_group = GROUP_M * blocks_n;
    const int group = bid / per_group;
    const int idx = bid - group * per_group;
    const int group_rows = min(GROUP_M, blocks_m - group * GROUP_M);
    const int bm = group * GROUP_M + idx % group_rows;
    const int bn = idx / group_rows;
    const int m0 = bm * BM, n0 = bn * BN;
    const int row = lane % 16;

    v8i acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = v8i{0,0,0,0,0,0,0,0};

    Stager<BM, BKB, kThreads, true, false> sa;
    Stager<BN, BKB, kThreads, true, false> sb;
    sa.load(A, m0, M, 0, kbytes);
    sb.load(B, n0, N, 0, kbytes);
    sa.store(As[0]);
    sb.store(Bs[0]);
    __syncthreads();

    int buf = 0;
    for (int kb = 0; kb < kbytes; kb += BKB) {
        const int next = kb + BKB;
        const bool has_next = next < kbytes;
        if (has_next) {
            sa.load(A, m0, M, next, kbytes);
            sb.load(B, n0, N, next, kbytes);
        }
        v4i af[2][TM], bf[2][TN];
        #pragma unroll
        for (int i = 0; i < TM; ++i) af[0][i] = frag<BKB,true>(As[buf], wm*(TM*16)+i*16+row, 0);
        #pragma unroll
        for (int j = 0; j < TN; ++j) bf[0][j] = frag<BKB,true>(Bs[buf], wn*(TN*16)+j*16+row, 0);
        #pragma unroll
        for (int kk = 0; kk < kSteps; ++kk) {
            const int cur = kk & 1, nxt = cur ^ 1;
            if (kk + 1 < kSteps) {
                const int kb2 = (kk + 1) * 16;
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    af[nxt][i] = frag<BKB,true>(As[buf], wm*(TM*16)+i*16+row, kb2);
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    bf[nxt][j] = frag<BKB,true>(Bs[buf], wn*(TN*16)+j*16+row, kb2);
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = mma_i8(af[cur][i], bf[cur][j], acc[i][j]);
        }
        if (has_next) {
            const int nb = buf ^ 1;
            sa.store(As[nb]);
            sb.store(Bs[nb]);
            __syncthreads();
            buf = nb;
        }
    }

    const int col_lane = lane % 16;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = m0 + wm*(TM*16) + i*16 + acc_row(lane, e);
            if (r >= M) continue;
            __bf16* crow = C + (int64_t)r * ldc;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + wn*(TN*16) + j*16 + col_lane;
                if (col >= N) continue;
                crow[col] = __float2bfloat16(epi(r, col, acc[i][j][e]));
            }
        }
    }
}

struct CfgMeta { int id; const char* name; int bm,bn,bk,threads,group; bool swz,coal,dual; };

static const CfgMeta kCfgs[] = {
{0,"128x128x128_w8_pad_g4",128,128,128,256,4,false,false,false},
{1,"128x128x128_w8_xor_g4",128,128,128,256,4,true,false,false},
{2,"128x128x128_w8_xor_g8",128,128,128,256,8,true,false,false},
{3,"128x128x128_w8_xor_g16",128,128,128,256,16,true,false,false},
{4,"128x128x128_w8_pad_coal_g4",128,128,128,256,4,false,true,false},
{5,"128x128x128_w8_xor_coal_g4",128,128,128,256,4,true,true,false},
{6,"128x128x64_w8_pad_g4",128,128,64,256,4,false,false,false},
{7,"128x128x64_w8_xor_g4",128,128,64,256,4,true,false,false},
{8,"128x128x256_w8_xor_g4",128,128,256,256,4,true,false,false},
{9,"256x128x128_w16_xor_g4",256,128,128,512,4,true,false,false},
{10,"256x128x128_w16_pad_g4",256,128,128,512,4,false,false,false},
{11,"256x128x128_w8_xor_g16",256,128,128,256,16,true,false,false},
{12,"256x128x128_w8_pad_g4",256,128,128,256,4,false,false,false},
{13,"64x128x128_w8_xor_g8",64,128,128,256,8,true,false,false},
{14,"128x256x128_w16_xor_g8",128,256,128,512,8,true,false,false},
{15,"128x128x512_w8_xor_g4",128,128,512,256,4,true,false,false},
{16,"128x256x128_w16_4x4_xor_g8",128,256,128,512,8,true,false,false},
{17,"dual_m_256x128x128_w16_xor_g4",256,128,128,512,4,true,false,true},
{18,"dual_m_256x128x128_w16_pad_g4",256,128,128,512,4,false,false,true},
{19,"dual_m_256x128x128_w16_xor_g16",256,128,128,512,16,true,false,true},
{20,"128x128x128_w8_4x4_xor_g8",128,128,128,256,8,true,false,false},
{21,"128x128x128_w8_4x4_pad_g8",128,128,128,256,8,false,false,false},
{22,"128x128x128_w4_4x4_xor_g4",128,128,128,128,4,true,false,false},
{23,"128x128x128_w4_4x4_xor_g8",128,128,128,128,8,true,false,false},
{24,"256x128x128_w8_4x4_xor_g8",256,128,128,256,8,true,false,false},
{25,"128x256x128_w8_2x4x4_xor_g8",128,256,128,256,8,true,false,false},
{26,"128x128x64_w4_4x4_xor_g8",128,128,64,128,8,true,false,false},
{27,"128x128x128_w8_4x2tm4tn2_xor_g8",128,128,128,256,8,true,false,false},
{28,"128x128x128_w16_4x4tm2tn2_xor_g8",128,128,128,512,8,true,false,false},
{29,"256x256x128_w16_4x4_xor_g8",256,256,128,512,8,true,false,false},
{30,"db_128x128x128_w8_xor_g8",128,128,128,256,8,true,false,false},
{31,"db_128x128x128_w8_xor_g16",128,128,128,256,16,true,false,false},
{40,"mut_wrong_scale",128,128,128,256,16,true,false,false},
{41,"mut_missing_kstep",128,128,128,256,16,true,false,false},
{42,"mut_skip_partial_tile",128,128,128,256,16,true,false,false},
{43,"mut_missing_barrier",128,128,128,256,16,true,false,false},
};

extern "C" int qir_num_cfgs(void) { return (int)(sizeof(kCfgs)/sizeof(kCfgs[0])); }
extern "C" const char* qir_cfg_name(int id) {
    for (auto& c : kCfgs) if (c.id == id) return c.name;
    return "unknown";
}
extern "C" int qir_cfg_info(int id, int* vals) {
    for (auto& c : kCfgs) if (c.id == id) {
        vals[0]=c.bm; vals[1]=c.bn; vals[3]=c.threads; vals[4]=c.group;
        vals[5]=c.swz?1:0; vals[6]=c.coal?1:0; vals[7]=c.dual?1:0; return 0;
    }
    return -1;
}

extern "C" int qir_gemm(const int8_t* A, const int8_t* B, __bf16* C,
                        const float* sa, const float* sb,
                        int M, int N, int K, int ldc, int cfg, hipStream_t stream) {
    Epi epi{sa, sb};
    const uint8_t* Au = reinterpret_cast<const uint8_t*>(A);
    const uint8_t* Bu = reinterpret_cast<const uint8_t*>(B);
    switch (cfg) {
        case 0: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,4,2,2,4,false,false,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 1: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,4,2,2,4,true,false,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 2: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,4,2,2,4,true,false,8><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 3: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,4,2,2,4,true,false,16><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 4: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,4,2,2,4,false,true,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 5: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,4,2,2,4,true,true,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 6: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,64,4,2,2,4,false,false,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 7: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,64,4,2,2,4,true,false,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 8: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,256,4,2,2,4,true,false,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 9: { dim3 grid((N + 128 - 1) / 128, (M + 256 - 1) / 256); gemm_kernel<256,128,128,4,4,4,2,true,false,4><<<grid, 512, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 10: { dim3 grid((N + 128 - 1) / 128, (M + 256 - 1) / 256); gemm_kernel<256,128,128,4,4,4,2,false,false,4><<<grid, 512, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 11: { dim3 grid((N + 128 - 1) / 128, (M + 256 - 1) / 256); gemm_kernel<256,128,128,2,4,8,2,true,false,16><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 12: { dim3 grid((N + 128 - 1) / 128, (M + 256 - 1) / 256); gemm_kernel<256,128,128,2,4,8,2,false,false,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 13: { dim3 grid((N + 128 - 1) / 128, (M + 64 - 1) / 64); gemm_kernel<64,128,128,2,4,2,2,true,false,8><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 14: { dim3 grid((N + 256 - 1) / 256, (M + 128 - 1) / 128); gemm_kernel<128,256,128,2,8,4,2,true,false,8><<<grid, 512, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 15: { dim3 grid((N + 64 - 1) / 64, (M + 128 - 1) / 128); gemm_kernel<128,64,256,4,2,2,2,true,false,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 16: { dim3 grid((N + 256 - 1) / 256, (M + 128 - 1) / 128); gemm_kernel<128,256,128,4,4,2,4,true,false,8><<<grid, 512, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 17: { dim3 grid((N + 128 - 1) / 128, (M + 256 - 1) / 256); gemm_dual_kernel<true,4><<<grid, 512, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 18: { dim3 grid((N + 128 - 1) / 128, (M + 256 - 1) / 256); gemm_dual_kernel<false,4><<<grid, 512, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 19: { dim3 grid((N + 128 - 1) / 128, (M + 256 - 1) / 256); gemm_dual_kernel<true,16><<<grid, 512, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 20: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,2,4,4,2,true,false,8><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 21: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,2,4,4,2,false,false,8><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 22: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,2,2,4,4,true,false,4><<<grid, 128, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 23: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,2,2,4,4,true,false,8><<<grid, 128, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 24: { dim3 grid((N + 128 - 1) / 128, (M + 256 - 1) / 256); gemm_kernel<256,128,128,4,2,4,4,true,false,8><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 25: { dim3 grid((N + 256 - 1) / 256, (M + 128 - 1) / 128); gemm_kernel<128,256,128,2,4,4,4,true,false,8><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 26: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,64,2,2,4,4,true,false,8><<<grid, 128, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 27: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,2,4,4,2,true,false,8><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 28: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_kernel<128,128,128,4,4,2,2,true,false,8><<<grid, 512, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 29: { dim3 grid((N + 256 - 1) / 256, (M + 256 - 1) / 256); gemm_kernel<256,256,128,4,4,4,4,true,false,8><<<grid, 512, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 30: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_db_kernel<128,128,128,4,2,2,4,8><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 31: { dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128); gemm_db_kernel<128,128,128,4,2,2,4,16><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 40: { dim3 grid((N + 127) / 128, (M + 127) / 128); gemm_kernel<128,128,128,4,2,2,4,true,false,16,1><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 41: { dim3 grid((N + 127) / 128, (M + 127) / 128); gemm_kernel<128,128,128,4,2,2,4,true,false,16,2><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 42: { dim3 grid((N + 127) / 128, (M + 127) / 128); gemm_kernel<128,128,128,4,2,2,4,true,false,16,3><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        case 43: { dim3 grid((N + 127) / 128, (M + 127) / 128); gemm_kernel<128,128,128,4,2,2,4,true,false,16,4><<<grid, 256, 0, stream>>>(Au, Bu, C, M, N, K, ldc, epi); return 0; }
        default: return -1;
    }
}

extern "C" int qir_cfg_occupancy(int cfg, int* blocks, int* vgpr, int* lds) {
    switch (cfg) {
        case 0: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,false,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,false,false,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 1: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 2: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,8>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 3: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 4: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,false,true,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,false,true,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 5: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,true,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,true,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 6: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,64,4,2,2,4,false,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,64,4,2,2,4,false,false,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 7: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,64,4,2,2,4,true,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,64,4,2,2,4,true,false,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 8: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,256,4,2,2,4,true,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,256,4,2,2,4,true,false,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 9: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<256,128,128,4,4,4,2,true,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<256,128,128,4,4,4,2,true,false,4>), 512, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 10: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<256,128,128,4,4,4,2,false,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<256,128,128,4,4,4,2,false,false,4>), 512, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 11: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<256,128,128,2,4,8,2,true,false,16>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<256,128,128,2,4,8,2,true,false,16>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 12: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<256,128,128,2,4,8,2,false,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<256,128,128,2,4,8,2,false,false,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 13: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<64,128,128,2,4,2,2,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<64,128,128,2,4,2,2,true,false,8>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 14: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,256,128,2,8,4,2,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,256,128,2,8,4,2,true,false,8>), 512, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 15: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,64,256,4,2,2,2,true,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,64,256,4,2,2,2,true,false,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 16: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,256,128,4,4,2,4,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,256,128,4,4,2,4,true,false,8>), 512, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 17: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_dual_kernel<true,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_dual_kernel<true,4>), 512, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 18: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_dual_kernel<false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_dual_kernel<false,4>), 512, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 19: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_dual_kernel<true,16>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_dual_kernel<true,16>), 512, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 20: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,4,4,2,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,4,4,2,true,false,8>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 21: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,4,4,2,false,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,4,4,2,false,false,8>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 22: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,2,4,4,true,false,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,2,4,4,true,false,4>), 128, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 23: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,2,4,4,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,2,4,4,true,false,8>), 128, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 24: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<256,128,128,4,2,4,4,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<256,128,128,4,2,4,4,true,false,8>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 25: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,256,128,2,4,4,4,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,256,128,2,4,4,4,true,false,8>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 26: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,64,2,2,4,4,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,64,2,2,4,4,true,false,8>), 128, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 27: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,4,4,2,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,2,4,4,2,true,false,8>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 28: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,4,2,2,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,4,2,2,true,false,8>), 512, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 29: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<256,256,128,4,4,4,4,true,false,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<256,256,128,4,4,4,4,true,false,8>), 512, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 30: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_db_kernel<128,128,128,4,2,2,4,8>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_db_kernel<128,128,128,4,2,2,4,8>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 31: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_db_kernel<128,128,128,4,2,2,4,16>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_db_kernel<128,128,128,4,2,2,4,16>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 40: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16,1>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16,1>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 41: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16,2>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16,2>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 42: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16,3>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16,3>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        case 43: { hipFuncAttributes a{}; if (hipFuncGetAttributes(&a, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16,4>)) != hipSuccess) return -1; int b = 0; if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&b, reinterpret_cast<const void*>(gemm_kernel<128,128,128,4,2,2,4,true,false,16,4>), 256, 0) != hipSuccess) b = -1; *blocks=b; *vgpr=a.numRegs; *lds=(int)a.sharedSizeBytes; return 0; }
        default: return -1;
    }
}

extern "C" int qir_device_wgp(void) {
    int dev = 0; hipGetDevice(&dev);
    int n = 0;
    hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev);
    return n;
}

}  // namespace qir

extern "C" int qir_gemm_launch(const void* A, const void* B, void* C,
                               const void* sa, const void* sb,
                               int M, int N, int K, int ldc, int cfg, void* stream) {
    return qir::qir_gemm(static_cast<const int8_t*>(A), static_cast<const int8_t*>(B),
                         static_cast<__bf16*>(C), static_cast<const float*>(sa),
                         static_cast<const float*>(sb), M, N, K, ldc, cfg,
                         reinterpret_cast<hipStream_t>(stream));
}

extern "C" int qir_last_error() { return (int)hipGetLastError(); }
