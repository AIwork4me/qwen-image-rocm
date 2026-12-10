#include <hip/hip_runtime.h>
typedef int v4int __attribute__((ext_vector_type(4)));
typedef int v8int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v8int wmma_i8(const v4int& a, const v4int& b, const v8int& c)
{ return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, 0); }
__global__ void probe(const int* a, const int* b, int* out) {
  v4int av = *(const v4int*)a;
  v4int bv = *(const v4int*)b;
  v8int c = {0,0,0,0,0,0,0,0};
  v8int d = wmma_i8(av, bv, c);
  *(v8int*)out = d;
}
