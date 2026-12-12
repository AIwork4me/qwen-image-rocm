#pragma once
// Minimal thrust shim for torch-extension builds in environments without the
// full CCCL/thrust tree. torch/include/torch/headeronly/util/complex.h pulls in
// <thrust/complex.h> under __HIPCC__ solely for c10::complex <-> thrust::complex
// host-side conversion interop. The attention kernels under test use no
// complex arithmetic, so aliasing thrust::complex to std::complex (same value
// semantics and real()/imag() API) satisfies the interface without the CCCL
// macro preamble the full thrust tree requires.
#include <complex>
namespace thrust {
template <typename T>
using complex = std::complex<T>;
}
