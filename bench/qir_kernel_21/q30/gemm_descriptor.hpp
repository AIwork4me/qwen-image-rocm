// Canonical GEMM problem descriptor for the Q30 corrected harness.
//
// This header is intentionally free of HIP/rocBLAS/hipBLASLt dependencies so
// the exact same descriptor math can be compiled and tested on the host.  The
// GPU harness must derive every rocBLAS/hipBLASLt call argument from this
// object; do not recompute M/N/K/leading dimensions in a second place.
//
// Layout convention (column-major library view, compact BF16 buffers):
//
//   Model GEMM: Y[M,N] = X[M,K] * W[N,K]^T
//   M = activation tokens, N = output features, K = reduction dimension.
//
//   rocBLAS problem: C[N,M] = op(A)[N,K] * op(B)[K,M]
//     TN: weight W is stored (N,K) row-major -> A is KxN col-major, opA=T,
//         lda=K.  B is X (M,K) row-major -> KxM col-major, opB=N, ldb=K.
//     NN: weight W^T is stored (K,N) row-major -> A is NxK col-major, opA=N,
//         lda=N.  B and C are identical to TN.
//
// Every stored matrix is described by rows (leading dimension unit), columns
// and ld.  The maximum byte offset actually accessed is computed from those
// fields and checked against both the declared capacity and the exact file
// size.  A descriptor is valid only when all checks pass.

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace q30
{

enum class Layout
{
    TN,
    NN,
};

enum class Code
{
    OK,
    BAD_LAYOUT,
    NON_POSITIVE_DIM,
    DIM_TOO_LARGE,
    INTEGER_OVERFLOW,
    BAD_LEADING_DIMENSION,
    INNER_DIMENSION_MISMATCH,
    OUTPUT_STRIDE_EXCEEDS_CAPACITY,
    INPUT_STRIDE_EXCEEDS_CAPACITY,
    BUFFER_CAPACITY_TOO_SMALL,
    FILE_MISSING,
    FILE_NOT_REGULAR,
    FILE_SIZE_MISMATCH,
    WORKSPACE_NEGATIVE,
    WORKSPACE_TOO_LARGE,
    UNSUPPORTED_DTYPE,
    UNSUPPORTED_TRANSPOSE,
    UNKNOWN_ARGUMENT,
};

inline const char* code_name(Code c)
{
    switch(c)
    {
    case Code::OK: return "OK";
    case Code::BAD_LAYOUT: return "BAD_LAYOUT";
    case Code::NON_POSITIVE_DIM: return "NON_POSITIVE_DIM";
    case Code::DIM_TOO_LARGE: return "DIM_TOO_LARGE";
    case Code::INTEGER_OVERFLOW: return "INTEGER_OVERFLOW";
    case Code::BAD_LEADING_DIMENSION: return "BAD_LEADING_DIMENSION";
    case Code::INNER_DIMENSION_MISMATCH: return "INNER_DIMENSION_MISMATCH";
    case Code::OUTPUT_STRIDE_EXCEEDS_CAPACITY: return "OUTPUT_STRIDE_EXCEEDS_CAPACITY";
    case Code::INPUT_STRIDE_EXCEEDS_CAPACITY: return "INPUT_STRIDE_EXCEEDS_CAPACITY";
    case Code::BUFFER_CAPACITY_TOO_SMALL: return "BUFFER_CAPACITY_TOO_SMALL";
    case Code::FILE_MISSING: return "FILE_MISSING";
    case Code::FILE_NOT_REGULAR: return "FILE_NOT_REGULAR";
    case Code::FILE_SIZE_MISMATCH: return "FILE_SIZE_MISMATCH";
    case Code::WORKSPACE_NEGATIVE: return "WORKSPACE_NEGATIVE";
    case Code::WORKSPACE_TOO_LARGE: return "WORKSPACE_TOO_LARGE";
    case Code::UNSUPPORTED_DTYPE: return "UNSUPPORTED_DTYPE";
    case Code::UNSUPPORTED_TRANSPOSE: return "UNSUPPORTED_TRANSPOSE";
    case Code::UNKNOWN_ARGUMENT: return "UNKNOWN_ARGUMENT";
    }
    return "UNKNOWN";
}

inline bool mul_ok(int64_t a, int64_t b, int64_t* out)
{
    if(a < 0 || b < 0)
        return false;
    __int128 v = (__int128)a * (__int128)b;
    if(v > (__int128)INT64_MAX)
        return false;
    *out = (int64_t)v;
    return true;
}

inline bool add_ok(int64_t a, int64_t b, int64_t* out)
{
    __int128 v = (__int128)a + (__int128)b;
    if(v > (__int128)INT64_MAX || v < (__int128)INT64_MIN)
        return false;
    *out = (int64_t)v;
    return true;
}

struct ProblemSpec
{
    int64_t M           = 0; // activation tokens
    int64_t N           = 0; // output features
    int64_t K           = 0; // reduction
    Layout  layout      = Layout::TN;
    int64_t workspace_bytes = 0;
    std::string dtype   = "bf16";
    std::string compute = "f32";
    // Optional declared capacities.  -1 means "derive from exact file size".
    int64_t a_capacity  = -1;
    int64_t b_capacity  = -1;
    int64_t c_capacity  = -1;
};

struct Descriptor
{
    bool        ok = false;
    Code        code = Code::OK;
    std::string message;

    Layout  layout = Layout::TN;
    int64_t M = 0, N = 0, K = 0;
    int64_t m = 0, n = 0, k = 0; // rocBLAS/hipBLASLt problem dimensions

    // Column-major stored operand shapes.
    int64_t a_rows = 0, a_cols = 0, lda = 0;
    int64_t b_rows = 0, b_cols = 0, ldb = 0;
    int64_t c_rows = 0, c_cols = 0, ldc = 0;

    // Element counts for the compact allocation.
    int64_t a_elements = 0, b_elements = 0, c_elements = 0;
    int64_t a_bytes = 0, b_bytes = 0, c_bytes = 0;

    // Highest element index actually accessed (inclusive) for each buffer.
    int64_t a_max_index = 0, b_max_index = 0, c_max_index = 0;

    int64_t a_capacity = 0, b_capacity = 0, c_capacity = 0;
    int64_t workspace_bytes = 0;
    int64_t workspace_capacity = 0;

    bool transpose_a = false;
    bool transpose_b = false;

    std::string reason() const { return std::string(code_name(code)) + ": " + message; }
};

// Hard safety limits.  They are far above every qualified model shape and
// reject arithmetic that would otherwise be legal only on paper.
constexpr int64_t kInt32Max = 2147483647LL;
constexpr int64_t kMaxTensorBytes = 16LL * 1024 * 1024 * 1024;   // 16 GiB per operand
constexpr int64_t kMaxWorkspaceBytes = 2LL * 1024 * 1024 * 1024; // 2 GiB budget

inline bool mul_bytes(int64_t elements, int64_t elem_size, int64_t* out, Code* code, std::string* msg)
{
    int64_t bytes = 0;
    if(!mul_ok(elements, elem_size, &bytes))
    {
        *code = Code::INTEGER_OVERFLOW;
        *msg  = "element-count * element-size overflow";
        return false;
    }
    if(bytes > kMaxTensorBytes)
    {
        *code = Code::DIM_TOO_LARGE;
        *msg  = "tensor bytes exceed the 16 GiB safety bound";
        return false;
    }
    *out = bytes;
    return true;
}

inline Descriptor derive(const ProblemSpec& s)
{
    Descriptor d;
    d.layout           = s.layout;
    d.M                = s.M;
    d.N                = s.N;
    d.K                = s.K;
    d.workspace_bytes  = s.workspace_bytes;

    auto fail = [&](Code c, const std::string& m) {
        d.ok      = false;
        d.code    = c;
        d.message = m;
        return d;
    };

    if(s.dtype != "bf16")
        return fail(Code::UNSUPPORTED_DTYPE, "only bf16 operands are supported");
    if(s.compute != "f32")
        return fail(Code::UNSUPPORTED_DTYPE, "only f32 accumulation is supported");
    if(s.M <= 0 || s.N <= 0 || s.K <= 0)
        return fail(Code::NON_POSITIVE_DIM, "M, N and K must all be positive");
    if(s.M > kInt32Max || s.N > kInt32Max || s.K > kInt32Max)
        return fail(Code::DIM_TOO_LARGE, "M, N or K exceeds the rocblas_int range");
    if(s.workspace_bytes < 0)
        return fail(Code::WORKSPACE_NEGATIVE, "workspace budget is negative");
    if(s.workspace_bytes > kMaxWorkspaceBytes)
        return fail(Code::WORKSPACE_TOO_LARGE, "workspace budget exceeds 2 GiB");

    d.m = s.N;
    d.n = s.M;
    d.k = s.K;

    if(s.layout == Layout::TN)
    {
        d.transpose_a = true;
        d.transpose_b = false;
        d.a_rows      = s.K;
        d.a_cols      = s.N;
        d.lda         = s.K;
    }
    else if(s.layout == Layout::NN)
    {
        d.transpose_a = false;
        d.transpose_b = false;
        d.a_rows      = s.N;
        d.a_cols      = s.K;
        d.lda         = s.N;
    }
    else
    {
        return fail(Code::BAD_LAYOUT, "layout must be TN or NN");
    }
    d.b_rows = s.K;
    d.b_cols = s.M;
    d.ldb    = s.K;
    d.c_rows = s.N;
    d.c_cols = s.M;
    d.ldc    = s.N;

    if(d.lda < d.a_rows || d.ldb < d.b_rows || d.ldc < d.c_rows)
        return fail(Code::BAD_LEADING_DIMENSION, "leading dimension is smaller than the stored row count");

    // Inner dimension of op(A)[m,k] is a_cols when A is normal and a_rows when
    // A is transposed.  Both our layouts make it K.  op(B)[k,n] has b_rows=K.
    int64_t a_inner = d.transpose_a ? d.a_rows : d.a_cols;
    int64_t b_inner = d.transpose_b ? d.b_cols : d.b_rows;
    if(a_inner != d.k || b_inner != d.k)
        return fail(Code::INNER_DIMENSION_MISMATCH, "op(A)/op(B) inner dimension is not K");

    if(!mul_ok(d.a_rows, d.a_cols, &d.a_elements)
       || !mul_ok(d.b_rows, d.b_cols, &d.b_elements)
       || !mul_ok(d.c_rows, d.c_cols, &d.c_elements))
        return fail(Code::INTEGER_OVERFLOW, "compact element count overflow");

    Code        why = Code::OK;
    std::string msg;
    if(!mul_bytes(d.a_elements, 2, &d.a_bytes, &why, &msg)
       || !mul_bytes(d.b_elements, 2, &d.b_bytes, &why, &msg)
       || !mul_bytes(d.c_elements, 2, &d.c_bytes, &why, &msg))
        return fail(why, msg);

    // Actual maximum index accessed with the declared leading dimension.
    // index = row + col * ld, row in [0, rows), col in [0, cols).
    d.a_max_index = (d.a_cols - 1) * d.lda + (d.a_rows - 1);
    d.b_max_index = (d.b_cols - 1) * d.ldb + (d.b_rows - 1);
    d.c_max_index = (d.c_cols - 1) * d.ldc + (d.c_rows - 1);

    // Declared capacities: default to the compact stored size.  The caller may
    // only increase them; decreasing below the accessed extent is rejected.
    d.a_capacity = s.a_capacity < 0 ? d.a_elements : s.a_capacity;
    d.b_capacity = s.b_capacity < 0 ? d.b_elements : s.b_capacity;
    d.c_capacity = s.c_capacity < 0 ? d.c_elements : s.c_capacity;
    if(d.a_capacity < d.a_max_index + 1)
        return fail(Code::INPUT_STRIDE_EXCEEDS_CAPACITY, "A access range exceeds buffer capacity");
    if(d.b_capacity < d.b_max_index + 1)
        return fail(Code::INPUT_STRIDE_EXCEEDS_CAPACITY, "B access range exceeds buffer capacity");
    if(d.c_capacity < d.c_max_index + 1)
        return fail(Code::OUTPUT_STRIDE_EXCEEDS_CAPACITY, "C access range exceeds buffer capacity");
    if(d.c_max_index + 1 != d.c_elements)
        return fail(Code::OUTPUT_STRIDE_EXCEEDS_CAPACITY, "C stride is not compact");

    d.workspace_capacity = s.workspace_bytes;
    d.ok                 = true;
    d.code               = Code::OK;
    d.message            = "ok";
    return d;
}

inline bool check_file(const std::filesystem::path& p,
                       int64_t                      expected_bytes,
                       Code*                        code,
                       std::string*                 msg)
{
    std::error_code ec;
    auto            st = std::filesystem::status(p, ec);
    if(ec || !std::filesystem::exists(st))
    {
        *code = Code::FILE_MISSING;
        *msg  = p.string() + " does not exist";
        return false;
    }
    if(!std::filesystem::is_regular_file(st))
    {
        *code = Code::FILE_NOT_REGULAR;
        *msg  = p.string() + " is not a regular file";
        return false;
    }
    auto sz = std::filesystem::file_size(p, ec);
    if(ec)
    {
        *code = Code::FILE_MISSING;
        *msg  = p.string() + " size cannot be read";
        return false;
    }
    if((int64_t)sz != expected_bytes)
    {
        *code = Code::FILE_SIZE_MISMATCH;
        *msg  = p.string() + " size=" + std::to_string(sz)
               + " expected=" + std::to_string(expected_bytes);
        return false;
    }
    return true;
}

} // namespace q30
