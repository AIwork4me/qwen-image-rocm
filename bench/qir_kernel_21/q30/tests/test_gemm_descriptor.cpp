// Host-side tests for gemm_descriptor.hpp.  Compile with:
//   g++ -std=c++17 -O2 -Wall -Wextra -I.. test_gemm_descriptor.cpp -o /tmp/q30_desc_test
// No HIP/ROCm dependency: this validates descriptor math only.

#include "gemm_descriptor.hpp"

#include <cstdio>
#include <cstdlib>

namespace
{
int failures = 0;

void check(bool cond, const char* what)
{
    if(!cond)
    {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

q30::Descriptor make(int64_t M, int64_t N, int64_t K, q30::Layout layout,
                     int64_t ws = 512LL << 20)
{
    q30::ProblemSpec s;
    s.M = M;
    s.N = N;
    s.K = K;
    s.layout = layout;
    s.workspace_bytes = ws;
    return q30::derive(s);
}
} // namespace

int main()
{
    using q30::Layout;
    using q30::Code;

    {
        auto d = make(4096, 4096, 4096, Layout::TN);
        check(d.ok, "TN 4096 ok");
        check(d.m == 4096 && d.n == 4096 && d.k == 4096, "TN dims");
        check(d.lda == 4096 && d.ldb == 4096 && d.ldc == 4096, "TN lds");
        check(d.transpose_a && !d.transpose_b, "TN transposes");
        check(d.a_bytes == 4096LL * 4096 * 2, "TN A bytes");
        check(d.b_bytes == 4096LL * 4096 * 2, "TN B bytes");
        check(d.c_bytes == 4096LL * 4096 * 2, "TN C bytes");
        check(d.a_max_index == d.a_elements - 1, "TN A max index");
        check(d.c_max_index == d.c_elements - 1, "TN C max index");
    }
    {
        auto d = make(6912, 24576, 4096, Layout::NN);
        check(d.ok, "NN non-square ok");
        check(d.m == 24576 && d.n == 6912 && d.k == 4096, "NN dims");
        check(d.lda == 24576 && d.ldb == 4096 && d.ldc == 24576, "NN lds");
        check(!d.transpose_a && !d.transpose_b, "NN transposes");
        check(d.a_rows == 24576 && d.a_cols == 4096, "NN A stored shape");
        check(d.a_bytes == 24576LL * 4096 * 2, "NN A bytes");
    }
    {
        auto d = make(128, 256, 64, Layout::TN);
        check(d.ok, "TN small safe ok");
        check(d.a_bytes == 64LL * 256 * 2, "TN small A bytes");
    }
    {
        auto d = make(0, 64, 64, Layout::TN);
        check(!d.ok && d.code == Code::NON_POSITIVE_DIM, "reject M=0");
    }
    {
        auto d = make(-4, 64, 64, Layout::TN);
        check(!d.ok && d.code == Code::NON_POSITIVE_DIM, "reject M<0");
    }
    {
        auto d = make(64, 64, 0, Layout::TN);
        check(!d.ok && d.code == Code::NON_POSITIVE_DIM, "reject K=0");
    }
    {
        auto d = make(1LL << 40, 64, 64, Layout::TN);
        check(!d.ok && d.code == Code::DIM_TOO_LARGE, "reject M above int32");
    }
    {
        auto d = make(2000000000LL, 2000000000LL, 4096, Layout::TN);
        check(!d.ok, "reject absurd byte size/overflow");
        check(d.code == Code::DIM_TOO_LARGE || d.code == Code::INTEGER_OVERFLOW,
              "overflow reason");
    }
    {
        q30::ProblemSpec s;
        s.M = 64;
        s.N = 64;
        s.K = 64;
        s.layout = Layout::TN;
        s.workspace_bytes = -1;
        auto d = q30::derive(s);
        check(!d.ok && d.code == Code::WORKSPACE_NEGATIVE, "reject negative workspace");
    }
    {
        q30::ProblemSpec s;
        s.M = 64;
        s.N = 64;
        s.K = 64;
        s.layout = Layout::TN;
        s.workspace_bytes = (2LL << 30) + 1;
        auto d = q30::derive(s);
        check(!d.ok && d.code == Code::WORKSPACE_TOO_LARGE, "reject workspace above cap");
    }
    {
        q30::ProblemSpec s;
        s.M = 64;
        s.N = 64;
        s.K = 64;
        s.layout = Layout::TN;
        s.dtype = "fp16";
        auto d = q30::derive(s);
        check(!d.ok && d.code == Code::UNSUPPORTED_DTYPE, "reject fp16");
    }
    {
        q30::ProblemSpec s;
        s.M = 64;
        s.N = 64;
        s.K = 64;
        s.layout = Layout::TN;
        s.c_capacity = 64 * 64 - 1;
        auto d = q30::derive(s);
        check(!d.ok && d.code == Code::OUTPUT_STRIDE_EXCEEDS_CAPACITY,
              "reject short output buffer");
    }
    {
        q30::ProblemSpec s;
        s.M = 17;
        s.N = 13;
        s.K = 11;
        s.layout = Layout::TN;
        s.a_capacity = 13 * 11 - 1; // compact A is a_rows=K=11 x a_cols=N=13
        auto d = q30::derive(s);
        check(!d.ok && d.code == Code::INPUT_STRIDE_EXCEEDS_CAPACITY,
              "reject short A buffer");
    }
    {
        // A stale token-leading-dimension call must not silently become valid.
        q30::ProblemSpec s;
        s.M = 6912;
        s.N = 24576;
        s.K = 4096;
        s.layout = Layout::TN;
        s.c_capacity = 6912;
        auto d = q30::derive(s);
        check(!d.ok && d.code == Code::OUTPUT_STRIDE_EXCEEDS_CAPACITY,
              "reject ldc==tokens OOB");
    }

    if(failures)
    {
        std::printf("Q30_DESCRIPTOR_HOST_TESTS_FAILED %d\n", failures);
        return 1;
    }
    std::printf("Q30_DESCRIPTOR_HOST_TESTS_PASSED\n");
    return 0;
}
