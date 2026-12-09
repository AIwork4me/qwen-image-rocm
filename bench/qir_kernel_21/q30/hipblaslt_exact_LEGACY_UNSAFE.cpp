// LEGACY_UNSAFE — SUPERSEDED by cross_library.cpp.
// This first Q30 harness used rocblas_gemm_algo_standard (ignored the solution
// index) and an NN descriptor with opB=T. Do not run it for new work.
// See ../../../reports/qir-kernel-2.1/q30-hipblaslt/Q30_RETRACTION_NOTICE.md
// QIR-KERNEL-2.1 Q30: quality-constrained hipBLASLt vs rocBLAS competition.
//
// Reads raw BF16 A (M,K), B (TN: N,K; NN: K,N), reference C (M,N) written by
// the Python driver from an exact PyTorch stock BF16 GEMM.  For every
// compatible hipBLASLt algorithm: execute, compare raw bytes to the reference,
// then benchmark bitwise survivors.  Also benchmarks the stock rocBLAS and the
// QIR exact rocBLAS solution on the same tensors.
//
// Build:
//   hipcc -O3 -std=c++17 hipblaslt_exact.cpp -lhipblaslt -lrocblas -o hipblaslt_exact
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#define HIPCK(x) do { auto _s=(x); if(_s!=hipSuccess){ \
  printf("HIP_FAIL %s at %d\n", #x, __LINE__); return 2; } } while(0)

struct Args {
    std::string mode = "tn";
    std::string a_path, b_path, ref_path, out_path;
    long long M = 0, N = 0, K = 0;
    int max_algos = 128;
    int warmup = 5;
    int iters = 20;
    size_t max_workspace = 512ull << 20;
    int rocblas_solution = 0;
    int rocblas_stock_solution = 0;
};

static bool read_file(const std::string& path, size_t bytes, std::vector<char>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.resize(bytes);
    f.read(out.data(), bytes);
    return bool(f) || f.gcount() == (std::streamsize)bytes;
}

static double median(std::vector<double> v) {
    if (v.empty()) return -1.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return -1.0;
    std::sort(v.begin(), v.end());
    size_t i = (size_t)std::min<double>(v.size() - 1, p * (v.size() - 1));
    return v[i];
}

static double cv(std::vector<double> v) {
    if (v.size() < 2) return -1.0;
    double mean = 0;
    for (double x : v) mean += x;
    mean /= v.size();
    double var = 0;
    for (double x : v) var += (x - mean) * (x - mean);
    var /= (v.size() - 1);
    return mean > 0 ? std::sqrt(var) / mean : -1.0;
}

static float bf16_to_float(unsigned short h) {
    unsigned u = (unsigned)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void bf16_ref_round(float x, unsigned short& out) {
    unsigned u;
    memcpy(&u, &x, 4);
    unsigned lsb = (u >> 16) & 1u;
    out = (unsigned short)((u >> 16) + lsb + ((u & 0x7fff) > 0x8000 ? 0 : 0));
}

struct Result {
    int index = -1;
    int algo_index = -1;
    std::string solution;
    std::string kernel;
    size_t workspace = 0;
    bool supported = false;
    bool ran = false;
    bool bitwise = false;
    bool repeat_equal = false;
    double max_abs = -1;
    double short_ms = -1;
    double median_ms = -1;
    double p95_ms = -1;
    double cv = -1;
    double tflops = -1;
    std::string source;
};

static double bench(hipblaslt_ext::Gemm& gemm, hipStream_t stream, int warmup,
                    int iters, std::vector<double>& out) {
    for (int i = 0; i < warmup; ++i)
        if (gemm.run(stream) != HIPBLAS_STATUS_SUCCESS) return -1;
    HIPCK(hipStreamSynchronize(stream));
    hipEvent_t start, stop;
    HIPCK(hipEventCreate(&start));
    HIPCK(hipEventCreate(&stop));
    out.clear();
    for (int i = 0; i < iters; ++i) {
        HIPCK(hipEventRecord(start, stream));
        if (gemm.run(stream) != HIPBLAS_STATUS_SUCCESS) return -1;
        HIPCK(hipEventRecord(stop, stream));
        HIPCK(hipEventSynchronize(stop));
        float ms = 0;
        hipEventElapsedTime(&ms, start, stop);
        out.push_back(ms);
    }
    hipEventDestroy(start);
    hipEventDestroy(stop);
    return median(out);
}

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (k == "--mode") a.mode = next();
        else if (k == "--a") a.a_path = next();
        else if (k == "--b") a.b_path = next();
        else if (k == "--ref") a.ref_path = next();
        else if (k == "--out") a.out_path = next();
        else if (k == "--M") a.M = atoll(next().c_str());
        else if (k == "--N") a.N = atoll(next().c_str());
        else if (k == "--K") a.K = atoll(next().c_str());
        else if (k == "--max-algos") a.max_algos = atoi(next().c_str());
        else if (k == "--warmup") a.warmup = atoi(next().c_str());
        else if (k == "--iters") a.iters = atoi(next().c_str());
        else if (k == "--workspace-mb") a.max_workspace = (size_t)atoll(next().c_str()) << 20;
        else if (k == "--rocblas-solution") a.rocblas_solution = atoi(next().c_str());
        else if (k == "--rocblas-stock-solution") a.rocblas_stock_solution = atoi(next().c_str());
    }
    if (a.a_path.empty() || a.b_path.empty() || a.ref_path.empty() || !a.M || !a.N || !a.K) {
        printf("missing arguments\n");
        return 1;
    }
    bool nn = a.mode == "nn";
    size_t szA = (size_t)a.M * a.K * 2;
    size_t szB = (size_t)(nn ? a.K * a.N : a.N * a.K) * 2;
    size_t szC = (size_t)a.M * a.N * 2;
    std::vector<char> hA, hB, hRef;
    if (!read_file(a.a_path, szA, hA) || !read_file(a.b_path, szB, hB) ||
        !read_file(a.ref_path, szC, hRef)) {
        printf("input read failed\n");
        return 1;
    }

    hipStream_t stream;
    HIPCK(hipStreamCreate(&stream));
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *ws = nullptr;
    HIPCK(hipMalloc(&dA, szA));
    HIPCK(hipMalloc(&dB, szB));
    HIPCK(hipMalloc(&dC, szC));
    HIPCK(hipMalloc(&dD, szC));
    HIPCK(hipMalloc(&ws, a.max_workspace));
    HIPCK(hipMemcpyAsync(dA, hA.data(), szA, hipMemcpyHostToDevice, stream));
    HIPCK(hipMemcpyAsync(dB, hB.data(), szB, hipMemcpyHostToDevice, stream));
    HIPCK(hipStreamSynchronize(stream));

    hipDataType ty = HIP_R_16BF;
    hipblasComputeType_t comp = HIPBLAS_COMPUTE_32F;
    float alpha = 1.f, beta = 0.f;
    hipblasOperation_t opA = nn ? HIPBLAS_OP_N : HIPBLAS_OP_T;
    hipblasOperation_t opB = nn ? HIPBLAS_OP_T : HIPBLAS_OP_N;

    hipblasLtMatrixLayout_t matA, matB, matC, matD;
    if (nn) {
        // B is K x N row-major = col-major N x K ld=K, opA=N
        hipblasLtMatrixLayoutCreate(&matA, ty, a.N, a.K, a.K);
        // A is M x K row-major = col-major K x M ld=K, opB=T
        hipblasLtMatrixLayoutCreate(&matB, ty, a.K, a.M, a.K);
    } else {
        // B is N x K row-major = col-major K x N ld=K, opA=T
        hipblasLtMatrixLayoutCreate(&matA, ty, a.K, a.N, a.K);
        // A is M x K row-major = col-major K x M ld=K, opB=N
        hipblasLtMatrixLayoutCreate(&matB, ty, a.K, a.M, a.K);
    }
    hipblasLtMatrixLayoutCreate(&matC, ty, a.N, a.M, a.N);
    hipblasLtMatrixLayoutCreate(&matD, ty, a.N, a.M, a.N);
    hipblasLtMatmulDesc_t desc;
    hipblasLtMatmulDescCreate(&desc, comp, HIP_R_32F);
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    hipblasLtHandle_t handle;
    hipblasLtCreate(&handle);
    hipblaslt_ext::GemmPreference pref;
    pref.setMaxWorkspaceBytes(a.max_workspace);
    hipblaslt_ext::Gemm gemm(handle, desc, &alpha, dB, matA, dA, matB,
                             &beta, dC, matC, dD, matD);

    std::vector<hipblasLtMatmulHeuristicResult_t> all, heur;
    auto st_all = hipblaslt_ext::getAllAlgos(
        handle, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, opA, opB,
        ty, ty, ty, ty, comp, all);
    auto st_h = gemm.algoGetHeuristic(std::min(a.max_algos, 128), pref, heur);
    std::vector<std::pair<hipblasLtMatmulHeuristicResult_t, std::string>> cands;
    std::set<std::string> seen;
    auto add = [&](const hipblasLtMatmulHeuristicResult_t& r, const std::string& src) {
        std::string name = hipblaslt_ext::getSolutionNameFromAlgo(handle, const_cast<hipblasLtMatmulAlgo_t&>(r.algo));
        std::string key = name + "|" + std::to_string(r.workspaceSize);
        if (key.empty() || seen.count(key)) return;
        seen.insert(key);
        cands.push_back({r, src});
    };
    if (st_h == HIPBLAS_STATUS_SUCCESS)
        for (auto& r : heur) add(r, "heuristic");
    if (st_all == HIPBLAS_STATUS_SUCCESS)
        for (auto& r : all) add(r, "all");
    if ((int)cands.size() > a.max_algos) cands.resize(a.max_algos);

    std::vector<char> hOut(szC);
    std::vector<Result> results;
    for (size_t i = 0; i < cands.size(); ++i) {
        auto& pr = cands[i];
        auto& r = pr.first;
        Result res;
        res.index = (int)i;
        res.algo_index = hipblaslt_ext::getIndexFromAlgo(const_cast<hipblasLtMatmulAlgo_t&>(r.algo));
        res.source = pr.second;
        res.workspace = r.workspaceSize;
        res.solution = hipblaslt_ext::getSolutionNameFromAlgo(handle, r.algo);
        res.kernel = hipblaslt_ext::getKernelNameFromAlgo(handle, r.algo);
        size_t need = 0;
        if (gemm.isAlgoSupported(r.algo, need) != HIPBLAS_STATUS_SUCCESS) {
            results.push_back(res);
            continue;
        }
        res.workspace = need;
        if (need > a.max_workspace) {
            results.push_back(res);
            continue;
        }
        auto ist = gemm.initialize(r.algo, need ? ws : nullptr);
        if (ist != HIPBLAS_STATUS_SUCCESS) {
            results.push_back(res);
            continue;
        }
        res.supported = true;
        hipMemsetAsync(dD, 0, szC, stream);
        if (gemm.run(stream) != HIPBLAS_STATUS_SUCCESS) {
            results.push_back(res);
            continue;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) {
            results.push_back(res);
            break;
        }
        if (hipMemcpy(hOut.data(), dD, szC, hipMemcpyDeviceToHost) != hipSuccess) {
            results.push_back(res);
            break;
        }
        res.ran = true;
        size_t diffs = 0;
        double max_abs = 0;
        for (size_t j = 0; j + 1 < szC; j += 2) {
            unsigned short got, ref;
            memcpy(&got, hOut.data() + j, 2);
            memcpy(&ref, hRef.data() + j, 2);
            if (got != ref) {
                diffs++;
                double d = std::fabs((double)bf16_to_float(got) - (double)bf16_to_float(ref));
                if (d > max_abs) max_abs = d;
            }
        }
        res.bitwise = diffs == 0;
        res.max_abs = res.bitwise ? 0.0 : max_abs;
        // repeatability
        hipMemsetAsync(dD, 0, szC, stream);
        gemm.run(stream);
        if (hipStreamSynchronize(stream) != hipSuccess) {
            results.push_back(res);
            break;
        }
        std::vector<char> hOut2(szC);
        if (hipMemcpy(hOut2.data(), dD, szC, hipMemcpyDeviceToHost) != hipSuccess) {
            results.push_back(res);
            break;
        }
        res.repeat_equal = std::memcmp(hOut.data(), hOut2.data(), szC) == 0;
        if (res.bitwise) {
            std::vector<double> ts;
            double m = bench(gemm, stream, 2, 3, ts);
            res.short_ms = m;
        }
        results.push_back(res);
    }

    // Stage C: full benchmark top exact candidates
    std::vector<int> exact_idx;
    for (size_t i = 0; i < results.size(); ++i)
        if (results[i].bitwise && results[i].short_ms > 0) exact_idx.push_back((int)i);
    std::sort(exact_idx.begin(), exact_idx.end(), [&](int x, int y) {
        return results[x].short_ms < results[y].short_ms;
    });
    if (exact_idx.size() > 6) exact_idx.resize(6);
    for (int idx : exact_idx) {
        auto& r = cands[idx].first;
        gemm.initialize(r.algo, r.workspaceSize ? ws : nullptr);
        std::vector<double> ts;
        double m = bench(gemm, stream, a.warmup, a.iters, ts);
        results[idx].median_ms = m;
        results[idx].p95_ms = percentile(ts, 0.95);
        results[idx].cv = cv(ts);
        results[idx].tflops = 2.0 * a.M * a.N * a.K / (m * 1e-3) / 1e12;
    }

    // rocBLAS stock + QIR exact on the same tensors
    rocblas_handle rh;
    rocblas_create_handle(&rh);
    rocblas_set_stream(rh, stream);
    auto rocblas_run = [&](int sol, std::vector<double>& ts) {
        for (int i = 0; i < a.warmup + a.iters; ++i) {
            hipEvent_t st, en;
            if (hipEventCreate(&st) != hipSuccess) return false;
            if (hipEventCreate(&en) != hipSuccess) return false;
            if (hipEventRecord(st, stream) != hipSuccess) return false;
            rocblas_status s = rocblas_gemm_ex(
                rh, opA == HIPBLAS_OP_T ? rocblas_operation_transpose : rocblas_operation_none,
                opB == HIPBLAS_OP_T ? rocblas_operation_transpose : rocblas_operation_none,
                (rocblas_int)a.N, (rocblas_int)a.M, (rocblas_int)a.K,
                &alpha, dB, rocblas_datatype_bf16_r, (rocblas_int)a.K,
                dA, rocblas_datatype_bf16_r, (rocblas_int)a.K,
                &beta, dC, rocblas_datatype_bf16_r, (rocblas_int)a.N,
                dD, rocblas_datatype_bf16_r, (rocblas_int)a.N,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, sol, 0);
            if (hipEventRecord(en, stream) != hipSuccess) return false;
            if (hipEventSynchronize(en) != hipSuccess) return false;
            float ms = 0;
            (void)hipEventElapsedTime(&ms, st, en);
            if (i >= a.warmup) ts.push_back(ms);
            hipEventDestroy(st);
            hipEventDestroy(en);
            if (s != rocblas_status_success) return false;
        }
        return true;
    };
    std::vector<double> ts_stock, ts_exact;
    bool stock_ok = rocblas_run(a.rocblas_stock_solution, ts_stock);
    std::vector<char> hRb(szC);
    HIPCK(hipMemcpy(hRb.data(), dD, szC, hipMemcpyDeviceToHost));
    bool stock_bitwise = std::memcmp(hRb.data(), hRef.data(), szC) == 0;
    bool exact_ok = rocblas_run(a.rocblas_solution, ts_exact);
    std::vector<char> hRe(szC);
    HIPCK(hipMemcpy(hRe.data(), dD, szC, hipMemcpyDeviceToHost));
    bool exact_bitwise = std::memcmp(hRe.data(), hRef.data(), szC) == 0;
    HIPCK(hipStreamSynchronize(stream));

    std::ofstream out(a.out_path);
    out << "{\"mode\":\"" << a.mode << "\",\"M\":" << a.M << ",\"N\":" << a.N
        << ",\"K\":" << a.K << ",\"workspace_budget_bytes\":" << a.max_workspace
        << ",\"enumeration\":{\"all_status\":" << (int)st_all
        << ",\"heuristic_status\":" << (int)st_h << ",\"all_count\":" << all.size()
        << ",\"heuristic_count\":" << heur.size() << ",\"candidates\":" << cands.size()
        << "},\"rocblas\":{\"stock_ok\":" << stock_ok << ",\"stock_bitwise\":"
        << (stock_bitwise ? "true" : "false") << ",\"stock_median_ms\":" << median(ts_stock)
        << ",\"exact_ok\":" << exact_ok << ",\"exact_bitwise\":"
        << (exact_bitwise ? "true" : "false") << ",\"exact_median_ms\":" << median(ts_exact)
        << ",\"exact_solution\":" << a.rocblas_solution
        << "},\"algorithms\":[";
    bool first = true;
    for (auto& r : results) {
        if (!first) out << ",";
        first = false;
        out << "{\"index\":" << r.index << ",\"algo_index\":" << r.algo_index
            << ",\"source\":\"" << r.source
            << "\",\"solution\":\"" << r.solution << "\",\"kernel\":\"" << r.kernel
            << "\",\"workspace_bytes\":" << r.workspace << ",\"supported\":"
            << (r.supported ? "true" : "false") << ",\"ran\":" << (r.ran ? "true" : "false")
            << ",\"bitwise\":" << (r.bitwise ? "true" : "false")
            << ",\"repeat_equal\":" << (r.repeat_equal ? "true" : "false")
            << ",\"max_abs\":" << r.max_abs << ",\"short_ms\":" << r.short_ms
            << ",\"median_ms\":" << r.median_ms << ",\"p95_ms\":" << r.p95_ms
            << ",\"cv\":" << r.cv << ",\"tflops\":" << r.tflops << "}";
    }
    out << "]}\n";
    printf("Q30_DONE mode=%s M=%lld N=%lld K=%lld candidates=%zu exact=%zu\n",
           a.mode.c_str(), a.M, a.N, a.K, cands.size(), exact_idx.size());
    return 0;
}
