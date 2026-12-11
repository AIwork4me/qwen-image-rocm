/* QIR-GPU-REQUAL-1.0 actual-dispatch oracle.
 *
 * LD_PRELOAD interposer for the rocBLAS GEMM entry points used by PyTorch
 * TunableOp.  It logs the API-level algorithm selector and solution_index that
 * the process actually passed to rocBLAS.  It never changes control flow.
 *
 * Evidence format is JSONL, one call per line, controlled by:
 *   QIR_ORACLE_LOG   output path (required for logging)
 *   QIR_ORACLE_TAG   experiment id copied into every line
 *
 * Build:
 *   cc -shared -fPIC -O2 -o libqir_dispatch_oracle.so qir_dispatch_oracle.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

typedef int rocblas_status;
typedef int rocblas_operation;
typedef int rocblas_int;
typedef int rocblas_datatype;
typedef int rocblas_gemm_algo;
typedef long long rocblas_stride;
typedef void *rocblas_handle;

static int (*real_gemm_ex)(rocblas_handle, rocblas_operation, rocblas_operation,
                           rocblas_int, rocblas_int, rocblas_int, const void *,
                           const void *, rocblas_datatype, rocblas_int,
                           const void *, rocblas_datatype, rocblas_int,
                           const void *, const void *, rocblas_datatype,
                           rocblas_int, void *, rocblas_datatype, rocblas_int,
                           rocblas_datatype, rocblas_gemm_algo, int32_t,
                           uint32_t);
static int (*real_gemm_sb_ex)(rocblas_handle, rocblas_operation, rocblas_operation,
                              rocblas_int, rocblas_int, rocblas_int, const void *,
                              const void *, rocblas_datatype, rocblas_int,
                              rocblas_stride, const void *, rocblas_datatype,
                              rocblas_int, rocblas_stride, const void *,
                              const void *, rocblas_datatype, rocblas_int,
                              rocblas_stride, void *, rocblas_datatype,
                              rocblas_int, rocblas_stride, rocblas_int,
                              rocblas_datatype, rocblas_gemm_algo, int32_t,
                              uint32_t);

static pthread_once_t init_once = PTHREAD_ONCE_INIT;
static int log_fd = -1;
static uint64_t seq = 0;
static pthread_mutex_t log_lock = PTHREAD_MUTEX_INITIALIZER;
static char tag[256] = "";

static void oracle_init(void) {
  const char *path = getenv("QIR_ORACLE_LOG");
  if (path && *path) {
    log_fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
  }
  const char *t = getenv("QIR_ORACLE_TAG");
  if (t) {
    snprintf(tag, sizeof(tag), "%s", t);
  }
  real_gemm_ex = dlsym(RTLD_NEXT, "rocblas_gemm_ex");
  real_gemm_sb_ex = dlsym(RTLD_NEXT, "rocblas_gemm_strided_batched_ex");
  if (!real_gemm_ex) {
    /* ROCm may load rocBLAS with RTLD_LOCAL; obtain the same handle. */
    void *h = dlopen("librocblas.so.5", RTLD_NOW | RTLD_NOLOAD);
    if (!h) {
      h = dlopen("librocblas.so", RTLD_NOW | RTLD_NOLOAD);
    }
    if (h) {
      real_gemm_ex = dlsym(h, "rocblas_gemm_ex");
      real_gemm_sb_ex = dlsym(h, "rocblas_gemm_strided_batched_ex");
    }
  }
}

static void emit(const char *api, int transa, int transb, int m, int n, int k,
                 int lda, int ldb, int ldc, int a_type, int b_type, int c_type,
                 int compute_type, int algo, int32_t solution_index,
                 uint32_t flags, int batch, int rc) {
  if (log_fd < 0) {
    return;
  }
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  long tid = (long)syscall(SYS_gettid);
  pthread_mutex_lock(&log_lock);
  uint64_t s = ++seq;
  char line[1024];
  int len = snprintf(
      line, sizeof(line),
      "{\"seq\":%llu,\"ts_ns\":%lld,\"pid\":%d,\"tid\":%ld,\"tag\":\"%s\","
      "\"api\":\"%s\",\"transa\":%d,\"transb\":%d,\"m\":%d,\"n\":%d,\"k\":%d,"
      "\"lda\":%d,\"ldb\":%d,\"ldc\":%d,\"a_type\":%d,\"b_type\":%d,"
      "\"c_type\":%d,\"compute_type\":%d,\"algo\":%d,"
      "\"solution_index\":%d,\"flags\":%u,\"batch\":%d,\"rc\":%d}\n",
      (unsigned long long)s,
      (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec, (int)getpid(), tid,
      tag, api, transa, transb, m, n, k, lda, ldb, ldc, a_type, b_type, c_type,
      compute_type, algo, solution_index, flags, batch, rc);
  if (len > 0) {
    ssize_t ignored = write(log_fd, line, (size_t)len);
    (void)ignored;
  }
  pthread_mutex_unlock(&log_lock);
}

int rocblas_gemm_ex(rocblas_handle handle, rocblas_operation transA,
                    rocblas_operation transB, rocblas_int m, rocblas_int n,
                    rocblas_int k, const void *alpha, const void *a,
                    rocblas_datatype a_type, rocblas_int lda, const void *b,
                    rocblas_datatype b_type, rocblas_int ldb, const void *beta,
                    const void *c, rocblas_datatype c_type, rocblas_int ldc,
                    void *d, rocblas_datatype d_type, rocblas_int ldd,
                    rocblas_datatype compute_type, rocblas_gemm_algo algo,
                    int32_t solution_index, uint32_t flags) {
  pthread_once(&init_once, oracle_init);
  if (!real_gemm_ex) {
    return -1;
  }
  int rc = real_gemm_ex(handle, transA, transB, m, n, k, alpha, a, a_type, lda,
                        b, b_type, ldb, beta, c, c_type, ldc, d, d_type, ldd,
                        compute_type, algo, solution_index, flags);
  emit("rocblas_gemm_ex", transA, transB, m, n, k, lda, ldb, ldc, a_type,
       b_type, c_type, compute_type, algo, solution_index, flags, 1, rc);
  return rc;
}

int rocblas_gemm_strided_batched_ex(
    rocblas_handle handle, rocblas_operation transA, rocblas_operation transB,
    rocblas_int m, rocblas_int n, rocblas_int k, const void *alpha, const void *a,
    rocblas_datatype a_type, rocblas_int lda, rocblas_stride stride_a,
    const void *b, rocblas_datatype b_type, rocblas_int ldb,
    rocblas_stride stride_b, const void *beta, const void *c,
    rocblas_datatype c_type, rocblas_int ldc, rocblas_stride stride_c, void *d,
    rocblas_datatype d_type, rocblas_int ldd, rocblas_stride stride_d,
    rocblas_int batch_count, rocblas_datatype compute_type,
    rocblas_gemm_algo algo, int32_t solution_index, uint32_t flags) {
  pthread_once(&init_once, oracle_init);
  if (!real_gemm_sb_ex) {
    return -1;
  }
  int rc = real_gemm_sb_ex(
      handle, transA, transB, m, n, k, alpha, a, a_type, lda, stride_a, b,
      b_type, ldb, stride_b, beta, c, c_type, ldc, stride_c, d, d_type, ldd,
      stride_d, batch_count, compute_type, algo, solution_index, flags);
  emit("rocblas_gemm_strided_batched_ex", transA, transB, m, n, k, lda, ldb,
       ldc, a_type, b_type, c_type, compute_type, algo, solution_index, flags,
       batch_count, rc);
  return rc;
}
