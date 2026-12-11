#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess) { printf("no device\n"); return 1; }
    for (int i = 0; i < n; ++i) {
        size_t f = 0, t = 0;
        hipSetDevice(i);
        hipMemGetInfo(&f, &t);
        printf("dev %d: free %.0f MiB of %.0f MiB\n", i, f / 1048576.0, t / 1048576.0);
    }
    return 0;
}
