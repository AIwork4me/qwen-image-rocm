#include <dlfcn.h>
#include <cstdio>
int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: plugin_open_test <plugin.so>\n"); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { printf("{\"plugin\":\"%s\",\"dlopen\":\"FAIL\",\"error\":\"%s\"}\n", argv[1], dlerror()); return 2; }
    auto fn = (int (*)())dlsym(h, "rad_plugin_open");
    if (!fn) { printf("{\"plugin\":\"%s\",\"symbol\":\"missing\"}\n", argv[1]); return 2; }
    int rc = fn();
    printf("{\"plugin\":\"%s\",\"rad_plugin_open\":%d,\"verdict\":\"%s\"}\n", argv[1], rc, rc == 0 ? "OPEN" : "DECLINED");
    return rc == 0 ? 0 : 1;
}
