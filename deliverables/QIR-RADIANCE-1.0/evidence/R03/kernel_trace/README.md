# kernel_trace

No engine-level kernel trace exists. Radiance aborted at AQL initialisation before any model load
or dispatch (/dev/kfd missing). The only GPU kernel evidence is the row-level libr3d selftest
(../r3d_selftest_gemm_nt_bias_gpu.log), which is not an engine trace.
