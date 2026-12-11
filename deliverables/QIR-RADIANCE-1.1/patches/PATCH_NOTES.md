# Patch notes — QIR-RADIANCE-1.1

## 0001 — libr3d registers attn_prefix_self (carried from 1.0)

- **Problem**: Qwen-Image's DiT attention op `attn_prefix_self` had no row in libr3d's table, so gfx11 fell through to libavx/host and the model could not be declared on the GPU.
- **Root cause**: registration gap; the kernel `halo_rad_attn_prefix_self` was already compiled into libr3d.so.
- **Fix**: declare the row + constraint (`cAttnPrefixSelf`), one `ROW_DEV_NOTUNE`.
- **Validation**: rows 245 → 246; runtime trace shows `halo_attn_ps_kernel<128,...>` 708 times per 1024²/20-step image.
- **Limitation**: no dedicated libr3d selftest case yet (see LIMITATIONS).

## 0002 — AQL backend without /dev/kfd (WSL2 / ROCDXG)

- **Problem**: `init_devices()` opens `/dev/kfd` and aborts when it is missing; WSL2 has `/dev/dxg` only.
- **Root cause**: the backend treats KFD as mandatory although its queues, packets, signals and code-object loading are public HSA.
- **Fix** (no new backend, no simulated device):
  1. static bootstrap: if `/dev/kfd` is absent and `/dev/dxg` present, set `HSA_ENABLE_DXG_DETECTION=1` before the first `hsa_init`;
  2. `init_devices()`: a missing KFD is not fatal when `/dev/dxg` exists; the fault signal no longer needs an event mailbox;
  3. `vram_host_writable()` returning "unknown" (no topology) now measures a real VRAM allocation's `/proc/self/maps` protection, and the result selects pinned-host kernel arguments;
  4. `host_wait()` polls the signal when there is no KFD to block in;
  5. `RADIANCE_AQL_TRACE=FILE`: one CSV line per direct dispatch (off by default) as runtime evidence.
- **Physical validation**: 1024²/20 steps in 18.07 s, 2048²/20 steps in 102.59 s, images correct.
- **Numerical**: fixed seed produces byte-identical PNGs across three independent processes.
- **Regression**: on a host with /dev/kfd the original path is taken unchanged; no kernel math changed.
- **Limitation**: host waits poll (no interrupt events on WSL2); the SDMA lane is unavailable and copy lists fall back to copy kernels.

## 0003 — cross-platform device discovery + wide-head VAE attention rows

- **Problem A**: `rad_plugin_open()` reads `/sys/class/kfd/kfd/topology/nodes`; WSL2 has no such sysfs, so libr3d declines (-18) and the whole engine is unusable.
- **Fix A**: keep KFD topology authoritative where it exists; when it is absent, ask HIP for `gcnArchName` and admit `gfx11*`. HIP is already this library's launcher.
- **Problem B**: Qwen-Image 2.1's VAE mid-block attention is a single head of width 768 (encoder) / 1152 (decoder); libr3d only registered 384 although `halo_attn_wide_kernel<768>` and `<1152>` are compiled.
- **Fix B**: two rows + constraints over the existing `halo_rad_attn_dense_wide`.
- **Validation**: startup resolves 0 unplaced device bands; trace shows `halo_attn_wide_kernel<1152>` once per image.
- **Limitation**: encoder-side 768 is declared but not executed for text-to-image.
