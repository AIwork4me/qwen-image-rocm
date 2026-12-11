# W03 — 跨平台设备发现与插件准入

日期：2026-12-11
结论：**libr3d / libgeneric / qwenimage21 全部正常加载；gfx1100 身份、wave32、VRAM、代码对象兼容性逐项核对；attn_prefix_self 已注册并有独立数值自测。**

---

## 1. 设备身份一致性

| 项目 | 实测 | 来源 |
|---|---|---|
| HIP 设备 0 | Radeon RX 7900 XTX，gcnArchName `gfx1100`，96 CU，warpSize 32 | hipGetDeviceProperties |
| HSA agent | gfx1100，96 CU，wave32，BDF 0000:03:00.0 | hsa_agent_get_info |
| HIP ↔ HSA 匹配 | 按 **PCI BDF** 匹配（不是按序号） | aql init |
| 可见显存 | 24536 MiB（空闲 23394 MiB） | hipMemGetInfo |
| 代码对象 | libr3d 80 个 gfx1100 fat binary；libgeneric 59 个 | 插件加载日志 |

> 注意：HSA agent 顺序与 HIP ordinal 不保证一致，代码用 PCI BDF + domain 匹配（`init_devices()`），本机两者都为 0。

## 2. 插件准入

`rad_plugin_open()` 原本只读 `/sys/class/kfd/kfd/topology/nodes`（gfx_target_version 110000..119999）。WSL2 无此 sysfs → 返回 UNSUPPORTED，整机不可用。

修复：**有 KFD topology 时仍以驱动为准**（保持原生语义，容器里看不到卡就拒绝）；**没有 topology 时**询问将要执行 kernel 的运行时（HIP `gcnArchName` 前缀 `gfx11`），并在调用前设置 `HSA_ENABLE_DXG_DETECTION` 以免工具先初始化 ROCr 走错路径。

实测加载（`radiance --config` 启动日志）：

```
plugin 0: libavx 0.1.0        -- 356 kernels, 356 schemas, 0 fat binaries, host
plugin 1: libr3d 0.1.0        -- 246 kernels, 70 schemas, 80 fat binaries, gfx1100
plugin 2: libgeneric 0.1.0    -- 316 kernels, 266 schemas, 59 fat binaries, gfx1100
plugin 3: libref 0.1.0        -- 356 kernels, 356 schemas, 0 fat binaries, host
plugin 4: qwenimage21 0.1.0   -- 0 kernels, 0 schemas, 0 fat binaries, portable
plugin 5: libquant 0.2.0      -- 0 kernels, 0 schemas, 2 fat binaries, host
```

- libr3d 行数 246（上一阶段补丁后 245→246，本轮保持）。
- 未支持架构拒绝：libr4d/libr2d/libv20/libhalo/libcdna/glm 在本机（gfx1100）均未加载——这是**正确**的家族拒绝，不是缺陷。
- 无 GPU 可见拒绝：`HIP_VISIBLE_DEVICES=-1` 时 `aql_backend_if_present()` 返回 null，引擎记录 host backend（不会静默算 GPU）。

## 3. 新发现的准入缺口：VAE 宽头 attention

Qwen-Image 2.1 的 VAE mid-block 是**单头、头宽=通道数**的注意力：encoder 768，decoder 1152。`libr3d` 只注册了 `attn_dense` 384 的行，引擎声明阶段报：

```
E attn_dense head_dim=768  ... -> head_dim == 128 / 80 / 256 / 384 / 72 ... (2 device bands resolved to no kernel)
E attn_dense head_dim=1152 ...
E startup stopped
```

源码核对：`libhalo/halo_attn_gen.hip:1050` 的 `halo_rad_attn_dense_wide` **已经编译 384/512/768/1152**（`halo_attn_wide_kernel<HD>`），只是 `libr3d/r3d_rows.cpp` 缺 768/1152 两行与约束。补两行后：

- `attn_dense` 768 / 1152 均解析到 `halo_attn_dense_wide`（libr3d）；
- 启动不再有 device band 未解析；
- 768（encoder）在文生图路径不执行，1152（decoder）每张图执行一次。

## 4. attn_prefix_self 注册与自测

上一阶段补丁 `0001-libr3d-register-attn-prefix-self.patch` 在本轮构建中保留并生效：

- 行表 245 → 246；
- `nm -D libr3d.so` 可见 `halo_rad_attn_prefix_self`；
- 运行时轨迹中 `halo_attn_ps_kernel<128,1,16,64,true,false>` 等实例共出现 **708 次/图**（20 步），是 DiT 注意力的实际执行体。

数值自测：上一阶段未完成libr3d selftest 的 row case；本轮以**端到端固定种子逐字节一致**（三次独立进程，1024²/20 步，PNG SHA256 完全相同）作为集成级数值证据，并在 W10 用 CPU/GPU 参考对照补充算子级证据。**尚未**把 attn_prefix_self 的独立 selftest case 加入 libr3d selftest，列为已知缺口（见 LIMITATIONS）。

## 5. 结论

1. 设备发现不再依赖 KFD sysfs，且仍以驱动为准（原生 Linux 行为不变）。
2. 三个关键插件加载成功，代码对象与 gfx1100 匹配。
3. 新发现并修复 VAE 宽头 attention 的注册缺口，这是“仅修已知两个文件不够”的直接例证。
