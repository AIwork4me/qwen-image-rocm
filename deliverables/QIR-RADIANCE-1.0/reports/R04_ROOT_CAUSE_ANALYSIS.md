# R04 — RDNA3 缺失算子根因与最小修复：`attn_prefix_self`

日期：2026-12-11
状态：**注册缺口已修复（源码 + 构建 PASS）；数值正确性 NOT_RUN；引擎级验证 BLOCKED（R03 的 KFD 问题）**
补丁：`patches/0001-libr3d-register-attn-prefix-self.patch`

---

## 1. 根因（源码级）

Qwen-Image 2.1 的 DiT 去噪注意力使用 `attn_prefix_self`（`arch/qwenimage21/qwenimage21.cpp`，`RAD_OP(b, "attn_prefix_self", ...)`）。在 Radiance 2.9.0 中：

| 层 | 状态 |
|---|---|
| gfx11 kernel | **已实现**：`libhalo/halo_attn_gen.hip` 的 `halo_rad_attn_prefix_self` |
| 编译产物 | **已编入 libr3d**：`libr3d/CMakeLists.txt` 第 190 行把 `../libhalo/halo_attn_gen.hip` 加入 `R3D_SRC` |
| 导出符号 | **存在**：`nm -D libr3d.so` → `T halo_rad_attn_prefix_self` |
| Kernel row | **缺失**：`libr3d/r3d_rows.cpp` 中没有 `"attn_prefix_self"` 的 `RadKernelInfo` |
| libgeneric | 也没有该 row |
| 结果 | gfx11 上 selector 只能落到 `libavx`（CPU），而不是 libr3d |

因此根因分类是 **Kernel 未注册（registration gap）**，不是“Kernel 未实现”，也不是 RDNA4 指令依赖。

---

## 2. 最小补丁

补丁只做三件事，均在 `libr3d` 内：

1. `r3d_plugin.h`：声明 `int halo_rad_attn_prefix_self(const RadArgs*, RadStream);`
2. `r3d_rows.cpp`：增加 `cAttnPrefixSelf` 约束（head_dim 128、gqa ≤ 8、block_size 16、q/kv bf16）；
3. `r3d_rows.cpp`：增加 row
   `ROW_DEV_NOTUNE("attn_prefix_self_h128_bf16", "attn_prefix_self", "attn", ..., halo_rad_attn_prefix_self)`。

没有修改 kernel 实现、没有改 ABI、没有改 numeics、没有引入 RDNA4 代码。

补丁文件：`patches/0001-libr3d-register-attn-prefix-self.patch`（48 行，含上下文）。

---

## 3. 构建验证

```bash
cmake --build build -j4 --target libr3d
```

结果：`[40/40] Linking HIP shared module radiance_home/kernels/libr3d.so`，无 error。

selftest 行表：
```
before: == rows: 245, schemas: 69
after : == rows: 246, schemas: 70
after : attn_prefix_self_h128_bf16   attn_prefix_self   attn
```

导出符号：
```
00000000028f6af0 T halo_rad_attn_prefix_self
000000000277e4e0 T rad_plugin_uses_generic
```

证据：`evidence/R04/row_registration_evidence.txt`。

---

## 4. 数值正确性：NOT_RUN，不冒充 PASS

为什么没有给出 Max Abs Error / RMSE / Cosine Similarity：

1. **引擎级**：Radiance 在 WSL2 上于 AQL init 处 abort（R03），到不了 declare/dispatch，无法产生该算子的真实运行轨迹。
2. **库级**：`r3d_selftest` 的 `--case attn_prefix_self_h128_bf16` 返回
   `skip no operand description, so no buffers to build`。
   原因是 libr3d 的 selftest 没有为这个 row 写 case builder（libhalo 的 selftest 有，但它绑定 gfx1151 库）。
3. 写一个独立的 `RadArgs` 数值 harness 需要构造 paged KV cache、block_table、seqused、cu_seqlens、prefix 长度与可选 i8/fp8 路径；这是可行的，但在没有引擎级对照、也没有原生 Linux 的条件下，其结论无法完成 G3 的产品级闭环。

因此 R04 的 `NUMERICALLY_VERIFIED` = **NOT_RUN**。补丁只能称为“已注册、已编译、符号存在”，不能称为“已数值验证”。

### 4.1 需要补的测试（后续）

- 在 libr3d selftest 中增加 `attn_prefix_self` 的 case builder（可移植 libhalo 的 `attn_prefix_self` case）；
- 覆盖：无 prefix / 有 prefix、causal / 非 causal、gqa 1/2/4/8、block 16、非对齐 q_len、bf16；
- 可选：`qk="i8"` 与 `pv="fp8"` 路径；
- 对照：libref 的 `attn_prefix_self`，指标 max_abs / max_rel / RMSE / cosine / 位级一致；
- 阈值按 bf16 attention 的统计特性冻结，不能用一个宽松阈值掩盖问题；
- 在原生 Linux + gfx1100 上重复。

---

## 5. 风险

| 风险 | 说明 |
|---|---|
| 内核来自 libhalo（gfx1151） | 使用 gfx11 wave32，理论上 gfx1100 可执行；但 LDS/occupancy/频率不同，性能与边界行为未验证 |
| block_size 固定 16 | 如果 Qwen-Image 插件/引擎使用不同的 paged block，row 不会匹配；需要与 KV group 默认值核对 |
| i8 Q.K / fp8 P.V | row 的 bf16 约束只覆盖 bf16；IQ8R 的 int8 Q.K 形式在同一 kernel 内，但约束未显式限制 `qk`，需在数值测试中覆盖 |
| 引擎 KFD 阻塞 | 即使 row 正确，WSL2 仍无法运行引擎；不能在 WSL 上宣称该修复带来端到端收益 |

---

## 6. 上游 PR 准备

建议上游分支：`libr3d/register-attn-prefix-self`。

PR 标题：
`libr3d: register attn_prefix_self on gfx11`

PR 描述要点：
- `halo_rad_attn_prefix_self` 已由 `libr3d/CMakeLists.txt` 编译进 libr3d，但没有 row；
- Qwen-Image 2.1 的 DiT 因此在 gfx11 上回退 libavx；
- 本补丁只加声明、约束和 row；
- 建议上游补充 selftest case，并在 gfx1100/gfx1151 上跑数值。

本轮没有可用的 GitHub 推送凭据/分支，因此只交付 patch 与 PR 文本，不伪造 PR 地址。

---

## 7. 结论

- `attn_prefix_self` 的 P0 缺口是**注册缺口**，不是内核缺失；
- 最小补丁可编译、可加载、行表 +1；
- 但“Radiance 能否在 7900 XTX 上完整 GPU 生成”仍被 R03 的 KFD 平台问题阻塞；
- 该补丁是**必要但不充分**条件，必须与原生 Linux 验证一起才能进入产品。
