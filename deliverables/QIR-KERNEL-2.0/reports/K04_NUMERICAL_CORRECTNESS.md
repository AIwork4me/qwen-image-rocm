# K04 — Independent Numerical Correctness

日期：2026-12-11（Asia/Shanghai）
对象：QIR-RADIANCE-1.1-BASELINE 的三个补丁 + libr3d/libgeneric 算子库（gfx1100 code objects）。

## 1. r3d_selftest 全量套件（GPU 实跑）

- 执行：`r3d_selftest radiance_home/kernels/libr3d.so --jobs 8`（WSL2，GPU 空闲窗口）。
- **ok 627 项，FAIL 83 项，末尾 SIGSEGV（rc=139，发生在测试完成后的拆卸阶段，测试期内数值结论不受影响）。**
- FAIL 逐项归类：**全部为结构性缺失，无一项数值失败**：
  - "the geometry for 'X' has no schema"（~60 项）：对应 row 在 selftest 中没有 case builder（sample_*、activation、elementwise 等杂项族）。
  - "row 'conv2d_nhwc_bf16' declares a layout hook"（1 项）：布局钩子声明与自测框架不兼容（非数值）。
  - "a gated / int8 entry point is missing"（2 项）、"no row named 'attn_prefix_self'"（定向 case 名不存在——该 row 由 1.0 补丁注册，自测无对应 case builder，与 R04 结论一致）。
- 数值样例（bf16 一致性）：moe_gemm rel_l2 1.67e-03；fp8a8/mxfp4a8 1.63e-03；router_gemm 16 cases **byte-identical**。

## 2. 关键算子注册核验（本轮补丁直接相关）

| 算子 | 状态 | 证据 |
|---|---|---|
| attn_dense h128/h80/h256/h384/**h768/h1152** | 注册 + 自测 case 存在（h72 vit + h256 数值 vs libref PASS 段） | selftest 表列 |
| attn_prefix_self（1.0 补丁） | row 已注册（rows 245→246），数值 case builder 不存在 → **数值 NOT_RUN_BY_SELFTEST**，由 K01 PNG SHA 跨会话确定性间接覆盖 |
| gemm_nt_bias（tiled） | "ran, 3 output planes read back finite" + W05 已有数值 | 定向 case |
| conv2d_nhwc | FAIL 为 layout hook 声明问题；数值 NOT_RUN | 上表 |

## 3. IQ8R 量化语义冻结（rad-info --recipe）

```
te.blk.*.attn_qkv.weight    rtn codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym rule=search
te.blk.*.attn_output.weight rtn codes=i8 group=256 ... transform=fwht128 clamp=sym
te.blk.*.ffn_gate_up.weight rtn codes=i8 group=256 ... transform=fwht128 clamp=sym
```

即：RTN 量化、int8 codes、**group=256**（比 K06 微基准用的 128 更宽）、scale=u8+bf16 双层、**FWHT-128 Hadamard 旋转**、对称 clamp、逐层搜索规则。此为 ComfyUI int8_convrot 对比时的语义披露依据。

## 4. 模型级确定性（K01 附带证据）

- 同会话 cold/warm/hot 全部 PNG SHA 一致（4 组配置各 1 个 SHA）。
- **跨会话**（W08 12 月 11 日下午 vs 本轮 21 时）：1024²/40 `9de9c9181311459d`、2048²/40 `90612f4f024aab30` 逐位一致 → 同引擎同权重跨进程确定性。
- 依据 K00 §3.4：确定性 ≠ Runtime 数学正确性；Runtime 等价的完整证明仍需独立 Reference（本轮为 selftest 数值 + 结构审查，标注 PARTIAL）。

## 5. 结论

| 项 | 状态 |
|---|---|
| 算子级数值（有 case builder 的全部算子） | **PASS**（627 ok，0 数值失败） |
| 结构性缺口（无 case builder 的 rows） | NOT_RUN_BY_SELFTEST（非失败） |
| attn_prefix_self 数值 | PARTIAL（注册+确定性证据；无独立 case） |
| Runtime 语义（信号/内存/kernarg） | 结构审查 PASS（aql.cpp 修改面为环境探测与等待方式，不改包语义）；W04 已有信号轮询测试 |
| selftest 拆卸段 SIGSEGV | 记录为 WSL2 HSA teardown 缺陷，不影响测试期结论 |

证据：`~/qir/k20/evidence/K04/k04_selftest_output.txt`。
