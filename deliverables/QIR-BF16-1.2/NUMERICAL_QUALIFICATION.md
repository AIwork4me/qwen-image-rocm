# NUMERICAL_QUALIFICATION — FINAL（QIR-BF16-1.2-FINAL）

日期：2026-12-12　证据链：E0012（AQ06 继承）+ E0014/E0014b（GEMM）+ E0015（R0 注意力）+ E0016（Radiance）+ E0018（块级）

## 三层参考（F13.2 框架）

| 参考 | 定义 | 状态 |
|---|---|---|
| REF-MATH | 分块 fp32 在线 softmax oracle（有界，kv_chunk=1024） | 全程使用 |
| REF-BASE | R0 = 公开 ComfyUI 0.43.0 默认实现（本环境冻结） | **本轮建立**（E0015/E0018） |
| REF-CUSTOMER | 孟总 F0 | **NOT_RUN**（源码私有；f0ab 工具已备） |

## 数值等级终表（E0–E3 相对 REF-BASE）

| 组件/方案 | 等级 | 证据 |
|---|---|---|
| A7 STRICT（T4） | **E2**（算子级与自研 v1 逐位 100%；块级 vs R0 rel2 1.7–2.1e-2，bit ~8%） | E0015/E0018 |
| A7 PERF（T7） | E2（vs v1 0.135% 位差；块级同上量级） | E0012/E0018 |
| Packed QKV | E2（切片非逐位；块级 rel2 4.0–4.9e-3） | E0014/E0018 |
| TunableOp（换算法形状） | E2 | E0014 |
| hipBLASLt 路径 | E0（==default 逐位） | E0014 |
| Triton GEMM | E2（bit 99.7%+，rel2 1–2e-4） | E0017 |
| Radiance 原生 GEMM | E2（rel2 1.65e-3 vs fp32；bitwise 99.98% vs torch） | E0016 |
| FFN silu-mul 融合 | E2（bitwise 73.8%） | E0019 |
| HIP Graph replay | E0 级（重放确定性） | E0019 |

## 关键诚实声明

1. **"STRICT" 的参照系**：相对本项目 A7 v1 内核逐位一致（E0012 三因子透明性证明）；v1 相对公开参考
   本身是 E2（bit_eq_rate 0.6047 vs oracle）→ STRICT 相对产品参考同为 E2。**任何逐位一致的表述不得
   外推为"与孟总产品输出一致"**。
2. **对 D2 输入的逐位结论不外推未来输入**；全输入空间保证仅为"数学正确 + 同舍入族"。
3. 块级 rel2 放大（2.3e-3→~2e-2）为两个合法 bf16 实现差异经残差流/LN/FFN 的传播，属预期现象；
   与 oracle 的距离两实现等距（2.34 vs 2.37e-3）。
4. NaN/Inf：全部实验零 NaN/Inf；极端输入（×50/×1e-3/零行/秩-1/等值行）继承 AQ06 全过；
   确定性（同输入重复逐位）通过。
5. 降精度红线全程未触碰（无量化/近似注意力/剪枝/降步数/降分辨率）。
