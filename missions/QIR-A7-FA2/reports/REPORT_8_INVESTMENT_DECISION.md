# Report 8 — Research Investment Decision (FAC33-FAC35)

## Decision: **TARGETED_A7_OPTIMIZATION** (secondary: evaluate USE_OFFICIAL_FLASHATTENTION for product track)

## 依据
1. A7 的**纯内核已经领先**最强公开对手(长序列 8%,E0045-49 kernel-only 列),
   输掉的是 operator 级布局转换 —— 一个工程性、可定位、可修复的差距,
   不是算法性劣势。
2. A7 STRICT 的逐位锁定约束让它背负 ~9-18% 的数学路径成本 vs exp2 类
   快路径(两者数值质量同级,均为 rel_l2≈2.3e-3)。PERF 变体已证明能追到
   等效-边缘。产品路径应保留 STRICT(质量锚)与 PERF(速度)双轨。
3. 本机唯一可运行的官方 SDPA Flash 通道不存在(wheel 缺 gfx1100 fmha
   代码对象);官方 **Triton FA2 路线在 gfx1100 是真实、优质、更快的**,
   必须列为产品侧候选与后续 Native Linux 验证对象。
4. FA05 类 RDNA3 手写 WMMA 路线在 2026 年的 Triton 编译器面前无竞争力
   (2× 慢 + 质量不过门)——不建议投入。

## 具体行动建议(下一 mission 候选)
- **T8a(最高优先)**: A7 内核 BSHD 原生输入(stride 寻址,消除 permute/
  copy),目标 operator 级追平 FA02(UPL/RLG)并在 RLG 反超。
- T8b: 短序列(BDU 类)BLOCK_M 自适应调度研究。
- 产品侧: 在孟总 Native Linux 产品机上对 FA02(官方 Triton FA2)与
  A7-T8a 做同台复测;若 T8a 后 A7 仍落后,采纳 USE_OFFICIAL_
  FLASHATTENTION 为产品默认、A7 退役为研究资产。
- 不建议: 继续 tile 调参(收益 <2%)、RDNA3 手写 WMMA 新实现、
  在本机追求 FA01-CK(需与 CK develop 完整树联动构建,网络不可行)。

## 上游贡献机会(问题 6)
- 把 A7 的 stages=3/长序列调优经验反馈给 AITER dao_ai 的 gfx1100
  配置(RDNA 分支目前仅 BLOCK_N=64 单配置);
  本 mission 的 FA03/FA04 证据链(wheel 声称支持 gfx1100 但未附 fmha
  代码对象)值得作为一个 ROCm/PyTorch issue 报告。

## 不做 / 边界
- 本轮不执行 T8/T9 优化(Evaluation Before Implementation 已履行完毕)。
- WSL2 结果不能直接作为 Native Linux 产品准入证据;
  PRODUCTION_QUALIFIED 维持 withheld。
