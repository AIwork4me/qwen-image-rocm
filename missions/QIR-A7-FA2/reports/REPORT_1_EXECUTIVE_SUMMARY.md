# Report 1 — Executive Summary (QIR-A7-FA2)

## 直接回答:A7 到底能不能打败真正的 FlashAttention?

**在 RX 7900 XTX(WSL2/ROCm10.2)上,面对真实运行的公开 FlashAttention:A7 没有获胜。**

- **最强公开竞争对手 = 官方 Triton AMD FlashAttention-2**(Dao-AILab/ROCm
  flash-attention 2.8.4,triton 后端,AITER dao_ai 内核,自带 gfx1100 调优分支)。
- **A7 STRICT:四个产品工作点全部 PRACTICALLY_BEHIND**(慢 12–26%,几何均值
  0.828×,CI95 全部低于 0.95 等效下限)。
- **A7 PERF:未翻盘**——BDU 落后 17%、BDA 落后 12%、UPL 实用等效、RLG 边缘
  不定(geo 0.914×)。
- A7 完胜的唯一公开实现是 FA05(Repeerc RDNA3 rocwmma,1.9–2.1×),但该实现
  **未通过预注册数值门禁**(rel_l2 1.3–1.8e-2 > 0.01,41–55% 元素超出 1-ULP
  RMS-floor 界),按规则不得授予合格冠军。
- PyTorch 官方 SDPA Flash 路径(FA03 AOTriton/FA04 CK)在本机 wheel 上
  **根本无法执行**(运行时 16/16 InvalidImage/NoKernel + 二进制与 wheel RECORD
  证据链:声称支持 gfx1100 但未附带 gfx1100 fmha 代码对象)。
- FA01(官方 CK 后端)构建尝试被 CK develop 例程与本地 ROCm 10.2 头版本错位
  阻塞,全过程留档(BUILD_BLOCKED,非性能性结论)。

## 领先/落后明细(operator 级,5 进程×30 迭代,ms)

| 工作点 | A7 STRICT | A7 PERF | FA02 Triton(官方) | FA05* | 冠军 |
|---|---|---|---|---|---|
| 1024²(BDU) | 5.660 | 5.094 | **4.210** | 9.464 | FA02 |
| 1920×1088(UPL) | 20.070 | 18.236 | **17.928** | 41.255 | FA02 |
| 1536×2048(BDA) | 46.166 | 42.978 | **37.868** | 87.697 | FA02 |
| 2752×1536(RLG) | 90.267 | 79.637 | **77.673** | 175.621 | FA02 |

*FA05 质量不合格,列示仅供参考。

## 显存、块级与适用范围
- 所有后端显存占用同量级(无显著显存代价差异;分块注意力域,峰值 <8GiB)。
- 真实权重 block-0 重放:A7 与 FA02 的整块差异被 Amdahl 稀释至数个百分点
  (注意力子图占比 40–55%)。
- 结论范围:WSL2 + ROCm 10.2 wheel 栈、D2 确定性语料、单算子/单块重放;
  不含 Native Linux、完整生图与 F0 对比(后者仍 BLOCKED_BY_ASSET_ACCESS)。

## 是否值得继续研发?
**值得,但方向改变**:A7 的纯内核在最长序列(RLG)已比 FA02 内核快 ~8%,
输在 operator 级的 BHSD↔产品布局转换;下一阶段应做 BSHD 原生输入与
kernel-only 差距的针对性优化(T8 方向),而非继续 tile 调参。
同时官方 Triton FA2 应列为产品侧候选(见 Report 8)。
