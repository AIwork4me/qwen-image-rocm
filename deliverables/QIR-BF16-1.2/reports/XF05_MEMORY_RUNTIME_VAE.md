# XF05 — S10 显存/运行时与独立 VAE（QIR-BF16-1.2-M2 状态）

**日期**: 2026-12-12　**状态**: 继承 1.2 基线任务纪律；VAE 独立进程/显存隔离维持

## 显存/运行时

- Memory Arena / Persistent Workspace / HIP Graph / Static Subgraph：**未投入**
  （无证据表明当前微基准域 runtime 是瓶颈——AQ03 显示内核时间占比健康；
  任务书"只有真实性能证据才投入重度 runtime 优化"红线遵守）；
- Tensor 生命周期纪律在 bench 协议中已固化（形状间 free+empty_cache）。

## VAE

- **WSDL2 死亡域纪律维持**：满驻留 DiT + 采样后 VAE 解码组合绝对禁止
  （host-gpu-hang-risk 记忆，三次硬挂取证）；
- VAE 独立算子研究（Conv2D/3D NHWC、MIOpen 10.2、Decoder buffer 复用）：NOT_RUN；
  全部 VAE 验证只能在 Native Linux 或显存上界明确的最小算子域执行；
- 本机安全域结论不变：微基准 ≤8GiB 全天零事故（E0001–E0012 十二实验复核）。

```
MEMORY_OPTIMIZATION_GATE = NOT_RUN（按红线不预投入）
VAE：SAFETY_HOLD（死亡域纪律优先，Native Linux 侧执行）
```
