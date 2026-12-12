# FINAL_EXECUTIVE_SUMMARY_CN — QIR-BF16-1.2-FINAL（孟总 12 问）

日期：2026-12-12　范围：F00–F16 全量收官（E0001–E0021，继承 M2 基线 bf9ef06）

## 一句话

保持 BF16 原始精度与数值语义、在你的 RX 7900 XTX / ROCm 10.2 上：**最有效的加速 = 把公开实现的
注意力换成 A7 自研 Triton Flash Attention**——块级 1.14×→1.53×（分辨率越高收益越大），注意力算子级
2.13×→2.42×。**第二名是它自己的 PERF 变体；没有第三名**——其余 16 个候选方向经真实实验全部为
负结果、块级无收益或不适用。我们不凑数。

## 12 问

| # | 问 | 答 |
|---|---|---|
| 1 | 最快能快多少？ | 块（真实权重单 DiT Block）：1024² 1.14×→2752×1536 **1.53×**（STRICT）；PERF 1.11→1.58×。注意力算子级 2.13–2.62×。五进程配对统计见 E0020（CI 见 F13 报告）。 |
| 2 | 和什么基线比？ | **R0 = 公开 ComfyUI 0.43.0 (b5a4321) 默认实现**（本机 flash/xformers 不可用 → sub_quad 为真实默认；R0 测量偏保守）。同机同栈同形状同种子。F0 未参与比分母（私有不可得）。 |
| 3 | 为什么快？ | 分块在线 softmax Triton 内核 + 软件流水（stages=3，−32%）+ exp2 折叠 + 免边界掩码主循环；公开默认路径是逐查询块的 baddbmm/softmax/bmm 串联，无法填满 gfx1100。 |
| 4 | 数值安全吗？ | A7 与公开实现均为"bf16 输入/fp32 统计累加/bf16 P"舍入族；STRICT 与自研 v1 **逐位一致**；相对公开参考为 E2（块输出 rel2 1.7–2.1e-2，属两个合法 bf16 实现的正常差异，零 NaN/Inf，确定性复验通过）。**不是**对 F0 的逐位一致——那需要你侧 Native Linux 验收。 |
| 5 | 哪些负结果？ | GEMM 全线（rocBLAS 已最优，M2 "+12%" 系冷启动假象已修正）；Packed QKV（产品分辨率零/负收益）；Radiance 原生 GEMM（慢 2.1–2.8×，已直接执行实证）；Triton GEMM（≤0.53×）；FFN 融合（块级 0.5%）；torch.compile（本栈崩溃，证据在案）；prefix cache/AdaLN（公开实现已内建）。 |
| 6 | 组合后多少？ | 最佳组合 = A7 单件（1.14–1.53×/1.11–1.58×）；packed 组合无超额（E0018 R6≈R2）；HIP Graph 边缘 +3–7%（静态形状约束）。 |
| 7 | 显存代价？ | 0 额外 workspace；组件零驻留增量（替换型内核）。 |
| 8 | 怎么用？ | `release/install.sh` → `doctor.sh` → `validate.sh` → 产品内 1 行 dispatcher 插入（fallback=原路径，默认关）。见 QUICK_START_5MIN_CN.md。 |
| 9 | 生产能开吗？ | 现在：RESEARCH_PASS / READY_FOR_CUSTOMER_NATIVE_VALIDATION。PRODUCTION 模式内置四类准入记录+环境身份+内核哈希门禁——**你的 Native Linux 验收（N01–N05 + f0ab）通过后才能开**。 |
| 10 | Radiance 值多少？ | 技术迁移价值 = 方法论（软件流水/WMMA f32 累加/资源静态否决）；直接复用价值 = 负（原生内核更慢且注意力 ABI 不匹配 DiT）。7.2.4 编译产物在 10.2 运行时可直接执行（已证）。 |
| 11 | 剩什么在你那边？ | ① F0 源码授权或 `native_linux_benchmark.sh f0ab` 自测；② Native Linux N01–N05；③ 三分辨率 D3 采集；④ 盲评。 |
| 12 | 机器还安全吗？ | E0001–E0021 全程监督器域内（≤8GiB 预算、零满驻留、零 VAE 组合），今日零新增硬挂（13:40 后 Windows 事件日志干净）；收尾已确认无残留进程、显存回收。 |

## 组件准入表

| 组件 | 位置 | 准入 |
|---|---|---|
| A7 v2 attention（含 STRICT/PERF/registry/守卫/验收/回滚） | `product/attention/a7_v2/` | RESEARCH_PASS + PORTABLE_COMPONENT_VALIDATED + READY_FOR_CUSTOMER_NATIVE_VALIDATION |
| Native Linux 验收套件（F0 可注入、全有界参考） | `release/native_linux/` | 交付待跑 |
| TunableOp DB（小形状微收益，可选） | `product/tuning_database/` | 可选件（E2 注意） |
