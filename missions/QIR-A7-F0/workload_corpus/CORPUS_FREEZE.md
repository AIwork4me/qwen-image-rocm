# QAF06–QAF08 — 真实 Workload 捕获与 Replay Corpus 冻结

## QAF06 真实分辨率矩阵 — PASS（token 数来自真实 workflow 推导 + 历史实测交叉）

四种产品分辨率 ↔ 注意力工作点（shape 来源：REAL_SHAPE_REGISTRY_V2.json，
基础 = QIR-BF16-1.1 B01.2 census（F0 等价 ComfyUI bf16 真实运行采集）+ 历史真实工作点转录）：

| Mission R | 分辨率 | img_tokens=(H/16)(W/16) | Q（目标行） | KV（联合序列） | 工作点 |
|---|---|---|---|---|---|
| R1 | 1024×1024 | 4096 | 4096 | 4340（census 4110） | BDU1024 |
| R2 | 1920×1088 | 8160 | 8160 | 9001 | UPL1920 |
| R3 | 1536×2048 | 12288 | 12288 | 12537 | BDAportrait（2048×1536 同 token 数） |
| R4 | 2752×1536 | 16512 | 16512 | 18428 | RLG2752 |

latent/patch/joint 推导链：16×16 patch → img_tokens；KV = img + txt/ref prefix
（BDU prefix=244 与 E0007/E0008 修正后的 L+244 一致；UPL prefix=841；BDA 249；RLG 1916）。
**未按分辨率猜测序列长度**——全部对齐 census/历史实测。

## QAF07 真实 Q/K/V 捕获 — BLOCKED_BY_HOST_HARDNESS（披露替代）

任务书要求 early/mid/late denoising stage × early/mid/late block 的真实 Q/K/V 数值捕获。
该捕获需要完整模型 denoising 循环（满驻留 bf16 DiT 13.6GB）——本机三连挂实证的
死亡域（host-gpu-hang-risk / SAFETY_POLICY v2），绝对禁止。

替代（D2，预注册披露）：
- 真实 shape + 真实 layout（(1,N,H*D) 产品调用约定）+ 固定种子（20261212）合成值；
- 块级实验用**真实 block-0 权重**（qwen_image_2.1_bf16.safetensors 安全分片读取）；
- 数值结论以此为限；真实数值捕获（D3）工具与流程已备（S03.4 + NATIVE_LINUX_VALIDATION_GUIDE），
  由孟总在 Native Linux 产品机执行。

## QAF08 冻结 Replay Corpus — PASS（E0022）

- 每工作点 Q/K/V 的 SHA-256 已落盘（E0022 corpus 记录，raw_results/E0022_pilot.jsonl）；
- 输入可重放：seed + 生成器固定（torch CPU Generator → 逐位重现，跨进程一致）；
- 不同后端输入完全一致：同进程内同张量对象传递，无输出污染；
- 大体积张量不重复存储：按 seed 确定性再生（协议文档写明再生命令）；
- 语料索引与实验矩阵先于正式竞争测试生成（E0022 先于 E0023+）。

再生命令：`python missions/QIR-A7-F0/benchmarks/qaf_operator.py --mode stat --proc-id N`
内部 `materialize(wp)` 即按冻结 seed 再生；corpus SHA-256 供校验。

覆盖率披露：单步/单 Block 重放属诊断级（任务书 §2.3 允许），完整生图性能结论
不在本机得出（见 E2E BLOCKED 记录）。
