# R05 — Radiance 端到端性能基准（冻结矩阵）

日期：2026-12-11
状态：**NOT_RUN（全部 B01–B08）**
原因：Radiance 引擎在 WSL2 上无法启动（`/dev/kfd` 缺失，见 R03）；没有一次引擎级 GPU 生成，因此没有任何可报告的延迟、显存或吞吐数字。

---

## 1. 冻结矩阵与执行状态

| ID | 分辨率 | Steps | 模型 | 状态 | 说明 |
|---|---|---:|---|---|---|
| B01 | 1024×1024 | 20 | FP8 | **UNSUPPORTED** | 2.9.0 拒绝 legacy block-FP8 容器；且引擎无法启动 |
| B02 | 1024×1024 | 40 | FP8 | **UNSUPPORTED** | 同上 |
| B03 | 2048×2048 | 20 | FP8 | **UNSUPPORTED** | 同上 |
| B04 | 2048×2048 | 40 | FP8 | **UNSUPPORTED** | 同上 |
| B05 | 1024×1024 | 20 | IQ8R | **NOT_RUN** | 容器已就绪；引擎 AQL 阻塞 |
| B06 | 1024×1024 | 40 | IQ8R | **NOT_RUN** | 同上 |
| B07 | 2048×2048 | 20 | IQ8R | **NOT_RUN** | 同上；24 GB 显存是否足够也未验证 |
| B08 | 2048×2048 | 40 | IQ8R | **NOT_RUN** | 同上 |

没有把任何配置偷偷改成更低分辨率、更少步数或不同 CFG；没有用 CPU 结果代替 GPU。

---

## 2. 计划中的冻结协议（未执行）

以下参数本应在首次运行前冻结；本轮只登记，不产生数据：

- Batch size = 1；
- 固定 Prompt（中文/英文各一条，另冻结 24 条评测集，见 R07）；
- 固定 Seed（例如 42，评测集每 Prompt 3 个 Seed）；
- 固定 CFG / true_cfg_scale（Qwen-Image 2.1 默认；不以降 CFG 换速度）；
- 固定 Scheduler（FlowMatchEulerDiscreteScheduler，容器 metadata 已确认）；
- 固定模型 revision `6f3ec954`，SHA256 `99656ced…`；
- 固定 GPU：RX 7900 XTX gfx1100，驱动 32.0.32029.2010；
- 冷启动：每个配置 3 次独立冷进程；
- 热运行：2 次预热 + 10 次计时；
- 失败/OOM/超时全部入账。

---

## 3. 已获得的“非引擎”资源数据（仅作上下文）

| 项 | 值 | 来源 |
|---|---|---|
| 容器大小 | 16.13 GiB（17,324,531,712 B） | rad-info / sha256 |
| GPU 总显存 | 24,536 MiB | HIP props |
| 测试前空闲显存 | 23,354 MiB | hipMemGetInfo |
| H2D/D2H 带宽 | 10.92 / 13.69 GB/s（256 MiB） | R00 |
| rocBLAS BF16 4096³ | 94.39 TFLOPS | R00 |
| rocBLAS FP16 4096³ | 92.24 TFLOPS | R00 |
| WSL 内存 | 15 GiB（默认） | free -h |
| 磁盘可用 | 956 GB | df -h |

这些数字**不是** Qwen-Image 生成延迟，不能用于回答“1024²/2048² 需要多少秒”。

---

## 4. 为什么不能给秒数

Qwen-Image 2.1 的生成链路是：

```
tokenize → Qwen3-VL-8B text encoder → 32×DiT blocks × steps → VAE decode → RGBA
```

其中每一步都需要引擎的 device backend 提交 kernel。Radiance 的 AQL backend 在 `init_devices()` 处 `open("/dev/kfd")` 失败并 `abort`，连模型加载都没有开始。因此：

- 没有 Text Encoder 延迟；
- 没有 DiT per-step 延迟；
- 没有 VAE decode 延迟；
- 没有首图/热运行延迟；
- 没有峰值显存；
- 没有 CPU fallback 计数。

用 R9700（gfx1201）的公开 10.5 s / 61 s 去推算 7900 XTX，是任务明确禁止的；本报告不做这种推算。

---

## 5. 需要什么才能执行 R05

按优先级：

1. **P0 平台**：原生 Linux + amdgpu 驱动（G7 环境），使 `/dev/kfd` 存在；
2. **P0 平台备选**：为 WSL 实现 HSA/HIP 设备后端（替换 AQL 的 KFD 依赖）；
3. **P1 注册**：应用 R04 的 `attn_prefix_self` row 补丁，避免 CPU fallback；
4. **P1 模型**：IQ8R 已就绪；FP8 需要 2.9.0 支持或改用旧引擎（不建议）；
5. **P2 显存**：2048² 需要实测；24 GB 可能不足，需记录 OOM 而不是降分辨率。

在这些条件满足前，R05 只能保持 NOT_RUN。

---

## 6. 结论

- 没有可报告的性能提升；
- 没有“Radiance 比 ComfyUI 快 N 倍”的结论；
- 任何此类数字都将违反 R05 的“先 GPU 执行、后性能声明”原则。
