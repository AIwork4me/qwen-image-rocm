# K00 — Research Baseline Recovery & Evidence Freeze

日期：2026-12-11（Asia/Shanghai）
冻结标签：**QIR-RADIANCE-1.1-BASELINE**

## 1. 基线身份核验（执行时实测）

| 项 | 值 | 来源 |
|---|---|---|
| Git HEAD（任务起点） | `3c27fc0` = `docs(qir-radiance-1.1): add W08 performance report` | git log 实测 |
| 任务分支 | `mission/qir-kernel-2.0-overnight-closure`（自 `3c27fc0` 创建，未合并 main） | git 实测 |
| PR #23 | QIR-RADIANCE-1.0，Draft，OPEN | 上轮交付记录 |
| PR #24 | QIR-RADIANCE-1.1，Draft，OPEN | 上轮交付记录 |
| 上游 Radiance | 2.9.0，upstream commit `acd90986` | R01/W00 审计 |
| Radiance 二进制 | 337,721,480 B，SHA256 `d46f1d0affab11aeadcdf13afad57189352565017eaf25a98c1c0262a7f71e3e` | 本轮实测 |
| libr3d.so | 46,762,904 B，SHA256 `b401072fdd7c07424a636a346dc6a5ccf9f7c87696a41e2e693265c6a8af0630` | 本轮实测 |
| libgeneric.so | 14,850,016 B，SHA256 `849d082b30c05f0d6101f2aa49fbdeaebba86e4a21f91aea74c8953e12e76269` | 本轮实测 |
| GPU Code Objects | radiance_home/kernels/ 下 `*.hipv4-amdgcn-amd-amdhsa--gfx1100` 版本化 bundle（libr3d/libgeneric/libavx 等，含 host 回退变体） | 本轮实测 |
| 模型 | `qwen-image-2.1-iq8r.rad` 17,324,531,712 B，SHA256 `99656ced8317b6dcecddeee2c14c3400c80105cb894ac1e05aec94ca215a7dfb` — 与任务书给定值逐位一致，revision `6f3ec954` | 本轮重算 |
| GPU | AMD Radeon RX 7900 XTX，gfx1100，物理显存 24,536 MiB | rocminfo 实测 |
| Runtime | ROCm 7.2.4（HIP 7.2.53211）+ ROCDXG 1.2.2，ROCR/HSA AQL，WSL2 内核 6.18.58.1-microsoft-standard | 本轮实测 |

## 2. 当前生效的三个 Runtime/注册补丁（相对上游 acd90986）

1. `0001-libr3d-register-attn-prefix-self.patch` — 补注册缺口（rows 245→246）。
2. `0002-aql-wsl2-rocr-backend.patch` — AQL 后端 WSL2/ROCDXG 化：DXG 检测引导、无 KFD 容错、VRAM 可写性实测（WSL 将 VRAM 映射为 `---p` → 选用 pinned-host kernarg）、信号轮询等待、`RADIANCE_AQL_TRACE` 证据钩子。
3. `0003-libr3d-cross-platform-discovery-and-wide-attn.patch` — 无 KFD sysfs 时以 HIP `gcnArchName` 做能力探测；注册 `attn_dense` head_dim 768/1152（VAE mid-block）。

补丁源文件：`deliverables/QIR-RADIANCE-1.1/patches/`（本轮未修改，树上核验一致）。

## 3. 历史数据重核与口径修正

### 3.1 20 steps 历史数据 — 降级为 HISTORICAL_DIAGNOSTIC_ONLY

W08 全部 20-steps 单元格（1024² cold p50 18.429 s 等）自本轮起标记 **HISTORICAL_DIAGNOSTIC_ONLY**，不得作为正式性能结论或与 ComfyUI 25/40 对比。

### 3.2 40 steps 历史参考（W08，待本轮 K01 重测替换）

| 配置 | W08 p50 | n | 本轮处置 |
|---|---:|---:|---|
| 1024²/40 hot | 36.684 s | 8 | 以 K01 实测重跑为准 |
| 2048²/40 hot | 209.056 s | 2 | 以 K01 实测重跑为准（n=2 样本不足） |

### 3.3 显存口径修正

- 原报告"24.05–24.14 GiB"系 MiB 数值误标 GiB。正确表述：**峰值驻留 24,067–24,138 MiB ≈ 23.50–23.57 GiB**（W08 各单元格 vram_free_min 反推：24,536 − 398…469）。
- 口径统一规则（本轮全部报告遵循）：
  - **Physical Dedicated VRAM**：24,536 MiB（rocminfo Pool Size）。
  - **Resident（常驻）**：引擎自报 22.25–22.49 GiB（启动日志 "holding X GiB a card"）。
  - **Peak（峰值推算）**：24,536 − 采样最低剩余。采样频率 1 Hz，可能低估瞬时峰值，标注为下界。
  - **Host RSS**：/proc/PID/status VmRSS 峰值。
  - MiB/GiB 一律二进制换算（1 GiB = 1,024 MiB），首次出现时标注单位制。

### 3.4 确定性 ≠ Runtime 等价

四次独立进程 PNG SHA256 一致仅证明**同路径确定性**，不构成 Runtime 数学正确性证明。Runtime 等价需 K04 独立 Reference 测试。本轮将 PNG SHA 一致性仅记为 DETERMINISM_SAME_PATH。

### 3.5 Dispatch 计数口径

- 8,668：单张图（1024²/20，n=1）请求范围内的 direct dispatch 数。
- 10,032：整会话（含首图前探测/多请求累计）的 dispatch 数。
- 二者**禁止混用或互相替代**。K03 将以 `RADIANCE_AQL_TRACE` 在固定单请求边界内重新计量，并区分 direct dispatch / copy kernel / host fallback。

### 3.6 统计口径冻结（先于 K01 正式测试）

- **p50**：偶数样本取第 n/2 与 n/2+1 个次序统计量的算术平均（线性插值）；奇数取中位。min/max/stdev（样本，n−1）同 W08。
- **cold**：独立新进程，进程启动→health 就绪→首个请求完成；模型加载时间（引擎日志 "loaded on card(s) 0 in X s"）单独记录，不并入请求耗时。
- **warm**：cold 后同进程紧接着的请求（模型常驻，无重加载）。
- **hot**：同进程稳态连续请求。
- **首请求耗时**（模型常驻后）与**进程启动到首图总耗时**分开报告。

### 3.7 历史样本量对账

PR 正文、完整报告（W08）与原始账本（bench_raw.csv）样本数已核对：B01 3/2/10、B02 3/2/8、B03 1/0/2、B04 0/0/2（cold/warm/hot）。PR 正文引用的 18.07 s/102.59 s 为 20-steps cold 首图，属诊断数据，见 3.1 降级。

## 4. 环境限制（不可变更项）

- 本机无原生 Linux + RX 7900 XTX；全部物理实测在 WSL2 上完成，**不得标记为原生 Linux 实测结果**。
- WSL2 无 `/dev/kfd`、无 KFD sysfs、无 SDMA copy lane（copy 走 copy kernel）、host 等待为信号轮询 — 这些既是限制也是 1.1 补丁的修改对象。
- `rocm-smi` 在 WSL 下不可用（amdgpu 未加载），时钟/温度/功耗 UNAVAILABLE。

## 5. 冻结声明

以上基线在本轮 K01–K11 中作为 R0（Frozen Radiance）对照。任何源码改动必须另建 R1 并通过 K04 数值验证后才能进入性能对比。

证据：`~/qir/k20/evidence/K00/baseline_freeze.txt`（WSL 侧原始输出，随交付复制）。
