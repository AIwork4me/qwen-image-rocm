# 原生 Linux 验证指南（G7，RX 7900 XTX）

日期：2026-12-11
用途：本包**唯一**能把 Decision C 升级为 A/B 的路径。WSL2 不能替代。

---

## 1. 目标机要求

| 项 | 要求 |
|---|---|
| OS | Ubuntu 24.04 LTS（与 WSL 同版本，减少变量） |
| GPU | AMD Radeon RX 7900 XTX，gfx1100，24 GB |
| 驱动 | amdgpu 内核驱动，支持 ROCm 7.2.x（或 10.1） |
| 固件 | Above 4G Decoding + Resizable BAR 开启 |
| 内存 | ≥ 32 GB（模型 16.13 GiB + 页缓存 + 编译） |
| 磁盘 | ≥ 100 GB |
| ROCm | 7.2.4（本包验证）或 10.1（上游 Docker 基准） |
| 网络 | repo.radeon.com、hf-mirror 可达 |

关键区别：原生 Linux 必须有 `/dev/kfd`。这是 Radiance AQL 后端的硬要求。

---

## 2. 环境验证（G7-0）

```bash
uname -a
ls -l /dev/kfd /dev/dri/renderD128
rocminfo | grep -A3 'Agent 2'
rocm-smi
dmesg | grep -i amdgpu | tail -20
```

验收：
- `/dev/kfd` 存在；
- `rocminfo` 显示 gfx1100 / RX 7900 XTX；
- `rocm-smi` 能读到温度/功耗/显存；
- 没有 `HSA_OVERRIDE_GFX_VERSION`。

记录：`nvidia-smi` 无意义；用 rocm-smi/pyinfo 保存原始输出。

---

## 3. 安装 ROCm（原生 Linux）

按 AMD 官方 quick start 安装 **完整 ROCm 7.2.4**（不是 WSL 的最小集），或者用上游 Docker 镜像 `rocm/dev-ubuntu-24.04:10.1.0-full`。

```bash
sudo apt-get install -y rocm
# 或按官方 repo 安装 hipcc/rocblas/hipblaslt/miopen 等
```

注意：
- 不需要 ROCDXG；
- 需要 amdgpu DKMS 或发行版内核驱动；
- 不要同时装 WSL 的 ROCDXG 包。

---

## 4. 构建 Radiance（应用补丁）

```bash
cd /opt/src
git clone https://codeberg.org/StillDeadcode/radiance.git
cd radiance
git checkout acd90986892f8c6da16342989a24fc4850191d2a
patch -p1 < <交付包>/patches/0001-libr3d-register-attn-prefix-self.patch

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_INSTALL_PREFIX=/opt/radiance \
  -DRAD_GPU_TARGETS=gfx1100 \
  -DRAD_WITH_HIP=ON \
  -DRAD_WITH_FFMPEG=ON \
  -DRAD_BUILD_TESTS=ON
cmake --build build -j$(nproc)
ctest --test-dir build -L '^fast$' --output-on-failure
cmake --install build
```

验收：
- 构建无 error；
- `libr3d.so` 有 gfx1100 bundle；
- `r3d_selftest --list` 显示 `attn_prefix_self_h128_bf16`（246 rows）。

---

## 5. 模型

```bash
mkdir -p /srv/models/rad && cd /srv/models/rad
aria2c -x8 -s8 -c -o qwen-image-2.1-iq8r.rad \
  https://hf-mirror.com/StillDeadcode/radiance-qwen-image-2.1-iq8r/resolve/main/qwen-image-2.1-iq8r.rad
sha256sum qwen-image-2.1-iq8r.rad
```

预期 SHA256：`99656ced8317b6dcecddeee2c14c3400c80105cb894ac1e05aec94ca215a7dfb`。

FP8：2.9.0 拒绝 legacy block-FP8；不要在原生 Linux 上重复这个错误。IQ8R 是当前路径。

---

## 6. 首次 GPU 执行（G2）

```bash
export RADIANCE_HOME=/opt/radiance
cat > /srv/radiance-debug.yaml <<'YAML'
server:
  host: 127.0.0.1
  port: 8000
  log: debug
models:
  qwen-image:
    model: /srv/models/rad/qwen-image-2.1-iq8r.rad
    tp: 1
    debug-graph: true
YAML
radiance --config /srv/radiance-debug.yaml > /srv/debug_graph_native.log 2>&1
```

验收：
- 不出现 `/dev/kfd could not be opened`；
- 不出现 `AQL backend cannot start`；
- selection table 中 17 个图像算子全部为 device（libr3d/libgeneric），**没有 libavx**；
- 记录 `attn_prefix_self` 落在 `libr3d`；
- 若出现 host fallback，逐个记录 op/dtype/shape，不得跳过。

把 selection table 保存为 `evidence/G2/selection_table.txt`。

---

## 7. 首图 1024²（G2/G4）

```bash
# 服务模式
cat > /srv/radiance.yaml <<'YAML'
server:
  host: 127.0.0.1
  port: 8000
  log: debug
models:
  qwen-image:
    model: /srv/models/rad/qwen-image-2.1-iq8r.rad
    tp: 1
YAML
radiance --config /srv/radiance.yaml > /srv/serve.log 2>&1 &

# 等 /v1/models 就绪
curl -s http://127.0.0.1:8000/v1/models

# 1024x1024, 20 steps, seed 42
time curl -s http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image","prompt":"a lighthouse at dusk, oil painting","size":"1024x1024","num_inference_steps":20,"seed":42}' \
  -o /srv/first_1024.png
```

记录：
- 首次/第二次/第三次冷进程；
- 峰值 VRAM：`rocm-smi --showmeminfo vram` 轮询或 `amd-smi`；
- host RSS；
- Text Encoder / DiT / VAE 阶段时间：`profile-ops` 或 `RADIANCE_AQL_STAMP`；
- 失败/OOM 原文。

如果 OOM：
- 记录确切 request/step/分辨率；
- 不要降分辨率或步数后宣称为“同一配置通过”；
- 标 UNSUPPORTED 或 PARTIAL。

---

## 8. 2048²（G4）

同样命令，`size=2048x2048`，20/40 steps。24 GB 可能不足；记录 OOM，不静默降级。

---

## 9. 性能矩阵（G4）

按 R05 的 B01–B08；FP8 标 UNSUPPORTED。每个配置：
- 3 次独立冷进程；
- 2 次预热 + 10 次热运行；
- mean/median/P95/min/max/stddev；
- 失败率。

---

## 10. ComfyUI 基线（G4）

在同一台原生 Linux、同一 ROCm 安装 ComfyUI；冻结：
- ComfyUI commit；
- PyTorch/ROCm wheel；
- 启动参数；
- 模型/量化；
- 同初始 latent（导出/注入）。

Baseline A（标准）与 B（QIR-KERNEL-2.0 优化）都要测。无法对齐时标 `CROSS_ENGINE_COMPARISON_WITH_CONFOUNDERS`。

---

## 11. 品质（G5）

24 prompts × 3 seeds × 2 分辨率；指标与阈值先冻结；先算子级、再中间张量、再图像。

---

## 12. G7 验收清单

| # | 项 | 通过条件 |
|---:|---|---|
| 1 | `/dev/kfd` + amdgpu | 存在且 rocminfo 识别 gfx1100 |
| 2 | ROCm 完整安装 | hipcc/rocBLAS/MIOpen 可用 |
| 3 | Radiance 构建 | 无 error，gfx1100 bundle |
| 4 | 补丁 | 246 rows，attn_prefix_self 为 device |
| 5 | debug-graph | 无 abort，无 libavx 计算 fallback |
| 6 | 1024² 首图 | 成功，记录秒数/显存 |
| 7 | 2048² | 成功或明确 OOM |
| 8 | 性能 | 3 冷 + 10 热，统计完整 |
| 9 | ComfyUI A/B | 同条件，标注 confounder |
| 10 | 品质 | 非劣效或明确失败 |
| 11 | 证据 | 原始日志/图/CSV 可复现 |

只有 1–7 全过，G2 才能 PASS；8–10 决定 G4/G5；全部通过才可能从 Decision C 升级。

---

## 13. 常见失败

| 现象 | 原因 | 处理 |
|---|---|---|
| `/dev/kfd` 不存在 | 用了 WSL 或驱动未装 | 换原生 Linux/装 amdgpu |
| `rad_plugin_open` -18 | KFD topology 不可读 | 检查 /sys/class/kfd；不要用 WSL |
| OOM at 1024² | 24 GB 边界 | 记录，不降参数；考虑 offload/更小模型 |
| selection 有 libavx | row 缺失/约束不匹配 | 记录 op/shape；补 row 或约束 |
| 图像全黑/NaN | kernel 数值问题 | 停，做算子级对照，不发布 |
