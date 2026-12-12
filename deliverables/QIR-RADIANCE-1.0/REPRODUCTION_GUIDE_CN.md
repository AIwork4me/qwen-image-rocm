# 复现指南（当前 WSL2 环境，真实可执行）

日期：2026-12-11
平台：Windows 11 26300 + WSL 3.0.5.0 + Ubuntu 24.04.3 + RX 7900 XTX（gfx1100）

> 本指南复现的是**本轮实际执行**的路径，包括预期失败点。所有路径可用环境变量覆盖。

---

## 0. 前置

- Windows 驱动：32.0.32029.2010（或兼容 ROCDXG 的新版）
- WSL2，`/dev/dxg` 存在
- 不需要、也不允许在 WSL 内安装 `amdgpu-dkms`
- 磁盘 ≥ 100 GB（模型 16.13 GiB + 构建 + ROCm）
- 网络：repo.radeon.com 可达；Hugging Face 直连可能超时，使用 hf-mirror

---

## 1. 基础系统（如已执行可跳过）

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  ca-certificates curl git cmake ninja-build build-essential pkg-config \
  libnuma-dev jq aria2 rocminfo
```

配置 WSL 的 apt 镜像（可选，国内环境）：

```bash
sudo sed -i 's|http://archive.ubuntu.com/ubuntu/|https://mirrors.tuna.tsinghua.edu.cn/ubuntu/|g' /etc/apt/sources.list.d/ubuntu.sources
```

---

## 2. 安装 ROCm 7.2.4（最小 HIP 工具链）

```bash
cd /tmp
curl -sSLO https://repo.radeon.com/amdgpu-install/7.2.4/ubuntu/noble/amdgpu-install_7.2.4.70204-1_all.deb
sudo apt-get install -y ./amdgpu-install_7.2.4.70204-1_all.deb
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  hipcc hip-dev rocm-device-libs rocminfo hsa-rocr comgr rocm-llvm \
  rocblas hipblaslt rocm-smi-lib
```

大包（rocblas/hipblaslt）单连接很慢，建议 aria2 多连接：

```bash
# 仅示例；实际 URL 用 apt-get --print-uris 获取
aria2c -x8 -s8 -d /var/cache/apt/archives -o rocblas.deb "<rocblas .deb URL>"
```

### 2.1 安装 ROCDXG（WSL 必需）

```bash
curl -sSL -o /tmp/rocdxg-roct_1.2.2_amd64.deb \
  https://github.com/ROCm/librocdxg/releases/download/v1.2.2/rocdxg-roct_1.2.2_amd64.deb
sudo dpkg -i /tmp/rocdxg-roct_1.2.2_amd64.deb
sudo ldconfig
```

### 2.2 环境变量

```bash
export HSA_ENABLE_DXG_DETECTION=1     # ROCm < 7.13 必需
export PATH=/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
```

### 2.3 验证

```bash
ls -l /dev/dxg /dev/kfd   # 预期：dxg 存在，kfd 不存在
rocminfo | head -80       # 预期：gfx1100 / Radeon RX 7900 XTX
hipcc --version           # 预期：HIP 7.2.53211 / clang 22
hipconfig --full
```

---

## 3. 获取源码

```bash
mkdir -p ~/qir/src && cd ~/qir/src
curl -sSL -o radiance-2.9.0.tar.gz \
  https://codeberg.org/StillDeadcode/radiance/archive/acd90986892f8c6da16342989a24fc4850191d2a.tar.gz
sha256sum radiance-2.9.0.tar.gz
# 预期 9eb98e4f83704a68e352a77e8b73b5355b9595ffcc446882071c4e33f76f1243
tar -xzf radiance-2.9.0.tar.gz
mv radiance radiance-2.9.0
```

---

## 4. 构建 gfx1100

```bash
cd ~/qir/src/radiance-2.9.0
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_INSTALL_PREFIX=/opt/radiance \
  -DRAD_GPU_TARGETS=gfx1100 \
  -DRAD_WITH_HIP=ON \
  -DRAD_WITH_FFMPEG=OFF \
  -DRAD_BUILD_TESTS=ON
cmake --build build -j6 --target \
  radiance libr3d libgeneric libavx libref libquant qwenimage21 rad-info
cmake --build build -j4 --target r3d_selftest
```

预期：`libr4d/libhalo/libr2d/libv20/libcdna` 因架构不匹配不构建；`libr3d.so` 与 `libgeneric.so` 内含 gfx1100 bundle。

---

## 5. 模型（IQ8R）

```bash
mkdir -p ~/qir/models && cd ~/qir/models
aria2c -x8 -s8 -c --file-allocation=none \
  -o qwen-image-2.1-iq8r.rad \
  "https://hf-mirror.com/StillDeadcode/radiance-qwen-image-2.1-iq8r/resolve/main/qwen-image-2.1-iq8r.rad"
sha256sum qwen-image-2.1-iq8r.rad
# 预期 99656ced8317b6dcecddeee2c14c3400c80105cb894ac1e05aec94ca215a7dfb
stat -c %s qwen-image-2.1-iq8r.rad
# 预期 17324531712
```

---

## 6. 模型解析（无需引擎）

```bash
export RADIANCE_HOME=$PWD/build/radiance_home
./build/bin/rad-info ~/qir/models/qwen-image-2.1-iq8r.rad | head -40
```

预期：RAD2 / 16.13 GiB / qwenimage21 / QwenImage21Pipeline。

---

## 7. 运行时（预期失败，作为证据）

```bash
cat > ~/qir/radiance-debug.yaml <<'YAML'
server:
  host: 127.0.0.1
  port: 8000
  log: debug
models:
  qwen-image:
    model: /home/$USER/qir/models/qwen-image-2.1-iq8r.rad
    tp: 1
    debug-graph: true
YAML
export RADIANCE_HOME=$PWD/build/radiance_home
./build/bin/radiance --config ~/qir/radiance-debug.yaml
```

预期：
```
E device: the AQL backend cannot start: /dev/kfd could not be opened: No such file or directory
Aborted (core dumped)
```

这不是脚本错误，是 WSL2 平台限制；详见 R03。

---

## 8. 应用 R04 补丁（可选）

```bash
cd ~/qir/src/radiance-2.9.0
patch -p1 < <交付包>/patches/0001-libr3d-register-attn-prefix-self.patch
cmake --build build -j4 --target libr3d
./build/bin/r3d_selftest build/radiance_home/kernels/libr3d.so --list 2>/dev/null | grep attn_prefix_self
# 预期 attn_prefix_self_h128_bf16 attn_prefix_self attn
```

---

## 9. R00 验证

```bash
cd <交付包>/tests/r00
hipcc -O2 -std=c++17 --offload-arch=gfx1100 r00_core.hip -o r00_core
./r00_core
hipcc -O2 -std=c++17 --offload-arch=gfx1100 r00_rocblas.hip -o r00_rocblas -lrocblas -lhipblaslt
./r00_rocblas
```

预期：所有 test status=PASS；rocBLAS 4096³ 约 90+ TFLOPS（WSL2 研究数据）。

---

## 10. 证据保存

- 日志：`QIR_LOG_DIR`（默认 `~/qir/logs/<timestamp>`）
- 不覆盖历史：每次新建时间戳目录
- 模型/大文件不提交 Git；SHA256 写入 manifest

---

## 11. 已知环境问题

| 问题 | 处理 |
|---|---|
| repo.radeon.com 单连接慢 | aria2 8 连接 |
| HF 直连超时 | hf-mirror；429 时等待/单连接重试 |
| rocm-smi 失败 | WSL 预期，不是 GPU 故障 |
| `/dev/kfd` 缺失 | WSL 预期；Radiance 因此不能启动 |
| WSL 内存 15 GiB | 可在 `.wslconfig` 提高，但本轮未改 |
