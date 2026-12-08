# 快速开始

1. **确认硬件/运行时**（只支持 Linux + HIP）：
   ```bash
   python scripts/health_check.py --out /tmp/qir21_health.json
   ```
2. **安装（不启用）**：
   ```bash
   QIR21_PYTHON=/path/to/comfyui/python scripts/install.sh /path/to/ComfyUI
   ```
3. **Stock 基线生成**（专用 Worker）：
   ```bash
   QIR21_EXACT_GEMM=off QIR21_VAE_CONV2D=off python main.py --port 8188
   ```
4. **组合启用**：
   ```bash
   QIR21_EXACT_GEMM=on QIR21_VAE_CONV2D=on python main.py --port 8188
   ```
5. **四臂复现**：
   ```bash
   QIR21_PYTHON=/path/to/python scripts/benchmark_abcd.sh 1024 1024 24 1 abcd_1024
   ```
6. **回退**：
   ```bash
   scripts/rollback.sh /path/to/ComfyUI
   # 必须重启 Worker
   ```
7. **真实验收**：
   ```bash
   scripts/qualify_w7900_linux.sh /work/qir21/qualify_w7900
   scripts/qualify_rx7900xtx_linux.sh /work/qir21/qualify_rx7900xtx
   ```
