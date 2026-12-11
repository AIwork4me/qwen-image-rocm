# 复现指南（REPRODUCTION_GUIDE_CN）

## 0. 前置

- WSL2（`/dev/dxg` 存在），Ubuntu 24.04，ROCm 7.2.4（HIP 7.2.53211，librocdxg 1.2.2）。
- GPU：gfx1100（RX 7900 XTX）。其它 gfx11 卡需要对应插件目标。
- 模型：`qwen-image-2.1-iq8r.rad`（17,324,531,712 B，SHA256 `99656ced…`）。
- 源码：radiance-2.9.0（acd90986）。

## 1. 顺序

```bash
cd deliverables/QIR-RADIANCE-1.1
export QIR_WORK=/home/rocm/qir        # 源码、模型与构建所在的根
bash scripts/00_check_environment.sh   # 环境与模型哈希
bash scripts/01_probe_runtime_capabilities.sh   # 编译并跑 HSA 探针（G01）
bash scripts/02_build_radiance_wsl2.sh # 打补丁 + 构建（G02）
bash scripts/03_validate_gpu_runtime.sh# 起服务、等 health（G02）
bash scripts/04_validate_plugins.sh    # 插件与 gfx1100 代码对象（G03）
bash scripts/05_generate_first_image.sh# 1024²/20（G05）
bash scripts/06_verify_full_gpu_dispatch.sh # dispatch 轨迹（G06）
COLD=1 WARM=1 HOT=3 bash scripts/07_benchmark_radiance.sh  # 性能（G08）
bash scripts/08_benchmark_comfyui.sh   # 记录 ComfyUI 未安装（G09）
bash scripts/09_evaluate_quality.sh    # 缩减集（G10）
N=8 bash scripts/10_stability_test.sh  # 短程稳定（G11）
bash scripts/11_generate_final_report.sh
```

## 2. 依赖

- `libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libswresample-dev`（PNG 编码）。
- build: cmake ≥ 3.20、ninja、AMD clang 22（ROCm 自带）。
- 无需 `/dev/kfd`；无需修改 `.wslconfig`。

## 3. 关键环境变量

| 变量 | 作用 |
|---|---|
| `HSA_ENABLE_DXG_DETECTION=1` | 必需；补丁会在进程内自动设置，脚本也显式导出 |
| `QIR_WORK` | 源码/模型/构建根 |
| `RADIANCE_AQL_TRACE` | 每 dispatch 一行 CSV（证据） |
| `COLD/WARM/HOT` | 基准脚本的样本数 |

## 4. 常见失败

| 现象 | 处理 |
|---|---|
| 启动即 `/dev/kfd` abort | 补丁 0002 未打，或 `/dev/dxg` 不存在 |
| 加载 OOM 但显存显示空闲 | 上一进程刚退出，等 10–60 s（脚本已内置 `wait_vram`） |
| plugin -18 | 补丁 0003 未打，或确实无 gfx11 卡 |
| 图像编码失败 | 未装 libav* 或构建时 `RAD_WITH_FFMPEG=OFF` |
| `hsa_init Failed` | 没设 `HSA_ENABLE_DXG_DETECTION=1` |

## 5. 验证点

- `01` 输出 `correct=1024`（AQL 多 block 数值正确）。
- `03` 的 health 返回 `"resident"`。
- `04` 的日志含 `libr3d ... gfx1100`。
- `06` 的 delta > 9000 行、含 `r3dh_gemm_i8a8_tiled_kernel`。
- `05` 生成的 PNG 与 `evidence/W05/first_image_1024.png` 的 SHA256 一致（同 prompt/seed）。
