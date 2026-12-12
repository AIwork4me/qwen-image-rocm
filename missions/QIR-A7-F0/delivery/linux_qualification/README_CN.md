# Native Linux 待验证清单（QAF32 / NATIVE_LINUX_VALIDATION_PENDING）

本机（WSL2+RX7900XTX）已产出研究级证据；以下门禁只能在孟总 Native Linux 产品机关闭。
工具全部就绪：`qwen-image-rocm/deliverables/QIR-BF16-1.2/release/native_linux/`
（`native_linux_doctor.sh` → `native_linux_validate.sh` → `native_linux_benchmark.sh`，
指南 `NATIVE_LINUX_VALIDATION_GUIDE.md` V1-V7）。

## 必关门禁（按优先级）

1. **N-F0（最关键）**：F0 注入对照
   `export QIR_F0_HOOK=/path/to/f0_hook.py && ./native_linux_benchmark.sh f0ab`
   —— 四工作点 F0 vs A7 v1/STRICT/PERF：rel_l2/max_abs/逐位率 + 性能配对。
   **关闭此项前，A7 vs F0 的一切结论保持"证据不足"。**
2. **N-E2E**：4 分辨率 × 25/40 步 × 3 后端，冷+热口径（协议见
   missions/QIR-A7-F0/EXPERIMENT_PROTOCOL.md §6 与任务书 QAF16-QAF19）。
3. **N-QUAL**：6 类 Prompt × 2 Seed × 4 分辨率 × 2 步数 × 3 后端 ≥288 张；
   LPIPS≤0.01 / SSIM≥0.995 / PSNR≥40dB / latent rel_l2≤1e-3（预注册阈值，产品标准以孟总为准）。
4. **N-STAT**：20 连续生图 + 2h stress（本机死亡域禁止项）。
5. **N-D3**：真实 Q/K/V 捕获（early/mid/late timestep × block）替代 D2 合成值。
6. **N-DISP**：产品机 profiler（rocprof 无前科限制时）复核 dispatch。

## 25/40 步产能基线口径（Report E 用）

理论日产能 = floor(86400 / 单张完整生图耗时)。本机无 E2E 实测 → **不输出任何产能数字**；
待 N-E2E 完成后由 f0ab/E2E 脚本直接产出。历史参考（QIR-KERNEL-2.0，Radiance vs ComfyUI
int8，非本 Mission 对象）不冒充 A7 产能。
