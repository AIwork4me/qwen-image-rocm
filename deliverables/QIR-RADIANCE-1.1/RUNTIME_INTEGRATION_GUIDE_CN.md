# Runtime 集成指南（把该后端用于其它模型/机器）

## 1. 适用条件

- ROCm 7.x + `/dev/dxg`（WSL2），或原生 Linux（`/dev/kfd` 存在时行为不变）。
- GPU 家族与插件代码对象匹配（本机 gfx1100；其它家族需对应 libr* 插件）。

## 2. 移植步骤

1. 打补丁 0002（AQL WSL2）与 0003（libr3d 发现/宽头 attention）。
2. 构建：`-DRAD_GPU_TARGETS=<gfx>`、`-DRAD_WITH_FFMPEG=ON`（图像编码需要 libav）。
3. 设置 `radiance-home` 指向 `build/radiance_home`。
4. 启动后检查三行日志：
   - `no /dev/kfd; the card is reached through ROCr on /dev/dxg`
   - `the CPU cannot write this card's VRAM ... kernel arguments stay in pinned host memory`
   - `AQL backend, N device(s) [...]`
5. 若模型声明阶段出现 `band resolved to no kernel`，按该 op 的 head_dim/shape 补注册行（本轮 VAE 768/1152 即此类）。

## 3. 其它插件家族

libr4d/libr2d/libv20/libhalo/libcdna/plugin glm 的 `rad_plugin_open()` 仍只读 KFD sysfs。要在 WSL2 上跑这些家族，按 0003 的同一模式修改（无 topology 时问 HIP）。

## 4. 调优开关

| 变量 | 作用 |
|---|---|
| `HSA_ENABLE_DXG_DETECTION=1` | 必需（补丁已自动设置） |
| `RADIANCE_AQL_HOST_KARGS=1` | 强制参数进 host（WSL 自动判定，一般无需手动） |
| `RADIANCE_AQL_TRACE=FILE` | 每 dispatch 一行 CSV（证据/调试） |
| `RADIANCE_AQL_STAMP=N` | 每 N 个 pass 打时间戳（需 CP profiler） |

## 5. 常见问题

- **启动即 abort 且提示 /dev/kfd**：补丁未生效或 `/dev/dxg` 不存在。
- **OOM 且显存显示空闲**：上一个进程刚退出，DXG 释放有延迟；等待 10–60 s 再启动。
- **plugin -18/UNSUPPORTED**：该插件未打 0003 补丁，或确实没有对应家族卡。
- **图像编码失败**：未安装 libavformat/libavcodec/libswscale，或构建时 `RAD_WITH_FFMPEG=OFF`。
