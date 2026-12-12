# 产品集成指南 — 孟总 Linux 图像生成产品（CN）

目标：把本轮验证过的技术以最小风险并入现有产品线。按收益/风险排序。

## 集成路径 A：W8A8 INT8 推理算力（最高价值，独立可用）

1. 取 `product_kernels/iq8r/iq8r_w8a8_gemm.hip`，hipcc 编译进你的构建（无依赖，仅 HIP 运行时）。
2. 语义：`C = dequant(A_i8 ×_int32 B_i8)`，A/B 为 NT 布局（行主序 M×K / N×K），scale 折叠在 epilogue。
3. 已验证：gfx1100 + ROCm 7.2.4，65,536 比对点 0 失配；FFN 形状（M≥4k, N=24k）实测 2× 于同构 bf16。
4. 升级路线：朴素全局内存版（交付态）→ LDS 分级 + k-group 预取（参考 libr3d r3dh_gemm_i8a8_tiled 的结构，可达 3×+）。
5. 量化侧配套：FWHT128 旋转 + per-group(256) 对称 int8（IQ8R 语义）；旋转+量化合计开销 <8% 链路时间，不必过度优化。

## 集成路径 B：Radiance 引擎整体采用（决策建议）

- **当前证据支持"候选"而非"替换"**：单卡 24GB 上 IQ8R 全驻留可行（余量 ~340 MiB，偏紧）；25/40 步全分辨率实测稳定；确定性跨会话成立。
- 前置条件（按顺序）：原生 Linux 复验（NATIVE_LINUX_VALIDATION_GUIDE）→ 长稳 100 张通过 → 与现有 ComfyUI 服务同机 A/B。
- 保持观察项：Host RSS 12 MB/请求的缓慢增长（K05/K10 数据落地后定性——若是泄漏则必须上游修复）。
- WSL2 不可用于生产（本轮全部 WSL 限制：无 SDMA、轮询等待、kernarg 跨链路）。

## 集成路径 C：ComfyUI 基线方法学（立即生效）

1. 基准必须用偏移 seed 打 warm/hot（图缓存陷阱）。
2. 24GB 卡 bf16 路径必须 --lowvram（全驻留硬崩，本轮实测）。
3. int8_convrot 权重族是 8-bit 旋转量化在 ComfyUI 侧的对应物，产品上可比。

## 运维红线（来自本轮实测事故）

- 引擎/框架切换前等 VRAM 释放（>23,000 MiB），否则误导性 OOM。
- torch on WSL2 必须 `ROCPROFILER_REGISTER_ENABLED=0`（否则初始化即 abort）。
- pip 安装本地 wheel 文件名必须规范；aria2c 是该网络下大文件唯一可行下载方式。

## 集成工作量估计

| 路径 | 工作量 | 风险 |
|---|---|---|
| A（W8A8 kernel） | 1–2 天（含数值对照） | 低 |
| B（引擎替换） | 1–2 周试点 | 中（依赖原生复验 + RSS 定性） |
| C（方法学） | 0.5 天 | 无 |
