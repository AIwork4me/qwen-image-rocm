# Benchmarks

## 状态

- `frozen_matrix.csv`：B01–B08 冻结矩阵；FP8 = UNSUPPORTED，IQ8R = NOT_RUN（引擎 KFD 阻塞）。
- `r00_gpu_baseline.csv`：R00 的真实 GPU 基线（WSL2 研究数据，不是产品性能）。

## 冻结协议（未执行）

- Batch = 1；固定 prompt/seed/CFG/scheduler/model revision；
- 每个配置 3 次冷进程、2 次预热、10 次热运行；
- 记录 mean / median / P95 / min / max / stddev / failure rate；
- P95 必须注明样本量；小样本只作描述性统计；
- 冷启动与热运行分开报告；
- 失败/OOM/超时全部入账。

## 禁止

- 用单次最快成绩作为最终性能；
- 用 R9700（gfx1201）或历史 Windows 数据推算 7900 XTX；
- 把 WSL2 数字当作原生 Linux 产品性能；
- 在引擎未执行时填写任何延迟数字。
