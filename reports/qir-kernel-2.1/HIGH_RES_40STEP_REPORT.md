# 高分辨率 40-step 报告

| Resolution | Steps | A Stock | D Combined | Reduction | Peak MiB | Pixel exact | Latent exact |
|---|---:|---:|---:|---:|---:|---|---|
| 1920x1088 | 40 | 154.62 | 141.58 | 8.434% | 23541.3 | True | True |
| 2048x1536 | 40 | 280.44 | 262.78 | 6.297% | 27941.3 | True | True |
| 2048x2048 | 40 | 523.44 | 511.87 | 2.211% | 32361.2 | True | True |

- 1024×1024/40 四臂结果见 Q24 矩阵（C02）。
- 40-step trajectory 对比组数：2；全部 bitwise：True。
- 未完成的分辨率/轨迹在 `FINAL_VERDICT.json` 中标记为 NOT_ESTABLISHED，
  没有用 24 步或外推替代。
- 高分辨率 OOM 未发生；W7900 峰值见性能报告与内存 Pareto。
