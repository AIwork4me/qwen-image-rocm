# 技术转移报告（中文）

## 已移交

1. `delivery/qir-kernel-2.1/`：源码、配置、Guard、适配节点、安装/健康/回退/复现脚本。
2. `reports/qir-kernel-2.1/`：最终报告、Claim-Evidence、Guard RCA、性能/质量/稳定性。
3. `bench/results/qir-kernel-2.1/`：原始性能/质量/故障注入/回退 JSON 与 CSV。
4. `bench/qir_kernel_21/`：A/B/C/D harness、operator verify、VAE compare、轨迹比较、
   混合队列、内存时间线、安装回退测试。

## 使用边界

- 仅 W7900 参考基线；F0/XTX 未验收。
- 默认 off；必须专用 Worker。
- 不得把 research PASS 当 product PASS；不得把 W7900 table 用于 XTX。

## 复现

```bash
bash delivery/qir-kernel-2.1/scripts/reproduce.sh all
bash delivery/qir-kernel-2.1/scripts/qualify_w7900_linux.sh /work/qir21/qualify
```
