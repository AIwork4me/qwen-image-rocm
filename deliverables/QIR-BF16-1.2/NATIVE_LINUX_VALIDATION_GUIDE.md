# NATIVE_LINUX_VALIDATION_GUIDE — 孟总验收手册（QIR-BF16-1.2-FINAL）

目标机：Native Linux + RX 7900 XTX + ROCm 10.2（torch rocm + triton ≥3.9）。

## N01 环境（~1 分钟）

```bash
bash release/native_linux/native_linux_doctor.sh    # torch/triton/GPU/free VRAM 全查
```

## N02 F0 同机 A/B（内核级，~10 分钟）——解锁 F0 等价性

```bash
# 你的 F0 挂钩文件（暴露 f0_attention(q,k,v)->out）：
export QIR_F0_HOOK=/path/to/f0_hook.py
bash release/native_linux/native_linux_benchmark.sh f0ab
# 无 F0 时先自测工具链（显式 NOT-F0，不作证据）：
bash release/native_linux/native_linux_benchmark.sh f0ab --self-test
```

产出 `f0ab_last.json`：F0 vs A7 v1/STRICT/PERF 对照矩阵（有界分块参考，绝不物化完整 Score）+
STRICT-vs-v1 逐位 + 全候选 vs oracle。**CUSTOMER_F0_EQUIVALENCE 由 NOT_RUN 变为实测**。

## N03 性能（四真实工作点）

```bash
bash release/benchmark.sh --component attention/a7_v2
```

## N04 组件验证（数值+尾块+守卫演示）

```bash
bash release/validate.sh --component attention/a7_v2
```

## N05 生产开启（记录门禁）

1. 把 N02–N04 结果整理为四类记录（native_linux / numerical / image_quality / performance）
   写入 `product/attention/a7_v2/qualification_records/*.json`（自哈希格式见 dispatcher.py）；
2. `qualification_manifest.json` 的 `native_linux_qualification` 改为 "PASS"；
3. `export QIR_A7V2_MODE=PRODUCTION QIR_A7V2_ENABLED=1` —— dispatcher 将核验记录+环境身份+
   内核工件哈希后放行 **STRICT**（PERF 默认禁入生产）。

## 图像品质（K09 遗留）

同参数 25 步生成 → A7 STRICT vs 原路径整图对照 + 盲评（画廊模式同 QIR-KERNEL-2.0 K09）。

## 回滚

```bash
bash release/rollback.sh    # 删除安装目录（隔离式安装，无系统残留）
```
