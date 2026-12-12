# 5 分钟上手 — A7 v2 Attention 组件（QIR-BF16-1.2-FINAL）

## 你会得到什么

- 更快的 Qwen-Image-2.1 目标段 attention：**vs 公开 ComfyUI 默认实现** 块级 1.14×→1.53×（注意力算子级 2.13×→2.42×；vs 自研 v1 为 1.25–1.67×）
- 两个变体：PERF（最快）与 **STRICT（与自研 v1 内核逐位相同）**；对公开实现均为 E2 数值等级（合法 bf16 实现差异）
- 默认关闭、未命中 Shape 自动回退你的原路径、随时可删

## 前置（Native Linux 产品机）

```bash
# ROCm 10.2 + gfx1100 + torch(rocm) + triton>=3.9
bash release/native_linux/native_linux_doctor.sh     # 环境体检（应全 PASS）
```

## 三步

```bash
# 1) 安装（隔离目录，不碰你的产品文件）
bash release/install.sh

# 2) 验证（正确性+尾块+dispatcher 守卫，~2 分钟）
bash release/validate.sh --component attention/a7_v2

# 3) 基准（4 真实工作点）
bash release/benchmark.sh --component attention/a7_v2
```

## 在你的代码里启用（最小侵入）

```python
import os
os.environ["QIR_A7V2_ENABLED"] = "1"            # 默认关；只影响注册表命中的 Shape
from qir_a7v2.dispatcher import dispatch_a7_v2  # 安装目录

out, info = dispatch_a7_v2(q, k, v,             # [B,N,H,D] 或 [B,H,N,D] bf16（D 维连续即可）
                           variant="a7_v2_strict",   # 或 "a7_v2_perf"
                           fallback=your_f0_attention)  # 未命中/不支持 → 你的原路径
# info = {"used": ..., "reasons": [...], "config": {...}}  可入日志
```

## F0 同机 A/B（正式验收）

```bash
# 准备 f0_hook.py：def f0_attention(q, k, v): return <你的 F0 调用>
QIR_F0_HOOK=./f0_hook.py bash release/native_linux/native_linux_benchmark.sh f0ab
```

## 回滚

```bash
bash release/rollback.sh    # 删除安装目录；产品路径从未被修改
```

## 边界（务必知道）

- 只接管**非因果、无语义 mask** 的目标图 attention（文生图/编辑的目标段）；
  参考段 block-causal 自动回退你的原路径；
- 只在注册过的 Shape 启用（4 真实工作点已注册；其他 Shape 回退，绝不猜测）；
- **Native Linux 正式验收完成前不建议生产默认开启**（manifest 默认 FALSE）。
