# 生产集成说明（Adapter，低侵入）

## 1. 推荐路径：ComfyUI 自定义节点

交付包含 `integrations/comfyui/qir20_exact_gemm`。`scripts/install.sh` 会把它
链接进 `ComfyUI/custom_nodes/`。节点导入时自动执行：

```python
from src.gemm_dispatch import enable_exact_gemm

status = enable_exact_gemm()  # QIR20_EXACT_GEMM=auto
```

动作顺序：

1. 读硬件/软件指纹；
2. 匹配 `configs/w7900_linux.json`；
3. 校验 CSV 的 PT/HIP/rocBLAS/hipBLASLt/gfx validator；
4. `tunable.enable(True)`；
5. **`tunable.tuning_enable(False)`**；
6. `read_file(csv)`。

任一失败 → 不改变 PyTorch 路径。日志 `reason` 字段说明原因。

## 2. 非 ComfyUI Runtime

在创建模型后、第一次采样前调用一次：

```python
import sys

sys.path.insert(0, "/opt/qir-kernel-2.0")
from src.gemm_dispatch import enable_exact_gemm

st = enable_exact_gemm()
if not st.enabled:
    logging.warning("QIR20 exact GEMM disabled: %s", st.reason)
```

不要在每个请求里调用；进程级一次即可。

## 3. 与孟总 Runtime 的集成契约

由于 `workers/comfy_nodes/qwen_f0.py` 不可访问，本轮**没有**产出可直接
`git apply` 的真实 patch。集成方只需在 F0 节点/模型加载之后、第一次
DiT forward 之前调用上面的 `enable_exact_gemm()`，并保留原 F0 路径。

要求：

- 不改模型权重、不换精度、不改 attention；
- 不打开 TunableOp search；
- 失败必须 fail-closed；
- 形状不在 CSV → PyTorch 原 GEMM；
- 记录 `status().to_dict()` 到产品日志。

如果产品希望在 F0 基线上重测收益，请用
`benchmarks/run_ab_test.py` 的相同 A/B 结构，把 baseline 臂换成真实 F0。

## 4. Feature flags

| 变量 | 默认 | 含义 |
|---|---|---|
| `QIR20_EXACT_GEMM` | `auto` | `auto` 只在 W7900 指纹匹配时启用；`on` 仅用于复验；`off` 关闭 |
| `QIR20_GEMM_LOG` | `0` | `1` 统计实际 Linear 形状命中 |
| `QIR20_AUTO_INSTALL` | `1` | 自定义节点导入时自动执行 |
| `QIR20_PYTHON` | - | 安装/自检使用的 Python |

不提供任何会打开 autotune、低精度或近似计算的开关。

## 5. 命中验证

- 日志：`[qir20] exact_gemm enabled=True ... entries=15`
- 节点：`QIR-2.0 Exact GEMM Status` 输出 dispatch 状态与命中计数
- 脚本：`benchmarks/hip_event_profiler.py gemm --arm exact`
  会对 15 个形状逐个做 `bitwise_vs_stock=true` 检查

## 6. 不承诺的部分

- 未在 RX 7900 XTX 上集成/验收；
- 未在真实 `qwen_f0.py` 上打 patch；
- 未获得人工盲测与 16h 长稳；
- F0 编辑分支（`ref_latents` guard）未做源码级集成。
