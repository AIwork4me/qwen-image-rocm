# 快速开始

> 本包是 **research engineering candidate**（`RESEARCH_ENGINEERING_CANDIDATE`），产品准入 `PRODUCT_ADMISSION_NOT_ESTABLISHED`。所有 profile 默认 `OFF`。本构建**没有**运行时实现：激活最多到 `CONFIG_VALIDATED`。

## 依赖
- Python 3.10+（实测 3.12.16）
- PyTorch ROCm 构建（实测 2.12.0+rocm7.14.1）
- gfx1100 GPU（RX 7900 XTX）——只有 GPU 相关层需要；测试全部可在 CPU 上运行
- 可选：pytest（实测 9.2.0）

## 安装（不修改系统）
```bash
git clone <repo> && cd qwen-image-rocm
export PYTHONPATH=$PWD/delivery/qir-xtx-1.0/src:$PYTHONPATH
python delivery/qir-xtx-1.0/scripts/preflight.py --json
```

## 状态目录
默认 `~/.qir_xtx`，可用 `QIR_XTX_STATE_DIR` 覆盖。激活/回退只写该目录，不触碰模型或系统库。写入为临时文件 + 原子替换；历史记录只追加。

## 常用命令
```bash
# 分层健康（包完整性 / 运行时 / GPU / SDK 身份 / 兼容性 / 数值 / 派发 / 显存）
python scripts/health_check.py --manifest ARTIFACT_MANIFEST.json \
    --solutions configs/gemm_solutions.csv

# 基线（只测 Stock，不产生加速结论）
python scripts/benchmark_ab.py --out baseline.json

# 尝试启用（本构建无运行时实现）
python scripts/activate_profile.py --profile PERFORMANCE --enable \
    --solutions configs/gemm_solutions.csv

# 回退（只改状态；Stock 恢复需另附证据）
python scripts/activate_profile.py --rollback
# 查看状态与 claims
python scripts/activate_profile.py --status

# 包完整性（失败即关闭）
python scripts/verify_manifest.py --manifest ARTIFACT_MANIFEST.json --scan

# 验收 CLI
python -m qir_xtx.qualify --help
```

## 退出码

| 码 | 含义 | 备注 |
|---:|---|---|
| 0 | 成功 / 已读取状态 / 回退完成 | 不代表任何加速已启用 |
| 2 | 参数或用法错误 | 例如未知 profile、形状文件非法、未知设备 |
| 3 | 无合格 solution，或 profile 未准入 | 当前默认结果 |
| 4 | 缺少 `--enable`；或无 HIP 设备/请求了 `--device cpu` | 拒绝，不降级假跑 |
| 5 | 品质校验不位级一致（`validate_quality.py`）；激活时 SDK 身份不可建立/非目标（`activate_profile.py`）；验收时身份不足（`qualify`） | — |
| 6 | 状态迁移非法/回滚失败（`activate_profile.py`）；manifest 校验失败（`verify_manifest.py`） | — |
| 10 | `ACTIVATION_NOT_IMPLEMENTED` / `QUALIFICATION_NOT_IMPLEMENTED` | 本构建无运行时/验收实现 |

`health_check.py`：`0` 仅在全部层 PASS（本构建不可达）；`1` 有层 FAIL；`2` 无 FAIL 但存在 `NOT_ESTABLISHED` / `LOADED_NOT_ADMITTED` 等未建立状态。

## 注意
- 本包**不包含**任何已启用的加速。空 solution 表导致激活被拒绝，是预期行为。
- 即使 solution 表完整且 SDK 身份通过，本构建仍以 `ACTIVATION_NOT_IMPLEMENTED` 拒绝，只写 `CONFIG_VALIDATED`（`optimization_live=false`）。
- 数值自检 PASS 不等于派发 PASS；显存容量不等于显存 Profile PASS。
