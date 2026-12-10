# 快速开始

## 依赖
- Python 3.10+
- PyTorch（ROCm 构建）
- gfx1100 GPU（RX 7900 XTX）
- 可选：pytest

## 安装（不修改系统）
```bash
git clone <repo> && cd qwen-image-rocm
export PYTHONPATH=$PWD/delivery/qir-xtx-1.0/src:$PYTHONPATH
python delivery/qir-xtx-1.0/scripts/preflight.py --json
```

## 状态目录
默认 `~/.qir_xtx`，可用 `QIR_XTX_STATE_DIR` 覆盖。激活/回退只写该目录，不触碰模型或系统库。

## 四条命令
```bash
python scripts/health_check.py                          # 分层健康
python scripts/benchmark_ab.py --out baseline.json      # 基线
python scripts/activate_profile.py --profile PERFORMANCE --enable --solutions configs/gemm_solutions.csv
python scripts/activate_profile.py --rollback           # 回退
```

## 退出码
| 码 | 含义 |
|---:|---|
| 0 | 成功 |
| 2 | 硬件/兼容性护栏失败 |
| 3 | 无合格 solution（当前默认结果） |
| 4 | 缺少 --enable |
| 5 | 品质校验不位级一致 |

## 注意
本包**不包含**任何已启用的加速。空 solution 表导致激活被拒绝，是预期行为。
