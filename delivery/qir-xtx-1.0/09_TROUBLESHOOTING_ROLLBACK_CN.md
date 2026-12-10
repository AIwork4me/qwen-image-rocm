# 故障排查与回退

## 常见现象
| 现象 | 原因 | 处理 |
|---|---|---|
| 激活退出码 3 | solution 表为空 | 预期行为；保持 Stock |
| 激活退出码 2 | gfx1100/显存/ROCm 主版本不符 | 不要绕过；换合格主机 |
| preflight 报 no HIP device | 驱动/环境 | 检查 `rocminfo`，不要改驱动 |
| `mem_get_info` 显示大量空闲 | WDDM 虚拟化 | 改用进程级计数器 |
| SDPA FLASH 报 invalid argument | 当前栈融合后端不可用 | 使用 MATH；不要当作调优问题 |
| 图像与参考不同 | 驻留策略变化 | 冻结驻留契约后重测 |

## 回退
```bash
python scripts/activate_profile.py --rollback
```
- 只改状态文件，不删除任何权重或证据。
- 回退后必须重跑 Stock 与冻结参考的位级比较。

## 安全红线
- 不 Force Push、不移动历史 Tag。
- 不删除唯一原始权重。
- 不在 GPU 队列异常后继续提交大计算。
