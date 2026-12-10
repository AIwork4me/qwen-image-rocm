# 故障排查与回退

> 本包是 research engineering candidate：profile 默认 `OFF`，无运行时实现。
> 激活返回 `ACTIVATION_NOT_IMPLEMENTED` 是**设计行为**，不是安装故障。

## 常见现象
| 现象 | 原因 | 处理 |
|---|---|---|
| 激活退出码 3 | solution 表为空 / 无完整签名 / 无 `EXACT_ADMITTED` 行 | 预期行为；保持 Stock |
| 激活退出码 4 | 缺少 `--enable` | 显式加 `--enable`；激活永不隐式发生 |
| 激活退出码 5 | `SDK_IDENTITY_NOT_ESTABLISHED` / `SDK_VERSION_NOT_ACCEPTED` | 按 `SDK_IDENTITY_CONTRACT.json` 补齐证据；不要用 HIP 版本冒充 SDK |
| 激活退出码 10 | `ACTIVATION_NOT_IMPLEMENTED` | 本构建无运行时；只写 `CONFIG_VALIDATED`，无优化生效 |
| 激活退出码 6 | 状态非法；或旧版 `ENABLED` 状态 | 先 `--rollback` 到 `OFF` |
| preflight 报 `SDK_IDENTITY_NOT_ESTABLISHED` | SDK/库版本或哈希缺失 | 查 `.info/version`、库版本；不要改驱动 |
| preflight 报 `no HIP device` | 驱动/环境 | 检查 `rocminfo`，不要改驱动 |
| `mem_get_info` 显示大量空闲 | WDDM 虚拟化 | 改用进程级计数器（见 06） |
| SDPA FLASH 报 invalid argument | 当前栈融合后端不可用 | 使用 MATH；不要当作调优问题 |
| 图像与参考不同 | 驻留策略变化 | 冻结驻留契约后重测 |
| `verify_manifest.py` 退出码 6 | manifest 空/哈希不符/路径逃逸/文件数或证据不符 | 重新生成并核对；不要手工改哈希 |

## 回退
```bash
python scripts/activate_profile.py --rollback
# 只有拿到已校验的恢复证据时才可声称 Stock 已恢复：
python scripts/activate_profile.py --rollback --stock-restore-evidence stock_compare.json
```
- 只改状态文件，不删除任何权重或证据。
- `state.json` 变为 `OFF` 只表示"未请求优化"，**不证明**底层 Stock 库路径已恢复；
  `claims.stock_restored` 默认为 false。
- `TAINTED` 状态只允许回退到 `OFF`。

## 安全红线
- 不 Force Push、不移动历史 Tag。
- 不删除唯一原始权重。
- 不在 GPU 队列异常后继续提交大计算。
- 不把 `CONFIG_VALIDATED`、健康检查 rc=0 或数值 PASS 描述成"加速已启用"。
