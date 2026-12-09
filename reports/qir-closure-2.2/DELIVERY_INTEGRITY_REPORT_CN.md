# SC05 交付完整性与集成 UX 验收报告

## 1. 范围

交付目录：`delivery/qir-kernel-2.1/`（唯一推荐入口）。历史
`delivery/qir-kernel-2.0/` 仅用于追溯。本轮完成 CPU 安装/回退/包完整性回归，
并明确区分历史 GPU 收据与本轮未重跑的物理验收。

## 2. 审计中发现并修复的问题

| 问题 | 风险 | 修复 |
|---|---|---|
| `install.sh` 使用 `cp -a` 在目标文件系统上失败 | 干净环境安装失败 | 改为 `cp -R`，并复制根目录文档/Manifest/patches |
| 安装目录缺少 `ARTIFACT_MANIFEST.json` 与 `patches/` | 安装后 `--mode package` 完整性失败 | 复制根文件与 patches；manifest 覆盖全部受管文件 |
| QIR2.0 旧 `qir20_exact_gemm` 节点可能自动启用 TunableOp | 与 2.1 重复激活/缓存污染 | 安装默认检测并拒绝（exit 6），不自动删除；提供迁移指南 |
| 升级覆盖已有受管文件 | 用户修改丢失 | 先备份到 `.qir21_backup.*`；用户自有文件不删除 |
| Health Check 只有单一 `on/off`，rc=0 含义不清 | 误把包检查当产品资格 | 新增 `package/preflight/runtime/physical` 四种模式与独立退出码；`product_qualified` 恒 false |
| 交付文档仍引用旧交互/Q30 结论 | 孟总误读 | 更新 00/01/02/03/04/08/09/10，新增 TT 验收说明与迁移指南 |

## 3. 已执行的回归

命令来自 `INSTALL_ROLLBACK_REGRESSION_RESULTS.json`（CPU-only，真实临时目录）：

- 全新安装：rc 0，链接创建；
- 重复安装：rc 0（幂等）；
- 检测 QIR2.0 旧节点：rc 6；显式允许后 rc 0；
- 用户自有文件在升级与回退后均保留；
- `health_check --mode package`：rc 0；
- `health_check --mode off`：rc 0；
- 回退：rc 0，qir21 链接移除；
- 受管文件备份目录存在。

边界：这是 **CPU 安装/回退回归**，不是新的 GPU 安装/回退实测。历史 W7900
GPU 安装/启用/回退收据仍保留在 `evidence/INSTALLATION_TEST_RESULTS.json` 和
`evidence/ROLLBACK_TEST_RESULTS.json`，本轮未伪造新的 GPU 收据。

## 4. 包完整性

- `scripts/build_manifest.py` 生成 `ARTIFACT_MANIFEST.json`，覆盖交付目录受管
  文件（不含 Manifest 自身、HUMAN_REVIEW_PACKAGE 图片）。
- `health_check --mode package` 验证每个受管文件 SHA256、Solution Table
  Validator/CSV Hash、15 条 Shape、evidence/provenance 引用存在。
- 不包含模型权重、客户数据、密钥、无效 Q30 二进制或大体积原始实验数据。

## 5. 兼容性与默认

- W7900 48GB：历史参考资格；默认 OFF。
- RX 7900 XTX 24GB：`TARGET_HARDWARE_PENDING`；不复制 W7900 表。
- F0：`F0_PRODUCT_BASELINE_PENDING`。
- 生产默认未改变；产品准入 `PRODUCT_ADMISSION_NOT_ESTABLISHED`。
- 完整矩阵：`DELIVERY_COMPATIBILITY_MATRIX.csv`。

## 6. 结论

CPU 交付完整性、安装、重复安装、冲突拒绝、用户文件保护与回退：PASS。  
GPU 安装/启用/回退：历史证据保留，本轮未重新执行，标记
`GPU_INSTALL_ROLLBACK_REQUALIFICATION_PENDING`。
