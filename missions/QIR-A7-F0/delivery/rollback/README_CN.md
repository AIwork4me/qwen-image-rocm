# 回退方案（QAF34）

## 本轮状态：无需回退

MISSION QIR-A7-F0 未在任何产品路径启用 A7：
- 产品 dispatcher 默认后端不变（F0 / 现状）；
- a7_config.json / tuning_registry.json 未修改；
- 孟总生产分支、产品 PR、默认配置零接触（任务书 §13 纪律遵守）。

## 若未来在产品机启用 A7 后需回退

1. **配置回退**：删除/注释 dispatch allowlist 中对应 shape 条目
   （`product/attention/a7_v2/a7_config.json`），dispatcher 立即回退默认后端；
2. **包级回退**：`release/rollback/`（既有）一键移除 a7_v2 安装；
3. **语义安全**：A7 是纯 attention 调用替换（无权重/格式/缓存副作用），
   移除后输出回到原后端语义，无残留状态；
4. **验证回退成功**：`validate.py --quick` + 产品 smoke 生图一张比对。

## 紧急停止（产品机异常时）

任意 dispatch 环境变量关闭（A7_DISABLE=1 等效 guard 链全拒绝 → 全量 fallback），
无需卸载。
