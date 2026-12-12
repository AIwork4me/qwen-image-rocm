# F01 — 产品安全与科学缺陷闭环（QIR-BF16-1.2-FINAL）

日期：2026-12-12　执行：FINAL F01（子代理中断后由主会话完成）　回归：**28/28 PASS** + 故障注入 20/20 + 账本镜像字节不变

## 1. 发现的缺陷（全部修复）

| # | 缺陷 | 位置 | 修复 |
|---|---|---|---|
| 1 | **T6 被误标为 STRICT**（4 处） | qualification_manifest.json / README_CN.md / validate.py / benchmark.py（另 test_tail.py、test_numerics.py 用 T6 跑 strict） | 全部改经 `a7_config.json` 查 **T4**（E0012 实测 T4==v1 逐位 100%；T6 含 M 因子，0.0183% 位差异，永不作 STRICT） |
| 2 | 变体定义 6 文件硬编码、互相漂移 | 产品包全局 | 新建唯一配置源 `a7_config.json`（schema v1）：变体/cell、tile 默认、禁用配置（stages≥4 悬崖 / ≥5 编译拒绝）、模式策略；所有文件运行时加载 |
| 3 | benchmark.py `from triton_fa import ...` 指向产品包不存在文件 | benchmark.py | v1 = 因子化内核 T0 cell（E0012 逐位证明 T0==v1） |
| 4 | Dispatcher 无模式区分；调用者可注入 registry 绕过门禁 | dispatcher.py | 三模式 RESEARCH / NATIVE_VALIDATION / PRODUCTION；移除 registry 注入参数 |
| 5 | PRODUCTION 无真实准入核验 | dispatcher.py | 四类记录（native_linux/numerical/image_quality/performance，文件+自哈希）、环境身份（arch/triton/torch vs manifest）、**内核工件 sha256**、manifest native 状态；PERF 默认不允许进入生产 |
| 6 | native_linux_benchmark.sh f0ab 用**无上界 FP32 SDPA 参考**（RLG 会物化 ~38.9 GiB score，任务书红线） | release/native_linux/ | 重写为 `f0ab_compare.py`：有界分块参考（attn_chunked_ref, kv_chunk=1024）；对照矩阵 F0 vs v1/STRICT/PERF + STRICT-vs-v1 逐位 + 全候选 vs oracle；F0 经 QIR_F0_HOOK 注入；`--self-test` 用显式标注 NOT_F0 的 stand-in，输出 `CUSTOMER_F0_EQUIVALENCE = NOT_RUN` |
| 7 | 科研探针标签误导 + 门禁计数错误 | research/attention_lab/aq06_numerics_probe.py | `T6_strict`→`T6_m_factor`（两处）+ 文档更正；逐位门禁只对 T4 生效（T6/T2/T1 位差异为预期发现，仅记录） |
| 8 | `__pycache__/*.pyc` 提交进仓库 | research/** | 已从工作树删除 + `D/.gitignore` |
| 9 | CPU-only 测试触发 `torch.cuda.is_available()` 段错误（ROCm 构建仍初始化 HIP → 触碰 7.2 残留栈） | dispatcher/tests | 环境身份改用环境变量探测；测试不做 GPU 探测 |

## 2. Guard 链（dispatcher.py，三模式）

张量级：rank-4 / dtype bf16 / B=1 / D=128（scale 固化 1/√128）/ KV>0（无全掩码行）/ 头几何一致 / 设备一致 / **最内维 stride==1（E0012 布局缺陷）**。
环境级：triton ≥3.9 / 显存余量。
模式级（PRODUCTION 独有）：allowed_variants（默认仅 strict）/ 四类记录自校验 / 环境身份 / 工件哈希 / manifest native=PASS。
注册表级：shape 命中 + QUALIFIED_WSL2 + workspace 上界（包内文件，不可注入）。
裁决三分：RUN_KERNEL / FALLBACK / REJECT（无 fallback 被拒 → RuntimeError 带全部原因）。

## 3. 回归证据

- `tests/product/run_product_regression.sh` → **28/28 PASS**（配置一致性 4、张量拒绝 7、模式/生产门禁 7、记录/哈希 4、安装/回滚/语法 3、注入移除等 3）
- `tests/safety/test_fault_injection.py` → 20/20 PASS，且 `evidence_index/memory_ledger.jsonl` 测试前后**字节一致**（F00 镜像修复的回归证明）
- 机器可读结果：`tests/product/PRODUCT_GUARD_REGRESSION.json`

## 4. CPU-only 无法覆盖、留待 Native Linux 的门禁

内核真实数值行为（validate.py 在目标机跑）；PRODUCTION 环境身份的阳性用例（需合格 GPU 环境）；性能与回退时延特征。

## 5. 状态用语修正（fix-forward）

产品包 README_CN 与 PRODUCT_INTEGRATION_GUIDE_CN 的当前状态改为：
`RESEARCH_PASS / READY_FOR_CUSTOMER_NATIVE_VALIDATION`；**PRODUCTION_QUALIFIED 与 CUSTOMER_IMAGE_QUALITY_PASS 未授予**（缺孟总 Native Linux 完整验收）。历史报告（AQ*、M2_MILESTONE）不改写。

## 6. 结论

F01.1–F01.4 全部完成。A7 v2 包在 F01 完成前**不应**被标 TRANSFER_READY（M2 状态）——
现改为 READY_FOR_CUSTOMER_NATIVE_VALIDATION；Dispatcher 具备真实的生产级拒绝能力，
strict 语义唯一且可机器验证（config↔CELLS 断言 + 回归测试）。
