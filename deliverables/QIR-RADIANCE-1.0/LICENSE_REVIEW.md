# License Review

日期：2026-12-11
范围：Radiance 引擎、Qwen-Image 2.1 容器、交付包中的补丁/脚本/文档

---

## 1. Radiance 引擎

| 项 | 值 |
|---|---|
| License | Apache License 2.0 |
| 文件 | `LICENSE`（上游 2.9.0） |
| 商业使用 | 允许 |
| 义务 | 保留版权/NOTICE；修改文件需标注；专利授权条款适用 |
| 交付包补丁 | 基于 Apache-2.0 源码，按同许可证提供 |

注意：`NOTICE` 列有第三方贡献与 vendor 代码（llama.cpp 等），产品集成时需保留 NOTICE 并复核 vendor 子目录的许可证。

## 2. Qwen-Image 2.1 模型/容器

| 项 | 值 |
|---|---|
| License | Qwen Research License Agreement |
| 性质 | **非商用**（研究用途） |
| 适用对象 | `StillDeadcode/radiance-qwen-image-2.1-iq8r`、`...-fp8`、原始 `Qwen/Qwen-Image-2.1` |
| 容器性质 | 量化后的修改副本，仍受原许可约束 |
| 交付包 | **不包含**权重文件；只登记 URL、revision、SHA256、大小 |

**产品化前必须**：
1. 取得 Qwen 的商业授权，或
2. 替换为可商用模型（并重新做性能/品质评测）。

不能因为“容器是 Radiance 格式”就认为它脱离了 Qwen 许可。

## 3. 交付包代码/文档

| 内容 | 许可 |
|---|---|
| 本包新增文档、脚本 | 随产品仓库许可（由孟总团队确认） |
| R04 补丁 | Apache-2.0（衍生于 Radiance） |
| R00 测试源码 | 本包原创，随产品仓库许可 |
| 引用的上游代码片段 | Apache-2.0，保留出处 |

## 4. 风险清单

| 风险 | 级别 | 处置 |
|---|---|---|
| Qwen 非商用许可 | 高 | 商业授权或换模型 |
| NOTICE 未保留 | 中 | 产品构建/安装包附带 NOTICE |
| vendor 子许可证 | 中 | 逐目录复核（llama.cpp MIT 等） |
| 模型再分发 | 高 | 不把权重提交 Git；仅在授权范围内分发 |
| 专利 | 低-中 | Apache-2.0 专利授权；Qwen 许可另有条款 |

## 5. 结论

- 引擎代码可商业集成（Apache-2.0）；
- **模型不可商用**（Qwen Research License）；
- 本交付包不包含模型权重，不改变上游许可；
- 产品发布前必须完成法务复核与模型授权。
