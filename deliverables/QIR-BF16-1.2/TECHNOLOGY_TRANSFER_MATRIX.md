# TECHNOLOGY_TRANSFER_MATRIX — QIR-BF16-1.2-FINAL（Radiance → 产品）

| Radiance 技术 | BF16 适用性 | 实际独立验证 | 性能贡献 | 产品价值 / 裁决 |
|---|---|---|---:|---|
| 软件流水（GPREV 家族 / stages） | ✅ | ✅ A7 P 因子（−32% 注意力；E0009/E0009 复验） | **核心** | **TRANSFER_DONE**（A7 交付内） |
| bf16 WMMA f32 累加基元 | ✅ | ✅ A7 ISA 同基元实证 | 基础 | 已同源 |
| LDS pitch+1 staging | ✅ | 部分（Triton GEMM 消融覆盖相邻技术） | 无独立增量 | RESEARCH_ONLY |
| 128×128 宏 tile 8-wave 列切分（vocab wmma） | ✅ | ✅ **直接执行**（E0016：语义正确但慢 2.1–2.8×） | 负 | **NO_TRANSFER**（rocBLAS 更优） |
| 原生注意力（halo_attn_gen / prefix-self） | ❌（分页 KV ABI） | 静态盘点（139 ELF 符号级） | — | **NOT_APPLICABLE**（DiT 全注意力语义不匹配） |
| BTS SGPR 块表 | 部分 | 未单独测（依赖分页 KV 语义） | — | RESEARCH_ONLY |
| 量化全家（IQ8R/K6/I8/…） | ❌（BF16 红线） | — | — | **REJECTED** |
| 7.2.4 产物在 10.2 运行时加载 | ✅ | ✅ hipModuleLoad 直接执行成功（E0016） | 工程事实 | 运维参考（重编译非必要） |

**总结论**：Radiance 对本产品的可迁移价值 = **方法论**（软件流水、f32 累加 WMMA、资源静态否决规则），
已全部体现在 A7 交付与其科学准入链中；**直接代码/内核复用价值为负**。
