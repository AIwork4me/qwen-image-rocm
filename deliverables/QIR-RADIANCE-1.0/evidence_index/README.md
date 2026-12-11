# Evidence Index

- `EVIDENCE_INDEX.csv`：64 个证据文件的相对路径、字节数、SHA256、阶段分类。
- `../evidence/`：证据副本（267 KB，全部为文本/小二进制）。
- 模型（16.13 GiB）与构建产物（>500 MB）**不放入交付包**；哈希与路径见 `../manifests/`。

## 证据与结论对应

| 结论 | 证据 |
|---|---|
| GPU 真实识别为 gfx1100 / RX 7900 XTX | `evidence/R00/rocminfo.txt`、`r00_core.out`、`win_gpu.txt` |
| HIP kernel / GEMM / event timing 通过 | `evidence/R00/r00_core.out`、`r00_rocblas.out` |
| WSL 路径是 ROCDXG | `evidence/R00/dev_nodes.txt`、`ldconfig_rocm.txt`、`librocdxg_files.txt` |
| Radiance 2.9.0 覆盖 16/17 | `reports/R01_OPERATOR_COVERAGE.md`、`operator_coverage.csv` |
| gfx1100 构建成功 | `evidence/R02/build_manifest.txt`、`*_offloading.txt` |
| IQ8R 哈希冻结 | `evidence/R02/model.sha256`、`hf_iq8r_revision.txt` |
| 引擎 AQL/KFD 阻塞 | `evidence/R03/debug_graph_aql_failure.log`、`plugin_open_wsl.txt` |
| libr3d kernel 能在 GPU 跑 | `evidence/R03/r3d_selftest_gemm_nt_bias_gpu.log` |
| attn_prefix_self 注册补齐 | `evidence/R04/row_registration_evidence.txt`、`../patches/` |
| 未生成图/未做 A/B/未做品质 | `reports/R05`、`R06`、`R07` |

## 校验

```bash
cd QIR-RADIANCE-1.0
sha256sum -c <(tail -n +2 evidence_index/EVIDENCE_INDEX.csv | awk -F, '{gsub(/"/,"",$1); gsub(/"/,"",$3); print $3"  "$1}')
```

CSV 为带引号格式；上面的 shell 只是示例，正式校验请用 Python csv 读取 `path,sha256` 两列。
