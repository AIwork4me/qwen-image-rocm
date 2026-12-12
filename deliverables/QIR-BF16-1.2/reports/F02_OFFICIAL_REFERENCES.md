# F02 — ROCm 10.2 官方参考（访问日期 2026-12-12）

## 引用清单

1. **ROCm Core SDK 10.2.0 Release Notes** — https://rocm.docs.amd.com/en/latest/about/release-notes.html
   - "ROCm 10.2.0 adds support for RHEL 10.3 for AMD Instinct and Radeon GPUs"（搜索摘要引用）。
2. **ROCm 10.2.0 Compatibility Matrix** — https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html
   - 设备选择器列出 **AMD Radeon RX 7900 XTX（gfx1100）**，归入 Radeon RX 7000 Series（RDNA 3）列，
     支持 Ubuntu / RHEL / Windows 11 25H2。页面未显式标注支持层级（full/support/experimental）
     —— 记为 UNVERIFIED-tier。
   - OS 选择器含 **WSL2** 选项；但抓取文本中无 WSL2×GPU 的显式逐条声明 —— 记为 UNVERIFIED。
     本项目的 WSL2 可用性证据以本地 B00/E0001–E0013 实测为准（/dev/dxg + librocdxg 路径）。
3. **ROCm 安装页（含 WSL2 章节）** — https://rocm.docs.amd.com/en/latest/install/rocm.html
4. **Radeon/Ryzen WSL how-to（覆盖至 7.2.1，较旧）** —
   https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html
5. **TheRock 打包**（本机 venv 的 rocm-sdk-core / rocm-sdk-libraries / amd-torch-device-gfx1100 /
   dist tarball stable.repo.amd.com/rocm/core/tarball/）—— 对应 GitHub ROCm/TheRock；项目内证据：
   `evidence_index/S00/ROCM_10_2_ENVIRONMENT_MANIFEST.json`。

## 对本任务的结论

- gfx1100（孟总同款 RX 7900 XTX）在 ROCm 10.2 官方支持列表内（Radeon RX 7000 列）。
- 本机栈非 apt 官方仓安装，而是 TheRock 10.2.0 分发（pip wheel + dist tarball）——来源与版本已
  逐组件固化在 `research/final_campaign/ROCM_COMPONENT_PROVENANCE.json`。
- 所有正式排行榜标注统一出处串（见 provenance JSON 的 provenance_string_for_rankings）。
