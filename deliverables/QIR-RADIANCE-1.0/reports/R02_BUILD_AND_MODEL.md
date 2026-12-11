# R02 — Radiance 2.9.0 gfx1100 可复现构建与模型准备

日期：2026-12-11
状态：**构建 PASS；IQ8R 模型 PASS（SHA256 与上游 LFS 一致）；FP8 路径 UNSUPPORTED（引擎格式策略）；FP8 容器 header-only 复核 PASS**

---

## 1. 结论摘要

1. 上游 Radiance 2.9.0（Codeberg `acd90986`）在 WSL2 Ubuntu 24.04 + ROCm 7.2.4 + clang 22 下成功配置并构建，目标 **gfx1100**。
2. 构建产物包含引擎、libr3d、libgeneric、libavx、libref、libquant、qwenimage21 架构插件、rad-info、r3d_selftest。
3. `libr3d.so` 内含 **80 个 gfx1100 code object bundle**，`libgeneric.so` 内含 **59 个**；不是“编译了 host 代码但没有设备码”。
4. Qwen-Image 2.1 IQ8R 容器完整下载并校验：17,324,531,712 字节，SHA256 `99656ced8317b6dcecddeee2c14c3400c80105cb894ac1e05aec94ca215a7dfb`，与 Hugging Face LFS OID **逐位一致**。
5. `rad-info` 正确识别容器：RAD2、16.13 GiB、architecture `qwenimage21`、pipeline `QwenImage21Pipeline`、recipe 9 行。
6. FP8 容器存在（revision `b9465e10`，17,266,532,352 字节），2.9.0 README 明确拒绝 1.x 的 legacy block-FP8 容器。本轮用 HTTP Range 取前 4 MiB，并扩展为声明大小的稀疏文件，`rad-info` 成功读取 header/metadata/recipe（RAD2、16.08 GiB、qwenimage21、block E4M3 128×128）。正文为 0，**不是可用模型，未做推理**；引擎加载拒绝未执行。该项保持 **UNSUPPORTED**。

---

## 2. 源码冻结

| 项 | 值 |
|---|---|
| 仓库 | https://codeberg.org/StillDeadcode/radiance |
| Commit | `acd90986892f8c6da16342989a24fc4850191d2a` |
| Version | 2.9.0 |
| Commit date | 2026-12-10T16:50:47+01:00 |
| Archive | `radiance-<commit>.tar.gz`，76 MiB |
| Archive SHA256 | `9eb98e4f83704a68e352a77e8b73b5355b9595ffcc446882071c4e33f76f1243` |
| License | Apache-2.0（`LICENSE`）；Qwen-Image 权重另循 Qwen Research License |
| 本地路径 | `/home/rocm/qir/src/radiance-2.9.0` |

选择 2.9.0 的理由见 `R01_UPSTREAM_COMPARISON.md`：只有 2.9.0 同时具备 `libr3d` 的 RDNA3 路径与 `libgeneric` 的跨架构图像算子。

---

## 3. 构建环境

| 项 | 值 |
|---|---|
| OS | Ubuntu 24.04.3 LTS（WSL2） |
| GPU | Radeon RX 7900 XTX / gfx1100 / 24536 MiB |
| ROCm | 7.2.4（repo.radeon.com/rocm/apt/7.2.4） |
| HIP | 7.2.53211 |
| Compiler | clang 22.0.0git（ROCm 7.2.4 自带） |
| Host compiler | GCC 13.3.0 |
| CMake / Ninja | 3.28.3 / 1.11.1 |
| WSL GPU 路径 | ROCDXG / librocdxg 1.2.2（`HSA_ENABLE_DXG_DETECTION=1`） |
| FFmpeg | OFF（`-DRAD_WITH_FFMPEG=OFF`，图像生成不需要） |
| PDFium | 未安装（PDF 部分会被拒绝，与本任务无关） |

注意：没有安装 `amdgpu-dkms`；这是 WSL2 的正确做法。

---

## 4. 构建命令（实际执行）

```bash
cd /home/rocm/qir/src/radiance-2.9.0
export PATH=/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
export HSA_ENABLE_DXG_DETECTION=1

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_INSTALL_PREFIX=/opt/radiance \
  -DRAD_GPU_TARGETS=gfx1100 \
  -DRAD_WITH_HIP=ON \
  -DRAD_WITH_FFMPEG=OFF \
  -DRAD_BUILD_TESTS=ON

cmake --build build -j6 --target \
  radiance libr3d libgeneric libavx libref libquant qwenimage21 rad-info

cmake --build build -j4 --target r3d_selftest
```

配置阶段关键输出：
```
-- radiance: HIP backend ON, targets gfx1100
-- The HIP compiler identification is Clang 22.0.0
-- libr4d: RDNA4 (gfx12xx) only, and this build targets gfx1100 -- not built
-- libhalo: RDNA 3.5 (gfx115x) only, and this build targets gfx1100 -- not built
-- libr2d/libv20/libcdna: not built (other architectures)
-- Configuring done (2.0s)
```

构建日志：`/home/rocm/qir/src/build_radiance.log`（608 个 Ninja 步骤，仅有 warning，无 error）。

---

## 5. 构建产物与哈希

| 产物 | 字节 | SHA256 |
|---|---:|---|
| `build/bin/radiance` | 336,389,232 | `dd12e6c233dc49574afe66d64da219a309c8aab830b8ddcdc22dddf1fec7f475` |
| `build/bin/rad-info` | — | `2916f90dd2fa7beddf74941c92f1a8bc4d7fc94f661a9f09ea7da894cac1a9a0` |
| `build/bin/r3d_selftest` | — | `84a09f97f5dabea5870d37e5d1f4c0b8bd2c5ffb36ca92e940051fc4b9740db5` |
| `radiance_home/kernels/libr3d.so` | 46,753,864 | `e89aec0ef67ef75e3c357c063ef40b6476812794e282330fddee92f9a884c0df` |
| `radiance_home/kernels/libgeneric.so` | 14,850,016 | `849d082b30c05f0d6101f2aa49fbdeaebba86e4a21f91aea74c8953e12e76269` |
| `radiance_home/kernels/libavx.so` | 52,110,800 | `d5290928fbf32e97906c2a906043914f142fc004ee9bad44a47bdc3d6b2bf2be` |
| `radiance_home/kernels/libref.so` | 15,068,032 | `1bb50136c3001f92a80ec83aebbf18282d019a8459c9aa0879dd270fa6e1b94d` |
| `radiance_home/architectures/qwenimage21.so` | 2,177,112 | `35fc4a1d6c9300438ed5f42e831da2b9b9f3da34f328aae6a72968b77e8843bb` |

完整清单：`evidence/R02/build_manifest.txt`。

### 5.1 GPU code object 证据

`llvm-objdump --offloading` 输出：
- `libr3d.so`：80 个 `hipv4-amdgcn-amd-amdhsa--gfx1100` bundle；
- `libgeneric.so`：59 个 `gfx1100` bundle；
- `qwenimage21.so`：0 个（架构插件是 host C++，符合预期）。

证据：`evidence/R02/libr3d_offloading.txt`、`libgeneric_offloading.txt`、`qwenimage21_offloading.txt`。

这证明“目标架构确实是 gfx1100”，不是 host-only 构建，也不是 gfx12 伪装。

---

## 6. 模型准备：Qwen-Image 2.1 IQ8R

| 项 | 值 |
|---|---|
| 仓库 | https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r |
| Revision | `6f3ec954c804fa20a43c7219e4db83e66dd1cb77` |
| Last modified | 2026-11-10T13:21:51Z |
| 文件 | `qwen-image-2.1-iq8r.rad` |
| 大小 | 17,324,531,712 字节（16.13 GiB） |
| SHA256（本地实测） | `99656ced8317b6dcecddeee2c14c3400c80105cb894ac1e05aec94ca215a7dfb` |
| HF LFS OID | `99656ced8317b6dcecddeee2c14c3400c80105cb894ac1e05aec94ca215a7dfb` |
| 一致性 | **逐位一致（PASS）** |
| 量化 | IQ8R：int8 codes（−127..127），每行 u8 scale + 每 256 个 K 一个 bf16 scale，128-K Hadamard 旋转，RTN；TE 与 DiT 的 linears 量化，vision tower/小 linear/norm/VAE 保持 bf16 |
| 激活 | int8，同一旋转（W8A8） |
| 步数 | 默认 40；20 步可显式指定 |
| 许可 | Qwen Research License（非商用），容器是修改副本 |

`rad-info` 关键输出：
```
format        RAD2, 16.13 GiB, little-endian
architecture  qwenimage21
model         qwenimage21
recipe        9 line(s)
created by    rad-convert Nov  9 2026 from Qwen/Qwen-Image-2.1
metadata (180)
  n_layers 36, n_embd 4096, n_head 32, n_head_kv 8, head_dim 128
  pipeline._class_name QwenImage21Pipeline
  pipeline.text_encoder transformers Qwen3VLForConditionalGeneration
  pipeline.transformer diffusers QwenImage21Transformer2DModel
  pipeline.vae diffusers AutoencoderKLQwenImage21
  transformer.num_attention_heads 32, attention_head_dim 128
```

完整输出：`evidence/R02/rad_info_iq8r.txt`；recipe：`rad_recipe_iq8r.txt`。

---

## 7. FP8 路径

| 项 | 值 |
|---|---|
| 仓库 | https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-fp8 |
| Revision | `b9465e10d25dcb8f63fa9490acc2fa62a15a78db` |
| 文件 | `qwen-image-2.1-fp8.rad` |
| 大小 | 17,266,532,352 字节（16.08 GiB） |
| 量化 | E4M3 per 128×128 block，bf16 scale |
| 引擎支持 | **2.9.0 README 明确拒绝**：“Legacy block-FP8 … containers from 1.x are refused at startup; use BF16, IQ8R, IQR-V4, EXL3-V3 or GGUF containers instead.” |
| 本次容器级复核 | **HEADER-ONLY PASS**：hf-mirror 首次 429；随后用 HTTP Range 取前 4 MiB，并按声明大小扩展为稀疏文件，`rad-info` 成功读取 header/directory/metadata/recipe。正文为 0，不是可用模型，未做推理。 |
| 结论 | `UNSUPPORTED`（引擎格式策略），不是“GPU 算子缺失”；容器格式本身是合法 RAD2 / qwenimage21 |

因此本轮无法按任务要求先跑 FP8 再跑 IQ8R；IQ8R 是 2.9.0 实际支持的路径。FP8 与 IQ8R 都是 8-bit，但数值语义不同（block-wise E4M3 vs rotated int8 + per-row/group scales），不能互相替代。

---

## 8. 复现性

- 源码、模型、构建产物均有 SHA256；
- 构建命令与 CMake 选项完整记录；
- 未修改上游源码（R04 的补丁将单独保存，不混入本构建）；
- 模型文件不进入 Git；位置与哈希在 manifest 中登记。

---

## 9. 未完成项

1. FP8 容器只做了 header-only 复核（4 MiB + 稀疏扩展），没有完整权重下载，也没有执行“引擎加载即拒绝”；需要在原生 Linux 上补做。
2. 官方 `ctest` 全量套件未跑（构建只选了运行所需 target）；R03 前可补 `ctest -L fast`。
3. 原生 Linux 构建未做（G7 = NOT_RUN）；WSL2 构建不能替代原生 Linux 验证。
