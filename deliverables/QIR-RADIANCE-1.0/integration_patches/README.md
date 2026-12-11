# integration_patches

本目录**没有**可直接合入产品的补丁。原因：R08 没有任何 T1 项。

未来补丁应遵循：
- 一个补丁只做一件事；
- 与实验性 kernel 分开提交；
- 附 CPU/GPU 数值证据、性能证据、回滚说明；
- 不把 Qwen 非商用权重/容器带进产品仓库；
- 不修改采样步数/分辨率/CFG 来“换性能”。

当前唯一已生成的补丁是 `../patches/0001-libr3d-register-attn-prefix-self.patch`，它只修复 libr3d 的注册缺口，不是产品集成补丁。
