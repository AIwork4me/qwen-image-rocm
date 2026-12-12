# W02 — Runtime 决策记录（ADR）

- **决策**：保留 AQL 后端，新增“无 KFD 的 ROCr 运行模式”；不实现 HIP backend、不实现 KFD 模拟器。
- **依据**：
  1. W01 真机证明 `hsa_queue_create` + AQL dispatch + code object 加载 + 完成信号在 WSL2 可用且数值正确。
  2. Radiance 的提交路径（AQL packet、doorbell、隐式 kernarg）本来就是公开 HSA；KFD 只用于辅助服务，均可降级。
  3. HIP 路线需要重写全部提交路径，收益为负。
- **被否决的方案**：
  - 伪造 `/dev/kfd` 或 ioctl 响应：任务书禁止，且无法提供真实语义。
  - 以 libref（host 参考实现）顶替缺失 band：属于隐式 CPU fallback，禁止。
  - 降低分辨率/步数/精度换取通过：禁止。
- **验证**：首次 1024²/20 步真实图像、10,032 条 dispatch 轨迹、固定种子逐字节一致（见 W05）。
- **回滚**：所有改动以 patch 形式提供（`patches/0002`、`patches/0003`），可单独回退；原生 Linux 行为不变（KFD 存在时走原路径）。
