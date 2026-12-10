# F0 / ComfyUI 集成契约

本轮**没有**接触真实 F0 源码，因此只定义契约，不声称完成适配。

## 必需输入（缺一不可）
1. F0 源码 commit 与依赖锁文件。
2. 模型：DiT / TE / VAE 的 SHA-256 与 revision。
3. Workflow：T2I 与 Editing 的完整 JSON（含 sampler/scheduler/sigmas/CFG）。
4. 输入：prompt、conditioning 原始字节、initial latent 原始字节、reference image。
5. 生命周期：worker 启动/复用/重启策略，显存驻留契约。

## 适配点
- `optimized_attention` 注入点：必须保持 block-causal 语义，不得引入近似。
- VAE `CausalConv3d`：仅当 `weight.shape[2] == 1` 时允许 Conv2D 特化；否则回退。
- QKV：本轮证明 fused 不位级一致，**不建议**接入。
- GEMM：无合格表，保持 Stock。

## 最小复现
```bash
python scripts/preflight.py --json
python scripts/benchmark_ab.py --shapes 4096x4096x4096,8160x4096x4096
python scripts/validate_quality.py ref.png out.png
```

## 禁止
- 现场 Autotune
- 未登记 solution
- 以"图看起来一样"替代位级比较
