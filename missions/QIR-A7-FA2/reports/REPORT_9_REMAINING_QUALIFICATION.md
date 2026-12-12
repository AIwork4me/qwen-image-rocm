# Report 9 — Remaining Product Qualification (out of this mission's scope)

## 本轮已取得的真实 FlashAttention 竞争证据
- 官方 Triton AMD FA2(2.8.4)四工作点 operator 级全胜 A7(Track P,
  5 进程配对 CI);官方 autotune 无额外增益(Track T)。
- A7 内核级长序列领先 8%,operator 级布局开销为败因(Report 7)。
- 真实权重 block-0:A7 PERF 与 FA02 统计咬合(±2.5%)。
- 数值:FA02 与 A7 同级合格;FA05 不合格;dispatch 证据链完整。

## 孟总 F0 待验证事项(不变)
- F0 私有资产仍 BLOCKED_BY_ASSET_ACCESS(9zzg/Hardwear 404);
  QIR_F0_HOOK 自测通道不变。本轮全部结论**不可**外推为"已战胜 F0"。

## Native Linux 待验证事项
- 本机全部结果为 WSL2 + ROCm 10.2 wheel 栈;Native Linux 复测清单:
  FA02 与 A7(T8a 后)同台四工作点 operator+block;E2E 25/40 步;
  温度/功耗/时钟记录;fa01-CK 在带宽充足环境的完整构建与复测。

## 完整生图质量待验证事项
- 单算子/单块重放 ≠ 生图质量;需 3+ 分辨率 D3 真实 Q/K/V 捕获
  (Native Linux 执行)后的全管线 A/B 与人工评审。
- 死亡域禁令依旧:本机禁止满驻留 DiT+VAE 组合(三次硬挂实证)。

## FA01(CK)遗留
- 版本错位证据与完整构建配方(fac_build_fa01.py + ck_x2 全树)已入库;
  代码生成在 develop 树上成功(gfx11 + RDNA bf16 覆盖生效)——若最终
  编译在本机超时/失败,记录为 BUILD_BLOCKED(网络预算约束),非性能结论。
