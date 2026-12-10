# OpenVINO ↔ Radiance 集成（未完成，仅契约草案）

当前状态：`OPENVINO_HYBRID_INTEGRATION_PENDING`。

- OpenVINO 未安装（两个 Python 环境均 `find_spec('openvino') == None`）。
- Radiance 没有外部 conditioning 输入：`RadGenBatch` 只有 `token_ids`，没有 `prompt_embeds`。
- TE 与 DiT 在同一个 `.rad` 容器、同一个图里；COND pass 内部完成 TE + prefix KV。
- 要接入，至少需要：
  1. 一个接受 `[T_text, 4096] bf16` hidden states 的引擎入口；
  2. 一个跳过 `step_te` 的 COND 变体，把外部行绑定到 `m.b_tx`；
  3. 不加载 TE 权重的放置策略（`kGrpTxtIn`/TE 层），并在显存账上真实生效；
  4. 一个 HTTP/Python 适配器，负责 shape/layout/dtype/mask 校验。

在 gfx1100 上即使完成以上工作，仍需先补齐 17 个图像生成算子。
