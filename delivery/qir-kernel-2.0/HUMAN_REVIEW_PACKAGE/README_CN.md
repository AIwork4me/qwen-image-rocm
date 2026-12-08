# 人工盲测包（QIR-KERNEL-2.0）

每个 `*_AB.png` 是同一提示词/种子/分辨率下的 A/B 两张图。

**重要：本目录中所有 A/B 对在解码像素上逐位一致**（见 ../evidence/QUALITY_PIXEL_MANIFEST.json）。因此人工评审在这些点上不可能看出差异；人工评审仍需要覆盖未测量的编辑/长提示词/文字任务，状态为 `HUMAN_REVIEW_PENDING`。

`REVIEW_KEY.json` 记录 A/B 对应的真实臂，供评审组织者使用；评审者只看 `*_AB.png`。
