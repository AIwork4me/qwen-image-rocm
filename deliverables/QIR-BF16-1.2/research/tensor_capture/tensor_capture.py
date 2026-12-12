#!/usr/bin/env python3
"""S03.4 — 轻量 Tensor Capture 工具（供孟总 Native Linux 产品环境使用）。

设计目标（任务书 §S03.4 红线）：
- 只采集指定 Module/Block/Step 的少量 Tensor（一个 Linear/Attention/FFN/DiT Block/一步
  Latent/一次 VAE 输入输出），不导出全部激活；
- 不改变生产计算路径（forward hook 只读复制，CPU 目的地，异步可选）；
- 每个捕获带元数据 + SHA256，供 WSL2 侧 D3 级 Replay；
- 显存纪律：捕获副本直接 .detach().to('cpu', non_blocking) 流出，无 GPU 端驻留累积；
  max_capture_gib 硬上限超限即拒（保产品不被采集拖垮）。

用法（ComfyUI 集成示例见 NATIVE_LINUX_VALIDATION_GUIDE）：
  from tensor_capture import CaptureSession
  cap = CaptureSession(out_dir="/data/captures/E0xxx", max_capture_gib=2.0)
  hook = cap.attach(model.transformer_blocks[0].attn.to_q)      # 捕获该 Linear
  ... 运行一步生产推理 ...
  cap.finish()   # 写 manifest.json（shape/dtype/stride/sha256/时间）
"""
from __future__ import annotations
import hashlib, json, threading, time
from pathlib import Path
import torch

class CaptureSession:
    def __init__(self, out_dir: str, max_capture_gib: float = 2.0):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_capture_gib * 2**30)
        self.captured_bytes = 0
        self.manifest: list[dict] = []
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._t0 = time.time()

    def _save(self, tag: str, t: torch.Tensor, kind: str, module: str) -> bool:
        if not torch.is_tensor(t):
            return False
        n = t.numel() * t.element_size()
        if self.captured_bytes + n > self.max_bytes:
            print(f"[capture] REJECT {tag}: budget {self.max_bytes} exceeded")
            return False
        cpu = t.detach().to("cpu", non_blocking=False).clone()   # 只读复制，不改生产路径
        path = self.dir / f"{tag}.pt"
        torch.save(cpu, path)
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                sha.update(chunk)
        self.captured_bytes += n
        self.manifest.append({
            "tag": tag, "kind": kind, "module": module, "file": path.name,
            "shape": list(t.shape), "dtype": str(t.dtype), "stride": list(t.stride()),
            "storage_offset": t.storage_offset(), "device": str(t.device),
            "sha256": sha.hexdigest(), "bytes": n, "wall_s": round(time.time() - self._t0, 3),
        })
        return True

    def attach(self, module: torch.nn.Module, tag: str, inputs: bool = True, output: bool = True):
        """只读 hook：不替换 forward，不改梯度，不改输入输出。"""
        def pre_hook(m, args, kwargs):
            if inputs:
                for i, t in enumerate(args):
                    if torch.is_tensor(t):
                        self._save(f"{tag}.in{i}", t, "input", repr(module)[:80])
            return None                                    # 原样放行

        def post_hook(m, args, output_t):
            if output and torch.is_tensor(output_t):
                self._save(f"{tag}.out", output_t, "output", repr(module)[:80])

        self._hooks.append(module.register_forward_pre_hook(pre_hook, with_kwargs=True))
        self._hooks.append(module.register_forward_hook(post_hook))
        return self._hooks

    def capture_now(self, tag: str, t: torch.Tensor):
        """显式单点捕获（如某步 Latent / VAE 输入输出）。"""
        self._save(tag, t, "explicit", "-")

    def finish(self) -> dict:
        for h in self._hooks:
            h.remove()
        man = {"schema": "qir-bf16-1.2-tensor-capture/1",
               "captured_files": len(self.manifest), "total_bytes": self.captured_bytes,
               "torch": torch.__version__, "captures": self.manifest}
        with open(self.dir / "manifest.json", "w") as f:
            json.dump(man, f, indent=1, ensure_ascii=False)
        print(f"[capture] {len(self.manifest)} files, {self.captured_bytes/2**20:.1f} MiB -> {self.dir}")
        return man
