# Activation Lifetime Report

Measured with torch profiler (1024²/2048² cached step) and a 0.2 s VRAM timeline.

## 1024²

- Resident INT8 DiT weights: 6.92 GB.
- Device peak 13.59 GB; DiT phase stable; VAE adds ~0.9 s.
- MLP gate_up output (4096×24576 BF16) is 192 MiB for one full tensor; it is
  produced and consumed in the fused SwiGLU/Down path without a second full copy.
- QKV activation is quantized once after Fused QKV; the three separate rotations
  are removed (quantization 62.8→52.5 ms/step in 1.0, 46.7 ms in 1.1).

## 2048²

- DiT phase peak 9.77 GB (weights 6.92 GB + activations/KV/workspace).
- VAE decode phase peak 26.5 GB; this is the runtime peak, not the 768 MiB
  gate_up tensor and not attention.
- Tiled VAE reduces the peak at a declared cost: 21.7 GB (+8.1 s), 13.3 GB
  (+10.9 s), 9.8 GB (+21.3 s).
- Prefix KV cache is the largest persistent DiT-side structure; no per-block
  duplicate was introduced.

## Not done

No custom workspace pool, no static buffer allocator, no MLP streaming. The
measured DiT-side footprint (9.8 GB at 2048²) leaves little Amdahl room for those
without changing the VAE peak, which dominates.
