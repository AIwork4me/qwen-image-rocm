# External conditioning adapter — specification only

No adapter is shipped: Radiance has no external conditioning entry point, and on gfx1100 the model
has no native image path (17 ops would run on libavx/CPU). The minimum interface an engine patch
would expose:

```
POST /v1/images/generations
{
  "prompt": "...",                  # still required for tokenisation/metadata
  "conditioning": "base64(...)",    # [T_text, 4096] bf16, row-major, last layer before final norm
  "conditioning_dtype": "bf16",
  "conditioning_mask": [1,1,...],   # optional
  "size": "1024x1024"
}
```

Server-side checks: shape `[T,4096]`, dtype bf16, finite values, mask length `T`, no silent
truncation. The engine must skip `step_te`, bind the rows to the DiT input, and not load TE
weights. `TE_REMOVAL_MEMORY_SCOREBOARD.csv` records the ~7.66 GiB this would save (8.73 GiB with
the vision tower).
