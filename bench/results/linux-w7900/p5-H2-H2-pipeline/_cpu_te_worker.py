
import json
import os
import sys
import time
from importlib import import_module

sys.path.insert(0, "/workspace/qwen-image-rocm/phase2-comfyui/ComfyUI")
torch = import_module('torch')
comfy_sd = import_module('comfy.sd')

text, out_path = sys.argv[1], sys.argv[2]

t0 = time.perf_counter()
clip = comfy_sd.load_clip(
    ckpt_paths=["/workspace/qwen-image-rocm/weights/comfyui-split/text_encoders/qwen3vl_8b_bf16.safetensors"],
    embedding_directory="/workspace/qwen-image-rocm/phase2-comfyui/ComfyUI/models/embeddings",
    clip_type=comfy_sd.CLIPType.QWEN_IMAGE,
    model_options={"load_device": torch.device("cpu"),
                   "offload_device": torch.device("cpu")})
load_s = time.perf_counter() - t0

t0 = time.perf_counter()
tokens = clip.tokenize(text)
tok_s = time.perf_counter() - t0
t0 = time.perf_counter()
cond_out = clip.encode_from_tokens_scheduled(tokens)
cond = cond_out[0][0] if isinstance(cond_out, list) else cond_out
enc_s = time.perf_counter() - t0

torch.save({"cond": cond.cpu(), "device": "cuda"}, out_path)
print("", file=sys.stderr)
meta = {"load_s": round(load_s, 2), "tokenize_s": round(tok_s, 4),
        "encode_s": round(enc_s, 3), "shape": list(cond.shape),
        "dtype": str(cond.dtype), "file_bytes": os.path.getsize(out_path)}
json.dump(meta, open(out_path + ".meta.json", "w"), indent=1)
print(json.dumps(meta))
