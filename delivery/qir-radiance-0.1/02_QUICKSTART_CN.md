# Linux Quickstart（仅 RDNA4 或已移植 gfx1100 的构建）

> 在 gfx1100 上按本文件启动时，17 个图像算子会被放到 libavx（CPU），不会报错，但没有原生
> gfx1100 图像路径；性能未测，预期不可用。

```bash
# 1. 固定源码
git clone https://github.com/elestril/radiance.git
cd radiance && git checkout be9bcf820d64efac4bb60975dd13c68537d2da58

# 2. 构建（ROCm 10.1 或 7.2；gfx1201 示例）
./build.sh
# 或：cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'

# 3. 模型（约 16.13 GiB）
mkdir -p /srv/models/rad && cd /srv/models/rad
curl -LC - -O https://huggingface.co/StillDeadcode/radiance-qwen-image-2.1-iq8r/resolve/main/qwen-image-2.1-iq8r.rad

# 4. 单卡配置（RDNA4 32GB；gfx1100 不要用）
cat > radiance.yaml <<'YAML'
server: { port: 8000 }
models:
  qwen-image:
    model: /srv/models/rad/qwen-image-2.1-iq8r.rad
    tp: 1
    max-model-len: 8192
YAML

export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml

# 5. 第一张图
curl -s localhost:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image","prompt":"a lighthouse on a cliff at sunset","size":"1024x1024","seed":42}' \
  | python3 -c 'import sys,json,base64;open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'

# 6. 真实 dispatch 证据
#    debug-graph: true 打印每个 op 与其 kernel；rad-kbench 测 kernel；
#    确认 gemm_nt_q 的实际 dtype/行号，不要只看文件名。
```

2048²/40 步需要 `max-model-len: 16384`，单卡 24 GB 不可行（静态估算约 45 GiB）。
