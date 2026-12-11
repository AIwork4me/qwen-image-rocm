# 复现指南 — QIR-KERNEL-2.0（CN）

环境基线：Windows 11 + WSL2 Ubuntu 24.04 + ROCm 7.2.4 + ROCDXG 1.2.2 + RX 7900 XTX（gfx1100）。
分支：`mission/qir-kernel-2.0-overnight-closure`（基线 HEAD `3c27fc0`）。

## 0. 前置资产

- Radiance 2.9.0 源码（upstream `acd90986`）+ 三补丁（`deliverables/QIR-RADIANCE-1.1/patches/`）
- 模型 `qwen-image-2.1-iq8r.rad`（SHA256 `99656ced…7dfb`，revision `6f3ec954`）
- ComfyUI 0.43.0（`b5a4321`）+ Qwen-Image-2.1 权重（bf16/int8_convrot 全套）
- torch `2.14.1+rocm7.2`（cp312）

## 1. Radiance 引擎构建与启动

```bash
# 1) 解源码并打三补丁（顺序固定）
tar xf radiance-2.9.0.tar.gz && cd radiance-2.9.0
for p in 0001-libr3d-register-attn-prefix-self.patch \
         0002-aql-wsl2-rocr-backend.patch \
         0003-libr3d-cross-platform-discovery-and-wide-attn.patch; do
  patch -p1 < ../$p
done
./build.sh --gfx1100        # 产物 build/bin/radiance + radiance_home/kernels/*.so

# 2) 启动（WSL2 必需环境变量由补丁自动引导，显式设置更稳）
export HSA_ENABLE_DXG_DETECTION=1
cat > /tmp/rad.yaml <<EOF
server: { host: 127.0.0.1, port: 8000, log: debug,
          radiance-home: $(pwd)/build/radiance_home }
models:
  qwen-image: { model: /path/qwen-image-2.1-iq8r.rad, tp: 1 }
EOF
cd build && ./bin/radiance --config /tmp/rad.yaml &

# 3) 生成（25/40 steps 正式协议）
curl -s localhost:8000/v1/images/generations -H 'Content-Type: application/json' -d '{
  "model":"qwen-image","size":"1024x1024","num_inference_steps":25,"seed":42,
  "prompt":"a photorealistic red fox sitting in a snowy forest at golden hour, 85mm lens, shallow depth of field",
  "response_format":"b64_json"}' | python3 -c "import json,sys,base64;open('out.png','wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"
```

预期（本机实测）：1024²/25 ≈ 23.8 s；1024²/40 ≈ 38.1 s；2048²/25 ≈ 137.5 s；2048²/40 ≈ 219.2 s（模型常驻热运行）。

## 2. W8A8 产品 kernel 独立验证

```bash
cd deliverables/QIR-KERNEL-2.0/product_kernels/iq8r
hipcc --offload-arch=gfx1100 -O3 -o iq8r_bench iq8r_w8a8_gemm.hip
HSA_ENABLE_DXG_DETECTION=1 ./iq8r_bench 4352 24576 4096
# 期望: W8A8 correctness: 0 mismatches PASS; ~23 TOPS vs bf16 ~11 TFLOPS (2.05x)
```

## 3. ComfyUI 对照环境（WSL2 专属坑全录）

```bash
python3 -m venv .venv && source .venv/bin/activate
# torch：aria2c 16 连接下载后本地安装（pip 单连接在本网络仅 ~380KB/s）
aria2c -x16 -s16 "https://download-r2.pytorch.org/whl/torch-2.14.1%2Brocm7.2-cp312-cp312-manylinux_2_28_x86_64.whl"
pip install torch-2.14.1+rocm7.2-*.whl        # 文件名必须规范（pip 拒绝自定义名）
pip install triton-rocm==3.8.0 --index-url https://download.pytorch.org/whl/rocm7.2
pip install -r requirements.txt -i https://pypi.org/simple   # 新包镜像缺失，直连可用
# 关键：torch 初始化即 abort 的解法
export HSA_ENABLE_DXG_DETECTION=1 ROCPROFILER_REGISTER_ENABLED=0
python main.py --listen 127.0.0.1 --port 8188     # bf16 24GB 卡须加 --lowvram
```

## 4. 基准测试纪律（先读再测）

1. **25/40 steps only**（20 steps 数据已全部降级 HISTORICAL_DIAGNOSTIC_ONLY）。
2. ComfyUI 图缓存：同 seed 同 prompt 重复提交=缓存命中秒回 — warm/hot 必须用偏移 seed（X01 协议 v1.3）。
3. p50 = 偶数样本线性插值；cold/warm/hot 定义与模型加载时间分离（K00 §3.6）。
4. 引擎切换前等待 VRAM 释放（`free_vram` 工具 >23,000 MiB），避免误导性 OOM。

## 5. 证据账本位置

- K01 性能：`~/qir/k20/evidence/K01/performance_raw.jsonl`（每请求一条 JSON）
- K03 dispatch census：`~/qir/k20/evidence/K03/aql_trace.csv`（33,131 行）+ census_*.json
- K06 microbench：`product_kernels/iq8r/k06_bench_output.txt`
- K10 稳定性：`~/qir/k20/evidence/K10/request_ledger.jsonl` + forensics.jsonl
- K09 评测：`~/qir/k20/evidence/K09/{radiance,comfyui_c1}/`
