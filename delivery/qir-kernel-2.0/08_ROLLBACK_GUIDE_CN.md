# 回滚指南（一键、可验证）

## 1. 临时回滚（推荐先做）

不改任何文件，只改一个环境变量后重启 ComfyUI：

```bash
QIR20_EXACT_GEMM=off <原来的 ComfyUI 启动命令>
```

验证：日志不再出现 `[qir20] exact_gemm enabled=True`；`QIR-2.0 Exact GEMM
Status` 节点显示 `enabled=false, reason=disabled by QIR20_EXACT_GEMM=off`。

## 2. 永久回滚（移除自定义节点）

```bash
cd /opt/qir-kernel-2.0          # 或你的 QIR20_INSTALL_DIR
scripts/rollback.sh /path/to/ComfyUI
```

脚本行为：

1. 删除 `ComfyUI/custom_nodes/qir20_exact_gemm` 符号链接；
2. 如存在 `.qir20.bak.*`，恢复安装前的节点；
3. 默认保留 `/opt/qir-kernel-2.0` 安装副本（便于复验）。

重启 ComfyUI。

## 3. 完全清除

```bash
QIR20_PURGE=1 scripts/rollback.sh /path/to/ComfyUI
```

## 4. 验证确实回到原路径

```bash
<comfyui python> - <<'PY'
import torch
import torch.cuda.tunable as t
print("tunable enabled:", t.is_enabled())
print("tuning enabled:", t.tuning_is_enabled())
PY
```

期望：`tunable enabled: False`（或进程根本没导入交付包）。

再做一次 1024x1024/24-step 生成，与回滚前的 baseline 解码像素比较；
应完全一致（本优化是 bitwise exact，不应有“回滚后图像变化”）。

## 5. 不会影响的东西

- 模型权重、VAE、文本编码器；
- ComfyUI 源码；
- 孟总 Runtime 源码；
- 其他模型/其他 GPU 的默认路径（fail-closed）。
