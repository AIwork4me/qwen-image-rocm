# G02 Real Rollback and Fresh-Stock Recovery

## Sequence executed

1. Installed `/opt/work/qir-install-g02` into a clean ComfyUI 0.43.0 tree
   (`/opt/work/ComfyUI_g02`) at pinned commit
   `b5a432157de6b8884f81104cd02926adf4d597e4`. The install created only one
   owned symlink under `custom_nodes/`; all optimisations remained OFF.
2. Ran a real stock worker and generated 1024×1024 / 24-step with frozen
   conditioning and the frozen seed-42 latent. Pixel SHA256
   `71c5634a3d74a6532bacafde5d7e432e8f7f003b8cee47547b44337a71727254`.
3. Started an EXACT GEMM worker and a combined EXACT GEMM + Conv2D VAE worker.
   Both produced the same pixel hash. The oracle recorded 4609 explicit
   rocBLAS solution calls; the VAE adapter recorded 189 Conv2D hits and zero
   fallbacks.
4. Stopped each worker with SIGINT. The launcher's owned child exited in all
   cases (`child_gone=true`).
5. Ran `scripts/rollback.sh /opt/work/ComfyUI_g02`. The owned link was removed;
   the package directory was retained. A second rollback was a safe no-op.
6. Started a plain ComfyUI process without the QIR dispatch custom node and
   generated the same frozen workflow. Pixel SHA256 was again
   `71c5634a...`; the stock computation was fully restored.
7. Re-installed the fixed package as a new versioned directory
   `/opt/work/qir-install-g02b` (the old package was left intact), because the
   first rollback also served as a live migration after the SIGTERM fix.

## Findings

- Rollback does not delete the package, user files, model files or caches.
- No TunableOp environment variables were needed or set.
- After rollback, the ComfyUI tree contains no `qir21_dispatch` node.
- A fresh stock generation after the tainted-worker test also reproduced
  `71c5634a...`.

## Limitation

The 512² fresh-prompt smoke runs were not pixel-deterministic across workers
(the text encoder path differs run to run in this stack). All numerical gates
therefore use frozen conditioning and a frozen initial latent, exactly as the
historical reference did. The rollback/restore claim above uses those frozen
inputs.
