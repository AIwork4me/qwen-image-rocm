# QIR-KERNEL-1.0 Recovery Runbook

## Persistent root
`/workspace/qir-kernel-1.0` (NFSv4.1, 25 GiB, 2.8 GiB free at start). Evidence:
run records, JSONL ledgers, SHAs, reports, 513 MB repo snapshot.

## If the container is recycled
1. Recreate `/opt/work` (ephemeral) and re-run `git clone`/Gitee checkout of ComfyUI
   b5a4321 (tree must equal 283f983d7be92cc3f396b9843dfe0ac0e596119e).
2. Recreate the venv: `python3 -m venv --system-site-packages`, add a `.pth` to
   `/opt/venv/lib/python3.12/site-packages`, install ComfyUI requirements minus
   `comfyui-workflow-templates`, install comfy-kitchen==0.2.40.
3. Re-download the six model files from ModelScope
   `Comfy-Org/Qwen-Image-2.1` (fast) or hf-mirror; verify against
   `MODEL_IDENTITY_MANIFEST.json` SHA256. Never trust size alone.
4. Restore the repo snapshot `artifacts/qir_repo_snapshot_*.tar.gz` and run
   `pytest tests/qir_kernel`, then re-run the experiment manifest recorded in
   `EXPERIMENT_REGISTRY.jsonl`.
5. GPU lease: verify `rocm-smi --showuniqueid` equals
   `0x20ce0bf9cd50a8c2`; no other process on the GPU.

## Crash during a benchmark
- Result dirs are immutable: a rerun uses a new `--date`; the failed run stays.
- `ComfyServer.start` refuses a bound port and verifies its own boot log, so an
  orphan listener cannot impersonate a fresh run.
- Stale downloader locks are safe to delete only after confirming no process holds
  the target; v2 verifies Range + SHA before publishing.

## Cross-container resume
Not physically exercised in this campaign (NOT_RUN). The above is a designed
procedure, not a verified result.
