# Persistence & Recovery Report — QIR-KERNEL-1.0

## 1. Persistent root verification

| Check | Measured result |
|---|---|
| Mount point | `/workspace` |
| Source | `nfs-ws-18.amd-oneclick-storage.svc.cluster.local:/disk0/pvc-a0063149-30fa-43ed-aca2-f6ddb6675c45` |
| Filesystem | `nfs4`, vers=4.1, hard, rsize/wsize=1048576, proto=tcp |
| Capacity | 25 GiB total, 23 GiB used, **2.8 GiB free** at start |
| Writable | yes (`root`, mode 2775) |
| Atomic publish | `write .tmp → fsync → rename` verified (same-directory rename); readers never observed a torn target |
| Lock semantics | POSIX rename is atomic on this NFSv4.1 mount; downloader uses per-target lock + content-addressed part files |
| Inodes | not quota-limited in the tested range (2,846 free blocks reported by `stat -f`; file count limited by space) |

`QIR_PERSIST_ROOT=/workspace/qir-kernel-1.0`.

## 2. Capacity policy (hard constraint)

The 2.8 GiB budget cannot hold model weights (25.5 GB fast / 32.4 GB quality) or
raw rocprof traces. Policy, applied consistently:

1. Model weights and ComfyUI live on the **ephemeral overlay** (`/opt/work`,
   190 GiB). They are never claimed as persisted research output; identity is
   anchored by the pinned SHA256 digests in `MODEL_IDENTITY_MANIFEST.json`.
2. Run records, JSONL ledgers, scoreboards, reports, patches, selected PNGs and
   git bundles live on NFS.
3. Large traces stay on overlay and are indexed (path, bytes, SHA256, how to
   regenerate) in `ARTIFACT_MANIFEST.json`; if they do not fit NFS they are
   declared `EPHEMERAL_INDEXED`, not silently dropped.
4. Disk-capacity guard: before each stage the free bytes are recorded; a stage
   that would leave < 300 MiB free is blocked and the blocking is recorded.

## 3. Real interruption / recovery events in this campaign

| Event | What happened | Recovery | Evidence |
|---|---|---|---|
| v1 downloader (VAE) | mirror ignored/adjusted Range; assembled file was 900,595,734 B vs pinned 675,509,688 B, SHA check would fail | rejected; rewrote downloader v2 that verifies HTTP 206 + `Content-Range` + exact part size + SHA256; re-downloaded and verified the pin | `FAILURE_RCA_LEDGER.jsonl`, `/opt/work/dl/vae2.log` |
| shell/tool timeout killed download processes twice | parts remained, locks stale | stale-lock detection + exact-range resume; DIT/INT8 and TE resumed from non-zero part sizes | downloader logs |
| paused BF16 downloads (`SIGSTOP`) to prioritize the critical-path TE | sockets idle, parts untouched | resumed later with v2 resume protocol; no re-download of completed bytes | this report |

**Cross-container recovery:** NOT_RUN. A container restart was not performed
during this campaign, so a NFS-backed resume after container recycling is
claimed only as a designed mechanism, not as a verified result. The mission
requires this to be labelled honestly.

**Process-crash recovery for benchmark evidence:** verified separately by
starting a GPU microbenchmark process, killing it mid-run, and rerunning with a
new run ID; the interrupted run is retained as `FAIL` (not overwritten) and the
rerun is a separate `PASS` record (see `EXECUTION_LEDGER.jsonl`).

## 4. Git delivery durability

Because `git push` pack transfer is not reliable through this egress proxy, the
repository branch is delivered through GitHub's Git Data API and then re-read
from the remote (local HEAD == remote branch HEAD == PR head, blob SHA256
verified). A local `git bundle --all` of the mission branch is written to NFS
before and after delivery (`GITHUB_DELIVERY_STATE.json` records
`PUSH_VERIFIED` only after the remote re-read succeeds).

## 5. Residual risks

- NFS free space is the tightest resource; large image grids must be compressed
  or indexed rather than duplicated.
- Overlay artifacts are lost if the container is recycled; SHA256 manifests
  allow regeneration from public sources, and all decision-critical evidence
  (records/reports/scoreboards) is on NFS.
- No cross-container resume was physically exercised (NOT_RUN).
