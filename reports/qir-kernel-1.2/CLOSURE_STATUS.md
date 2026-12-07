# QIR-CLOSURE-1.0 — QIR 1.2 research hold

Original evidence snapshot: [cb29764](https://github.com/AIwork4me/qwen-image-rocm/tree/cb29764b0be0e2df5dbd41f575dd72c8af504b73), preserved on archive/qir-closure-1.0/pr-11-cb29764.
The frozen quality contract is unchanged. The historical reports, scoreboards and manifest describe that snapshot; this note and the revised FINAL_VERDICT.json govern current admission claims.

## Scientific reconciliation

- The observed 1024/2048 pixel-byte equality and 3.417 -> 2.210 s VAE improvement are retained as measured research results. The old VAE Tier S contract permits only residency/lifetime changes and requires float output equality. Conv2D decomposition is outside that contract. PIXEL_EXACT_OBSERVED is not strict Tier S admission. Full float RGBA, per-stage and prospective qualification are open.
- 18.96 GB and 16.25 GB are historical sampled peaks on W7900, not exact peak guarantees or physical RX 7900 XTX qualification. 20 ms polling can miss peaks. A new identity-bound sampler labels its result as a sampled lower bound, not exact peak.
- Attention issue/LDS-fed probe rates are measured references, not universal architectural upper bounds. CTA_Q=64 has no established >=2% DiT gain.
- QIR1.1's prior opt-in admission remains unchanged. The new QIR12 contiguous-QKV experiment is quarantined in the original archive, not applied to the qualified QIR1.1 implementation.
- All new QIR12 Conv2D and external attention library paths require explicit QIR12_ALLOW_UNQUALIFIED=1. The Conv2D path rejects temporal cache, casts, patches, non-HIP and other unsupported conditions. QIR12_DROP_FUSED is disabled pending safe recovery. These are engineering guards; no new physical performance claim is made.
- The latest pre-closure CI run 47768685431 passed 118 tests, skipped 1, and failed Ruff with 99 errors. No test was removed. Prior runs are historical.
- 72-pair quality, human review, new 100/20 soak, BF16 and Contract C remain incomplete. The seam evaluator still needs actual tile-coordinate/crop contract verification.

## Persistent evidence hold

The original ARTIFACT_MANIFEST.json has 62 repo entries and 14 local entries (561029260 bytes). The local entries refer to /opt/work/qir12. Some copies were reported on /workspace/qir-kernel-1.2, but the closure environment cannot read either path. No NFS verification or cross-container restoration has been performed.

Before merge, verify the real mount with findmnt -T /workspace/qir-kernel-1.2, then check all manifest entries by SHA256 and exact byte length against their persistent copies. Preserve the original relative paths or supply a verified explicit path mapping; do not overwrite mismatched files. Record missing/mismatched entries and atomic verified copies. Preserve a Git bundle and independently exercise restoration on the lab host. If a file is absent locally and from durable storage, mark it missing, not recovered. The historical manifest applies to the original archived commit, not later engineering edits.

## Remaining merge gates

1. Integrated CPU CI green and scope review.
2. Actual W7900 GPU regression of new guards/fallback and full raw RGBA/decoder stage qualification, or isolate all affected paths as unqualified research.
3. Full durable evidence verification and restore receipt.
4. Review exact main diff; do not activate production defaults or release.

Current disposition: HOLD for unresolved evidence and physical validation. No tag or release is authorized by this note.


---

## Superseded by QIR-CLOSURE-1.1 (2026-12-07)

The physical validation and evidence hold in this historical note were
superseded by QIR-CLOSURE-1.1. PR #11 was merged at
`858308cf8548d06d774e5df315e7ac147f049a44` after W7900 validation, and the
research milestone tag `qir-linux-research-1.2` was created. The owner waived
the NFS full-persistence gate; GitHub-first evidence and verified NFS copies are
documented in `reports/qir-linux-research-1.2/`. Historical experimental
results above are unchanged.
