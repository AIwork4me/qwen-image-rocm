# G02 Fresh-Worker Recovery and Lifecycle Assurance

## Owned-process lifecycle

`worker.py` was corrected during this mission. The original launcher exited on
SIGTERM without stopping the ComfyUI child, which was physically reproduced
(the child stayed alive and kept the port). The fixed launcher:

- starts the child in a new session (`start_new_session=True`),
- installs SIGTERM/SIGHUP handlers that run the same cleanup path as Ctrl-C,
- sends SIGTERM to the owned child group, waits 15 s, then SIGKILLs only that
  group,
- never signals a PID it did not create.

## Physical lifecycle matrix (`G02_LIFECYCLE_MATRIX.json`)

| Case | Result |
|---|---|
| SIGINT launcher | PASS, rc 130, child gone |
| SIGTERM launcher | PASS, rc 130, child gone (after fix) |
| startup timeout 0.1 s | PASS, rc 78, no orphan |
| port already bound | PASS, non-zero, no service |
| existing TunableOp cache conflict | PASS, rc 78, no activation |
| external `PYTORCH_TUNABLEOP_ENABLED=1` | PASS, rc 78, refused |
| repeated start on same port | PASS, second refused |

## Activation rejection / tainted worker

`G02_ACTIVATION_MATRIX.json` exercises real ComfyUI boots with mutated copies of
the package (manifests rebuilt so the package itself is valid):

| Case | Result |
|---|---|
| wrong CSV hash vs profile | rc 78, `WORKER_RETIRED`, no HTTP |
| missing CSV | rc 78, `WORKER_RETIRED`, no HTTP |
| unsupported gfx profile | rc 78, `WORKER_RETIRED`, no HTTP |
| table activates but 4096³ self-test is not bitwise | rc 78, `WORKER_RETIRED`, no HTTP |

The last case is the tainted-worker injection: a valid package with a valid
but non-bitwise solution ID (`-1140856056`, known from the historical
enumeration ledger to differ from stock by max_abs 0.125). Activation mutates
TunableOp state, the numerical self-test fails, the activation rolls back and
marks the process TAINTED, and the adapter retires the worker with exit 78.

## Fresh stock after taint

A new stock worker from the clean installed package (link present, all flags
off) generated the frozen 1024²/24-step workflow with pixel SHA256
`71c5634a3d74a6532bacafde5d7e432e8f7f003b8cee47547b44337a71727254`, identical
to the original stock and to the combined arm.

## Not overclaimed

The launcher supervises startup and owned-child shutdown. It is not a
continuous runtime watchdog and does not automatically restart a crashed
inference loop. This limitation is recorded instead of being advertised as
automatic recovery.
