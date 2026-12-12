#!/usr/bin/env python3
"""QIR-BF16-1.2-FINAL ledger tool (CPU-only, stdlib only).

维护四个台账文件（deliverables/QIR-BF16-1.2/ 下）：
  FINAL_CAMPAIGN_PLAN.json   任务顺序与依赖（引导后只读）
  FINAL_TASK_LEDGER.json     F00-F16 + S00-S12 逐任务状态
  EXPERIMENT_REGISTRY.json   E0001-... 全部实验
  CANDIDATE_REGISTRY.json    T01-T18 全候选裁决

用法（每条命令只改传入的字段，其余保留）：
  ledger_tool.py task  --id F04 [--status S] [--exp E0014,E0015] [--evidence P] [--decision D]
                        [--failure T] [--notes T] [--decision-detail T]
  ledger_tool.py exp   --id E0014 --task F04 --title T [--stage S] [--fixture F] [--decision D]
                        [--evidence P] [--gpu-seconds N] [--result-json P] [--notes T]
  ledger_tool.py cand  --id T08 [--decision D] [--numerical G] [--perf T] [--vram T]
                        [--block-net T] [--rank T] [--notes T]
  ledger_tool.py show  [--task F04] [--cand T08]
  ledger_tool.py table   # 紧凑总览

status 词表: PENDING IN_PROGRESS DONE PARTIAL BLOCKED FAIL NOT_APPLICABLE
候选裁决词表（任务书 §4）: QUALIFIED_SPEEDUP NO_SPEEDUP NUMERICAL_MISMATCH RESOURCE_LIMIT
                          NOT_APPLICABLE UNSUPPORTED BLOCKED_BY_VERIFIED_EXTERNAL_DEPENDENCY PENDING
"""
from __future__ import annotations
import argparse, datetime as dt, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parent.parent                       # deliverables/QIR-BF16-1.2
F_PLAN = D / "FINAL_CAMPAIGN_PLAN.json"
F_TASK = D / "FINAL_TASK_LEDGER.json"
F_EXP = D / "EXPERIMENT_REGISTRY.json"
F_CAND = D / "CANDIDATE_REGISTRY.json"

def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")

def load(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def save(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")
    tmp.replace(p)

def by_id(items, key, val):
    for it in items:
        if it[key] == val:
            return it
    raise SystemExit(f"unknown {key}={val!r}")

def csv(s):
    return [x.strip() for x in (s or "").split(",") if x.strip()]

def merge_list(cur, add):
    out = list(cur or [])
    for x in add:
        if x not in out:
            out.append(x)
    return out

def cmd_task(a):
    led = load(F_TASK); t = by_id(led["tasks"], "task_id", a.id)
    if a.status: t["status"] = a.status
    if a.exp: t["experiment_ids"] = merge_list(t.get("experiment_ids"), csv(a.exp))
    if a.evidence: t["evidence"] = merge_list(t.get("evidence"), csv(a.evidence))
    if a.decision: t["final_decision"] = a.decision
    if a.decision_detail: t["decision_detail"] = a.decision_detail
    if a.failure: t["failure_reason"] = a.failure
    if a.notes: t["notes"] = a.notes
    t["updated"] = now()
    save(F_TASK, led); print(f"task {a.id}: status={t['status']} decision={t['final_decision']}")

def cmd_exp(a):
    reg = load(F_EXP)
    rec = next((r for r in reg["experiments"] if r["exp_id"] == a.id), None)
    if rec is None:
        rec = {"exp_id": a.id, "task_id": a.task, "title": a.title, "created": now()}
        reg["experiments"].append(rec)
        reg["experiments"].sort(key=lambda r: r["exp_id"])
    for k, v in (("task_id", a.task), ("title", a.title), ("stage", a.stage), ("fixture", a.fixture),
                 ("decision", a.decision), ("evidence", a.evidence), ("notes", a.notes)):
        if v:
            rec[k] = v
    if a.result_json:
        try:
            rec["result"] = load(Path(a.result_json))
        except (OSError, json.JSONDecodeError) as e:
            rec["result"] = {"error": f"unreadable: {e}"}
    if a.gpu_seconds is not None:
        rec["gpu_busy_seconds"] = a.gpu_seconds
    rec["updated"] = now()
    reg["updated"] = now()
    save(F_EXP, reg)
    if a.task:
        led = load(F_TASK); t = by_id(led["tasks"], "task_id", a.task)
        t["experiment_ids"] = merge_list(t.get("experiment_ids"), [a.id])
        t["updated"] = now(); save(F_TASK, led)
    print(f"exp {a.id}: task={rec.get('task_id')} decision={rec.get('decision')}")

def cmd_cand(a):
    reg = load(F_CAND); c = by_id(reg["candidates"], "candidate_id", a.id)
    if a.decision: c["final_decision"] = a.decision
    if a.numerical: c["numerical_grade"] = a.numerical
    if a.perf: c["perf_summary"] = a.perf
    if a.vram: c["extra_vram"] = a.vram
    if a.block_net: c["block_net_benefit"] = a.block_net
    if a.rank: c["final_rank"] = a.rank
    if a.notes: c["notes"] = a.notes
    if a.exp: c["experiment_ids"] = merge_list(c.get("experiment_ids"), csv(a.exp))
    c["updated"] = now()
    save(F_CAND, reg); print(f"cand {a.id}: decision={c['final_decision']} numerical={c.get('numerical_grade')}")

def cmd_show(a):
    if a.task:
        t = by_id(load(F_TASK)["tasks"], "task_id", a.task); print(json.dumps(t, ensure_ascii=False, indent=1))
    if a.cand:
        c = by_id(load(F_CAND)["candidates"], "candidate_id", a.cand); print(json.dumps(c, ensure_ascii=False, indent=1))

def cmd_table(a):
    led = load(F_TASK)
    print("== TASKS ==")
    for t in led["tasks"]:
        print(f"{t['task_id']:5} {t['status']:14} exp={','.join(t.get('experiment_ids') or []):28} dec={t['final_decision']}")
    reg = load(F_CAND)
    print("== CANDIDATES ==")
    for c in reg["candidates"]:
        print(f"{c['candidate_id']:4} {c['final_decision']:44} num={c.get('numerical_grade') or '-':10} rank={c.get('final_rank') or '-'}")
    ex = load(F_EXP)["experiments"]
    print(f"== EXPERIMENTS ({len(ex)}) ==")
    for r in ex:
        print(f"{r['exp_id']} {r.get('task_id','?'):4} {r.get('decision') or '-':34} {r.get('title','')[:70]}")

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("task"); p.add_argument("--id", required=True)
    for k in ("status", "exp", "evidence", "decision", "failure", "notes", "decision-detail"):
        p.add_argument(f"--{k}")
    p.set_defaults(fn=cmd_task)
    p = sub.add_parser("exp"); p.add_argument("--id", required=True)
    for k in ("task", "title", "stage", "fixture", "decision", "evidence", "result-json", "notes"):
        p.add_argument(f"--{k}")
    p.add_argument("--gpu-seconds", type=float); p.set_defaults(fn=cmd_exp)
    p = sub.add_parser("cand"); p.add_argument("--id", required=True)
    for k in ("decision", "numerical", "perf", "vram", "block-net", "rank", "notes", "exp"):
        p.add_argument(f"--{k}")
    p.set_defaults(fn=cmd_cand)
    p = sub.add_parser("show"); p.add_argument("--task"); p.add_argument("--cand"); p.set_defaults(fn=cmd_show)
    p = sub.add_parser("table"); p.set_defaults(fn=cmd_table)
    a = ap.parse_args(argv); a.fn(a); return 0

if __name__ == "__main__":
    sys.exit(main())
