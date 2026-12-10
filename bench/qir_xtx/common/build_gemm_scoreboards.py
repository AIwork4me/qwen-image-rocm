
import json, csv, pathlib, statistics as st, sys
base = pathlib.Path(r"C:\Users\Rocm\Desktop\Meng\repo\campaign\qir-xtx-1.0")
src = base / "windows_native" / "X03" / "gemm_runs.jsonl"
rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
out = base / "windows_native" / "X03"
# native scoreboard
with open(out/"NATIVE_GEMM_EXACT_SCOREBOARD.csv","w",newline="",encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["M","N","K","role","stock_TN_ms","candidate_NN_ms","stock_tflops","candidate_tflops",
                "speedup_candidate_vs_stock","raw_bytes_equal","differing_elements","max_abs_err",
                "repeatability_run_to_run","admission_status","reason"])
    for r in rows:
        s = r["shape"]
        w.writerow([s["M"],s["N"],s["K"],r["role"],round(r["A_median_ms"],4),round(r["B_median_ms"],4),
                    round(r["A_tflops"],2),round(r["B_tflops"],2),round(r["speedup_B_vs_A"],4),
                    r["cmp_TN_vs_NN"]["raw_bytes_equal"],r["cmp_TN_vs_NN"]["differing_elements"],
                    r["cmp_TN_vs_NN"]["max_abs_err"],"TRUE(separate 3x confirmation)",
                    "NOT_ADMITTED_EXACT" if not r["cmp_TN_vs_NN"]["raw_bytes_equal"] else "EXACT_SURVIVOR",
                    "NN layout changes reduction order; not byte-identical; also slower"])
# 36 slot matrix
shapes = [(r["shape"]["M"],r["shape"]["N"],r["shape"]["K"],r["role"]) for r in rows]
by = {(r["shape"]["M"],r["shape"]["N"],r["shape"]["K"]): r for r in rows}
with open(base/"GEMM_36_SLOT_QUALIFICATION_MATRIX.csv","w",newline="",encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["slot","platform","M","N","K","role","stock_ms","best_exact_ms","exact_accelerated",
                "stock_fallback","executed","admission_status","evidence_path"])
    i=0
    for (M,N,K,role) in shapes:
        i+=1; r=by[(M,N,K)]
        w.writerow([i,"windows_native_rocm7141",M,N,K,role,round(r["A_median_ms"],4),"", "FALSE","TRUE","TRUE",
                    "EXACT_NO_GAIN_STOCK_RETAINED","campaign/qir-xtx-1.0/windows_native/X03/gemm_runs.jsonl"])
    for (M,N,K,role) in shapes:
        i+=1
        w.writerow([i,"wsl2_rocm102",M,N,K,role,"","","FALSE","FALSE","FALSE","NOT_EXECUTED_BLOCKED_WSL_NOT_INSTALLED",
                    "campaign/qir-xtx-1.0/wsl2/X00/WSL2_TRACK_BLOCKER.json"])
# summary
with open(out/"NATIVE_GEMM_SUMMARY.json","w",encoding="utf-8") as f:
    json.dump({
      "shapes": len(rows),
      "stock_median_ms_total": round(sum(r["A_median_ms"] for r in rows),3),
      "nn_median_ms_total": round(sum(r["B_median_ms"] for r in rows),3),
      "nn_speedup_geomean": round(st.geometric_mean([r["speedup_B_vs_A"] for r in rows]),4),
      "raw_equal_count": sum(1 for r in rows if r["cmp_TN_vs_NN"]["raw_bytes_equal"]),
      "max_tflops_stock": max(r["A_tflops"] for r in rows),
      "min_tflops_stock": min(r["A_tflops"] for r in rows),
      "rocm": "7.14.1"
    }, f, indent=1)
print("scoreboard rows", len(rows), "raw_equal", sum(1 for r in rows if r["cmp_TN_vs_NN"]["raw_bytes_equal"]))
print("geomean NN speedup", round(st.geometric_mean([r["speedup_B_vs_A"] for r in rows]),4))
print("stock tflops range", round(min(r["A_tflops"] for r in rows),1), round(max(r["A_tflops"] for r in rows),1))
