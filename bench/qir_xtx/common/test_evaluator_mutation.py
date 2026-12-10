
"""Mutation matrix: the evaluator must reject every dangerous input."""
import sys, pathlib, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numerical as N

def expect_reject(name, fn):
    try:
        fn()
    except N.QualificationError as e:
        return {"case": name, "rejected": True, "error": str(e)[:120]}
    return {"case": name, "rejected": False, "error": None}

def expect_accept(name, fn):
    try:
        fn(); return {"case": name, "accepted": True}
    except N.QualificationError as e:
        return {"case": name, "accepted": False, "error": str(e)[:160]}

torch.manual_seed(0)
ref = torch.randn(64, 48, dtype=torch.bfloat16)
cases = []
cases.append(expect_reject("wrong_shape", lambda: N.compare(ref, torch.randn(48, 64, dtype=torch.bfloat16))))
cases.append(expect_reject("wrong_dtype", lambda: N.compare(ref, ref.float())))
cases.append(expect_reject("wrong_declared_shape", lambda: N.compare(ref, ref.clone(), shape=(48, 64))))
cases.append(expect_reject("nan", lambda: N.compare(ref, torch.full_like(ref, float("nan")))))
cases.append(expect_reject("inf", lambda: N.compare(ref, torch.full_like(ref, float("inf")))))
cases.append(expect_reject("not_tensor", lambda: N.compare(ref, [[1, 2]])))
z = ref.clone(); z[0, 0] = 0.0
nz = ref.clone(); nz[0, 0] = -0.0
cases.append(expect_reject("signed_zero_byte_flip", lambda: N.compare(z, nz)))
b = ref.clone(); b.view(torch.uint8)[0] = b.view(torch.uint8)[0] ^ 1
cases.append(expect_reject("single_byte_flip", lambda: N.compare(ref, b)))
same = ref.clone()
cases.append(expect_accept("identical", lambda: N.compare(ref, same)))
print("\n".join(f"{c}" for c in cases))
if not all(c.get("rejected") if "rejected" in c else c.get("accepted") for c in cases):
    print("MUTATION_SUITE_FAILED"); sys.exit(1)
print("MUTATION_SUITE_PASSED", len(cases))
