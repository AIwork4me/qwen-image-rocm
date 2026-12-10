
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import guard

def test_lookup_solution_exact_match():
    table = {"entries": [{"M":"4096","N":"4096","K":"4096","dtype":"bf16","solution":"s1"}]}
    assert guard.lookup_solution(table, 4096, 4096, 4096)["solution"] == "s1"
    assert guard.lookup_solution(table, 4096, 4096, 4097) is None

def test_empty_table_status():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/"t.csv"; p.write_text("M,N,K,dtype,solution\n", encoding="utf-8")
        st = guard.load_solution_table(p)
        assert st["status"] == "EMPTY"

def test_missing_table_is_absent():
    st = guard.load_solution_table(Path("does/not/exist.csv"))
    assert st["status"] == "ABSENT" and st["entries"] == []

def test_manifest_hash_mismatch_fails_closed():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); (d/"a.txt").write_text("hello", encoding="utf-8")
        man = {"files": {"a.txt": {"sha256": "0"*64}}}
        (d/"MANIFEST.json").write_text(json.dumps(man), encoding="utf-8")
        try:
            guard.check_package_integrity(d/"MANIFEST.json")
        except guard.GuardError as e:
            assert e.layer == "package_integrity"
        else:
            raise AssertionError("must reject a bad hash")

def test_wrong_arch_rejected():
    orig = guard.gpu_identity
    guard.gpu_identity = lambda: {"available": True, "name": "X", "arch": "gfx1101",
                                  "vram_bytes": 25_000_000_000, "vram_gib": 23.3, "hip": "7.14"}
    try:
        guard.check_hardware()
    except guard.GuardError as e:
        assert e.layer == "gpu_identity"
    else:
        raise AssertionError("must reject non-gfx1100")
    finally:
        guard.gpu_identity = orig
