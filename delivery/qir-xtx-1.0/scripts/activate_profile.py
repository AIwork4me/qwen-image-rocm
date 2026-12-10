
#!/usr/bin/env python3
"""Explicit, transactional profile activation. Default OFF; refuses without qualification."""
import argparse, json, sys, time, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import guard

def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"state": "OFF", "profile": None, "history": []}

def save_state(path: Path, st: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    tmp.replace(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", default=str(guard.STATE_DIR))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--solutions", default=None)
    ap.add_argument("--enable", action="store_true", help="required; activation is never implicit")
    ap.add_argument("--rollback", action="store_true")
    a = ap.parse_args()
    sd = Path(a.state_dir); sd.mkdir(parents=True, exist_ok=True)
    sp = sd / "state.json"; st = load_state(sp)
    if a.rollback:
        st["history"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "action": "rollback", "from": st.get("profile")})
        st["state"] = "OFF"; st["profile"] = None
        save_state(sp, st)
        print(json.dumps({"state": "OFF", "profile": None, "rollback": True}))
        return 0
    if not a.enable:
        print(json.dumps({"error": "activation requires --enable; default is OFF"}, indent=1)); return 4
    try:
        guard.check_hardware()
    except guard.GuardError as e:
        print(json.dumps({"error": "guard failed", "layer": e.layer, "message": e.message}, indent=1)); return 2
    if not a.solutions:
        print(json.dumps({"error": "no --solutions table supplied; refusing to activate"}, indent=1)); return 3
    table = guard.load_solution_table(Path(a.solutions))
    if table["status"] != "LOADED":
        print(json.dumps({"error": "solution table empty/absent", "status": table["status"],
                          "meaning": "no candidate is qualified for this host; stock remains active"}, indent=1)); return 3
    st["state"] = "ENABLED"; st["profile"] = a.profile
    st["history"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "action": "activate",
                          "profile": a.profile, "solutions_sha256": hashlib.sha256(Path(a.solutions).read_bytes()).hexdigest()})
    save_state(sp, st)
    print(json.dumps({"state": "ENABLED", "profile": a.profile}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
