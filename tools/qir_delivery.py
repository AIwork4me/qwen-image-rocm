"""Deliver a mission branch through the GitHub Git Data API.

The egress proxy terminates git pack transfers, so this script publishes the
same content as a normal commit would: blobs -> tree(base_tree=parent tree) ->
commit(parent=stacked base) -> ref. It never prints credentials and verifies the
remote ref/tree/blob SHA after writing.

Usage:
  python tools/qir_delivery.py --repo AIwork4me/qwen-image-rocm \
      --branch mission/qir-kernel-1.0-rdna3-dit-acceleration \
      --base 538aca6eaaa0a6b3b734ea93948fdf1e58c35203 \
      --paths-file /tmp/qir_paths.txt --message "K02: ..." [--dry-run]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
API = "https://api.github.com"


def _cred():
    for line in Path("/workspace/.git-credentials").read_text().splitlines():
        m = re.match(r"https://([^:]+):([^@]+)@github\.com", line)
        if m:
            user, token = m.group(1), m.group(2)
            return "Basic " + base64.b64encode(f"{user}:{token}".encode()).decode()
    raise SystemExit("no github.com credential found")


AUTH = _cred()


def api(method, path, payload=None, retries=8):
    url = path if path.startswith("http") else API + path
    data = json.dumps(payload).encode() if payload is not None else None
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": AUTH, "User-Agent": "qir-kernel-1.0",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                body = r.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            last = exc
            body = exc.read().decode(errors="replace")
            if exc.code in (401, 403, 404):
                raise SystemExit(f"GitHub API {exc.code}: {body[:500]}")
            time.sleep(2 + attempt)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3 + attempt)
    raise SystemExit(f"API failed {method} {path}: {last}")


def git_ident():
    name = subprocess.run(
        ["git", "config", "user.name"], capture_output=True, text=True
    ).stdout.strip()
    email = subprocess.run(
        ["git", "config", "user.email"], capture_output=True, text=True
    ).stdout.strip()
    return (name or "AIwork4me"), (email or "AIwork4me@users.noreply.github.com")


def load_paths(paths_file, max_bytes=3 * 1024 * 1024):
    out = []
    for line in Path(paths_file).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.is_file():
            print(f"skip missing {line}")
            continue
        if p.stat().st_size > max_bytes:
            print(f"skip large {line} ({p.stat().st_size} B)")
            continue
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="AIwork4me/qwen-image-rocm")
    ap.add_argument("--branch", default="mission/qir-kernel-1.0-rdna3-dit-acceleration")
    ap.add_argument("--base", default="538aca6eaaa0a6b3b734ea93948fdf1e58c35203")
    ap.add_argument("--paths-file", required=True)
    ap.add_argument("--message", required=True)
    ap.add_argument("--delete-paths-file", default=None,
                    help="newline list of repository paths to delete in this commit")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # If the branch already exists, commit on top of it; otherwise stack on base.
    parent = args.base
    base_tree = api("GET", f"/repos/{args.repo}/git/commits/{parent}")["tree"]["sha"]
    ref_path = f"/repos/{args.repo}/git/refs/heads/{args.branch}"
    try:
        ref = api("GET", ref_path)
        parent = ref["object"]["sha"]
        base_tree = api("GET", f"/repos/{args.repo}/git/commits/{parent}")["tree"]["sha"]
        print(f"stacking on existing {args.branch} head {parent}")
    except SystemExit:
        print(f"new branch from {args.base} tree {base_tree}")

    files = load_paths(args.paths_file)
    print(f"publishing {len(files)} files")
    entries = []
    total = 0
    for p in files:
        rel = str(p.relative_to(REPO_ROOT))
        content = p.read_bytes()
        total += len(content)
        sha = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        blob = api("POST", f"/repos/{args.repo}/git/blobs",
                   {"content": base64.b64encode(content).decode(), "encoding": "base64"})
        if blob["sha"] != sha:
            raise SystemExit(f"blob SHA mismatch for {rel}: {blob['sha']} != {sha}")
        entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": sha})
        print(f"  {rel} {len(content)} B {sha[:10]}")
    print(f"total {total/1e6:.2f} MB")

    if args.delete_paths_file:
        for line in Path(args.delete_paths_file).read_text().splitlines():
            line = line.strip()
            if line:
                entries.append({"path": line, "mode": "100644", "type": "blob", "sha": None})
                print(f"  DELETE {line}")

    if args.dry_run:
        print("DRY RUN: blobs uploaded, no tree/commit/ref written")
        return

    tree = api("POST", f"/repos/{args.repo}/git/trees",
               {"base_tree": base_tree, "tree": entries})
    name, email = git_ident()
    commit = api("POST", f"/repos/{args.repo}/git/commits", {
        "message": args.message, "tree": tree["sha"], "parents": [parent],
        "author": {
            "name": name, "email": email,
            "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "committer": {
            "name": name, "email": email,
            "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    })
    print(f"commit {commit['sha']} tree {tree['sha']} parent {parent}")
    if parent == args.base:
        api("POST", f"/repos/{args.repo}/git/refs",
            {"ref": f"refs/heads/{args.branch}", "sha": commit["sha"]})
    else:
        api("PATCH", ref_path, {"sha": commit["sha"], "force": False})

    # Remote verification: ref -> commit -> tree -> blob SHAs
    remote_ref = api("GET", ref_path)
    remote_sha = remote_ref["object"]["sha"]
    remote_commit = api("GET", f"/repos/{args.repo}/git/commits/{remote_sha}")
    print(f"REMOTE ref={remote_sha} tree={remote_commit['tree']['sha']}")
    if remote_sha != commit["sha"] or remote_commit["tree"]["sha"] != tree["sha"]:
        raise SystemExit("remote verification failed")
    sample = entries[:3]
    for e in sample:
        blob = api("GET", f"/repos/{args.repo}/git/blobs/{e['sha']}")
        if blob.get("sha") != e["sha"]:
            raise SystemExit(f"remote blob verify failed {e['path']}")
    print(f"PUSH_VERIFIED {remote_sha}")
    out = {"branch": args.branch, "head": remote_sha, "tree": tree["sha"],
           "parent": parent, "files": len(entries), "bytes": total,
           "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    Path("/workspace/qir-kernel-1.0/campaign/qir-kernel-1.0/GITHUB_DELIVERY_STATE.json").write_text(
        json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
