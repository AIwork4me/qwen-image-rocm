"""Strict parallel range downloader for hf-mirror / Hugging Face.

Fixes failure modes seen with the v1 downloader:
- a mirror/CDN occasionally ignores Range or the range end, so a worker would
  append the whole remaining file into one part;
- parts were not size-verified before assembly.

Every worker verifies HTTP 206 + Content-Range start offset, writes at most
the requested number of bytes, and refuses to continue if the server returns
200. The final file size and optional SHA256 are checked before it is
published atomically.
"""

import hashlib
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

UA = {"User-Agent": "qir-kernel-1.0/1.0 (+reproducible research downloader)"}


def head_size(url: str) -> int:
    last = None
    for _ in range(12):
        try:
            r = requests.get(url, headers=UA, stream=True, allow_redirects=True, timeout=60)
            r.raise_for_status()
            n = int(r.headers["Content-Length"])
            r.close()
            return n
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3)
    raise RuntimeError(f"HEAD failed: {url}: {last}")


def fetch_part(url: str, start: int, end: int, path: Path, stop: threading.Event):
    want = end - start + 1
    for attempt in range(10000):
        if stop.is_set():
            return
        have = path.stat().st_size if path.exists() else 0
        if have > want:
            raise RuntimeError(f"{path}: part oversize {have} > {want}")
        if have == want:
            return
        headers = dict(UA)
        headers["Range"] = f"bytes={start + have}-{end}"
        try:
            with requests.get(url, headers=headers, stream=True,
                              timeout=(20, 120), allow_redirects=True) as r:
                if r.status_code == 200:
                    raise RuntimeError(
                        f"{path}: server ignored Range (HTTP 200) - refusing duplicate bytes")
                r.raise_for_status()
                cr = r.headers.get("Content-Range", "")
                expect_prefix = f"bytes {start + have}-"
                if cr and not cr.startswith(expect_prefix):
                    raise RuntimeError(f"{path}: Content-Range mismatch {cr!r} != {expect_prefix}*")
                remaining = want - have
                with open(path, "ab") as f:
                    for chunk in r.iter_content(1 << 20):
                        if stop.is_set():
                            return
                        if remaining <= 0:
                            break
                        f.write(chunk[:remaining])
                        remaining -= min(len(chunk), remaining)
        except Exception as exc:  # noqa: BLE001
            if attempt % 10 == 0:
                print(f"  retry {path.name} {have}/{want}: {exc}", flush=True)
            time.sleep(2)
    raise RuntimeError(f"{path}: did not finish")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 23), b""):
            h.update(b)
    return h.hexdigest()


def main():
    url, out = sys.argv[1], Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    sha_expected = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    total = head_size(url)
    if out.exists() and out.stat().st_size == total and (
            not sha_expected or sha256(out) == sha_expected):
        print(f"SKIP {out.name} complete", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    chunk = (total + workers - 1) // workers
    ranges = [(i * chunk, min((i + 1) * chunk, total) - 1)
              for i in range(workers) if i * chunk < total]
    parts = out.parent / (out.name + ".parts")
    lock = out.parent / (out.name + ".parts.lock")
    if lock.exists() and time.time() - lock.stat().st_mtime < 1800:
        raise SystemExit(f"lock held: {lock}")
    lock.write_text(str(os.getpid()))
    parts.mkdir(exist_ok=True)
    # A part larger than its exact range is untrustworthy: discard.
    for i, (s, e) in enumerate(ranges):
        p = parts / f"{i:03d}"
        if p.exists() and p.stat().st_size > e - s + 1:
            p.unlink()
    stop = threading.Event()
    t0 = time.time()

    def progress():
        while not stop.wait(15):
            have = sum(p.stat().st_size for p in parts.glob("*") if p.is_file())
            rate = have / max(time.time() - t0, 1) / 1e6
            print(f"  {have/1e9:.2f}/{total/1e9:.2f} GB  {rate:.1f} MB/s", flush=True)

    mon = threading.Thread(target=progress, daemon=True)
    mon.start()
    with ThreadPoolExecutor(len(ranges)) as ex:
        futs = [ex.submit(fetch_part, url, s, e, parts / f"{i:03d}", stop)
                for i, (s, e) in enumerate(ranges)]
        for f in futs:
            f.result()
    stop.set()

    for i, (s, e) in enumerate(ranges):
        got = (parts / f"{i:03d}").stat().st_size
        if got != e - s + 1:
            raise RuntimeError(f"part {i}: {got} != {e-s+1}")
    tmp = out.with_suffix(out.suffix + ".assembling")
    with open(tmp, "wb") as w:
        for i in range(len(ranges)):
            with open(parts / f"{i:03d}", "rb") as r:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    w.write(b)
    if tmp.stat().st_size != total:
        raise RuntimeError(f"assembled {tmp.stat().st_size} != {total}")
    digest = sha256(tmp)
    if sha_expected and digest != sha_expected:
        bad = tmp.with_suffix(tmp.suffix + ".sha_mismatch")
        tmp.rename(bad)
        raise RuntimeError(f"SHA256 mismatch {digest} != {sha_expected}; kept {bad}")
    tmp.rename(out)
    for p in parts.iterdir():
        p.unlink()
    parts.rmdir()
    lock.unlink(missing_ok=True)
    print(f"DONE {out.name} {total} B sha256={digest} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
