"""Fetch disjoint ranges of the official HTTPS archive when one stream is slow."""

import concurrent.futures
import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile


URL = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
SIZE = 83058288
N_RANGES = 12


def fetch(task):
    i, first, last = task
    path = Path("data/ranges") / f"{i:02d}.part"
    hdr = path.with_suffix(".headers")
    size = last - first + 1
    for _ in range(12):
        current = path.stat().st_size if path.exists() else 0
        if current == size:
            return path
        with path.open("ab") as out:
            process = subprocess.Popen(
                ["curl", "--fail", "--silent", "--show-error", "--location",
                 "--connect-timeout", "15", "--speed-time", "90", "--speed-limit",
                 "1024", "--max-time", "180", "--dump-header", str(hdr),
                 "--range", f"{first + current}-{last}", URL], stdout=out
            )
            result = process.wait()
        expected = f"content-range: bytes {first + current}-{last}/{SIZE}"
        if expected not in hdr.read_text(encoding="latin1").lower().splitlines():
            with path.open("ab") as out:
                out.truncate(current)
        if path.stat().st_size > size:
            raise ValueError(f"oversize range {i}")
        if path.stat().st_size == size:
            print("range", i, size, "ok", flush=True)
            return path
        print("range", i, "partial", path.stat().st_size, "curl", result, flush=True)
        time.sleep(2)
    raise RuntimeError(f"range {i} incomplete")


def main():
    root = Path("data")
    dest = root / "arxiv.zip.accelerated"
    if (root / "arxiv.zip").is_file() or dest.is_file():
        return
    (root / "ranges").mkdir(exist_ok=True)
    tasks = [(i, SIZE*i//N_RANGES, SIZE*(i+1)//N_RANGES - 1) for i in range(N_RANGES)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=N_RANGES) as pool:
        parts = list(pool.map(fetch, tasks))
    candidate = root / "arxiv.zip.assembling"
    digest = hashlib.sha256()
    with candidate.open("wb") as out:
        for part in parts:
            with part.open("rb") as inp:
                shutil.copyfileobj(inp, out)
    with ZipFile(candidate) as archive:
        problem = archive.testzip()
        if problem or candidate.stat().st_size != SIZE:
            raise ValueError(f"assembled archive did not verify: {problem}")
    with candidate.open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            digest.update(chunk)
    os.replace(candidate, dest)
    print("verified", dest, digest.hexdigest(), flush=True)


if __name__ == "__main__":
    main()
