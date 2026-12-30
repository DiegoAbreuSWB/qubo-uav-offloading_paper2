"""Downloads the external data from their public sources and checks every file against the recorded SHA-256.

Usage: python -m datasets.download google2011 flypaw [--raw DIR]      (default DIR: ../04_data/raw)

Existing files with the right digest are kept.  The processed windows used by the batteries are
already in 04_data/processed, so the download is needed only to repeat the import.  The Ericsson
data set (E08) requires a login at Dryad and cannot be downloaded by this program: put
Ericsson_Amir.zip and README.md in 04_data/raw/dryad_ericsson; datasets/ericsson.py checks
their SHA-256 before the import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "04_data" / "manifests"
GOOGLE = "https://storage.googleapis.com/clusterdata-2011-2/"
FLYPAW = "https://raw.githubusercontent.com/FlyNet-NSF/flypaw/2779ec9267ad75726c92308bd6674fc138713a7a/"


def wanted(name: str) -> list[tuple[str, str, str]]:
    """(address, path below the raw folder, SHA-256) of the files that the importers read."""
    d = json.loads((MANIFESTS / f"{name}.json").read_text(encoding="utf-8"))
    if name == "google2011":
        return [(GOOGLE + f["file"], f"google2011/{f['file']}", f["sha256"]) for f in d["files"] if f["file"].startswith("task_events/")]
    read = set(d["files_read_by_the_code"])
    return [(FLYPAW + urllib.parse.quote(f["github_path"]), f"dryad_flypaw/{f['file']}", f["sha256"]) for f in d["files"] if f["file"] in read]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", choices=["google2011", "flypaw"])
    parser.add_argument("--raw", type=Path, default=ROOT / "04_data" / "raw")
    args = parser.parse_args()
    bad = 0
    for name in args.datasets:
        for url, relative, digest in wanted(name):
            path = args.raw / relative
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                print("kept", relative)
                continue
            with urllib.request.urlopen(url, timeout=120) as answer:
                data = answer.read()
            if hashlib.sha256(data).hexdigest() != digest:
                print("DIGEST DIFFERS, not saved:", relative)
                bad += 1
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            print("saved", relative, len(data), "bytes")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
