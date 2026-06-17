#!/usr/bin/env python3
"""Walk a data-drop staging directory, compute sha256 for every file, and
write manifest.json at the top level.

Usage: python _build_manifest.py <staging_dir> [<research_repo_commit>]
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_of(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blob in iter(lambda: f.read(chunk), b""):
            h.update(blob)
    return h.hexdigest()


def main():
    if len(sys.argv) < 2:
        print("usage: _build_manifest.py <staging_dir> [<research_repo_commit>]", file=sys.stderr)
        sys.exit(2)
    root = Path(sys.argv[1])
    repo_commit = sys.argv[2] if len(sys.argv) > 2 else ""

    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            rel = str(p.relative_to(root))
            print(f"  hashing: {rel}")
            st = p.stat()
            files[rel] = {
                "sha256":     sha256_of(p),
                "size_bytes": st.st_size,
                "mtime":      datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            }
    manifest = {
        "schema_version":       1,
        "created_at":           datetime.now(tz=timezone.utc).isoformat(),
        "research_repo_commit": repo_commit,
        "file_count":           len(files),
        "files":                files,
    }
    out = root / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {out} with {len(files)} files.")


if __name__ == "__main__":
    main()
