#!/usr/bin/env python3
"""Verify integrity of an HHP KGML soil-moisture ops data drop against its
manifest.json.

Walks every file recorded in the manifest, recomputes sha256, and reports
any mismatch (or missing/extra file). Exits 0 on full match, 1 otherwise.

Usage: python bin/verify-data-drop-manifest.py [<root>]
       (default root is $HHP_OPS_DATA_ROOT)
"""
import hashlib
import json
import os
import sys
from pathlib import Path


def sha256_of(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blob in iter(lambda: f.read(chunk), b""):
            h.update(blob)
    return h.hexdigest()


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("HHP_OPS_DATA_ROOT", ""))
    if not root or not root.is_dir():
        print(f"error: data-drop root not found: {root}", file=sys.stderr)
        sys.exit(2)

    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        print(f"error: manifest.json missing at {manifest_path}", file=sys.stderr)
        sys.exit(2)

    manifest = json.loads(manifest_path.read_text())
    expected = manifest["files"]

    mismatches  = []
    missing     = []
    found_paths = set()

    for rel, meta in expected.items():
        p = root / rel
        if not p.exists():
            missing.append(rel)
            continue
        found_paths.add(rel)
        got = sha256_of(p)
        if got != meta["sha256"]:
            mismatches.append((rel, meta["sha256"], got))

    # Look for extras (present but not in manifest)
    extras = []
    for p in root.rglob("*"):
        if p.is_file() and p.name not in ("manifest.json",):
            rel = str(p.relative_to(root))
            if rel not in expected:
                extras.append(rel)

    print(f"Verified {len(found_paths)}/{len(expected)} files against manifest.")
    if mismatches:
        print(f"\n{len(mismatches)} HASH MISMATCH(ES):")
        for rel, want, got in mismatches[:10]:
            print(f"  {rel}\n    want: {want}\n    got:  {got}")
        if len(mismatches) > 10:
            print(f"  ... and {len(mismatches) - 10} more")
    if missing:
        print(f"\n{len(missing)} MISSING FILE(S):")
        for rel in missing[:10]:
            print(f"  {rel}")
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more")
    if extras:
        print(f"\n{len(extras)} extra file(s) not in manifest (informational):")
        for rel in extras[:5]:
            print(f"  {rel}")
        if len(extras) > 5:
            print(f"  ... and {len(extras) - 5} more")

    if mismatches or missing:
        sys.exit(1)
    print("OK — data drop matches manifest.")


if __name__ == "__main__":
    main()
