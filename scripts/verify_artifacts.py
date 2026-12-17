"""Verify the exact bytes of a recorded experimental input or result bundle."""
import argparse, hashlib, json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "docs" / "artifact_manifest.json"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("resource", choices=["S1", "S2", "Q200", "R5"])
    p.add_argument("directory", type=Path, help="Extracted Kaggle dataset directory")
    a = p.parse_args()
    if not a.directory.is_dir(): p.error("Extract the dataset into a directory first.")
    entries = [r for r in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"] if r["resource"] == a.resource]
    failures = 0
    for r in entries:
        direct = a.directory / r["path"]
        candidates = [direct] if direct.is_file() else list(a.directory.rglob(Path(r["path"]).name))
        if len(candidates) != 1:
            print(f"MISSING/AMBIGUOUS {r['path']} ({len(candidates)} matches)"); failures += 1; continue
        h = hashlib.sha256()
        with candidates[0].open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
        ok = h.hexdigest() == r["sha256"]
        print(f"{'OK' if ok else 'MISMATCH'} {r['path']}")
        failures += not ok
    print(f"{len(entries)-failures}/{len(entries)} files matched")
    return int(bool(failures))

if __name__ == "__main__": raise SystemExit(main())
