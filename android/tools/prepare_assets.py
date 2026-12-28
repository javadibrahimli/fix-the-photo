"""Restore checksummed Android assets from an existing Lab tree or local dataset."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--instrumentation", action="store_true")
    parser.add_argument("--wilddoc", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "tools/assets.json").read_text())
    sources = {}
    for folder in args.directories:
        for src in folder.rglob("*"):
            if src.suffix.lower() in {".jpg", ".onnx"}:
                sources.setdefault(src.name.lower().replace("-", "_"), []).append(src)
    missing = []
    for rel, digest in manifest.items():
        if "research/" in rel and not (args.wilddoc or args.instrumentation):
            continue
        if "androidTest/" in rel and not args.instrumentation:
            continue
        dst = ROOT / rel
        key = dst.name.lower().removeprefix("wilddoc_").replace("-", "_")
        names = [key, "wilddoc_" + key]
        if key.endswith(".onnx"):
            names.append("docaligner_fastvit_sa24_256.onnx")
        for candidate in [dst] + [f for n in names for f in sources.get(n, [])]:
            if (
                not candidate.is_file()
                or hashlib.sha256(candidate.read_bytes()).hexdigest() != digest
            ):
                continue
            if candidate != dst:
                if dst.exists():
                    raise SystemExit(f"Refusing to overwrite a different file: {dst}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(candidate, dst)
            print("Verified", rel)
            break
        else:
            missing.append(rel)
    if missing:
        raise SystemExit("Missing or incorrect assets: " + ", ".join(missing))


if __name__ == "__main__":
    main()
