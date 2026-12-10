import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess.page_ai import MODEL, MODEL_URL  # noqa: E402


def main():
    if MODEL.exists():
        print(f"already present: {MODEL}")
        return
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODEL.with_suffix(".part")
    with requests.get(MODEL_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    if tmp.stat().st_size < 10_000_000:
        tmp.unlink()
        raise SystemExit(f"download failed: file too small; get the model from github.com/DocsaidLab/DocAligner and save it as {MODEL}")
    tmp.replace(MODEL)
    print(f"-> {MODEL}")


if __name__ == "__main__":
    main()
