# downloads the official PaddlePaddle PP-LCNet orientation model (Apache-2.0) and checks its SHA-256

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bbl.preprocess.orientation.document import MODEL, SHA256, URL  # noqa: E402


def main():
    if MODEL.exists() and hashlib.sha256(MODEL.read_bytes()).hexdigest() == SHA256:
        print(f"Already verified {MODEL}")
        return
    with urllib.request.urlopen(URL, timeout=60) as response:
        model = response.read(8_000_000)
    if hashlib.sha256(model).hexdigest() != SHA256:
        raise ValueError("PP-LCNet download failed SHA-256 verification")
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    tmp = MODEL.with_suffix(".part")
    tmp.write_bytes(model)
    tmp.replace(MODEL)
    print(f"Installed {MODEL}")


if __name__ == "__main__":
    main()
