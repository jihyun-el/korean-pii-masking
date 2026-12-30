"""모델 받기(약 152MB): python -m pii_masking.download

가중치는 이 저장소에 두지 않고, 같은 모델이 들어 있는 팀 저장소(DeskAssistant)의 고정된 커밋에서 받는다.
받은 뒤 sha256을 확인한다.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from .detector import MODEL_DIR

COMMIT = "69595124c3687cc250dd3f30e79b8b29433ffe27"
REPO = f"ChungRyeung/DeskAssistant/{COMMIT}/mask_model/model_onnx"
RAW, LFS = f"https://raw.githubusercontent.com/{REPO}", f"https://media.githubusercontent.com/media/{REPO}"
FILES = {
    "model.int8.onnx": "2875b55e376a2abfd8a126a82e85557f484737e228f51bec3475ca560cdd4bb9",
    "tokenizer.json": "1afbe03e0521143da707276e657a657a45e82c249d400397a5f911d72762f165",
    "tokenizer_config.json": "babb7d71a443b609321a28fdcc03fbb49b1ef3db3b8ed62628c6202f9fc61684",
    "config.json": "f894897b5e83605ab402980a209700de91fa9f496356508815aa302954a29c1d",
    "thresholds.json": "481bd0658681cb01f99a79ea43adfdf8a261986fe1b0fe3a6a3176ab298c4d28",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while block := fp.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, path: Path, digest: str) -> None:
    if path.exists() and sha256(path) == digest:
        print(f"  {path.name}: 이미 있음")
        return
    part = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as fp:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while block := r.read(1 << 20):
            fp.write(block)
            done += len(block)
            if total > 1 << 22:
                print(f"\r  {path.name}: {done / 1e6:.0f} / {total / 1e6:.0f}MB", end="", flush=True)
    if sha256(part) != digest:
        part.unlink()
        sys.exit(f"\n{path.name}: sha256이 다릅니다. 다시 받아 주세요.")
    part.replace(path)
    print(f"\r  {path.name}: 받음" + " " * 24)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"모델 폴더: {MODEL_DIR}")
    for name, digest in FILES.items():
        fetch(f"{LFS if name.endswith('.onnx') else RAW}/{name}", MODEL_DIR / name, digest)


if __name__ == "__main__":
    main()
