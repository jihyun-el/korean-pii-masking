"""KDPII(한국어 대화 개인정보 데이터) 받기와 평가용 긴 문서 만들기.

python -m evaluation.kdpii   → evaluation/data/kdpii_long.jsonl (검증분 5,011문장을 이은 문서 131개)

KDPII: 연세대학교 김한샘 교수 연구실 · TSCIENTIFIC, CC BY 4.0, https://zenodo.org/records/10968609
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from itertools import groupby
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
MD5 = {"train": "fa633403055e4e5918b92b2d11726434", "valid": "6f89923f873c840ca773d255d058150c",
       "test": "08eebd98593c1bad23fbf29053b3f9d2"}

# KDPII 33종 → 모델의 29종. O: 가리지 않는 것, IGNORE: 성격이 섞여 있어 채점과 학습에서 뺀다
LABELS = {
    "PS_NAME": "PERSON", "PS_NICKNAME": "PERSON", "PS_ID": "USERNAME",
    "QT_PHONE": "PHONE", "QT_MOBILE": "PHONE", "TMI_EMAIL": "EMAIL", "TMI_SITE": "URL", "QT_IP": "IP_ADDRESS",
    "QT_CARD_NUMBER": "CREDIT_CARD", "QT_ACCOUNT_NUMBER": "BANK_ACCOUNT",
    "QT_RESIDENT_NUMBER": "NATIONAL_ID", "QT_ALIEN_NUMBER": "NATIONAL_ID",
    "QT_DRIVER_NUMBER": "DRIVER_LICENSE", "QT_PASSPORT_NUMBER": "PASSPORT", "QT_PLATE_NUMBER": "VEHICLE_ID",
    "DT_BIRTH": "DATE_OF_BIRTH", "QT_AGE": "AGE",
    "OG_WORKPLACE": "ORGANIZATION", "OGG_EDUCATION": "ORGANIZATION", "OGG_CLUB": "ORGANIZATION",
    "LC_ADDRESS": "LOCATION", "LC_PLACE": "LOCATION", "LCP_COUNTRY": "LOCATION",
    "CV_POSITION": "O", "OG_DEPARTMENT": "O", "CV_SEX": "O", "TM_BLOOD_TYPE": "O",
    "QT_LENGTH": "O", "QT_WEIGHT": "O", "QT_GRADE": "O", "FD_MAJOR": "O",
    "OGG_RELIGION": "IGNORE", "CV_MILITARY_CAMP": "IGNORE",
}


def download(part: str) -> Path:
    path = DATA / f"kdpii_{part}.json"
    if not (path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == MD5[part]):
        DATA.mkdir(parents=True, exist_ok=True)
        print(f"받는 중: KDPII {part}.json")
        with urllib.request.urlopen(f"https://zenodo.org/records/10968609/files/{part}.json?download=1", timeout=60) as r:
            body = r.read()
        if hashlib.md5(body).hexdigest() != MD5[part]:
            sys.exit(f"{part}.json: 체크섬이 다릅니다. 다시 받아 주세요.")
        path.write_bytes(body)
    return path


def rows(part: str) -> list[dict]:
    """공통 형식 {"id", "source", "split", "text", "spans", "ignore"}으로 바꾼다."""
    out = []
    for s in json.loads(download(part).read_text(encoding="utf-8")):
        spans, ignore = [], []
        for e in s["PII_set"]:
            label = LABELS[e["label"]]
            if label == "IGNORE":
                ignore.append({"start": e["begin"], "end": e["end"]})
            elif label != "O":
                spans.append({"start": e["begin"], "end": e["end"], "label": label})
        out.append({"id": "kdpii:" + s["sent_idx"], "source": "kdpii", "split": "val" if part == "valid" else part,
                    "text": s["sentence"], "spans": spans, "ignore": ignore})
    return out


def join(sentences: list[dict], key, prefix: str, min_chars: int = 1000) -> list[dict]:
    """문장을 순서대로 이어 min_chars 이상의 문서로 만든다. 구간 위치도 옮긴다."""
    docs: list[dict] = []
    text, spans, ignore, size = [], [], [], 0

    def flush() -> None:
        nonlocal text, spans, ignore, size
        if text:
            docs.append({"id": f"{prefix}{len(docs):04d}", "text": "\n".join(text), "spans": spans, "ignore": ignore})
        text, spans, ignore, size = [], [], [], 0

    for _, group in groupby(sentences, key=key):
        for r in group:
            spans += [{**s, "start": s["start"] + size, "end": s["end"] + size} for s in r["spans"]]
            ignore += [{"start": g["start"] + size, "end": g["end"] + size} for g in r["ignore"]]
            text.append(r["text"])
            size += len(r["text"]) + 1
            if size >= min_chars:
                flush()
    flush()
    return docs


def write(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fp:
        fp.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    dialogue = lambda r: r["id"].split(":", 1)[1].split("_", 1)[0]  # noqa: E731
    docs = join(rows("valid"), dialogue, "kdpii-")
    write(DATA / "kdpii_long.jsonl", docs)
    print(f"문서 {len(docs)}개, {sum(len(d['text']) for d in docs):,}자 → {DATA / 'kdpii_long.jsonl'}")


if __name__ == "__main__":
    main()
