"""명령줄: 글이나 파일의 개인정보를 가명으로 바꾼다.

python -m pii_masking "누리솔루션 박서윤입니다. 010-4417-2093으로 연락 주세요."
python -m pii_masking 메일.txt -o 메일_가명.txt
python -m pii_masking 메일.txt --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import Detector, Masker


def main() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m pii_masking", description="개인정보를 가명으로 바꾼다")
    ap.add_argument("input", help='글, 파일 경로, 또는 "-"(표준 입력)')
    ap.add_argument("-o", "--output", help="가린 글을 쓸 파일")
    ap.add_argument("-t", "--threshold", type=float, help="기준 점수(기본 0.01). 낮을수록 더 많이 가린다")
    ap.add_argument("--json", action="store_true", help="찾은 구간까지 JSON으로 출력")
    a = ap.parse_args()

    is_file = len(a.input) < 260 and Path(a.input).is_file()
    text = sys.stdin.read() if a.input == "-" else Path(a.input).read_text(encoding="utf-8") if is_file else a.input
    result = Masker(Detector(threshold=a.threshold)).mask(text)

    if a.json:
        print(json.dumps({"text": result.text, "findings": [vars(f) for f in result.findings]}, ensure_ascii=False, indent=2))
    elif a.output:
        Path(a.output).write_text(result.text, encoding="utf-8")
        print(f"{len(result.findings)}곳을 가렸습니다(확인 필요 {len(result.to_review)}곳) → {a.output}", file=sys.stderr)
    else:
        print(result.text)
        print(file=sys.stderr)
        for f in result.findings:
            print(f"  {f.alias}\t{f.value}\t{f.score:.2f}{'  확인 필요' if f.review else ''}", file=sys.stderr)


if __name__ == "__main__":
    main()
