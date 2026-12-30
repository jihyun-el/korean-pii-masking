"""기준 점수 정하기: 기준 점수 24개마다 놓침과 잘못 가림을 세고, 손해가 가장 작은 값을 찾는다.

python -m evaluation.calibrate                          KDPII 긴 문서 131개로 README의 표를 다시 만든다
python -m evaluation.calibrate --gold 내문서.jsonl       내 문서로 기준을 다시 정한다
python -m evaluation.calibrate --miss-cost 5            놓침 하나를 잘못 가림 다섯 개로 본다

놓침      정답 구간 중 예측과 한 글자도 겹치지 않은 수(묶음은 따지지 않는다. 가리기만 하면 나가지 않는다)
잘못 가림  예측 구간 중 정답과 한 글자도 겹치지 않은 수
손해      놓침 × miss-cost + 잘못 가림

모델은 문서마다 한 번만 실행하고, 기준 점수마다 구간을 처음부터 다시 만든다. 낮은 기준으로 만든 구간을
점수로 거르기만 하면 안 된다. 이웃한 말이 한 구간으로 붙어 점수가 낮아지고, 기준을 올릴 때 진짜 개인정보까지
함께 빠져서 놓침이 부풀려진다.

정답 파일: 한 줄에 {"id", "text", "spans": [{"start", "end", "label"}], "ignore": [{"start", "end"}](선택)}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pii_masking import Detector

HERE = Path(__file__).resolve().parent
GRID = [0.01, 0.02, 0.03] + [round(x * 0.05, 2) for x in range(1, 20)] + [0.97, 0.99]


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def gold_spans(doc: dict, detector: Detector) -> list[tuple[int, int]]:
    """가려야 할 정답. 허용 목록에 있는 이름은 정책상 개인정보가 아니므로 뺀다."""
    out = []
    for s in doc["spans"]:
        group = detector.groups.get(s["label"], s["label"])
        if group in detector.masked_groups and not (detector.allow and detector.allow(doc["text"][s["start"]:s["end"]], group)):
            out.append((s["start"], s["end"]))
    return out


def compare(docs: list[dict], tokens: list, detector: Detector, threshold: float) -> tuple[dict, list[tuple[float, bool]]]:
    """(합계, 예측마다의 (점수, 맞음))"""
    total = miss = 0
    marked = []
    for doc, toks in zip(docs, tokens):
        ignore = [(x["start"], x["end"]) for x in doc.get("ignore", [])]
        gold = gold_spans(doc, detector)
        found = [f for f in detector.find(doc["text"], threshold, toks)
                 if not any(overlaps((f.start, f.end), x) for x in ignore)]
        spans = [(f.start, f.end) for f in found]
        total += len(gold)
        miss += sum(1 for g in gold if not any(overlaps(g, s) for s in spans))
        marked += [(f.score, any(overlaps(s, g) for g in gold)) for f, s in zip(found, spans)]
    wrong = sum(1 for _, hit in marked if not hit)
    return {"threshold": threshold, "gold": total, "masked": len(marked), "miss": miss, "wrong": wrong}, marked


def review_boundary(marked: list[tuple[float, bool]], low: float, precision: float = 0.9, minimum: int = 30) -> float:
    """사람이 확인할 점수대의 위쪽 끝. 아래에서부터 열에 하나 넘게 틀리는 칸이 이어지는 만큼이다."""
    edges, i, high = [t for t in GRID if t >= low] + [1.0001], 0, low
    while i < len(edges) - 1:
        j = i + 1
        while j < len(edges) - 1 and sum(edges[i] <= s < edges[j] for s, _ in marked) < minimum:
            j += 1
        band = [hit for s, hit in marked if edges[i] <= s < edges[j]]
        if not band or sum(band) / len(band) >= precision:
            break
        high, i = min(edges[j], 1.0), j
    return high


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=HERE / "data" / "kdpii_long.jsonl")
    ap.add_argument("--miss-cost", type=float, default=10.0, help="놓침 하나를 잘못 가림 몇 개와 같게 볼지")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, help="표를 JSON으로 저장")
    a = ap.parse_args()
    if not a.gold.exists():
        sys.exit(f"{a.gold}가 없습니다. 먼저 받으세요: python -m evaluation.kdpii")

    docs = [json.loads(line) for line in a.gold.open(encoding="utf-8")]
    detector = Detector(threads=a.threads)
    started = time.perf_counter()
    tokens = [detector.tokens(d["text"]) for d in docs]
    seconds, chars = time.perf_counter() - started, sum(len(d["text"]) for d in docs)

    table = []
    print("기준 점수    놓침  잘못 가림     손해")
    for threshold in GRID:
        row, _ = compare(docs, tokens, detector, threshold)
        row["cost"] = row["miss"] * a.miss_cost + row["wrong"]
        table.append(row)
        print(f"   {threshold:.2f}  {row['miss']:8}  {row['wrong']:9}  {row['cost']:7.0f}")
    best = min(table, key=lambda r: (r["cost"], -r["threshold"]))
    high = review_boundary(compare(docs, tokens, detector, best["threshold"])[1], best["threshold"])
    print(f"\n가려야 할 {best['gold']:,}개. 손해가 가장 작은 기준 {best['threshold']}, 사람이 확인할 점수대 {best['threshold']} ~ {high}")
    print(f"문서 {len(docs)}개 {chars:,}자, 1,000자당 {seconds / chars * 1e6:.0f}ms (CPU {a.threads}스레드)")
    if a.out:
        a.out.write_text(json.dumps({"gold": a.gold.name, "docs": len(docs), "miss_cost": a.miss_cost, "table": table},
                                    ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
