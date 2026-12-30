"""공개 데이터를 공통 형식으로 바꾼다: python -m training.convert

KDPII(CC BY 4.0) · KLUE-NER(CC BY-SA 4.0) → training/work/processed/{kdpii,klue}.jsonl
한 줄에 {"id", "source", "split", "text", "spans": [{"start", "end", "label"}], "ignore": [{"start", "end"}]}
"""
from __future__ import annotations

import sys

from datasets import load_dataset

from evaluation import kdpii

from . import PROCESSED

# 시각 · 수량은 다른 유형과 섞여 있어 손실에서 뺀다
KLUE = {"PS": "PERSON", "OG": "ORGANIZATION", "LC": "LOCATION", "DT": "DATE", "TI": "IGNORE", "QT": "IGNORE"}


def klue(part: str, split: str) -> list[dict]:
    ds = load_dataset("klue/klue", "ner", split=part)
    names = ds.features["ner_tags"].feature.names
    out = []
    for n, ex in enumerate(ds):
        spans, ignore, current = [], [], None
        for j, t in enumerate(ex["ner_tags"] + [names.index("O")]):  # 토큰 하나 = 글자 하나
            tag = names[t]
            if current and (tag == "O" or tag.startswith("B-") or tag[2:] != current[0]):
                label, span = KLUE[current[0]], {"start": current[1], "end": j}
                ignore.append(span) if label == "IGNORE" else spans.append({**span, "label": label})
                current = None
            if tag != "O" and current is None:
                current = (tag[2:], j)
        out.append({"id": f"klue:{part}:{n}", "source": "klue", "split": split, "text": "".join(ex["tokens"]),
                    "spans": spans, "ignore": ignore})
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for name, records in (("kdpii", kdpii.rows("train") + kdpii.rows("valid")),
                          ("klue", klue("train", "train") + klue("validation", "val"))):
        kdpii.write(PROCESSED / f"{name}.jsonl", records)
        print(f"{name}: {len(records):,}문장")


if __name__ == "__main__":
    main()
