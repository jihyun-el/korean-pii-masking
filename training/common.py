"""학습 스크립트가 함께 쓰는 것: 라벨, 읽기, 토큰 라벨 붙이기, 채점."""
from __future__ import annotations

import json
import random

import torch

from pii_masking.detector import DATA

from . import PROCESSED

LABELS = ["O"] + [f"{p}-{t}" for t in json.loads((DATA / "labels.json").read_text(encoding="utf-8"))["types"] for p in "BI"]
LABEL_ID = {name: i for i, name in enumerate(LABELS)}


def load(name: str, split: str) -> list[dict]:
    with (PROCESSED / f"{name}.jsonl").open(encoding="utf-8") as fp:
        return [r for r in map(json.loads, fp) if r["split"] == split]


def encode(tokenizer, rows: list[dict], max_len: int) -> list[dict]:
    """글자 위치 구간을 토큰 라벨로 바꾼다. 이름과 조사가 한 토큰이면 개인정보로 본다(놓치지 않는 쪽)."""
    enc = tokenizer([r["text"] for r in rows], return_offsets_mapping=True, truncation=True, max_length=max_len)
    items = []
    for r, ids, offsets in zip(rows, enc["input_ids"], enc["offset_mapping"]):
        text = r["text"]
        mark: list = [None] * len(text)
        for s in r["spans"]:
            for i in range(s["start"], s["end"]):
                mark[i] = ("B-" if i == s["start"] else "I-") + s["label"]
        ignored = {i for g in r.get("ignore", []) for i in range(g["start"], g["end"])}
        labels, clean = [], []
        for s, e in offsets:
            while s < e and text[s].isspace():
                s += 1
            clean.append((s, e))
            if s >= e or any(i in ignored for i in range(s, e)):
                labels.append(-100)
            else:
                labels.append(LABEL_ID[next((mark[i] for i in range(s, e) if mark[i]), "O")])
        items.append({"ids": ids, "labels": labels, "offsets": clean, "row": r})
    return items


def batches(items: list[dict], size: int, pad: int, shuffle_seed: int | None = None):
    order = list(range(len(items)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(order)
    for b in range(0, len(order), size):
        chunk = [items[i] for i in order[b:b + size]]
        width = max(len(x["ids"]) for x in chunk)
        ids = torch.full((len(chunk), width), pad)
        labels = torch.full((len(chunk), width), -100)
        attention = torch.zeros((len(chunk), width), dtype=torch.long)
        for j, x in enumerate(chunk):
            n = len(x["ids"])
            ids[j, :n], labels[j, :n], attention[j, :n] = torch.tensor(x["ids"]), torch.tensor(x["labels"]), 1
        yield chunk, ids, attention, labels


def to_spans(predicted: list[int], offsets: list[tuple[int, int]]) -> set[tuple[int, int, str]]:
    spans, current = [], None
    for p, (s, e) in zip(predicted, offsets):
        if s >= e:
            continue
        if LABELS[p] == "O":
            current = None
        elif current and current[2] == LABELS[p][2:] and LABELS[p].startswith("I-"):
            current[1] = e
        else:
            current = [s, e, LABELS[p][2:]]
            spans.append(current)
    return {tuple(x) for x in spans}


def evaluate(model, tokenizer, rows: list[dict], max_len: int, size: int = 64) -> dict:
    """구간 F1(시작 · 끝 · 유형이 모두 맞음), 사람 이름 F1, 같은 유형 정답과 겹치지 않는 예측 수."""
    model.eval()
    every, person, wrong = [0, 0, 0], [0, 0, 0], 0
    with torch.no_grad():
        for chunk, ids, attention, _ in batches(encode(tokenizer, rows, max_len), size, tokenizer.pad_token_id):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                best = model(input_ids=ids.cuda(), attention_mask=attention.cuda()).logits.argmax(-1).cpu().tolist()
            for x, p in zip(chunk, best):
                ignored = [(g["start"], g["end"]) for g in x["row"].get("ignore", [])]
                got = {q for q in to_spans(p, x["offsets"]) if not any(q[0] < b and a < q[1] for a, b in ignored)}
                gold = {(s["start"], s["end"], s["label"]) for s in x["row"]["spans"]}
                for count, g, q in ((every, gold, got), (person, {v for v in gold if v[2] == "PERSON"},
                                                         {v for v in got if v[2] == "PERSON"})):
                    count[0] += len(g & q); count[1] += len(q - g); count[2] += len(g - q)
                wrong += sum(1 for q in got if not any(q[2] == g[2] and q[0] < g[1] and g[0] < q[1] for g in gold))

    def f1(c: list[int]) -> float:
        return round(2 * c[0] / (2 * c[0] + c[1] + c[2]), 4) if c[0] else 0.0

    return {"n": len(rows), "f1": f1(every), "person_f1": f1(person), "wrong": wrong}
