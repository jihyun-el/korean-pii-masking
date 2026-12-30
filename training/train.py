"""마스킹 모델 학습: python -m training.train --name v2

데이터: KDPII + KLUE-NER + 합성 문장. --extra로 내 문장을 더한다(공통 형식 JSONL).
증강: 에폭마다 이름 · 번호를 절반의 확률로 다른 값으로 바꾼다. 특정 이름을 외우지 않게 한다.
저장: 에폭마다 training/work/runs/<이름>/epoch<N>. 고르는 것은 report.json을 보고 한다.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from . import WORK
from .common import LABEL_ID, LABELS, batches, encode, evaluate, load

BACKBONE = "skt/A.X-Encoder-base"

# ---- 이름 · 번호 바꾸기: 길이와 받침을 유지해서 구간 위치와 조사가 그대로다 ----
SURNAME = list("김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모남탁국어은편용예봉경")
SURNAME2 = ["남궁", "선우", "제갈", "황보", "독고", "사공", "서문"]
SYL = list("민서지수현준우윤도하예주은채진영연유아시원재희성태경동혜정상호훈석빈나다라소리아린율온결한솔별새봄")


def batchim_kind(ch: str) -> int:
    """0: 받침 없음, 1: ㄹ 받침(으로 대신 '로'), 2: 그 밖의 받침."""
    c = ord(ch)
    if not 0xAC00 <= c <= 0xD7A3:
        return 0
    jong = (c - 0xAC00) % 28
    return 0 if jong == 0 else 1 if jong == 8 else 2


def fake_name(orig: str, rng: random.Random) -> str | None:
    if not (2 <= len(orig) <= 4 and all("가" <= c <= "힣" for c in orig)):
        return None
    want = batchim_kind(orig[-1])
    last = rng.choice([s for s in SYL if batchim_kind(s) == want])
    if len(orig) == 2:
        return rng.choice(SYL) + last  # 성 없이 이름만
    if len(orig) == 3:
        return rng.choice(SURNAME) + rng.choice(SYL) + last
    return rng.choice(SURNAME2) + rng.choice(SYL) + last


def fake_digits(orig: str, rng: random.Random, keep_prefix: int = 0, keep_after_dash: bool = False) -> str:
    out, seen_digits, after_dash = [], 0, False
    for ch in orig:
        if ch.isdigit():
            keep = seen_digits < keep_prefix or (keep_after_dash and after_dash)
            out.append(ch if keep else str(rng.randint(0, 9)))
            seen_digits += 1
            after_dash = False
        else:
            after_dash = ch == "-"
            out.append(ch)
    return "".join(out)


def fake_email(orig: str, rng: random.Random) -> str:
    if "@" not in orig:
        return orig
    local, dom = orig.split("@", 1)
    pool = "abcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(rng.choice(pool) if c.isalnum() else c for c in local) + "@" + dom


def replace_entities(r: dict, rng: random.Random, p: float = 0.5) -> dict:
    text = list(r["text"])
    for s in r["spans"]:
        if rng.random() > p:
            continue
        orig = r["text"][s["start"]:s["end"]]
        lab = s["label"]
        new = None
        if lab == "PERSON":
            new = fake_name(orig, rng)
        elif lab == "PHONE":
            new = fake_digits(orig, rng, keep_prefix=3)
        elif lab == "NATIONAL_ID":
            new = fake_digits(orig, rng, keep_after_dash=True)
        elif lab in ("CREDIT_CARD", "BANK_ACCOUNT", "DRIVER_LICENSE", "PASSPORT", "VEHICLE_ID"):
            new = fake_digits(orig, rng)
        elif lab == "EMAIL":
            new = fake_email(orig, rng)
        if new and len(new) == len(orig):
            text[s["start"]:s["end"]] = list(new)
    return {**r, "text": "".join(text)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default=BACKBONE)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--no-synth", action="store_true", help="합성 문장 없이 학습(비교용)")
    ap.add_argument("--extra", type=Path, help="더할 문장(공통 형식 JSONL)")
    ap.add_argument("--extra-per-epoch", type=int, default=13000)
    ap.add_argument("--limit", type=int, help="데이터마다 앞의 몇 문장만(동작 확인용)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed); torch.manual_seed(a.seed)
    base = [r for name in ("kdpii", "klue") for r in load(name, "train")[:a.limit]]
    synth = [] if a.no_synth else load("synth", "train")[:a.limit]
    extra = [json.loads(line) for line in a.extra.open(encoding="utf-8")] if a.extra else []
    n_extra = min(a.extra_per_epoch, len(extra))
    evals = {name: load(name, "val")[:a.limit] for name in ("kdpii", "klue", "domain_val")}

    tokenizer = AutoTokenizer.from_pretrained(a.backbone)
    model = AutoModelForTokenClassification.from_pretrained(
        a.backbone, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL_ID, dtype=torch.float32).cuda()
    per_epoch = len(base) + len(synth) + n_extra
    total = a.epochs * -(-per_epoch // a.batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, int(total * 0.06), total)
    out = WORK / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    report = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
              "sentences": {"public": len(base), "synth": len(synth), "extra_per_epoch": n_extra}, "epochs": []}
    print(f"{a.name}: 에폭당 {per_epoch:,}문장, 모두 {total:,}스텝", flush=True)

    step, started, average = 0, time.time(), None
    for epoch in range(1, a.epochs + 1):
        rng = random.Random(a.seed * 100 + epoch)
        rows = [replace_entities(r, rng) for r in base + rng.sample(extra, n_extra) + synth]
        model.train()
        for _, ids, attention, labels in batches(encode(tokenizer, rows, a.max_len), a.batch, tokenizer.pad_token_id, a.seed + epoch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids.cuda(), attention_mask=attention.cuda(), labels=labels.cuda()).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); schedule.step(); optimizer.zero_grad()
            step += 1
            average = loss.item() if average is None else 0.98 * average + 0.02 * loss.item()
            if step % 300 == 0:
                print(f"  {step}/{total} 손실 {average:.4f} {time.time() - started:.0f}초", flush=True)
        result = {"epoch": epoch, "loss": round(average, 4), "seconds": round(time.time() - started)}
        for name, val in evals.items():
            result[name] = evaluate(model, tokenizer, val, a.max_len)
            print(f"  에폭 {epoch} {name:10} F1 {result[name]['f1']:.4f}  사람 이름 {result[name]['person_f1']:.4f}  "
                  f"잘못 가림 {result[name]['wrong']}", flush=True)
        model.save_pretrained(out / f"epoch{epoch}"); tokenizer.save_pretrained(out / f"epoch{epoch}")
        report["epochs"].append(result)
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
