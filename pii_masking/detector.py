"""개인정보 구간 찾기: 글 → 구간(위치 · 유형 · 점수).

onnxruntime + tokenizers + numpy만 쓴다. torch가 필요 없고 CPU에서 돈다.

1. 긴 글은 1,024토큰 창(겹침 128)으로 나눠 창마다 한 번 실행한다.
2. 겹친 토큰은 창 가장자리에서 더 먼 쪽의 예측을 쓴다.
3. 개인정보일 확률(1 - P(O))이 기준 점수 이상인 토큰을 이어 구간으로 만든다.
4. 구간의 점수는 그 안에서 가장 약한 토큰의 확률이다.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .allow import Allowlist

DATA = Path(__file__).resolve().parent / "data"
MODEL_DIR = Path(os.environ.get("PII_MODEL_DIR") or Path(__file__).resolve().parents[1] / "model")
WEIGHTS = "model.int8.onnx"

Token = tuple[int, int, np.ndarray]  # (시작, 끝, 라벨별 확률)


@dataclass
class Finding:
    """찾은 개인정보 하나."""

    start: int
    end: int
    label: str
    group: str
    score: float
    review: bool = False  # 가리되, 사람이 확인할 것
    types: dict[str, float] = field(default_factory=dict)
    value: str = ""
    alias: str = ""


def load_labels(path: Path = DATA / "labels.json") -> tuple[dict[str, str], set[str]]:
    """(라벨 → 묶음, 가릴 묶음)"""
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return {lab: name for name, labs in cfg["groups"].items() for lab in labs}, set(cfg["mask"])


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def merge_windows(text: str, windows) -> list[Token]:
    """창마다의 (토큰 위치, 확률)을 글 하나의 토큰 목록으로 합친다.

    확신이 높은 쪽을 고르면 안 된다. 창 끝에 걸린 이름의 첫 조각은 뒤 문맥이 없어서,
    앞 창이 '개인정보 아님'을 높은 확신으로 낸다. 그래서 가장자리까지의 거리로 고른다.
    """
    best: dict[tuple[int, int], tuple[float, float, np.ndarray]] = {}
    last = len(windows) - 1
    for w, (offsets, probs) in enumerate(windows):
        content = [i for i, (s, e) in enumerate(offsets) if e > s]
        first_i, last_i = (content[0], content[-1]) if content else (0, 0)
        for i, ((s, e), p) in enumerate(zip(offsets, probs)):
            while s < e and text[s].isspace():  # 토큰에 붙은 앞 공백은 뺀다
                s += 1
            if s >= e:
                continue
            # 글의 처음과 끝은 잘린 가장자리가 아니다
            distance = min(i - first_i if w > 0 else 1 << 30, last_i - i if w < last else 1 << 30)
            confidence = float(p.max())
            if (s, e) not in best or (distance, confidence) > best[(s, e)][:2]:
                best[(s, e)] = (distance, confidence, p)
    return [(s, e, best[(s, e)][2]) for s, e in sorted(best)]


def decode(tokens: list[Token], id2label: dict[int, str], groups: dict[str, str], threshold: float) -> list[Finding]:
    """토큰 확률 → 구간. 유형은 B와 I를 합한 확률이 가장 큰 것으로 정한다."""
    outside = next(i for i, name in id2label.items() if name == "O")
    pairs: dict[str, list[int]] = {}
    for i, name in id2label.items():
        if name != "O":
            pairs.setdefault(name[2:], [0, 0])[0 if name.startswith("B-") else 1] = i
    names = list(pairs)
    b_idx = np.array([pairs[n][0] for n in names])
    i_idx = np.array([pairs[n][1] for n in names])

    spans: list[dict] = []
    current: dict | None = None
    for s, e, p in tokens:
        score = 1.0 - float(p[outside])
        if score < threshold:
            current = None
            continue
        mass = p[b_idx] + p[i_idx]
        label = names[int(mass.argmax())]
        begins = float(p[pairs[label][0]]) >= float(p[pairs[label][1]])
        if current and current["label"] == label and not begins:
            current["end"] = e
        else:
            current = {"start": s, "end": e, "label": label, "scores": [], "mass": np.zeros(len(names))}
            spans.append(current)
        current["scores"].append(score)
        current["mass"] += mass / max(float(mass.sum()), 1e-9)

    out = []
    for c in spans:
        mean = c["mass"] / len(c["scores"])
        top = sorted(((float(v), names[k]) for k, v in enumerate(mean) if v >= 0.05), reverse=True)[:3]
        out.append(Finding(c["start"], c["end"], c["label"], groups.get(c["label"], "기타"),
                           round(min(c["scores"]), 4), types={n: round(v, 3) for v, n in top}))
    return out


class Detector:
    """모델 하나. 여러 글에 다시 쓴다."""

    def __init__(self, model_dir: str | Path = MODEL_DIR, threshold: float | None = None, threads: int = 4,
                 window: int = 1024, stride: int = 128, allowlist: str | Path | None = DATA / "allowlist.json"):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(model_dir)
        if not (d / WEIGHTS).exists():
            raise FileNotFoundError(f"모델이 없습니다: {d / WEIGHTS}\n먼저 받으세요: python -m pii_masking.download")
        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=window, stride=stride)  # 저장된 학습용 길이(192)를 덮어쓴다
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.id2label = {int(k): v for k, v in config["id2label"].items()}

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(d / WEIGHTS), options, providers=["CPUExecutionProvider"])

        saved = json.loads((d / "thresholds.json").read_text(encoding="utf-8"))
        self.threshold = saved["tau_low"] if threshold is None else threshold
        self.review_below = saved["tau_high"]          # 이 점수보다 낮으면 사람이 확인
        self.type_confidence = saved["type_ambiguity"]  # 유형 확률이 이보다 낮아도 사람이 확인
        self.groups, self.masked_groups = load_labels()
        self.allow = Allowlist(allowlist) if allowlist else None

    def tokens(self, text: str) -> list[Token]:
        """모델 실행. 기준 점수를 바꿔 가며 볼 때는 이 결과를 다시 쓴다."""
        if not text.strip():
            return []
        encoded = self.tokenizer.encode(text)
        windows = []
        for w in [encoded, *encoded.overflowing]:
            ids = np.array([w.ids], dtype=np.int64)
            logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
            windows.append((w.offsets, softmax(logits.astype(np.float32))))
        return merge_windows(text, windows)

    def find(self, text: str, threshold: float | None = None, tokens: list[Token] | None = None) -> list[Finding]:
        """가릴 개인정보만 돌려준다(날짜 · 도시 이름 · 허용 목록은 빠진다)."""
        threshold = self.threshold if threshold is None else threshold
        tokens = self.tokens(text) if tokens is None else tokens
        out = []
        for f in decode(tokens, self.id2label, self.groups, threshold):
            f.value = text[f.start:f.end]
            if f.group not in self.masked_groups or not re.search(r"[0-9A-Za-z가-힣]", f.value):
                continue
            if self.allow and self.allow(f.value, f.group):
                continue
            f.review = f.score < self.review_below or max(f.types.values(), default=1.0) < self.type_confidence
            out.append(f)
        return out
