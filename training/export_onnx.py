"""학습한 모델을 ONNX로 내보내고 8비트로 양자화한다.

python -m training.export_onnx training/work/runs/v2/epoch3 --out model

1. 32비트로 내보낸 뒤 토큰 8 · 200 · 577 · 1,024개에서 torch와 출력을 대조한다(통과 기준: 최대 차이 0.001 이하).
   바탕 모델이 128토큰 단위의 국소 주의를 써서, 내보낼 때 길이가 고정되면 긴 글에서만 어긋난다.
2. 가중치를 8비트로 바꾼다. 확률이 조금 달라지므로 기준 점수는 이 모델로 다시 정한다(evaluation.calibrate).

주의 연산은 eager로 내보낸다. sdpa로 내보내면 층마다 행렬 검사 연산이 붙어 577토큰에서 400ms, eager는 250ms였다.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from transformers import AutoModelForTokenClassification, AutoTokenizer

from pii_masking.detector import MODEL_DIR, WEIGHTS

from .common import load

LENGTHS = [8, 200, 577, 1024]


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def difference(model, path: Path, inputs: list[torch.Tensor]) -> float:
    session, worst = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]), 0.0
    for x in inputs:
        with torch.no_grad():
            expected = model(input_ids=x, attention_mask=torch.ones_like(x)).logits.float().numpy()
        got = session.run(["logits"], {"input_ids": x.numpy(), "attention_mask": np.ones(x.shape, dtype=np.int64)})[0]
        same = float((expected.argmax(-1) == got.argmax(-1)).mean())
        worst = max(worst, float(np.abs(expected - got).max()))
        print(f"  토큰 {x.shape[1]:5}: 최대 차이 {np.abs(expected - got).max():.1e}, 라벨 일치 {same:.4f}")
    return worst


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=MODEL_DIR)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(a.checkpoint)
    model = AutoModelForTokenClassification.from_pretrained(a.checkpoint, dtype=torch.float32, attn_implementation="eager").eval()
    if hasattr(model.config, "reference_compile"):
        model.config.reference_compile = False
    text = "\n".join(r["text"] for r in load("domain_val", "val"))
    inputs = [tokenizer(text, truncation=True, max_length=n, return_tensors="pt")["input_ids"] for n in LENGTHS]

    full = a.out / "model.onnx"
    torch.onnx.export(Logits(model), (inputs[1], torch.ones_like(inputs[1])), str(full),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={k: {1: "length"} for k in ("input_ids", "attention_mask", "logits")},
                      opset_version=18, dynamo=False)
    print(f"32비트 {full.stat().st_size / 1e6:.0f}MB")
    if difference(model, full, inputs) > 1e-3:
        sys.exit("torch와 출력이 다릅니다(기준 0.001).")

    prepared = a.out / "prepared.onnx"
    quant_pre_process(str(full), str(prepared), skip_symbolic_shape=True)
    quantize_dynamic(str(prepared), str(a.out / WEIGHTS), weight_type=QuantType.QInt8, per_channel=True)
    prepared.unlink()
    print(f"8비트 {(a.out / WEIGHTS).stat().st_size / 1e6:.0f}MB")
    difference(model, a.out / WEIGHTS, inputs)
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        shutil.copy2(a.checkpoint / name, a.out / name)


if __name__ == "__main__":
    main()
