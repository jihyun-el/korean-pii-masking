# 학습 순서

Python 3.12와 NVIDIA GPU(8GB)에서 약 33분 걸린다. 저장소 맨 위 폴더에서 실행한다.

```
python -m pip install -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cu132

python -m training.convert                # KDPII · KLUE-NER을 받아 같은 형식으로
python -m training.synth                  # 문장 틀 → 합성 9,683문장 · 검증 358문장
python -m training.train --name v2        # 에폭마다 training/work/runs/v2/epoch<N>에 저장
python -m training.export_onnx training/work/runs/v2/epoch3 --out model
python -m evaluation.calibrate            # 바뀐 모델로 기준 점수를 다시 정한다
```

- `convert`와 `synth`는 원래 학습에 쓴 문장과 똑같은 결과를 낸다.
- 공개한 모델은 여기에 업무 문서 17,960문장을 더해 학습했다. 이 문장은 공개하지 않으므로, 위 순서로 학습하면 점수가 조금 다르다. 비슷한 문장이 있으면 `--extra 내문장.jsonl`로 더한다.
- 바탕 모델을 비교할 때는 `--backbone klue/roberta-small --epochs 1 --no-synth`처럼 바꾼다.
- `export_onnx`는 기준 점수 파일을 만들지 않는다. 새 폴더로 내보냈다면 `model/thresholds.json`을 복사한 뒤 `tau_low`(기준 점수)와 `tau_high`(사람이 확인할 위쪽 끝)를 고친다.

## 문장 형식

한 줄에 한 문장이다. 위치는 글자 기준이고 끝은 포함하지 않는다. 조사와 호칭은 구간에 넣지 않는다.

```json
{"id": "my:1", "source": "my", "split": "train", "text": "박서윤 매니저에게", "spans": [{"start": 0, "end": 3, "label": "PERSON"}], "ignore": []}
```
