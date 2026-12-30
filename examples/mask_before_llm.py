"""외부 모델에 묻기: 가려서 보내고, 돌아온 답을 원래 이름으로 되돌린다.

python -m examples.mask_before_llm                           보낼 글만 확인한다(아무것도 보내지 않는다)
python -m examples.mask_before_llm 메일.txt "답장 초안 써 줘"

실제로 보내려면 OpenAI 호환 주소를 환경변수로 준다:
  LLM_BASE_URL=https://.../v1   LLM_API_KEY=...   LLM_MODEL=...
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

from pii_masking import Masker

SYSTEM = "인물_A, 회사_A, 전화_1 같은 표기는 가명이다. 풀거나 바꾸지 말고 그대로 쓴다."


def ask(messages: list[dict]) -> str:
    request = urllib.request.Request(
        os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions",
        data=json.dumps({"model": os.environ["LLM_MODEL"], "messages": messages}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['LLM_API_KEY']}"})
    with urllib.request.urlopen(request, timeout=120) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "mail.txt"
    question = sys.argv[2] if len(sys.argv) > 2 else "이 메일에 보낼 답장을 두 문장으로 써 줘."

    masker = Masker()
    masked = masker.mask(f"{question}\n\n{Path(path).read_text(encoding='utf-8')}")
    if leaked := masker.leaked(masked.text):  # 보내기 직전 검사
        sys.exit(f"가리지 못한 값이 남아 있어 보내지 않았습니다: {len(leaked)}개")

    print(f"── 보낼 글 ({len(masked.findings)}곳 가림, 확인 필요 {len(masked.to_review)}곳)\n{masked.text}")
    if not os.environ.get("LLM_BASE_URL"):
        print("── LLM_BASE_URL이 없어 보내지 않았습니다. 아래는 지어낸 답으로 복원만 보인 것입니다.")
        answer = "인물_B는 휴가라고 하니 인물_C에게 전화_1로 연락해 보세요."
    else:
        answer = ask([{"role": "system", "content": SYSTEM}, {"role": "user", "content": masked.text}])
    print(f"── 돌아온 답\n{answer}\n── 내 화면\n{masker.restore(answer)}")


if __name__ == "__main__":
    main()
