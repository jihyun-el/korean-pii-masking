"""조사 처리: 떼기, 받침에 맞춰 고르기."""
from __future__ import annotations

import re

JOSA = re.compile(r"(으로|에서|에게|께서|까지|부터|이랑|하고|이나|은|는|이|가|을|를|에|의|와|과|로|도|만|랑|나)$")
# (받침 있을 때, 없을 때)
PAIRS = [("은", "는"), ("이", "가"), ("을", "를"), ("과", "와"), ("으로", "로"), ("이랑", "랑"), ("이나", "나")]
PAIR_OF = {j: pair for pair in PAIRS for j in pair}


def strip_josa(word: str) -> str:
    """끝의 조사를 뗀다. 남는 말이 두 글자보다 짧으면 그대로 둔다."""
    m = JOSA.search(word)
    return word[:m.start()] if m and m.start() >= 2 else word


def final_sound(char: str) -> int | None:
    """받침 번호(0은 없음, 8은 ㄹ). 숫자는 읽는 소리로 본다. 그 밖의 글자는 None."""
    if "가" <= char <= "힣":
        return (ord(char) - 0xAC00) % 28
    return {"0": 21, "1": 8, "3": 16, "6": 1, "7": 8, "8": 8}.get(char, 0) if char in "0123456789" else None


def fit_josa(word: str, josa: str) -> str:
    """word 뒤에 올 조사를 받침에 맞게 고른다. 한글이나 숫자로 끝나지 않으면 바꾸지 않는다."""
    final = final_sound(word[-1:]) if word else None
    if josa not in PAIR_OF or final is None:
        return josa
    with_final, without = PAIR_OF[josa]
    if with_final == "으로":
        return without if final in (0, 8) else with_final  # ㄹ 받침 뒤에는 '로'
    return with_final if final else without
