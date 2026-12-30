"""허용 목록: 모델이 찾아도 가리지 않을 이름(공개 기관 · 흔한 조직 · 공개 기업).

모델은 "조직인가"만 판단하고, 가릴지는 목록이 정한다.
패턴은 "지명 + 공공 기관 종류"(강남구청, 수원세무서)에만 쓴다. 학교 이름은 계속 가린다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .josa import strip_josa


class Allowlist:
    def __init__(self, path: str | Path):
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        self.exact = {group: set(names) for group, names in cfg["exact"].items()}
        self.patterns = {group: [re.compile(p) for p in ps] for group, ps in cfg["patterns"].items()}

    def __call__(self, text: str, group: str) -> bool:
        candidates = {text.strip(), strip_josa(text.strip())}  # "국방부는"도 "국방부"로 본다
        names, patterns = self.exact.get(group, set()), self.patterns.get(group, [])
        return any(c in names or any(p.fullmatch(c) for p in patterns) for c in candidates)
