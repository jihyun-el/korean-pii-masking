"""가명으로 바꾸기와 되돌리기.

같은 값은 어디서나 같은 가명이 된다("박서윤" → 언제나 "인물_A"). 외부 모델은 가명만 보고도
누가 누구인지 구별할 수 있고, 돌아온 답은 가명표로 원래 이름을 되살린다. 가명표는 이 객체 안에만 있다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .detector import Detector, Finding
from .josa import PAIR_OF, fit_josa, strip_josa

PREFIX = {
    "PERSON": "인물", "ORGANIZATION": "회사", "STREET_ADDRESS": "주소", "POSTCODE": "우편번호",
    "PHONE": "전화", "EMAIL": "이메일", "USERNAME": "계정", "ACCOUNT_ID": "계정",
    "NATIONAL_ID": "주민번호", "PASSPORT": "여권", "DRIVER_LICENSE": "면허", "BANK_ACCOUNT": "계좌",
    "CREDIT_CARD": "카드", "CREDIT_CARD_CVV": "카드", "VEHICLE_ID": "차량", "TAX_ID": "사업자",
    "MEDICAL_ID": "의료", "LICENSE_NUMBER": "자격", "SECRET": "키", "PASSWORD": "비밀번호",
}
LETTERED = {"인물", "회사"}  # 인물_A처럼 글자로 센다. 나머지는 전화_1처럼 숫자
ALIAS = re.compile(rf"(?:{'|'.join(sorted(set(PREFIX.values()), key=len, reverse=True))})_(?:[A-Z]+|\d+)")
_RESTORE = re.compile(rf"({ALIAS.pattern})(?:({'|'.join(sorted(PAIR_OF, key=len, reverse=True))})(?![가-힣]))?")
MIN_REPEAT = 3  # 이보다 짧은 값은 다른 낱말의 일부일 수 있어, 모델이 찾은 자리만 가린다


@dataclass
class Masked:
    text: str
    findings: list[Finding]

    @property
    def to_review(self) -> list[Finding]:
        """가렸지만 확신이 낮아 사람이 확인할 것."""
        return [f for f in self.findings if f.review]


def _letters(n: int) -> str:
    out = ""
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(65 + r) + out
    return out


class Masker:
    """대화나 문서 묶음 하나에 객체 하나를 쓴다. 그 안에서 가명이 이어진다."""

    def __init__(self, detector: Detector | None = None):
        self.detector = detector or Detector()
        self.aliases: dict[tuple[str, str], str] = {}  # (종류, 값) → 가명
        self.values: dict[str, str] = {}               # 가명 → 값

    def mask(self, text: str, threshold: float | None = None, tokens=None) -> Masked:
        reserved = [m.span() for m in ALIAS.finditer(text)]  # 이미 가명인 자리는 다시 가리지 않는다
        taken = {text[s:e] for s, e in reserved}
        found = [f for f in self.detector.find(text, threshold, tokens)
                 if not any(s < f.end and f.start < e for s, e in reserved)]
        found = self._add_repeats(text, self._trim_josa(text, found), reserved)

        parts, position = [], 0
        for f in found:
            f.alias = self._alias(PREFIX.get(f.label, "기타"), f.value, taken)
            parts += [text[position:f.start], f.alias]
            position = f.end
        return Masked("".join(parts) + text[position:], found)

    def restore(self, text: str) -> str:
        """가명을 원래 값으로 되돌리고, 뒤의 조사를 받침에 맞춘다."""
        def back(m: re.Match) -> str:
            value, josa = self.values.get(m[1]), m[2] or ""
            return m[0] if value is None else value + fit_josa(value, josa)
        return _RESTORE.sub(back, text)

    def leaked(self, text: str) -> list[str]:
        """내보내기 직전 검사: 가명표에 있는 값이 글에 그대로 남아 있으면 돌려준다."""
        return sorted({v for v in self.values.values() if len(v) >= MIN_REPEAT and v in text})

    def _alias(self, prefix: str, value: str, taken: set[str]) -> str:
        key = (prefix, value)
        if key not in self.aliases:
            n = 1
            while (name := f"{prefix}_{_letters(n) if prefix in LETTERED else n}") in self.values or name in taken:
                n += 1
            self.aliases[key], self.values[name] = name, value
        return self.aliases[key]

    def _trim_josa(self, text: str, found: list[Finding]) -> list[Finding]:
        """"박서윤은"까지 잡힌 구간은, "박서윤"이 따로 확인된 값일 때만 조사를 뗀다("김가은"의 '은'은 이름이다)."""
        known = {f.value for f in found} | set(self.values.values())
        out = []
        for f in found:
            short = strip_josa(f.value)
            if short != f.value and short in known:
                f = replace(f, end=f.start + len(short), value=short)
            out.append(f)
        return out

    def _add_repeats(self, text: str, found: list[Finding], reserved: list[tuple[int, int]]) -> list[Finding]:
        """한 번 찾은 값이 다른 자리에 또 있으면 그 자리도 가린다."""
        covered = [(f.start, f.end) for f in found] + reserved
        for f in list(found):
            if len(f.value) < MIN_REPEAT:
                continue
            for m in re.finditer(re.escape(f.value), text):
                if not any(s < m.end() and m.start() < e for s, e in covered):
                    found.append(replace(f, start=m.start(), end=m.end()))
                    covered.append(m.span())
        return sorted(found, key=lambda f: f.start)
