"""문장 틀에 지어낸 값을 채워 학습 문장과 검증 문장을 만든다: python -m training.synth

training/data/templates.jsonl      2,690개 → training/work/processed/synth.jsonl       9,683문장(학습)
training/data/val_templates.jsonl    180개 → training/work/processed/domain_val.jsonl    358문장(검증)

틀은 언어 모델(학습용 gpt-6-luna · gemini-3.5-flash-lite, 검증용 gpt-6.1-sol)로 만들었다. 값은 모두 이 코드가 지어낸다.
빈칸: {사람} {이름} {회사} {주소} {우편번호} {전화} {이메일} {계좌} {주민번호} {API키} {비밀번호} {계정} {날짜}
      {애매:사람} {애매:회사}  "한빛"처럼 사람도 회사도 되는 이름. 문맥이 유형을 정한다
조사: 빈칸 뒤의 "(이)가", "(은)는"을 채운 값의 받침에 맞춰 고른다. 조사는 구간에 넣지 않는다.
검증 문장은 학습과 다른 언어 모델, 다른 틀, 다른 값 목록으로 만든다.
"""
from __future__ import annotations

import json
import random
import re
import string
import sys
from pathlib import Path

from evaluation.kdpii import write

from . import PROCESSED

DATA = Path(__file__).resolve().parent / "data"

LABEL = {"사람": "PERSON", "이름": "PERSON", "회사": "ORGANIZATION", "주소": "STREET_ADDRESS",
         "우편번호": "POSTCODE", "전화": "PHONE", "이메일": "EMAIL", "계좌": "BANK_ACCOUNT",
         "주민번호": "NATIONAL_ID", "API키": "SECRET", "비밀번호": "PASSWORD", "계정": "USERNAME",
         "날짜": "DATE", "애매:사람": "PERSON", "애매:회사": "ORGANIZATION"}
SLOT = re.compile(r"\{(" + "|".join(re.escape(k) for k in sorted(LABEL, key=len, reverse=True)) + r")\}")

SURNAME = list("김이박최정강조윤장임한오서신권황안송류전홍고문양손배백허유남심노하곽성차주우구민진나지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예봉경")
SYL1 = list("민서지수현준우윤도하예주은채진영연유아시원재희성태경동혜정상호훈석빈나다라소리린율온결한솔별새봄철규혁찬용승환")
AMBIG = ["한빛", "다온", "새솔", "하늘", "가람", "누리", "한결", "소망", "미래", "푸름", "온새", "해솔", "나래", "보람", "다솜", "그린", "아라", "하람"]
ORG_ROOT = ["한울", "세움", "누리", "대성", "청솔", "미르", "온빛", "한결", "다산", "새길", "동해", "금강", "태광", "유진", "솔빛", "가온", "빛나", "도담"]
ORG_SUF = ["전자", "소프트", "솔루션", "테크", "물산", "건설", "제약", "랩스", "파트너스", "컨설팅", "디자인", "커머스", "로지스", "에너지", "바이오", "시스템즈", "네트웍스", "푸드"]
ORG_EN = ["Bluepeak", "Nexora", "Corewave", "Brightline", "Silvergate", "Lumina Labs", "Northstar", "Pinecone Data", "Haneul Tech"]
# 실제로 있는 시·도와 구·시의 짝
SIDO_GU = [("서울특별시", "강남구"), ("서울", "서초구"), ("서울특별시", "마포구"), ("서울", "영등포구"), ("서울특별시", "송파구"),
           ("서울", "성동구"), ("부산광역시", "해운대구"), ("부산", "부산진구"), ("인천광역시", "남동구"), ("인천", "연수구"),
           ("대구광역시", "수성구"), ("대전광역시", "유성구"), ("광주광역시", "북구"), ("경기도", "수원시 영통구"),
           ("경기", "성남시 분당구"), ("경기도", "고양시 일산동구"), ("강원특별자치도", "춘천시"), ("충청북도", "청주시 흥덕구"),
           ("전라남도", "순천시"), ("경상북도", "포항시 남구"), ("제주특별자치도", "제주시")]
ROAD = ["테헤란로", "판교역로", "월드컵북로", "양화로", "도산대로", "센텀중앙로", "대학로", "중앙로", "가산디지털1로", "삼성로", "봉은사로", "역삼로", "논현로", "올림픽로"]
DONG = ["역삼동", "삼평동", "서교동", "여의도동", "문정동", "성수동", "우동", "봉명동", "구월동", "연남동"]
BANK = ["국민은행", "신한은행", "우리은행", "하나은행", "농협", "기업은행", "카카오뱅크", "토스뱅크", "케이뱅크", "SC제일은행"]
MAIL = ["naver.com", "gmail.com", "daum.net", "kakao.com", "hanmail.net", "outlook.com"]
ROMA = ["minji", "seojun", "jiwoo", "hyunwoo", "yuna", "doyoon", "sohee", "taeho", "jieun", "kimsy", "parkjh", "leehs", "choi.m", "jung_d"]


def jong(ch: str) -> int:
    c = ord(ch)
    if 0xAC00 <= c <= 0xD7A3:
        return (c - 0xAC00) % 28
    if ch.isdigit():  # 숫자는 읽는 소리 기준(0영 1일 2이 3삼 4사 5오 6육 7칠 8팔 9구)
        return {"0": 21, "1": 8, "3": 16, "6": 1, "7": 8, "8": 8}.get(ch, 0)
    if ch.isalpha():  # 영문은 끝소리 근사
        return 8 if ch.lower() == "l" else 4 if ch.lower() in "mn" else 1 if ch.lower() in "bkp" else 0
    return 0


def r_digits(rng, n):
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def fake(slot: str, rng: random.Random) -> str:
    if slot in ("사람",):
        if rng.random() < 0.08:
            return rng.choice(["Daniel Park", "Sarah Kim", "Kevin Lee", "Emily Choi", "John Han"])
        return rng.choice(SURNAME) + rng.choice(SYL1) + rng.choice(SYL1)
    if slot == "이름":
        return rng.choice(SYL1) + rng.choice(SYL1)
    if slot.startswith("애매"):
        return rng.choice(AMBIG)
    if slot == "회사":
        name = rng.choice(ORG_EN) if rng.random() < 0.15 else rng.choice(ORG_ROOT) + rng.choice(ORG_SUF)
        form = rng.choice(["{}", "{}", "(주){}", "㈜{}", "주식회사 {}", "{} 주식회사"])
        return form.format(name)
    if slot == "주소":
        if rng.random() < 0.7:
            sido, gu = rng.choice(SIDO_GU)
            s = f"{sido} {gu} {rng.choice(ROAD)} {rng.randint(1, 450)}"
            if rng.random() < 0.5:
                s += rng.choice([f", {rng.randint(1, 30)}층", f" {rng.randint(101, 120)}동 {rng.randint(101, 2504)}호",
                                 f", {rng.choice(['한빛타워', '테크노빌딩', '스카이센터', '그린오피스텔'])} {rng.randint(2, 20)}층"])
            return s
        sido, gu = rng.choice(SIDO_GU)
        return f"{sido} {gu} {rng.choice(DONG)} {rng.randint(1, 999)}-{rng.randint(1, 30)}"
    if slot == "우편번호":
        return r_digits(rng, 5)
    if slot == "전화":
        f = rng.choice(["010-{}-{}", "010-{}-{}", "010 {} {}", "010.{}.{}", "02-{}-{}", "031-{}-{}", "070-{}-{}"])
        return f.format(r_digits(rng, rng.choice([3, 4]) if f.startswith("0") and not f.startswith("010") else 4), r_digits(rng, 4))
    if slot == "이메일":
        return f"{rng.choice(ROMA)}{rng.choice(['', str(rng.randint(1, 99))])}@{rng.choice(MAIL + ['company.co.kr', 'corp.kr'])}"
    if slot == "계좌":
        num = rng.choice([f"{r_digits(rng, 3)}-{r_digits(rng, 6)}-{r_digits(rng, 5)}", f"{r_digits(rng, 3)}-{r_digits(rng, 2)}-{r_digits(rng, 6)}",
                          f"{r_digits(rng, 4)}-{r_digits(rng, 3)}-{r_digits(rng, 6)}", r_digits(rng, 12)])
        return f"{rng.choice(BANK)} {num}"
    if slot == "주민번호":
        return f"{rng.randint(60, 99):02d}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}-{rng.randint(1, 4)}{r_digits(rng, 6)}"
    if slot == "API키":
        a = string.ascii_letters + string.digits
        return rng.choice([
            "sk-" + "".join(rng.choice(a) for _ in range(40)), "sk-proj-" + "".join(rng.choice(a) for _ in range(32)),
            "ghp_" + "".join(rng.choice(a) for _ in range(36)), "AKIA" + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(16)),
            "AIza" + "".join(rng.choice(a + "-_") for _ in range(35)), "xoxb-" + r_digits(rng, 12) + "-" + "".join(rng.choice(a) for _ in range(24)),
            "hf_" + "".join(rng.choice(a) for _ in range(34)), "".join(rng.choice("0123456789abcdef") for _ in range(32))])
    if slot == "비밀번호":
        return rng.choice(["Qwer1234!", "P@ssw0rd2026", "dkagh!23", "Sunny#0915", "hello1234^^", "Admin!2026", "zxcv0987*", "Tiger_77!"]) \
            if rng.random() < 0.4 else "".join(rng.choice(string.ascii_letters + string.digits + "!@#$%") for _ in range(rng.randint(8, 14)))
    if slot == "계정":
        return rng.choice(ROMA) + rng.choice(["", "_dev", str(rng.randint(1, 99)), ".kr", "_01"])
    if slot == "날짜":
        y, m, d = rng.randint(2024, 2027), rng.randint(1, 12), rng.randint(1, 28)
        return rng.choice([f"{y}-{m:02d}-{d:02d}", f"{m}월 {d}일", f"{y}년 {m}월 {d}일", f"{m}/{d}", f"{y}.{m:02d}.{d:02d}"])
    raise KeyError(slot)


# 조사 짝: (받침 있을 때, 없을 때)
PAIRS = [("이", "가"), ("은", "는"), ("을", "를"), ("과", "와"), ("으로", "로"), ("이랑", "랑"), ("아", "야"),
         ("이나", "나"), ("이라고", "라고"), ("이에요", "예요")]
PAIR_OF = {t: p for p in PAIRS for t in p} | {"으": ("으로", "로")}
J_TOK = "이에요|이라고|이랑|이나|으로|예요|라고|이|가|은|는|을|를|과|와|으|로|랑|아|야|나"
# 괄호 표기(틀린 표기 "(가)가"도 포함): (A)B
J_PAREN = re.compile(rf"\(({J_TOK})\)({J_TOK}|에요)?")
# 괄호 없이 바로 붙은 조사: 뒤가 공백·문장부호·'의'·끝일 때만
J_RAW = re.compile(rf"({J_TOK})(?=[\s,.!?:;)\]」』\"'·…]|의|$)")


def josa_after(value: str, rest: str) -> tuple[str, int]:
    """빈칸 뒤 조사를 값의 받침에 맞게 고른다. (고른 조사, 소비한 글자 수)"""
    m = J_PAREN.match(rest)
    if m:
        a, b = m.group(1), m.group(2) or ""
        pair = PAIR_OF.get(a + b) or PAIR_OF.get(a) or PAIR_OF.get(b)
        if pair is None:
            return "", 0
        return pick(value, pair), m.end()
    m = J_RAW.match(rest)
    if m and m.group(1) in PAIR_OF:
        return pick(value, PAIR_OF[m.group(1)]), m.end()
    return "", 0


def pick(value: str, pair: tuple[str, str]) -> str:
    j = jong(value.rstrip()[-1]) if value.strip() else 0
    if pair == ("으로", "로"):
        return "로" if j in (0, 8) else "으로"
    return pair[0] if j else pair[1]


def fill(template: str, rng: random.Random) -> dict | None:
    out, spans, pos, n = [], [], 0, 0
    for m in SLOT.finditer(template):
        if m.start() < pos:
            continue
        lead = template[pos:m.start()]
        out.append(lead); n += len(lead)
        val = fake(m.group(1), rng)
        spans.append({"start": n, "end": n + len(val), "label": LABEL[m.group(1)]})
        out.append(val); n += len(val)
        j, used = josa_after(val, template[m.end():])
        out.append(j); n += len(j)
        pos = m.end() + used
    out.append(template[pos:])
    text = "".join(out)
    if "{" in text or "}" in text or re.search(r"\((?:" + J_TOK + r")\)", text):
        return None  # 모르는 빈칸이나 처리 못 한 조사 표기가 남으면 버린다
    return {"text": text, "spans": spans}


# 검증용 값 목록(학습용과 겹치지 않게)
VAL_POOLS = {
    "SYL1": list("가건교규나누단대려로류모미보부사세송아애열오용운율이자종중지찬채청초충택팔평필학해향형효휘흔희"),
    "AMBIG": ["바다", "새벽", "단비", "이슬", "여름", "가을", "노을", "구름", "한별", "새날", "초롱", "모아"],
    "ORG_ROOT": ["해든", "다솔", "늘봄", "참빛", "우리누리", "청운", "백두", "한마음", "새하늘", "은하"],
    "ORG_SUF": ["정보통신", "산업", "엔지니어링", "미디어", "헬스케어", "모빌리티", "인베스트", "아카데미", "케미칼", "글로벌"],
    "ORG_EN": ["Vantix", "Orbisoft", "Kestrel Labs", "Greenfield AI", "Mosaic Data"],
    "ROAD": ["을지로", "종로", "세종대로", "한강대로", "디지털로", "광교중앙로", "경수대로", "해운대로", "동탄대로", "첨단과기로"],
    "DONG": ["을지로동", "청운동", "광교동", "동탄동", "범어동", "둔산동", "송도동", "상무동"],
    "ROMA": ["eunbi", "gyuho", "sora.k", "yjlee", "hjchoi", "dahye", "jw_park", "minseok"],
}


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / name).open(encoding="utf-8")]


def make(templates: list[dict], repeat: int, seed: int, source: str, split: str) -> list[dict]:
    rng, out = random.Random(seed), []
    for i, t in enumerate(templates):
        for k in range(1 if t["kind"] == "neg" else repeat):  # neg: 개인정보가 없는 문장
            r = fill(t["template"], rng) if t["kind"] == "slot" else {"text": t["template"], "spans": []}
            if r is None:  # 채우지 못한 틀. 학습 문장은 그 틀을 건너뛰고, 검증 문장은 다시 채워 본다
                if split == "train":
                    break
                continue
            out.append({"id": f"{source}:{i}:{k}", "source": source, "split": split, "style": t["style"], **r, "ignore": []})
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    train = make(read("templates.jsonl"), 4, 7, "synth", "train")
    globals().update(VAL_POOLS)
    val = make(read("val_templates.jsonl"), 2, 2026, "domain_val", "val")
    for name, records in (("synth", train), ("domain_val", val)):
        write(PROCESSED / f"{name}.jsonl", records)
        print(f"{name}: {len(records):,}문장")


if __name__ == "__main__":
    main()
