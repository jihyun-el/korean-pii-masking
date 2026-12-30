"""모델 없이 도는 시험: python -m unittest

모델이 model/에 있으면 실제 모델 시험까지 돈다.
"""
from __future__ import annotations

import random
import unittest

import numpy as np

from pii_masking import Detector, Finding, Masker
from pii_masking.allow import Allowlist
from pii_masking.detector import DATA, MODEL_DIR, WEIGHTS, decode, merge_windows
from pii_masking.josa import fit_josa, strip_josa

ID2LABEL = {0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ORGANIZATION", 4: "I-ORGANIZATION"}
GROUPS = {"PERSON": "사람", "ORGANIZATION": "조직"}


class WordList:
    """정해 둔 낱말만 찾는 가짜 모델."""

    def __init__(self, **words: str):
        self.words = words

    def find(self, text, threshold=None, tokens=None):
        out, used = [], text
        for word, label in self.words.items():
            if (i := used.find(word)) >= 0:  # 한 번씩만 찾는다. 이미 찾은 자리와 겹치지 않는다
                out.append(Finding(i, i + len(word), label, "", 1.0, value=word))
                used = used[:i] + "\0" * len(word) + used[i + len(word):]
        return sorted(out, key=lambda f: f.start)


class Decode(unittest.TestCase):
    def spans(self, rows, threshold):
        tokens = [(i, i + 1, np.array(p)) for i, p in enumerate(rows)]
        return [(f.start, f.end, f.label, f.score) for f in decode(tokens, ID2LABEL, GROUPS, threshold)]

    def test_tokens_become_one_span_scored_by_weakest(self):
        rows = [[.1, .9, 0, 0, 0], [.4, 0, .6, 0, 0], [1, 0, 0, 0, 0]]
        self.assertEqual(self.spans(rows, .5), [(0, 2, "PERSON", .6)])

    def test_lower_threshold_masks_more(self):
        rows = [[.95, .05, 0, 0, 0], [1, 0, 0, 0, 0]]
        self.assertEqual(self.spans(rows, .5), [])
        self.assertEqual(self.spans(rows, .01), [(0, 1, "PERSON", .05)])

    def test_new_begin_splits(self):
        rows = [[0, 1, 0, 0, 0], [0, 1, 0, 0, 0]]
        self.assertEqual([s[:2] for s in self.spans(rows, .5)], [(0, 1), (1, 2)])

    def test_overlapping_windows_prefer_the_middle(self):
        """앞 창의 끝에 걸린 토큰은 확신이 높아도 뒤 창의 예측에 진다."""
        cut, whole = np.array([1.0, 0, 0, 0, 0]), np.array([.2, .8, 0, 0, 0])
        plain = np.array([.9, .1, 0, 0, 0])
        first = ([(0, 1), (1, 2), (2, 3)], [plain, plain, cut])
        second = ([(1, 2), (2, 3), (3, 4)], [plain, whole, plain])
        self.assertIs(merge_windows("가나다라", [first, second])[2][2], whole)


class Mask(unittest.TestCase):
    def test_same_value_same_alias_across_texts(self):
        m = Masker(WordList(박서윤="PERSON", 김민지="PERSON"))
        self.assertEqual(m.mask("박서윤이 김민지에게").text, "인물_A이 인물_B에게")
        self.assertEqual(m.mask("김민지와 박서윤").text, "인물_B와 인물_A")

    def test_repeats_are_masked_even_if_found_once(self):
        self.assertEqual(Masker(WordList(박서윤="PERSON")).mask("박서윤, 박서윤").text, "인물_A, 인물_A")

    def test_josa_is_trimmed_only_for_known_values(self):
        self.assertEqual(Masker(WordList(박서윤은="PERSON", 박서윤="PERSON")).mask("박서윤은 박서윤").text, "인물_A은 인물_A")
        self.assertEqual(Masker(WordList(김가은="PERSON")).mask("김가은").text, "인물_A")

    def test_existing_alias_is_kept(self):
        m = Masker(WordList(박서윤="PERSON"))
        self.assertEqual(m.mask("인물_A와 박서윤").text, "인물_A와 인물_B")

    def test_restore_fits_josa(self):
        m = Masker(WordList(박서윤="PERSON", 김민지="PERSON"))
        m.mask("박서윤 김민지")
        self.assertEqual(m.restore("인물_A는 인물_B을 만났다. 인물_A가 인물_B로, 인물_C는 그대로."),
                         "박서윤은 김민지를 만났다. 박서윤이 김민지로, 인물_C는 그대로.")

    def test_leaked(self):
        m = Masker(WordList(박서윤="PERSON"))
        masked = m.mask("박서윤입니다").text
        self.assertEqual((m.leaked(masked), m.leaked("박서윤입니다")), ([], ["박서윤"]))


class Words(unittest.TestCase):
    def test_josa(self):
        self.assertEqual([fit_josa(w, "로") for w in ("서울", "부산", "제주", "2093", "2098", "abc")],
                         ["로", "으로", "로", "으로", "로", "로"])
        self.assertEqual((strip_josa("국방부는"), strip_josa("이은")), ("국방부", "이은"))

    def test_allowlist(self):
        allow = Allowlist(DATA / "allowlist.json")
        self.assertTrue(all(allow(w, "조직") for w in ("국세청", "국방부는", "강남구청", "수원세무서")))
        self.assertFalse(any(allow(w, "조직") for w in ("누리솔루션", "한빛초등학교")))

    def test_synthetic_spans_point_at_the_value(self):
        from training.synth import fill
        r = fill("{사람}(이)가 {회사}(으)로 {전화}(을)를 남겼다.", random.Random(0))
        values = [r["text"][s["start"]:s["end"]] for s in r["spans"]]
        self.assertEqual([s["label"] for s in r["spans"]], ["PERSON", "ORGANIZATION", "PHONE"])
        self.assertTrue(all(v == v.strip() and v for v in values))
        self.assertNotRegex(r["text"], r"[{}]|\((이|으|을)\)")


@unittest.skipUnless((MODEL_DIR / WEIGHTS).exists(), "모델 없음: python -m pii_masking.download")
class RealModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = Detector()

    def test_business_mail(self):
        text = ("누리솔루션 영업팀 박서윤입니다. 견적은 버전 2.3 기준 1,250만 원이고, 급하시면 010-4417-2093이나 "
                "seoyun.park@nurisol.co.kr로 연락 주세요. 국세청 신고 건은 김민지 매니저가 맡습니다.")
        m = Masker(self.detector)
        masked = m.mask(text)
        for private in ("누리솔루션", "박서윤", "010-4417-2093", "seoyun.park@nurisol.co.kr", "김민지"):
            self.assertNotIn(private, masked.text)
        for public in ("버전 2.3", "1,250만 원", "국세청"):
            self.assertIn(public, masked.text)
        self.assertEqual(m.restore(masked.text), text)

    def test_long_text_uses_windows(self):
        text = "회의에서 다음 주 일정을 정했습니다. " * 200 + "담당은 박서윤 매니저입니다."
        self.assertIn("박서윤", [f.value for f in self.detector.find(text)])


if __name__ == "__main__":
    unittest.main()
