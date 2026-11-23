"""한국어 사전 기반 단어 복원 — 자음열 후보 생성 + 단어 순위.

기존 디코더에서 '사전' 부분(Lexicon, ConsonantLM, domain_vocab)만 남겼다. 2D 기하(Geometry, 착용별 A·b 보정),
학습형 행 모델(RowModel)·타이밍 모델(TimingModel)·aLeak 2D 내적은 모두 제거되었고,
타격별 기하 점수는 consonant3d.Scorer3D(F 기준 3차원 위치, 학습 없음)가 맡는다.

연결 인터페이스(기존 rank_words(geo, obs, …)와 같은 모양)
  scorer.score_strings(obs, idx) -> (m,) log 점수      obs = scorer.observe(track, alignment)  (consonant3d.Obs3D)
                                                       idx = (m, n) 후보 자음열(키 번호+1)       (Lexicon.strings)
  단어 점수 = 기하 점수(자음열) + λ · log 빈도(단어)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .hangul import LEFT_KEYS, to_consonant_keys

KEYS = list(LEFT_KEYS)
KI = {k: i for i, k in enumerate(KEYS)}


class ConsonantLM:
    """한국어 자음열 트라이그램 log P(c_k | c_{k-2}, c_{k-1}). 상태 0 = 단어 시작, 1..14 = 키.
    사전(텍스트)의 단어 유형 수로 센다 — IMU·사용자 데이터를 쓰지 않으므로 기기·센서와 무관.
    바이그램과 보간. exclude: 평가할 단어를 빼고 만들어 누출을 막는다."""

    def __init__(self, vocab, exclude=(), k_interp: float = 5.0):
        ex = set(exclude)
        C3 = np.zeros((15, 15, 14))
        C2 = np.zeros((15, 14))
        for w, _ in vocab:
            if w in ex:
                continue
            idx = [0, 0] + [KI[c] + 1 for c in to_consonant_keys(w)]
            for a, b, c in zip(idx, idx[1:], idx[2:]):
                C3[a, b, c - 1] += 1
                C2[b, c - 1] += 1
        P2 = (C2 + 0.5) / (C2 + 0.5).sum(1, keepdims=True)
        n3 = C3.sum(2, keepdims=True)
        lam = n3 / (n3 + k_interp)
        self.logp = np.log(lam * (C3 / np.maximum(n3, 1e-9)) + (1 - lam) * P2[None])   # (15,15,14)


def domain_vocab(vocab, domain_words, floor: float | None = None):
    """맥락(사용 분야) 사전: 분야 단어 목록으로 범위를 좁힌다. 빈도는 일반 어휘 빈도, 일반 어휘에 없으면 floor."""
    freq = dict(vocab)
    fl = floor if floor is not None else (min(freq.values()) if freq else 1.0)
    seen, out = set(), []
    for w in domain_words:
        if w not in seen:
            seen.add(w)
            out.append((w, freq.get(w, fl)))
    return out


def open_vocab(top_n: int = 30000, extra_words=(), max_keys: int = 12, path=None):
    """열린 어휘 [(단어, 상대빈도)]: wordfreq 한국어 목록(최대 약 3만)에서 입력 가능한 단어 전부(길이 제한 없이 자음 1~max_keys개)
    + extra_words(사용자 단어, 문서에서 뽑은 단어). 추가 단어의 빈도는 목록 중앙값(이미 있으면 그대로).
    가정: 쌍자음(ㄲㄸㅃㅆㅉ)·ㅒ·ㅖ가 든 단어는 대상에서 제외한다(Shift가 필요 — 수집 규칙과 같음). 그런 추가 단어는 건너뛴다."""
    from .hangul import is_typable
    from .plan import load_vocab
    seen, out = set(), []
    for w, f in load_vocab(path, top_n):
        if w not in seen and is_typable(w) and 1 <= len(to_consonant_keys(w)) <= max_keys:
            seen.add(w)
            out.append((w, f))
    fl = float(np.median([f for _, f in out])) if out else 1.0
    for w in extra_words:
        if w not in seen and is_typable(w) and 1 <= len(to_consonant_keys(w)) <= max_keys:
            seen.add(w)
            out.append((w, fl))
    return out


def words_from_text(text: str) -> list[str]:
    """아무 글(메모, 문서)에서 한글 단어를 뽑는다(등장 순, 중복 제거) — 사전에 없는 내 단어를 넣는 가장 쉬운 방법."""
    import re
    return list(dict.fromkeys(re.findall(r"[가-힣]+", text)))


def load_wordlist(path) -> list[str]:
    """단어 목록 파일 → 한글 단어 리스트(등장 순, 중복 제거).
      .csv : 열 '단어'(없으면 첫 열)만 읽는다. 다른 열(자음열·카테고리 등)은 무시.
      그 외 : 텍스트로 보고 '#'로 시작하는 줄을 뺀 뒤 한글 단어를 모두 추출(words_from_text)."""
    from pathlib import Path
    p = Path(path)
    if p.suffix.lower() == ".csv":
        import csv
        with open(p, encoding="utf-8-sig", newline="") as fh:
            rd = csv.reader(fh)
            header = next(rd, [])
            col = header.index("단어") if "단어" in header else 0
            if "단어" not in header and header:          # 머리글이 없으면 첫 줄도 단어
                rows = [header] + list(rd)
            else:
                rows = list(rd)
            words = [r[col].strip() for r in rows if len(r) > col and r[col].strip()]
        return list(dict.fromkeys(w for w in words if any(0xAC00 <= ord(c) <= 0xD7A3 for c in w)))
    text = "\n".join(ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("#"))
    return words_from_text(text)


def right_counts(word: str) -> list[int]:
    """단어의 자음 타격마다 직전 자음과의 사이 오른손(모음) 키 수. 첫 자음은 0. 한국 -> [0,1,0,1]."""
    from .hangul import to_keys
    ks = to_keys(word)
    cp = [i for i, c in enumerate(ks) if c in KI]
    return [0] + [b - a - 1 for a, b in zip(cp, cp[1:])]


def tail_right(word: str) -> int:
    """단어의 마지막 자음 뒤 오른손(모음) 키 수. 눈 -> 0(받침), 누나 -> 1(끝 모음)."""
    from .hangul import to_keys
    ks = to_keys(word)
    cp = [i for i, c in enumerate(ks) if c in KI]
    return len(ks) - 1 - cp[-1] if cp else 0


class Rhythm:
    """타이핑 리듬 모델 — 라벨 없음. 왼손만 감지하므로 '자음 사이에 오른손(모음) 키가 몇 개 끼었나'를 간격으로 읽는다.
      타격 간격 ikt_k ≈ scale · ratio[사이 모음 수]   (scale = 세션 ikt 중앙값, 모음 1개 간격 기준)
      복귀 시간 tail  ≈ scale · (tail_a + tail_b · 끝 모음 수)
    자음열이 같아도 받침 위치가 다른 단어(ikt 구조가 다른)와, 눈/누나(tail이 다른)를 가른다.
    ratio/tail 계수는 S01~S03 실측으로 고정(모음 0/1/2개 간격 ≈ 0.72 / 1.0 / 1.6 · scale). 기기·사람이 달라도
    scale 하나만 그 세션에서 다시 잡으면 되므로 재학습이 아니다."""
    RATIO = {0: 0.72, 1: 1.0, 2: 1.6, 3: 2.2}
    sd_ratio = 0.35          # ikt 상대 표준편차
    tail_a, tail_b = 1.2, 0.25
    sd_tail = 0.6

    def __init__(self, scale: float = 0.5):
        self.scale = float(scale)

    @staticmethod
    def from_tracks(tracks) -> "Rhythm":
        ik = [d for t in tracks if t.n > 1 for d in np.diff(t.t_strike)]
        return Rhythm(float(np.median(ik)) if ik else 0.5)

    def _r(self, v):
        return self.RATIO.get(min(int(v), 3), self.RATIO[3])

    def loglik(self, nv: list[int], nvt: int, ikt, tail, w_ikt: float = 1.0, w_tail: float = 0.5) -> float:
        s = 0.0
        if ikt is not None and len(ikt) == len(nv) - 1:
            pred = self.scale * np.array([self._r(v) for v in nv[1:]])
            sig = max(self.scale * self.sd_ratio, 0.08)
            s += -w_ikt * (((np.asarray(ikt) - pred) / sig) ** 2).sum() / 2
        if tail is not None and np.isfinite(tail):
            pred = self.scale * (self.tail_a + self.tail_b * min(nvt, 2))
            s += -w_tail * ((tail - pred) / (self.scale * self.sd_tail)) ** 2 / 2
        return s


class Lexicon:
    def __init__(self, vocab):
        self.freq = dict(vocab)
        self.by_len: dict = defaultdict(lambda: defaultdict(list))
        for w, f in vocab:
            c = to_consonant_keys(w)
            self.by_len[len(c)][c].append((w, f))
        self._idx = {}
        self._nv = {}

    def _nv_of(self, w):
        if w not in self._nv:
            self._nv[w] = (right_counts(w), tail_right(w))
        return self._nv[w]

    def strings(self, n):
        """길이 n 자음열 후보 (목록, (m,n) 키 번호+1 배열)."""
        if n not in self._idx:
            cs = list(self.by_len[n])
            self._idx[n] = (cs, np.array([[KI[ch] + 1 for ch in s] for s in cs]) if cs else np.zeros((0, n), int))
        return self._idx[n]

    def rank_words(self, scorer, obs, lam: float = 0.5, unary: np.ndarray | None = None, freq_within: bool = True,
                   rhythm=None, ikt=None, tail=None):
        """[(점수, 단어)] 내림차순. scorer: consonant3d.Scorer3D, obs: scorer.observe(...) 결과.
        unary: 추가 타격별 log 점수 (n,14)(선택).
        freq_within(기본 True): 빈도를 '같은 자음열 그룹 안에서만' 쓴다 — 그룹 최대 빈도를 빼므로 각 그룹의 1위 단어는
          기하 점수(ll)만으로 다른 그룹과 겨루고, 빈도는 그룹 안 순서만 정한다(자음열 간 빈도 편향 제거).
          False면 종전처럼 ll + λ·log f (흔한 단어가 다른 자음열의 정답을 누를 수 있음).
        rhythm/ikt/tail: 주면 타이밍 로그우도(Rhythm.loglik)를 더한다. ikt=track.ikt, tail=track.tail. 자음열이 같아도
          받침 위치(ikt)·끝 모음 유무(tail)가 다른 단어를 가른다(눈/누나)."""
        n = obs.n
        cs, idx = self.strings(n)
        if not cs:
            return []
        ll = scorer.score_strings(obs, idx)
        if unary is not None:
            ll = ll + unary[np.arange(n)[None, :], idx - 1].sum(1)
        out = []
        for i, s in enumerate(cs):
            grp = self.by_len[n][s]
            base = lam * np.log(max(f for _, f in grp)) if freq_within else 0.0
            for w, f in grp:
                sc = ll[i] + lam * np.log(f) - base
                if rhythm is not None:
                    nv, nvt = self._nv_of(w)
                    sc += rhythm.loglik(nv, nvt, ikt, tail)
                out.append((sc, w))
        out.sort(reverse=True)
        return out
