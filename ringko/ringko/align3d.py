"""센서 좌표계 → 키보드 좌표계 정렬 — 라벨·학습 없이(또는 몇 번의 탭으로) 한 세션 안에서 추정.

남는 미지수와 정하는 방법
  자이로 부호(축 규약)   estimate_gyro_sign: 정지 구간 쌍 사이 중력 방향 변화(가속도계 실측) vs 자이로 적분 예측.
                         8가지 부호 중 오차 최소. 중력 축 둘레 회전이 부족해 판정이 애매한 축은
                         'F 복귀 닫힘 오차가 작은 쪽'으로 고른다(역시 라벨 없음).
  중력(up)              track3d: 단어마다 F 정지 창의 가속도 평균 → 센서 부착 방향(롤·피치)이 달라도 자동
  yaw θ, 손잡이 flip,    fit_alignment: 세션의 타격 위치 구름을 키보드 배열에 맞추는 EM (라벨 없음)
  배율 s                   E: 현재 정렬로 사슬 주변확률 γ_kc (consonant3d, 선택: 사전 자음 트라이그램)
                           M: 가중 Procrustes — θ = atan2(Σγ (o×c), Σγ (o·c)),  s = Σγ |o|² / Σγ (c·R o)
                           초기값 격자(θ 12개 × flip 2개)마다 돌리고 '주변 우도'(사슬 log Z 합)가 최대인 것을 고른다.
                         yaw 불확실성 σ_ψ: 단어별 최적 θ_w의 원형 분산(von Mises κ) → 점수의 방향 항 가중이 저절로 조절
  (선택) 탭 캘리브레이션  fit_from_taps: F→G, F→D 등 '알려진 키' 몇 번(라벨 수 개) → 바로 Procrustes.
                           이것은 '초기 캘리브레이션'이지 모델 학습이 아니다: 추정하는 것은 θ, flip, s 세 숫자뿐.
"""
from __future__ import annotations

import itertools

import numpy as np

from .consonant3d import Alignment, Scorer3D, chain_marginals
from .keymap3d import KI


# --------------------------------------------------------------------------- 자이로 부호
def _still_segments(t, acc, gyr_raw, win_s=0.1, gyro_dps=5.0, acc_ptp_g=0.02):
    dt = float(np.median(np.diff(t)))
    n = max(3, int(round(win_s / dt)))
    gn = np.degrees(np.linalg.norm(gyr_raw, axis=1))
    an = np.linalg.norm(acc, axis=1) / 9.80665
    pad_g = np.r_[np.full(n, 1e9), gn]
    pad_a = np.r_[np.full(n, an[0]), an]
    sw = np.lib.stride_tricks.sliding_window_view
    still = (sw(pad_g, n + 1).max(1) < gyro_dps) & (np.ptp(sw(pad_a, n + 1), axis=1) < acc_ptp_g)
    segs, i = [], 0
    while i < len(t):
        if still[i]:
            j = i
            while j < len(t) and still[j]:
                j += 1
            segs.append((i, j))
            i = j
        else:
            i += 1
    return segs, still


_SIGNS = list(itertools.product([1, -1], repeat=3))


def _qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def compose_rotvecs(v: np.ndarray) -> np.ndarray:
    """v (..., N, 3) 회전 벡터 → R_1 R_2 … R_N (..., 3, 3). 루프 `R = R @ rotvec_to_mat(v_i)`와 같은 순서(body 기준),
    쿼터니언 쌍 곱을 log2(N)단계로 벡터화."""
    th = np.linalg.norm(v, axis=-1, keepdims=True)
    k = np.where(th > 1e-12, v / np.maximum(th, 1e-300), 0.0)
    q = np.concatenate([np.cos(th / 2), np.sin(th / 2) * k], -1)
    while q.shape[-2] > 1:
        if q.shape[-2] % 2:
            eye = np.zeros(q.shape[:-2] + (1, 4))
            eye[..., 0] = 1.0
            q = np.concatenate([q, eye], -2)
        q = _qmul(q[..., 0::2, :], q[..., 1::2, :])
    w, x, y, z = np.moveaxis(q[..., 0, :], -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def estimate_gyro_sign(t, acc, gyr_raw, max_pairs: int = 2000, err_cap_deg: float = 30.0,
                       amb_ratio: float = 1.3) -> dict:
    """반환 {'sign': (3,), 'errors': {sign: 점수[deg]}, 'ambiguous': [후보 sign...]}.
    gyr_raw: 부호 보정 전 자이로 [rad/s].

    점수 = 쌍별 중력 예측 오차(최대 err_cap_deg로 자름)의 '자이로 회전량 가중 평균'.
    중앙값을 쓰면 회전이 거의 없는 타이핑 쌍(어느 부호든 오차가 비슷함)이 다수라서 axes 단계처럼
    크게 돌린 소수 쌍의 증거가 묻힌다(S01 w3: 정답 1.59° vs 오답 1.66°로 애매 → 오판). 회전량 가중이면
    정보가 있는 쌍이 점수를 정하고, 상한은 정지 구간 오검출 같은 이상치 쌍의 영향을 막는다."""
    segs, still = _still_segments(t, acc, gyr_raw)
    bias = np.median(gyr_raw[still], axis=0) if still.any() else np.zeros(3)
    pairs = []
    for ia, (a0, a1) in enumerate(segs):
        for b0, b1 in segs[ia + 1:ia + 3]:
            ga, gb = acc[a0:a1].mean(0), acc[b0:b1].mean(0)
            ga, gb = ga / np.linalg.norm(ga), gb / np.linalg.norm(gb)
            ang = np.degrees(np.arccos(np.clip(ga @ gb, -1, 1)))
            if ang > 1.0 and t[b0] - t[a1 - 1] < 10.0:
                pairs.append((a1 - 1, b0, ga, gb, ang))
    if len(pairs) > max_pairs:                     # 회전이 큰 쌍 위주로
        pairs = sorted(pairs, key=lambda p: -p[4])[:max_pairs]
    if not pairs:                                   # 판정 불가 → 호출 쪽 기본값(frames.GYRO_SIGN)
        return {"sign": None, "errors": {s: np.nan for s in _SIGNS}, "ambiguous": [], "n_pairs": 0}
    S = np.array(_SIGNS, float)[:, None, :]
    E = np.zeros((len(pairs), len(_SIGNS)))
    rot = np.zeros(len(pairs))
    for k, (i0, i1, ga, gb, _) in enumerate(pairs):
        V = (gyr_raw[i0:i1] - bias) * np.diff(t[i0:i1 + 1])[:, None]
        rot[k] = np.linalg.norm(V, axis=1).sum()
        R = compose_rotvecs(S * V[None])                                   # (8, 3, 3)
        E[k] = np.degrees(np.arccos(np.clip(np.einsum("sji,j,i->s", R, ga, gb), -1, 1)))
    w = rot / max(rot.sum(), 1e-12)
    score = (np.minimum(E, err_cap_deg) * w[:, None]).sum(0)
    errs = {s: float(v) for s, v in zip(_SIGNS, score)}
    order = sorted(errs, key=lambda k: errs[k])
    best = order[0]
    amb = [k for k in order if errs[k] <= amb_ratio * errs[best]]       # 중력으로 가르기 애매한 후보(상대 기준)
    return {"sign": np.array(best, float), "errors": errs, "ambiguous": amb, "n_pairs": len(pairs)}


def choose_gyro_sign(sd, phase: str = "continuous", strikes=None, source: str = "keylog") -> dict:
    """세션 하나의 자이로 부호를 라벨 없이 정한다. 1) 중력 예측 오차 2) 애매한 후보끼리는 F 복귀 닫힘 오차(중앙값) 최소.
    strikes/source: 닫힘 계산에 쓸 타격(track3d.track_session과 같은 형식). None이면 키 로그.
    반환 estimate_gyro_sign 결과 + {'sign', 'by'}."""
    from .frames import GYRO_SIGN
    from .motion import G
    from .track3d import TrackParams, strikes_from_keylog, track_session
    t = sd.imu.host_ns.to_numpy() / 1e9
    acc = sd.imu[["ax", "ay", "az"]].to_numpy() * G
    gyr = np.radians(sd.imu[["gx", "gy", "gz"]].to_numpy())
    r = estimate_gyro_sign(t, acc, gyr)
    if r["sign"] is None:
        r.update(sign=GYRO_SIGN.copy(), by="default")
        return r
    r["by"] = "gravity"
    # 중력과 거의 나란한 축 둘레의 회전은 중력 방향을 바꾸지 않으므로, 그 축의 부호는 중력 시험으로 정할 수 없다
    # (오차 차이가 커 보여도 잡음일 뿐 — S01 w1a 연속 타이핑 구간만 볼 때 x 부호를 틀리게 확정했음).
    # 여러 방향으로 돌린 'axes' 구간이 없으면(정지 자세들의 중력 방향이 한쪽에 몰려 있으면) 그 축의 부호를 뒤집은
    # 후보를 항상 닫힘 비교에 올린다.
    segs, still = _still_segments(t, acc, gyr)
    if still.any():
        gd = acc[still] / np.linalg.norm(acc[still], axis=1, keepdims=True)
        gm = gd.mean(0)
        ax = int(np.argmax(np.abs(gm)))
        if abs(gm[ax]) > 0.8 and np.mean(np.abs(gd[:, ax]) < 0.5) < 0.02:
            alt = list(int(x) for x in r["sign"])
            alt[ax] = -alt[ax]
            if tuple(alt) not in [tuple(a) for a in r["ambiguous"]]:
                r["ambiguous"] = list(r["ambiguous"]) + [tuple(alt)]
                r["gravity_axis_unobservable"] = ax
    if len(r["ambiguous"]) > 1:
        if strikes is None:
            strikes, source = strikes_from_keylog(sd, phase), "keylog"
        cl = {}
        for s in r["ambiguous"][:4]:
            trs, _ = track_session(sd, strikes, phase, TrackParams(gyro_sign=np.array(s, float)), source=source)
            cl[s] = {w.trial_id: float(np.linalg.norm(w.closure)) for w in trs if w.has_return}
        # 중력 1위(best)를 기본으로 두고, 다른 후보는 best와 '일대일'로만 겨룬다. 여러 후보 다수결은
        # 닫힘에 거의 영향 없는 축(예: z 부호)끼리 표가 갈려 우연히 오답이 이길 수 있다(S01 w3: 40% 대 33%).
        # 후보가 이기려면 단어별 쌍비교 승률 ≥ win_min 이고 닫힘 중앙값도 best보다 작아야 한다.
        best = tuple(int(x) for x in r["sign"])
        win_min = 0.6
        r["closure_by_sign"] = {}
        pick, pick_rate = best, 0.0
        for s, v in cl.items():
            common = set(v) & set(cl[best])
            rate = (sum(v[tid] < cl[best][tid] for tid in common) / len(common)) if common and s != best else 0.5
            med = float(np.median(list(v.values()))) if v else np.nan
            r["closure_by_sign"][s] = (med, rate)
            if s != best and rate >= win_min and med < np.median(list(cl[best].values())) and rate > pick_rate:
                pick, pick_rate = s, rate
        r["sign"] = np.array(pick, float)
        r["by"] = "gravity+closure" if pick != best else "gravity(closure agrees)"
    return r


# --------------------------------------------------------------------------- yaw / flip / scale EM
def _procrustes(O, C, w):
    """가중: K ≈ R(θ)O/s 를 C에 맞춤. O, C (N,2). 반환 θ, s."""
    a = (w * (O * C).sum(1)).sum()
    b = (w * (O[:, 0] * C[:, 1] - O[:, 1] * C[:, 0])).sum()
    th = np.arctan2(b, a)
    proj = a * np.cos(th) + b * np.sin(th)                      # Σ w C·R O
    s = (w * (O ** 2).sum(1)).sum() / max(proj, 1e-9)
    return float(th), float(s)


def _collect(tracks, scorer, al, lm, gamma):
    O, C, W, logz, per = [], [], [], 0.0, []
    C2 = scorer.kb.C2
    for tr in tracks:
        if not np.isfinite(tr.P).all():
            continue
        M, lz = chain_marginals(scorer.observe(tr, al), lm, gamma, return_logz=True)
        logz += lz
        h = tr.P[:, :2] * [1.0, al.flip]
        Ow = np.repeat(h, 14, 0)
        Cw = np.tile(C2, (len(h), 1))
        ww = M.ravel() / np.repeat(tr.sig ** 2, 14)
        O.append(Ow)
        C.append(Cw)
        W.append(ww)
        per.append((Ow, Cw, ww))
    return np.vstack(O), np.vstack(C), np.concatenate(W), logz, per


def consonant_prior(vocab) -> np.ndarray:
    """사전(텍스트)에서 센 14자음 상대 빈도 π (단어 유형 기준). IMU 학습 아님."""
    from .hangul import to_consonant_keys
    c = np.ones(14)
    for w, _ in vocab:
        for ch in to_consonant_keys(w):
            c[KI[ch]] += 1
    return c / c.sum()


def moment_scale(tracks, prior: np.ndarray, kb=None, clip=(0.6, 1.5), noise: bool = True) -> float:
    """라벨 없는 배율 s: 관측 타격의 평균 수평 F 거리 = 사전 자음 빈도 π로 본 기대 거리가 되는 s.
    noise=True: 기대 거리에 추적 잡음을 넣는다 — E|s·c_k + ε|, ε ~ N(0, σ²I), σ = 타격 σ의 중앙값.
      잡음은 거리를 항상 늘리므로(특히 F 근처 키) 무시하면 s가 과대 추정된다. s에 대해 단조 증가라 이분법으로 푼다.
    noise=False: 이전 방식 s = 평균 거리 / Σ π_k d_k.
    회전·거울에 불변이라 정렬보다 먼저 정할 수 있다(EM 안에서 배율까지 풀면 F 쪽으로 붕괴함 — S01 확인)."""
    from .keymap3d import Keyboard3D
    kb = kb or Keyboard3D()
    ok = [t for t in tracks if np.isfinite(t.P).all()]
    r = np.concatenate([np.linalg.norm(t.P[:, :2], axis=1) for t in ok])
    if not noise:
        return float(np.clip(r.mean() / (prior * kb.d).sum(), *clip))
    sig = float(np.median(np.concatenate([t.sig for t in ok])))
    eps = np.random.default_rng(0).normal(0, sig, (400, 1, 2))            # 고정 난수(재현 가능)

    def expect(s):
        return float((prior * np.linalg.norm(s * kb.C2[None] + eps, axis=-1).mean(0)).sum())

    lo, hi = clip
    if expect(lo) >= r.mean():
        return float(lo)
    if expect(hi) <= r.mean():
        return float(hi)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if expect(mid) < r.mean() else (lo, mid)
    return float(0.5 * (lo + hi))


def fit_alignment(tracks, scorer: Scorer3D | None = None, lm=None, gamma: float = 0.5, flips=(1.0, -1.0),
                  n_theta: int = 12, iters: int = 6, sigma_yaw_em: float = np.radians(20),
                  scale: float | None = None, prior: np.ndarray | None = None, verbose: bool = False,
                  scale_noise: bool = False) -> Alignment:
    """라벨 없는 EM 정렬(yaw θ, 손잡이 flip). tracks: track3d.WordTrack 목록(같은 세션·같은 착용).
    scale: None이면 moment_scale(prior 필요; prior도 None이면 1.0 = '센서 이동 ≈ 손끝 이동' 물리 가정)."""
    scorer = scorer or Scorer3D()
    sc = Scorer3D(scorer.kb, "sector", scorer.w_abs, scorer.w_rel, scorer.w_dir)
    if scale is None:
        scale = moment_scale(tracks, prior, scorer.kb, noise=scale_noise) if prior is not None else 1.0
    best = None
    for flip in flips:
        for th0 in np.linspace(-np.pi, np.pi, n_theta, endpoint=False):
            al = Alignment(th0, flip, scale, sigma_yaw_em, "em")
            for _ in range(iters):
                O, C, W, logz, _ = _collect(tracks, sc, al, lm, gamma)
                th, _ = _procrustes(O, C, W)
                if abs(np.angle(np.exp(1j * (th - al.theta)))) < 1e-4:
                    al = Alignment(th, flip, scale, sigma_yaw_em, "em")
                    break
                al = Alignment(th, flip, scale, sigma_yaw_em, "em")
            _, _, _, logz, per = _collect(tracks, sc, al, lm, gamma)
            if verbose:
                print(f"  flip {flip:+.0f} θ0 {np.degrees(th0):6.0f}° → θ {np.degrees(al.theta):6.1f}° s {al.scale:.2f} logZ {logz:.1f}")
            if best is None or logz > best[0]:
                best = (logz, al, per)
    logz, al, per = best
    # yaw 불확실성: 단어별 θ_w (같은 γ로) 의 원형 분산
    ths = []
    for Ow, Cw, ww in per:
        if ww.sum() > 0:
            ths.append(_procrustes(Ow, Cw, ww)[0])
    z = np.exp(1j * (np.array(ths) - al.theta)).mean() if ths else 0
    R = float(min(abs(z), 0.995))
    kappa = R * (2 - R ** 2) / (1 - R ** 2) if R > 0 else 1e-3
    al.sigma_yaw = float(np.clip(1 / np.sqrt(max(kappa, 1e-3)), np.radians(4), np.pi))
    al.theta = float(al.theta + np.angle(z)) if ths else al.theta
    al.source = f"em(logZ={logz:.1f})"
    return al


# 자음 키 블록의 테두리(바깥 둘레)와 네 모서리. 배열은 모든 노트북 공통이므로 이 키들이 키보드 틀을 정한다.
#   q w e r t      ㅂㅈㄷㄱㅅ   (윗줄 = 테두리)
#   a s d f g      ㅁㄴㅇㄹㅎ   (a=ㅁ 왼끝, g=ㅎ 오른끝만 테두리; s d f 는 안쪽)
#   z x c v        ㅋㅌㅊㅍ     (아랫줄 = 테두리)
CORNER_KEYS = tuple("qtzv")                    # ㅂ(왼위) ㅅ(오위) ㅋ(왼아래) ㅍ(오아래) — 가장 멀어 회전·배율을 가장 잘 잡음
BORDER_KEYS = tuple("qwertagzxcv")             # 바깥 둘레 11키


def fit_from_border(cal_tracks, which: str = "corners", flips=(1.0, -1.0), sigma_yaw=np.radians(10)) -> Alignment:
    """테두리 보정: 정답을 아는 테두리(또는 모서리) 자음 타격으로 θ·flip·s 를 바로 구한다(fit_from_taps 특수화).
    which: 'corners'(ㅂㅅㅋㅍ 4키, 기본) | 'border'(바깥 둘레 11키) | 'all'(14키).
    cal_tracks: track.truth 가 있는 F→키 타격 목록(개별 키 단계 또는 전용 보정 입력)."""
    keys = {"corners": CORNER_KEYS, "border": BORDER_KEYS}.get(which)
    use = [t for t in cal_tracks if t.truth] if keys is None else \
          [t for t in cal_tracks if t.truth and all(c in keys for c in t.truth)]
    return fit_from_taps(use, sigma_yaw=sigma_yaw, flips=flips)


def fit_alignment_border(cont_tracks, cal_tracks, scorer=None, lm=None, prior=None, gamma: float = 0.5,
                         which: str = "corners", flips=(1.0, -1.0)) -> Alignment:
    """결합 보정(권장): 테두리 자음으로 손잡이(flip)·배율(s)을 안정적으로 잡고, 회전각 θ 는 실제 연속 타이핑으로
    EM이 미세조정한다. 테두리 단독의 '보정 자세 ≠ 타이핑 자세' 문제를 피하면서 약한 세션을 끌어올린다(S02·S03 실측 향상).
    cal_tracks: 테두리 자음 보정 타격(정답 라벨), cont_tracks: 그 세션의 연속 타이핑 타격."""
    b = fit_from_border(cal_tracks, which, flips=flips)
    return fit_alignment(cont_tracks, scorer, lm=lm, gamma=gamma, prior=prior, flips=(b.flip,), scale=b.scale)


def fit_from_taps(tracks, sigma_yaw: float = np.radians(10), flips=(1.0, -1.0)) -> Alignment:
    """탭 캘리브레이션: 정답 키를 아는 몇 번의 F→키 타격(track.truth)으로 θ, flip, s 를 바로 구한다."""
    from .keymap3d import Keyboard3D
    kb = Keyboard3D()
    O, C = [], []
    for tr in tracks:
        if tr.truth is None or len(tr.truth) != tr.n:
            continue
        for k, ch in enumerate(tr.truth):
            if kb.d[KI[ch]] > 1e-6:                     # F 자신은 방향 정보 없음
                O.append(tr.P[k, :2])
                C.append(kb.C2[KI[ch]])
    O, C = np.array(O), np.array(C)
    best = None
    for flip in flips:
        Of = O * [1.0, flip]
        th, s = _procrustes(Of, C, np.ones(len(O)))
        al = Alignment(th, flip, s, sigma_yaw, f"taps(n={len(O)})")
        res = ((al.apply(np.c_[O, np.zeros(len(O))])[:, :2] - C) ** 2).sum()
        if best is None or res < best[0]:
            best = (res, al)
    return best[1]
