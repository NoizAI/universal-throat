#!/usr/bin/env python3
"""First-principles phoneme-conditioned LPC-envelope & formant `phoneShift` inversion for CHIMERA.

Upgraded v2:
  - Uses offline `facebook/wav2vec2-lv-60-espeak-cv-ft` (language-agnostic 50 Hz IPA CTC) to locate
    8 fine vowel & voiced sonorant families across arbitrary real audio and CHIMERA probes.
  - Extracts **24-bin tilt-removed 24 kHz LPC-22 spectral envelopes (260–4200 Hz)** per IPA family
    (immune to >200 Hz soprano harmonic aliasing where Burg fails, and robust to microphone EQ tilt!)
    combined with Praat Burg `(log F1, log F2, log F3)` where F0 < 210 Hz.
  - Solves a damped pure-physical Jacobian Newton step directly onto CHIMERA's lowercase
    `phoneShift` articulators (`tbX`, `tbY`, `jaw`, `lipProt`, `root` — matching
    `crates/chimera/src/anatomy/human.rs::ArticKey::NAMES`).
  - Also provides 16D structured lowercase `phoneShift` decoding (`8 families × [tbX, tbY]`)
    for fast real-engine ridge-gradient refinement.

100% pure-physical calibration (zero real human audio in calibration or training).
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon

CALIB_PATH = Path(__file__).resolve().parent / "vowel_jacobian_cal_v2.json"
CALIB_V3_PATH = Path(__file__).resolve().parent / "vowel_jacobian_cal_v3.json"
ESPEAK_MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"

# 8 fine vowel & voiced sonorant families:
# (family_name, espeak_ipa_tokens, chimera_ipa_targets, artic_keys)
PHONE_FAMILIES: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "high_front_tense",
        ("i", "iː", "e", "eɪ", "eː"),
        ("i", "e"),
        ("tbX", "tbY", "jaw", "root"),
    ),
    (
        "high_front_lax",
        ("ɪ", "ᵻ", "ɨ"),
        ("ɪ",),
        ("tbX", "tbY", "jaw", "root"),
    ),
    (
        "low_front",
        ("ɛ", "ɛː", "æ", "æː", "a", "aɪ"),
        ("ɛ", "æ", "a"),
        ("tbX", "tbY", "jaw", "root"),
    ),
    (
        "low_back",
        ("ɑ", "ɑː", "ɔ", "ɔː", "ɒ", "aʊ"),
        ("ɑ", "ɔ", "ɒ"),
        ("tbX", "tbY", "jaw", "lipProt", "root"),
    ),
    (
        "mid_central",
        ("ʌ", "ə", "ɐ", "ɵ", "ɜ"),
        ("ʌ", "ə", "ɐ"),
        ("tbX", "tbY", "jaw", "root"),
    ),
    (
        "high_back",
        ("u", "uː", "ʊ", "o", "oʊ", "oː", "ʉ", "ʉː"),
        ("u", "ʊ", "o"),
        ("tbX", "tbY", "lipProt", "root"),
    ),
    (
        "rhotic",
        ("ɝ", "ɜː", "ɚ", "ɹ"),
        ("ɝ", "ɚ", "ɹ"),
        ("tbX", "tbY", "lipProt", "root"),
    ),
    (
        "lateral_nasal",
        ("l", "əl", "ɫ", "m", "n", "ŋ", "w", "j"),
        ("l", "ɫ", "m", "n", "ŋ", "w", "j"),
        ("tbX", "tbY", "root"),
    ),
)

# 24 log-spaced envelope probe frequencies covering 260..4200 Hz (0–4.5 kHz Microscope band!)
N_ENV_BINS = 24
ENV_HZ = np.geomspace(260.0, 4200.0, N_ENV_BINS).astype(np.float64)
ENV_LOG_HZ = np.log(ENV_HZ)

# Rich synthetic calibration sentences covering all 8 families (0 real human audio!)
CAL_SENTENCES: tuple[str, ...] = (
    "Heed hid hayed head had hod hawed hoed hood who'd hud heard.",
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "Many warm yellow lemons roll along the narrow lane.",
)

# Conservative safe bounds to protect intelligibility / WER
SHIFT_BOUNDS: dict[str, tuple[float, float]] = {
    "tbX": (-0.42, 0.42),
    "tbY": (-0.38, 0.38),
    "jaw": (-0.28, 0.28),
    "lipProt": (-0.30, 0.30),
    "root": (-0.35, 0.35),
    "larynx": (-0.32, 0.32),
}

_ESPEAK_CACHE: dict[str, Any] = {}


def _get_espeak_aligner(device: str = "cuda") -> tuple[Any, Any, Any, dict[int, str], int]:
    key = f"espeak:{device}"
    if key not in _ESPEAK_CACHE:
        from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        fe = Wav2Vec2FeatureExtractor.from_pretrained(ESPEAK_MODEL_ID, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(ESPEAK_MODEL_ID, local_files_only=True)
        model = Wav2Vec2ForCTC.from_pretrained(ESPEAK_MODEL_ID, local_files_only=True).to(device).eval()
        id2tok = {v: k for k, v in tok.get_vocab().items()}
        pad_id = int(tok.pad_token_id)
        _ESPEAK_CACHE[key] = (fe, tok, model, id2tok, pad_id)
    return _ESPEAK_CACHE[key]


def _espeak_token_to_family() -> dict[str, str]:
    mp: dict[str, str] = {}
    for fam, es_toks, _, _ in PHONE_FAMILIES:
        for t in es_toks:
            mp[t] = fam
    return mp


_TOK2FAM = _espeak_token_to_family()
_LPC_FREQS_24K = np.fft.rfftfreq(512, d=1.0 / 24000.0)


def _lpc22_env_24(seg_24k: np.ndarray, hann: np.ndarray) -> np.ndarray | None:
    """Compute 24-bin log-frequency LPC-22 vocal-tract envelope (dB) on a 25 ms 24 kHz frame."""
    if len(seg_24k) != len(hann):
        return None
    rms = float(np.sqrt(np.mean(seg_24k ** 2) + 1e-12))
    if rms < 1e-4:
        return None
    seg_pe = np.empty_like(seg_24k, dtype=np.float64)
    seg_pe[0] = seg_24k[0]
    seg_pe[1:] = seg_24k[1:] - 0.95 * seg_24k[:-1]
    sp = np.fft.rfft(seg_pe * hann, n=2048)
    acf = np.fft.irfft(sp.real ** 2 + sp.imag ** 2, n=2048)[:23]
    lags = np.arange(23, dtype=np.float64)
    acf *= np.exp(-0.5 * (lags * 0.022) ** 2)
    if acf[0] <= 1e-10:
        return None
    r = acf / acf[0]
    r[0] = 1.0 + 1e-4
    a = np.zeros(23, dtype=np.float64)
    a[0] = 1.0
    err = r[0]
    for k in range(1, 23):
        acc = r[1] if k == 1 else r[k] + float(np.dot(a[1:k], r[k - 1 : 0 : -1]))
        refl = float(np.clip(-acc / max(err, 1e-7), -0.992, 0.992))
        if k > 1:
            a_prev = a[1:k].copy()
            a[1:k] = a_prev + refl * a_prev[::-1]
        a[k] = refl
        err = max(err * (1.0 - refl * refl), 1e-7)
    A_f = np.fft.rfft(a, n=512)
    env_db = -20.0 * np.log10(np.maximum(np.abs(A_f), 1e-4))
    return np.interp(ENV_HZ, _LPC_FREQS_24K, env_db)


def _detilt_env(env: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Remove mean + linear log-frequency tilt (cancels microphone EQ tilt cleanly!)."""
    m = mask if mask is not None and int(np.sum(mask)) >= 6 else np.ones(len(env), dtype=bool)
    lx = ENV_LOG_HZ[m]
    ly = env[m]
    sl, ic = np.polyfit(lx, ly, 1)
    return env - (sl * ENV_LOG_HZ + ic)


def measure_family_envelopes(
    x: np.ndarray,
    sr: int,
    *,
    device: str = "cuda",
    min_prob: float = 0.28,
    low_cut_hz: float = 260.0,
    high_cut_hz: float = 4200.0,
) -> dict[str, dict[str, Any]]:
    """Detect IPA frames via wav2vec2-espeak and compute robust 24-bin tilt-removed LPC envelopes per family."""
    x_f = np.asarray(x, dtype=np.float32)
    if x_f.ndim > 1:
        x_f = x_f.mean(axis=1)
    if len(x_f) < int(0.35 * sr):
        return {}

    x16 = x_f if sr == 16000 else librosa.resample(x_f, orig_sr=sr, target_sr=16000)
    x24 = x_f if sr == 24000 else librosa.resample(x_f, orig_sr=sr, target_sr=24000)
    if len(x16) > 24 * 16000:
        x16 = x16[: 24 * 16000]
        x24 = x24[: 24 * 24000]

    fe, _, model, id2tok, pad_id = _get_espeak_aligner(device=device)
    inp = fe(x16, sampling_rate=16000, return_tensors="pt").input_values.to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(inp).logits[0], dim=-1)
    top_p, top_i = probs.max(dim=-1)
    top_p_np = top_p.cpu().numpy()
    top_i_np = top_i.cpu().numpy()
    n_t = len(top_i_np)
    dur_s = len(x16) / 16000.0
    if n_t < 3 or dur_s < 0.2:
        return {}

    win = 600  # 25 ms @ 24 kHz
    half = win // 2
    hann = np.hanning(win)
    mask_band = (ENV_HZ >= max(260.0, low_cut_hz * 1.1)) & (ENV_HZ <= min(4200.0, high_cut_hz * 0.90))

    # Global speech energy floor to reject silence frames
    rms_all = np.sqrt(np.mean(x24 ** 2) + 1e-12)
    rms_thr = rms_all * 0.16

    fam_envs: dict[str, list[np.ndarray]] = {fam: [] for fam, _, _, _ in PHONE_FAMILIES}
    for ti in range(n_t):
        tid = int(top_i_np[ti])
        if tid == pad_id or float(top_p_np[ti]) < min_prob:
            continue
        tok_s = id2tok.get(tid, "")
        fam = _TOK2FAM.get(tok_s)
        if fam is None:
            fam = _TOK2FAM.get(tok_s.replace("ː", "").replace("̩", ""))
        if fam is None:
            continue

        t_center = (ti + 0.5) * (dur_s / n_t)
        for dt in (-0.015, 0.0, 0.015):
            c_idx = int(round((t_center + dt) * 24000.0))
            if c_idx - half < 0 or c_idx + half > len(x24):
                continue
            seg = x24[c_idx - half : c_idx + half]
            if float(np.sqrt(np.mean(seg ** 2) + 1e-12)) < rms_thr:
                continue
            env = _lpc22_env_24(seg, hann)
            if env is not None and np.all(np.isfinite(env)):
                fam_envs[fam].append(_detilt_env(env, mask_band))

    out: dict[str, dict[str, Any]] = {}
    for fam, envs in fam_envs.items():
        if len(envs) < 2:
            continue
        arr = np.stack(envs, axis=0)
        med = _detilt_env(np.median(arr, axis=0), mask_band)
        out[fam] = {
            "n": len(envs),
            "env": med.tolist(),
        }
    return out


def measure_or_load_vowel_jacobians(
    chimera_bin: Path,
    conformer_path: Path | None = DEFAULT_CONFORMER,
    *,
    force: bool = False,
    device: str = "cuda",
) -> dict[str, Any]:
    """Calibrate pure-physical ∂(lpc_env_24) / ∂(tbX, tbY, jaw, lipProt, root) per family.

    100% synthetic CHIMERA renders (zero real human audio). Cached to `vowel_jacobian_cal_v2.json`.
    """
    if CALIB_PATH.exists() and not force:
        try:
            data = json.loads(CALIB_PATH.read_text())
            if data.get("version") == 2 and "male" in data and "female" in data:
                return data
        except Exception:
            pass

    conf_p = conformer_path if (conformer_path is not None and conformer_path.exists()) else None
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=14, fs=24000, conformer_path=conf_p)
    cal: dict[str, Any] = {"version": 2, "env_hz": ENV_HZ.tolist()}
    eps = 0.18

    try:
        with tempfile.TemporaryDirectory(prefix="chimera_vjac2_") as td:
            tdp = Path(td)
            plans = [
                {"id": f"{sex}_{i}", "text": txt, "body": sex, "tail": 0.12}
                for sex in ("male", "female")
                for i, txt in enumerate(CAL_SENTENCES)
            ]
            daemon.plan(plans)

            for sex in ("male", "female"):
                variants: list[tuple[str, dict[str, Any]]] = [("base", {"base": sex})]
                for fam, _, ch_phones, akeys in PHONE_FAMILIES:
                    for ak in akeys:
                        for sign, stag in ((+eps, "p"), (-eps, "m")):
                            ps = {ph: {ak: sign} for ph in ch_phones}
                            variants.append((f"{fam}__{ak}__{stag}", {"base": sex, "phoneShift": ps}))

                rdir = tdp / sex
                rdir.mkdir(parents=True, exist_ok=True)
                jobs = []
                for vi, (_, prof) in enumerate(variants):
                    for pi in range(len(CAL_SENTENCES)):
                        jobs.append({"stem": f"v{vi:03d}_p{pi}", "plan_id": f"{sex}_{pi}", "profile": prof})
                daemon.render(rdir, jobs)

                def _load_concat(vi: int) -> np.ndarray:
                    parts = []
                    gap = np.zeros(int(0.06 * 24000), dtype=np.float32)
                    for pi in range(len(CAL_SENTENCES)):
                        w, _ = librosa.load(str(rdir / f"v{vi:03d}_p{pi}.wav"), sr=24000, mono=True)
                        parts.append(w.astype(np.float32))
                        parts.append(gap)
                    return np.concatenate(parts, axis=0)

                meas: dict[str, dict[str, Any]] = {}
                for vi, (vtag, _) in enumerate(variants):
                    meas[vtag] = measure_family_envelopes(_load_concat(vi), 24000, device=device)

                sex_cal: dict[str, Any] = {}
                for fam, _, ch_phones, akeys in PHONE_FAMILIES:
                    base_m = meas["base"].get(fam)
                    if base_m is None:
                        continue
                    J = np.zeros((N_ENV_BINS, len(akeys)), dtype=np.float64)
                    for ki, ak in enumerate(akeys):
                        mp = meas.get(f"{fam}__{ak}__p", {}).get(fam)
                        mm = meas.get(f"{fam}__{ak}__m", {}).get(fam)
                        if mp is not None and mm is not None:
                            J[:, ki] = (np.asarray(mp["env"]) - np.asarray(mm["env"])) / (2.0 * eps)
                        elif mp is not None:
                            J[:, ki] = (np.asarray(mp["env"]) - np.asarray(base_m["env"])) / eps
                    sex_cal[fam] = {
                        "phones": list(ch_phones),
                        "keys": list(akeys),
                        "base_env": np.round(base_m["env"], 3).tolist(),
                        "J_env": np.round(J, 4).tolist(),
                    }
                cal[sex] = sex_cal
    finally:
        daemon.close()

    CALIB_PATH.write_text(json.dumps(cal, indent=2))
    return cal


def compute_analytical_phone_shift(
    target_wav: np.ndarray,
    target_sr: int,
    clone_wav: np.ndarray,
    clone_sr: int,
    sex: str,
    cal: dict[str, Any],
    *,
    scale: float = 1.0,
    rel_ridge: float = 0.55,
    max_step: float = 0.16,
    low_cut_hz: float = 260.0,
    high_cut_hz: float = 4200.0,
    device: str = "cuda",
) -> tuple[dict[str, dict[str, float]] | None, dict[str, Any]]:
    """Compute scale-invariant damped physical Newton `phoneShift` aligning clone's per-family 24-bin LPC envelope to target."""
    tgt_e = measure_family_envelopes(target_wav, target_sr, device=device, low_cut_hz=low_cut_hz, high_cut_hz=high_cut_hz)
    cln_e = measure_family_envelopes(clone_wav, clone_sr, device=device, low_cut_hz=low_cut_hz, high_cut_hz=high_cut_hz)
    sex_cal = cal.get(sex, {})

    w_band = ((ENV_HZ >= max(260.0, low_cut_hz * 1.1)) & (ENV_HZ <= min(4200.0, high_cut_hz * 0.90))).astype(np.float64)
    # Emphasize F1–F3 formant region (320–3200 Hz)
    w_band *= np.where((ENV_HZ >= 320.0) & (ENV_HZ <= 3200.0), 1.35, 0.75)
    W = np.diag(w_band)

    out: dict[str, dict[str, float]] = {}
    diag: dict[str, Any] = {}
    for fam, _, ch_phones, akeys in PHONE_FAMILIES:
        te = tgt_e.get(fam)
        ce = cln_e.get(fam)
        fc = sex_cal.get(fam)
        if te is None or ce is None or fc is None:
            continue
        n_obs = int(te["n"])
        conf = min(1.0, math.sqrt(n_obs / 6.0))
        denv = np.asarray(te["env"], dtype=np.float64) - np.asarray(ce["env"], dtype=np.float64)
        denv = np.clip(denv, -10.0, 10.0)

        J = np.asarray(fc["J_env"], dtype=np.float64)  # [24, K]
        if float(np.linalg.norm(J)) < 1e-3:
            continue
        G = J.T @ W @ J
        avg_diag = max(float(np.trace(G)) / max(J.shape[1], 1), 1.0)
        lam = (rel_ridge * avg_diag) / max(conf, 0.30)
        A = G + lam * np.eye(J.shape[1], dtype=np.float64)
        b = J.T @ W @ denv
        try:
            dtheta = np.linalg.solve(A, b) * (scale * conf)
        except np.linalg.LinAlgError:
            continue

        patch: dict[str, float] = {}
        for ki, ak in enumerate(akeys):
            lo, hi = SHIFT_BOUNDS.get(ak, (-0.22, 0.22))
            v = float(np.clip(dtheta[ki], max(lo, -max_step), min(hi, max_step)))
            if abs(v) >= 0.012:
                patch[ak] = round(v, 4)

        if patch:
            for ph in ch_phones:
                out[ph] = dict(patch)
            diag[fam] = {
                "n_tgt": n_obs,
                "env_mae_db": round(float(np.mean(np.abs(denv[w_band > 0]))), 2) if np.any(w_band > 0) else 0.0,
                "patch": patch,
            }

    return (out or None), diag


def scale_phone_shift(
    ps: dict[str, dict[str, float]] | None,
    alpha: float,
) -> dict[str, dict[str, float]] | None:
    if not ps or abs(alpha) < 1e-4:
        return None
    out: dict[str, dict[str, float]] = {}
    for ph, kvs in ps.items():
        p2: dict[str, float] = {}
        for k, v in kvs.items():
            lo, hi = SHIFT_BOUNDS.get(k, (-0.35, 0.35))
            sv = float(np.clip(float(v) * alpha, lo, hi))
            if abs(sv) >= 0.010:
                p2[k] = round(sv, 4)
        if p2:
            out[ph] = p2
    return out or None


def merge_phone_shifts(
    base_ps: dict[str, dict[str, float]] | None,
    delta_ps: dict[str, dict[str, float]] | None,
) -> dict[str, dict[str, float]] | None:
    if not base_ps and not delta_ps:
        return None
    out: dict[str, dict[str, float]] = {}
    all_phones = set((base_ps or {}).keys()) | set((delta_ps or {}).keys())
    for ph in sorted(all_phones):
        a = (base_ps or {}).get(ph, {})
        b = (delta_ps or {}).get(ph, {})
        merged: dict[str, float] = {}
        for k in set(a.keys()) | set(b.keys()):
            lo, hi = SHIFT_BOUNDS.get(k, (-0.35, 0.35))
            sv = float(np.clip(float(a.get(k, 0.0)) + float(b.get(k, 0.0)), lo, hi))
            if abs(sv) >= 0.010:
                merged[k] = round(sv, 4)
        if merged:
            out[ph] = merged
    return out or None


def decode_16d_phone_shift(w16: np.ndarray, max_shift: float = 0.28) -> dict[str, dict[str, float]] | None:
    """Decode a 16D vector (8 vowel/sonorant families × [tbX, tbY]) into lowercase CHIMERA `phoneShift`."""
    w = np.clip(np.asarray(w16, dtype=np.float64), -max_shift, max_shift)
    if float(np.max(np.abs(w))) < 0.012:
        return None
    out: dict[str, dict[str, float]] = {}
    for fi, (_, _, ch_phones, _) in enumerate(PHONE_FAMILIES):
        dx = round(float(w[2 * fi]), 4)
        dy = round(float(w[2 * fi + 1]), 4)
        patch: dict[str, float] = {}
        if abs(dx) >= 0.012:
            patch["tbX"] = dx
        if abs(dy) >= 0.012:
            patch["tbY"] = dy
        if patch:
            for ph in ch_phones:
                out[ph] = dict(patch)
    return out or None


# Backward-compatible alias
decode_14d_phone_shift = decode_16d_phone_shift


# ==============================================================================
# V3 Fine 14-Family Articulatory + Sibilant PhoneShift (180..7400 Hz, 30 bins)
# ==============================================================================
FINE_PHONE_FAMILIES: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool], ...] = (
    # (family_name, espeak_tokens, chimera_ipa_targets, artic_keys, is_sibilant)
    ("tense_i", ("i", "iː"), ("i",), ("tbX", "tbY", "jaw", "root"), False),
    ("front_e", ("e", "eɪ", "eː"), ("e",), ("tbX", "tbY", "jaw", "root"), False),
    ("lax_ih", ("ɪ", "ᵻ", "ɨ"), ("ɪ",), ("tbX", "tbY", "jaw", "root"), False),
    ("front_eh", ("ɛ", "ɛː"), ("ɛ",), ("tbX", "tbY", "jaw", "root"), False),
    ("low_ae", ("æ", "æː", "a", "aɪ"), ("æ", "a"), ("tbX", "tbY", "jaw", "root"), False),
    ("low_aa", ("ɑ", "ɑː", "ɔ", "ɔː", "ɒ", "aʊ"), ("ɑ", "ɔ", "ɒ"), ("tbX", "tbY", "jaw", "lipProt", "root"), False),
    ("round_oo", ("o", "oʊ", "oː"), ("o",), ("tbX", "tbY", "lipProt", "lipAp", "root"), False),
    ("high_uu", ("u", "uː", "ʊ", "ʉ", "ʉː"), ("u", "ʊ"), ("tbX", "tbY", "lipProt", "lipAp", "root"), False),
    ("central_ah", ("ʌ", "ə", "ɐ", "ɵ", "ɜ"), ("ʌ", "ə", "ɐ"), ("tbX", "tbY", "jaw", "root"), False),
    ("rhotic", ("ɝ", "ɜː", "ɚ", "ɹ"), ("ɝ", "ɚ", "ɹ"), ("tbX", "tbY", "ttCurl", "lipProt", "root"), False),
    ("lateral", ("l", "əl", "ɫ"), ("l", "ɫ"), ("ttX", "ttY", "lateral"), False),
    ("nasal_glide", ("m", "n", "ŋ", "w", "j"), ("m", "n", "ŋ", "w", "j"), ("lipAp", "ttX", "ttY", "tbX", "tbY"), False),
    ("sibilant_s", ("s", "z"), ("s", "z"), ("ttX", "ttY", "jaw"), True),
    ("sibilant_sh", ("ʃ", "ʒ", "tʃ", "dʒ"), ("ʃ", "ʒ", "tʃ", "dʒ"), ("ttX", "ttY", "lipProt", "lipWidth"), True),
)

FINE_SHIFT_BOUNDS: dict[str, tuple[float, float]] = {
    **SHIFT_BOUNDS,
    "ttX": (-0.32, 0.32),
    "ttY": (-0.28, 0.28),
    "ttCurl": (-0.32, 0.32),
    "lipAp": (-0.22, 0.22),
    "lipWidth": (-0.24, 0.24),
    "lateral": (-0.24, 0.24),
}

N_FINE_ENV_BINS = 30
FINE_ENV_HZ = np.geomspace(220.0, 7400.0, N_FINE_ENV_BINS).astype(np.float64)
FINE_ENV_LOG_HZ = np.log(FINE_ENV_HZ)

CAL_V3_SENTENCES: tuple[str, ...] = (
    *CAL_SENTENCES,
    "She sells shiny seashells by the bright seashore.",
    "Zip the beige jersey shirt gently over five huge shoes.",
    "Joyful boys saw brown owls float around cool yellow moons.",
)

_FINE_TOK2FAM: dict[str, str] = {}
for _fn, _ftoks, _, _, _ in FINE_PHONE_FAMILIES:
    for _tk in _ftoks:
        _FINE_TOK2FAM[_tk] = _fn
_FINE_IS_SIB: dict[str, bool] = {_fn: _sib for _fn, _, _, _, _sib in FINE_PHONE_FAMILIES}


def _detilt_fine(env: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    m = mask if mask is not None and int(np.sum(mask)) >= 6 else np.ones(len(env), dtype=bool)
    lx = FINE_ENV_LOG_HZ[m]
    ly = env[m]
    sl, ic = np.polyfit(lx, ly, 1)
    return env - (sl * FINE_ENV_LOG_HZ + ic)


def _lpc22_fine_env(seg_24k: np.ndarray, hann: np.ndarray) -> np.ndarray | None:
    if len(seg_24k) != len(hann):
        return None
    rms = float(np.sqrt(np.mean(seg_24k ** 2) + 1e-12))
    if rms < 1e-4:
        return None
    seg_pe = np.empty_like(seg_24k, dtype=np.float64)
    seg_pe[0] = seg_24k[0]
    seg_pe[1:] = seg_24k[1:] - 0.95 * seg_24k[:-1]
    sp = np.fft.rfft(seg_pe * hann, n=2048)
    acf = np.fft.irfft(sp.real ** 2 + sp.imag ** 2, n=2048)[:23]
    lags = np.arange(23, dtype=np.float64)
    acf *= np.exp(-0.5 * (lags * 0.022) ** 2)
    if acf[0] <= 1e-10:
        return None
    r = acf / acf[0]
    r[0] = 1.0 + 1e-4
    a = np.zeros(23, dtype=np.float64)
    a[0] = 1.0
    err = r[0]
    for k in range(1, 23):
        acc = r[1] if k == 1 else r[k] + float(np.dot(a[1:k], r[k - 1 : 0 : -1]))
        refl = float(np.clip(-acc / max(err, 1e-7), -0.992, 0.992))
        if k > 1:
            a_prev = a[1:k].copy()
            a[1:k] = a_prev + refl * a_prev[::-1]
        a[k] = refl
        err = max(err * (1.0 - refl * refl), 1e-7)
    A_f = np.fft.rfft(a, n=512)
    env_db = -20.0 * np.log10(np.maximum(np.abs(A_f), 1e-4))
    return np.interp(FINE_ENV_HZ, _LPC_FREQS_24K, env_db)


def measure_fine_family_envelopes(
    x: np.ndarray,
    sr: int,
    *,
    device: str = "cuda",
    min_prob: float = 0.25,
    low_cut_hz: float = 220.0,
    high_cut_hz: float = 7400.0,
) -> dict[str, dict[str, Any]]:
    """Measure 14 fine vocalic + sibilant 30-bin spectral envelopes (220..7400 Hz) via wav2vec2-espeak."""
    x_f = np.asarray(x, dtype=np.float32)
    if x_f.ndim > 1:
        x_f = x_f.mean(axis=1)
    if len(x_f) < int(0.35 * sr):
        return {}
    x16 = x_f if sr == 16000 else librosa.resample(x_f, orig_sr=sr, target_sr=16000)
    x24 = x_f if sr == 24000 else librosa.resample(x_f, orig_sr=sr, target_sr=24000)
    if len(x16) > 24 * 16000:
        x16 = x16[: 24 * 16000]
        x24 = x24[: 24 * 24000]

    fe, _, model, id2tok, pad_id = _get_espeak_aligner(device=device)
    inp = fe(x16, sampling_rate=16000, return_tensors="pt").input_values.to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(inp).logits[0], dim=-1)
    top_p, top_i = probs.max(dim=-1)
    top_p_np = top_p.cpu().numpy()
    top_i_np = top_i.cpu().numpy()
    n_t = len(top_i_np)
    dur_s = len(x16) / 16000.0
    if n_t < 3 or dur_s < 0.2:
        return {}

    win = 600
    half = win // 2
    hann = np.hanning(win)
    mask_vox = (FINE_ENV_HZ >= max(220.0, low_cut_hz * 1.05)) & (FINE_ENV_HZ <= min(4500.0, high_cut_hz * 0.90))
    mask_sib = (FINE_ENV_HZ >= max(1600.0, low_cut_hz * 1.1)) & (FINE_ENV_HZ <= min(7400.0, high_cut_hz * 0.92))

    rms_all = np.sqrt(np.mean(x24 ** 2) + 1e-12)
    rms_thr_vox = rms_all * 0.14
    rms_thr_sib = rms_all * 0.035

    fam_envs: dict[str, list[np.ndarray]] = {fn: [] for fn, _, _, _, _ in FINE_PHONE_FAMILIES}
    for ti in range(n_t):
        tid = int(top_i_np[ti])
        if tid == pad_id or float(top_p_np[ti]) < min_prob:
            continue
        tok_s = id2tok.get(tid, "")
        fam = _FINE_TOK2FAM.get(tok_s) or _FINE_TOK2FAM.get(tok_s.replace("ː", "").replace("̩", ""))
        if fam is None:
            continue
        is_sib = _FINE_IS_SIB[fam]
        thr = rms_thr_sib if is_sib else rms_thr_vox
        msk = mask_sib if is_sib else mask_vox
        t_center = (ti + 0.5) * (dur_s / n_t)
        for dt in (-0.014, 0.0, 0.014):
            c_idx = int(round((t_center + dt) * 24000.0))
            if c_idx - half < 0 or c_idx + half > len(x24):
                continue
            seg = x24[c_idx - half : c_idx + half]
            if float(np.sqrt(np.mean(seg ** 2) + 1e-12)) < thr:
                continue
            env = _lpc22_fine_env(seg, hann)
            if env is not None and np.all(np.isfinite(env)):
                fam_envs[fam].append(_detilt_fine(env, msk))

    out: dict[str, dict[str, Any]] = {}
    for fam, envs in fam_envs.items():
        if len(envs) < 2:
            continue
        msk = mask_sib if _FINE_IS_SIB[fam] else mask_vox
        med = _detilt_fine(np.median(np.stack(envs, axis=0), axis=0), msk)
        out[fam] = {"n": len(envs), "env": med.tolist()}
    return out


def measure_or_load_fine_jacobians(
    chimera_bin: Path,
    conformer_path: Path | None = DEFAULT_CONFORMER,
    *,
    force: bool = False,
    device: str = "cuda",
) -> dict[str, Any]:
    """Calibrate pure-physical 14-family x (30-bin 220..7400 Hz) articulation Jacobians (0 real audio)."""
    if CALIB_V3_PATH.exists() and not force:
        try:
            data = json.loads(CALIB_V3_PATH.read_text())
            if data.get("version") == 3 and "male" in data and "female" in data:
                return data
        except Exception:
            pass

    conf_p = conformer_path if (conformer_path is not None and conformer_path.exists()) else None
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=14, fs=24000, conformer_path=conf_p)
    cal: dict[str, Any] = {"version": 3, "env_hz": FINE_ENV_HZ.tolist()}
    eps = 0.16

    try:
        with tempfile.TemporaryDirectory(prefix="chimera_vjac3_") as td:
            tdp = Path(td)
            plans = [
                {"id": f"{sex}_{i}", "text": txt, "body": sex, "tail": 0.12}
                for sex in ("male", "female")
                for i, txt in enumerate(CAL_V3_SENTENCES)
            ]
            daemon.plan(plans)

            for sex in ("male", "female"):
                variants: list[tuple[str, dict[str, Any]]] = [("base", {"base": sex})]
                for fam, _, ch_phones, akeys, _ in FINE_PHONE_FAMILIES:
                    for ak in akeys:
                        for sign, stag in ((+eps, "p"), (-eps, "m")):
                            ps = {ph: {ak: sign} for ph in ch_phones}
                            variants.append((f"{fam}__{ak}__{stag}", {"base": sex, "phoneShift": ps}))

                rdir = tdp / sex
                rdir.mkdir(parents=True, exist_ok=True)
                jobs = []
                for vi, (_, prof) in enumerate(variants):
                    for pi in range(len(CAL_V3_SENTENCES)):
                        jobs.append({"stem": f"v{vi:03d}_p{pi}", "plan_id": f"{sex}_{pi}", "profile": prof})
                daemon.render(rdir, jobs)

                def _load_c(vi: int) -> np.ndarray:
                    parts = []
                    gap = np.zeros(int(0.06 * 24000), dtype=np.float32)
                    for pi in range(len(CAL_V3_SENTENCES)):
                        w, _ = librosa.load(str(rdir / f"v{vi:03d}_p{pi}.wav"), sr=24000, mono=True)
                        parts.append(w.astype(np.float32))
                        parts.append(gap)
                    return np.concatenate(parts, axis=0)

                meas = {vtag: measure_fine_family_envelopes(_load_c(vi), 24000, device=device) for vi, (vtag, _) in enumerate(variants)}
                sex_cal: dict[str, Any] = {}
                for fam, _, ch_phones, akeys, is_sib in FINE_PHONE_FAMILIES:
                    base_m = meas["base"].get(fam)
                    if base_m is None:
                        continue
                    J = np.zeros((N_FINE_ENV_BINS, len(akeys)), dtype=np.float64)
                    for ki, ak in enumerate(akeys):
                        mp = meas.get(f"{fam}__{ak}__p", {}).get(fam)
                        mm = meas.get(f"{fam}__{ak}__m", {}).get(fam)
                        if mp is not None and mm is not None:
                            J[:, ki] = (np.asarray(mp["env"]) - np.asarray(mm["env"])) / (2.0 * eps)
                        elif mp is not None:
                            J[:, ki] = (np.asarray(mp["env"]) - np.asarray(base_m["env"])) / eps
                    sex_cal[fam] = {
                        "phones": list(ch_phones),
                        "keys": list(akeys),
                        "is_sibilant": bool(is_sib),
                        "J_env": np.round(J, 4).tolist(),
                    }
                cal[sex] = sex_cal
    finally:
        daemon.close()

    CALIB_V3_PATH.write_text(json.dumps(cal, indent=2))
    return cal


def compute_fine_analytical_phone_shift(
    target_wav: np.ndarray,
    target_sr: int,
    clone_wav: np.ndarray,
    clone_sr: int,
    sex: str,
    cal: dict[str, Any],
    *,
    scale: float = 1.0,
    rel_ridge: float = 0.50,
    max_step: float = 0.22,
    low_cut_hz: float = 220.0,
    high_cut_hz: float = 7400.0,
    device: str = "cuda",
) -> tuple[dict[str, dict[str, float]] | None, dict[str, Any]]:
    """Solve fine 14-family analytical phoneme Jacobian Newton step (vowels + nasals + rhotics + sibilants)."""
    tgt_e = measure_fine_family_envelopes(target_wav, target_sr, device=device, low_cut_hz=low_cut_hz, high_cut_hz=high_cut_hz)
    cln_e = measure_fine_family_envelopes(clone_wav, clone_sr, device=device, low_cut_hz=low_cut_hz, high_cut_hz=high_cut_hz)
    sex_cal = cal.get(sex, {})

    w_vox = ((FINE_ENV_HZ >= max(220.0, low_cut_hz * 1.05)) & (FINE_ENV_HZ <= min(4500.0, high_cut_hz * 0.90))).astype(np.float64)
    w_vox *= np.where((FINE_ENV_HZ >= 300.0) & (FINE_ENV_HZ <= 3200.0), 1.35, 0.75)
    w_sib = ((FINE_ENV_HZ >= max(1800.0, low_cut_hz * 1.1)) & (FINE_ENV_HZ <= min(7400.0, high_cut_hz * 0.92))).astype(np.float64)

    out: dict[str, dict[str, float]] = {}
    diag: dict[str, Any] = {}
    for fam, _, ch_phones, akeys, is_sib in FINE_PHONE_FAMILIES:
        te = tgt_e.get(fam)
        ce = cln_e.get(fam)
        fc = sex_cal.get(fam)
        if te is None or ce is None or fc is None:
            continue
        w_band = w_sib if is_sib else w_vox
        if float(np.sum(w_band)) < 5.0:
            continue
        W = np.diag(w_band)
        n_obs = int(te["n"])
        conf = min(1.0, math.sqrt(n_obs / 6.0))
        denv = np.clip(np.asarray(te["env"], dtype=np.float64) - np.asarray(ce["env"], dtype=np.float64), -10.0, 10.0)
        J = np.asarray(fc["J_env"], dtype=np.float64)
        if float(np.linalg.norm(J)) < 1e-3:
            continue
        G = J.T @ W @ J
        avg_diag = max(float(np.trace(G)) / max(J.shape[1], 1), 1.0)
        lam = (rel_ridge * avg_diag) / max(conf, 0.30)
        try:
            dtheta = np.linalg.solve(G + lam * np.eye(J.shape[1], dtype=np.float64), J.T @ W @ denv) * (scale * conf)
        except np.linalg.LinAlgError:
            continue

        patch: dict[str, float] = {}
        for ki, ak in enumerate(akeys):
            lo, hi = FINE_SHIFT_BOUNDS.get(ak, (-0.22, 0.22))
            step_lim = 0.09 if fam == "sibilant_s" else (min(0.13, max_step) if is_sib else max_step)
            v = float(np.clip(dtheta[ki], max(lo, -step_lim), min(hi, step_lim)))
            if abs(v) >= 0.012:
                patch[ak] = round(v, 4)
        if patch:
            for ph in ch_phones:
                out[ph] = dict(patch)
            diag[fam] = {"n_tgt": n_obs, "patch": patch}

    return (out or None), diag


def fine_merge_phone_shifts(
    base_ps: dict[str, dict[str, float]] | None,
    delta_ps: dict[str, dict[str, float]] | None,
) -> dict[str, dict[str, float]] | None:
    if not base_ps and not delta_ps:
        return None
    out: dict[str, dict[str, float]] = {}
    for ph in sorted(set((base_ps or {}).keys()) | set((delta_ps or {}).keys())):
        a = (base_ps or {}).get(ph, {})
        b = (delta_ps or {}).get(ph, {})
        merged: dict[str, float] = {}
        for k in set(a.keys()) | set(b.keys()):
            lo, hi = FINE_SHIFT_BOUNDS.get(k, (-0.30, 0.30))
            sv = float(np.clip(float(a.get(k, 0.0)) + float(b.get(k, 0.0)), lo, hi))
            if abs(sv) >= 0.010:
                merged[k] = round(sv, 4)
        if merged:
            out[ph] = merged
    return out or None


def perturb_fine_phone_shift_basis(
    base_ps: dict[str, dict[str, float]] | None,
    fam_deltas: np.ndarray,
    fam_dirs: list[tuple[tuple[str, ...], dict[str, float]]],
) -> dict[str, dict[str, float]] | None:
    """Apply `len(fam_dirs)` per-family scalar coordinates onto `base_ps` cleanly within `FINE_SHIFT_BOUNDS`."""
    delta: dict[str, dict[str, float]] = {}
    for fi, (phs, dirs) in enumerate(fam_dirs):
        s = float(fam_deltas[fi])
        if abs(s) < 1e-4:
            continue
        for ph in phs:
            p = delta.setdefault(ph, {})
            for ak, dv in dirs.items():
                p[ak] = p.get(ak, 0.0) + s * float(dv)
    return fine_merge_phone_shifts(base_ps, delta)
