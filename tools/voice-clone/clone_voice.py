#!/usr/bin/env python3
"""CHIMERA Physical Voice Cloner v5 (Analytical Vowel-Affine + Schroeder-Fant Cosine Tract + Exact Free-Text Polish).

Given 1..N reference recordings (5-20 s total) of any real speaker, optimizes a 100% pure-physical
CHIMERA `VoiceProfile` (vocal tract length/area/8-mode Schroeder-Fant cosine basis, 2x2 vowel-space
articulatory affine warp, Flanagan lip baffle & thermal boundary acoustics, Birkholz-Titze zipper
glottis with sub-2kHz flow-modulated open aspiration, and speaker prosody) using multi-core Rust
`chimera render daemon` (96 kHz FDTD + CHCF0002 Conformer) + GPU Modern TTS losses (`WavLM-SV`
per-clip + speaker centroid, paired voiced formant-envelope/centroids, `DTW Log-Mel`, `MR-STFT`,
`WavLM L1-3`, GPU `HNR`/`H1-H2`, and `UTMOS22` guardrails).
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from cmaes import CMAES
from param_space import (
    BLOCK1_TRACT_KEYS,
    BLOCK2_SOURCE_HI_KEYS,
    BLOCK3_POLISH_KEYS,
    CLEAN_GLOTTAL_KEYS,
    LASER_ALL_KEYS,
    LASER_STAGE1_KEYS,
    MUFFLE_RISK_KEYS,
    PROSODY_KEYS,
    TRACT_KEYS,
    V5_AFFINE_KEYS,
    V5_COSINE_KEYS,
    WALL_DAMP_KEYS,
    all_specs,
    blend_profile,
    default_u,
    profile_to_u,
    u_to_z,
    v9_f0_body_mix,
    z_to_profile,
)
from predict_profile import (
    V9_COS_BASE,
    V9_COS_DIFF,
    V9_COS_SLOPE,
    V9_FLOOR_GUARDS,
    V9_FROZEN_KEYS,
    V9_GUARD_CAPS,
    V9_LEN_DEADZONE,
    V9_LEN_IN_W,
    V9_LEN_OUT_W,
    V9_RATIO_PEN_W,
    v9_prior_weight,
)
from tts_losses import (
    ModernTTSLossEngine,
    PersistentUTMOS,
    TargetCache,
    _dtw_align_indices,
    _effective_cpus,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

DEFAULT_F0_REALIZED_RATIO_MALE = 0.966
DEFAULT_F0_REALIZED_RATIO_FEMALE = 0.958
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFORMER = REPO_ROOT / "web/public/data/prosody-en.chcf.gz"
VOWEL_TARGETS_PATH = REPO_ROOT / "crates/chimera/src/phonetics/vowelTargets.generated.json"


def _base_ipa(ipa: str) -> str:
    return "".join(c for c in ipa if c not in "\u0318\u0319\u031d\u031e\u031f\u0320")


def auto_transcribe(wav_paths: list[Path]) -> list[str]:
    """Auto-transcribe reference clips using cached faster-whisper medium.en when text is omitted."""
    asr_py = Path.home() / ".cache/chimera-asr/.venv/bin/python"
    py_exe = str(asr_py) if asr_py.exists() else "python3"
    code = (
        "import json, sys, wave, numpy as np\n"
        "from faster_whisper import WhisperModel\n"
        "def load16k(path):\n"
        "    with wave.open(path) as w:\n"
        "        ch, rate = w.getnchannels(), w.getframerate()\n"
        "        x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float64) / 32768.0\n"
        "    x = x.reshape(-1, ch).mean(axis=1)\n"
        "    if rate == 16000: return x.astype(np.float32)\n"
        "    n = int(round(len(x) * 16000 / rate))\n"
        "    return (np.fft.irfft(np.fft.rfft(x)[: n // 2 + 1], n) * (n / len(x))).astype(np.float32)\n"
        "m = WhisperModel('medium.en', device='cuda', compute_type='float16', local_files_only=True)\n"
        "out = []\n"
        "for p in sys.argv[1:]:\n"
        "    segs, _ = m.transcribe(load16k(p), language='en', beam_size=5, vad_filter=False)\n"
        "    out.append(' '.join(s.text.strip() for s in segs).strip() or 'Hello.')\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run([py_exe, "-c", code] + [str(p) for p in wav_paths], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Whisper auto_transcribe failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def render_batch(
    chimera_bin: Path,
    jobs: list[dict[str, Any]],
    out_dir: Path,
    num_jobs: int = 32,
    *,
    phones: bool = False,
    conformer_path: Path | None = None,
) -> None:
    jobs_file = out_dir / "_jobs.json"
    jobs_file.write_text(json.dumps(jobs))
    cmd = [
        str(chimera_bin),
        "render",
        "texts",
        str(jobs_file),
        str(out_dir),
        "--jobs",
        str(num_jobs),
    ]
    if phones:
        cmd.append("--phones")
    if conformer_path is not None and conformer_path.exists():
        cmd.extend(["--conformer", str(conformer_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"chimera render texts failed:\n{proc.stderr}\n{proc.stdout}")


class PersistentRenderDaemon:
    """Persistent `chimera render daemon` keeping CMUdict G2P, Conformer & Plans warm across gens."""

    def __init__(
        self,
        chimera_bin: Path,
        num_jobs: int = 48,
        fs: int = 48000,
        conformer_path: Path | None = None,
    ) -> None:
        self.fs = int(fs)
        self.conformer_path = conformer_path if (conformer_path is not None and conformer_path.exists()) else None
        cmd = [str(chimera_bin), "render", "daemon", "--jobs", str(num_jobs), "--fs", str(self.fs)]
        if self.conformer_path is not None:
            cmd.extend(["--conformer", str(self.conformer_path)])
        self.proc: subprocess.Popen[str] | None = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        atexit.register(self.close)
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            self.close()
            raise RuntimeError(f"chimera render daemon failed to start:\n{err}")
        resp = json.loads(ready_line)
        if not resp.get("ready"):
            raise RuntimeError(f"unexpected daemon banner: {resp}")

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("chimera render daemon is not running")
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"chimera render daemon exited unexpectedly:\n{err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"chimera render daemon error: {resp.get('error')}")
        return resp

    def plan(self, plans: list[dict[str, Any]]) -> None:
        self._call({"cmd": "plan", "plans": plans})

    def render(self, out_dir: Path, jobs: list[dict[str, Any]]) -> None:
        self._call({"cmd": "render", "out_dir": str(out_dir), "jobs": jobs})

    def clear(self) -> None:
        self._call({"cmd": "clear"})

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin and self.proc.poll() is None:
                    self.proc.stdin.write('{"cmd":"quit"}\n')
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
            self.proc = None


def _canon_vowel_key(ipa: str) -> str:
    """Canonical CHIMERA vowel table key preserving English ɑ̘/u̟ while collapsing diphthongs & ɚ->ɝ."""
    if ipa in ("ɑ\u0318", "u\u031f"):
        return ipa
    b = _base_ipa(ipa)
    return "ɝ" if b == "ɚ" else b


def calibrate_speaker_vowels(
    prof: dict[str, Any],
    cal_targets: list[TargetCache],
    chimera_bin: Path,
    loss_engine: ModernTTSLossEngine,
    sex: str,
    tmp_dir: Path,
    *,
    num_jobs: int = 16,
    conformer_path: Path | None = None,
    reg_weight: float = 0.0035,
    verbose: bool = True,
) -> dict[str, dict[str, float]]:
    """Extract DTW-paired per-vowel formant ratios (real / synth) on `cal_targets` and solve
    exact articulatory `phoneShift` deltas in <1s via `chimera calibrate speaker --relative`."""
    import parselmouth
    from tts_losses import SR_SPEC, extract_praat_profile, load_mono, trim_active

    cal_dir = tmp_dir / "_vowel_cal"
    cal_dir.mkdir(parents=True, exist_ok=True)
    prof_clean = {k: v for k, v in prof.items() if k != "phoneShift"}
    body_use = prof.get("base", sex)
    jobs = [{"stem": f"vc_{i:02d}", "text": t.text, "body": body_use, "profile": prof_clean} for i, t in enumerate(cal_targets)]
    render_batch(
        chimera_bin,
        jobs,
        cal_dir,
        num_jobs=min(num_jobs, len(jobs)),
        phones=True,
        conformer_path=conformer_path,
    )

    v_tab = json.loads(VOWEL_TARGETS_PATH.read_text())[sex]
    fmax = 5500.0 if sex == "female" else 5000.0
    hop_s = 256.0 / float(SR_SPEC)
    wavs = [cal_dir / f"vc_{i:02d}.wav" for i in range(len(cal_targets))]
    trimmed_s, _, _, _, _ = loss_engine._prep_batch_gpu(wavs)
    spec_s = loss_engine.spectral_features_24k_batch(trimmed_s, n_scales=2)

    ratios_by_v: dict[str, list[tuple[float, float, float]]] = {}
    for i, t in enumerate(cal_targets):
        ph_path = cal_dir / f"vc_{i:02d}.json"
        if not ph_path.exists():
            continue
        segs = json.loads(ph_path.read_text())
        ms = spec_s[i][1]
        mt = t.mel_db
        if len(ms) < 5 or len(mt) < 5:
            continue
        with torch.inference_mode():
            mt_t, _, _ = loss_engine._get_target_gpu(t)
            mc = (torch.cdist(spec_s[i][0], mt_t, p=1.0) / 80.0).cpu().numpy()
        ii, jj = _dtw_align_indices(mc, band_ratio=0.32)
        if len(ii) < 5:
            continue

        y_s, sr_s = load_mono(wavs[i])
        sp = extract_praat_profile(y_s, sr_s, sex_hint=sex)
        s_t0_trim = max(0.0, float(sp["speech_t0"]) - 0.03)
        snd_s = parselmouth.Sound(str(wavs[i]))
        y_t_trim = trim_active(t.wav_norm_24k, SR_SPEC, pad_s=0.03)
        snd_t = parselmouth.Sound(y_t_trim.astype(np.float64), sampling_frequency=float(SR_SPEC))
        fmt_s = snd_s.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=fmax)
        fmt_t = snd_t.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=fmax)

        _SONORANT_CAL = {"ɫ", "l", "ɹ", "w"}
        for ipa, _stress, t0, t1 in segs:
            if float(t1) - float(t0) < 0.042:
                continue
            vkey = _canon_vowel_key(ipa)
            is_son = ipa in _SONORANT_CAL
            if not is_son and vkey not in v_tab and _base_ipa(vkey) not in v_tab:
                continue
            key_use = ipa if is_son else vkey
            tm_s = 0.5 * (float(t0) + float(t1))
            fr_s = int(round((tm_s - s_t0_trim) / hop_s))
            if fr_s < 0 or fr_s >= len(ms):
                continue
            matches = jj[ii == fr_s]
            if len(matches) == 0:
                continue
            tm_t = float(np.median(matches)) * hop_s
            if tm_t <= 0.01 or tm_t >= snd_t.duration - 0.01:
                continue
            sf1, sf2, sf3 = (
                fmt_s.get_value_at_time(1, tm_s),
                fmt_s.get_value_at_time(2, tm_s),
                fmt_s.get_value_at_time(3, tm_s),
            )
            tf1, tf2, tf3 = (
                fmt_t.get_value_at_time(1, tm_t),
                fmt_t.get_value_at_time(2, tm_t),
                fmt_t.get_value_at_time(3, tm_t),
            )
            if not all(np.isfinite(x) for x in (sf1, sf2, sf3, tf1, tf2, tf3)):
                continue
            if not (200 < sf1 < 1150 and 200 < tf1 < 1150 and 600 < sf2 < 3250 and 600 < tf2 < 3250):
                continue
            if not (1350 < sf3 < 4300 and 1350 < tf3 < 4300):
                continue
            r1, r2, r3 = tf1 / sf1, tf2 / sf2, tf3 / sf3
            if not (0.62 < r1 < 1.60 and 0.65 < r2 < 1.55 and 0.68 < r3 < 1.48):
                continue
            ratios_by_v.setdefault(key_use, []).append((r1, r2, r3))

    rel_targets: dict[str, dict[str, Any]] = {}
    for vkey, rows in sorted(ratios_by_v.items()):
        n_v = len(rows)
        if n_v < 2:
            continue
        arr = np.asarray(rows, dtype=np.float64)
        med = np.median(arr, axis=0)
        is_son = vkey in {"ɫ", "l", "ɹ", "w"}
        shrink = n_v / (n_v + (4.0 if is_son else 2.5))
        r_damped = [round(float(np.clip(1.0 + shrink * (m - 1.0), 0.76, 1.32)), 4) for m in med]
        w_conf = round(float(min(1.8, (0.30 if is_son else 0.35) + 0.14 * n_v)), 3)
        rel_targets[vkey] = {"f": r_damped, "w": w_conf}

    if not rel_targets:
        shutil.rmtree(cal_dir, ignore_errors=True)
        return {}

    prof_path = cal_dir / "_prof.json"
    tgt_path = cal_dir / "_ratios.json"
    shift_path = cal_dir / "_shift.json"
    prof_path.write_text(json.dumps(prof_clean))
    tgt_path.write_text(json.dumps(rel_targets))
    cmd = [
        str(chimera_bin),
        "calibrate",
        "speaker",
        str(prof_path),
        str(tgt_path),
        "--body",
        sex,
        "--relative",
        "--reg",
        f"{reg_weight:.5f}",
        "--out",
        str(shift_path),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not shift_path.exists():
        if verbose:
            print(f"  [Stage 2.5 Vowel Cal] warning: {proc.stderr[:300]}", flush=True)
        shutil.rmtree(cal_dir, ignore_errors=True)
        return {}
    shifts = json.loads(shift_path.read_text())
    if verbose:
        print(
            f"  [Stage 2.5 Vowel Cal] solved {len(shifts)}/{len(rel_targets)} vowels from {len(cal_targets)} fit clips in {time.time()-t0:.2f}s",
            flush=True,
        )
    shutil.rmtree(cal_dir, ignore_errors=True)
    return shifts


def analytical_warm_start(
    targets: list[TargetCache],
    chimera_bin: Path,
    loss_engine: ModernTTSLossEngine,
    sex: str,
    tmp_dir: Path,
    *,
    num_jobs: int = 16,
    conformer_path: Path | None = None,
) -> tuple[float, float, float, dict[str, float], dict[str, float]]:
    """Text-paired analytical inversion of prosody, paired VTLN, 2x2 vowel-space affine, and HNR/tilt.

    Uses stock CHIMERA `--phones` + DTW Mel alignment against the reference WAVs to extract strictly
    text-paired `(synth_F1/F2/F3, real_F1/F2/F3)` on every vowel token (eliminating front/back
    sentence-content bias like FA's fit set) and ridge-regresses an analytical 2x2 vowel affine seed.
    """
    from tts_losses import extract_praat_profile, load_mono
    import parselmouth

    f0_meds = [t.praat["f0_median"] for t in targets]
    iqrs = [t.praat["f0_iqr_st"] for t in targets]
    target_f0 = float(np.median(f0_meds))
    target_iqr = float(np.median(iqrs))
    target_hnr = float(np.median([t.praat.get("hnr_mean", 11.0) for t in targets]))
    target_h1h2_std = float(np.median([t.praat.get("h1h2_std", 4.5) for t in targets]))

    # Estimate speaker phrase F0 declination slope across target clips
    decl_ests: list[float] = []
    for t in targets:
        tr = t.praat.get("f0_track") or []
        if len(tr) >= 8:
            arr = np.asarray(tr, dtype=np.float64)
            n3 = max(2, len(arr) // 3)
            f_hi = float(np.median(arr[:n3, 1]))
            f_lo = float(np.median(arr[-n3:, 1]))
            if f_hi > 40.0 and f_lo > 40.0:
                decl_ests.append(float(np.clip((f_hi - f_lo) / f_hi, 0.06, 0.32)))
    f0_decl_est = float(np.median(decl_ests)) if decl_ests else 0.195

    base_dir = tmp_dir / "_anchor"
    base_dir.mkdir(parents=True, exist_ok=True)
    stock_f0_in = 168.0 if sex == "female" else 84.5
    jobs = [{"stem": f"a_{i}", "text": t.text, "body": sex} for i, t in enumerate(targets)]
    render_batch(
        chimera_bin,
        jobs,
        base_dir,
        num_jobs=min(num_jobs, len(jobs)),
        phones=True,
        conformer_path=conformer_path,
    )

    # Load CHIMERA vowel articulatory coordinates for ridge regression
    v_tab = json.loads(VOWEL_TARGETS_PATH.read_text())[sex]
    schwa_art = v_tab.get("ə", {}).get("artic", {"tbX": 2.9, "tbY": 6.85, "jaw": 0.9})
    cx = float(schwa_art.get("tbX", 2.9))
    cy = float(schwa_art.get("tbY", 6.85))
    cj = float(schwa_art.get("jaw", 0.9))

    s_f0s, s_iqrs, s_hnrs, s_h12s, dur_ratios = [], [], [], [], []
    per_utt_rate: dict[str, float] = {}
    paired_r1, paired_r2, paired_r3 = [], [], []
    vowel_rows: list[tuple[float, float, float, float, float, float, bool]] = []  # dx, dy, dj, r1, r2, r3, is_rhotic

    fmax = 5500.0 if sex == "female" else 5000.0
    stock_wavs = [base_dir / f"a_{i}.wav" for i in range(len(targets))]
    trimmed_s, _, _, _, _ = loss_engine._prep_batch_gpu(stock_wavs)
    spec_s = loss_engine.spectral_features_24k_batch(trimmed_s, n_scales=2)
    src_s_list = loss_engine._gpu_source_stats_batch(trimmed_s, [sex] * len(targets))

    for i, t in enumerate(targets):
        sw = stock_wavs[i]
        y, sr = load_mono(sw)
        sp = extract_praat_profile(y, sr, sex_hint=sex)
        s_f0s.append(sp["f0_median"])
        s_iqrs.append(sp["f0_iqr_st"])
        s_hnrs.append(float(sp.get("hnr_mean", 13.5)))
        s_h12s.append(float(sp.get("h1h2_std", 3.2)))
        r_utt = float(np.clip(sp["speech_dur"] / max(t.praat["speech_dur"], 0.15), 0.72, 1.42))
        dur_ratios.append(r_utt)
        per_utt_rate[t.utt_id] = r_utt

        # Text-paired vowel midpoint matching via Mel DTW
        ph_path = base_dir / f"a_{i}.json"
        if not ph_path.exists():
            continue
        segs = json.loads(ph_path.read_text())
        ms = spec_s[i][1]  # [T_s, 80] @ 10 ms hop on trimmed active span
        mt = t.mel_db      # [T_t, 80] @ 10 ms hop on trimmed active span
        if len(ms) < 5 or len(mt) < 5:
            continue
        with torch.inference_mode():
            mt_t, _, _ = loss_engine._get_target_gpu(t)
            mc = (torch.cdist(spec_s[i][0], mt_t, p=1.0) / 80.0).cpu().numpy()
        ii, jj = _dtw_align_indices(mc, band_ratio=0.32)
        if len(ii) < 5:
            continue

        # Align exact active-trimmed 24 kHz waveforms (`hop = 256 / 24000 s`) to eliminate any offset drift
        from tts_losses import SR_SPEC, trim_active

        hop_s = 256.0 / float(SR_SPEC)
        s_t0_trim = max(0.0, float(sp["speech_t0"]) - 0.03)
        snd_s = parselmouth.Sound(str(sw))
        y_t_trim = trim_active(t.wav_norm_24k, SR_SPEC, pad_s=0.03)
        snd_t = parselmouth.Sound(y_t_trim.astype(np.float64), sampling_frequency=float(SR_SPEC))
        fmt_s = snd_s.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=fmax)
        fmt_t = snd_t.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=fmax)

        for ipa, _stress, t0, t1 in segs:
            dur = float(t1) - float(t0)
            if dur < 0.045:
                continue
            base = _base_ipa(ipa)
            v_entry = v_tab.get(ipa) or v_tab.get(base)
            if v_entry is None:
                continue
            tm_s = 0.5 * (float(t0) + float(t1))
            fr_s = int(round((tm_s - s_t0_trim) / hop_s))
            if fr_s < 0 or fr_s >= len(ms):
                continue
            matches = jj[ii == fr_s]
            if len(matches) == 0:
                continue
            tm_t = float(np.median(matches)) * hop_s
            if tm_t <= 0.01 or tm_t >= snd_t.duration - 0.01:
                continue
            sf1 = fmt_s.get_value_at_time(1, tm_s)
            sf2 = fmt_s.get_value_at_time(2, tm_s)
            sf3 = fmt_s.get_value_at_time(3, tm_s)
            tf1 = fmt_t.get_value_at_time(1, tm_t)
            tf2 = fmt_t.get_value_at_time(2, tm_t)
            tf3 = fmt_t.get_value_at_time(3, tm_t)
            if not all(np.isfinite(x) for x in (sf1, sf2, sf3, tf1, tf2, tf3)):
                continue
            if not (200 < sf1 < 1100 and 200 < tf1 < 1100 and 650 < sf2 < 3200 and 650 < tf2 < 3200):
                continue
            if not (1400 < sf3 < 4200 and 1400 < tf3 < 4200):
                continue
            r1, r2, r3 = sf1 / tf1, sf2 / tf2, sf3 / tf3
            if not (0.65 < r1 < 1.55 and 0.65 < r2 < 1.55 and 0.70 < r3 < 1.45):
                continue
            paired_r1.append(r1)
            paired_r2.append(r2)
            paired_r3.append(r3)
            art = v_entry.get("artic", {})
            dx = float(art.get("tbX", cx)) - cx
            dy = float(art.get("tbY", cy)) - cy
            dj = float(art.get("jaw", cj)) - cj
            vowel_rows.append((dx, dy, dj, math.log(tf1 / sf1), math.log(tf2 / sf2), math.log(tf3 / sf3), base in ("ɝ", "ɚ")))

    realized_ratio = float(np.median(s_f0s)) / stock_f0_in if s_f0s else (
        DEFAULT_F0_REALIZED_RATIO_FEMALE if sex == "female" else DEFAULT_F0_REALIZED_RATIO_MALE
    )
    f0_hz_init = float(np.clip(target_f0 / max(realized_ratio, 0.7), 62.0, 315.0))
    stock_iqr = float(np.median(s_iqrs)) if s_iqrs else 3.5
    accent_est = float(np.clip(0.22 * (target_iqr / max(stock_iqr, 1.0)), 0.09, 0.38))
    # Cap speaking rate conservatively so fast speakers match rhythm without hurting Whisper WER
    rate_est = float(np.clip(np.median(dur_ratios), 0.84, 1.24))

    # Anatomical F0-coupled tract length prior blended with conservatively damped text-paired VTLN
    f0_ref = 168.0 if sex == "female" else 84.5
    len_f0_prior = float(np.clip((f0_ref / max(f0_hz_init, 50.0)) ** 0.22, 0.90, 1.12))
    if len(paired_r1) >= 6:
        raw_ph = float(np.median(paired_r1))
        raw_or = float(np.median(paired_r2))
        ph_vtln = float(np.clip(1.0 + 0.40 * (raw_ph - 1.0), 0.92, 1.10))
        or_vtln = float(np.clip(1.0 + 0.40 * (raw_or - 1.0), 0.92, 1.10))
        pharynx_vtln = round(float(np.clip(0.50 * len_f0_prior + 0.50 * ph_vtln, 0.90, 1.12)), 4)
        oral_vtln = round(float(np.clip(0.50 * len_f0_prior + 0.50 * or_vtln, 0.90, 1.12)), 4)
    else:
        pharynx_vtln = round(len_f0_prior, 4)
        oral_vtln = round(len_f0_prior, 4)

    init_patch: dict[str, float] = {
        "pharynxScale": pharynx_vtln,
        "oralScale": oral_vtln,
        "f0Decl": f0_decl_est,
        "f0Gain": float(np.clip(target_iqr / max(stock_iqr, 1.5), 0.80, 1.44)),
    }

    # Ridge-regressed 2x2 vowel-space affine warm-start (keep diagonal >= 0.92 so clarity & WER stay sharp)
    if len(vowel_rows) >= 10:
        arr = np.asarray(vowel_rows, dtype=np.float64)
        dx, dy, dj = arr[:, 0], arr[:, 1], arr[:, 2]
        res_f1 = arr[:, 3] + math.log(pharynx_vtln)
        res_f2 = arr[:, 4] + math.log(oral_vtln)
        tgt_dtb_x = np.clip(1.35 * res_f2, -0.45, 0.45)
        tgt_dtb_y = np.clip(-0.95 * res_f1 + 0.20 * res_f2, -0.35, 0.35)
        tgt_djaw = np.clip(0.75 * res_f1, -0.28, 0.28)
        X = np.stack([dx, dy, np.ones_like(dx)], axis=1)
        reg = np.diag([1.6, 1.6, 2.2])
        bx = np.linalg.solve(X.T @ X + reg, X.T @ tgt_dtb_x)
        by = np.linalg.solve(X.T @ X + reg, X.T @ tgt_dtb_y)
        init_patch["vowelTbXx"] = float(np.clip(1.0 + 0.35 * bx[0], 0.92, 1.15))
        init_patch["vowelTbXy"] = float(np.clip(0.30 * bx[1], -0.10, 0.10))
        init_patch["vowelTbXShift"] = float(np.clip(0.35 * bx[2], -0.11, 0.11))
        init_patch["vowelTbYx"] = float(np.clip(0.30 * by[0], -0.10, 0.10))
        init_patch["vowelTbYy"] = float(np.clip(1.0 + 0.35 * by[1], 0.92, 1.15))
        init_patch["vowelTbYShift"] = float(np.clip(0.35 * by[2], -0.11, 0.11))
        Xj = np.stack([dj, np.ones_like(dj)], axis=1)
        bj = np.linalg.solve(Xj.T @ Xj + np.diag([1.6, 2.2]), Xj.T @ tgt_djaw)
        init_patch["vowelJawScale"] = float(np.clip(1.0 + 0.35 * bj[0], 0.90, 1.14))
        rh = arr[:, 6] > 0.5
        if np.sum(rh) >= 2:
            r3_rh = float(np.median(arr[rh, 5]))
            init_patch["rhoticCurl"] = float(np.clip(1.0 - 0.85 * r3_rh, 0.84, 1.20))

    # Clean v9-phys glottal & mucosa warm-start: preserve crisp GCI closure and open B1/F2-F5 clarity
    stock_hnr = float(np.median(s_hnrs)) if s_hnrs else 13.5
    hnr_excess = stock_hnr - target_hnr
    if hnr_excess > 1.2:
        init_patch["openAspLow"] = float(np.clip(0.06 * (hnr_excess - 0.8), 0.0, 0.14))
    if hnr_excess > 1.8:
        init_patch["jitterFloor"] = float(np.clip(0.00025 * (hnr_excess - 1.5), 0.0, 0.0008))
        init_patch["shimmerFloor"] = float(np.clip(0.0012 * (hnr_excess - 1.5), 0.0, 0.0035))
    t_b1 = [t.gpu_src_stats["hnr_b1"] for t in targets if t.gpu_src_stats is not None]
    s_b1 = [s["hnr_b1"] for s in src_s_list]
    if t_b1 and s_b1:
        b1_excess = float(np.median(s_b1) - np.median(t_b1))
        if b1_excess > 1.5:
            init_patch["openAspiration"] = float(np.clip(0.14 * (b1_excess - 1.2), 0.0, 0.45))
    stock_h12s = float(np.median(s_h12s)) if s_h12s else 3.2
    if target_h1h2_std > stock_h12s + 0.6:
        init_patch["f0TiltCouple"] = float(np.clip(0.16 * (target_h1h2_std - stock_h12s), 0.08, 0.40))

    # Gentle oral mucosa & wall offset relative to 75d1088 heavy soft-tissue + 18000 pharynx baseline
    target_b1_bw = float(np.median([t.praat.get("b1_med", 100.0) for t in targets]))
    if target_b1_bw > 110.0:
        excess_bw = target_b1_bw - 105.0
        init_patch["oralMucosa"] = float(np.clip(0.0025 * excess_bw, 0.0, 0.14))
        init_patch["mucosaR"] = float(np.clip(1.00 - 0.0035 * excess_bw, 0.72, 1.00))
        init_patch["wallMassScale"] = float(np.clip(1.00 - 0.0015 * excess_bw, 0.86, 1.00))

    # Hanson (1997) H1-A3 spectral tilt warm-start without smearing 0.095 ms / 0.24 ms LF return crispness
    t_h1a3 = [t.gpu_src_stats["h1a3"] for t in targets if t.gpu_src_stats is not None and "h1a3" in t.gpu_src_stats]
    s_h1a3 = [s["h1a3"] for s in src_s_list if "h1a3" in s]
    if t_h1a3 and s_h1a3:
        tilt_diff = float(np.median(t_h1a3) - np.median(s_h1a3))
        if tilt_diff > 2.0:
            init_patch["returnFilletMs"] = float(np.clip(0.095 * math.exp(0.045 * min(tilt_diff - 1.5, 8.0)), 0.095, 0.13))
            init_patch["zipperWedgeMs"] = float(np.clip(0.24 * math.exp(0.028 * min(tilt_diff - 1.5, 8.0)), 0.24, 0.29))

    return f0_hz_init, accent_est, rate_est, per_utt_rate, init_patch


class _OnlineGPSurrogate:
    """Fast GPU RBF Kernel-Ridge surrogate screening 128 CMA-ES proposals -> top-K exact FDTD evals (<2 ms)."""

    def __init__(self, device: Any) -> None:
        self.device = device
        self.obs_z: list[np.ndarray] = []
        self.obs_f: list[float] = []

    def reset(self) -> None:
        self.obs_z.clear()
        self.obs_f.clear()

    def add_batch(self, zs: np.ndarray, fitness: np.ndarray) -> None:
        for z, f in zip(zs, fitness):
            if np.isfinite(f):
                self.obs_z.append(np.asarray(z, dtype=np.float32))
                self.obs_f.append(float(f))

    def select_indices(self, pool_zs: np.ndarray, k: int, active_idx: np.ndarray) -> np.ndarray:
        if torch is None or len(self.obs_z) < max(16, k) or len(pool_zs) <= k:
            return np.arange(min(k, len(pool_zs)), dtype=np.int64)
        with torch.inference_mode():
            x_tr = torch.from_numpy(np.stack(self.obs_z)[:, active_idx]).to(self.device)
            y_tr = torch.tensor(self.obs_f, device=self.device, dtype=torch.float32)
            x_te = torch.from_numpy(np.asarray(pool_zs[:, active_idx], dtype=np.float32)).to(self.device)
            mu_x = x_tr.mean(dim=0, keepdim=True)
            sd_x = x_tr.std(dim=0, keepdim=True).clamp_min(1e-3)
            xn_tr = (x_tr - mu_x) / sd_x
            xn_te = (x_te - mu_x) / sd_x

            mu_y = y_tr.mean()
            sd_y = y_tr.std().clamp_min(1e-4)
            yn = (y_tr - mu_y) / sd_y

            d_dim = max(1.0, float(len(active_idx)))
            d2_tr = torch.cdist(xn_tr, xn_tr, p=2.0).pow(2) / d_dim
            d2_te = torch.cdist(xn_te, xn_tr, p=2.0).pow(2) / d_dim
            K_tr = torch.exp(-0.5 * d2_tr) + 0.04 * torch.eye(len(xn_tr), device=self.device, dtype=torch.float32)
            K_te = torch.exp(-0.5 * d2_te)
            alpha = torch.linalg.solve(K_tr, yn)
            pred_mu = mu_y + sd_y * (K_te @ alpha)
            V = torch.linalg.solve(K_tr, K_te.T)
            pred_var = (1.0 - (K_te.T * V).sum(dim=0)).clamp_min(0.0)
            lcb = pred_mu - 0.14 * sd_y * torch.sqrt(pred_var)

            n_exp = min(2, max(1, k // 5))
            n_top = k - n_exp
            order_lcb = torch.argsort(lcb)
            chosen: list[int] = [int(i) for i in order_lcb[:n_top].tolist()]
            cand_explore = [int(i) for i in order_lcb[: max(k * 4, len(pool_zs) // 2)].tolist() if int(i) not in chosen]
            if cand_explore and n_exp > 0:
                exp_idx = sorted(cand_explore, key=lambda idx: float(pred_var[idx].item()), reverse=True)[:n_exp]
                chosen.extend(exp_idx)
            while len(chosen) < k:
                for idx in order_lcb.tolist():
                    if int(idx) not in chosen:
                        chosen.append(int(idx))
                        break
            return np.asarray(chosen[:k], dtype=np.int64)


# Chassis v9.5 clean-geometry / glottis guardrails live in predict_profile.py (`V9_*`) so
# Surrogate-v9 and CMA-ES optimize the exact same safe physical manifold.


def clone_speaker(
    targets: list[TargetCache],
    chimera_bin: Path,
    loss_engine: ModernTTSLossEngine,
    *,
    cal_targets: list[TargetCache] | None = None,
    sex: str | None = None,
    name: str | None = None,
    init_profile: dict[str, Any] | None = None,
    extra_init_profiles: list[dict[str, Any]] | None = None,
    iters: int = 16,
    stage1_iters: int = 10,
    polish_iters: int = 4,
    two_stage: bool = True,
    popsize: int = 12,
    surrogate_pool: int = 192,
    sigma0: float = 0.48,
    prior_weight: float = 0.022,
    source_prior_mult: float = 1.4,
    source_strength: float = 1.0,
    fit_rate: bool = False,
    copy_synth_fit: bool = True,
    use_rich_loss: bool = True,
    use_vowel_cal: bool = True,
    utmos_floor: float = 4.00,
    utmos_weight: float = 2.8,
    daemon_fs: int = 48000,
    conformer_path: Path | None = DEFAULT_CONFORMER,
    render_daemon: PersistentRenderDaemon | None = None,
    polish_daemon: PersistentRenderDaemon | None = None,
    utmos_scorer: PersistentUTMOS | None = None,
    num_jobs: int | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Run Chassis v9-phys analytical + 3-block + per-vowel calibration + 48 kHz (96 kHz FDTD) cloning."""
    if num_jobs is None:
        num_jobs = min(64, _effective_cpus())
    all_fit = cal_targets if (cal_targets is not None and len(cal_targets) >= len(targets)) else targets
    if sex is None:
        sex_votes = [t.praat["sex"] for t in all_fit]
        sex = "female" if sex_votes.count("female") > len(sex_votes) / 2 else "male"
    conf_p = conformer_path if (conformer_path is not None and conformer_path.exists()) else None

    if use_rich_loss and any(t.wavlm_l13 is None or t.wavlm_l57 is None for t in targets):
        l13_l, l57_l = loss_engine.wavlm_layer_features([t.wav_16k_cm for t in targets], batch_size=len(targets))
        for t, f13, f57 in zip(targets, l13_l, l57_l):
            t.wavlm_l13 = f13
            t.wavlm_l57 = f57

    # Target speaker L2-normalized centroids across ALL enrollment clips (eliminates 4-utt skew!)
    tgt_cen_cm = np.mean([t.sv_emb_cm for t in all_fit], axis=0)
    tgt_cen_cm = tgt_cen_cm / (np.linalg.norm(tgt_cen_cm) + 1e-12)
    tgt_cen_raw = np.mean([t.sv_emb_raw for t in all_fit], axis=0)
    tgt_cen_raw = tgt_cen_raw / (np.linalg.norm(tgt_cen_raw) + 1e-12)
    tgt_ec2_cen: np.ndarray | None = None
    if all(t.ecapa2_emb_cm is not None for t in all_fit):
        e_cen = np.mean([t.ecapa2_emb_cm for t in all_fit], axis=0)
        tgt_ec2_cen = e_cen / (np.linalg.norm(e_cen) + 1e-12)

    own_utmos = use_rich_loss and utmos_scorer is None
    if own_utmos:
        utmos_scorer = PersistentUTMOS()
    own_daemon = False
    tmp_root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    try:
        with tempfile.TemporaryDirectory(prefix="chimera_clone_v6_", dir=tmp_root) as td:
            tmp_dir = Path(td)
            f0_hz_init, accent_est, rate_est, per_utt_rate, warm_patch = analytical_warm_start(
                all_fit,
                chimera_bin,
                loss_engine,
                sex,
                tmp_dir,
                num_jobs=num_jobs,
                conformer_path=conf_p,
            )
            if verbose:
                print(
                    f"  [Stage 0 Analytical ({len(all_fit)} clips)] f0={f0_hz_init:.1f}Hz acc={accent_est:.3f} f0G={warm_patch.get('f0Gain',1):.2f} "
                    f"ph={warm_patch.get('pharynxScale',1):.3f} or={warm_patch.get('oralScale',1):.3f} "
                    f"mucR={warm_patch.get('mucosaR',1):.2f} om={warm_patch.get('oralMucosa',0):.2f} "
                    f"fil={warm_patch.get('returnFilletMs',0.095):.3f} asp={warm_patch.get('openAspiration',0):.2f}",
                    flush=True,
                )

            include_f0 = False  # F0 is anchored analytically & recalibrated accurately after search
            specs = all_specs(sex, include_f0=include_f0)
            u_def = default_u(sex, include_f0=include_f0, f0_hz=f0_hz_init)
            z_def = u_to_z(u_def)

            dim_prior_w = np.array([v9_prior_weight(s.key, sex, default_w=source_prior_mult) for s in specs], dtype=np.float64)
            active_b1_idx = np.array([i for i, s in enumerate(specs) if s.key in BLOCK1_TRACT_KEYS and s.key not in V9_FROZEN_KEYS], dtype=np.int64)
            active_b2_idx = np.array([i for i, s in enumerate(specs) if s.key in BLOCK2_SOURCE_HI_KEYS and s.key not in V9_FROZEN_KEYS], dtype=np.int64)
            active_b3_idx = np.array([i for i, s in enumerate(specs) if s.key in BLOCK3_POLISH_KEYS and s.key not in V9_FROZEN_KEYS], dtype=np.int64)
            active_s2_idx = np.array([i for i, s in enumerate(specs) if s.key in LASER_ALL_KEYS and s.key not in V9_FROZEN_KEYS], dtype=np.int64)
            frozen_mask = np.array([s.key in V9_FROZEN_KEYS for s in specs], dtype=bool)
            active_mask = np.array([s.key in LASER_ALL_KEYS and s.key not in V9_FROZEN_KEYS for s in specs], dtype=bool)
            active_dim_cnt = max(float(active_mask.sum()), 1.0)

            own_polish_daemon = False
            if render_daemon is None:
                render_daemon = PersistentRenderDaemon(
                    chimera_bin, num_jobs=num_jobs, fs=daemon_fs, conformer_path=conf_p
                )
                own_daemon = True

            active_daemon: PersistentRenderDaemon = render_daemon

            body_mix, body_rel_scale = v9_f0_body_mix(sex, f0_hz_init)
            # Remap Stage 0 analytical tract scales from nominal `sex` into `body_mix` coordinates
            if abs(body_rel_scale - 1.0) > 1e-4:
                for lk in ("pharynxScale", "oralScale"):
                    if lk in warm_patch:
                        warm_patch[lk] = round(float(np.clip(float(warm_patch[lk]) / body_rel_scale, 0.84, 1.18)), 4)
            len_f0_prior = 1.0

            def _load_plans(*, aligned: bool, daemon_override: PersistentRenderDaemon | None = None) -> tuple[list[float] | None, list[float] | None]:
                nonlocal active_daemon
                if daemon_override is not None:
                    active_daemon = daemon_override
                active_daemon.clear()
                plan_items = []
                for ui, tgt in enumerate(targets):
                    item: dict[str, Any] = {
                        "id": f"u{ui:02d}",
                        "text": tgt.text,
                        "body": body_mix,
                        "f0_hz": round(float(f0_hz_init), 3),
                        "accent": round(float(np.clip(accent_est, 0.08, 0.45)), 4),
                        "tail": 0.28,
                    }
                    if aligned:
                        item["t0"] = round(float(tgt.praat["speech_t0"]), 4)
                        item["rate"] = round(float(0.86 * per_utt_rate[tgt.utt_id]), 4)
                        if tgt.praat["f0_track"]:
                            item["f0_track"] = tgt.praat["f0_track"]
                    elif fit_rate:
                        item["rate"] = round(float(0.86 * rate_est), 4)
                    plan_items.append(item)
                active_daemon.plan(plan_items)

                if not use_rich_loss:
                    return None, None
                base_chk_dir = tmp_dir / f"_base_{'cs' if aligned else 'ft'}_{active_daemon.fs}"
                base_chk_dir.mkdir(parents=True, exist_ok=True)
                base_prof: dict[str, Any] = {
                    "base": body_mix,
                    "f0Hz": round(float(f0_hz_init), 3),
                    "accent": round(float(accent_est), 4),
                    "pharynxScale": len_f0_prior,
                    "oralScale": len_f0_prior,
                }
                if not aligned and fit_rate:
                    base_prof["rate"] = round(float(rate_est), 4)
                base_jobs = [{"stem": f"base_{ui:02d}", "plan_id": f"u{ui:02d}", "profile": base_prof} for ui in range(len(targets))]
                base_wavs = [base_chk_dir / f"base_{ui:02d}.wav" for ui in range(len(targets))]
                active_daemon.render(base_chk_dir, base_jobs)
                base_scores = loss_engine.score_batch_fast(
                    base_wavs,
                    targets,
                    direct_aligned=False,
                    use_wavlm_l13=False,
                    use_praat=False,
                    fast_source_stats=False,
                    fast_sv=False,
                    utmos_scorer=utmos_scorer,
                    utmos_floor=utmos_floor,
                )
                # Chassis v9.7 UTMOS guardrail: protect speaker's F0-BodyMix baseline during CMA-ES search
                # so EC2/SV reach full identity (~0.30+/0.80+) without distortion before Stage 3.5 Pareto
                if aligned:
                    min_fl, cap_fl = 3.25, max(3.60, utmos_floor - 0.14)
                    u_fl = [min(cap_fl, max(min_fl, float(s["utmos"]) - 0.08)) for s in base_scores]
                else:
                    min_fl, cap_fl = 3.88, min(4.12, max(utmos_floor + 0.04, 4.04))
                    u_fl = [min(cap_fl, max(min_fl, float(s["utmos"]) - 0.015)) for s in base_scores]
                m_cl = [float(s["dtw_mel_l1_db"]) + 0.30 for s in base_scores]
                shutil.rmtree(base_chk_dir, ignore_errors=True)
                return u_fl, m_cl

            def _remap_init_to_body(p_in: dict[str, Any]) -> dict[str, Any]:
                out_p = {**warm_patch, **p_in, "base": body_mix}
                if abs(body_rel_scale - 1.0) > 1e-4 and not isinstance(p_in.get("base"), dict):
                    for lk in ("pharynxScale", "oralScale"):
                        if lk in p_in:
                            out_p[lk] = round(float(np.clip(float(p_in[lk]) / body_rel_scale, 0.84, 1.18)), 4)
                return out_p

            epi_clean = 0.54 if sex == "female" else 0.68
            vtln_prof: dict[str, Any] = {"base": body_mix, **warm_patch}
            u_anal = profile_to_u(vtln_prof, sex, include_f0=include_f0)
            z_anal = u_to_z(u_anal)
            z_anal[frozen_mask] = z_def[frozen_mask]
            z_f0_len = z_def.copy()
            z_epi_clean = u_to_z(
                profile_to_u(
                    {"base": body_mix, "pharynxScale": len_f0_prior, "oralScale": len_f0_prior, "epilarynx": epi_clean, "lipBaffle": 0.56},
                    sex,
                    include_f0=include_f0,
                )
            )
            seed_zs: list[np.ndarray] = [z_f0_len, z_epi_clean, z_anal]
            z_raw_init: np.ndarray | None = None
            if init_profile is not None:
                merged_init = _remap_init_to_body(init_profile)
                u_init = profile_to_u(merged_init, sex, include_f0=include_f0)
                z_raw_init = u_to_z(u_init)
                z_raw_init[frozen_mask] = z_def[frozen_mask]
                # Keep non-Stage1 dims clean in z0 so Stage 1 doesn't lock distorted glottis/wall settings!
                z0 = z_f0_len.copy()
                z0[active_b1_idx] = z_raw_init[active_b1_idx]
                z0[frozen_mask] = z_def[frozen_mask]
                sigma_start = min(sigma0, 0.38)
                seed_zs.append(z_raw_init)
            else:
                z0 = z_anal.copy()
                sigma_start = sigma0
            if extra_init_profiles:
                for ep in extra_init_profiles:
                    if ep:
                        u_e = profile_to_u(_remap_init_to_body(ep), sex, include_f0=include_f0)
                        z_e = u_to_z(u_e)
                        z_e[frozen_mask] = z_def[frozen_mask]
                        seed_zs.append(z_e)

            rate_for_profile = rate_est if fit_rate else None
            if init_profile is not None and "f0Gain" in init_profile:
                accent_est = float(init_profile.get("accent", 0.22))
            history: list[dict[str, float]] = []
            surrogate = _OnlineGPSurrogate(loss_engine.device)
            best_z = z0.copy()
            best_prof: dict[str, Any] = z_to_profile(
                z0,
                sex,
                include_f0=include_f0,
                fixed_f0_hz=f0_hz_init,
                accent=accent_est,
                rate=rate_for_profile,
                name=name,
                base_override=body_mix,
            )
            t_start = time.time()
            all_target_idx = list(range(len(targets)))

            active_phone_shift: dict[str, dict[str, float]] | None = None

            def eval_candidates(
                gen_tag: str,
                zs: np.ndarray,
                u_floors: list[float] | None,
                m_ceilings: list[float] | None,
                *,
                profile_overrides: list[dict[str, Any]] | None = None,
            ) -> tuple[np.ndarray, list[dict[str, float]], list[dict[str, Any]], float, float]:
                assert render_daemon is not None
                gen_dir = tmp_dir / gen_tag
                gen_dir.mkdir(parents=True, exist_ok=True)
                jobs: list[dict[str, Any]] = []
                flat_targets: list[TargetCache] = []
                flat_wavs: list[Path] = []
                cand_profiles: list[dict[str, Any]] = []

                for ci, z in enumerate(zs):
                    if profile_overrides is not None:
                        prof = dict(profile_overrides[ci])
                    else:
                        prof = z_to_profile(
                            z,
                            sex,
                            include_f0=include_f0,
                            fixed_f0_hz=f0_hz_init,
                            accent=accent_est,
                            rate=rate_for_profile,
                            name=name,
                            base_override=body_mix,
                        )
                        if active_phone_shift:
                            prof["phoneShift"] = active_phone_shift
                    cand_profiles.append(prof)
                    for ui, tgt in zip(all_target_idx, targets):
                        stem = f"c{ci:02d}_u{ui:02d}"
                        jobs.append({"stem": stem, "plan_id": f"u{ui:02d}", "profile": prof})
                        flat_targets.append(tgt)
                        flat_wavs.append(gen_dir / f"{stem}.wav")

                t_r0 = time.time()
                active_daemon.render(gen_dir, jobs)
                t_ren = time.time() - t_r0
                t_s0 = time.time()
                scores = loss_engine.score_batch_fast(
                    flat_wavs,
                    flat_targets,
                    direct_aligned=False,
                    use_wavlm_l13=use_rich_loss,
                    use_praat=False,
                    fast_source_stats=use_rich_loss,
                    fast_sv=False,
                    utmos_scorer=utmos_scorer,
                    utmos_floor=utmos_floor,
                    utmos_floors=(u_floors * len(zs)) if u_floors is not None else None,
                    mel_ceilings=(m_ceilings * len(zs)) if m_ceilings is not None else None,
                    utmos_weight=float(utmos_weight),
                )
                t_sco = time.time() - t_s0

                n_u = len(targets)
                fitness = np.empty(len(zs), dtype=np.float64)
                cand_metrics: list[dict[str, float]] = []
                band_w = np.array([0.85, 1.10, 1.35, 1.05, 1.35, 1.45], dtype=np.float64)
                for ci in range(len(zs)):
                    chunk = scores[ci * n_u : (ci + 1) * n_u]
                    raw_loss = float(np.mean([s["loss"] for s in chunk]))
                    sys_band = float(np.mean(band_w * np.abs(np.mean([s["band_signed"] for s in chunk], axis=0))))
                    # Cross-utterance speaker-centroid SV cosine (WavLM-SV + ECAPA2)
                    c_embs_cm = np.mean([s["emb_cm"] for s in chunk], axis=0)
                    c_embs_cm = c_embs_cm / (np.linalg.norm(c_embs_cm) + 1e-12)
                    cen_cm = float(np.dot(c_embs_cm, tgt_cen_cm))
                    c_embs_raw = np.mean([s["emb_raw"] for s in chunk], axis=0)
                    c_embs_raw = c_embs_raw / (np.linalg.norm(c_embs_raw) + 1e-12)
                    cen_raw = float(np.dot(c_embs_raw, tgt_cen_raw))
                    ec2_cen_cm = 0.0
                    if tgt_ec2_cen is not None and all(s.get("ecapa2_emb_cm") is not None for s in chunk):
                        c_ec2 = np.mean([s["ecapa2_emb_cm"] for s in chunk], axis=0)
                        c_ec2 = c_ec2 / (np.linalg.norm(c_ec2) + 1e-12)
                        ec2_cen_cm = float(np.dot(c_ec2, tgt_ec2_cen))
                        cen_loss = 3.60 * (0.74 * (1.0 - cen_cm) + 0.26 * (1.0 - cen_raw)) + 11.50 * (1.0 - ec2_cen_cm)
                    else:
                        cen_loss = 4.60 * (0.74 * (1.0 - cen_cm) + 0.26 * (1.0 - cen_raw))
                    # Physical anatomical pharynx/oral length ratio, stability caps & Sobolev tract smoothness
                    prof_ci = cand_profiles[ci]
                    ph_v = float(prof_ci.get("pharynxScale", 1.0))
                    or_v = float(prof_ci.get("oralScale", 1.0))
                    ratio_pen = V9_RATIO_PEN_W * (math.log(max(ph_v, 0.5) / max(or_v, 0.5)) ** 2)
                    ph_dev = math.log(max(ph_v, 0.5) / len_f0_prior)
                    or_dev = math.log(max(or_v, 0.5) / len_f0_prior)
                    len_pen = (
                        V9_LEN_OUT_W * (max(0.0, abs(ph_dev) - V9_LEN_DEADZONE) ** 2 + max(0.0, abs(or_dev) - V9_LEN_DEADZONE) ** 2)
                        + V9_LEN_IN_W * (ph_dev * ph_dev + or_dev * or_dev)
                    )
                    guard_pen = 0.0
                    epi_cap = 0.70 if sex == "female" else 0.86
                    epi_flr = 0.46 if sex == "female" else 0.62
                    for gk, gcap, gwt in (*V9_GUARD_CAPS, ("epilarynx", epi_cap, 2.5)):
                        if gk in prof_ci:
                            gv = float(prof_ci[gk])
                            if gv > gcap:
                                exc = (gv - gcap) / max(abs(gcap) * 0.16, 0.08)
                                guard_pen += gwt * (exc * exc)
                    for gk, gflr, gwt in (*V9_FLOOR_GUARDS, ("epilarynx", epi_flr, 2.5)):
                        if gk in prof_ci:
                            gv = float(prof_ci[gk])
                            if gv < gflr:
                                exc = (gflr - gv) / max(abs(gflr) * 0.16, 0.08)
                                guard_pen += gwt * (exc * exc)
                    cos_vals = [float(prof_ci.get(f"tractCos{k}", 0.0)) for k in range(1, 17)]
                    cos_pen = V9_COS_BASE * sum((1.0 + V9_COS_SLOPE * (k + 1)) * (cv * cv) for k, cv in enumerate(cos_vals))
                    diff_pen = V9_COS_DIFF * sum((cos_vals[k + 1] - cos_vals[k]) ** 2 for k in range(7, 15))
                    prior = (
                        prior_weight * float(np.sum(dim_prior_w[active_mask] * ((zs[ci][active_mask] - z_f0_len[active_mask]) ** 2))) / active_dim_cnt
                        + ratio_pen
                        + len_pen
                        + guard_pen
                        + cos_pen
                        + diff_pen
                    )
                    fitness[ci] = raw_loss + cen_loss + 0.34 * sys_band + prior
                    cand_metrics.append(
                        {
                            "loss": raw_loss,
                            "total": float(fitness[ci]),
                            "sv_cos_cm": float(np.mean([s["sv_cos_cm"] for s in chunk])),
                            "sv_cos_raw": float(np.mean([s["sv_cos_raw"] for s in chunk])),
                            "sv_cen_cm": cen_cm,
                            "ecapa2_cos_cm": float(np.mean([s["ecapa2_cos_cm"] for s in chunk])),
                            "ecapa2_cen_cm": ec2_cen_cm,
                            "dtw_mel_l1_db": float(np.mean([s["dtw_mel_l1_db"] for s in chunk])),
                            "mr_stft_loss": float(np.mean([s["mr_stft_loss"] for s in chunk])),
                            "ltas_mean_l1_db": float(np.mean([s["ltas_mean_l1_db"] for s in chunk])),
                            "band_l1_db": float(np.mean([s["band_l1_db"] for s in chunk])),
                            "wavlm_l13_dtw": float(np.mean([s["wavlm_l13_dtw"] for s in chunk])),
                            "fmt_cent_err": float(np.mean([s["fmt_cent_err"] for s in chunk])),
                            "lpc_sharp_err": float(np.mean([s["lpc_sharp_err"] for s in chunk])),
                            "hnr_err_db": float(np.mean([s["hnr_err_db"] for s in chunk])),
                            "b1_hnr_err_db": float(np.mean([s["b1_hnr_err_db"] for s in chunk])),
                            "utmos": float(np.mean([s["utmos"] for s in chunk])),
                        }
                    )

                for wf in flat_wavs:
                    wf.unlink(missing_ok=True)
                shutil.rmtree(gen_dir, ignore_errors=True)
                return fitness, cand_metrics, cand_profiles, t_ren, t_sco

            def run_stage(
                stage_name: str,
                z_anchor: np.ndarray,
                active_idx: np.ndarray,
                n_iters: int,
                sig: float,
                stage_seed: int,
                u_floors: list[float] | None,
                m_ceilings: list[float] | None,
            ) -> tuple[np.ndarray, dict[str, Any]]:
                nonlocal history
                surrogate.reset()
                es = CMAES(z_anchor[active_idx], sigma0=sig, popsize=popsize, seed=stage_seed)
                local_best_z = z_anchor.copy()
                local_best_prof = z_to_profile(
                    local_best_z,
                    sex,
                    include_f0=include_f0,
                    fixed_f0_hz=f0_hz_init,
                    accent=accent_est,
                    rate=rate_for_profile,
                    name=name,
                    base_override=body_mix,
                )
                local_best_f = float("inf")
                for gen in range(n_iters):
                    if gen >= 1 and surrogate_pool > popsize and len(surrogate.obs_z) >= max(16, popsize):
                        pool_sub = es.ask(surrogate_pool)
                        pool_zs = np.repeat(z_anchor[None, :], len(pool_sub), axis=0)
                        pool_zs[:, active_idx] = pool_sub
                        sel = surrogate.select_indices(pool_zs, popsize, active_idx)
                        sub_zs = pool_sub[sel]
                        zs = pool_zs[sel]
                    else:
                        sub_zs = es.ask(popsize)
                        zs = np.repeat(z_anchor[None, :], len(sub_zs), axis=0)
                        zs[:, active_idx] = sub_zs
                    # Always guarantee anchor, clean stock (z_def), and extra warm-starts (analytical/encoder)
                    # are evaluated in gen 0 so cloning can NEVER regress below stock or surrogate!
                    if gen == 0:
                        zs[0] = z_anchor.copy()
                        sub_zs[0] = z_anchor[active_idx].copy()
                        if stage_name == "s1_tract":
                            anchors_g0 = seed_zs
                        else:
                            anchors_g0 = [z_f0_len]
                            if z_raw_init is not None:
                                z_s2_surr = z_anchor.copy()
                                z_s2_surr[active_b2_idx] = z_raw_init[active_b2_idx]
                                anchors_g0.append(z_s2_surr)
                        for ai, z_s in enumerate(anchors_g0, start=1):
                            if ai < len(zs):
                                zs[ai] = z_s.copy()
                                sub_zs[ai] = z_s[active_idx].copy()

                    fitness, cand_metrics, cand_profiles, t_ren, t_sco = eval_candidates(
                        f"{stage_name}_g{gen:02d}",
                        zs,
                        u_floors,
                        m_ceilings,
                    )
                    surrogate.add_batch(zs, fitness)
                    best_ci = int(np.argmin(fitness))
                    es.tell(sub_zs, fitness)
                    if gen == 0 and best_ci > 0 and fitness[best_ci] + 0.50 < fitness[0]:
                        # Warm-start seed outscored z_anchor substantially: re-center both z_anchor & CMA-ES mean there
                        z_anchor = zs[best_ci].copy()
                        es = CMAES(z_anchor[active_idx], sigma0=sig, popsize=popsize, seed=stage_seed + 17)
                    if fitness[best_ci] < local_best_f:
                        local_best_f = float(fitness[best_ci])
                        local_best_z = zs[best_ci].copy()
                        local_best_prof = cand_profiles[best_ci]

                    rec = {
                        "stage": stage_name,
                        "gen": gen,
                        "elapsed_s": round(time.time() - t_start, 1),
                        "render_s": round(t_ren, 2),
                        "score_s": round(t_sco, 2),
                        "sigma": round(es.sigma, 3),
                        **cand_metrics[best_ci],
                    }
                    history.append(rec)
                    if verbose and (gen == 0 or (gen + 1) % 2 == 0 or gen == n_iters - 1):
                        print(
                            f"  [{stage_name} {gen+1:02d}/{n_iters}] tot={rec['total']:.2f} sv={rec['sv_cos_cm']:.4f} "
                            f"ec2={rec['ecapa2_cos_cm']:.4f} fmt={rec['fmt_cent_err']:.3f} shp={rec['lpc_sharp_err']:.2f} "
                            f"b1H={rec['b1_hnr_err_db']:.1f} mel={rec['dtw_mel_l1_db']:.2f} utm={rec['utmos']:.3f} "
                            f"r={t_ren:.2f}s s={t_sco:.2f}s ({rec['elapsed_s']:.1f}s)",
                            flush=True,
                        )
                return local_best_z, local_best_prof

            # Decomposed 3-Block + Analytical Vowel/Sonorant Calibration Pipeline:
            # S1 (32k, 38D): global tract, walls/oralMucosa, side cavities, F1-F3 cosines (1..8) & vowel affine
            # S1.5 (<1s):    analytical per-vowel & per-sonorant (/ɫ l ɹ w/) calibration on sculpted tract
            # S2 (32k, 43D): glottal voice source, female soft return/breathiness, F4-F6 cosines (9..16) & prosody
            # S3 (48k, 43D): exact 96 kHz FDTD joint polish over top tract + F3-F6 + glottal dims
            u_fl, m_cl = _load_plans(aligned=copy_synth_fit, daemon_override=render_daemon)
            if two_stage and stage1_iters > 0:
                best_z, best_prof = run_stage("s1_tract", best_z, active_b1_idx, stage1_iters, sigma_start, seed, u_fl, m_cl)
                if copy_synth_fit:
                    u_fl, m_cl = _load_plans(aligned=False, daemon_override=render_daemon)
                if use_vowel_cal:
                    solved_shifts = calibrate_speaker_vowels(
                        best_prof,
                        all_fit,
                        chimera_bin,
                        loss_engine,
                        sex,
                        tmp_dir,
                        num_jobs=num_jobs,
                        conformer_path=conf_p,
                        verbose=verbose,
                    )
                    if solved_shifts:
                        alphas = [0.0, 0.50, 0.80, 1.0]
                        cand_profs_v: list[dict[str, Any]] = []
                        for al in alphas:
                            p_try = {k: v for k, v in best_prof.items() if k != "phoneShift"}
                            if al > 0.0:
                                scaled = {
                                    ipa: {ak: round(float(dv) * al, 4) for ak, dv in dmap.items() if abs(float(dv) * al) >= 0.004}
                                    for ipa, dmap in solved_shifts.items()
                                }
                                scaled = {ipa: dm for ipa, dm in scaled.items() if dm}
                                if scaled:
                                    p_try["phoneShift"] = scaled
                            cand_profs_v.append(p_try)
                        zs_v = np.repeat(best_z[None, :], len(alphas), axis=0)
                        v_fit, v_met, _, _, _ = eval_candidates(
                            "s15_vcal",
                            zs_v,
                            u_fl,
                            m_cl,
                            profile_overrides=cand_profs_v,
                        )
                        pick = int(np.argmin(v_fit))
                        if pick > 0 and (
                            v_met[pick]["ecapa2_cos_cm"] < v_met[0]["ecapa2_cos_cm"] - 0.003
                            or v_met[pick]["utmos"] < v_met[0]["utmos"] - 0.008
                        ):
                            pick = 0
                        if verbose:
                            print(
                                f"  [Stage 1.5 Pick] alpha={alphas[pick]:.2f} tot={v_fit[0]:.2f}->{v_fit[pick]:.2f} "
                                f"ec2={v_met[0]['ecapa2_cos_cm']:.4f}->{v_met[pick]['ecapa2_cos_cm']:.4f} "
                                f"fmt={v_met[0]['fmt_cent_err']:.3f}->{v_met[pick]['fmt_cent_err']:.3f} "
                                f"utm={v_met[0]['utmos']:.3f}->{v_met[pick]['utmos']:.3f}",
                                flush=True,
                            )
                        if pick > 0 and "phoneShift" in cand_profs_v[pick]:
                            active_phone_shift = cand_profs_v[pick]["phoneShift"]
                            best_prof = cand_profs_v[pick]
                s2_sigma = 0.38 if init_profile is not None else 0.44
                best_z, best_prof = run_stage("s2_joint", best_z, active_s2_idx, iters, s2_sigma, seed + 1, u_fl, m_cl)
            else:
                best_z, best_prof = run_stage("s2_joint", best_z, active_s2_idx, iters, sigma_start, seed, u_fl, m_cl)

            if polish_iters > 0:
                if active_daemon.fs != 48000:
                    if polish_daemon is None:
                        polish_daemon = PersistentRenderDaemon(
                            chimera_bin, num_jobs=num_jobs, fs=48000, conformer_path=conf_p
                        )
                        own_polish_daemon = True
                    u_fl_p, m_cl_p = _load_plans(aligned=False, daemon_override=polish_daemon)
                    best_z, best_prof = run_stage("s3_96k", best_z, active_b3_idx, polish_iters, 0.24, seed + 2, u_fl_p, m_cl_p)
                else:
                    best_z, best_prof = run_stage("s3_96k", best_z, active_b3_idx, polish_iters, 0.22, seed + 2, u_fl, m_cl)
                if active_phone_shift:
                    best_prof["phoneShift"] = active_phone_shift

            if own_polish_daemon and polish_daemon is not None:
                polish_daemon.close()

            if source_strength < 0.999 or not fit_rate:
                best_prof = blend_profile(
                    best_prof,
                    sex,
                    tract_strength=1.0,
                    source_strength=source_strength,
                    keep_rate=fit_rate,
                )

            # Final exact free-text F0 calibration pass across ALL enrollment clips (48 kHz + Conformer, matching eval 1:1)
            fin_dir = tmp_dir / "_f0_cal"
            fin_dir.mkdir(parents=True, exist_ok=True)
            cal_jobs = [{"stem": f"f_{i}", "text": t.text, "body": body_mix, "profile": best_prof} for i, t in enumerate(all_fit)]
            render_batch(
                chimera_bin,
                cal_jobs,
                fin_dir,
                num_jobs=min(num_jobs, len(cal_jobs)),
                conformer_path=conf_p,
            )
            from tts_losses import extract_praat_profile, load_mono

            f0_ratios = []
            for i, t in enumerate(all_fit):
                y, sr = load_mono(fin_dir / f"f_{i}.wav")
                sp = extract_praat_profile(y, sr, sex_hint=sex)
                if sp["f0_median"] > 40.0 and t.praat["f0_median"] > 40.0:
                    f0_ratios.append(float(t.praat["f0_median"]) / float(sp["f0_median"]))
            if f0_ratios:
                corr = float(np.median(f0_ratios))
                best_prof["f0Hz"] = round(float(np.clip(best_prof["f0Hz"] * corr, 62.0, 320.0)), 2)

            return best_prof, history
    finally:
        if own_daemon and render_daemon is not None:
            render_daemon.close()
        if own_utmos and utmos_scorer is not None:
            utmos_scorer.close()


def select_pareto_profile(
    raw_prof: dict[str, Any],
    eval_targets: list[TargetCache],
    sex: str,
    chimera_bin: Path,
    loss_engine: ModernTTSLossEngine,
    *,
    cal_targets: list[TargetCache] | None = None,
    target_utmos: float = 4.00,
    keep_rate: bool = False,
    conformer_path: Path | None = DEFAULT_CONFORMER,
    render_daemon: PersistentRenderDaemon | None = None,
    utmos_scorer: PersistentUTMOS | None = None,
    num_jobs: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Select the Pareto-optimal v9-phys blend maximizing EC2+SV subject to >= `target_utmos`."""
    if num_jobs is None:
        num_jobs = min(64, _effective_cpus())
    conf_p = conformer_path if (conformer_path is not None and conformer_path.exists()) else None
    grid = (
        (1.00, 1.00, 1.00, 1.00),
        (1.00, 1.00, 0.70, 0.55),
        (1.00, 0.98, 0.45, 0.30),
        (1.00, 1.00, 0.35, 0.25),
        (0.94, 0.92, 0.30, 0.20),
        (1.00, 0.96, 0.25, 0.12),
        (1.00, 1.00, 0.00, 0.00),
        (0.96, 0.96, 0.00, 0.00),
        (0.92, 0.90, 0.15, 0.05),
        (0.88, 0.86, 0.25, 0.15),
        (0.90, 0.90, 0.00, 0.00),
        (0.84, 0.82, 0.00, 0.00),
        (0.76, 0.74, 0.00, 0.00),
    )
    f0_val = float(raw_prof.get("f0Hz", 168.0 if sex == "female" else 84.5))
    accent_val = float(raw_prof.get("accent", 0.22))
    body_use = raw_prof.get("base", sex)
    f0_ref = 168.0 if sex == "female" else 84.5
    len_f0_prior = 1.0 if isinstance(body_use, dict) else round(float(np.clip((f0_ref / max(f0_val, 50.0)) ** 0.22, 0.90, 1.12)), 4)
    cands = []
    for tr, hc, wl, sr in grid:
        bp = blend_profile(
            raw_prof,
            sex,
            tract_strength=tr,
            hi_cos_strength=hc,
            wall_strength=wl,
            source_strength=sr,
            keep_rate=keep_rate,
        )
        # Keep pharynx/oral length anchored toward F0-coupled anatomical proportion rather than 1.0
        for lk in ("pharynxScale", "oralScale"):
            if lk in raw_prof:
                bp[lk] = round(float(len_f0_prior + tr * (float(raw_prof[lk]) - len_f0_prior)), 5)
        cands.append(bp)

    own_daemon = render_daemon is None or render_daemon.fs != 48000
    daemon = (
        PersistentRenderDaemon(chimera_bin, num_jobs=num_jobs, fs=48000, conformer_path=conf_p)
        if own_daemon
        else render_daemon
    )
    assert daemon is not None
    own_utmos = utmos_scorer is None
    u_scorer = PersistentUTMOS() if own_utmos else utmos_scorer
    assert u_scorer is not None

    tmp_root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    try:
        with tempfile.TemporaryDirectory(prefix="chimera_pareto_", dir=tmp_root) as td:
            td_p = Path(td)
            daemon.clear()
            daemon.plan(
                [
                    {
                        "id": f"p{ui:02d}",
                        "text": t.text,
                        "body": body_use,
                        "f0_hz": round(f0_val, 3),
                        "accent": round(accent_val, 4),
                        "tail": 0.30,
                    }
                    for ui, t in enumerate(eval_targets)
                ]
            )
            jobs = []
            wavs = []
            tgts = []
            for ci, prof in enumerate(cands):
                for ui, t in enumerate(eval_targets):
                    stem = f"p{ci:02d}_u{ui:02d}"
                    jobs.append({"stem": stem, "plan_id": f"p{ui:02d}", "profile": prof})
                    wavs.append(td_p / f"{stem}.wav")
                    tgts.append(t)
            daemon.render(td_p, jobs)
            scores = loss_engine.score_batch_fast(
                wavs,
                tgts,
                direct_aligned=False,
                use_wavlm_l13=False,
                use_praat=False,
                fast_source_stats=False,
                fast_sv=False,
                utmos_scorer=u_scorer,
                utmos_floor=target_utmos,
            )
            n_u = len(eval_targets)
            rows = []
            for ci in range(len(cands)):
                ch = scores[ci * n_u : (ci + 1) * n_u]
                u_val = float(np.mean([s["utmos"] for s in ch]))
                ec2_val = float(np.mean([s["ecapa2_cos_cm"] for s in ch]))
                sv_val = float(np.mean([s["sv_cos_cm"] for s in ch]))
                mel_val = float(np.mean([s["dtw_mel_l1_db"] for s in ch]))
                id_obj = 1.60 * ec2_val + 0.45 * sv_val - 0.04 * max(0.0, mel_val - 10.6)
                rows.append((ci, u_val, ec2_val, sv_val, mel_val, id_obj))

            feasible = [r for r in rows if r[1] >= target_utmos - 0.005]
            if feasible:
                pick = max(feasible, key=lambda r: r[5])
            else:
                pick = max(rows, key=lambda r: r[1] + 0.48 * r[5])
            best = dict(cands[pick[0]])
            tr, hc, wl, sr = grid[pick[0]]
            if verbose:
                r0 = rows[0]
                print(
                    f"  [Stage 3.5 Pareto ({len(eval_targets)} clips)] grid=({tr:.2f},{hc:.2f},{wl:.2f},{sr:.2f}) "
                    f"utm={r0[1]:.3f}->{pick[1]:.3f} ec2={r0[2]:.4f}->{pick[2]:.4f} sv={r0[3]:.4f}->{pick[3]:.4f} mel={pick[4]:.2f}",
                    flush=True,
                )

            # Quick F0 check if blended away from raw
            if pick[0] > 0 and "f0Hz" in best:
                f0_tgts = (cal_targets or eval_targets)[:8]
                cal_dir = td_p / "_f0"
                cal_dir.mkdir(parents=True, exist_ok=True)
                daemon.clear()
                daemon.plan(
                    [{"id": f"f{ui:02d}", "text": t.text, "body": body_use, "tail": 0.14} for ui, t in enumerate(f0_tgts)]
                )
                daemon.render(
                    cal_dir,
                    [{"stem": f"f_{ui}", "plan_id": f"f{ui:02d}", "profile": best} for ui in range(len(f0_tgts))],
                )
                from tts_losses import extract_praat_profile, load_mono

                ratios = []
                for ui, t in enumerate(f0_tgts):
                    y, sr_w = load_mono(cal_dir / f"f_{ui}.wav")
                    sp = extract_praat_profile(y, sr_w, sex_hint=sex)
                    if sp["f0_median"] > 40.0 and t.praat["f0_median"] > 40.0:
                        ratios.append(float(t.praat["f0_median"]) / float(sp["f0_median"]))
                if ratios:
                    best["f0Hz"] = round(float(np.clip(best["f0Hz"] * float(np.median(ratios)), 62.0, 320.0)), 2)
            return best
    finally:
        if own_daemon and daemon is not None:
            daemon.close()
        if own_utmos and u_scorer is not None:
            u_scorer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Clone a real speaker into a pure-physical CHIMERA Chassis v9-phys VoiceProfile JSON.")
    ap.add_argument("--ref", nargs="+", type=Path, help="Reference WAV files (1..N clips, ~5-20s total)")
    ap.add_argument("--text", nargs="*", help="Transcripts matching --ref (auto-transcribed via Whisper if omitted)")
    ap.add_argument("--manifest", type=Path, help="JSON list of {id, wav, text} entries (alternative to --ref/--text)")
    ap.add_argument("--out", type=Path, required=True, help="Output VoiceProfile JSON path")
    ap.add_argument("--name", type=str, default=None, help="Display name saved in VoiceProfile")
    ap.add_argument("--sex", choices=["male", "female"], default=None, help="Anchor anatomy (auto-detected if omitted)")
    ap.add_argument("--encoder", type=Path, default=None, help="Optional trained PhysicalVoiceEncoder v9 checkpoint for warm-start")
    ap.add_argument("--surrogate", type=Path, default=None, help="Optional trained DifferentiableForwardSurrogate v9 checkpoint for GPU grad-opt warm-start")
    ap.add_argument("--chimera-bin", type=Path, default=REPO_ROOT / "target/release/chimera")
    ap.add_argument("--conformer", type=Path, default=DEFAULT_CONFORMER)
    ap.add_argument("--iters", type=int, default=14)
    ap.add_argument("--stage1-iters", type=int, default=8)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--utmos-floor", type=float, default=4.00)
    ap.add_argument("--utmos-weight", type=float, default=2.8)
    ap.add_argument("--jobs", type=int, default=min(64, _effective_cpus()))
    ap.add_argument("--no-copy-synth", action="store_true", help="Do not lock target F0 contour during Stage 1")
    ap.add_argument("--source-strength", type=float, default=1.0, help="Glottis/wall/posture blend strength (1.0=full)")
    ap.add_argument("--fit-rate", action="store_true", help="Fit speaking rate instead of leaving stock default")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    items: list[tuple[str, Path, str]] = []
    if args.manifest:
        rows = json.loads(args.manifest.read_text())
        for i, r in enumerate(rows):
            items.append((r.get("id", f"u{i:02d}"), Path(r["wav"]), r["text"]))
    elif args.ref:
        texts = args.text if args.text and len(args.text) == len(args.ref) else auto_transcribe(args.ref)
        for i, (p, t) in enumerate(zip(args.ref, texts)):
            items.append((p.stem, p, t))
    else:
        ap.error("provide either --ref or --manifest")

    print(f"Loading ModernTTSLossEngine on CUDA ({len(items)} reference clip(s))...", flush=True)
    engine = ModernTTSLossEngine()
    targets = [engine.prepare_target(uid, wp, txt, sex_hint=args.sex) for uid, wp, txt in items]

    init_prof = None
    extra_profs: list[dict[str, Any]] = []
    if args.surrogate and args.surrogate.exists():
        from predict_profile import predict_profile_from_targets, surrogate_optimize_profile

        init_prof, sdiag = surrogate_optimize_profile(
            args.surrogate, targets, enc_ckpt_path=args.encoder, sex_override=args.sex
        )
        print(f"Warm-started from DifferentiableForwardSurrogate v8 ({args.surrogate.name}: {sdiag})", flush=True)
        if args.encoder and args.encoder.exists():
            extra_profs.append(predict_profile_from_targets(args.encoder, targets, sex_override=args.sex))
    elif args.encoder and args.encoder.exists():
        from predict_profile import predict_profile_from_targets

        init_prof = predict_profile_from_targets(args.encoder, targets, sex_override=args.sex)
        print(f"Warm-started from PhysicalVoiceEncoder ({args.encoder.name})", flush=True)

    best_prof, hist = clone_speaker(
        targets,
        args.chimera_bin,
        engine,
        sex=args.sex,
        name=args.name or args.out.stem,
        init_profile=init_prof,
        extra_init_profiles=extra_profs or None,
        iters=args.iters,
        stage1_iters=args.stage1_iters,
        popsize=args.pop,
        utmos_floor=args.utmos_floor,
        utmos_weight=args.utmos_weight,
        copy_synth_fit=not args.no_copy_synth,
        source_strength=args.source_strength,
        fit_rate=args.fit_rate,
        conformer_path=args.conformer,
        num_jobs=args.jobs,
        seed=args.seed,
        verbose=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(best_prof, indent=2) + "\n")
    hist_path = args.out.with_suffix(".history.json")
    hist_path.write_text(json.dumps(hist, indent=2) + "\n")
    print(f"Saved cloned VoiceProfile -> {args.out} (history -> {hist_path})")


if __name__ == "__main__":
    main()
