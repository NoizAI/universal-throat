#!/usr/bin/env python3
"""Local GPU Pure-Physical Voice Clone Server for CHIMERA GUI (http://127.0.0.1:8767).

Inverts any uploaded or recorded reference voice clip (WAV/MP3/M4A/FLAC/OGG/WebM, 1–60s)
into a 100% pure-physical 87-slot CHIMERA VoiceProfile JSON — zero audio samples stored,
zero neural vocoders — using PhysicalVoiceEncoder + DifferentiableForwardSurrogate Ensemble
(Fast ~2s) with optional real-engine fast-adaptation refinement (Refine ~20s).

Endpoints:
  GET  /health -> {"ok": true, "ready": bool, "device": ..., "encoder": ..., "surrogate": ...}
  POST /clone  -> JSON {audioBase64, filename, mode, sex, name} or raw audio bytes
                  -> {"ok": true, "id", "label", "body", "f0Hz", "accent", "profile", "diag", ...}
  POST /reload -> hot-reload latest encoder/surrogate checkpoints (e.g. when v9-phys lands)
"""
from __future__ import annotations

import argparse
import atexit
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from clone_voice import PersistentRenderDaemon
try:
    from chcv_v7_runtime import CHCVv7CloneRuntime
except Exception:
    CHCVv7CloneRuntime = None  # type: ignore[assignment]
try:
    from chcv8_clone_runtime import (
        CHCV8CloneRuntime,
        CHCV8SpeakerPack,
        DEFAULT_CKPT_PATH as DEFAULT_CHCV8_CKPT,
        DEFAULT_POLISH_PATH as DEFAULT_CHCV8_POLISH,
        DiffECAPA2,
    )
except Exception:
    CHCV8CloneRuntime = None  # type: ignore[assignment]
    CHCV8SpeakerPack = None  # type: ignore[assignment]
    DEFAULT_CHCV8_CKPT = Path("")
    DEFAULT_CHCV8_POLISH = Path("")
    DiffECAPA2 = None  # type: ignore[assignment]
from param_space import all_specs, profile_to_u, u_to_profile
from predict_profile import predict_profile_from_targets, surrogate_optimize_profile
from tts_losses import ModernTTSLossEngine, PersistentUTMOS, _effective_cpus
from wild_clone import (
    DEFAULT_ENCODER_V14,
    DEFAULT_WILD_ENCODER,
    measure_or_load_chimera_calibration,
    wild_clone_voice,
)

DEFAULT_ENCODERS = [
    REPO / "out/hill/voice-clone-v9/encoder_v9.pt",
    REPO / "out/hill/voice-clone-v8/encoder_v8.pt",
]
DEFAULT_SURROGATES = [
    REPO / "out/hill/voice-clone-v9/surrogate_v9.pt",
    REPO / "out/hill/voice-clone-v8/surrogate_v8.pt",
]
DEFAULT_WILD_ENCODERS = [
    DEFAULT_WILD_ENCODER,
]
CHIMERA_BIN = REPO / "target/release/chimera"
DEFAULT_CONFORMER = REPO / "web/public/data/prosody-en.chcf.gz"
CHCV8_PACK_DIR = Path(os.environ.get("UT_VOICE_STORE", "/tmp/ut_api_voices")) / "chcv8_packs"
CHCV8_TTA_ANCHORS = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "These days a chicken leg is a rare dish.",
]
CHCV8_TTA_ANCHORS_V20 = CHCV8_TTA_ANCHORS + [
    "A large size in stockings is hard to sell.",
    "Two blue fish swam in the tank.",
    "Rice is often served in round bowls.",
]


def pick_existing(explicit: str, candidates: list[Path]) -> Path | None:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    for c in candidates:
        if c.exists():
            return c
    return None


def decode_to_48k_mono_wav(raw_bytes: bytes, filename: str, dst_wav: Path) -> float:
    """Decode arbitrary browser audio (WAV/MP3/M4A/FLAC/OGG/WebM) into 48 kHz mono float WAV."""
    suffix = Path(filename or "clip.wav").suffix.lower() or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(raw_bytes)
        in_path = Path(tf.name)
    try:
        x: np.ndarray | None = None
        sr = 48000
        if suffix in (".wav", ".flac", ".ogg"):
            try:
                data, sr0 = sf.read(str(in_path), dtype="float32")
                if data.ndim > 1:
                    data = data.mean(axis=1)
                x, sr = data, int(sr0)
            except Exception:
                x = None
        if x is None or sr != 48000:
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(in_path),
                    "-ac", "1", "-ar", "48000", "-c:a", "pcm_f32le",
                    str(dst_wav),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0 or not dst_wav.exists():
                raise ValueError(f"Unsupported or unreadable audio ({proc.stderr.strip()[:200]})")
            x, sr = sf.read(str(dst_wav), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)

        # Trim only leading/trailing dead silence and keep up to 45s for wild speech-island VAD
        if len(x) < int(0.35 * sr):
            raise ValueError("Audio clip is too short (< 0.35 s); please provide 2–15 s of speech.")
        frame = 480
        n_fr = len(x) // frame
        if n_fr > 4:
            rms = np.sqrt(np.mean(x[: n_fr * frame].reshape(n_fr, frame) ** 2, axis=1) + 1e-12)
            thr = float(np.percentile(rms, 95)) * 0.025
            active = np.where(rms >= thr)[0]
            if len(active) > 2:
                i0 = max(0, (int(active[0]) - 2) * frame)
                i1 = min(len(x), (int(active[-1]) + 3) * frame)
                if i1 - i0 >= int(0.35 * sr):
                    x = x[i0:i1]
        max_n = int(45.0 * sr)
        if len(x) > max_n:
            x = x[:max_n]
        pk = float(np.max(np.abs(x)) + 1e-9)
        if pk < 1e-4:
            raise ValueError("Audio clip appears silent; please check the recording or file.")
        if pk > 0.98:
            x = x * (0.95 / pk)
        sf.write(str(dst_wav), x.astype(np.float32), sr)
        return float(len(x) / sr)
    finally:
        try:
            in_path.unlink(missing_ok=True)
        except OSError:
            pass


def apply_v9_phys_guardrails(prof: dict[str, Any]) -> dict[str, Any]:
    """Preserve Wave 3.2b (75d1088) crisp GCI & natural bandwidths when cloning with v8 surrogate."""
    p = dict(prof)
    p.pop("rate", None)
    # Guard against GCI blunting & HF over-muffling
    if isinstance(p.get("zipperWedgeMs"), (int, float)):
        p["zipperWedgeMs"] = round(float(min(max(p["zipperWedgeMs"], 0.12), 0.28)), 5)
    if isinstance(p.get("returnFilletMs"), (int, float)):
        p["returnFilletMs"] = round(float(min(max(p["returnFilletMs"], 0.045), 0.13)), 5)
    if isinstance(p.get("oralMucosa"), (int, float)):
        p["oralMucosa"] = round(float(min(max(p["oralMucosa"], 0.0), 0.22)), 5)
    if isinstance(p.get("openAspLow"), (int, float)):
        p["openAspLow"] = round(float(min(max(p["openAspLow"], 0.0), 0.30)), 5)
    if isinstance(p.get("openAspiration"), (int, float)):
        p["openAspiration"] = round(float(min(max(p["openAspiration"], 0.0), 1.40)), 5)
    if isinstance(p.get("jitterFloor"), (int, float)):
        p["jitterFloor"] = round(float(min(max(p["jitterFloor"], 0.0), 0.0025)), 5)
    if isinstance(p.get("shimmerFloor"), (int, float)):
        p["shimmerFloor"] = round(float(min(max(p["shimmerFloor"], 0.0), 0.015)), 5)
    # Keep Wave 3.2b 3D finite-head baffle & concave opening in natural range
    if isinstance(p.get("lipBaffle"), (int, float)):
        p["lipBaffle"] = round(float(min(max(p["lipBaffle"], 0.52), 0.88)), 5)
    if isinstance(p.get("openSkew"), (int, float)):
        p["openSkew"] = round(float(min(max(p["openSkew"], 1.15), 1.62)), 5)
    if isinstance(p.get("vowelTbXx"), (int, float)):
        p["vowelTbXx"] = round(float(min(max(p["vowelTbXx"], 0.86), 1.18)), 5)
    if isinstance(p.get("vowelTbYy"), (int, float)):
        p["vowelTbYy"] = round(float(min(max(p["vowelTbYy"], 0.86), 1.18)), 5)
    return p


class VoiceCloneServerEngine:
    def __init__(self, enc_path: str = "", surr_path: str = ""):
        self.lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._live_daemon_lock = threading.Lock()
        self._tta_daemon_lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.enc_path: Path | None = None
        self.surr_path: Path | None = None
        self.wild_enc_path: Path | None = None
        self.loss_engine: ModernTTSLossEngine | None = None
        self.daemon: PersistentRenderDaemon | None = None
        self.chcv_daemon: PersistentRenderDaemon | None = None
        self.chcv_live_daemon: PersistentRenderDaemon | None = None
        self.utmos_scorer: PersistentUTMOS | None = None
        self.chcv_v7: Any | None = None
        self.chcv8: Any | None = None
        self.chcv8_packs: dict[str, Any] = {}
        self._diff_ecapa2: Any | None = None
        self._w2v_ctc: Any | None = None
        self.refine_jobs: dict[str, dict[str, Any]] = {}
        self._refine_lock = threading.Lock()
        self.ready = False
        self.load(enc_path, surr_path)

    def close(self) -> None:
        for attr in ("chcv_live_daemon", "chcv_daemon", "daemon", "utmos_scorer"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def load(self, enc_path: str = "", surr_path: str = "") -> None:
        with self.lock:
            self.enc_path = pick_existing(enc_path, DEFAULT_ENCODERS)
            self.surr_path = pick_existing(surr_path, DEFAULT_SURROGATES)
            self.wild_enc_path = pick_existing("", DEFAULT_WILD_ENCODERS)
            if self.loss_engine is None:
                print(f"[VoiceClone Server] Loading acoustic/speaker extractors on {self.device}...", flush=True)
                self.loss_engine = ModernTTSLossEngine(load_wavlm_layers=False)
            conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None
            if CHIMERA_BIN.exists() and self.chcv_daemon is None:
                n_jobs = min(8, max(3, _effective_cpus()))
                print(f"[VoiceClone Server] Starting 48 kHz PersistentRenderDaemons (live + tta, jobs={n_jobs})...", flush=True)
                self.chcv_daemon = PersistentRenderDaemon(CHIMERA_BIN, num_jobs=n_jobs, fs=48000, conformer_path=conf_p)
                self.chcv_live_daemon = PersistentRenderDaemon(CHIMERA_BIN, num_jobs=4, fs=48000, conformer_path=conf_p)
            if self.chcv8 is None and CHCV8CloneRuntime is not None and self.loss_engine is not None:
                if DEFAULT_CHCV8_CKPT.exists() and self.loss_engine.sim_o_model is not None and self.loss_engine.ecapa2_model is not None:
                    try:
                        self.chcv8 = CHCV8CloneRuntime(
                            ckpt_path=DEFAULT_CHCV8_CKPT,
                            polish_path=DEFAULT_CHCV8_POLISH if DEFAULT_CHCV8_POLISH.exists() else None,
                            sv_model=self.loss_engine.sim_o_model,
                            ecapa2_model=self.loss_engine.ecapa2_model,
                            device=self.device,
                            bass_cap=0.0,
                            sub260_ratio_cap=0.85,
                        )
                        CHCV8_PACK_DIR.mkdir(parents=True, exist_ok=True)
                        for p in sorted(CHCV8_PACK_DIR.glob("*.chcv8.pt")):
                            try:
                                vid = p.name.removesuffix(".chcv8.pt")
                                sd = torch.load(str(p), map_location="cpu", weights_only=False)
                                self.chcv8_packs[vid] = CHCV8SpeakerPack.from_state_dict(sd, self.chcv8.device)
                            except Exception:
                                pass
                        print(
                            f"[VoiceClone Server] CHCV8 ready: {self.chcv8.arch_name} (loaded {len(self.chcv8_packs)} saved packs)",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"[VoiceClone Server] CHCV8 unavailable ({exc}); continuing with legacy/physical.", flush=True)
                        self.chcv8 = None
            if self.chcv8 is None:
                if CHIMERA_BIN.exists() and self.daemon is None:
                    n_jobs = min(14, max(4, _effective_cpus()))
                    print(f"[VoiceClone Server] Warming legacy 24 kHz daemon(jobs={n_jobs})...", flush=True)
                    measure_or_load_chimera_calibration(CHIMERA_BIN, conf_p)
                    self.daemon = PersistentRenderDaemon(CHIMERA_BIN, num_jobs=n_jobs, fs=24000, conformer_path=conf_p)
                if self.utmos_scorer is None:
                    try:
                        self.utmos_scorer = PersistentUTMOS()
                    except Exception as exc:
                        print(f"[VoiceClone Server] PersistentUTMOS unavailable ({exc}); continuing without UTMOS guard.", flush=True)
                        self.utmos_scorer = None
            if self.chcv_v7 is None and self.chcv8 is None and CHCVv7CloneRuntime is not None and self.loss_engine is not None:
                if self.loss_engine.sim_o_model is not None and self.loss_engine.ecapa2_model is not None:
                    try:
                        self.chcv_v7 = CHCVv7CloneRuntime(
                            self.loss_engine.sim_o_model,
                            self.loss_engine.ecapa2_model,
                            device=self.device,
                        )
                    except Exception as exc:
                        print(f"[VoiceClone Server] CHCV-v7 unavailable ({exc}); continuing pure-physical.", flush=True)
                        self.chcv_v7 = None
            self.ready = CHIMERA_BIN.exists() or self.chcv8 is not None or self.enc_path is not None or self.surr_path is not None or self.wild_enc_path is not None
            print(
                f"[VoiceClone Server] Ready={self.ready} device={self.device} chcv8={self.chcv8 is not None} "
                f"chcvV7={bool(self.chcv_v7 and self.chcv_v7.ready)} "
                f"encoder={self.enc_path} wild_encoder={self.wild_enc_path} surrogate={self.surr_path}",
                flush=True,
            )

    def _ensure_tta_models(self) -> tuple[Any, Any]:
        if self._diff_ecapa2 is None:
            assert self.loss_engine is not None and self.loss_engine.ecapa2_model is not None
            self._diff_ecapa2 = DiffECAPA2(self.loss_engine.ecapa2_model).to(self.chcv8.device).eval()
        if self._w2v_ctc is None:
            from transformers import AutoModelForCTC
            self._w2v_ctc = AutoModelForCTC.from_pretrained(
                "facebook/wav2vec2-lv-60-espeak-cv-ft", local_files_only=True
            ).to(device=self.chcv8.device, dtype=torch.bfloat16).eval()
            for p in self._w2v_ctc.parameters():
                p.requires_grad_(False)
        return self._diff_ecapa2, self._w2v_ctc

    def _render_chcv8_carriers_batch_48k(
        self,
        texts: list[str],
        sex: str,
        f0_hz: float | None = None,
        f0_gain: float | None = None,
        rate: float | None = None,
        emotion: str | None = None,
        emotion_intensity: float = 1.0,
        use_live_daemon: bool = False,
    ) -> list[np.ndarray]:
        if use_live_daemon and self.chcv_live_daemon is not None:
            chcv_daemon = self.chcv_live_daemon
            dlock = self._live_daemon_lock
        else:
            chcv_daemon = self.chcv_daemon or self.daemon
            dlock = self._tta_daemon_lock
        if chcv_daemon is None:
            raise RuntimeError("CHIMERA 48 kHz render daemon unavailable")
        body_mix = {"female": 1.0, "child": 0.0} if sex == "female" else {"female": 0.0, "child": 0.0}
        emo_int = max(0.0, min(1.5, float(emotion_intensity)))
        emo_active = emotion is not None and emotion != "neutral" and emo_int > 1e-4
        rate_base = 1.06 if (self.chcv8 is not None and getattr(self.chcv8, "is_apex_v2_gen16", False)) else 1.02
        with tempfile.TemporaryDirectory(prefix="chimera_chcv8_car_") as td:
            td_p = Path(td)
            prof_str: str | None = None
            if f0_gain is not None and abs(float(f0_gain) - 1.0) > 1e-3:
                f0_prof = float(f0_hz) if (f0_hz is not None and f0_hz > 40.0) else (195.0 if sex == "female" else 118.0)
                prof_p = td_p / "cal_profile.json"
                prof_p.write_text(json.dumps({
                    "base": body_mix,
                    "f0Hz": round(f0_prof, 2),
                    "f0Gain": round(max(0.70, min(1.30, float(f0_gain))), 3),
                }))
                prof_str = str(prof_p)
            plans: list[dict[str, Any]] = []
            jobs: list[dict[str, Any]] = []
            for idx, txt in enumerate(texts):
                pid = f"c8_{idx}"
                plan_item: dict[str, Any] = {"id": pid, "text": txt, "body": body_mix}
                if f0_hz is not None and f0_hz > 40.0:
                    plan_item["f0_hz"] = float(f0_hz)
                if rate is not None and abs(float(rate) - 1.0) > 1e-3:
                    plan_item["rate"] = round(rate_base * max(0.5, min(1.8, float(rate))), 4)
                if prof_str is not None:
                    plan_item["profile"] = prof_str
                if emo_active:
                    plan_item["emotion"] = emotion
                    plan_item["emotion_intensity"] = emo_int
                job: dict[str, Any] = {"stem": f"carrier_{idx}", "plan_id": pid}
                if prof_str is not None:
                    job["profile"] = prof_str
                if emo_active:
                    job["emotion"] = emotion
                    job["emotion_intensity"] = emo_int
                plans.append(plan_item)
                jobs.append(job)
            with dlock:
                chcv_daemon.plan(plans)
                chcv_daemon.render(td_p, jobs)
            out_wavs: list[np.ndarray] = []
            for idx in range(len(texts)):
                w, sr = sf.read(str(td_p / f"carrier_{idx}.wav"), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                if int(sr) != 48000:
                    from scipy.signal import resample_poly
                    w = resample_poly(w, 48000, int(sr)).astype(np.float32)
                out_wavs.append(w.astype(np.float32))
            return out_wavs

    def _render_chcv8_carrier_48k(
        self,
        text: str,
        sex: str,
        f0_hz: float | None = None,
        f0_gain: float | None = None,
        rate: float | None = None,
        emotion: str | None = None,
        emotion_intensity: float = 1.0,
        use_live_daemon: bool = True,
    ) -> np.ndarray:
        return self._render_chcv8_carriers_batch_48k(
            [text],
            sex=sex,
            f0_hz=f0_hz,
            f0_gain=f0_gain,
            rate=rate,
            emotion=emotion,
            emotion_intensity=emotion_intensity,
            use_live_daemon=use_live_daemon,
        )[0]

    def _save_chcv8_pack(self, cid: str, pack: Any) -> None:
        self.chcv8_packs[cid] = pack
        try:
            CHCV8_PACK_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(pack.to_state_dict(), str(CHCV8_PACK_DIR / f"{cid}.chcv8.pt"))
        except Exception:
            pass

    def _run_chcv8_tta(self, cid: str, pack: Any, yield_live: bool = True) -> Any:
        with self._gpu_lock:
            diff_ec2, w2v_ctc = self._ensure_tta_models()
        # Batch all anchors in parallel on the TTA daemon (never blocks live /speak-chcv8!)
        anc_texts = CHCV8_TTA_ANCHORS_V20 if getattr(self.chcv8, "is_apex_v3_gen20", False) else CHCV8_TTA_ANCHORS
        anchors = self._render_chcv8_carriers_batch_48k(
            anc_texts,
            sex=pack.sex,
            f0_hz=pack.f0_prior_hz,
            f0_gain=getattr(pack, "f0_gain", None),
            rate=float(getattr(pack, "rate", 1.0)),
            use_live_daemon=False,
        )
        adapted = self.chcv8.adapt_speaker_latent_tta(
            pack,
            anchors,
            diff_ec2,
            w2v_ctc,
            steps=None,
            step_lock=(self._gpu_lock if yield_live else None),
        )
        self._save_chcv8_pack(cid, adapted)
        return adapted

    def _spawn_async_chcv8_tta(self, cid: str, pack: Any) -> None:
        def _worker() -> None:
            t_start = time.time()
            try:
                adapted = self._run_chcv8_tta(cid, pack, yield_live=True)
                with self._refine_lock:
                    self.refine_jobs[cid] = {
                        "ok": True,
                        "voiceId": cid,
                        "status": "ready",
                        "mode": "tta",
                        "chcvVersion": "chcv8",
                        "simAnchor": float(getattr(adapted, "sim_anchor", 0.0)),
                        "elapsedSec": round(time.time() - t_start, 2),
                    }
                print(f"[VoiceClone Server] CHCV8 async Dual-SV Latent TTA complete for '{cid}' ({time.time()-t_start:.1f}s)", flush=True)
            except Exception as exc:
                print(f"[VoiceClone Server] CHCV8 async TTA failed for '{cid}': {exc}", flush=True)
                with self._refine_lock:
                    self.refine_jobs[cid] = {
                        "ok": False,
                        "voiceId": cid,
                        "status": "error",
                        "mode": "zs",
                        "error": str(exc),
                    }
        threading.Thread(target=_worker, name=f"chcv8-tta-{cid}", daemon=True).start()

    def clone(
        self,
        clips: list[tuple[bytes, str]] | bytes,
        filename: str = "voice.wav",
        mode: str = "refine",
        sex: str = "auto",
        name: str = "",
        async_refine: bool = False,
    ) -> dict[str, Any]:
        if not self.ready or self.loss_engine is None:
            raise RuntimeError("Voice clone checkpoints not loaded")
        t0 = time.time()
        clip_list: list[tuple[bytes, str]] = [(clips, filename)] if isinstance(clips, (bytes, bytearray)) else list(clips)
        clip_list = [(b, fn or f"clip_{i}.wav") for i, (b, fn) in enumerate(clip_list) if b]
        if not clip_list:
            raise ValueError("Empty audio payload")
        clip_list = clip_list[:6]
        first_fn = clip_list[0][1]
        clean_stem = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff ]+", "", (name or Path(first_fn).stem)).strip()[:28] or "Custom"
        sex_hint = sex if sex in ("male", "female") else None
        mode_norm = "fast" if mode == "fast" else "refine"
        conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None

        td_p = Path(tempfile.mkdtemp(prefix="chimera_gui_clone_"))
        keep_td_for_async = False
        try:
            wav_paths: list[Path] = []
            dur_sec = 0.0
            for ci, (raw_b, fn_i) in enumerate(clip_list):
                wp = td_p / f"ref_{ci}_48k.wav"
                dur_sec += decode_to_48k_mono_wav(raw_b, fn_i, wp)
                wav_paths.append(wp)

            chcv_voice_id: str | None = None
            chcv_daemon = self.chcv_daemon or self.daemon
            slug = re.sub(r"[^a-z0-9]+", "_", clean_stem.lower()).strip("_") or "voice"
            cid = f"custom_{slug}_{int(time.time()) % 100000}"

            if self.chcv8 is not None:
                # Direct fast CHCV8 enrollment (~1s ZS; optional sync/async 20-step Dual-SV Latent + Micro-Adapter TTA) —
                # bypasses legacy v9 200-step physical surrogate optimization completely.
                ref_wavs = [sf.read(str(wp), dtype="float32") for wp in wav_paths]
                do_async_tta = bool(mode_norm == "refine" and async_refine)
                with self._gpu_lock:
                    pack = self.chcv8.enroll_speaker(ref_wavs, name=clean_stem)
                if sex_hint in ("male", "female"):
                    pack.sex = sex_hint
                det_sex = pack.sex
                f0_out = float(pack.f0_prior_hz)
                f0_gain_out = float(getattr(pack, "f0_gain", 1.0))
                accent_out = 0.22
                rate_out = float(getattr(pack, "rate", 1.0))
                if mode_norm == "refine" and not do_async_tta and chcv_daemon is not None:
                    pack = self._run_chcv8_tta(cid, pack, yield_live=True)
                else:
                    self._save_chcv8_pack(cid, pack)
                chcv_voice_id = cid
                prof = {
                    "base": {"female": 1.0 if det_sex == "female" else 0.0, "child": 0.0},
                    "f0Hz": round(f0_out, 2),
                    "f0Gain": round(f0_gain_out, 3),
                    "accent": accent_out,
                    "name": clean_stem,
                }
                diag = {
                    "sex": det_sex,
                    "f0Hz": round(f0_out, 2),
                    "f0Gain": round(f0_gain_out, 3),
                    "method": "chcv8-direct",
                    "chcv8": True,
                    "chcvV7": True,
                    "chcvVersion": "chcv8",
                    "chcvArch": self.chcv8.arch_name,
                    "chcvMode": "tta" if pack.tta_adapted else "zs",
                }
                if do_async_tta and chcv_daemon is not None:
                    diag["chcvRefining"] = True
                    with self._refine_lock:
                        self.refine_jobs[cid] = {
                            "ok": True,
                            "voiceId": cid,
                            "status": "refining",
                            "mode": "zs",
                            "chcvVersion": "chcv8",
                            "startedAt": time.time(),
                        }
                    self._spawn_async_chcv8_tta(cid, pack)
            else:
                with self.lock:
                    # Legacy fallback checkpoints when CHCV8 weights are absent
                    self.wild_enc_path = pick_existing("", DEFAULT_WILD_ENCODERS)
                    self.surr_path = pick_existing("", DEFAULT_SURROGATES)
                    if CHIMERA_BIN.exists() and self.daemon is not None:
                        phys_mode = "fast" if async_refine else mode_norm
                        prof, diag = wild_clone_voice(
                            wav_paths if len(wav_paths) > 1 else wav_paths[0],
                            self.loss_engine,
                            CHIMERA_BIN,
                            mode=phys_mode,
                            sex_hint=sex_hint,
                            name=clean_stem,
                            enc_ckpt_path=self.enc_path,
                            surr_ckpt_path=self.surr_path,
                            wild_enc_path=self.wild_enc_path,
                            daemon=self.daemon,
                            utmos_scorer=self.utmos_scorer,
                            conformer_path=conf_p,
                        )
                        det_sex = str(diag.get("sex", sex_hint or "female"))
                    else:
                        targets = [
                            self.loss_engine.prepare_target(f"{clean_stem}_{ci}", wp, "", sex_hint=sex_hint)
                            for ci, wp in enumerate(wav_paths)
                        ]
                        praat = getattr(targets[0], "praat", None) or {}
                        f0_med = float(praat.get("f0_med", praat.get("f0_median", 0.0)) or 0.0)
                        det_sex = sex_hint or (str(praat["sex"]) if praat.get("sex") in ("male", "female") else ("male" if 0 < f0_med < 155.0 else "female"))
                        diag = {"clipCount": len(wav_paths)}
                        if self.surr_path is not None and self.surr_path.exists():
                            prof, diag = surrogate_optimize_profile(
                                self.surr_path,
                                targets,
                                enc_ckpt_path=self.enc_path,
                                sex_override=det_sex,
                                name=clean_stem,
                                steps=200,
                                n_restarts=8,
                            )
                        elif self.enc_path is not None and self.enc_path.exists():
                            prof = predict_profile_from_targets(
                                self.enc_path, targets, sex_override=det_sex, name=clean_stem
                            )
                        else:
                            raise RuntimeError("No encoder or surrogate checkpoint available")
                        prof = apply_v9_phys_guardrails(prof)

                f0_out = float(prof.get("f0Hz", diag.get("f0Hz", 118.0 if det_sex == "male" else 195.0)))
                accent_out = float(prof.get("accent", 0.22))
                rate_out = float(diag.get("speakingRate", 0.86))
                if self.chcv_v7 is not None and self.chcv_v7.ready and chcv_daemon is not None:
                    try:
                        f0_g = float(prof.get("f0Gain", 0.95))
                        rt_c = float(np.clip(rate_out, 0.88, 1.08 if f0_out < 100.0 else 1.14))
                        do_async_tz = bool(mode_norm == "refine" and async_refine)
                        with self.lock:
                            pack = self.chcv_v7.enroll_speaker(
                                cid,
                                wav_paths,
                                chcv_daemon,
                                sex=det_sex,
                                f0_hz=f0_out,
                                f0_gain=f0_g,
                                rate=rt_c,
                                run_tz=(mode_norm == "refine" and not do_async_tz),
                                tz_steps=55,
                                phys_prof=prof,
                            )
                        chcv_voice_id = cid
                        diag["chcvV7"] = True
                        diag["chcvVersion"] = getattr(self.chcv_v7, "version", "v8")
                        diag["chcvMode"] = pack.get("mode", "zs")
                        diag["chcvAnchorSim"] = pack.get("sim_anchor", 0.0)
                        if do_async_tz:
                            keep_td_for_async = True
                            diag["chcvRefining"] = True
                            with self._refine_lock:
                                self.refine_jobs[cid] = {
                                    "ok": True,
                                    "voiceId": cid,
                                    "status": "refining",
                                    "mode": "zs",
                                    "simAnchor": pack.get("sim_anchor", 0.0),
                                    "startedAt": time.time(),
                                }
                            self._spawn_async_tz(cid, wav_paths, td_p, det_sex, f0_out, f0_g, rt_c, prof)
                    except Exception as exc:
                        print(f"[VoiceClone Server] CHCV enrollment failed ({exc}); keeping physical profile.", flush=True)
        finally:
            if not keep_td_for_async:
                shutil.rmtree(td_p, ignore_errors=True)

        elapsed = round(time.time() - t0, 2)
        diag["elapsedSec"] = elapsed
        diag["clipCount"] = len(clip_list)
        clip_tag = f" · {len(clip_list)} clips" if len(clip_list) > 1 else ""
        label = f"{clean_stem} · {det_sex[0].upper()} ~{round(f0_out)} Hz{clip_tag}"
        return {
            "ok": True,
            "id": cid,
            "chcvVoiceId": chcv_voice_id,
            "chcvRefining": bool(diag.get("chcvRefining", False)),
            "label": label,
            "body": det_sex,
            "f0Hz": round(f0_out, 2),
            "accent": round(accent_out, 3),
            "speakingRate": round(rate_out, 2),
            "clipCount": len(clip_list),
            "durationSec": round(dur_sec, 2),
            "elapsedSec": elapsed,
            "mode": mode_norm,
            "diag": diag,
            "profile": prof,
        }

    def _spawn_async_tz(
        self,
        cid: str,
        wav_paths: list[Path],
        td_p: Path,
        det_sex: str,
        f0_out: float,
        f0_g: float,
        rt_c: float,
        prof: dict[str, Any],
    ) -> None:
        def _worker() -> None:
            t_start = time.time()
            try:
                chcv_daemon = self.chcv_daemon or self.daemon
                if self.chcv_v7 is None or chcv_daemon is None:
                    raise RuntimeError("CHCV runtime unavailable")
                with self.lock:
                    pack2 = self.chcv_v7.enroll_speaker(
                        cid,
                        wav_paths,
                        chcv_daemon,
                        sex=det_sex,
                        f0_hz=f0_out,
                        f0_gain=f0_g,
                        rate=rt_c,
                        run_tz=True,
                        tz_steps=55,
                        phys_prof=prof,
                    )
                with self._refine_lock:
                    self.refine_jobs[cid] = {
                        "ok": True,
                        "voiceId": cid,
                        "status": "ready",
                        "mode": pack2.get("mode", "tz"),
                        "simAnchor": pack2.get("sim_anchor", 0.0),
                        "elapsedSec": round(time.time() - t_start, 2),
                    }
                print(
                    f"[VoiceClone Server] Async TZ upgrade complete for '{cid}' "
                    f"(anchor SIM-o={pack2.get('sim_anchor', 0.0):.4f}, {time.time()-t_start:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[VoiceClone Server] Async TZ upgrade failed for '{cid}': {exc}", flush=True)
                with self._refine_lock:
                    self.refine_jobs[cid] = {
                        "ok": False,
                        "voiceId": cid,
                        "status": "error",
                        "mode": "zs",
                        "error": str(exc),
                    }
            finally:
                shutil.rmtree(td_p, ignore_errors=True)

        th = threading.Thread(target=_worker, name=f"tz-refine-{cid}", daemon=True)
        th.start()

    def get_clone_status(self, voice_id: str) -> dict[str, Any]:
        with self._refine_lock:
            job = self.refine_jobs.get(voice_id)
            if job is not None:
                return dict(job)
        if self.chcv8 is not None and voice_id in self.chcv8_packs:
            pk = self.chcv8_packs[voice_id]
            return {
                "ok": True,
                "voiceId": voice_id,
                "status": "ready",
                "mode": "tta" if pk.tta_adapted else "zs",
                "chcvVersion": "chcv8",
                "simAnchor": float(getattr(pk, "sim_anchor", 0.0)),
            }
        if self.chcv_v7 is not None and voice_id in self.chcv_v7.speakers:
            sp = self.chcv_v7.speakers[voice_id]
            return {
                "ok": True,
                "voiceId": voice_id,
                "status": "ready",
                "mode": sp.get("mode", "zs"),
                "simAnchor": sp.get("sim_anchor", 0.0),
            }
        return {"ok": False, "voiceId": voice_id, "status": "unknown"}

    def delete_chcv8_voice(self, voice_id: str) -> bool:
        removed = self.chcv8_packs.pop(voice_id, None) is not None
        p = CHCV8_PACK_DIR / f"{voice_id}.chcv8.pt"
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
        return removed

    def apply_chcv8_wav(self, voice_id: str, wav_bytes: bytes) -> tuple[bytes, dict[str, Any]]:
        if self.chcv8 is None:
            raise RuntimeError("CHCV8 runtime is not loaded")
        pack = self.chcv8_packs.get(voice_id)
        if pack is None:
            raise KeyError(f"CHCV8 voice '{voice_id}' is not enrolled")
        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(wav_bytes)
            in_p = Path(tf.name)
        try:
            w, sr = sf.read(str(in_p), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if int(sr) != 48000:
                from scipy.signal import resample_poly
                w = resample_poly(w, 48000, int(sr)).astype(np.float32)
            with self._gpu_lock:
                out48 = self.chcv8.apply_wav48(w.astype(np.float32), pack, enabled=True)
            out_p = in_p.with_suffix(".out.wav")
            sf.write(str(out_p), out48, 48000, subtype="PCM_16")
            out_bytes = out_p.read_bytes()
            out_p.unlink(missing_ok=True)
        finally:
            in_p.unlink(missing_ok=True)
        return out_bytes, {
            "voiceId": voice_id,
            "sampleRate": 48000,
            "chcvVersion": "chcv8",
            "chcvArch": self.chcv8.arch_name,
            "mode": "tta" if pack.tta_adapted else "zs",
            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def speak_v7(
        self,
        text: str,
        voice_id: str,
        f0_hz: float | None = None,
        rate: float | None = None,
        use_chcf0003: bool = True,
        quality_mode: str = "auto",
        emotion: str | None = None,
        emotion_intensity: float = 1.0,
    ) -> dict[str, Any]:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Empty text")
        if len(clean_text) > 1200:
            clean_text = clean_text[:1200]
        if self.chcv8 is not None and voice_id in self.chcv8_packs:
            pack = self.chcv8_packs[voice_id]
            t0 = time.perf_counter()
            pack_rate = float(getattr(pack, "rate", 1.0))
            eff_rate = (float(rate) * pack_rate) if (rate is not None and rate > 0.3) else pack_rate
            carrier48 = self._render_chcv8_carrier_48k(
                clean_text,
                sex=pack.sex,
                f0_hz=f0_hz if (f0_hz is not None and f0_hz > 40.0) else pack.f0_prior_hz,
                f0_gain=getattr(pack, "f0_gain", None),
                rate=eff_rate,
                emotion=emotion,
                emotion_intensity=emotion_intensity,
                use_live_daemon=True,
            )
            with self._gpu_lock:
                out48 = self.chcv8.apply_wav48(carrier48, pack, enabled=True)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                out_p = Path(tf.name)
            try:
                sf.write(str(out_p), out48, 48000, subtype="PCM_16")
                wav_bytes = out_p.read_bytes()
            finally:
                out_p.unlink(missing_ok=True)
            return {
                "ok": True,
                "audioBase64": base64.b64encode(wav_bytes).decode("ascii"),
                "voiceId": voice_id,
                "sampleRate": 48000,
                "durationSec": round(len(out48) / 48000.0, 3),
                "chcvVersion": "chcv8",
                "chcvArch": self.chcv8.arch_name,
                "mode": "tta" if pack.tta_adapted else "zs",
                "latencyMs": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        chcv_daemon = self.chcv_daemon or self.daemon
        if self.chcv_v7 is None or not self.chcv_v7.ready or chcv_daemon is None:
            raise RuntimeError("CHCV voice cloning runtime is not loaded or voiceId not enrolled")
        qmode = "zs" if str(quality_mode).lower() == "zs" else "auto"
        with self.lock:
            wav_bytes, meta = self.chcv_v7.synthesize_text(
                clean_text,
                voice_id,
                chcv_daemon,
                f0_hz=f0_hz,
                rate=rate,
                use_chcf0003=use_chcf0003,
                quality_mode=qmode,
            )
        return {
            "ok": True,
            "audioBase64": base64.b64encode(wav_bytes).decode("ascii"),
            **meta,
        }


def make_handler(engine: VoiceCloneServerEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, obj: dict[str, Any]):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/")
            if path in ("", "/health"):
                self._send(200, {
                    "ok": True,
                    "ready": engine.ready,
                    "device": engine.device,
                    "encoder": engine.enc_path.name if engine.enc_path else None,
                    "wildEncoder": engine.wild_enc_path.name if engine.wild_enc_path else None,
                    "surrogate": engine.surr_path.name if engine.surr_path else None,
                    "surrogateV10": "surrogate_v10_bm.pt" if (REPO / "out/hill/voice-clone-v9/surrogate_v10_bm.pt").exists() else None,
                    "surrogateV11": "surrogate_v11_wide.pt" if (REPO / "out/hill/voice-clone-v9/surrogate_v11_wide.pt").exists() else None,
                    "surrogateV12": "surrogate_v12.pt" if (REPO / "out/hill/voice-clone-v9/surrogate_v12.pt").exists() else None,
                    "surrogateV13": "surrogate_v13.pt" if (REPO / "out/hill/voice-clone-v9/surrogate_v13.pt").exists() else None,
                    "surrogateV14": "surrogate_v14_simo.pt" if (REPO / "out/hill/voice-clone-v9/surrogate_v14_simo.pt").exists() else None,
                    "encoderV14": "encoder_v14_simo.pt" if DEFAULT_ENCODER_V14.exists() else None,
                    "speakerSimModel": "WavLM-Large-ECAPA-SV (Seed-TTS-Eval SIM-o)" if (engine.loss_engine is not None and engine.loss_engine.sim_o_model is not None) else "ECAPA2",
                    "vowelPhoneShift": (REPO / "tools/voice-clone/vowel_jacobian_cal_v2.json").exists() or (REPO / "tools/voice-clone/vowel_jacobian_cal.json").exists(),
                    "hasRefine": CHIMERA_BIN.exists(),
                    "chcv8": engine.chcv8 is not None,
                    "chcv8Arch": engine.chcv8.arch_name if engine.chcv8 is not None else None,
                    "chcv8Voices": sorted(engine.chcv8_packs.keys()),
                    "chcvV7": bool(engine.chcv8 is not None or (engine.chcv_v7 and engine.chcv_v7.ready)),
                    "chcvVersion": "chcv8" if engine.chcv8 is not None else (getattr(engine.chcv_v7, "version", None) if (engine.chcv_v7 and engine.chcv_v7.ready) else None),
                    "chcf0003": bool(engine.chcv_v7 and engine.chcv_v7.fe_mod is not None),
                    "chcvVoices": sorted(set(engine.chcv8_packs.keys()) | (set(engine.chcv_v7.speakers.keys()) if (engine.chcv_v7 and engine.chcv_v7.ready) else set())),
                    "chcvDaemonFs": 48000 if engine.chcv_daemon is not None else 24000,
                })
            elif path == "/clone-status":
                qs = urllib.parse.parse_qs(parsed.query)
                vid = (qs.get("voiceId", [""])[0] or "").strip()
                if not vid:
                    self._send(400, {"ok": False, "error": "Missing voiceId"})
                    return
                self._send(200, engine.get_clone_status(vid))
            else:
                self._send(404, {"error": f"not found: {parsed.path}"})

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 64 * 1024 * 1024:
                    self._send(413, {"ok": False, "error": "Audio payload too large (>64 MB)"})
                    return
                raw = self.rfile.read(n) if n > 0 else b""
                if path == "/reload":
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    engine.load(req.get("encoder", ""), req.get("surrogate", ""))
                    self._send(200, {"ok": True, "ready": engine.ready, "chcvV7": bool(engine.chcv_v7 and engine.chcv_v7.ready)})
                    return
                if path in ("/speak-v7", "/speak-chcv8"):
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    vid = str(req.get("voiceId", "")).strip()
                    txt = str(req.get("text", "")).strip()
                    f0_v = req.get("f0Hz")
                    rt_v = req.get("rate")
                    emo_v = req.get("emotion")
                    emo_int = req.get("emotionIntensity", 1.0)
                    res = engine.speak_v7(
                        txt,
                        vid,
                        f0_hz=float(f0_v) if isinstance(f0_v, (int, float)) else None,
                        rate=float(rt_v) if isinstance(rt_v, (int, float)) else None,
                        use_chcf0003=bool(req.get("useChcf0003", True)),
                        quality_mode=str(req.get("qualityMode", "auto")),
                        emotion=str(emo_v) if isinstance(emo_v, str) else None,
                        emotion_intensity=float(emo_int) if isinstance(emo_int, (int, float)) else 1.0,
                    )
                    self._send(200, res)
                    return
                if path == "/apply-chcv8":
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    qs = urllib.parse.parse_qs(parsed.query)
                    if "application/json" in ctype:
                        req = json.loads(raw.decode("utf-8")) if raw else {}
                        vid = str(req.get("voiceId", "")).strip()
                        b64 = str(req.get("audioBase64", ""))
                        wav_in = base64.b64decode(b64) if b64 else b""
                    else:
                        vid = (qs.get("voiceId", [""])[0] or "").strip()
                        wav_in = raw
                    if not vid or not wav_in:
                        self._send(400, {"ok": False, "error": "Missing voiceId or audio payload"})
                        return
                    try:
                        wav_out, meta = engine.apply_chcv8_wav(vid, wav_in)
                    except KeyError as ke:
                        self._send(404, {"ok": False, "error": str(ke)})
                        return
                    if "application/json" in ctype:
                        self._send(200, {"ok": True, "audioBase64": base64.b64encode(wav_out).decode("ascii"), **meta})
                    else:
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/wav")
                        self.send_header("Content-Length", str(len(wav_out)))
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("X-Voice-Clone-Engine", "chcv8-gen16-apexv2" if getattr(engine.chcv8, "is_apex_v2_gen16", False) else "chcv8-gen15-apex")
                        self.send_header("X-Chcv8-Mode", str(meta.get("mode", "zs")))
                        self.end_headers()
                        self.wfile.write(wav_out)
                    return
                if path == "/delete-voice":
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    vid = str(req.get("voiceId", "")).strip()
                    self._send(200, {"ok": True, "deleted": engine.delete_chcv8_voice(vid), "voiceId": vid})
                    return
                if path != "/clone":
                    self._send(404, {"ok": False, "error": f"unknown endpoint: {path}"})
                    return

                ctype = (self.headers.get("Content-Type") or "").lower()
                qs = urllib.parse.parse_qs(parsed.query)
                clips_payload: list[tuple[bytes, str]] = []
                if "application/json" in ctype:
                    req = json.loads(raw.decode("utf-8"))
                    if isinstance(req.get("clips"), list) and req["clips"]:
                        for idx_c, item in enumerate(req["clips"][:6]):
                            if not isinstance(item, dict):
                                continue
                            b64 = str(item.get("audioBase64", ""))
                            if "," in b64:
                                b64 = b64.split(",", 1)[1]
                            if b64:
                                clips_payload.append((base64.b64decode(b64), str(item.get("filename", f"clip_{idx_c}.wav"))))
                    else:
                        b64 = str(req.get("audioBase64", ""))
                        if "," in b64:
                            b64 = b64.split(",", 1)[1]
                        if b64:
                            clips_payload.append((base64.b64decode(b64), str(req.get("filename", "voice.wav"))))
                    mode = str(req.get("mode", "refine"))
                    sex = str(req.get("sex", "auto"))
                    name = str(req.get("name", ""))
                    async_refine = bool(req.get("asyncRefine", False))
                else:
                    if raw:
                        clips_payload.append((raw, qs.get("filename", ["voice.wav"])[0]))
                    mode = qs.get("mode", ["refine"])[0]
                    sex = qs.get("sex", ["auto"])[0]
                    name = qs.get("name", [""])[0]
                    async_refine = qs.get("asyncRefine", ["0"])[0].lower() in ("1", "true", "yes")

                if not clips_payload:
                    self._send(400, {"ok": False, "error": "Empty audio payload"})
                    return
                res = engine.clone(clips_payload, mode=mode, sex=sex, name=name, async_refine=async_refine)
                self._send(200, res)
            except ValueError as e:
                self._send(400, {"ok": False, "error": str(e)})
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send(500, {"ok": False, "error": str(e)})

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser(description="CHIMERA Local GPU Pure-Physical Voice Clone Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--encoder", default="")
    ap.add_argument("--surrogate", default="")
    args = ap.parse_args()
    eng = VoiceCloneServerEngine(args.encoder, args.surrogate)
    atexit.register(eng.close)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng))
    print(f"[VoiceClone Server] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        eng.close()


if __name__ == "__main__":
    main()
