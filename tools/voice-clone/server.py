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
DEFAULT_CONFORMER = REPO / "public/data/prosody-en.chcf.gz"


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
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.enc_path: Path | None = None
        self.surr_path: Path | None = None
        self.wild_enc_path: Path | None = None
        self.loss_engine: ModernTTSLossEngine | None = None
        self.daemon: PersistentRenderDaemon | None = None
        self.utmos_scorer: PersistentUTMOS | None = None
        self.ready = False
        self.load(enc_path, surr_path)

    def close(self) -> None:
        if self.daemon is not None:
            try:
                self.daemon.close()
            except Exception:
                pass
            self.daemon = None
        if self.utmos_scorer is not None:
            try:
                self.utmos_scorer.close()
            except Exception:
                pass
            self.utmos_scorer = None

    def load(self, enc_path: str = "", surr_path: str = "") -> None:
        with self.lock:
            self.enc_path = pick_existing(enc_path, DEFAULT_ENCODERS)
            self.surr_path = pick_existing(surr_path, DEFAULT_SURROGATES)
            self.wild_enc_path = pick_existing("", DEFAULT_WILD_ENCODERS)
            if self.loss_engine is None:
                print(f"[VoiceClone Server] Loading acoustic/speaker extractors on {self.device}...", flush=True)
                self.loss_engine = ModernTTSLossEngine(load_wavlm_layers=False)
            conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None
            if CHIMERA_BIN.exists() and self.daemon is None:
                n_jobs = min(14, max(4, _effective_cpus()))
                print(f"[VoiceClone Server] Warming Wave 3.2b anchor & PersistentRenderDaemon(jobs={n_jobs}, fs=24000)...", flush=True)
                measure_or_load_chimera_calibration(CHIMERA_BIN, conf_p)
                self.daemon = PersistentRenderDaemon(CHIMERA_BIN, num_jobs=n_jobs, fs=24000, conformer_path=conf_p)
            if self.utmos_scorer is None:
                try:
                    self.utmos_scorer = PersistentUTMOS()
                except Exception as exc:
                    print(f"[VoiceClone Server] PersistentUTMOS unavailable ({exc}); continuing without UTMOS guard.", flush=True)
                    self.utmos_scorer = None
            self.ready = CHIMERA_BIN.exists() or self.enc_path is not None or self.surr_path is not None or self.wild_enc_path is not None
            print(
                f"[VoiceClone Server] Ready={self.ready} device={self.device} "
                f"encoder={self.enc_path} wild_encoder={self.wild_enc_path} surrogate={self.surr_path}",
                flush=True,
            )

    def clone(
        self,
        clips: list[tuple[bytes, str]] | bytes,
        filename: str = "voice.wav",
        mode: str = "refine",
        sex: str = "auto",
        name: str = "",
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

        with tempfile.TemporaryDirectory(prefix="chimera_gui_clone_") as td:
            td_p = Path(td)
            wav_paths: list[Path] = []
            dur_sec = 0.0
            for ci, (raw_b, fn_i) in enumerate(clip_list):
                wp = td_p / f"ref_{ci}_48k.wav"
                dur_sec += decode_to_48k_mono_wav(raw_b, fn_i, wp)
                wav_paths.append(wp)

            with self.lock:
                # Re-pick legacy fallback checkpoints (v14 surrogate & encoder are auto-loaded by wild_clone_voice)
                self.wild_enc_path = pick_existing("", DEFAULT_WILD_ENCODERS)
                self.surr_path = pick_existing("", DEFAULT_SURROGATES)
                if CHIMERA_BIN.exists() and self.daemon is not None:
                    prof, diag = wild_clone_voice(
                        wav_paths if len(wav_paths) > 1 else wav_paths[0],
                        self.loss_engine,
                        CHIMERA_BIN,
                        mode=mode_norm,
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
        elapsed = round(time.time() - t0, 2)
        diag["elapsedSec"] = elapsed
        diag["clipCount"] = len(clip_list)
        slug = re.sub(r"[^a-z0-9]+", "_", clean_stem.lower()).strip("_") or "voice"
        cid = f"custom_{slug}_{int(time.time()) % 100000}"
        clip_tag = f" · {len(clip_list)} clips" if len(clip_list) > 1 else ""
        label = f"{clean_stem} · {det_sex[0].upper()} ~{round(f0_out)} Hz{clip_tag}"
        return {
            "ok": True,
            "id": cid,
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


def make_handler(engine: VoiceCloneServerEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, obj: dict[str, Any]):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.rstrip("/") in ("", "/health"):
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
                })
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
                    self._send(200, {"ok": True, "ready": engine.ready})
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
                else:
                    if raw:
                        clips_payload.append((raw, qs.get("filename", ["voice.wav"])[0]))
                    mode = qs.get("mode", ["refine"])[0]
                    sex = qs.get("sex", ["auto"])[0]
                    name = qs.get("name", [""])[0]

                if not clips_payload:
                    self._send(400, {"ok": False, "error": "Empty audio payload"})
                    return
                res = engine.clone(clips_payload, mode=mode, sex=sex, name=name)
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
