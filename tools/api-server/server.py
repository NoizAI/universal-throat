#!/usr/bin/env python3
"""Universal Throat — Public HTTP API Server (FastAPI + Persistent Rust FDTD Engine).

Exposes first-principles physical-modeling voice synthesis over clean REST endpoints
with automatic OpenAPI / Swagger UI at /docs:

  GET  /                       -> Redirect to /docs (or JSON discovery if Accept: application/json)
  GET  /health                 -> Engine, Conformer, and Voice-Clone backend health
  GET  /v1/voices              -> List base bodies, sculpted presets, built-in studio clones & custom clones
  GET  /v1/voices/{voice_id}   -> Export portable ~700 B .voice.json anatomical profile
  POST /v1/voices              -> Register/import a custom .voice.json profile
  DELETE /v1/voices/{voice_id} -> Remove a custom registered voice
  POST /v1/voices/clone        -> Pure-physical voice cloning (2-15s audio -> 87-dim .voice.json + voice_id)
  POST /v1/audio/speech        -> OpenAI-compatible TTS (EN/ZH/JA/TR/FI/IPA + bodies + cloned voices)
  POST /v1/audio/sing          -> Physical singing synthesis (lyrics + MIDI melody JSON)
  POST /v1/audio/beatbox       -> Articulatory beatbox synthesis (preset or custom pattern)
  POST /v1/audio/creature      -> Cross-species bestiary synthesis (songbird, seal, alligator, elephant)

Zero audio samples stored in the engine. Zero neural vocoders.
"""
from __future__ import annotations

import argparse
import atexit
import base64
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger("chimera.api")

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BIN = REPO / "target/release/chimera"
DEFAULT_CONFORMER = REPO / "web/public/data/prosody-en.chcf.gz"
DEFAULT_VOICE_STORE = Path(os.environ.get("UT_VOICE_STORE", "/tmp/ut_api_voices"))

BODY_MIX_MAP: dict[str, dict[str, float]] = {
    "male": {"female": 0.0, "child": 0.0},
    "female": {"female": 1.0, "child": 0.0},
    "child": {"female": 0.0, "child": 1.0},
}

ENGINE_PRESETS: dict[str, dict[str, Any]] = {
    "baritone": {"body": "male", "label": "Baritone (sculpted engine preset)"},
    "crisp_tenor": {"body": "male", "label": "Crisp Tenor (sculpted engine preset)"},
    "warm_alto": {"body": "female", "label": "Warm Alto (sculpted engine preset)"},
    "breathy_soprano": {"body": "female", "label": "Breathy Soprano (sculpted engine preset)"},
    "nasal_narrator": {"body": "male", "label": "Nasal Narrator (sculpted engine preset)"},
}

# Friendly OpenAI TTS voice aliases so existing OpenAI SDK callers work seamlessly
OPENAI_VOICE_ALIASES: dict[str, str] = {
    "alloy": "female",
    "echo": "male",
    "fable": "mf",
    "onyx": "ml",
    "nova": "fa",
    "shimmer": "fc",
    "ash": "mh",
    "sage": "fi",
    "coral": "female",
    "default": "fa",
}

BEAT_PRESET_NAMES = [
    "Boots and cats",
    "Four on the floor",
    "Breakbeat",
    "Rimshot shuffle",
    "Inward snare",
    "Clicks and pops",
    "Hum bass",
]

CREATURE_SPECIES = {
    "songbird": "Two-voice Gardner-Mindlin avian syrinx + OEC + beak",
    "seal": "Pinniped vocal tract & resonant calls",
    "alligator": "Reptilian low-frequency subglottal/tract bellows",
    "elephant": "Long nasal trunk tube with lip-reed trumpet",
    "wolf": "Canine vocal tract with rounded howl lips & growl chaos",
    "cat": "Feline vocal tract with vowel glides, 26 Hz purr & hiss",
    "elk": "Dual-source laryngeal roar + supraglottal whistle bugle",
    "frog": "Amphibian buccal cavity + inflatable radiating vocal sac",
}

MIME_BY_FORMAT = {
    "wav": "audio/wav",
    "wav_float": "audio/wav",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
}


def load_studio_presets_from_ts(ts_path: Path) -> dict[str, dict[str, Any]]:
    """Extract built-in studio cloned profiles + curated Mandarin profiles from src/ui/voicePresets.ts with zero Node deps."""
    if not ts_path.exists():
        return {}
    text = ts_path.read_text(encoding="utf-8")
    out: dict[str, dict[str, Any]] = {}
    for const_name, source_tag in (
        ("CLONED_VOICE_PRESETS", "builtin_clone"),
        ("MANDARIN_VOICE_PRESETS", "builtin_zh"),
        ("JAPANESE_VOICE_PRESETS", "builtin_ja"),
    ):
        m = re.search(rf"export const {const_name}[^=]*=\s*(\[[\s\S]*?\n\]);", text)
        if not m:
            continue
        raw = m.group(1)
        # Strip line comments, quote unquoted JS object keys, and remove trailing commas
        raw = re.sub(r"//[^\n]*", "", raw)
        raw = re.sub(r'([{\[,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', raw)
        raw = re.sub(r",\s*([}\]])", r"\1", raw)
        try:
            items = json.loads(raw)
        except Exception:
            continue
        for it in items:
            vid = str(it.get("id", "")).strip().lower()
            if not vid or not isinstance(it.get("profile"), dict):
                continue
            out[vid] = {
                "id": vid,
                "label": str(it.get("label", vid)),
                "body": str(it.get("body", "male")),
                "f0Hz": it.get("f0Hz"),
                "accent": it.get("accent"),
                "profile": it["profile"],
                "source": source_tag,
            }
    return out


def normalize_profile_base(profile: dict[str, Any], fallback_body: str = "male") -> tuple[dict[str, Any], dict[str, float], str]:
    """Ensure VoiceProfile.base is a valid BodyMix dict for Rust serde, and return (clean_profile, mix, body_name)."""
    p = dict(profile)
    base = p.get("base")
    if isinstance(base, str):
        bname = base.lower() if base.lower() in BODY_MIX_MAP else fallback_body
        mix = dict(BODY_MIX_MAP[bname])
        p["base"] = mix
        return p, mix, bname
    if isinstance(base, dict) and ("female" in base or "child" in base):
        f = float(base.get("female", 0.0))
        c = float(base.get("child", 0.0))
        mix = {"female": max(0.0, min(1.0, f)), "child": max(0.0, min(1.0, c))}
        bname = "child" if c >= 0.5 else ("female" if f >= 0.5 else "male")
        p["base"] = mix
        return p, mix, bname
    bname = fallback_body if fallback_body in BODY_MIX_MAP else "male"
    mix = dict(BODY_MIX_MAP[bname])
    p["base"] = mix
    return p, mix, bname


def detect_language(text: str, requested: str) -> str:
    lang = (requested or "auto").strip().lower()
    if lang in ("en", "zh", "ja", "tr", "fi", "ipa"):
        return lang
    if any(("\u3040" <= ch <= "\u30ff") for ch in text) and not any(ch.isascii() and ch.isalpha() for ch in text):
        return "ja"
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    return "en"


def wav_duration_sec(wav_bytes: bytes) -> float:
    try:
        with tempfile.SpooledTemporaryFile(max_size=10_000_000) as sp:
            sp.write(wav_bytes)
            sp.seek(0)
            with wave.open(sp, "rb") as wf:
                return wf.getnframes() / float(wf.getframerate() or 48000)
    except Exception:
        # Fallback parser for IEEE float WAV (format tag 3), which stdlib `wave` rejects.
        try:
            if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
                return 0.0
            pos = 12
            byte_rate = 0
            data_size = 0
            while pos + 8 <= len(wav_bytes):
                cid = wav_bytes[pos : pos + 4]
                csz = struct.unpack_from("<I", wav_bytes, pos + 4)[0]
                pos += 8
                if cid == b"fmt " and csz >= 16 and pos + 16 <= len(wav_bytes):
                    byte_rate = struct.unpack_from("<I", wav_bytes, pos + 8)[0]
                elif cid == b"data":
                    data_size = csz
                    break
                pos += csz + (csz & 1)
            return data_size / float(byte_rate) if byte_rate > 0 else 0.0
        except Exception:
            return 0.0


def transcode_wav(wav_path: Path, fmt: str) -> bytes:
    if fmt in ("wav", "wav_float"):
        return wav_path.read_bytes()
    codec_args = {
        "mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
        "ogg": ["-c:a", "libopus", "-b:a", "96k"],
        "flac": ["-c:a", "flac"],
    }
    if fmt not in codec_args:
        raise HTTPException(status_code=400, detail=f"Unsupported response_format: {fmt}")
    out_path = wav_path.with_suffix(f".{fmt}")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path), *codec_args[fmt], str(out_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0 or not out_path.exists():
        raise HTTPException(status_code=500, detail=f"Audio transcode to {fmt} failed: {proc.stderr.strip()[:200]}")
    return out_path.read_bytes()


class PersistentEngineDaemon:
    """Thread-safe persistent wrapper around `chimera render daemon` for zero-cold-start English + Profile TTS."""

    def __init__(self, bin_path: Path, conformer_path: Path | None, jobs: int = 4, fs: int = 48000):
        self.bin_path = bin_path
        self.conformer_path = conformer_path if (conformer_path and conformer_path.exists()) else None
        self.jobs = max(1, jobs)
        self.fs = fs
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self._start()

    def _start(self) -> None:
        if not self.bin_path.exists():
            raise RuntimeError(f"chimera CLI binary not found at {self.bin_path}; run `cargo build --release -p chimera-cli`")
        cmd = [str(self.bin_path), "render", "daemon", "--jobs", str(self.jobs), "--fs", str(self.fs)]
        if self.conformer_path is not None:
            cmd += ["--conformer", str(self.conformer_path)]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(REPO),
            bufsize=1,
        )
        line = self.proc.stdout.readline() if self.proc.stdout else ""
        if not line or '"ready":true' not in line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"chimera render daemon failed to start: {line!r} {err[:300]}")

    def _ensure_alive(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self._start()

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._ensure_alive()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        if not resp_line:
            raise RuntimeError("chimera render daemon exited unexpectedly")
        return json.loads(resp_line)

    def render_english(
        self,
        text: str,
        body_mix: dict[str, float],
        profile: dict[str, Any] | str | None,
        speed: float,
        f0_hz: float | None,
        out_dir: Path,
        stem: str,
        emotion: str | None = None,
        emotion_intensity: float = 1.0,
        wav_float: bool = False,
    ) -> Path:
        # Base READING_RATE in engine is 1.02; scale cleanly with user speed.
        # Omit explicit plan-level `rate` at default speed=1.0 so the engine's
        # calibrated READING_RATE (and any emotion rate overlay) applies natively.
        emo_int = max(0.0, min(1.5, float(emotion_intensity)))
        emo_active = emotion is not None and emotion != "neutral" and emo_int > 1e-4
        plan_item: dict[str, Any] = {
            "id": "req",
            "text": text,
            "body": body_mix,
        }
        if abs(speed - 1.0) > 1e-3:
            plan_item["rate"] = round(1.02 * max(0.5, min(1.8, speed)), 4)
        if f0_hz is not None and f0_hz > 40.0:
            plan_item["f0_hz"] = float(f0_hz)
        if emo_active:
            plan_item["emotion"] = emotion
            plan_item["emotion_intensity"] = emo_int
        job: dict[str, Any] = {"stem": stem, "plan_id": "req"}
        if profile is not None:
            job["profile"] = profile
        if emo_active:
            job["emotion"] = emotion
            job["emotion_intensity"] = emo_int
        with self.lock:
            r1 = self._rpc({"cmd": "plan", "plans": [plan_item]})
            if not r1.get("ok"):
                raise RuntimeError(f"plan failed: {r1.get('error')}")
            r2 = self._rpc({"cmd": "render", "out_dir": str(out_dir), "float": wav_float, "jobs": [job]})
            if not r2.get("ok"):
                raise RuntimeError(f"render failed: {r2.get('error')}")
        wav_path = out_dir / f"{stem}.wav"
        if not wav_path.exists():
            raise RuntimeError("daemon reported ok but WAV output is missing")
        return wav_path

    def render_mandarin(
        self,
        text: str,
        body_mix: dict[str, float],
        profile: dict[str, Any] | str | None,
        speed: float,
        f0_hz: float | None,
        zh_prosody_url: str,
        out_dir: Path,
        stem: str,
        wav_float: bool = False,
    ) -> Path:
        female = float(body_mix.get("female", 0.0)) >= 0.5 or (f0_hz is not None and f0_hz > 145.0)
        f0_req = float(f0_hz) if (f0_hz is not None and f0_hz > 40.0) else (
            float(profile["f0Hz"]) if (isinstance(profile, dict) and profile.get("f0Hz")) else (168.0 if female else 84.5)
        )
        zh_rate = round(max(0.65, min(1.5, speed)), 4)

        # Primary path: 100% pure-Rust CHCZ0001 neural prosody inside chimera daemon (zero zh_server.py required).
        if (REPO / "web/public/data/prosody-zh.chcz.gz").is_file() and (REPO / "web/public/data/mandarin.txt.gz").is_file():
            plan_item_rust: dict[str, Any] = {
                "id": "req_zh",
                "lang": "zh",
                "text": text,
                "body": body_mix,
                "f0_hz": f0_req,
                "rate": zh_rate,
                "english_speech": False,
                "spoken_voice": True,
                "use_default_body": profile is None,
            }
            job_rust: dict[str, Any] = {"stem": stem, "plan_id": "req_zh"}
            if profile is not None:
                job_rust["profile"] = profile
            with self.lock:
                r1 = self._rpc({"cmd": "plan", "plans": [plan_item_rust]})
                if r1.get("ok"):
                    r2 = self._rpc({
                        "cmd": "render",
                        "out_dir": str(out_dir),
                        "disable_cavity": False,
                        "enable_cavity": True,
                        "cavity_lang": "zh",
                        "float": wav_float,
                        "jobs": [job_rust],
                    })
                    if not r2.get("ok"):
                        raise RuntimeError(f"render failed: {r2.get('error')}")
                    wav_path = out_dir / f"{stem}.wav"
                    if not wav_path.exists():
                        raise RuntimeError("daemon reported ok but WAV output is missing")
                    return wav_path

        base_url = zh_prosody_url.rstrip("/")

        def post_zh(path: str, payload: dict[str, Any]) -> dict[str, Any]:
            req_obj = urllib.request.Request(
                f"{base_url}{path}",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_obj, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))

        reph = post_zh("/rephrase", {"text": text, "female": female, "f0": f0_req})
        phrases = reph.get("phrases") or []
        if not phrases:
            raise RuntimeError("Prosody-ZH returned empty phrases")
        zh_f0 = float(reph.get("f0Hz") or f0_req)
        zh_rate = round(max(0.65, min(1.5, speed)), 4)
        eff_body = body_mix
        if profile is None and isinstance(reph.get("bodyMix"), dict):
            eff_body = {
                "female": float(reph["bodyMix"].get("female", body_mix.get("female", 0.0))),
                "child": float(reph["bodyMix"].get("child", body_mix.get("child", 0.0))),
            }

        with self.lock:
            pinfo = self._rpc({
                "cmd": "plan_info",
                "plans": [{
                    "text": text,
                    "body": eff_body,
                    "f0_hz": zh_f0,
                    "rate": zh_rate,
                    "english_speech": False,
                    "phrases": phrases,
                }],
            })
            if not pinfo.get("ok") or not pinfo.get("items"):
                raise RuntimeError(f"plan_info failed: {pinfo.get('error')}")
            plan_segs = pinfo["items"][0]["segments"]

        pros = post_zh("/prosody", {
            "text": text,
            "phrases": phrases,
            "planSegments": plan_segs,
            "sylMeta": reph.get("sylMeta"),
            "f0Hz": zh_f0,
            "hasQ": bool(reph.get("hasQ", False)),
            "female": female,
        })
        plan_item: dict[str, Any] = {
            "id": "req_zh",
            "text": text,
            "body": eff_body,
            "f0_hz": zh_f0,
            "rate": zh_rate,
            "english_speech": False,
            "spoken_voice": True,
            "phrases": phrases,
        }
        if pros.get("applied") and isinstance(pros.get("override"), dict):
            plan_item["override"] = pros["override"]

        job: dict[str, Any] = {"stem": stem, "plan_id": "req_zh"}
        prof_patch = pros.get("profilePatch") if isinstance(pros.get("profilePatch"), dict) else None
        if profile is not None:
            if isinstance(profile, dict) and prof_patch:
                merged = dict(prof_patch)
                merged.update({k: v for k, v in profile.items() if v is not None})
                job["profile"] = merged
            else:
                job["profile"] = profile
        elif prof_patch:
            job["profile"] = prof_patch
        with self.lock:
            r1 = self._rpc({"cmd": "plan", "plans": [plan_item]})
            if not r1.get("ok"):
                raise RuntimeError(f"plan failed: {r1.get('error')}")
            r2 = self._rpc({
                "cmd": "render",
                "out_dir": str(out_dir),
                "disable_cavity": False,
                "enable_cavity": True,
                "cavity_lang": "zh",
                "float": wav_float,
                "jobs": [job],
            })
            if not r2.get("ok"):
                raise RuntimeError(f"render failed: {r2.get('error')}")
        wav_path = out_dir / f"{stem}.wav"
        if not wav_path.exists():
            raise RuntimeError("daemon reported ok but WAV output is missing")
        return wav_path

    def render_japanese(
        self,
        text: str,
        body_mix: dict[str, float],
        profile: dict[str, Any] | str | None,
        speed: float,
        f0_hz: float | None,
        ja_prosody_url: str,
        out_dir: Path,
        stem: str,
        wav_float: bool = False,
    ) -> Path:
        female = float(body_mix.get("female", 0.0)) >= 0.5 or (f0_hz is not None and f0_hz > 145.0)
        f0_req = float(f0_hz) if (f0_hz is not None and f0_hz > 40.0) else (
            float(profile["f0Hz"]) if (isinstance(profile, dict) and profile.get("f0Hz")) else (168.0 if female else 84.5)
        )
        ja_rate = round(max(0.65, min(1.5, speed)), 4)

        # Primary path: 100% pure-Rust JLEX0001 + CHCJ0001 neural prosody inside chimera daemon (zero ja_server.py required).
        if (REPO / "web/public/data/prosody-ja.chcj.gz").is_file():
            eff_body_ja = dict(body_mix)
            job_ja: dict[str, Any] = {"stem": stem, "plan_id": "req_ja"}
            if profile is not None:
                job_ja["profile"] = profile
            else:
                def_ja = STUDIO_PRESETS.get("ja_haruka" if female else "ja_kenji")
                if def_ja and isinstance(def_ja.get("profile"), dict):
                    job_ja["profile"] = {k: v for k, v in def_ja["profile"].items() if k not in ("base", "f0Hz")}
                    if female and eff_body_ja.get("child", 0.0) == 0.0:
                        eff_body_ja = {"female": eff_body_ja.get("female", 1.0), "child": 0.04}
            plan_item_rust_ja: dict[str, Any] = {
                "id": "req_ja",
                "lang": "ja",
                "text": text,
                "body": eff_body_ja,
                "f0_hz": f0_req,
                "rate": ja_rate,
                "english_speech": False,
                "spoken_voice": True,
            }
            with self.lock:
                r1 = self._rpc({"cmd": "plan", "plans": [plan_item_rust_ja]})
                if r1.get("ok"):
                    r2 = self._rpc({
                        "cmd": "render",
                        "out_dir": str(out_dir),
                        "disable_cavity": False,
                        "enable_cavity": True,
                        "cavity_lang": "ja",
                        "float": wav_float,
                        "jobs": [job_ja],
                    })
                    if not r2.get("ok"):
                        raise RuntimeError(f"render failed: {r2.get('error')}")
                    wav_path = out_dir / f"{stem}.wav"
                    if not wav_path.exists():
                        raise RuntimeError("daemon reported ok but WAV output is missing")
                    return wav_path

        base_url = ja_prosody_url.rstrip("/")

        def post_ja(path: str, payload: dict[str, Any]) -> dict[str, Any]:
            req_obj = urllib.request.Request(
                f"{base_url}{path}",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_obj, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))

        reph = post_ja("/rephrase", {"text": text, "female": female, "f0": f0_req})
        phrases = reph.get("phrases") or []
        if not phrases:
            raise RuntimeError("Prosody-JA returned empty phrases")
        ja_f0 = float(reph.get("f0Hz") or f0_req)
        ja_rate = round(max(0.65, min(1.5, speed)), 4)
        eff_body = body_mix
        if profile is None and isinstance(reph.get("bodyMix"), dict):
            eff_body = {
                "female": float(reph["bodyMix"].get("female", body_mix.get("female", 0.0))),
                "child": float(reph["bodyMix"].get("child", body_mix.get("child", 0.0))),
            }

        with self.lock:
            pinfo = self._rpc({
                "cmd": "plan_info",
                "plans": [{
                    "text": text,
                    "body": eff_body,
                    "f0_hz": ja_f0,
                    "rate": ja_rate,
                    "english_speech": False,
                    "phrases": phrases,
                }],
            })
            if not pinfo.get("ok") or not pinfo.get("items"):
                raise RuntimeError(f"plan_info failed: {pinfo.get('error')}")
            plan_segs = pinfo["items"][0]["segments"]

        pros = post_ja("/prosody", {
            "text": text,
            "phrases": phrases,
            "planSegments": plan_segs,
            "segMeta": reph.get("segMeta"),
            "f0Hz": ja_f0,
            "hasQ": bool(reph.get("hasQ", False)),
            "female": female,
        })
        plan_item: dict[str, Any] = {
            "id": "req_ja",
            "text": text,
            "body": eff_body,
            "f0_hz": ja_f0,
            "rate": ja_rate,
            "english_speech": False,
            "spoken_voice": True,
            "phrases": phrases,
        }
        if pros.get("applied") and isinstance(pros.get("override"), dict):
            plan_item["override"] = pros["override"]

        job: dict[str, Any] = {"stem": stem, "plan_id": "req_ja"}
        prof_patch = pros.get("profilePatch") if isinstance(pros.get("profilePatch"), dict) else None
        if profile is None and prof_patch is None:
            def_ja = STUDIO_PRESETS.get("ja_haruka" if female else "ja_kenji")
            if def_ja and isinstance(def_ja.get("profile"), dict):
                prof_patch = {k: v for k, v in def_ja["profile"].items() if k not in ("base", "f0Hz")}
                if female and eff_body.get("child", 0.0) == 0.0:
                    plan_item["body"] = {"female": eff_body.get("female", 1.0), "child": 0.04}
        if profile is not None:
            if isinstance(profile, dict) and prof_patch:
                merged = dict(prof_patch)
                merged.update({k: v for k, v in profile.items() if v is not None})
                job["profile"] = merged
            else:
                job["profile"] = profile
        elif prof_patch:
            job["profile"] = prof_patch
        with self.lock:
            r1 = self._rpc({"cmd": "plan", "plans": [plan_item]})
            if not r1.get("ok"):
                raise RuntimeError(f"plan failed: {r1.get('error')}")
            r2 = self._rpc({
                "cmd": "render",
                "out_dir": str(out_dir),
                "disable_cavity": False,
                "enable_cavity": True,
                "cavity_lang": "ja",
                "float": wav_float,
                "jobs": [job],
            })
            if not r2.get("ok"):
                raise RuntimeError(f"render failed: {r2.get('error')}")
        wav_path = out_dir / f"{stem}.wav"
        if not wav_path.exists():
            raise RuntimeError("daemon reported ok but WAV output is missing")
        return wav_path

    def close(self) -> None:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    if self.proc.stdin:
                        self.proc.stdin.write('{"cmd":"quit"}\n')
                        self.proc.stdin.flush()
                    self.proc.wait(timeout=2)
                except Exception:
                    self.proc.kill()
                self.proc = None


class SpeechRequest(BaseModel):
    input: str = Field(..., min_length=1, max_length=2000, description="Text or IPA string to synthesize.")
    voice: str = Field(
        default="fa",
        description="Voice ID (default: fa): fa, fi, fc, ml, mf, mh, male, female, child, baritone, crisp_tenor, warm_alto, breathy_soprano, nasal_narrator, or a custom cloned voice_id.",
    )
    model: str = Field(default="universal-throat-v1", description="OpenAI-compatible model field (informational).")
    language: Literal["auto", "en", "zh", "ja", "tr", "fi", "ipa"] = Field(
        default="auto",
        description="Language front-end: auto (detects EN/ZH/JA), en, zh, ja, tr, fi, or ipa.",
    )
    speed: float = Field(default=1.0, ge=0.5, le=1.8, description="Speaking rate multiplier (0.5 – 1.8).")
    f0_hz: float | None = Field(default=None, ge=50.0, le=500.0, description="Optional baseline pitch override in Hz.")
    response_format: Literal["wav", "wav_float", "mp3", "ogg", "flac"] = Field(
        default="wav",
        description="Output audio format (default 48 kHz PCM16 WAV).",
    )
    profile: dict[str, Any] | None = Field(
        default=None,
        description="Optional inline 105-dim pure-physical VoiceProfile JSON overriding `voice`.",
    )
    emotion: Literal["neutral", "happy", "angry", "sad", "surprise"] | None = Field(
        default=None,
        description="Optional pure-physical spoken English emotion overlay (`neutral`, `happy`, `angry`, `sad`, `surprise`).",
    )
    emotion_intensity: float = Field(
        default=1.0,
        ge=0.0,
        le=1.5,
        description="Continuous emotion intensity (0.0 = neutral/bit-identical, 1.0 = nominal, up to 1.5).",
    )


class RegisterVoiceRequest(BaseModel):
    voice_id: str | None = Field(default=None, description="Optional custom ID (auto-generated if omitted).")
    label: str | None = Field(default=None, description="Human-readable display name.")
    profile: dict[str, Any] = Field(..., description="87-parameter pure-physical .voice.json object.")


class CloneJsonRequest(BaseModel):
    audio_base64: str | None = Field(default=None, description="Base64-encoded reference audio (WAV/MP3/M4A/FLAC/OGG/WebM, 2–15s).")
    clips: list[dict[str, str]] | None = Field(default=None, description="Optional multi-clip list [{audio_base64/audioBase64, filename}] (up to 6 clips).")
    filename: str = Field(default="reference.wav")
    mode: Literal["fast", "refine"] = Field(default="fast", description="fast (~1-2s zero-shot CHCV8) or refine (~21s Dual-SV latent TTA).")
    sex: Literal["auto", "male", "female"] = Field(default="auto")
    name: str | None = Field(default=None, description="Optional name for the cloned voice.")
    async_refine: bool = Field(default=False, description="When mode='refine', return playable zero-shot voice immediately and run 24-step Dual-SV TTA in background.")


class SingRequest(BaseModel):
    lyrics: str = Field(..., min_length=1, max_length=1000, description="Lyrics matching the notes (EN/TR/FI/KO/JA/RU/ZH).")
    notes: list[list[float]] = Field(
        ...,
        min_length=1,
        max_length=256,
        description="List of [midi_note, beats] pairs; midi <= 0 is a rest. Example: [[60,1],[62,1],[64,2]].",
    )
    bpm: float = Field(default=110.0, ge=40.0, le=240.0)
    voice: Literal["male", "female", "child"] = Field(default="female")
    language: Literal["en", "tr", "fi"] = Field(default="en", description="Latin-script language disambiguation (en/tr/fi; Han/Kana/Hangul/Cyrillic auto-detected).")
    vibrato: bool = Field(default=True)
    response_format: Literal["wav", "wav_float", "mp3", "ogg", "flac"] = Field(default="wav")


class BeatboxRequest(BaseModel):
    pattern: str = Field(
        default="Boots and cats",
        description="Preset name (e.g. 'Boots and cats', 'Breakbeat', 'Hum bass') or beat notation ('B . t . | Pf . t .').",
    )
    voice: Literal["male", "female", "child"] = Field(default="male")
    bpm: float | None = Field(default=None, ge=50.0, le=220.0, description="Optional BPM override.")
    bars: float = Field(default=2.0, ge=0.5, le=8.0, description="Number of bars to render.")
    response_format: Literal["wav", "wav_float", "mp3", "ogg", "flac"] = Field(default="wav")


class CreatureRequest(BaseModel):
    species: Literal["songbird", "seal", "alligator", "elephant", "wolf", "cat", "elk", "frog"] = Field(default="songbird")
    response_format: Literal["wav", "wav_float", "mp3", "ogg", "flac"] = Field(default="wav")


def create_app(
    bin_path: Path = DEFAULT_BIN,
    conformer_path: Path | None = DEFAULT_CONFORMER,
    clone_url: str = "http://127.0.0.1:8767",
    zh_prosody_url: str = "http://127.0.0.1:8768",
    ja_prosody_url: str = "http://127.0.0.1:8769",
    voice_store: Path = DEFAULT_VOICE_STORE,
    daemon_jobs: int = 4,
) -> FastAPI:
    app = FastAPI(
        title="Universal Throat — Vocal Physics Engine API",
        version="1.0.0",
        description=(
            "First-principles physical-modeling vocal tract API in Rust/FDTD. "
            "Zero audio samples, zero neural vocoders. Supports OpenAI-compatible TTS "
            "(EN/ZH/JA/TR/FI/IPA), 700-byte pure-physical voice cloning, singing, beatboxing, "
            "and cross-species vocal anatomy (songbird, seal, alligator, elephant, wolf, cat, elk, frog)."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Engine",
            "X-Render-Ms",
            "X-Audio-Duration-Sec",
            "X-Voice-Id",
            "X-Language",
            "X-Prosody-Fallback",
            "X-Voice-Clone-Engine",
            "X-Chcv8-Mode",
        ],
    )

    voice_store.mkdir(parents=True, exist_ok=True)
    studio_presets = load_studio_presets_from_ts(REPO / "web/src/ui/voicePresets.ts")
    custom_voices: dict[str, dict[str, Any]] = {}
    voices_lock = threading.Lock()

    # Reload any previously saved custom voices from voice_store
    for p in sorted(voice_store.glob("*.voice.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            vid = p.name.removesuffix(".voice.json")
            if isinstance(obj, dict) and isinstance(obj.get("profile"), dict):
                custom_voices[vid] = obj
        except Exception:
            pass

    daemon = PersistentEngineDaemon(bin_path=bin_path, conformer_path=conformer_path, jobs=daemon_jobs, fs=48000)
    atexit.register(daemon.close)

    def resolve_voice(
        voice_id: str, inline_profile: dict[str, Any] | None
    ) -> tuple[str, dict[str, float], str, dict[str, Any] | str | None, str | None, float | None]:
        """Return (resolved_id, body_mix, body_name, profile_for_daemon, chcv8_voice_id, custom_f0_hz).

        Hard bypass invariant: chcv8_voice_id is ALWAYS None for all built-in bodies, engine presets,
        studio presets (fa/fc/fi/ml/mf/mh/zh_*/ja_*), and inline profiles — 100% zero regression.
        """
        if inline_profile is not None:
            clean_p, mix, bname = normalize_profile_base(inline_profile, "male")
            return "inline_profile", mix, bname, clean_p, None, None

        raw_id = (voice_id or "male").strip()
        key = OPENAI_VOICE_ALIASES.get(raw_id.lower(), raw_id)
        low = key.lower()

        if low in BODY_MIX_MAP:
            return low, dict(BODY_MIX_MAP[low]), low, None, None, None
        if low in ENGINE_PRESETS:
            bname = ENGINE_PRESETS[low]["body"]
            return low, dict(BODY_MIX_MAP[bname]), bname, f"preset:{low}", None, None
        if low in studio_presets:
            item = studio_presets[low]
            clean_p, mix, bname = normalize_profile_base(item["profile"], item["body"])
            return low, mix, bname, clean_p, None, None
        with voices_lock:
            item = custom_voices.get(key) or custom_voices.get(low)
        if item is not None:
            clean_p, mix, bname = normalize_profile_base(item["profile"], item.get("body", "male"))
            chcv8_vid = item.get("chcv8_voice_id")
            f0_val = item.get("f0_hz")
            custom_f0 = float(f0_val) if isinstance(f0_val, (int, float)) and f0_val > 40.0 else None
            return item["id"], mix, bname, clean_p, (str(chcv8_vid) if chcv8_vid else None), custom_f0
        raise HTTPException(status_code=404, detail=f"Unknown voice_id {voice_id!r}. Call GET /v1/voices to list available voices.")

    def check_clone_backend() -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{clone_url.rstrip('/')}/health", timeout=1.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"ok": False, "ready": False, "error": str(e)}

    def check_zh_prosody_backend() -> dict[str, Any]:
        if (REPO / "web/public/data/prosody-zh.chcz.gz").is_file() and (REPO / "web/public/data/mandarin.txt.gz").is_file():
            return {"ok": True, "mode": "pure-rust", "model": "prosody-zh.chcz.gz", "g2p": "mandarin.txt.gz"}
        try:
            with urllib.request.urlopen(f"{zh_prosody_url.rstrip('/')}/health", timeout=1.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def check_ja_prosody_backend() -> dict[str, Any]:
        if (REPO / "web/public/data/prosody-ja.chcj.gz").is_file():
            has_lex = (REPO / "web/public/data/ja-lexicon.bin.gz").is_file()
            return {
                "ok": True,
                "mode": "pure-rust",
                "model": "prosody-ja.chcj.gz",
                "g2p": "ja-lexicon.bin.gz" if has_lex else "kana-fallback",
            }
        try:
            with urllib.request.urlopen(f"{ja_prosody_url.rstrip('/')}/health", timeout=1.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"ok": False, "error": str(e)}

    @app.get("/", include_in_schema=False)
    def root(request: Request) -> Response:
        if "application/json" in request.headers.get("accept", ""):
            return JSONResponse(
                {
                    "name": "Universal Throat — Vocal Physics Engine API",
                    "version": "1.0.0",
                    "docs": "/docs",
                    "openapi": "/openapi.json",
                    "endpoints": {
                        "health": "GET /health",
                        "voices": "GET /v1/voices",
                        "clone": "POST /v1/voices/clone",
                        "speech": "POST /v1/audio/speech",
                        "sing": "POST /v1/audio/sing",
                        "beatbox": "POST /v1/audio/beatbox",
                        "creature": "POST /v1/audio/creature",
                    },
                }
            )
        return RedirectResponse(url="/docs")

    @app.get("/health")
    def health() -> dict[str, Any]:
        clone_status = check_clone_backend()
        with voices_lock:
            n_custom = len(custom_voices)
        return {
            "ok": True,
            "engine": "universal-throat-fdtd",
            "sample_rate": 48000,
            "daemon_alive": daemon.proc is not None and daemon.proc.poll() is None,
            "conformer_loaded": daemon.conformer_path is not None,
            "prosody_zh_backend": check_zh_prosody_backend(),
            "prosody_ja_backend": check_ja_prosody_backend(),
            "voice_clone_backend": clone_status,
            "chcv8_ready": bool(clone_status.get("chcv8")),
            "counts": {
                "base_bodies": len(BODY_MIX_MAP),
                "engine_presets": len(ENGINE_PRESETS),
                "studio_clones": len(studio_presets),
                "custom_clones": n_custom,
            },
            "languages": ["en", "zh", "ja", "tr", "fi", "ipa"],
            "beatbox_presets": BEAT_PRESET_NAMES,
            "creatures": list(CREATURE_SPECIES.keys()),
        }

    @app.get("/v1/voices")
    def list_voices() -> dict[str, Any]:
        voices: list[dict[str, Any]] = []
        for bname, mix in BODY_MIX_MAP.items():
            voices.append({"voice_id": bname, "kind": "base_body", "body": bname, "mix": mix})
        for pid, meta in ENGINE_PRESETS.items():
            voices.append({"voice_id": pid, "kind": "engine_preset", "body": meta["body"], "label": meta["label"]})
        for sid, item in studio_presets.items():
            voices.append(
                {
                    "voice_id": sid,
                    "kind": "builtin_clone",
                    "body": item["body"],
                    "label": item["label"],
                    "f0_hz": item.get("f0Hz"),
                }
            )
        with voices_lock:
            for cid, item in custom_voices.items():
                entry: dict[str, Any] = {
                    "voice_id": cid,
                    "kind": "custom_clone",
                    "body": item.get("body", "male"),
                    "label": item.get("label", cid),
                    "f0_hz": item.get("f0_hz"),
                }
                if item.get("chcv8_voice_id"):
                    entry["chcv8_voice_id"] = item["chcv8_voice_id"]
                    entry["chcv8_mode"] = item.get("chcv8_mode", "zs")
                voices.append(entry)
        return {"ok": True, "count": len(voices), "voices": voices, "openai_aliases": OPENAI_VOICE_ALIASES}

    @app.get("/v1/voices/{voice_id}")
    def get_voice(voice_id: str) -> dict[str, Any]:
        low = voice_id.lower()
        if low in studio_presets:
            return {"ok": True, **studio_presets[low]}
        with voices_lock:
            item = custom_voices.get(voice_id) or custom_voices.get(low)
        if item is not None:
            return {"ok": True, **item}
        if low in BODY_MIX_MAP:
            return {"ok": True, "id": low, "kind": "base_body", "body": low, "profile": {"base": BODY_MIX_MAP[low]}}
        raise HTTPException(status_code=404, detail=f"Voice {voice_id!r} not found")

    @app.post("/v1/voices")
    def register_voice(req: RegisterVoiceRequest) -> dict[str, Any]:
        vid = re.sub(r"[^A-Za-z0-9_-]", "_", (req.voice_id or f"voice_{uuid.uuid4().hex[:8]}")).strip("_") or f"voice_{uuid.uuid4().hex[:8]}"
        clean_p, _, bname = normalize_profile_base(req.profile, "male")
        item = {
            "id": vid,
            "label": req.label or clean_p.get("name") or vid,
            "body": bname,
            "f0_hz": clean_p.get("f0Hz"),
            "profile": clean_p,
            "source": "imported",
        }
        with voices_lock:
            custom_voices[vid] = item
        (voice_store / f"{vid}.voice.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
        return {"ok": True, "voice_id": vid, **item}

    @app.get("/v1/voices/{voice_id}/status")
    def get_voice_clone_status(voice_id: str) -> dict[str, Any]:
        with voices_lock:
            item = custom_voices.get(voice_id) or custom_voices.get(voice_id.lower())
        if item is None:
            raise HTTPException(status_code=404, detail=f"Custom voice {voice_id!r} not found")
        chcv8_vid = item.get("chcv8_voice_id")
        if not chcv8_vid:
            return {"ok": True, "voice_id": item["id"], "chcv8": False, "refining": False}
        try:
            url = f"{clone_url.rstrip('/')}/clone-status?voiceId={urllib.parse.quote(str(chcv8_vid))}"
            with urllib.request.urlopen(url, timeout=5) as resp:
                st = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Voice clone backend unavailable: {e}")
        diag = st.get("diag") if isinstance(st.get("diag"), dict) else {}
        new_mode = diag.get("chcvMode")
        if new_mode and new_mode != item.get("chcv8_mode"):
            with voices_lock:
                item["chcv8_mode"] = str(new_mode)
                if diag:
                    merged_diag = dict(item.get("diag") or {})
                    merged_diag.update(diag)
                    item["diag"] = merged_diag
            try:
                (voice_store / f"{item['id']}.voice.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
            except Exception:
                pass
        return {
            "ok": True,
            "voice_id": item["id"],
            "chcv8_voice_id": chcv8_vid,
            "refining": bool(st.get("refining", False)),
            "chcv8_mode": item.get("chcv8_mode", "zs"),
            "diag": diag,
            "error": st.get("error"),
        }

    @app.delete("/v1/voices/{voice_id}")
    def delete_voice(voice_id: str) -> dict[str, Any]:
        with voices_lock:
            removed = custom_voices.pop(voice_id, None)
        if removed is None:
            raise HTTPException(status_code=404, detail=f"Custom voice {voice_id!r} not found")
        f = voice_store / f"{voice_id}.voice.json"
        if f.exists():
            f.unlink()
        chcv8_vid = removed.get("chcv8_voice_id")
        if chcv8_vid:
            try:
                del_req = urllib.request.Request(
                    f"{clone_url.rstrip('/')}/delete-voice",
                    data=json.dumps({"voiceId": chcv8_vid}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(del_req, timeout=3):
                    pass
            except Exception:
                pass
        return {"ok": True, "deleted": voice_id}

    @app.post("/v1/voices/clone")
    async def clone_voice_endpoint(
        request: Request,
        file: UploadFile | None = File(default=None),
        mode: str = Form(default="fast"),
        sex: str = Form(default="auto"),
        name: str | None = Form(default=None),
        async_refine: bool = Form(default=False),
    ) -> dict[str, Any]:
        ctype = request.headers.get("content-type", "")
        if "application/json" in ctype:
            body_json = await request.json()
            parsed = CloneJsonRequest(**body_json)
            if parsed.clips:
                norm_clips = []
                for idx_c, c in enumerate(parsed.clips[:6]):
                    b64 = c.get("audioBase64") or c.get("audio_base64") or ""
                    if b64:
                        norm_clips.append({"audioBase64": b64, "filename": c.get("filename", f"clip_{idx_c}.wav")})
                if not norm_clips:
                    raise HTTPException(status_code=400, detail="clips list contained no audio_base64 entries")
                payload: dict[str, Any] = {
                    "clips": norm_clips,
                    "mode": parsed.mode,
                    "sex": parsed.sex,
                    "name": parsed.name or "",
                    "asyncRefine": bool(parsed.async_refine),
                }
            elif parsed.audio_base64:
                payload = {
                    "audioBase64": parsed.audio_base64,
                    "filename": parsed.filename,
                    "mode": parsed.mode,
                    "sex": parsed.sex,
                    "name": parsed.name or "",
                    "asyncRefine": bool(parsed.async_refine),
                }
            else:
                raise HTTPException(status_code=400, detail="Provide `audio_base64` or `clips` in JSON payload.")
        elif file is not None:
            raw = await file.read()
            if len(raw) < 100:
                raise HTTPException(status_code=400, detail="Uploaded audio file is empty or too short")
            if len(raw) > 25 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Uploaded audio exceeds 25 MB limit")
            payload = {
                "audioBase64": base64.b64encode(raw).decode("ascii"),
                "filename": file.filename or "reference.wav",
                "mode": mode if mode in ("fast", "refine") else "fast",
                "sex": sex if sex in ("auto", "male", "female") else "auto",
                "name": name or "",
                "asyncRefine": bool(async_refine),
            }
        else:
            raise HTTPException(
                status_code=400,
                detail="Send multipart/form-data with `file=@clip.wav` or application/json with `audio_base64`.",
            )

        req_obj = urllib.request.Request(
            f"{clone_url.rstrip('/')}/clone",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req_obj, timeout=180) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise HTTPException(status_code=e.code, detail=f"Voice clone backend error: {err_body[:400]}")
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Voice clone backend unavailable at {clone_url}: {e}")

        if not result.get("ok") or not isinstance(result.get("profile"), dict):
            raise HTTPException(status_code=500, detail=result.get("error", "Voice cloning failed"))

        vid = re.sub(r"[^A-Za-z0-9_-]", "_", str(result.get("id") or f"clone_{uuid.uuid4().hex[:8]}")).strip("_")
        clean_p, _, bname = normalize_profile_base(result["profile"], str(result.get("body", "male")))
        diag = result.get("diag") if isinstance(result.get("diag"), dict) else {}
        chcv8_vid = result.get("chcvVoiceId") if result.get("chcv8") or diag.get("chcvVersion") == "chcv8" else None
        chcv8_mode = str(diag.get("chcvMode") or ("tta" if result.get("mode") == "refine" and not result.get("chcvRefining") else "zs"))
        item = {
            "id": vid,
            "label": str(result.get("label") or name or vid),
            "body": bname,
            "f0_hz": result.get("f0Hz") or clean_p.get("f0Hz"),
            "accent": result.get("accent"),
            "profile": clean_p,
            "diag": diag,
            "source": "cloned",
            "chcv8_voice_id": chcv8_vid,
            "chcv8_version": diag.get("chcvVersion") if chcv8_vid else None,
            "chcv8_mode": chcv8_mode if chcv8_vid else None,
        }
        with voices_lock:
            custom_voices[vid] = item
        (voice_store / f"{vid}.voice.json").write_text(json.dumps(item, indent=2), encoding="utf-8")

        return {
            "ok": True,
            "voice_id": vid,
            "label": item["label"],
            "body": bname,
            "f0_hz": item["f0_hz"],
            "elapsed_sec": result.get("elapsedSec"),
            "audio_duration_sec": result.get("audioDurationSec"),
            "chcv8_voice_id": chcv8_vid,
            "chcv8_version": item["chcv8_version"],
            "chcv8_mode": item["chcv8_mode"],
            "chcv8_refining": bool(result.get("chcvRefining", False)),
            "profile": clean_p,
            "diag": diag,
            "usage_hint": f'POST /v1/audio/speech with {{"input": "Hello world.", "voice": "{vid}"}}',
        }

    @app.post("/v1/audio/speech")
    def synthesize_speech(req: SpeechRequest) -> Response:
        t0 = time.perf_counter()
        resolved_id, body_mix, body_name, profile_obj, chcv8_voice_id, custom_f0_hz = resolve_voice(req.voice, req.profile)
        lang = detect_language(req.input, req.language)
        want_float = req.response_format == "wav_float"
        prosody_fallback = False
        chcv8_applied = False
        chcv8_mode_hdr: str | None = None

        with tempfile.TemporaryDirectory(prefix="ut_tts_") as tmp:
            tmp_dir = Path(tmp)
            if lang == "en":
                if chcv8_voice_id:
                    # CHCV8 (Gen 13b VocosSTFTCrown24k + Gen 14 StudioPolish24k) runs on the
                    # clean Phase 4 base carrier (profile=None) at the cloned speaker's F0.
                    try:
                        carrier_path = daemon.render_english(
                            text=req.input,
                            body_mix=body_mix,
                            profile=None,
                            speed=req.speed,
                            f0_hz=req.f0_hz if req.f0_hz is not None else custom_f0_hz,
                            out_dir=tmp_dir,
                            stem="carrier",
                            emotion=req.emotion,
                            emotion_intensity=req.emotion_intensity,
                            wav_float=False,
                        )
                        apply_req = urllib.request.Request(
                            f"{clone_url.rstrip('/')}/apply-chcv8?voiceId={urllib.parse.quote(chcv8_voice_id)}",
                            data=carrier_path.read_bytes(),
                            headers={"Content-Type": "audio/wav"},
                            method="POST",
                        )
                        with urllib.request.urlopen(apply_req, timeout=30) as resp:
                            cloned_wav = resp.read()
                            chcv8_mode_hdr = resp.headers.get("X-Chcv8-Mode", "zs")
                        wav_path = tmp_dir / "speech.wav"
                        wav_path.write_bytes(cloned_wav)
                        if want_float:
                            flt_path = tmp_dir / "speech_f32.wav"
                            proc = subprocess.run(
                                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path), "-c:a", "pcm_f32le", str(flt_path)],
                                capture_output=True,
                                text=True,
                                timeout=20,
                            )
                            if proc.returncode == 0 and flt_path.exists():
                                wav_path = flt_path
                        chcv8_applied = True
                    except Exception as e:
                        logger.warning("CHCV8 apply failed for %s (%s); falling back to physical profile", chcv8_voice_id, e)

                if not chcv8_applied:
                    try:
                        wav_path = daemon.render_english(
                            text=req.input,
                            body_mix=body_mix,
                            profile=profile_obj,
                            speed=req.speed,
                            f0_hz=req.f0_hz,
                            out_dir=tmp_dir,
                            stem="speech",
                            emotion=req.emotion,
                            emotion_intensity=req.emotion_intensity,
                            wav_float=want_float,
                        )
                    except Exception as e:
                        raise HTTPException(status_code=500, detail=str(e))
            elif lang == "zh":
                try:
                    wav_path = daemon.render_mandarin(
                        text=req.input,
                        body_mix=body_mix,
                        profile=profile_obj,
                        speed=req.speed,
                        f0_hz=req.f0_hz,
                        zh_prosody_url=zh_prosody_url,
                        out_dir=tmp_dir,
                        stem="speech",
                        wav_float=want_float,
                    )
                except Exception as e:
                    prosody_fallback = True
                    logger.warning("Prosody-ZH failed (%s); falling back to rule-based CLI render", e)
                    out_stem = str(tmp_dir / "speech")
                    cmd = [str(bin_path)]
                    if want_float:
                        cmd.append("--float")
                    cmd += ["render", "text", out_stem, req.input, body_name]
                    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), timeout=60)
                    if proc.returncode != 0:
                        raise HTTPException(status_code=500, detail=f"Engine render failed: {(proc.stderr or proc.stdout).strip()[:400]}")
                    wav_path = tmp_dir / "speech.wav"
            elif lang == "ja":
                try:
                    wav_path = daemon.render_japanese(
                        text=req.input,
                        body_mix=body_mix,
                        profile=profile_obj,
                        speed=req.speed,
                        f0_hz=req.f0_hz,
                        ja_prosody_url=ja_prosody_url,
                        out_dir=tmp_dir,
                        stem="speech",
                        wav_float=want_float,
                    )
                except Exception as e:
                    prosody_fallback = True
                    logger.warning("Prosody-JA failed (%s); falling back to rule-based CLI render", e)
                    out_stem = str(tmp_dir / "speech")
                    cmd = [str(bin_path)]
                    if want_float:
                        cmd.append("--float")
                    cmd += ["render", "text", out_stem, req.input, body_name]
                    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), timeout=60)
                    if proc.returncode != 0:
                        raise HTTPException(status_code=500, detail=f"Engine render failed: {(proc.stderr or proc.stdout).strip()[:400]}")
                    wav_path = tmp_dir / "speech.wav"
            else:
                out_stem = str(tmp_dir / "speech")
                cmd = [str(bin_path)]
                if want_float:
                    cmd.append("--float")
                if lang == "ipa":
                    cmd += ["render", "speech", out_stem, req.input, body_name]
                elif lang == "tr":
                    cmd += ["render", "turkish", out_stem, req.input, body_name]
                elif lang == "fi":
                    cmd += ["render", "finnish", out_stem, req.input, body_name]
                else:
                    # `render text` handles EN, ZH (Han), and JA (kana)
                    cmd += ["render", "text", out_stem, req.input, body_name]
                proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), timeout=60)
                if proc.returncode != 0:
                    raise HTTPException(status_code=500, detail=f"Engine render failed: {(proc.stderr or proc.stdout).strip()[:400]}")
                wav_path = tmp_dir / "speech.wav"

            dur_s = wav_duration_sec(wav_path.read_bytes())
            audio_bytes = transcode_wav(wav_path, req.response_format)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        headers = {
            "X-Engine": "universal-throat-fdtd",
            "X-Voice-Id": resolved_id,
            "X-Language": lang,
            "X-Render-Ms": f"{elapsed_ms:.1f}",
            "X-Audio-Duration-Sec": f"{dur_s:.3f}",
        }
        if prosody_fallback:
            headers["X-Prosody-Fallback"] = "1"
        if chcv8_applied:
            headers["X-Voice-Clone-Engine"] = "chcv8-gen13b-gen14"
            headers["X-Chcv8-Mode"] = chcv8_mode_hdr or "zs"
        return Response(
            content=audio_bytes,
            media_type=MIME_BY_FORMAT[req.response_format],
            headers=headers,
        )

    @app.post("/v1/audio/sing")
    def synthesize_sing(req: SingRequest) -> Response:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="ut_sing_") as tmp:
            tmp_dir = Path(tmp)
            score_path = tmp_dir / "score.json"
            score_path.write_text(
                json.dumps(
                    {
                        "bpm": req.bpm,
                        "lyrics": req.lyrics,
                        "notes": req.notes,
                        "lang": req.language,
                        "vibrato": req.vibrato,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            out_stem = str(tmp_dir / "song")
            cmd = [str(bin_path)]
            if req.response_format == "wav_float":
                cmd.append("--float")
            cmd += ["render", "notes", str(score_path), out_stem, req.voice]
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), timeout=60)
            if proc.returncode != 0:
                raise HTTPException(status_code=400, detail=(proc.stderr or proc.stdout).strip()[:400])
            wav_path = tmp_dir / "song.wav"
            dur_s = wav_duration_sec(wav_path.read_bytes())
            audio_bytes = transcode_wav(wav_path, req.response_format)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Response(
            content=audio_bytes,
            media_type=MIME_BY_FORMAT[req.response_format],
            headers={
                "X-Engine": "universal-throat-fdtd",
                "X-Voice-Id": req.voice,
                "X-Language": req.language,
                "X-Render-Ms": f"{elapsed_ms:.1f}",
                "X-Audio-Duration-Sec": f"{dur_s:.3f}",
            },
        )

    @app.post("/v1/audio/beatbox")
    def synthesize_beatbox(req: BeatboxRequest) -> Response:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="ut_beat_") as tmp:
            tmp_dir = Path(tmp)
            cmd = [str(bin_path)]
            if req.response_format == "wav_float":
                cmd.append("--float")
            cmd += ["render", "beatbox", str(tmp_dir), req.pattern, req.voice]
            if req.bpm is not None:
                cmd += [str(req.bpm), str(req.bars)]
            elif req.bars != 2.0:
                cmd += ["96", str(req.bars)]
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), timeout=60)
            if proc.returncode != 0:
                raise HTTPException(status_code=400, detail=(proc.stderr or proc.stdout).strip()[:400])
            # Extract the rendered pattern WAV path from stdout (`-> <file>`)
            m = re.search(r"->\s*(\S+\.wav)", proc.stdout)
            wav_path = Path(m.group(1)) if m else next((p for p in tmp_dir.glob("*.wav") if p.name != "kit.wav"), None)
            if wav_path is None or not wav_path.exists():
                raise HTTPException(status_code=500, detail="Beatbox pattern WAV not produced")
            dur_s = wav_duration_sec(wav_path.read_bytes())
            audio_bytes = transcode_wav(wav_path, req.response_format)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Response(
            content=audio_bytes,
            media_type=MIME_BY_FORMAT[req.response_format],
            headers={
                "X-Engine": "universal-throat-fdtd",
                "X-Voice-Id": req.voice,
                "X-Render-Ms": f"{elapsed_ms:.1f}",
                "X-Audio-Duration-Sec": f"{dur_s:.3f}",
            },
        )

    @app.post("/v1/audio/creature")
    def synthesize_creature(req: CreatureRequest) -> Response:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="ut_creature_") as tmp:
            tmp_dir = Path(tmp)
            cmd = [str(bin_path)]
            if req.response_format == "wav_float":
                cmd.append("--float")
            cmd += ["render", "creature", req.species, str(tmp_dir)]
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO), timeout=60)
            if proc.returncode != 0:
                raise HTTPException(status_code=400, detail=(proc.stderr or proc.stdout).strip()[:400])
            wav_path = tmp_dir / f"{req.species}.wav"
            if not wav_path.exists():
                candidates = list(tmp_dir.glob("*.wav"))
                if not candidates:
                    raise HTTPException(status_code=500, detail="Creature WAV not produced")
                wav_path = candidates[0]
            dur_s = wav_duration_sec(wav_path.read_bytes())
            audio_bytes = transcode_wav(wav_path, req.response_format)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Response(
            content=audio_bytes,
            media_type=MIME_BY_FORMAT[req.response_format],
            headers={
                "X-Engine": "universal-throat-fdtd",
                "X-Voice-Id": req.species,
                "X-Render-Ms": f"{elapsed_ms:.1f}",
                "X-Audio-Duration-Sec": f"{dur_s:.3f}",
            },
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal Throat Public HTTP API Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--bin", default=str(DEFAULT_BIN), help="Path to release chimera CLI binary")
    parser.add_argument("--conformer", default=str(DEFAULT_CONFORMER), help="Path to prosody-en.chcf.gz")
    parser.add_argument("--clone-url", default=os.environ.get("UT_CLONE_URL", "http://127.0.0.1:8767"))
    parser.add_argument("--zh-prosody-url", default=os.environ.get("UT_PROSODY_ZH_URL", "http://127.0.0.1:8768"))
    parser.add_argument("--ja-prosody-url", default=os.environ.get("UT_PROSODY_JA_URL", "http://127.0.0.1:8769"))
    parser.add_argument("--voice-store", default=str(DEFAULT_VOICE_STORE))
    parser.add_argument("--jobs", type=int, default=4, help="Render threads inside persistent daemon")
    args = parser.parse_args()

    import uvicorn

    app = create_app(
        bin_path=Path(args.bin),
        conformer_path=Path(args.conformer) if args.conformer else None,
        clone_url=args.clone_url,
        zh_prosody_url=args.zh_prosody_url,
        ja_prosody_url=args.ja_prosody_url,
        voice_store=Path(args.voice_store),
        daemon_jobs=args.jobs,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
