#!/usr/bin/env python3
"""Route A pure-physics evaluation harness for Universal Throat.

Spawns persistent `chimera render daemon`, caches CHCF0002 + CHSM0001 prosody plans,
renders 48 kHz WAVs with strict `disable_cavity: true` by default (zero neural post-filter),
and evaluates:
  - Deterministic UTMOSv2 (overall / male / female)
  - faster-whisper small.en WER (corpus / mean / sub / del / ins)
  - Acoustic diagnostics (RMS dBFS, crest factor, 6-band energy shares, tilt, flatness)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent


def _default_chimera_bin() -> Path:
    for p in (
        Path("/workspace/ut-phys/target/release/chimera"),
        Path("/opt/dlami/nvme/ut-target/release/chimera"),
        Path("/var/tmp/ut-target/release/chimera"),
    ):
        if p.exists():
            return p
    return Path("/var/tmp/ut-target/release/chimera")


DEFAULT_BIN = _default_chimera_bin()
DEFAULT_PANEL = REPO / "exp_phys/panel.json"
DEFAULT_RUNS = REPO / "exp_phys/runs"
DEFAULT_CONFORMER = REPO / "web/public/data/prosody-en.chcf.gz"
DEFAULT_SEMANTIC = REPO / "web/public/data/sem-en.chsm.gz"

os.environ.setdefault("HF_HOME", str(REPO / ".cache/hf"))
os.environ.setdefault("TORCH_HOME", str(REPO / ".cache/torch"))

BANDS = [
    ("0_300", 0.0, 300.0),
    ("300_1k", 300.0, 1000.0),
    ("1k_3k5", 1000.0, 3500.0),
    ("3k5_8k", 3500.0, 8000.0),
    ("8k_16k", 8000.0, 16000.0),
    ("16k_24k", 16000.0, 24000.0),
]

_CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "won't": "will not",
    "can't": "cannot",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "it's": "it is",
    "that's": "that is",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "i've": "i have",
    "we've": "we have",
    "they've": "they have",
    "i'll": "i will",
    "we'll": "we will",
    "he's": "he is",
    "she's": "she is",
}


def normalize_text(s: str) -> list[str]:
    s = s.lower().replace("\u2019", "'").replace("-", " ")
    for k, v in _CONTRACTIONS.items():
        s = re.sub(rf"\b{re.escape(k)}\b", v, s)
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\bthirty four\b", "thirtyfour", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []


def edit_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Return (sub, del, ins) via DP Levenshtein on words."""
    n, m = len(ref), len(hyp)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                cs, ss, ds, is_ = dp[i - 1][j - 1]
                cd, sd, dd, id_ = dp[i - 1][j]
                ci, si, di, ii = dp[i][j - 1]
                dp[i][j] = min(
                    (cs + 1, ss + 1, ds, is_),
                    (cd + 1, sd, dd + 1, id_),
                    (ci + 1, si, di, ii + 1),
                    key=lambda x: x[0],
                )
    _, s, d, ins = dp[n][m]
    return s, d, ins


def acoustic_stats(wav_path: Path) -> dict[str, Any]:
    x, sr = sf.read(str(wav_path), dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    n_nan = int(np.sum(~np.isfinite(x)))
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    crest_db = 20.0 * math.log10(max(peak, 1e-12) / max(rms, 1e-12))
    clip_frac = float(np.mean(np.abs(x) >= 0.995)) if x.size else 0.0

    # Active-frame Welch-style spectrum (2048 FFT, 512 hop)
    n_fft = 2048
    hop = 512
    win = np.hanning(n_fft)
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    sfm_vals = []
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    f_mask_mid = (freqs >= 500.0) & (freqs <= 4000.0)
    f_lo_t = (freqs >= 100.0) & (freqs <= 800.0)
    f_hi_t = (freqs >= 1500.0) & (freqs <= 6000.0)
    thresh = (rms * 0.25) ** 2
    n_frames = 0
    for i in range(0, max(0, x.size - n_fft + 1), hop):
        seg = x[i : i + n_fft]
        if float(np.mean(seg * seg)) < thresh:
            continue
        mag2 = np.abs(np.fft.rfft(seg * win)) ** 2
        psd += mag2
        m = mag2[f_mask_mid] + 1e-20
        sfm_vals.append(float(np.exp(np.mean(np.log(m))) / np.mean(m)))
        n_frames += 1
    if n_frames > 0:
        psd /= n_frames
    tot_p = float(np.sum(psd)) + 1e-20
    band_db = {}
    band_share = {}
    for name, lo, hi in BANDS:
        bm = (freqs >= lo) & (freqs < hi if hi < sr / 2 else freqs <= hi)
        bp = float(np.sum(psd[bm]))
        band_share[name] = round(bp / tot_p, 5)
        band_db[name] = round(10.0 * math.log10(max(bp / tot_p, 1e-12)), 2)
    tilt_db = round(
        10.0 * math.log10((float(np.mean(psd[f_hi_t])) + 1e-20) / (float(np.mean(psd[f_lo_t])) + 1e-20)),
        2,
    )
    return {
        "dur_s": round(x.size / sr, 3),
        "rms_db": round(rms_db, 2),
        "peak": round(peak, 4),
        "crest_db": round(crest_db, 2),
        "clip_frac": round(clip_frac, 6),
        "n_nan": n_nan,
        "tilt_1k5_6k_vs_100_800_db": tilt_db,
        "sfm_0k5_4k": round(float(np.mean(sfm_vals)) if sfm_vals else 0.0, 4),
        "band_db": band_db,
        "band_share": band_share,
    }


class ChimeraDaemon:
    def __init__(
        self,
        bin_path: Path = DEFAULT_BIN,
        conformer: Path = DEFAULT_CONFORMER,
        semantic: Path = DEFAULT_SEMANTIC,
        jobs: int = 8,
        no_cavity: bool = False,
    ):
        cmd = [
            str(bin_path),
            "render",
            "daemon",
            "--jobs",
            str(jobs),
            "--fs",
            "48000",
            "--conformer",
            str(conformer),
            "--semantic",
            str(semantic),
        ]
        if no_cavity:
            cmd.append("--no-cavity")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(REPO),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.planned: set[str] = set()
        assert self.proc.stdout and self.proc.stderr
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"chimera daemon failed to start: {err}")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            raise RuntimeError(f"chimera daemon unexpected handshake: {ready}")

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"chimera daemon exited unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"chimera daemon error: {resp}")
        return resp

    def ensure_plans(self, items: list[dict[str, Any]]) -> None:
        todo = []
        for it in items:
            if it["id"] not in self.planned:
                todo.append({
                    "id": it["id"],
                    "text": it["text"],
                    "body": it["body"],
                    "english_speech": True,
                })
        if todo:
            self._call({"cmd": "plan", "plans": todo})
            for it in todo:
                self.planned.add(it["id"])

    def get_cached_plan_info(self, items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        self.ensure_plans(items)
        resp = self._call({"cmd": "cached_plan_info", "plan_ids": [it["id"] for it in items]})
        return {row["id"]: row for row in resp["items"]}

    def render_batch(
        self,
        items: list[dict[str, Any]],
        out_dir: Path,
        *,
        disable_cavity: bool = True,
        no_cavity_spans: bool = False,
        profile_male: dict[str, Any] | None = None,
        profile_female: dict[str, Any] | None = None,
        v2_male: dict[str, Any] | None = None,
        v2_female: dict[str, Any] | None = None,
        two_mass_male: dict[str, Any] | None = None,
        two_mass_female: dict[str, Any] | None = None,
    ) -> float:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.ensure_plans(items)
        jobs = []
        for it in items:
            is_f = it["body"] == "female"
            j: dict[str, Any] = {"plan_id": it["id"], "stem": it["id"]}
            prof = profile_female if is_f else profile_male
            v2 = v2_female if is_f else v2_male
            tm = two_mass_female if is_f else two_mass_male
            if prof:
                j["profile"] = prof
            if v2:
                j["v2"] = v2
            if tm:
                j["two_mass"] = tm
            jobs.append(j)
        t0 = time.monotonic()
        self._call({
            "cmd": "render",
            "out_dir": str(out_dir),
            "disable_cavity": bool(disable_cavity),
            "no_cavity_spans": bool(no_cavity_spans),
            "jobs": jobs,
        })
        return time.monotonic() - t0

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._call({"cmd": "quit"})
            except Exception:
                self.proc.kill()
            self.proc.wait(timeout=10)


class Scorer:
    def __init__(
        self,
        need_whisper: bool = True,
        device: str = "auto",
        whisper_device: str = "auto",
        batch_size: int = 0,
        num_workers: int = -1,
    ):
        import random
        import torch
        import utmosv2
        import utmosv2.dataset._utils as _ut_u
        import utmosv2.dataset.multi_spec as _ut_ms
        import utmosv2.dataset.ssl as _ut_ssl

        def _center_crop(y: np.ndarray, length: int) -> np.ndarray:
            if y.shape[0] <= length:
                return y
            start = (y.shape[0] - length) // 2
            return y[start : start + length]

        _ut_u.select_random_start = _center_crop
        _ut_ms.select_random_start = _center_crop
        _ut_ssl.select_random_start = _center_crop
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.is_cuda = self.device.startswith("cuda")
        if self.is_cuda:
            torch.cuda.manual_seed_all(42)
            torch.set_num_threads(min(8, os.cpu_count() or 4))
            self.batch_size = batch_size if batch_size > 0 else 16
            self.num_workers = num_workers if num_workers >= 0 else 4
        else:
            torch.set_num_threads(min(4, os.cpu_count() or 4))
            self.batch_size = batch_size if batch_size > 0 else 8
            self.num_workers = num_workers if num_workers >= 0 else 0

        self.utmos = utmosv2.create_model(pretrained=True)
        if self.is_cuda:
            self.utmos = self.utmos.to(self.device)
        self.utmos.eval()

        self.whisper = None
        self.whisper_device = "cpu"
        if need_whisper:
            from faster_whisper import WhisperModel

            try_cuda = whisper_device == "cuda" or (whisper_device == "auto" and self.is_cuda)
            if try_cuda:
                try:
                    self.whisper = WhisperModel("small.en", device="cuda", compute_type="float16")
                    self.whisper_device = "cuda"
                except Exception as exc:
                    if whisper_device == "cuda":
                        raise
                    print(f"[Scorer] Whisper CUDA unavailable ({exc}); falling back to CPU int8", flush=True)
                    self.whisper = None
            if self.whisper is None:
                n_thr = min(16, os.cpu_count() or 8)
                self.whisper = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=n_thr)
                self.whisper_device = "cpu"

    def score_utmos_dir(self, wav_dir: Path, items: list[dict[str, Any]]) -> dict[str, float]:
        # Call deterministic center-crop UTMOSv2 prediction (0.0000 jitter across repeats)
        import inspect
        import random
        import torch

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        if self.is_cuda:
            torch.cuda.manual_seed_all(42)

        sig = inspect.signature(self.utmos.predict)
        kwargs: dict[str, Any] = {
            "input_dir": str(wav_dir),
            "val_list": [it["id"] for it in items],
            "device": self.device,
            "num_workers": self.num_workers,
            "batch_size": self.batch_size,
        }
        if "remove_silent_section" in sig.parameters:
            kwargs["remove_silent_section"] = False
        if "verbose" in sig.parameters:
            kwargs["verbose"] = False
        rows = self.utmos.predict(**kwargs)
        by_id: dict[str, float] = {}
        for r in rows:
            fp = r.get("file_path") or r.get("path") or r.get("file") or ""
            sid = Path(fp).stem
            val = float(r.get("predicted_mos", r.get("score", r.get("mos", 0.0))))
            by_id[sid] = val
        return {it["id"]: by_id[it["id"]] for it in items}

    def score_whisper(self, wav_path: Path, ref_text: str) -> dict[str, Any]:
        assert self.whisper is not None
        import soxr

        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = soxr.resample(audio, sr, 16000).astype(np.float32)
        segs, _ = self.whisper.transcribe(audio, language="en", beam_size=1, vad_filter=False)
        hyp_text = " ".join(s.text.strip() for s in segs).strip()
        ref = normalize_text(ref_text)
        hyp = normalize_text(hyp_text)
        sub, dele, ins = edit_ops(ref, hyp)
        errs = sub + dele + ins
        wer = errs / max(1, len(ref))
        return {
            "ref": ref_text,
            "hyp": hyp_text,
            "n_words": len(ref),
            "sub": sub,
            "del": dele,
            "ins": ins,
            "errs": errs,
            "wer": round(wer, 5),
        }


def summarize_items(per_item: list[dict[str, Any]]) -> dict[str, Any]:
    def grp(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {}
        out: dict[str, Any] = {
            "n": n,
            "utmosv2": round(float(np.mean([r["utmosv2"] for r in sub])), 4),
            "rms_db": round(float(np.mean([r["acoustics"]["rms_db"] for r in sub])), 2),
            "crest_db": round(float(np.mean([r["acoustics"]["crest_db"] for r in sub])), 2),
            "tilt_db": round(float(np.mean([r["acoustics"]["tilt_1k5_6k_vs_100_800_db"] for r in sub])), 2),
            "sfm_0k5_4k": round(float(np.mean([r["acoustics"]["sfm_0k5_4k"] for r in sub])), 4),
            "band_db": {
                b[0]: round(float(np.mean([r["acoustics"]["band_db"][b[0]] for r in sub])), 2)
                for b in BANDS
            },
        }
        if "whisper" in sub[0]:
            tot_w = sum(r["whisper"]["n_words"] for r in sub)
            tot_e = sum(r["whisper"]["errs"] for r in sub)
            out["wer_corpus"] = round(tot_e / max(1, tot_w), 5)
            out["wer_mean"] = round(float(np.mean([r["whisper"]["wer"] for r in sub])), 5)
            out["wer_errs"] = tot_e
            out["wer_words"] = tot_w
        return out

    return {
        "all": grp(per_item),
        "male": grp([r for r in per_item if r["body"] == "male"]),
        "female": grp([r for r in per_item if r["body"] == "female"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--splits", default="dev16,held16")
    ap.add_argument("--bin", "--chimera-bin", dest="bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    ap.add_argument("--disable-cavity", type=int, default=1)
    ap.add_argument("--no-cavity-spans", type=int, default=0)
    ap.add_argument("--config-json", type=Path, default=None, help="Optional JSON with profile_male/female, v2_male/female, two_mass_male/female")
    ap.add_argument("--skip-whisper", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cuda:0", "cpu"])
    ap.add_argument("--whisper-device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=-1)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    panel = json.loads(args.panel.read_text())
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    cfg = json.loads(args.config_json.read_text()) if args.config_json else {}

    run_dir = DEFAULT_RUNS / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
    scorer = Scorer(
        need_whisper=not args.skip_whisper,
        device=args.device,
        whisper_device=args.whisper_device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    report: dict[str, Any] = {
        "run_id": args.run_id,
        "bin": str(args.bin),
        "device": scorer.device,
        "whisper_device": scorer.whisper_device,
        "disable_cavity": bool(args.disable_cavity),
        "no_cavity_spans": bool(args.no_cavity_spans),
        "config": cfg,
        "splits": {},
    }
    try:
        for sp in splits:
            items = panel[sp]
            wav_dir = run_dir / sp
            rt = daemon.render_batch(
                items,
                wav_dir,
                disable_cavity=bool(args.disable_cavity),
                no_cavity_spans=bool(args.no_cavity_spans),
                profile_male=cfg.get("profile_male"),
                profile_female=cfg.get("profile_female"),
                v2_male=cfg.get("v2_male"),
                v2_female=cfg.get("v2_female"),
                two_mass_male=cfg.get("two_mass_male"),
                two_mass_female=cfg.get("two_mass_female"),
            )
            tu0 = time.monotonic()
            uv2 = scorer.score_utmos_dir(wav_dir, items)
            tu = time.monotonic() - tu0
            tw0 = time.monotonic()
            per_item = []
            for it in items:
                wp = wav_dir / f"{it['id']}.wav"
                rec: dict[str, Any] = {
                    "id": it["id"],
                    "body": it["body"],
                    "cat": it["cat"],
                    "utmosv2": round(uv2[it["id"]], 4),
                    "acoustics": acoustic_stats(wp),
                }
                if not args.skip_whisper:
                    rec["whisper"] = scorer.score_whisper(wp, it["text"])
                per_item.append(rec)
            tw = time.monotonic() - tw0
            st = tu + tw
            summary = summarize_items(per_item)
            report["splits"][sp] = {
                "render_s": round(rt, 2),
                "utmos_s": round(tu, 2),
                "whisper_s": round(tw, 2),
                "score_s": round(st, 2),
                "summary": summary,
                "items": per_item,
            }
            a = summary["all"]
            m = summary["male"]
            f = summary["female"]
            wer_str = f" WER={a['wer_corpus']*100:.2f}% ({a['wer_errs']}/{a['wer_words']})" if "wer_corpus" in a else ""
            print(
                f"[{args.run_id} / {sp}] UV2={a['utmosv2']:.4f} (M={m['utmosv2']:.4f}, F={f['utmosv2']:.4f})"
                f"{wer_str} crest={a['crest_db']:.2f}dB tilt={a['tilt_db']:.2f}dB sfm={a['sfm_0k5_4k']:.4f}"
                f" render={rt:.2f}s utmos={tu:.2f}s whisper={tw:.2f}s total={rt+st:.2f}s",
                flush=True,
            )
    finally:
        daemon.close()

    out_path = run_dir / "metrics.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
