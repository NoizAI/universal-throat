#!/usr/bin/env python3
"""GPU-native Perceptual Studio-Match Scorer for pure-physics optimization.

Replaces raw UTMOSv2 reward-hacking with a multi-metric perceptual distance to offline
reference speech (`B_ref_chcv0008/dev16/<id>.wav` — ONLY an offline loss target; synthesis
remains 100% pure Rust FDTD with `disable_cavity: true`, 0 neural vocoder, 0 text leakage):

  - WavLM-Base-Plus shallow layers L1-3 (acoustic timbre, buzziness, breathiness)
  - WavLM-Base-Plus mid layers L5-7 (phonetic & prosodic naturalness)
  - Multi-Resolution STFT (n_fft = 512, 1024, 2048 @ 24 kHz: SC + Log-Mag L1)
  - 80-bin Log-Mel L1 + 14-band LTAS L1
  - Peak-to-Valley dB penalty (0.3-4 kHz, penalizes PVC-pipe narrow formant needles!)
  - faster-whisper small.en WER guardrail
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
from transformers import AutoModel

from eval_harness import REPO, edit_ops, normalize_text

SR_WAVLM = 16000
SR_SPEC = 24000
TARGET_RMS = 10.0 ** (-23.0 / 20.0)
LTAS_EDGES = [0, 80, 150, 300, 500, 800, 1200, 1800, 2600, 3600, 5000, 7000, 10000, 12000]


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_fb(sr: int, n_fft: int, n_mels: int = 80, fmin: float = 60.0, fmax: float = 11500.0) -> torch.Tensor:
    n_freqs = n_fft // 2 + 1
    freqs = torch.linspace(0.0, sr / 2.0, n_freqs)
    m_lo, m_hi = _hz_to_mel(fmin), _hz_to_mel(fmax)
    m_pts = torch.linspace(m_lo, m_hi, n_mels + 2)
    f_pts = torch.tensor([_mel_to_hz(float(m)) for m in m_pts])
    fb = torch.zeros(n_mels, n_freqs)
    for i in range(n_mels):
        fl, fc, fr = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (freqs - fl) / (fc - fl + 1e-8)
        dn = (fr - freqs) / (fr - fc + 1e-8)
        fb[i] = torch.clamp(torch.minimum(up, dn), min=0.0)
    # Slaney-style area norm
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels] + 1e-8)
    fb *= enorm[:, None]
    return fb


def load_norm_24k_16k(path: Path, need_16k: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """Load WAV once, active-RMS normalize to -23 dBFS, return (wav_24k, wav_16k_or_None) float32."""
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = x - float(np.mean(x))
    win = max(1, int(round(sr * 0.02)))
    if x.size >= win:
        n_fr = x.size // win
        fr_rms = np.sqrt(np.mean(x[: n_fr * win].reshape(n_fr, win) ** 2, axis=1) + 1e-12)
        pk = float(np.percentile(fr_rms, 98)) + 1e-12
        mask = fr_rms >= pk * (10.0 ** (-28.0 / 20.0))
        rms = float(np.sqrt(np.mean(fr_rms[mask] ** 2) + 1e-12)) if np.any(mask) else float(np.sqrt(np.mean(x * x) + 1e-12))
    else:
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms > 1e-7:
        x = x * (TARGET_RMS / rms)
    x24 = soxr.resample(x, sr, SR_SPEC).astype(np.float32) if sr != SR_SPEC else x.astype(np.float32)
    x24 = np.clip(x24, -1.0, 1.0)
    if not need_16k:
        return x24, None
    x16 = soxr.resample(x, sr, SR_WAVLM).astype(np.float32) if sr != SR_WAVLM else x.astype(np.float32)
    return x24, x16


def _load_norm_mono(path: Path) -> tuple[np.ndarray, np.ndarray]:
    x24, x16 = load_norm_24k_16k(path, need_16k=True)
    assert x16 is not None
    return x24, x16


class PerceptualScorer:
    def __init__(
        self,
        *,
        items: list[dict[str, Any]],
        ref_dir: Path = REPO / "exp_phys/runs/B_ref_chcv0008/dev16",
        device: str = "cuda:0",
        need_whisper: bool = True,
        whisper_device: str = "auto",
        wavlm_model_id: str = "microsoft/wavlm-base-plus",
        batch_size: int = 32,
    ):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.is_cuda = self.device.type == "cuda"
        self.batch_size = batch_size
        torch.set_num_threads(1)

        self.wavlm = AutoModel.from_pretrained(wavlm_model_id)
        # Early-exit: only layers 1-3 and 5-7 are used; drop layers 8-12 to save ~40% forward cost.
        self.wavlm.encoder.layers = self.wavlm.encoder.layers[:7]
        self.wavlm = self.wavlm.to(self.device).eval()
        for p in self.wavlm.parameters():
            p.requires_grad_(False)

        self.stft_cfgs = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
        self.windows = {n: torch.hann_window(n, device=self.device) for n, _, _ in self.stft_cfgs}
        self.mel_fb = _build_mel_fb(SR_SPEC, 1024, n_mels=80, fmin=60.0, fmax=11500.0).to(self.device)
        freqs2048 = torch.linspace(0.0, SR_SPEC / 2.0, 1025, device=self.device)
        self.mid_mask = (freqs2048 >= 300.0) & (freqs2048 <= 4000.0)
        self.ltas_masks = [(freqs2048 >= a) & (freqs2048 < b) for a, b in zip(LTAS_EDGES[:-1], LTAS_EDGES[1:])]

        # Precompute reference features for every target utterance ID
        self.refs: dict[str, dict[str, Any]] = {}
        ref_ids = [it["id"] for it in items]
        ref_paths = [ref_dir / f"{uid}.wav" for uid in ref_ids]
        feats = self._extract_features_batch(ref_paths)
        for uid, fdict in zip(ref_ids, feats):
            self.refs[uid] = fdict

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
                    print(f"[PerceptualScorer] Whisper CUDA unavailable ({exc}); fallback CPU int8", flush=True)
            if self.whisper is None:
                self.whisper = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=8)
                self.whisper_device = "cpu"

    def close(self) -> None:
        pass

    @torch.no_grad()
    def _extract_wavlm_batch(self, wavs_16k: list[np.ndarray]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for s in range(0, len(wavs_16k), self.batch_size):
            chunk = wavs_16k[s : s + self.batch_size]
            lens = [w.shape[0] for w in chunk]
            max_l = max(lens)
            buf = np.zeros((len(chunk), max_l), dtype=np.float32)
            mask = np.zeros((len(chunk), max_l), dtype=np.int64)
            for i, w in enumerate(chunk):
                # WavLM expects zero-mean unit-variance input per utterance
                wn = w - float(np.mean(w))
                std = float(np.std(wn))
                if std > 1e-6:
                    wn = wn / std
                buf[i, : w.shape[0]] = wn
                mask[i, : w.shape[0]] = 1
            x_t = torch.from_numpy(buf).to(self.device, non_blocking=True)
            m_t = torch.from_numpy(mask).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.is_cuda):
                hs = self.wavlm(input_values=x_t, attention_mask=m_t, output_hidden_states=True).hidden_states
            # Layers 1..3 (shallow acoustic timbre/buzz/breath) and 5..7 (mid phonetic/naturalness)
            h_lo = torch.stack([hs[1].float(), hs[2].float(), hs[3].float()], dim=0).mean(dim=0)
            h_mid = torch.stack([hs[5].float(), hs[6].float(), hs[7].float()], dim=0).mean(dim=0)
            for i, l in enumerate(lens):
                t_frames = max(1, (l - 400) // 320 + 1)
                t_frames = min(t_frames, h_lo.shape[1])
                out.append((h_lo[i, :t_frames].contiguous(), h_mid[i, :t_frames].contiguous()))
        return out

    @torch.no_grad()
    def _extract_spec_single(self, w24: np.ndarray) -> dict[str, Any]:
        x = torch.from_numpy(w24).to(self.device)
        mags: dict[int, torch.Tensor] = {}
        for n_fft, hop, win_l in self.stft_cfgs:
            win = self.windows[win_l]
            Z = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=win_l, window=win, return_complex=True)
            mags[n_fft] = Z.abs()  # (F, T)
        # 80-bin Log-Mel from n_fft=1024
        pow1024 = mags[1024] ** 2
        mel = torch.matmul(self.mel_fb, pow1024)
        log_mel = torch.log(mel.clamp_min(1e-8))
        # Active-frame mask & Peak-to-Valley (0.3-4 kHz) from n_fft=2048
        pow2048 = mags[2048] ** 2
        fr_e = pow2048.mean(dim=0)
        act = fr_e > (fr_e.max() * 1e-3)
        if not bool(act.any()):
            act = torch.ones_like(fr_e, dtype=torch.bool)
        pow_act = pow2048[:, act]
        log_p_mid = 10.0 * torch.log10(pow_act[self.mid_mask].clamp_min(1e-12))
        p95 = torch.quantile(log_p_mid, 0.95, dim=0)
        p15 = torch.quantile(log_p_mid, 0.15, dim=0)
        p2v = float((p95 - p15).mean().item())
        # 13-band LTAS (dB re total active power)
        psd = pow_act.mean(dim=1)
        tot = psd.sum().clamp_min(1e-12)
        ltas = torch.stack([10.0 * torch.log10((psd[m].sum() / tot).clamp_min(1e-12)) for m in self.ltas_masks])
        return {
            "mags": mags,
            "log_mel": log_mel,
            "p2v": p2v,
            "ltas": ltas,
        }

    def _extract_features_batch(self, wav_paths: list[Path], return_wavs: bool = False) -> Any:
        wavs_24: list[np.ndarray] = []
        wavs_16: list[np.ndarray] = []
        for p in wav_paths:
            w24, w16 = _load_norm_mono(p)
            wavs_24.append(w24)
            wavs_16.append(w16)
        wlm = self._extract_wavlm_batch(wavs_16)
        out = []
        for w24, (h_lo, h_mid) in zip(wavs_24, wlm):
            sp = self._extract_spec_single(w24)
            sp["h_lo"] = h_lo
            sp["h_mid"] = h_mid
            out.append(sp)
        if return_wavs:
            return out, wavs_24
        return out

    @torch.no_grad()
    def _compare_pair(self, pred: dict[str, Any], ref: dict[str, Any]) -> dict[str, float]:
        # WavLM shallow L1-3 & mid L5-7 (time-aligned, cropped to min T)
        t_lo = min(pred["h_lo"].shape[0], ref["h_lo"].shape[0])
        pl, rl = pred["h_lo"][:t_lo], ref["h_lo"][:t_lo]
        wavlm_lo_t = (1.0 - F.cosine_similarity(pl, rl, dim=-1).mean()) + 0.5 * (pl - rl).abs().mean()

        t_m = min(pred["h_mid"].shape[0], ref["h_mid"].shape[0])
        pm, rm = pred["h_mid"][:t_m], ref["h_mid"][:t_m]
        wavlm_mid_t = (1.0 - F.cosine_similarity(pm, rm, dim=-1).mean()) + 0.5 * (pm - rm).abs().mean()

        # MR-STFT (Spectral Convergence + Log-Mag L1)
        stft_terms = []
        for n_fft, _, _ in self.stft_cfgs:
            a, b = pred["mags"][n_fft], ref["mags"][n_fft]
            T = min(a.shape[1], b.shape[1])
            a, b = a[:, :T], b[:, :T]
            sc = torch.linalg.norm(b - a) / (torch.linalg.norm(b) + 1e-7)
            lm = (torch.log(a.clamp_min(1e-5)) - torch.log(b.clamp_min(1e-5))).abs().mean()
            stft_terms.append(sc + lm)
        mr_stft_t = torch.stack(stft_terms).mean()

        # 80-bin Log-Mel L1 + 13-band LTAS L1 (scaled cleanly)
        Tm = min(pred["log_mel"].shape[1], ref["log_mel"].shape[1])
        mel_l1_t = (pred["log_mel"][:, :Tm] - ref["log_mel"][:, :Tm]).abs().mean()
        ltas_l1_t = (pred["ltas"] - ref["ltas"]).abs().mean() / 6.0

        # Single GPU->CPU sync for all scalar metrics
        vals = torch.stack([wavlm_lo_t, wavlm_mid_t, mr_stft_t, mel_l1_t, ltas_l1_t]).cpu().tolist()
        wavlm_lo, wavlm_mid, mr_stft, mel_l1, ltas_l1 = vals

        # Peak-to-Valley penalty (PVC-pipe sharpness)
        p2v_pen = abs(pred["p2v"] - ref["p2v"]) / 10.0

        loss_perc = (
            2.5 * wavlm_lo
            + 1.5 * wavlm_mid
            + 0.6 * mr_stft
            + 0.4 * (mel_l1 + ltas_l1)
            + 0.3 * p2v_pen
        )
        return {
            "loss_perc": loss_perc,
            "wavlm_lo": wavlm_lo,
            "wavlm_mid": wavlm_mid,
            "mr_stft": mr_stft,
            "mel_l1": mel_l1,
            "ltas_l1": ltas_l1 * 6.0,
            "p2v_pred": pred["p2v"],
            "p2v_ref": ref["p2v"],
            "p2v_pen": p2v_pen,
        }

    def score_whisper(self, wav_path: Path, ref_text: str) -> dict[str, Any]:
        assert self.whisper is not None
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
        return {
            "ref": ref_text,
            "hyp": hyp_text,
            "n_words": len(ref),
            "sub": sub,
            "del": dele,
            "ins": ins,
            "errs": errs,
            "wer": round(errs / max(1, len(ref)), 5),
        }

    def score_items_paths(
        self,
        wav_paths: list[Path],
        item_ids: list[str],
        ref_texts: list[str],
        *,
        with_whisper: bool = True,
        return_wavs_24k: bool = False,
    ) -> Any:
        if return_wavs_24k:
            feats, wavs_24 = self._extract_features_batch(wav_paths, return_wavs=True)
        else:
            feats = self._extract_features_batch(wav_paths, return_wavs=False)
            wavs_24 = None
        out: list[dict[str, Any]] = []
        for wp, uid, rt, fd in zip(wav_paths, item_ids, ref_texts, feats):
            rec = self._compare_pair(fd, self.refs[uid])
            if with_whisper and self.whisper is not None:
                rec["whisper"] = self.score_whisper(wp, rt)
            out.append(rec)
        if return_wavs_24k:
            return out, wavs_24
        return out


def _self_test() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="B_ref_chcv0008,B0_pure_fdtd,RouteA_Iter1")
    ap.add_argument("--split", default="dev16")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    panel = json.loads((REPO / "exp_phys/panel.json").read_text())[args.split]
    scorer = PerceptualScorer(
        items=panel,
        ref_dir=REPO / "exp_phys/runs/B_ref_chcv0008" / args.split,
        device=args.device,
        need_whisper=True,
    )
    print(f"PerceptualScorer loaded on {scorer.device}, whisper={scorer.whisper_device}", flush=True)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        wd = REPO / "exp_phys/runs" / arm / args.split
        if not wd.exists():
            print(f"SKIP missing {wd}")
            continue
        paths = [wd / f"{it['id']}.wav" for it in panel]
        ids = [it["id"] for it in panel]
        texts = [it["text"] for it in panel]
        # warmup once for B_ref
        t0 = time.monotonic()
        recs = scorer.score_items_paths(paths, ids, texts, with_whisper=True)
        dt = time.monotonic() - t0
        for grp, flt in [("ALL", lambda i: True), ("M", lambda i: panel[i]["body"] == "male"), ("F", lambda i: panel[i]["body"] == "female")]:
            sub = [r for i, r in enumerate(recs) if flt(i)]
            lp = float(np.mean([r["loss_perc"] for r in sub]))
            wl = float(np.mean([r["wavlm_lo"] for r in sub]))
            wm = float(np.mean([r["wavlm_mid"] for r in sub]))
            ms = float(np.mean([r["mr_stft"] for r in sub]))
            ml = float(np.mean([r["mel_l1"] for r in sub]))
            lt = float(np.mean([r["ltas_l1"] for r in sub]))
            pv = float(np.mean([r["p2v_pred"] for r in sub]))
            wer = sum(r["whisper"]["errs"] for r in sub) / max(1, sum(r["whisper"]["n_words"] for r in sub))
            print(
                f"{arm:16s} {grp:3s} | loss_perc={lp:.4f} w_lo={wl:.4f} w_mid={wm:.4f} "
                f"stft={ms:.4f} mel={ml:.4f} ltas_dB={lt:.2f} p2v={pv:.2f}dB wer={wer*100:.2f}% (dt={dt:.2f}s)"
            )


if __name__ == "__main__":
    _self_test()
