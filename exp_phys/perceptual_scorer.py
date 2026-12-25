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
from concurrent.futures import ThreadPoolExecutor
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
SR_48 = 48000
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


def _compute_hf48_db(x: np.ndarray, sr: int) -> tuple[float, float] | None:
    """Fast active-frame 8-12 kHz and 12-16 kHz band shares (dB re total power) from native >=40k audio."""
    if sr < 40000 or x.size < 2048:
        return None
    win, hop = 2048, 1024
    n_fr = max(1, (x.size - win) // hop + 1)
    stride = max(1, n_fr // 48)
    hann = np.hanning(win).astype(np.float32)
    frames = np.stack([x[i * hop : i * hop + win] * hann for i in range(0, n_fr, stride)], axis=0)
    pow_sp = np.abs(np.fft.rfft(frames, n=win, axis=1)) ** 2
    fr_e = pow_sp.mean(axis=1)
    act = fr_e > (fr_e.max() * 1e-3)
    if not np.any(act):
        act = np.ones_like(fr_e, dtype=bool)
    psd = pow_sp[act].mean(axis=0)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    tot = float(psd.sum()) + 1e-18
    m_8_12 = (freqs >= 8000.0) & (freqs < 12000.0)
    m_12_16 = (freqs >= 12000.0) & (freqs < 16000.0)
    db_8_12 = float(10.0 * math.log10(float(psd[m_8_12].sum()) / tot + 1e-18))
    db_12_16 = float(10.0 * math.log10(float(psd[m_12_16].sum()) / tot + 1e-18))
    return (db_8_12, db_12_16)


def load_norm_24k_16k(
    path: Path,
    need_16k: bool = True,
    return_raw_16k: bool = False,
    return_hf48: bool = False,
    return_wavs_48k: bool = False,
) -> Any:
    """Load WAV once, active-RMS normalize to -23 dBFS, return (wav_24k, wav_16k_or_None[, raw_16k][, hf48][, wav_48k])."""
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    hf48 = _compute_hf48_db(x, sr) if return_hf48 else None
    raw_16k = (soxr.resample(x, sr, SR_WAVLM).astype(np.float32) if sr != SR_WAVLM else x.astype(np.float32)) if return_raw_16k else None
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
        out: list[Any] = [x24, None]
    else:
        x16 = soxr.resample(x, sr, SR_WAVLM).astype(np.float32) if sr != SR_WAVLM else x.astype(np.float32)
        out = [x24, x16]
    if return_raw_16k:
        out.append(raw_16k)
    if return_hf48:
        out.append(hf48)
    if return_wavs_48k:
        x48 = soxr.resample(x, sr, SR_48).astype(np.float32) if sr != SR_48 else x.astype(np.float32)
        out.append(np.clip(x48, -1.0, 1.0))
    return tuple(out)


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
        hf48_weight: float = 0.0,
        abs_weight: float = 0.0,
        codec48_weight: float = 0.0,
        phone_weight: float = 0.0,
        ctc_weight: float = 0.0,
        plan_segments: dict[str, dict[str, Any]] | None = None,
        load_threads: int = 4,
    ):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.is_cuda = self.device.type == "cuda"
        self.batch_size = batch_size
        self.hf48_weight = float(hf48_weight)
        self.abs_weight = float(abs_weight)
        self.codec48_weight = float(codec48_weight)
        self.phone_weight = float(phone_weight)
        self.ctc_weight = float(ctc_weight)
        self.load_threads = max(1, int(load_threads))
        self.need_48k = (self.hf48_weight > 0.0) or (self.abs_weight > 0.0) or (self.codec48_weight > 0.0) or (self.phone_weight > 0.0)
        torch.set_num_threads(1)

        self.wavlm = AutoModel.from_pretrained(wavlm_model_id)
        # Early-exit: only layers 1-3 and 5-7 are used; drop layers 8-12 to save ~40% forward cost.
        self.wavlm.encoder.layers = self.wavlm.encoder.layers[:7]
        self.wavlm = self.wavlm.to(self.device).eval()
        for p in self.wavlm.parameters():
            p.requires_grad_(False)

        self.stft_cfgs = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
        self.windows = {n: torch.hann_window(n, device=self.device) for n, _, _ in self.stft_cfgs}
        self.win48_2048 = torch.hann_window(2048, device=self.device)
        self.mel_fb = _build_mel_fb(SR_SPEC, 1024, n_mels=80, fmin=60.0, fmax=11500.0).to(self.device)
        freqs2048 = torch.linspace(0.0, SR_SPEC / 2.0, 1025, device=self.device)
        self.mid_mask = (freqs2048 >= 300.0) & (freqs2048 <= 4000.0)
        self.ltas_masks = [(freqs2048 >= a) & (freqs2048 < b) for a, b in zip(LTAS_EDGES[:-1], LTAS_EDGES[1:])]
        freqs48 = torch.linspace(0.0, SR_48 / 2.0, 1025, device=self.device)
        self.hf48_m_8_12 = (freqs48 >= 8000.0) & (freqs48 < 12000.0)
        self.hf48_m_12_16 = (freqs48 >= 12000.0) & (freqs48 < 16000.0)

        self.abs_ext = None
        if self.abs_weight > 0.0:
            from physical_observables import PhysicalObservablesExtractor

            self.abs_ext = PhysicalObservablesExtractor(self.device)

        self.codec48 = None
        if self.codec48_weight > 0.0:
            from codec_scorer import Codec48Scorer

            self.codec48 = Codec48Scorer(device=self.device, batch_size=16)

        self.phone_scorer = None
        if self.phone_weight > 0.0:
            if not plan_segments:
                raise ValueError("plan_segments is required when phone_weight > 0")
            from phoneme_scorer import PhonemeAlignedScorer

            self.phone_scorer = PhonemeAlignedScorer(plan_segments, device=self.device)

        self.ctc_scorer = None
        if self.ctc_weight > 0.0:
            from phoneme_scorer import CTCScorer

            self.ctc_scorer = CTCScorer(device=self.device, batch_size=16)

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
    def _extract_spec_single(self, w24: np.ndarray, w48: np.ndarray | None = None) -> dict[str, Any]:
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
        out: dict[str, Any] = {
            "mags": mags,
            "log_mel": log_mel,
            "p2v": p2v,
            "ltas": ltas,
        }
        mag48 = None
        pow48_1024 = None
        if w48 is not None and self.need_48k and w48.size >= 2048:
            x48 = torch.from_numpy(w48).to(self.device)
            mag48 = torch.stft(x48, n_fft=2048, hop_length=512, win_length=2048, window=self.win48_2048, return_complex=True).abs()
            if self.hf48_weight > 0.0 or self.abs_ext is not None:
                pow48_full = mag48.square()
                pow48_1024 = pow48_full[:, ::2]
                if self.hf48_weight > 0.0:
                    fe48 = pow48_1024.mean(dim=0)
                    a48 = fe48 > (fe48.max() * 1e-3)
                    if not bool(a48.any()):
                        a48 = torch.ones_like(fe48, dtype=torch.bool)
                    psd48 = pow48_1024[:, a48].mean(dim=1)
                    t48 = psd48.sum().clamp_min(1e-18)
                    d8 = float((10.0 * torch.log10((psd48[self.hf48_m_8_12].sum() / t48).clamp_min(1e-18))).item())
                    d12 = float((10.0 * torch.log10((psd48[self.hf48_m_12_16].sum() / t48).clamp_min(1e-18))).item())
                    out["hf48"] = (d8, d12)
            if self.phone_scorer is not None:
                out["mag48"] = mag48
        if self.abs_ext is not None:
            out["abs"] = self.abs_ext.extract(pow2048, x, pow48_1024)
        return out

    def _extract_features_batch(
        self, wav_paths: list[Path], return_wavs: bool = False, return_raw_16k: bool = False
    ) -> Any:
        want_48 = self.need_48k
        want_raw16 = return_raw_16k or (self.ctc_scorer is not None)
        if self.load_threads > 1 and len(wav_paths) > 1:
            with ThreadPoolExecutor(max_workers=min(self.load_threads, len(wav_paths))) as ex:
                loaded = list(
                    ex.map(
                        lambda p: load_norm_24k_16k(
                            p, need_16k=True, return_raw_16k=want_raw16, return_hf48=False, return_wavs_48k=want_48
                        ),
                        wav_paths,
                    )
                )
        else:
            loaded = [
                load_norm_24k_16k(
                    p, need_16k=True, return_raw_16k=want_raw16, return_hf48=False, return_wavs_48k=want_48
                )
                for p in wav_paths
            ]
        wavs_24: list[np.ndarray] = []
        wavs_16: list[np.ndarray] = []
        raws_16: list[np.ndarray] = []
        wavs_48: list[np.ndarray] = []
        for res in loaded:
            wavs_24.append(res[0])
            wavs_16.append(res[1])
            idx = 2
            if want_raw16:
                raws_16.append(res[idx])
                idx += 1
            if want_48:
                wavs_48.append(res[idx])
        wlm = self._extract_wavlm_batch(wavs_16)
        c48_list = self.codec48.extract_batch(wavs_48) if (self.codec48 is not None and wavs_48) else None
        ctc_list = self.ctc_scorer.extract_log_probs_batch(raws_16) if (self.ctc_scorer is not None and raws_16) else None
        out = []
        for i, (w24, (h_lo, h_mid)) in enumerate(zip(wavs_24, wlm)):
            w48 = wavs_48[i] if want_48 else None
            sp = self._extract_spec_single(w24, w48)
            sp["h_lo"] = h_lo
            sp["h_mid"] = h_mid
            if c48_list is not None:
                sp["codec48"] = c48_list[i]
            if ctc_list is not None:
                sp["ctc"] = ctc_list[i]
            out.append(sp)
        if return_wavs and return_raw_16k:
            return out, wavs_24, raws_16
        if return_wavs:
            return out, wavs_24
        if return_raw_16k:
            return out, raws_16
        return out

    @torch.no_grad()
    def _compare_pair(self, pred: dict[str, Any], ref: dict[str, Any], uid: str | None = None) -> dict[str, float]:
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
        out_d: dict[str, float] = {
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
        if self.hf48_weight > 0.0 and "hf48" in pred and "hf48" in ref:
            p8, p12 = pred["hf48"]
            r8, r12 = ref["hf48"]
            hf48_l1 = 0.5 * (abs(p8 - r8) + abs(p12 - r12)) / 6.0
            loss_perc = loss_perc + self.hf48_weight * hf48_l1
            out_d["hf48_l1_db"] = round(hf48_l1 * 6.0, 2)
        if self.abs_ext is not None and "abs" in pred and "abs" in ref:
            ac = self.abs_ext.compare(pred["abs"], ref["abs"])
            loss_perc = loss_perc + self.abs_weight * ac["loss_abs"]
            out_d.update(ac)
        if self.codec48 is not None and "codec48" in pred and "codec48" in ref:
            cc = self.codec48.compare(pred["codec48"], ref["codec48"])
            loss_perc = loss_perc + self.codec48_weight * cc["loss_codec48"]
            out_d.update(cc)
        if self.phone_scorer is not None and uid is not None:
            pc = self.phone_scorer.compare(
                uid,
                pred["mags"][1024],
                ref["mags"][1024],
                pred["h_lo"],
                ref["h_lo"],
                pred.get("mag48"),
                ref.get("mag48"),
            )
            loss_perc = loss_perc + self.phone_weight * pc["loss_phone"]
            out_d.update(pc)
        if self.ctc_scorer is not None and "ctc" in pred and "ctc" in ref:
            ctc_d = self.ctc_scorer.compare(pred["ctc"], ref["ctc"])
            loss_perc = loss_perc + self.ctc_weight * ctc_d
            out_d["loss_ctc"] = ctc_d
        out_d["loss_perc"] = loss_perc
        return out_d

    def score_whisper_audio(self, audio_16k: np.ndarray, ref_text: str) -> dict[str, Any]:
        assert self.whisper is not None
        segs, _ = self.whisper.transcribe(audio_16k, language="en", beam_size=1, vad_filter=False)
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

    def score_whisper(self, wav_path: Path, ref_text: str) -> dict[str, Any]:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = soxr.resample(audio, sr, 16000).astype(np.float32)
        return self.score_whisper_audio(audio, ref_text)

    def score_items_paths(
        self,
        wav_paths: list[Path],
        item_ids: list[str],
        ref_texts: list[str],
        *,
        with_whisper: bool = True,
        return_wavs_24k: bool = False,
        return_raw_16k: bool = False,
        whisper_indices: set[int] | None = None,
    ) -> Any:
        need_w = with_whisper and self.whisper is not None
        need_r16 = need_w or return_raw_16k
        if return_wavs_24k and need_r16:
            feats, wavs_24, raws_16 = self._extract_features_batch(wav_paths, return_wavs=True, return_raw_16k=True)
        elif return_wavs_24k:
            feats, wavs_24 = self._extract_features_batch(wav_paths, return_wavs=True, return_raw_16k=False)
            raws_16 = None
        elif need_r16:
            feats, raws_16 = self._extract_features_batch(wav_paths, return_wavs=False, return_raw_16k=True)
            wavs_24 = None
        else:
            feats = self._extract_features_batch(wav_paths, return_wavs=False, return_raw_16k=False)
            wavs_24 = None
            raws_16 = None
        out: list[dict[str, Any]] = []
        for idx, (uid, rt, fd) in enumerate(zip(item_ids, ref_texts, feats)):
            rec = self._compare_pair(fd, self.refs[uid], uid=uid)
            if need_w and raws_16 is not None and (whisper_indices is None or idx in whisper_indices):
                rec["whisper"] = self.score_whisper_audio(raws_16[idx], rt)
            out.append(rec)
        if return_wavs_24k and return_raw_16k:
            return out, wavs_24, raws_16
        if return_wavs_24k:
            return out, wavs_24
        if return_raw_16k:
            return out, raws_16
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
