#!/usr/bin/env python3
"""Distill a compact BrowserSpeakerEncoder (~8M params, ~16 MB FP16) from
WavLM-Large-ECAPA-SV (324M) + ECAPA2 (27M) + PerceiverRefEncoder for 100%
serverless WebGPU voice cloning in CHIMERA.

Zero-leakage split:
  - Strictly held-out eval speakers (NEVER seen in train or val):
      TSP held6 = {FJ, FD, FG, MD, MJ, MI}
      TSP dev6  = {FE, FB, FK, MA, MB, MC}
  - Training pool:
      LibriTTS-R 247 (~196 train speakers, ~15 val speakers) + remaining 13 TSP speakers.

Outputs:
  out/hill/voice-clone-chcv8/browser_encoder_best.pt
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly

TOOLS_VC_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_VC_DIR.parents[1]
if str(TOOLS_VC_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_VC_DIR))

from chcv_v7_runtime import (
    NB_FEAT,
    N_FFT as N_FFT16,
    SR as SR16,
    WIN as WIN16,
    MultiHeadAttentionBlock,
    active_rms_normalize,
    build_basis_gen,
    extract_ref_frames_np,
)
from chcv8_clone_runtime import (
    CHCV8CloneRuntime,
    CHCV8SpeakerPack,
    ConvNeXt1D,
    DEFAULT_CKPT_PATH,
    DEFAULT_POLISH_PATH,
    estimate_median_f0_hz,
)

HOP_ENC16 = 320  # 20 ms = 50 Hz at 16 kHz (matches WavLM frame rate)
MAX_ENC_FRAMES = 300  # 6.0 s per clip
MAX_REF_PER_CLIP = 80
MAX_REF_TOTAL = 256

HELD_TSP_SPKS = {"FJ", "FD", "FG", "MD", "MJ", "MI", "FE", "FB", "FK", "MA", "MB", "MC"}
EVAL_HELD6 = ["FJ", "FD", "FG", "MD", "MJ", "MI"]
EVAL_SENTENCES = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It is easy to tell the depth of a well.",
    "These days a chicken leg is a rare dish.",
]


def extract_browser_spec64_50hz(
    x16: np.ndarray,
    W_ana64_16: np.ndarray,
    win16_np: np.ndarray,
    max_frames: int = MAX_ENC_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 50 Hz 64-band ERB log-spectrum extraction (exact mirror of TS WebGPU DSP).

    Returns:
      spec64_all: [T_enc, 64] float32 normalized active-speech frames (capped to max_frames)
      act_idx80:  [L_ref] int64 indices into spec64_all (<= 80 frames) for Perceiver
    """
    x = np.asarray(x16, dtype=np.float32)
    pad_l = WIN16 - HOP_ENC16
    x_pad = np.pad(x, (pad_l, WIN16))
    n_f = max(1, (len(x_pad) - WIN16) // HOP_ENC16 + 1)
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_f, WIN16), strides=(x_pad.strides[0] * HOP_ENC16, x_pad.strides[0])
    )
    pwr = (np.abs(np.fft.rfft(frames * win16_np[None, :], n=N_FFT16, axis=1)) ** 2).T  # [513, n_f]
    bp = W_ana64_16 @ pwr  # [64, n_f]
    log_b = 10.0 * np.log10(np.maximum(bp, 1e-8))
    en = log_b.mean(axis=0)  # [n_f]

    pk_db = float(np.percentile(en, 92))
    act_idx = np.flatnonzero(en >= pk_db - 26.0)
    if len(act_idx) < min(12, n_f):
        act_idx = np.flatnonzero(en >= np.percentile(en, 35))
    if len(act_idx) == 0:
        act_idx = np.arange(n_f)

    # Keep contiguous active span trimmed at outer silence, capped at max_frames
    i0, i1 = int(act_idx[0]), int(act_idx[-1]) + 1
    span_len = i1 - i0
    if span_len > max_frames:
        # Take centered active window
        mid = (i0 + i1) // 2
        i0 = max(0, mid - max_frames // 2)
        i1 = min(n_f, i0 + max_frames)
    sub_log = log_b[:, i0:i1]  # [64, T]
    sub_en = en[i0:i1]
    sub_pk = float(np.percentile(sub_en, 92))
    sub_act = np.flatnonzero(sub_en >= sub_pk - 26.0)
    if len(sub_act) < min(12, len(sub_en)):
        sub_act = np.flatnonzero(sub_en >= np.percentile(sub_en, 35))
    if len(sub_act) == 0:
        sub_act = np.arange(len(sub_en))

    utt_mean_db = float(sub_en[sub_act].mean())
    spec64_all = np.clip((sub_log - utt_mean_db) / 10.0, -4.0, 3.0).T.astype(np.float32)  # [T, 64]

    if len(sub_act) > MAX_REF_PER_CLIP:
        sel = np.round(np.linspace(0, len(sub_act) - 1, MAX_REF_PER_CLIP)).astype(np.int64)
        act_idx80 = sub_act[sel]
    else:
        act_idx80 = sub_act.astype(np.int64)
    return spec64_all, act_idx80


def build_enc_feat192(spec64: torch.Tensor) -> torch.Tensor:
    """Build [B, T, 192] = concat([spec64, rel64, delta_spec64])."""
    rel64 = spec64 - spec64.mean(dim=-1, keepdim=True)
    delta = torch.zeros_like(spec64)
    if spec64.shape[1] > 1:
        delta[:, 1:, :] = (spec64[:, 1:, :] - spec64[:, :-1, :]).clamp(-2.5, 2.5)
    return torch.cat([spec64, rel64, delta], dim=-1)


class DilatedConvNeXt1D(nn.Module):
    """Exact ConvNeXt1D block with configurable dilation (maps 1-to-1 to WGSL_DWCONV1D_LN_ADALN + GEMM)."""

    def __init__(self, dim: int, k: int = 7, dil: int = 1, mult: int = 2, drop: float = 0.20):
        super().__init__()
        self.dil = int(dil)
        self.dw = nn.Conv1d(dim, dim, kernel_size=k, padding=(k // 2) * dil, dilation=dil, groups=dim)
        self.ln = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * mult * 2)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(self.dw(x.transpose(1, 2)).transpose(1, 2))
        u, v = self.pw1(h).chunk(2, dim=-1)
        return x + self.drop(self.pw2(u * torch.sigmoid(v)))


class BrowserSpeakerEncoder(nn.Module):
    """Compact ~8.3M-param WebGPU-friendly speaker encoder predicting (sv, ec, c_spk, R_tot)."""

    def __init__(self, dim: int = 320, d_ref: int = 256, spk_d: int = 192, m_protos: int = 32):
        super().__init__()
        self.dim = dim
        self.d_ref = d_ref
        self.spk_d = spk_d
        self.m_protos = m_protos
        self.dils = (1, 2, 4, 1, 2, 4, 1, 2)

        # 1. Acoustic Trunk (pure ConvNeXt1D)
        self.in_proj = nn.Linear(192, dim)
        self.in_ln = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([DilatedConvNeXt1D(dim, k=7, dil=d, mult=2) for d in self.dils])
        self.trunk_ln = nn.LayerNorm(dim)

        # 2. Attentive Statistics Pooling -> (sv[256], ec[192])
        self.pool_l1 = nn.Linear(dim, 128)
        self.pool_l2 = nn.Linear(128, 1)
        self.emb_drop = nn.Dropout(0.25)
        self.emb_l1 = nn.Linear(dim * 2, 512)
        self.emb_ln = nn.LayerNorm(512)
        self.emb_l2 = nn.Linear(512, 256 + 192)

        # 3. Frame bottleneck replacing PerceiverRefEncoder.xraw_stem(1024 -> 96)
        self.h_to_xr_l = nn.Linear(dim, 96)
        self.h_to_xr_ln = nn.LayerNorm(96)

        # 4. Pretrained PerceiverRefEncoder core (initialized from chcv8_clone_best.pt)
        self.spec_stem = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU())
        self.fuse_stem = nn.Sequential(nn.Linear(224, d_ref), nn.LayerNorm(d_ref), nn.SiLU())
        self.latents = nn.Parameter(torch.randn(1, m_protos, d_ref) * 0.02)
        self.cross_layers = nn.ModuleList([MultiHeadAttentionBlock(d_ref, d_ref, d_ref, n_heads=8, ffn_mult=2, drop=0.0, attn_drop=0.0) for _ in range(2)])
        self.self_layers = nn.ModuleList([MultiHeadAttentionBlock(d_ref, d_ref, d_ref, n_heads=8, ffn_mult=2, drop=0.0, attn_drop=0.0) for _ in range(2)])
        self.out_ln = nn.LayerNorm(d_ref)

        # 5. Pretrained spk_net + global_tok (initialized from chcv8_clone_best.pt)
        spk_in_dim = 515
        self.spk_net = nn.Sequential(
            nn.Linear(spk_in_dim, 384), nn.LayerNorm(384), nn.SiLU(),
            nn.Linear(384, spk_d), nn.LayerNorm(spk_d),
        )
        self.global_trunk = nn.Sequential(nn.Linear(spk_in_dim, 256), nn.LayerNorm(256), nn.SiLU())
        self.global_out = nn.Linear(256, 8 * d_ref)

    def init_from_teacher(self, teacher_mod: nn.Module) -> None:
        """Warm-start Perceiver core, spk_net, and global_tok directly from chcv8_clone_best.pt."""
        re_t = teacher_mod.ref_enc
        self.spec_stem.load_state_dict(re_t.spec_stem.state_dict())
        # fuse_stem in teacher has Dropout at index 3; copy indices 0,1
        self.fuse_stem[0].load_state_dict(re_t.fuse_stem[0].state_dict())
        self.fuse_stem[1].load_state_dict(re_t.fuse_stem[1].state_dict())
        self.latents.data.copy_(re_t.latents.data)
        for dst, src in zip(self.cross_layers, re_t.cross_layers):
            dst.load_state_dict(src.state_dict())
        for dst, src in zip(self.self_layers, re_t.self_layers):
            dst.load_state_dict(src.state_dict())
        self.out_ln.load_state_dict(re_t.out_ln.state_dict())
        self.spk_net.load_state_dict(teacher_mod.spk_net.state_dict())
        self.global_trunk[0].load_state_dict(teacher_mod.global_tok.trunk[0].state_dict())
        self.global_trunk[1].load_state_dict(teacher_mod.global_tok.trunk[1].state_dict())
        self.global_out.load_state_dict(teacher_mod.global_tok.tok_out.state_dict())

    def encode_clip(self, spec64: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run acoustic trunk + attentive pooling on [B, T, 64]. Returns (H[B,T,320], sv[B,256], ec[B,192])."""
        feat192 = build_enc_feat192(spec64)
        h = F.silu(self.in_ln(self.in_proj(feat192)))
        for blk in self.blocks:
            h = blk(h)
        h = self.trunk_ln(h)
        logits = self.pool_l2(torch.tanh(self.pool_l1(h))).squeeze(-1)  # [B, T]
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e4)
        w = torch.softmax(logits, dim=-1).unsqueeze(-1)  # [B, T, 1]
        mean = (w * h).sum(dim=1)
        var = ((w * (h - mean.unsqueeze(1)).pow(2)).sum(dim=1)).clamp_min(1e-6)
        std = torch.sqrt(var)
        emb = self.emb_l2(self.emb_drop(F.silu(self.emb_ln(self.emb_l1(self.emb_drop(torch.cat([mean, std], dim=-1)))))))
        sv = F.normalize(emb[:, :256], dim=-1)
        ec = F.normalize(emb[:, 256:448], dim=-1)
        return h, sv, ec

    def encode_perceiver_and_spk(
        self,
        h_ref: torch.Tensor,
        spec64_ref: torch.Tensor,
        ref_mask: torch.Tensor | None,
        sv: torch.Tensor,
        ec: torch.Tensor,
        f0_hz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (xr_f[B,L,96], c_spk[B,192], R_32[B,32,256], R_8[B,8,256])."""
        B = h_ref.shape[0]
        xr_f = F.silu(self.h_to_xr_ln(self.h_to_xr_l(h_ref)))
        rel64 = spec64_ref - spec64_ref.mean(dim=-1, keepdim=True)
        sp_f = self.spec_stem(torch.cat([spec64_ref, rel64], dim=-1))
        fr_emb = self.fuse_stem(torch.cat([xr_f, sp_f], dim=-1))

        lat = self.latents.expand(B, -1, -1)
        for ca, sa in zip(self.cross_layers, self.self_layers):
            lat = ca(lat, fr_emb, kv_mask=ref_mask)
            lat = sa(lat, lat, kv_mask=None)
        R_32 = self.out_ln(lat)

        pvec = torch.stack(
            [
                torch.log2(f0_hz.clamp_min(50.0) / 150.0),
                torch.full_like(f0_hz, 0.16),
                torch.zeros_like(f0_hz),
            ],
            dim=-1,
        )
        zeros64 = torch.zeros((B, 64), device=sv.device, dtype=sv.dtype)
        spk_raw = torch.cat([sv * 16.0, ec * 14.0, zeros64, pvec], dim=-1)
        c_spk = self.spk_net(spk_raw)
        # GlobalRefTokens normalizes sv/16 and ec/14 internally before trunk
        gt_in = torch.cat([sv, ec, zeros64, pvec], dim=-1)
        R_8 = self.global_out(self.global_trunk(gt_in)).view(B, 8, self.d_ref)
        return xr_f, c_spk, R_32, R_8

    @torch.no_grad()
    def enroll_wavs(
        self,
        ref_wavs: list[tuple[np.ndarray, int]],
        W_ana64_16: np.ndarray,
        win16_np: np.ndarray,
        device: torch.device,
        name: str = "custom",
    ) -> CHCV8SpeakerPack:
        """Zero-server enrollment from 1..6 reference clips (exact mirror of WebGPU flow)."""
        svs, ecs, h_refs, s_refs, f0s = [], [], [], [], []
        for wav, sr in ref_wavs[:6]:
            x = np.asarray(wav, dtype=np.float32)
            if x.ndim > 1:
                x = x.mean(axis=1)
            x16 = np.asarray(active_rms_normalize(resample_poly(x, 16000, int(sr)).astype(np.float32), SR16), dtype=np.float32)
            f0s.append(estimate_median_f0_hz(x16))
            spec64, act_idx = extract_browser_spec64_50hz(x16, W_ana64_16, win16_np)
            s_t = torch.from_numpy(spec64).to(device).unsqueeze(0)
            h_t, sv_t, ec_t = self.encode_clip(s_t)
            svs.append(sv_t[0])
            ecs.append(ec_t[0])
            idx_t = torch.from_numpy(act_idx).to(device)
            h_refs.append(h_t[0, idx_t])
            s_refs.append(s_t[0, idx_t])

        f0_med = float(np.median(f0s))
        sv_p = F.normalize(torch.stack(svs).mean(0), dim=-1).unsqueeze(0)
        ec_p = F.normalize(torch.stack(ecs).mean(0), dim=-1).unsqueeze(0)
        h_cat = torch.cat(h_refs, dim=0)
        s_cat = torch.cat(s_refs, dim=0)
        if h_cat.shape[0] > MAX_REF_TOTAL:
            sel = torch.linspace(0, h_cat.shape[0] - 1, MAX_REF_TOTAL).round().long().to(device)
            h_cat = h_cat[sel]
            s_cat = s_cat[sel]
        f0_t = torch.tensor([f0_med], device=device, dtype=torch.float32)
        _, c_spk, R_32, R_8 = self.encode_perceiver_and_spk(
            h_cat.unsqueeze(0), s_cat.unsqueeze(0), None, sv_p, ec_p, f0_t
        )
        R_tot = torch.cat([R_32, R_8], dim=1)
        return CHCV8SpeakerPack(
            name=name,
            f0_prior_hz=f0_med,
            sv=sv_p[0],
            ec=ec_p[0],
            c_spk=c_spk,
            R_tot=R_tot,
            sex=("male" if f0_med < 155.0 else "female"),
        )


def collect_audio_files() -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Collect (speaker_id, wav_path) split into train and val with ZERO overlap with TSP eval."""
    spk_files: dict[str, list[Path]] = {}

    # 1. LibriTTS-R 247 (speakers live under wavs/)
    lib_root = Path("/root/datasets/libritts_r_247/wavs")
    if not lib_root.exists():
        lib_root = Path("/root/datasets/libritts_r_247")
    if lib_root.exists():
        for spk_dir in sorted(lib_root.iterdir()):
            if not spk_dir.is_dir():
                continue
            wavs = sorted(list(spk_dir.rglob("*.wav")) + list(spk_dir.rglob("*.flac")))
            if len(wavs) >= 2:
                spk_files[f"lib_{spk_dir.name}"] = wavs

    # 2. Non-eval TSP speakers (strictly excluding dev6 + held6!)
    tsp_root = Path("/root/datasets/tsp/48k")
    if tsp_root.exists():
        for spk_dir in sorted(tsp_root.iterdir()):
            if not spk_dir.is_dir():
                continue
            if spk_dir.name in HELD_TSP_SPKS:
                continue
            wavs = sorted(spk_dir.glob("*.wav"))
            if len(wavs) >= 2:
                spk_files[f"tsp_{spk_dir.name}"] = wavs

    all_spks = sorted(spk_files.keys())
    rng = random.Random(20261224)
    lib_spks = [s for s in all_spks if s.startswith("lib_")]
    tsp_spks = [s for s in all_spks if s.startswith("tsp_")]
    rng.shuffle(lib_spks)
    val_spks = set(lib_spks[:16])  # 16 held-out LibriTTS-R val speakers

    train_items: list[tuple[str, Path]] = []
    val_items: list[tuple[str, Path]] = []
    for spk in lib_spks + tsp_spks:
        dst = val_items if spk in val_spks else train_items
        for p in spk_files[spk]:
            dst.append((spk, p))
    return train_items, val_items


@torch.no_grad()
def extract_teacher_cache(cache_path: Path, device: torch.device, max_items: int = 0) -> None:
    """One-pass teacher extraction on GPU -> compact FP16 cache in /dev/shm."""
    from huggingface_hub import hf_hub_download
    from wavlm_large_sv import WavLMLargeECAPASV

    print("[Cache] Loading teacher models (WavLM-Large-SV, ECAPA2, VocosSTFTClone24k)...", flush=True)
    sv_model = WavLMLargeECAPASV.from_pretrained(device, local_files_only=True)
    ec2_path = hf_hub_download("Jenthe/ECAPA2", "ecapa2.pt", local_files_only=True)
    ec2 = torch.jit.load(ec2_path, map_location=device).eval()
    if device.type == "cuda":
        ec2.half()
        ec2.pre_processing.float()

    rt = CHCV8CloneRuntime(
        ckpt_path=DEFAULT_CKPT_PATH,
        polish_path=None,
        sv_model=sv_model,
        ecapa2_model=ec2,
        device=device,
    )
    W_ana64_16 = rt.W_ana64_16
    win16_np = rt.win16_np

    train_items, val_items = collect_audio_files()
    if max_items > 0:
        train_items = train_items[:max_items]
        val_items = val_items[: max(64, max_items // 10)]
    all_items = [(spk, p, False) for spk, p in train_items] + [(spk, p, True) for spk, p in val_items]
    print(f"[Cache] Extracting teacher targets for {len(train_items)} train + {len(val_items)} val clips...", flush=True)

    t0 = time.time()
    records: list[dict[str, Any]] = []
    from concurrent.futures import ProcessPoolExecutor

    def _fast_f0_np(y24: np.ndarray) -> float:
        win = 960
        hop = 256
        n_fr = max(1, len(y24) // hop)
        pad_l = win // 2
        need = max((n_fr - 1) * hop + win, len(y24) + win)
        yp = np.pad(y24, (pad_l, max(0, need - len(y24) - pad_l)))
        frames = np.lib.stride_tricks.as_strided(
            yp, shape=(n_fr, win), strides=(yp.strides[0] * hop, yp.strides[0])
        ).copy()
        frames -= frames.mean(axis=-1, keepdims=True)
        e0 = np.maximum((frames * frames).sum(axis=-1), 1e-10)
        sp = np.fft.rfft(frames, n=2048, axis=-1)
        ac = np.fft.irfft(sp.real ** 2 + sp.imag ** 2, n=2048, axis=-1)
        lag_min, lag_max = 83, 298  # 80..289 Hz around 155 prior
        sl = ac[:, lag_min : lag_max + 1] / e0[:, None]
        pk = sl.argmax(axis=-1)
        mx = sl[np.arange(n_fr), pk]
        voiced = (mx > 0.28) & (e0 >= 1e-5)
        f0s = 24000.0 / (lag_min + pk[voiced])
        if len(f0s) < 3:
            return 150.0
        return float(np.clip(np.median(f0s), 70.0, 320.0))

    print("[Cache] Pre-decoding audio in parallel (pure-numpy, 12 procs)...", flush=True)
    # Run multiprocessing BEFORE touching CUDA context (wait: CUDA already init, use ThreadPool with pure numpy — numpy releases GIL!)
    from concurrent.futures import ThreadPoolExecutor

    def _prep_one(item: tuple[str, Path, bool]):
        spk, p, is_val = item
        try:
            w, sr = sf.read(str(p), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if len(w) < int(0.6 * sr):
                return None
            if len(w) > int(sr * 8):
                w = w[: int(sr * 8)]
            sr_i = int(sr)
            if sr_i == 24000:
                y24 = w
                x16 = resample_poly(w, 2, 3).astype(np.float32)
            elif sr_i == 48000:
                y24 = resample_poly(w, 1, 2).astype(np.float32)
                x16 = resample_poly(w, 1, 3).astype(np.float32)
            elif sr_i == 16000:
                x16 = w
                y24 = resample_poly(w, 3, 2).astype(np.float32)
            else:
                g = math.gcd(sr_i, 16000)
                x16 = resample_poly(w, 16000 // g, sr_i // g).astype(np.float32)
                g2 = math.gcd(sr_i, 24000)
                y24 = resample_poly(w, 24000 // g2, sr_i // g2).astype(np.float32)
            x16 = np.asarray(active_rms_normalize(x16, SR16), dtype=np.float32)
            f0 = _fast_f0_np(y24)
            spec64, act_idx80 = extract_browser_spec64_50hz(x16, W_ana64_16, win16_np)
            if spec64.shape[0] < 16 or len(act_idx80) < 4:
                return None
            return (len(x16), x16, spk, is_val, f0, spec64, act_idx80)
        except Exception:
            return None

    prepped = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for idx, res in enumerate(ex.map(_prep_one, all_items), 1):
            if res is not None:
                prepped.append(res)
            if idx % 1500 == 0 or idx == len(all_items):
                print(f"[Cache] Decoded {idx}/{len(all_items)} ({len(prepped)} ok) in {time.time()-t0:.1f}s", flush=True)
    # Sort by length for tight GPU batching with minimal padding waste
    prepped.sort(key=lambda r: r[0])
    print(f"[Cache] Pre-decoded {len(prepped)} clips in {time.time()-t0:.1f}s; running GPU teacher...", flush=True)

    t_gpu = time.time()
    bs = 24
    ec_dt = getattr(getattr(ec2, "conv_1", None), "0", None)

    for s0 in range(0, len(prepped), bs):
        batch = prepped[s0 : s0 + bs]
        wavs16 = [r[1] for r in batch]
        metas = [(r[2], r[3], r[4], r[5], r[6]) for r in batch]

        lens = [len(w) for w in wavs16]
        max_l = max(lens)
        t16 = torch.zeros((len(wavs16), max_l), device=device, dtype=torch.float32)
        for i, w in enumerate(wavs16):
            t16[i, : len(w)] = torch.from_numpy(w)

        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_sv = sv_model.forward_with_stats(t16, lengths=lens, return_xraw=True)
            sv_b, xraw_b = out_sv[0].float(), out_sv[3].float()

        for i, (spk, is_val, f0, spec64, act_idx80) in enumerate(metas):
            w16 = wavs16[i]
            ti = torch.from_numpy(w16).to(device).unsqueeze(0)
            ec_in = ti.to(ec_dt.weight.dtype) if ec_dt is not None else ti
            ec_v = F.normalize(ec2(ec_in).float(), dim=-1)[0]
            sv_v = F.normalize(sv_b[i], dim=-1)

            t_w = max(1, min(xraw_b.shape[2], len(w16) // 320))
            xr_np = xraw_b[i, :, :t_w].cpu().numpy()
            xr_act, sp64_t = extract_ref_frames_np(w16, xr_np, W_ana64_16, win16_np)
            xr_t = torch.from_numpy(xr_act).to(device).unsqueeze(0)
            sp_t = torch.from_numpy(sp64_t).to(device).unsqueeze(0)
            mask_t = torch.ones((1, xr_t.shape[1]), device=device, dtype=torch.bool)
            pvec = torch.tensor([[math.log2(max(f0, 50.0) / 150.0), 0.16, 0.0]], device=device)
            spk_raw = torch.cat([sv_v.unsqueeze(0) * 16.0, ec_v.unsqueeze(0) * 14.0, torch.zeros((1, 64), device=device), pvec], dim=-1)
            R_32, _ = rt.mod.ref_enc(xr_t, sp_t, mask_t)
            R_8 = rt.mod.global_tok(spk_raw)
            c_spk = rt.mod.encode_spk(spk_raw)

            xr_norm = xr_np.astype(np.float32)
            mu = xr_norm.mean(axis=1, keepdims=True)
            sd = np.sqrt(xr_norm.var(axis=1, keepdims=True) + 1e-5)
            xr_norm = np.clip((xr_norm - mu) / sd, -8.0, 8.0)
            idx_map = np.clip(
                np.round(act_idx80 * (max(1, t_w - 1) / max(1, spec64.shape[0] - 1))).astype(np.int64),
                0,
                t_w - 1,
            )
            xr_for_student = torch.from_numpy(xr_norm[:, idx_map].T.copy()).to(device)
            xr_f_tgt = rt.mod.ref_enc.xraw_stem(xr_for_student)

            records.append({
                "spk": spk,
                "val": is_val,
                "f0": float(f0),
                "spec64": torch.from_numpy(spec64).half(),
                "act_idx": torch.from_numpy(act_idx80.astype(np.int16)),
                "sv": sv_v.cpu().half(),
                "ec": ec_v.cpu().half(),
                "c_spk": c_spk[0].cpu().half(),
                "R_32": R_32[0].cpu().half(),
                "R_8": R_8[0].cpu().half(),
                "xr_f": xr_f_tgt.cpu().half(),
            })

        if (s0 // bs) % 25 == 0 or s0 + bs >= len(prepped):
            dt = time.time() - t_gpu
            print(f"[Cache] GPU {min(s0 + bs, len(prepped))}/{len(prepped)} in {dt:.1f}s", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, str(cache_path))
    sz_mb = cache_path.stat().st_size / 1e6
    print(f"[Cache] Saved {len(records)} records to {cache_path} ({sz_mb:.1f} MB)", flush=True)


def augment_spec64(spec64: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Channel/mic-robust data augmentation on normalized 64-band ERB spectrum [B, T, 64]."""
    B, T, Fb = spec64.shape
    x = spec64.clone()
    device = x.device
    # 1. Random linear spectral tilt (±0.28 in /10dB units = ±2.8 dB across band)
    ramp = torch.linspace(-1.0, 1.0, Fb, device=device).view(1, 1, Fb)
    tilt = (torch.rand((B, 1, 1), device=device) * 2.0 - 1.0) * 0.28
    # 2. Random gentle mid/low/high EQ bump
    eq_w = torch.sin(math.pi * torch.linspace(0.0, 1.0, Fb, device=device)).view(1, 1, Fb)
    bump = (torch.rand((B, 1, 1), device=device) * 2.0 - 1.0) * 0.18
    # 3. Random small level offset + mild additive noise
    ofs = (torch.rand((B, 1, 1), device=device) * 2.0 - 1.0) * 0.15
    noise = torch.randn_like(x) * 0.045
    x = (x + tilt * ramp + bump * eq_w + ofs + noise).clamp(-4.0, 3.0)
    # 4. Mild SpecAug freq masking (50% of items, width 2..6)
    for b in range(B):
        if random.random() < 0.5:
            fw = random.randint(2, 6)
            f0 = random.randint(0, Fb - fw)
            x[b, :, f0 : f0 + fw] = 0.0
    return x * mask.unsqueeze(-1).float()


def collate_batch(items: list[dict[str, Any]], device: torch.device, train: bool = True) -> dict[str, torch.Tensor]:
    B = len(items)
    specs = []
    act_idxs = []
    xr_fs = []
    t_lens = []
    l_lens = []

    for it in items:
        sp = it["spec64"].float()  # [T, 64]
        ai = it["act_idx"].long()  # [L]
        xf = it["xr_f"].float()    # [L, 96]
        T = sp.shape[0]
        # Random crop during training (keeps at least 48 frames = ~1s)
        if train and T > 96 and random.random() < 0.55:
            crop_t = random.randint(max(64, T // 2), T)
            t0 = random.randint(0, T - crop_t)
            t1 = t0 + crop_t
            keep = (ai >= t0) & (ai < t1)
            if keep.sum() >= 8:
                sp = sp[t0:t1]
                ai = ai[keep] - t0
                xf = xf[keep]
        specs.append(sp)
        act_idxs.append(ai)
        xr_fs.append(xf)
        t_lens.append(sp.shape[0])
        l_lens.append(ai.shape[0])

    T_max = max(t_lens)
    L_max = max(l_lens)
    spec_b = torch.zeros((B, T_max, 64), dtype=torch.float32)
    mask_b = torch.zeros((B, T_max), dtype=torch.bool)
    idx_b = torch.zeros((B, L_max), dtype=torch.long)
    rmask_b = torch.zeros((B, L_max), dtype=torch.bool)
    xrf_b = torch.zeros((B, L_max, 96), dtype=torch.float32)

    for b in range(B):
        t = t_lens[b]
        l = l_lens[b]
        spec_b[b, :t] = specs[b]
        mask_b[b, :t] = True
        idx_b[b, :l] = act_idxs[b]
        rmask_b[b, :l] = True
        xrf_b[b, :l] = xr_fs[b]

    return {
        "spec64": spec_b.to(device, non_blocking=True),
        "mask": mask_b.to(device, non_blocking=True),
        "act_idx": idx_b.to(device, non_blocking=True),
        "ref_mask": rmask_b.to(device, non_blocking=True),
        "xr_f": xrf_b.to(device, non_blocking=True),
        "f0": torch.tensor([it["f0"] for it in items], device=device, dtype=torch.float32),
        "sv": torch.stack([it["sv"].float() for it in items]).to(device, non_blocking=True),
        "ec": torch.stack([it["ec"].float() for it in items]).to(device, non_blocking=True),
        "c_spk": torch.stack([it["c_spk"].float() for it in items]).to(device, non_blocking=True),
        "R_32": torch.stack([it["R_32"].float() for it in items]).to(device, non_blocking=True),
        "R_8": torch.stack([it["R_8"].float() for it in items]).to(device, non_blocking=True),
    }


def train_student(
    cache_path: Path,
    out_path: Path,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 64,
) -> BrowserSpeakerEncoder:
    records: list[dict[str, Any]] = torch.load(str(cache_path), map_location="cpu", weights_only=False)
    train_recs = [r for r in records if not r["val"]]
    val_recs = [r for r in records if r["val"]]
    print(f"[Train] Loaded {len(train_recs)} train + {len(val_recs)} val records", flush=True)

    # Group train records by speaker for 1-speaker-per-slot contrastive batches + multi-clip invariance
    spk_to_recs: dict[str, list[dict[str, Any]]] = {}
    spk_svs: dict[str, list[torch.Tensor]] = {}
    spk_ecs: dict[str, list[torch.Tensor]] = {}
    spk_cspks: dict[str, list[torch.Tensor]] = {}
    spk_r32s: dict[str, list[torch.Tensor]] = {}
    for r in train_recs:
        spk = r["spk"]
        spk_to_recs.setdefault(spk, []).append(r)
        spk_svs.setdefault(spk, []).append(r["sv"].float())
        spk_ecs.setdefault(spk, []).append(r["ec"].float())
        spk_cspks.setdefault(spk, []).append(r["c_spk"].float())
        spk_r32s.setdefault(spk, []).append(r["R_32"].float())
    spk_sv_mean = {k: F.normalize(torch.stack(v).mean(0), dim=-1) for k, v in spk_svs.items()}
    spk_ec_mean = {k: F.normalize(torch.stack(v).mean(0), dim=-1) for k, v in spk_ecs.items()}
    # Global R_32 mean across train set (to supervise speaker-specific residual R_32 - R_32_mean!)
    r32_global_mean = torch.stack([r["R_32"].float() for r in train_recs[:1024]]).mean(0).to(device)

    for r in train_recs:
        # Speaker-centroid-stabilized targets prevent memorizing utterance phrasing
        r["sv"] = F.normalize(0.40 * r["sv"].float() + 0.60 * spk_sv_mean[r["spk"]], dim=-1).half()
        r["ec"] = F.normalize(0.40 * r["ec"].float() + 0.60 * spk_ec_mean[r["spk"]], dim=-1).half()

    train_spks = sorted(spk_to_recs.keys())

    # Load teacher mod just to warm-start Perceiver/spk_net/global_tok
    rt_init = CHCV8CloneRuntime(ckpt_path=DEFAULT_CKPT_PATH, polish_path=None, device="cpu")
    model = BrowserSpeakerEncoder().to(device)
    model.init_from_teacher(rt_init.mod)
    del rt_init

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] BrowserSpeakerEncoder params: {n_params / 1e6:.2f}M (FP16: {n_params * 2 / 1e6:.2f} MB), {len(train_spks)} train spks", flush=True)

    pretrained_prefixes = ("spec_stem", "fuse_stem", "latents", "cross_layers", "self_layers", "out_ln", "spk_net", "global_trunk", "global_out")
    new_params, pre_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(pretrained_prefixes):
            pre_params.append(p)
        else:
            new_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": new_params, "lr": 1.0e-3, "weight_decay": 3e-2},
            {"params": pre_params, "lr": 1.0e-4, "weight_decay": 1e-2},
        ]
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    def _infonce(pred: torch.Tensor, tgt: torch.Tensor, temp: float = 0.08) -> torch.Tensor:
        p = F.normalize(pred.float(), dim=-1)
        t = F.normalize(tgt.float(), dim=-1)
        logits = (p @ t.T) / temp
        labels = torch.arange(p.shape[0], device=p.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    best_score = -1e9
    t0 = time.time()
    steps_per_ep = 110

    for ep in range(1, epochs + 1):
        model.train()
        freeze_pre = ep <= 8
        for p in pre_params:
            p.requires_grad_(not freeze_pre)

        tr_loss = 0.0
        for _ in range(steps_per_ep):
            # Sample K distinct speakers (guaranteed unique negatives for InfoNCE!)
            k_spks = min(batch_size, len(train_spks))
            chosen_spks = random.sample(train_spks, k_spks)
            batch_items = [random.choice(spk_to_recs[s]) for s in chosen_spks]
            b = collate_batch(batch_items, device, train=True)
            spec_in = augment_spec64(b["spec64"], b["mask"])

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h, sv_h, ec_h = model.encode_clip(spec_in, b["mask"])
                B_cur = h.shape[0]
                b_idx = torch.arange(B_cur, device=device).unsqueeze(1)
                h_ref = h[b_idx, b["act_idx"]]
                s_ref = spec_in[b_idx, b["act_idx"]]
                xrf_h, cspk_h, R32_h, R8_h = model.encode_perceiver_and_spk(
                    h_ref, s_ref, b["ref_mask"], sv_h, ec_h, b["f0"]
                )

                l_sv = (1.0 - (sv_h * b["sv"]).sum(dim=-1)).mean() + 0.35 * _infonce(sv_h, b["sv"], 0.08)
                l_ec = (1.0 - (ec_h * b["ec"]).sum(dim=-1)).mean() + 0.35 * _infonce(ec_h, b["ec"], 0.08)
                rm = b["ref_mask"].unsqueeze(-1).float()
                l_xrf = ((xrf_h - b["xr_f"]).pow(2) * rm).sum() / (rm.sum() * 96.0).clamp_min(1.0)
                l_cspk = (
                    F.mse_loss(cspk_h, b["c_spk"])
                    + 0.8 * (1.0 - F.cosine_similarity(cspk_h, b["c_spk"], dim=-1)).mean()
                    + 0.25 * _infonce(cspk_h, b["c_spk"], 0.10)
                )
                # Supervise centered speaker-specific R_32 residual!
                r32_res_h = R32_h - r32_global_mean.unsqueeze(0)
                r32_res_t = b["R_32"] - r32_global_mean.unsqueeze(0)
                l_r32 = (
                    2.0 * F.mse_loss(R32_h, b["R_32"])
                    + 1.0 * (1.0 - F.cosine_similarity(r32_res_h.flatten(1), r32_res_t.flatten(1), dim=-1)).mean()
                )
                l_r8 = F.mse_loss(R8_h, b["R_8"])
                loss = 3.0 * l_sv + 3.0 * l_ec + 0.6 * l_xrf + 2.0 * l_cspk + 1.5 * l_r32 + 0.5 * l_r8

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
        sch.step()

        # Validation
        model.eval()
        v_sv, v_ec, v_cspk, v_r32, v_n = 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for s0 in range(0, len(val_recs), batch_size):
                b = collate_batch(val_recs[s0 : s0 + batch_size], device, train=False)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    h, sv_h, ec_h = model.encode_clip(b["spec64"], b["mask"])
                    b_idx = torch.arange(h.shape[0], device=device).unsqueeze(1)
                    h_ref = h[b_idx, b["act_idx"]]
                    s_ref = b["spec64"][b_idx, b["act_idx"]]
                    _, cspk_h, R32_h, _ = model.encode_perceiver_and_spk(
                        h_ref, s_ref, b["ref_mask"], sv_h, ec_h, b["f0"]
                    )
                k = h.shape[0]
                v_sv += float((sv_h.float() * b["sv"]).sum(dim=-1).sum().item())
                v_ec += float((ec_h.float() * b["ec"]).sum(dim=-1).sum().item())
                v_cspk += float(F.cosine_similarity(cspk_h.float(), b["c_spk"], dim=-1).sum().item())
                r32_rh = R32_h.float() - r32_global_mean.unsqueeze(0)
                r32_rt = b["R_32"].float() - r32_global_mean.unsqueeze(0)
                v_r32 += float(F.cosine_similarity(r32_rh.flatten(1), r32_rt.flatten(1), dim=-1).sum().item())
                v_n += k

        v_sv /= max(1, v_n)
        v_ec /= max(1, v_n)
        v_cspk /= max(1, v_n)
        v_r32 /= max(1, v_n)
        score = 1.5 * v_sv + 1.5 * v_ec + 1.2 * v_cspk + 0.8 * v_r32
        if score > best_score:
            best_score = score
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "epoch": ep,
                    "val": {"sv_cos": v_sv, "ec_cos": v_ec, "cspk_cos": v_cspk, "r32_res_cos": v_r32},
                    "arch": {"dim": model.dim, "d_ref": model.d_ref, "spk_d": model.spk_d, "dils": list(model.dils)},
                },
                str(out_path),
            )
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[Ep {ep:02d}/{epochs}] loss={tr_loss/steps_per_ep:.4f} | "
                f"val sv_cos={v_sv:.4f} ec_cos={v_ec:.4f} cspk_cos={v_cspk:.4f} r32_res_cos={v_r32:.4f} "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    best_sd = torch.load(str(out_path), map_location=device, weights_only=False)["model"]
    model.load_state_dict(best_sd)
    model.eval()
    return model


@torch.no_grad()
def eval_held6(student: BrowserSpeakerEncoder, device: torch.device) -> None:
    """Zero-leakage end-to-end eval on strictly unseen TSP held6 speakers vs Teacher B0_zs."""
    from huggingface_hub import hf_hub_download
    from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
    from wavlm_large_sv import WavLMLargeECAPASV
    import tempfile

    print("\n[Eval] Running zero-leakage end-to-end benchmark on held6 (FJ, FD, FG, MD, MJ, MI)...", flush=True)
    sv_model = WavLMLargeECAPASV.from_pretrained(device, local_files_only=True)
    ec2_path = hf_hub_download("Jenthe/ECAPA2", "ecapa2.pt", local_files_only=True)
    ec2 = torch.jit.load(ec2_path, map_location=device).eval()
    if device.type == "cuda":
        ec2.half()
        ec2.pre_processing.float()
    ec_dt = getattr(getattr(ec2, "conv_1", None), "0", None)

    rt = CHCV8CloneRuntime(
        ckpt_path=DEFAULT_CKPT_PATH,
        polish_path=DEFAULT_POLISH_PATH if DEFAULT_POLISH_PATH.exists() else None,
        sv_model=sv_model,
        ecapa2_model=ec2,
        device=device,
    )
    chimera_bin = REPO_ROOT / "target/release/chimera"
    daemon = PersistentRenderDaemon(
        chimera_bin, num_jobs=4, fs=48000,
        conformer_path=DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None,
    )

    def _embed16(wav48: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x16 = np.asarray(active_rms_normalize(resample_poly(wav48, 1, 3).astype(np.float32), SR16), dtype=np.float32)
        t16 = torch.from_numpy(x16).to(device).unsqueeze(0)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            sv = F.normalize(sv_model.forward_with_stats(t16, lengths=[len(x16)])[0].float(), dim=-1)[0]
        ec_in = t16.to(ec_dt.weight.dtype) if ec_dt is not None else t16
        ec = F.normalize(ec2(ec_in).float(), dim=-1)[0]
        return sv, ec

    tsp_root = Path("/root/datasets/tsp/48k")
    # Build held-out real speaker prototypes from wavs[5:10]
    real_svs, real_ecs = {}, {}
    ref_clips: dict[str, list[tuple[np.ndarray, int]]] = {}
    for spk in EVAL_HELD6:
        wavs = sorted((tsp_root / spk).glob("*.wav"))
        ref_clips[spk] = [sf.read(str(p), dtype="float32") for p in wavs[:3]]
        sv_l, ec_l = [], []
        for p in wavs[5:10]:
            w, sr = sf.read(str(p), dtype="float32")
            sv, ec = _embed16(w)
            sv_l.append(sv)
            ec_l.append(ec)
        real_svs[spk] = F.normalize(torch.stack(sv_l).mean(0), dim=-1)
        real_ecs[spk] = F.normalize(torch.stack(ec_l).mean(0), dim=-1)

    for tag, use_student in [("Teacher_ZS (355M)", False), ("BrowserStudent_ZS (8.3M)", True)]:
        sim_o_all, ec2_all, top1_sv, top1_ec = [], [], 0, 0
        for spk in EVAL_HELD6:
            if use_student:
                pack = student.enroll_wavs(ref_clips[spk], rt.W_ana64_16, rt.win16_np, device, name=spk)
            else:
                pack = rt.enroll_speaker(ref_clips[spk], name=spk)

            body_mix = {"female": 1.0, "child": 0.0} if pack.sex == "female" else {"female": 0.0, "child": 0.0}
            plans = [
                {"id": f"e_{i}", "text": txt, "body": body_mix, "f0_hz": float(pack.f0_prior_hz)}
                for i, txt in enumerate(EVAL_SENTENCES)
            ]
            jobs = [{"stem": f"car_{i}", "plan_id": f"e_{i}"} for i in range(len(EVAL_SENTENCES))]
            with tempfile.TemporaryDirectory(prefix="vc_eval_") as td:
                td_p = Path(td)
                daemon.plan(plans)
                daemon.render(td_p, jobs)
                for i in range(len(EVAL_SENTENCES)):
                    car, _ = sf.read(str(td_p / f"car_{i}.wav"), dtype="float32")
                    out48 = rt.apply_wav48(car, pack, enabled=True)
                    sv, ec = _embed16(out48)
                    sim_o_all.append(float((sv @ real_svs[spk]).item()))
                    ec2_all.append(float((ec @ real_ecs[spk]).item()))
                    best_sv = max(EVAL_HELD6, key=lambda s: float((sv @ real_svs[s]).item()))
                    best_ec = max(EVAL_HELD6, key=lambda s: float((ec @ real_ecs[s]).item()))
                    if best_sv == spk:
                        top1_sv += 1
                    if best_ec == spk:
                        top1_ec += 1
        n = len(sim_o_all)
        print(
            f"  {tag:26s} | SIM-o={np.mean(sim_o_all):.4f} | ECAPA2={np.mean(ec2_all):.4f} | "
            f"Top1-SV={100.0*top1_sv/n:.1f}% Top1-EC={100.0*top1_ec/n:.1f}%",
            flush=True,
        )
    daemon.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/dev/shm/vc_distill/targets.pt")
    ap.add_argument("--out", default=str(REPO_ROOT / "out/hill/voice-clone-chcv8/browser_encoder_best.pt"))
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--skip-cache", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_p = Path(args.cache)
    out_p = Path(args.out)

    if not args.skip_cache or not cache_p.exists():
        extract_teacher_cache(cache_p, device, max_items=args.max_items)
    student = train_student(cache_p, out_p, device, epochs=args.epochs, batch_size=args.batch_size)
    if not args.skip_eval:
        eval_held6(student, device)


if __name__ == "__main__":
    main()
