#!/usr/bin/env python3
"""Real-Human-Speech GAN Discriminator (v2: MPD+MRD, v3: MPD + Complex-MRD + Frozen WavLM SSL-Disc).

Supports:
  prepare-data       Download LibriTTS-R dev-clean, extract 600 real 24 kHz WAVs & render FDTD fakes
  prepare-f0-gender  Estimate median F0 of each real clip (<165Hz->male, >=165Hz->female) & re-render mismatched fakes
  train              Train v2 (2-head) or v3 (3-head + DiffAugment + cal_stats) with split-head Hinge + scaled R1
  attribute          13-band |dD/dlog(|STFT|)| sensitivity diagnostic across ALL MRD resolutions
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import random
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

REPO = SCRIPT_DIR.parent
SR = 24000
SR_SSL = 16000
CROP_SAMPLES = 36000  # 1.5s @ 24 kHz
TARGET_RMS = 10.0 ** (-23.0 / 20.0)
BAND_EDGES = [0, 80, 150, 300, 500, 800, 1200, 1800, 2600, 3600, 5000, 7000, 10000, 12000]
V3_FIXES_DEFAULT = {"srcDriftFix": 1.0}


def norm_24k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    x = x - float(np.mean(x))
    win = max(1, int(round(sr * 0.02)))
    if x.size >= win:
        n_fr = x.size // win
        fr = np.sqrt(np.mean(x[: n_fr * win].reshape(n_fr, win) ** 2, axis=1) + 1e-12)
        pk = float(np.percentile(fr, 98)) + 1e-12
        m = fr >= pk * (10.0 ** (-28.0 / 20.0))
        rms = float(np.sqrt(np.mean(fr[m] ** 2) + 1e-12)) if np.any(m) else float(np.sqrt(np.mean(x * x) + 1e-12))
    else:
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms > 1e-7:
        x = x * (TARGET_RMS / rms)
    if sr != SR:
        x = soxr.resample(x, sr, SR).astype(np.float32)
    return np.clip(x, -1.0, 1.0)


def load_24k_file(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32")
    return norm_24k(x, sr)


def estimate_median_f0(x24: np.ndarray, sr: int = SR) -> float:
    """Fast vectorized autocorrelation median F0 estimator (70..380 Hz) on active voiced frames."""
    x = x24.astype(np.float32)
    win = int(round(sr * 0.04))
    hop = int(round(sr * 0.02))
    if x.size < win * 2:
        return 150.0
    lag_min = int(round(sr / 380.0))
    lag_max = int(round(sr / 70.0))
    n_fft = 1 << int(np.ceil(np.log2(win * 2)))
    w = np.hanning(win).astype(np.float32)
    f0s: list[float] = []
    energies = []
    frames = []
    for s in range(0, x.size - win + 1, hop):
        seg = x[s : s + win] - float(np.mean(x[s : s + win]))
        e = float(np.mean(seg * seg))
        energies.append(e)
        frames.append(seg)
    if not energies:
        return 150.0
    thr = max(1e-7, float(np.percentile(energies, 90)) * 0.12)
    for seg, e in zip(frames, energies):
        if e < thr:
            continue
        sp = np.fft.rfft(seg * w, n=n_fft)
        ac = np.fft.irfft(sp * np.conj(sp), n=n_fft)[: lag_max + 1]
        if ac[0] <= 1e-9:
            continue
        ac /= ac[0]
        sub = ac[lag_min : lag_max + 1]
        idx = int(np.argmax(sub))
        if float(sub[idx]) >= 0.42:
            f0s.append(sr / float(lag_min + idx))
    return float(np.median(f0s)) if len(f0s) >= 3 else 150.0


def _diff_augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Symmetric real/fake DiffAugment: random gain (±3 dB), 1-pole tilt EQ, and circular micro-shift."""
    b, t = x.shape
    dev = x.device
    # Gain jitter
    gain = 10.0 ** ((torch.rand(b, 1, device=dev) * 6.0 - 3.0) / 20.0)
    y = x * gain
    # Lightweight 1-pole high/low tilt via first-difference mix (prevents DC/tilt shortcuts)
    alpha = (torch.rand(b, 1, device=dev) * 0.24 - 0.12)  # -0.12 .. +0.12
    dx = F.pad(y[:, 1:] - y[:, :-1], (1, 0))
    y = y + alpha * dx
    # Micro time shift (±160 samples ≈ ±6.7 ms), vectorized on GPU (zero per-sample .item() sync)
    shifts = torch.randint(-160, 161, (b,), device=dev)
    idx = (torch.arange(t, device=dev).unsqueeze(0) - shifts.unsqueeze(1)) % t
    out = torch.gather(y, 1, idx)
    return out.clamp(-1.0, 1.0)


class PeriodDisc(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        ch = [1, 16, 32, 64, 128, 128]
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(ch[i], ch[i + 1], (5, 1), (3, 1) if i < 4 else (1, 1), padding=(2, 0)))
            for i in range(5)
        ])
        self.post = spectral_norm(nn.Conv2d(128, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), mode="reflect")
            t += n_pad
        x = x.view(b, c, t // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
        return self.post(x).flatten(1).mean(dim=1)


class ResSpecDisc(nn.Module):
    def __init__(self, n_fft: int, hop: int, complex_ch: bool = False):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.complex_ch = complex_ch
        in_ch = 4 if complex_ch else 2
        self.register_buffer("window", torch.hann_window(n_fft))
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(in_ch, 16, (3, 3), (1, 1), padding=(1, 1))),
            spectral_norm(nn.Conv2d(16, 32, (3, 3), (2, 2), padding=(1, 1))),
            spectral_norm(nn.Conv2d(32, 64, (3, 3), (2, 2), padding=(1, 1))),
            spectral_norm(nn.Conv2d(64, 128, (3, 3), (2, 2), padding=(1, 1))),
            spectral_norm(nn.Conv2d(128, 128, (3, 3), (2, 2), padding=(1, 1))),
        ])
        self.post = spectral_norm(nn.Conv2d(128, 1, (3, 3), 1, padding=(1, 1)))

    def forward_from_logmag(self, log_mag: torch.Tensor, pow_mag: torch.Tensor, extra: list[torch.Tensor] | None = None) -> torch.Tensor:
        chans = [log_mag, pow_mag]
        if self.complex_ch and extra is not None:
            chans.extend(extra)
        x = torch.stack(chans, dim=1)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
        return self.post(x).flatten(1).mean(dim=1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        Z = torch.stft(wav, n_fft=self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, return_complex=True)
        mag = Z.abs()
        log_mag = torch.log(mag.clamp_min(1e-5))
        pow_mag = mag.clamp_min(1e-8).pow(0.3)
        if self.complex_ch:
            denom = mag + 1e-4
            return self.forward_from_logmag(log_mag, pow_mag, [Z.real / denom, Z.imag / denom])
        return self.forward_from_logmag(log_mag, pow_mag)


class SSLDiscHead(nn.Module):
    """Lightweight spectral-norm 1D-Conv discriminator head on frozen WavLM L1-3 + L5-7 features."""

    def __init__(self, in_dim: int = 1536):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv1d(in_dim, 256, kernel_size=3, padding=1)),
            nn.LeakyReLU(0.1),
            spectral_norm(nn.Conv1d(256, 128, kernel_size=3, stride=2, padding=1)),
            nn.LeakyReLU(0.1),
            spectral_norm(nn.Conv1d(128, 64, kernel_size=3, stride=2, padding=1)),
            nn.LeakyReLU(0.1),
            spectral_norm(nn.Conv1d(64, 1, kernel_size=3, padding=1)),
        )

    def forward(self, feat_bt: torch.Tensor) -> torch.Tensor:
        # feat_bt: (B, T, 1536) -> (B, 1536, T)
        return self.net(feat_bt.transpose(1, 2)).flatten(1).mean(dim=1)


class MPDMRDDiscriminator(nn.Module):
    def __init__(self, complex_mrd: bool = False):
        super().__init__()
        self.complex_mrd = complex_mrd
        self.mpds = nn.ModuleList([PeriodDisc(p) for p in (2, 3, 5, 7, 11)])
        self.mrds = nn.ModuleList([
            ResSpecDisc(512, 128, complex_ch=complex_mrd),
            ResSpecDisc(1024, 256, complex_ch=complex_mrd),
            ResSpecDisc(2048, 512, complex_ch=complex_mrd),
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mpd_logits = torch.stack([m(x.unsqueeze(1)) for m in self.mpds], dim=0).mean(dim=0)
        mrd_logits = torch.stack([m(x) for m in self.mrds], dim=0).mean(dim=0)
        return mpd_logits + mrd_logits, mpd_logits, mrd_logits


class MPDMRDSSLDiscriminator(nn.Module):
    """v3 trainable heads: MPD + Complex-MRD + SSLDiscHead (frozen WavLM kept external so ckpt stays ~2 MB)."""

    def __init__(self):
        super().__init__()
        self.base = MPDMRDDiscriminator(complex_mrd=True)
        self.ssl_head = SSLDiscHead(1536)

    def forward_heads(self, wav24: torch.Tensor, ssl_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, mpd, mrd = self.base(wav24)
        ssl = self.ssl_head(ssl_feat)
        return mpd, mrd, ssl


def _load_frozen_wavlm7(device: torch.device, model_id: str = "microsoft/wavlm-base-plus") -> nn.Module:
    from transformers import AutoModel

    m = AutoModel.from_pretrained(model_id)
    m.encoder.layers = m.encoder.layers[:7]
    m = m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def _extract_ssl_feat_from_24k(wavlm7: nn.Module, wav24: torch.Tensor) -> torch.Tensor:
    """Fast GPU 24k->16k linear resample + WavLM L1-3/L5-7 mean concat -> (B, T, 1536) float32."""
    b, t24 = wav24.shape
    t16 = int(round(t24 * (SR_SSL / SR)))
    w16 = F.interpolate(wav24.unsqueeze(1), size=t16, mode="linear", align_corners=False).squeeze(1)
    w16 = w16 - w16.mean(dim=1, keepdim=True)
    std = w16.std(dim=1, keepdim=True).clamp_min(1e-6)
    w16 = w16 / std
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=wav24.is_cuda):
        hs = wavlm7(input_values=w16, output_hidden_states=True).hidden_states
    h_lo = (hs[1].float() + hs[2].float() + hs[3].float()) * (1.0 / 3.0)
    h_mid = (hs[5].float() + hs[6].float() + hs[7].float()) * (1.0 / 3.0)
    return torch.cat([h_lo, h_mid], dim=-1)


class CropDataset(Dataset):
    def __init__(
        self,
        real_files: list[Path],
        fake_files: list[Path],
        train: bool = True,
        n_len: int | None = None,
        hard_fake_files: list[Path] | None = None,
        hard_fake_ratio: float = 0.5,
        apply_gain: bool = True,
    ):
        self.real_files = real_files
        self.fake_files = fake_files
        self.hard_fake_files = hard_fake_files or []
        self.hard_fake_ratio = hard_fake_ratio
        self.train = train
        self.apply_gain = apply_gain
        self.n_len = n_len or max(len(real_files), len(fake_files))

    def __len__(self) -> int:
        return self.n_len

    def _crop(self, p: Path, rng: random.Random) -> np.ndarray:
        x = load_24k_file(p)
        if x.size < CROP_SAMPLES:
            x = np.tile(x, (CROP_SAMPLES // max(1, x.size)) + 1)[:CROP_SAMPLES]
        elif self.train:
            s = rng.randint(0, x.size - CROP_SAMPLES)
            x = x[s : s + CROP_SAMPLES]
        else:
            s = (x.size - CROP_SAMPLES) // 2
            x = x[s : s + CROP_SAMPLES]
        if self.train:
            if self.apply_gain:
                gain = 10.0 ** (rng.uniform(-3.0, 3.0) / 20.0)
                x = x * gain
            x = x + np.random.normal(0.0, 1e-4, size=x.shape).astype(np.float32)
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = random if self.train else random.Random(1000 + idx)
        rp = self.real_files[idx % len(self.real_files)]
        if self.train and self.hard_fake_files and rng.random() < self.hard_fake_ratio:
            fp = self.hard_fake_files[rng.randrange(len(self.hard_fake_files))]
        else:
            fp = self.fake_files[idx % len(self.fake_files)]
        return torch.from_numpy(self._crop(rp, rng)), torch.from_numpy(self._crop(fp, rng))


def _auroc(real_s: list[float], fake_s: list[float]) -> float:
    pos, neg = len(real_s), len(fake_s)
    if pos == 0 or neg == 0:
        return 0.5
    pairs = [(float(v), 1) for v in real_s] + [(float(v), 0) for v in fake_s]
    pairs.sort(key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        vi = pairs[i][0]
        while j < n and pairs[j][0] == vi:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        pos_cnt = sum(pairs[k][1] for k in range(i, j))
        rank_sum += pos_cnt * avg_rank
        i = j
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def _make_crops(x: np.ndarray, full_coverage: bool = False) -> list[np.ndarray]:
    if x.size < CROP_SAMPLES:
        reps = (CROP_SAMPLES // max(1, x.size)) + 1
        return [np.tile(x, reps)[:CROP_SAMPLES]]
    if full_coverage:
        hop = CROP_SAMPLES // 2  # 50% overlap -> 100% coverage
        starts = list(range(0, x.size - CROP_SAMPLES + 1, hop))
        if starts[-1] != x.size - CROP_SAMPLES:
            starts.append(x.size - CROP_SAMPLES)
        return [x[s : s + CROP_SAMPLES] for s in starts]
    m = (x.size - CROP_SAMPLES) // 2
    e = x.size - CROP_SAMPLES
    return [x[:CROP_SAMPLES], x[m : m + CROP_SAMPLES], x[e : e + CROP_SAMPLES]]


class GANDiscScorer:
    """Batched GPU scorer supporting v1/v2 (MPD+MRD) and v3 (MPD + Complex-MRD + WavLM-SSL-Disc)."""

    def __init__(self, ckpt_path: Path, device: str = "cuda:0", shared_wavlm: nn.Module | None = None):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        sd = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
        self.arch = sd.get("arch", "v2")
        self.cal_stats: dict[str, tuple[float, float]] | None = sd.get("cal_stats")
        if self.arch == "v3":
            self.model: nn.Module = MPDMRDSSLDiscriminator().to(self.device)
            self.model.load_state_dict(sd["state_dict"])
            self.wavlm7 = shared_wavlm if shared_wavlm is not None else _load_frozen_wavlm7(self.device)
        else:
            self.model = MPDMRDDiscriminator(complex_mrd=False).to(self.device)
            self.model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
            self.wavlm7 = None
        self.model.eval()

    def _z(self, name: str, val: float) -> float:
        if not self.cal_stats or name not in self.cal_stats:
            return val
        mu, sd = self.cal_stats[name]
        return (val - mu) / max(sd, 0.1)

    @torch.no_grad()
    def score_wavs_24k(self, wavs_24k: list[np.ndarray], batch_size: int = 64, full_coverage: bool = False) -> list[dict[str, float]]:
        all_crops: list[np.ndarray] = []
        slices: list[tuple[int, int]] = []
        for x in wavs_24k:
            cs = _make_crops(x, full_coverage=full_coverage)
            s = len(all_crops)
            all_crops.extend(cs)
            slices.append((s, len(all_crops)))

        mpd_all, mrd_all, ssl_all = [], [], []
        for off in range(0, len(all_crops), batch_size):
            xb = torch.from_numpy(np.stack(all_crops[off : off + batch_size])).to(self.device, non_blocking=True)
            if self.arch == "v3":
                assert self.wavlm7 is not None
                feat = _extract_ssl_feat_from_24k(self.wavlm7, xb)
                mpd, mrd, ssl = self.model.forward_heads(xb, feat)  # type: ignore[operator]
                mpd_all.append(mpd.cpu())
                mrd_all.append(mrd.cpu())
                ssl_all.append(ssl.cpu())
            else:
                _, mpd, mrd = self.model(xb)
                mpd_all.append(mpd.cpu())
                mrd_all.append(mrd.cpu())

        mpd_v = torch.cat(mpd_all).numpy()
        mrd_v = torch.cat(mrd_all).numpy()
        ssl_v = torch.cat(ssl_all).numpy() if ssl_all else None

        out: list[dict[str, float]] = []
        for s, e in slices:
            mpd_m = float(np.mean(mpd_v[s:e]))
            mrd_m = float(np.mean(mrd_v[s:e]))
            if ssl_v is not None:
                ssl_m = float(np.mean(ssl_v[s:e]))
                z_mpd = self._z("mpd", mpd_m)
                z_mrd = self._z("mrd", mrd_m)
                z_ssl = self._z("ssl", ssl_m)
                z_gan = (z_mpd + z_mrd + z_ssl) / 3.0
                avg = (mpd_m + mrd_m + ssl_m) / 3.0
                tot = mpd_m + mrd_m + ssl_m
                out.append({
                    "gan_logit": tot,
                    "gan_avg": avg,
                    "mpd_logit": mpd_m,
                    "mrd_logit": mrd_m,
                    "ssl_logit": ssl_m,
                    "z_mpd": z_mpd,
                    "z_mrd": z_mrd,
                    "z_ssl": z_ssl,
                    "z_gan": z_gan,
                    "gan_prob": float(1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, z_gan))))),
                })
            else:
                gl = mpd_m + mrd_m
                z_mpd = self._z("mpd", mpd_m)
                z_mrd = self._z("mrd", mrd_m)
                z_gan = 0.5 * (z_mpd + z_mrd)
                out.append({
                    "gan_logit": gl,
                    "gan_avg": 0.5 * (mpd_m + mrd_m),
                    "mpd_logit": mpd_m,
                    "mrd_logit": mrd_m,
                    "z_mpd": z_mpd,
                    "z_mrd": z_mrd,
                    "z_gan": z_gan,
                    "gan_prob": float(1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, gl))))),
                })
        return out

    def score_wav(self, wav_path: Path, full_coverage: bool = False) -> dict[str, float]:
        return self.score_wavs_24k([load_24k_file(wav_path)], full_coverage=full_coverage)[0]

    def score_paths(self, wav_paths: list[Path], batch_size: int = 64, full_coverage: bool = False) -> list[dict[str, float]]:
        return self.score_wavs_24k([load_24k_file(p) for p in wav_paths], batch_size=batch_size, full_coverage=full_coverage)


def _load_val_crop(p: Path, cache: dict[Path, np.ndarray] | None = None) -> np.ndarray:
    if cache is not None and p in cache:
        return cache[p]
    x = load_24k_file(p)
    if x.size < CROP_SAMPLES:
        x = np.tile(x, (CROP_SAMPLES // max(1, x.size)) + 1)[:CROP_SAMPLES]
    else:
        s = (x.size - CROP_SAMPLES) // 2
        x = x[s : s + CROP_SAMPLES]
    if cache is not None:
        cache[p] = x
    return x


def _eval_disc_val(
    model: nn.Module,
    va_r: list[Path],
    va_f: list[Path],
    dev: torch.device,
    arch: str,
    wavlm7: nn.Module | None,
    val_cache: dict[Path, np.ndarray] | None = None,
) -> dict[str, Any]:
    model.eval()
    def _run_list(paths: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        arr = [_load_val_crop(p, val_cache) for p in paths]
        ms, rs, ss = [], [], []
        with torch.no_grad():
            for off in range(0, len(arr), 32):
                xb = torch.from_numpy(np.stack(arr[off : off + 32])).to(dev)
                if arch == "v3":
                    assert wavlm7 is not None
                    feat = _extract_ssl_feat_from_24k(wavlm7, xb)
                    m, r, s = model.forward_heads(xb, feat)  # type: ignore[operator]
                    ss.append(s.cpu())
                else:
                    _, m, r = model(xb)
                ms.append(m.cpu())
                rs.append(r.cpu())
        return torch.cat(ms).numpy(), torch.cat(rs).numpy(), (torch.cat(ss).numpy() if ss else None)

    rm, rr, rs = _run_list(va_r)
    fm, fr, fs = _run_list(va_f)
    mpd_mu, mpd_sd = float(np.mean(np.concatenate([rm, fm]))), float(np.std(np.concatenate([rm, fm])) + 1e-6)
    mrd_mu, mrd_sd = float(np.mean(np.concatenate([rr, fr]))), float(np.std(np.concatenate([rr, fr])) + 1e-6)
    cal_stats: dict[str, tuple[float, float]] = {"mpd": (mpd_mu, mpd_sd), "mrd": (mrd_mu, mrd_sd)}
    if rs is not None and fs is not None:
        all_s = np.concatenate([rs, fs])
        ssl_mu, ssl_sd = float(np.mean(all_s)), float(np.std(all_s) + 1e-6)
        cal_stats["ssl"] = (ssl_mu, ssl_sd)
        r_tot = ((rm - mpd_mu) / mpd_sd + (rr - mrd_mu) / mrd_sd + (rs - ssl_mu) / ssl_sd) / 3.0
        f_tot = ((fm - mpd_mu) / mpd_sd + (fr - mrd_mu) / mrd_sd + (fs - ssl_mu) / ssl_sd) / 3.0
        ssl_gap = float(np.mean(rs) - np.mean(fs))
        ssl_auc = _auroc(rs.tolist(), fs.tolist())
    else:
        r_tot = 0.5 * ((rm - mpd_mu) / mpd_sd + (rr - mrd_mu) / mrd_sd)
        f_tot = 0.5 * ((fm - mpd_mu) / mpd_sd + (fr - mrd_mu) / mrd_sd)
        ssl_gap = 0.0
        ssl_auc = 0.5
    return {
        "val_auroc": _auroc(r_tot.tolist(), f_tot.tolist()),
        "val_mpd_auc": _auroc(rm.tolist(), fm.tolist()),
        "val_mrd_auc": _auroc(rr.tolist(), fr.tolist()),
        "val_ssl_auc": ssl_auc,
        "val_real": float(np.mean(r_tot)),
        "val_fake": float(np.mean(f_tot)),
        "val_mpd_gap": float(np.mean(rm) - np.mean(fm)),
        "val_mrd_gap": float(np.mean(rr) - np.mean(fr)),
        "val_ssl_gap": ssl_gap,
        "cal_stats": cal_stats,
    }


def _render_fakes_for_rows(rows: list[dict[str, Any]], data_dir: Path, bin_path: Path, jobs_n: int, use_v3_fixes: bool) -> None:
    from eval_harness import ChimeraDaemon

    fake_dir = data_dir / "fake"
    raw_fake = data_dir / "fake_48k_tmp"
    fake_dir.mkdir(parents=True, exist_ok=True)
    raw_fake.mkdir(parents=True, exist_ok=True)
    iter1_cfg = json.loads((REPO / "exp_phys/configs/route_a_iter1.json").read_text())
    nrng = np.random.default_rng(123)
    daemon = ChimeraDaemon(bin_path=bin_path, jobs=jobs_n)
    try:
        for off in range(0, len(rows), 64):
            chunk = rows[off : off + 64]
            plans = [{"id": r["id"], "text": r["text"], "body": r["body"], "english_speech": True} for r in chunk]
            daemon._call({"cmd": "plan", "plans": plans})
            jobs = []
            for r in chunk:
                mode = nrng.random()
                v2_base = dict(V3_FIXES_DEFAULT) if use_v3_fixes else {}
                j: dict[str, Any] = {"plan_id": r["id"], "stem": r["id"]}
                if mode < 0.30:
                    if v2_base:
                        j["v2"] = v2_base
                elif mode < 0.55:
                    j["profile"] = dict(iter1_cfg.get(f"profile_{r['body']}", {}))
                    j["v2"] = {**dict(iter1_cfg.get(f"v2_{r['body']}", {})), **v2_base}
                else:
                    j["profile"] = {
                        "mucosaR": round(float(nrng.uniform(0.35, 1.85)), 3),
                        "oralMucosa": round(float(nrng.uniform(0.0, 0.85)), 3),
                        "zipperWedgeMs": round(float(nrng.uniform(0.16, 0.52)), 3),
                        "returnFilletMs": round(float(nrng.uniform(0.04, 0.24)), 3),
                        "directivityDb": round(float(nrng.uniform(-3.5, 2.5)), 2),
                        "chestTilt": round(float(nrng.uniform(-0.55, 0.35)), 2),
                        "teethNoiseScale": round(float(nrng.uniform(0.55, 1.35)), 2),
                        "thermalLossScale": round(float(nrng.uniform(0.4, 2.0)), 2),
                    }
                    j["v2"] = {
                        **v2_base,
                        "propHpHz": round(float(nrng.choice([0.0, 50.0, 90.0, 140.0])), 1),
                        "propWet": round(float(nrng.uniform(0.04, 0.26)), 3),
                        "propMidDb": round(float(nrng.uniform(-4.0, 2.0)), 2),
                    }
                jobs.append(j)
            daemon._call({"cmd": "render", "out_dir": str(raw_fake), "disable_cavity": True, "no_cavity_spans": False, "jobs": jobs})
            for r in chunk:
                wp48 = raw_fake / f"{r['id']}.wav"
                x24 = load_24k_file(wp48)
                out_f = fake_dir / f"{r['id']}.wav"
                sf.write(str(out_f), x24, SR, subtype="PCM_16")
                r["fake_wav"] = str(out_f)
                wp48.unlink(missing_ok=True)
            print(f"[DATA] Rendered & normalized {min(off + 64, len(rows))}/{len(rows)} FDTD fakes", flush=True)
    finally:
        daemon.close()


def cmd_prepare_f0_gender(args: argparse.Namespace) -> None:
    manifest_p = args.data_dir / "manifest.json"
    manifest = json.loads(manifest_p.read_text())
    changed = []
    n_m = n_f = 0
    for r in manifest:
        x24 = load_24k_file(Path(r["real_wav"]))
        f0 = estimate_median_f0(x24, SR)
        new_body = "male" if f0 < 165.0 else "female"
        r["real_f0_hz"] = round(f0, 1)
        if new_body == "male":
            n_m += 1
        else:
            n_f += 1
        if r.get("body") != new_body or args.rerender_all:
            r["body"] = new_body
            changed.append(r)
    print(f"[F0-GENDER] Estimated real F0 across {len(manifest)} clips: male={n_m}, female={n_f}, re-rendering={len(changed)}", flush=True)
    if changed:
        _render_fakes_for_rows(changed, args.data_dir, args.bin, args.jobs, use_v3_fixes=args.v3_fixes)
    out_m = args.data_dir / "manifest_f0.json"
    out_m.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[F0-GENDER] Saved {out_m}", flush=True)


def cmd_prepare_data(args: argparse.Namespace) -> None:
    data_dir = args.data_dir
    real_dir = data_dir / "real"
    real_dir.mkdir(parents=True, exist_ok=True)
    tgz = data_dir / "dev_clean.tar.gz"
    extract_root = data_dir / "extracted"
    if not extract_root.exists():
        for url in (
            "https://www.openslr.org/resources/141/dev_clean.tar.gz",
            "https://www.openslr.org/resources/60/dev-clean.tar.gz",
        ):
            print(f"[DATA] Downloading {url} ...", flush=True)
            try:
                urllib.request.urlretrieve(url, str(tgz))
                break
            except Exception as exc:
                print(f"[DATA] Failed {url}: {exc}", flush=True)
                if tgz.exists():
                    tgz.unlink()
        assert tgz.exists(), "Failed to download LibriTTS-R dev-clean"
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(tgz), "r:gz") as tf:
            tf.extractall(str(extract_root))

    wavs = sorted(extract_root.rglob("*.wav"))
    by_spk: dict[str, list[tuple[Path, str]]] = {}
    for wp in wavs:
        txt_p = wp.with_suffix(".normalized.txt")
        if not txt_p.exists():
            txt_p = wp.with_suffix(".original.txt")
        if not txt_p.exists():
            continue
        text = txt_p.read_text(encoding="utf-8", errors="ignore").strip()
        if len(text) < 18 or len(text) > 150:
            continue
        try:
            info = sf.info(str(wp))
            dur = info.frames / max(1, info.samplerate)
        except Exception:
            continue
        if not (2.0 <= dur <= 8.0):
            continue
        by_spk.setdefault(wp.parent.parent.name, []).append((wp, text))

    spks = sorted(by_spk.keys())
    rng = random.Random(42)
    rng.shuffle(spks)
    val_spks = set(spks[: max(1, len(spks) // 6)])
    selected: list[tuple[str, Path, str, str]] = []
    idx = 0
    while len(selected) < args.n_clips and any(by_spk.values()):
        progressed = False
        for spk in spks:
            lst = by_spk[spk]
            if not lst:
                continue
            wp, text = lst.pop(rng.randrange(len(lst)))
            selected.append((f"u{idx:04d}_{spk}", wp, text, "val" if spk in val_spks else "train"))
            idx += 1
            progressed = True
            if len(selected) >= args.n_clips:
                break
        if not progressed:
            break

    manifest = []
    for stem, wp, text, split in selected:
        x = load_24k_file(wp)
        out_r = real_dir / f"{stem}.wav"
        sf.write(str(out_r), x, SR, subtype="PCM_16")
        f0 = estimate_median_f0(x, SR)
        manifest.append({"id": stem, "text": text, "split": split, "body": "male" if f0 < 165.0 else "female", "real_f0_hz": round(f0, 1), "real_wav": str(out_r)})
    _render_fakes_for_rows(manifest, data_dir, args.bin, args.jobs, use_v3_fixes=True)
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def finetune_adversarial_disc(
    base_ckpt: Path,
    data_dir: Path,
    hard_fake_dir: Path,
    out_ckpt: Path,
    device: str = "cuda:0",
    epochs: int = 3,
    lr: float = 5e-5,
    r1_weight: float = 0.01,
    batch_size: int = 16,
    hard_fake_ratio: float = 0.20,
    shared_wavlm: nn.Module | None = None,
) -> dict[str, float]:
    m_path = data_dir / "manifest_f0.json"
    if not m_path.exists():
        m_path = data_dir / "manifest.json"
    manifest = json.loads(m_path.read_text())
    tr_r = [Path(r["real_wav"]) for r in manifest if r["split"] == "train"]
    tr_f = [Path(r["fake_wav"]) for r in manifest if r["split"] == "train"]
    va_r = [Path(r["real_wav"]) for r in manifest if r["split"] == "val"]
    va_f = [Path(r["fake_wav"]) for r in manifest if r["split"] == "val"]
    hard_f = sorted(hard_fake_dir.glob("*.wav"))
    if not hard_f:
        raise ValueError(f"No hard fake WAVs found in {hard_fake_dir}")

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    sd = torch.load(str(base_ckpt), map_location=dev, weights_only=True)
    arch = sd.get("arch", "v2")
    wavlm7 = (shared_wavlm if shared_wavlm is not None else _load_frozen_wavlm7(dev)) if arch == "v3" else None
    model: nn.Module = MPDMRDSSLDiscriminator().to(dev) if arch == "v3" else MPDMRDDiscriminator().to(dev)
    model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.5, 0.9), weight_decay=1e-4)
    dl_tr = DataLoader(CropDataset(tr_r, tr_f, train=True, hard_fake_files=hard_f, hard_fake_ratio=hard_fake_ratio, apply_gain=False), batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

    step = 0
    for _ep in range(1, epochs + 1):
        model.train()
        for xr, xf in dl_tr:
            xr, xf = _diff_augment_batch(xr.to(dev)), _diff_augment_batch(xf.to(dev))
            step += 1
            use_r1 = (step % 8 == 0) and (r1_weight > 0.0)
            if use_r1:
                xr.requires_grad_(True)
            if arch == "v3":
                assert wavlm7 is not None
                with torch.no_grad():
                    fr, ff = _extract_ssl_feat_from_24k(wavlm7, torch.cat([xr, xf], dim=0)).chunk(2, dim=0)
                dr_m, dr_r, dr_s = model.forward_heads(xr, fr)  # type: ignore[operator]
                df_m, df_r, df_s = model.forward_heads(xf, ff)  # type: ignore[operator]
                l_mpd = F.relu(1.0 - dr_m).mean() + F.relu(1.0 + df_m).mean()
                l_mrd = F.relu(1.0 - dr_r).mean() + F.relu(1.0 + df_r).mean()
                l_ssl = F.relu(1.0 - dr_s).mean() + F.relu(1.0 + df_s).mean()
                loss_d = (l_mpd + l_mrd + l_ssl) / 3.0
                if use_r1:
                    g = torch.autograd.grad((dr_m + dr_r).sum(), xr, create_graph=True)[0]
                    loss_d = loss_d + 0.5 * r1_weight * g.pow(2).sum(dim=1).mean()
            else:
                dr, dr_m, dr_r = model(xr)
                _, df_m, df_r = model(xf)
                loss_d = 0.5 * (F.relu(1.0 - dr_m).mean() + F.relu(1.0 + df_m).mean() + F.relu(1.0 - dr_r).mean() + F.relu(1.0 + df_r).mean())
                if use_r1:
                    g = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0]
                    loss_d = loss_d + 0.5 * r1_weight * g.pow(2).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    val = _eval_disc_val(model, va_r, va_f, dev, arch, wavlm7)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": arch, "state_dict": model.state_dict(), "cal_stats": val["cal_stats"], "val_auroc": val["val_auroc"], "val_mpd_gap": val["val_mpd_gap"], "val_mrd_gap": val["val_mrd_gap"], "val_ssl_gap": val["val_ssl_gap"]}, str(out_ckpt))
    print(f"[GAN ADV-REFRESH {arch}] hard_fakes={len(hard_f)} ep={epochs} AUROC={val['val_auroc']:.4f} mpd_gap={val['val_mpd_gap']:+.3f} mrd_gap={val['val_mrd_gap']:+.3f} ssl_gap={val['val_ssl_gap']:+.3f}", flush=True)
    return {"val_auroc": val["val_auroc"], "val_mpd_gap": val["val_mpd_gap"], "val_mrd_gap": val["val_mrd_gap"], "val_ssl_gap": val["val_ssl_gap"], "n_hard_fakes": len(hard_f)}


def cmd_train(args: argparse.Namespace) -> None:
    m_path = args.manifest if args.manifest else (args.data_dir / "manifest_f0.json" if (args.data_dir / "manifest_f0.json").exists() else args.data_dir / "manifest.json")
    manifest = json.loads(m_path.read_text())
    tr_r = [Path(r["real_wav"]) for r in manifest if r["split"] == "train"]
    tr_f = [Path(r["fake_wav"]) for r in manifest if r["split"] == "train"]
    va_r = [Path(r["real_wav"]) for r in manifest if r["split"] == "val"]
    va_f = [Path(r["fake_wav"]) for r in manifest if r["split"] == "val"]
    hard_f = sorted(args.extra_fake_dir.glob("*.wav")) if args.extra_fake_dir else []
    arch = "v3" if args.v3_arch else "v2"
    print(f"[GAN] arch={arch} manifest={m_path.name} real={len(tr_r)} fake={len(tr_f)} hard={len(hard_f)} split_head={args.split_head_loss} diff_aug={args.diff_aug} r1_w={args.r1_weight}", flush=True)

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    wavlm7 = _load_frozen_wavlm7(dev) if arch == "v3" else None
    model: nn.Module = MPDMRDSSLDiscriminator().to(dev) if arch == "v3" else MPDMRDDiscriminator().to(dev)
    if args.init_ckpt is not None:
        sd = torch.load(str(args.init_ckpt), map_location=dev, weights_only=True)
        model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[GAN] trainable params={n_params/1e6:.2f}M on {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.5, 0.9), weight_decay=1e-4)
    dl_tr = DataLoader(
        CropDataset(tr_r, tr_f, train=True, hard_fake_files=hard_f, apply_gain=not args.diff_aug),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_ckpt or (args.out_dir / f"disc_{arch}.pt")
    rep_path = args.out_report or (args.out_dir / f"report_{arch}.json")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    val_cache: dict[Path, np.ndarray] = {}
    best_score: tuple[float, float] | None = None
    best_epoch = 0
    best_val: dict[str, Any] = {}
    best_sd: dict[str, torch.Tensor] | None = None

    step = 0
    t0 = time.monotonic()
    val: dict[str, Any] = {}
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xr, xf in dl_tr:
            xr, xf = xr.to(dev), xf.to(dev)
            if args.diff_aug:
                xr, xf = _diff_augment_batch(xr), _diff_augment_batch(xf)
            step += 1
            use_r1 = (step % 8 == 0) and (args.r1_weight > 0.0)
            if use_r1:
                xr.requires_grad_(True)
            if arch == "v3":
                assert wavlm7 is not None
                with torch.no_grad():
                    fr, ff = _extract_ssl_feat_from_24k(wavlm7, torch.cat([xr, xf], dim=0)).chunk(2, dim=0)
                dr_m, dr_r, dr_s = model.forward_heads(xr, fr)  # type: ignore[operator]
                df_m, df_r, df_s = model.forward_heads(xf, ff)  # type: ignore[operator]
                l_mpd = F.relu(1.0 - dr_m).mean() + F.relu(1.0 + df_m).mean()
                l_mrd = F.relu(1.0 - dr_r).mean() + F.relu(1.0 + df_r).mean()
                l_ssl = F.relu(1.0 - dr_s).mean() + F.relu(1.0 + df_s).mean()
                loss_d = (l_mpd + l_mrd + l_ssl) / 3.0
                if use_r1:
                    g = torch.autograd.grad((dr_m + dr_r).sum(), xr, create_graph=True)[0]
                    loss_d = loss_d + 0.5 * args.r1_weight * g.pow(2).sum(dim=1).mean()
            else:
                dr, dr_m, dr_r = model(xr)
                _, df_m, df_r = model(xf)
                if args.split_head_loss:
                    loss_d = 0.5 * (F.relu(1.0 - dr_m).mean() + F.relu(1.0 + df_m).mean() + F.relu(1.0 - dr_r).mean() + F.relu(1.0 + df_r).mean())
                else:
                    loss_d = F.relu(1.0 - dr).mean() + F.relu(1.0 + (df_m + df_r)).mean()
                if use_r1:
                    g = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0]
                    loss_d = loss_d + 0.5 * args.r1_weight * g.pow(2).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum += float(loss_d.item())
            n_b += 1

        if ep % 2 == 0 or ep == args.epochs:
            val = _eval_disc_val(model, va_r, va_f, dev, arch, wavlm7, val_cache=val_cache)
            head_sum = val["val_mpd_auc"] + val["val_mrd_auc"] + (val["val_ssl_auc"] if arch == "v3" else 0.0)
            cur_score = (val["val_auroc"], head_sum)
            is_best = best_score is None or cur_score > best_score
            if is_best:
                best_score = cur_score
                best_epoch = ep
                best_val = val
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[GAN ep {ep:02d}/{args.epochs}] loss={loss_sum/max(1,n_b):.4f} "
                f"AUROC={val['val_auroc']:.4f} (mpd={val['val_mpd_auc']:.3f}/gap={val['val_mpd_gap']:+.3f} "
                f"mrd={val['val_mrd_auc']:.3f}/gap={val['val_mrd_gap']:+.3f}"
                + (f" ssl={val['val_ssl_auc']:.3f}/gap={val['val_ssl_gap']:+.3f}" if arch == "v3" else "")
                + f"){' *BEST*' if is_best else ''} dt={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    if best_sd is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        val = best_val
    torch.save({
        "arch": arch,
        "state_dict": model.state_dict(),
        "cal_stats": val["cal_stats"],
        "val_auroc": val["val_auroc"],
        "val_mpd_gap": val["val_mpd_gap"],
        "val_mrd_gap": val["val_mrd_gap"],
        "val_ssl_gap": val["val_ssl_gap"],
        "diff_aug": args.diff_aug,
        "r1_weight": args.r1_weight,
        "best_epoch": best_epoch,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "n_train": len(tr_r),
        "n_val": len(va_r),
    }, str(ckpt_path))

    scorer = GANDiscScorer(ckpt_path, device=args.device, shared_wavlm=wavlm7)
    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    arm_report: dict[str, Any] = {}
    for arm in ("B_ref_chcv0008", "B0_pure_fdtd", "RouteA_Iter1", "RouteA_Iter2_perc"):
        wd = REPO / "exp_phys/runs" / arm / "dev16"
        if not wd.exists():
            continue
        recs = scorer.score_paths([wd / f"{it['id']}.wav" for it in panel], full_coverage=True)
        arm_report[arm] = {}
        keys = ("z_gan", "z_mpd", "z_mrd", "z_ssl", "mpd_logit", "mrd_logit", "ssl_logit", "gan_avg") if arch == "v3" else ("z_gan", "z_mpd", "z_mrd", "mpd_logit", "mrd_logit", "gan_avg", "gan_logit")
        for grp, flt in [("all", lambda i: True), ("male", lambda i: panel[i]["body"] == "male"), ("female", lambda i: panel[i]["body"] == "female")]:
            sub = [r for i, r in enumerate(recs) if flt(i)]
            arm_report[arm][grp] = {k: round(float(np.mean([r[k] for r in sub])), 4) for k in keys}
        a = arm_report[arm]["all"]
        print(
            f"[SCORE {arm:18s}] z_gan={a['z_gan']:+.3f} (z_mpd={a['z_mpd']:+.3f} z_mrd={a['z_mrd']:+.3f}"
            + (f" z_ssl={a['z_ssl']:+.3f}" if arch == "v3" else "")
            + f") | M={arm_report[arm]['male']['z_gan']:+.3f} F={arm_report[arm]['female']['z_gan']:+.3f}",
            flush=True,
        )

    rep = {
        "arch": arch,
        "manifest": str(m_path.name),
        "val_auroc": round(val["val_auroc"], 5),
        "val_mpd_auc": round(val["val_mpd_auc"], 5),
        "val_mrd_auc": round(val["val_mrd_auc"], 5),
        "val_ssl_auc": round(val["val_ssl_auc"], 5),
        "val_mpd_gap": round(val["val_mpd_gap"], 4),
        "val_mrd_gap": round(val["val_mrd_gap"], 4),
        "val_ssl_gap": round(val["val_ssl_gap"], 4),
        "cal_stats": {k: [round(v[0], 5), round(v[1], 5)] for k, v in val["cal_stats"].items()},
        "diff_aug": args.diff_aug,
        "r1_weight": args.r1_weight,
        "best_epoch": best_epoch,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "n_train": len(tr_r),
        "n_val": len(va_r),
        "n_params": n_params,
        "full_coverage_eval": True,
        "dev16_scores": arm_report,
    }
    rep_path.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[GAN] Saved {ckpt_path} and {rep_path}", flush=True)


def cmd_attribute(args: argparse.Namespace) -> None:
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sd = torch.load(str(args.ckpt), map_location=dev, weights_only=True)
    arch = sd.get("arch", "v2")
    if arch == "v3":
        full = MPDMRDSSLDiscriminator().to(dev)
        full.load_state_dict(sd["state_dict"])
        mrds = full.base.mrds
    else:
        full_b = MPDMRDDiscriminator().to(dev)
        full_b.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
        mrds = full_b.mrds
    mrds.eval()
    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    wd = REPO / "exp_phys/runs" / args.arm / "dev16"
    out: dict[str, dict[str, float]] = {}
    for body in ("male", "female"):
        band_grads = np.zeros(len(BAND_EDGES) - 1, dtype=np.float64)
        n = 0
        for it in panel:
            if it["body"] != body:
                continue
            x = load_24k_file(wd / f"{it['id']}.wav")
            if x.size < CROP_SAMPLES:
                x = np.tile(x, (CROP_SAMPLES // max(1, x.size)) + 1)[:CROP_SAMPLES]
            else:
                s = (x.size - CROP_SAMPLES) // 2
                x = x[s : s + CROP_SAMPLES]
            xt = torch.from_numpy(x).unsqueeze(0).to(dev)
            for mrd in mrds:
                freqs = torch.linspace(0.0, SR / 2.0, mrd.n_fft // 2 + 1, device=dev)
                Z = torch.stft(xt, n_fft=mrd.n_fft, hop_length=mrd.hop, win_length=mrd.n_fft, window=mrd.window, return_complex=True)
                mag = Z.abs()
                log_mag = torch.log(mag.clamp_min(1e-5)).detach().requires_grad_(True)
                pow_mag = mag.clamp_min(1e-8).pow(0.3).detach()
                extra = [Z.real.detach() / (mag.detach() + 1e-4), Z.imag.detach() / (mag.detach() + 1e-4)] if mrd.complex_ch else None
                logit = mrd.forward_from_logmag(log_mag, pow_mag, extra).sum()
                logit.backward()
                g_f = log_mag.grad.abs().mean(dim=(0, 2)).cpu().numpy()
                for bi, (a, b) in enumerate(zip(BAND_EDGES[:-1], BAND_EDGES[1:])):
                    m = ((freqs >= a) & (freqs < b)).cpu().numpy()
                    if np.any(m):
                        band_grads[bi] += float(np.mean(g_f[m]))
            n += 1
        band_grads /= max(1, n * len(mrds))
        tot = band_grads.sum() + 1e-12
        out[body] = {f"{a}-{b}": round(100.0 * band_grads[bi] / tot, 3) for bi, (a, b) in enumerate(zip(BAND_EDGES[:-1], BAND_EDGES[1:]))}
        print(f"=== ALL-MRD 13-BAND SENSITIVITY ({args.arm}/{body}) ===", out[body])


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pd = sub.add_parser("prepare-data")
    pd.add_argument("--data-dir", type=Path, default=Path("/workspace/ut-phys/gan_data"))
    pd.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v3"))
    pd.add_argument("--n-clips", type=int, default=600)
    pd.add_argument("--jobs", type=int, default=20)
    pf = sub.add_parser("prepare-f0-gender")
    pf.add_argument("--data-dir", type=Path, default=Path("/workspace/ut-phys/gan_data"))
    pf.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v3"))
    pf.add_argument("--jobs", type=int, default=24)
    pf.add_argument("--v3-fixes", action="store_true")
    pf.add_argument("--rerender-all", action="store_true")
    pt = sub.add_parser("train")
    pt.add_argument("--data-dir", type=Path, default=Path("/workspace/ut-phys/gan_data"))
    pt.add_argument("--manifest", type=Path, default=None)
    pt.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan"))
    pt.add_argument("--out-ckpt", type=Path, default=None)
    pt.add_argument("--out-report", type=Path, default=None)
    pt.add_argument("--init-ckpt", type=Path, default=None)
    pt.add_argument("--extra-fake-dir", type=Path, default=None)
    pt.add_argument("--v3-arch", action="store_true")
    pt.add_argument("--diff-aug", action="store_true")
    pt.add_argument("--split-head-loss", action="store_true")
    pt.add_argument("--r1-weight", type=float, default=0.01)
    pt.add_argument("--device", default="cuda:0")
    pt.add_argument("--epochs", type=int, default=24)
    pt.add_argument("--batch-size", type=int, default=16)
    pt.add_argument("--lr", type=float, default=3e-4)
    pa = sub.add_parser("attribute")
    pa.add_argument("--ckpt", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v3.pt"))
    pa.add_argument("--arm", default="B0_pure_fdtd")
    pa.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    {"prepare-data": cmd_prepare_data, "prepare-f0-gender": cmd_prepare_f0_gender, "train": cmd_train, "attribute": cmd_attribute}[args.cmd](args)


if __name__ == "__main__":
    main()
