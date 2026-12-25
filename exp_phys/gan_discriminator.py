#!/usr/bin/env python3
"""Real-Human-Speech MPD + MRD GAN Discriminator for Pure-Physics Speech Evaluation & Optimization.

Trains a compact (~4M param) Multi-Period + Multi-Resolution Spectrogram Discriminator (Hinge + R1)
on real clean studio English (`LibriTTS-R dev-clean`, 24 kHz) vs diverse pure-FDTD (`disable_cavity=true`)
renders of the EXACT same texts!

Subcommands:
  prepare-data   Download LibriTTS-R dev-clean, extract 600 balanced 24kHz real WAVs, render 600 FDTD fakes
  train          Train MPD + MRD discriminator with Hinge loss + R1 penalty + gain/jitter aug
  attribute      Compute 13-band |dD/dlog(|STFT|)| artifact attribution on B0_pure_fdtd dev16 (M & F)
  score-dir      Score any directory of WAVs with trained disc_v1.pt
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import random
import subprocess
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

REPO = Path(__file__).resolve().parent.parent
SR = 24000
CROP_SAMPLES = 36000  # 1.5s @ 24 kHz
TARGET_RMS = 10.0 ** (-23.0 / 20.0)
BAND_EDGES = [0, 80, 150, 300, 500, 800, 1200, 1800, 2600, 3600, 5000, 7000, 10000, 12000]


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
        # x: (B, 1, T)
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), mode="reflect")
            t += n_pad
        x = x.view(b, c, t // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
        x = self.post(x)
        return x.flatten(1).mean(dim=1)  # scalar logit per clip


class ResSpecDisc(nn.Module):
    def __init__(self, n_fft: int, hop: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", torch.hann_window(n_fft))
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(2, 16, (3, 3), (1, 1), padding=(1, 1))),
            spectral_norm(nn.Conv2d(16, 32, (3, 3), (2, 2), padding=(1, 1))),
            spectral_norm(nn.Conv2d(32, 64, (3, 3), (2, 2), padding=(1, 1))),
            spectral_norm(nn.Conv2d(64, 128, (3, 3), (2, 2), padding=(1, 1))),
            spectral_norm(nn.Conv2d(128, 128, (3, 3), (2, 2), padding=(1, 1))),
        ])
        self.post = spectral_norm(nn.Conv2d(128, 1, (3, 3), 1, padding=(1, 1)))

    def forward_from_logmag(self, log_mag: torch.Tensor, pow_mag: torch.Tensor) -> torch.Tensor:
        x = torch.stack([log_mag, pow_mag], dim=1)  # (B, 2, F, T)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
        return self.post(x).flatten(1).mean(dim=1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: (B, T)
        Z = torch.stft(wav, n_fft=self.n_fft, hop_length=self.hop, win_length=self.n_fft, window=self.window, return_complex=True)
        mag = Z.abs()
        return self.forward_from_logmag(torch.log(mag.clamp_min(1e-5)), mag.clamp_min(1e-8).pow(0.3))


class MPDMRDDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mpds = nn.ModuleList([PeriodDisc(p) for p in (2, 3, 5, 7, 11)])
        self.mrds = nn.ModuleList([
            ResSpecDisc(512, 128),
            ResSpecDisc(1024, 256),
            ResSpecDisc(2048, 512),
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, T)
        mpd_logits = torch.stack([m(x.unsqueeze(1)) for m in self.mpds], dim=0).mean(dim=0)
        mrd_logits = torch.stack([m(x) for m in self.mrds], dim=0).mean(dim=0)
        return mpd_logits + mrd_logits, mpd_logits, mrd_logits


class CropDataset(Dataset):
    def __init__(
        self,
        real_files: list[Path],
        fake_files: list[Path],
        train: bool = True,
        n_len: int | None = None,
        hard_fake_files: list[Path] | None = None,
    ):
        self.real_files = real_files
        self.fake_files = fake_files
        self.hard_fake_files = hard_fake_files or []
        self.train = train
        self.n_len = n_len or max(len(real_files), len(fake_files))

    def __len__(self) -> int:
        return self.n_len

    def _crop(self, p: Path, rng: random.Random) -> np.ndarray:
        x = load_24k_file(p)
        if x.size < CROP_SAMPLES:
            reps = (CROP_SAMPLES // max(1, x.size)) + 1
            x = np.tile(x, reps)[:CROP_SAMPLES]
        elif self.train:
            s = rng.randint(0, x.size - CROP_SAMPLES)
            x = x[s : s + CROP_SAMPLES]
        else:
            s = (x.size - CROP_SAMPLES) // 2
            x = x[s : s + CROP_SAMPLES]
        if self.train:
            gain = 10.0 ** (rng.uniform(-3.0, 3.0) / 20.0)
            x = x * gain + np.random.normal(0.0, 1e-4, size=x.shape).astype(np.float32)
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = random if self.train else random.Random(1000 + idx)
        rp = self.real_files[idx % len(self.real_files)]
        if self.train and self.hard_fake_files and rng.random() < 0.5:
            fp = self.hard_fake_files[rng.randrange(len(self.hard_fake_files))]
        else:
            fp = self.fake_files[idx % len(self.fake_files)]
        return torch.from_numpy(self._crop(rp, rng)), torch.from_numpy(self._crop(fp, rng))


def _auroc(real_s: list[float], fake_s: list[float]) -> float:
    pairs = [(v, 1) for v in real_s] + [(v, 0) for v in fake_s]
    pairs.sort(key=lambda t: t[0])
    pos = len(real_s)
    neg = len(fake_s)
    if pos == 0 or neg == 0:
        return 0.5
    rank_sum = 0.0
    for i, (_, lbl) in enumerate(pairs, 1):
        if lbl == 1:
            rank_sum += i
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


class GANDiscScorer:
    def __init__(self, ckpt_path: Path, device: str = "cuda:0"):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.model = MPDMRDDiscriminator().to(self.device)
        sd = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
        self.model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
        self.model.eval()

    @torch.no_grad()
    def score_wav(self, wav_path: Path) -> dict[str, float]:
        x = load_24k_file(wav_path)
        if x.size < CROP_SAMPLES:
            reps = (CROP_SAMPLES // max(1, x.size)) + 1
            x = np.tile(x, reps)[:CROP_SAMPLES]
            crops = [x]
        else:
            # Deterministic 3-crop average (start/center/end) for rock-solid scoring
            m = (x.size - CROP_SAMPLES) // 2
            e = x.size - CROP_SAMPLES
            crops = [x[:CROP_SAMPLES], x[m : m + CROP_SAMPLES], x[e : e + CROP_SAMPLES]]
        xb = torch.from_numpy(np.stack(crops)).to(self.device)
        tot, mpd, mrd = self.model(xb)
        gl = float(tot.mean().item())
        mpd_m = float(mpd.mean().item())
        mrd_m = float(mrd.mean().item())
        return {
            "gan_logit": gl,
            "mpd_logit": mpd_m,
            "mrd_logit": mrd_m,
            "gan_avg": 0.5 * (mpd_m + mrd_m),
            "gan_prob": float(1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, gl))))),
        }

    def score_paths(self, wav_paths: list[Path]) -> list[dict[str, float]]:
        return [self.score_wav(p) for p in wav_paths]


def cmd_prepare_data(args: argparse.Namespace) -> None:
    import sys
    sys.path.insert(0, str(REPO / "exp_phys"))
    from eval_harness import ChimeraDaemon

    data_dir = args.data_dir
    real_dir = data_dir / "real"
    fake_dir = data_dir / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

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
                print(f"[DATA] Downloaded {tgz.stat().st_size/1e6:.1f} MB", flush=True)
                break
            except Exception as exc:
                print(f"[DATA] Failed {url}: {exc}", flush=True)
                if tgz.exists():
                    tgz.unlink()
        assert tgz.exists(), "Failed to download LibriTTS-R / LibriTTS dev-clean"
        print("[DATA] Extracting tarball...", flush=True)
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(tgz), "r:gz") as tf:
            tf.extractall(str(extract_root))

    # Collect balanced speaker utterances (2.0s - 8.0s) with normalized transcripts
    wavs = sorted(extract_root.rglob("*.wav"))
    print(f"[DATA] Found {len(wavs)} candidate WAVs", flush=True)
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
        spk = wp.parent.parent.name
        by_spk.setdefault(spk, []).append((wp, text))

    spks = sorted(by_spk.keys())
    rng = random.Random(42)
    rng.shuffle(spks)
    selected: list[tuple[str, Path, str, str]] = []  # (stem, path, text, split)
    idx = 0
    while len(selected) < args.n_clips and any(by_spk.values()):
        progressed = False
        for spk in spks:
            lst = by_spk[spk]
            if not lst:
                continue
            wp, text = lst.pop(rng.randrange(len(lst)))
            # Speaker-disjoint train/val split: first 15% of speakers -> val
            split = "val" if spk in set(spks[: max(1, len(spks) // 6)]) else "train"
            selected.append((f"u{idx:04d}_{spk}", wp, text, split))
            idx += 1
            progressed = True
            if len(selected) >= args.n_clips:
                break
        if not progressed:
            break

    print(f"[DATA] Selected {len(selected)} clips across {len(spks)} speakers", flush=True)
    manifest = []
    for stem, wp, text, split in selected:
        x = load_24k_file(wp)
        out_r = real_dir / f"{stem}.wav"
        sf.write(str(out_r), x, SR, subtype="PCM_16")
        body = "female" if (hash(wp.parent.parent.name) % 2 == 0) else "male"
        manifest.append({"id": stem, "text": text, "split": split, "body": body, "real_wav": str(out_r)})

    # Render matched diverse pure-FDTD fakes (50% stock/Iter1, 50% randomized physical perturbations)
    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
    iter1_cfg = json.loads((REPO / "exp_phys/configs/route_a_iter1.json").read_text())
    nrng = np.random.default_rng(123)
    try:
        for off in range(0, len(manifest), 64):
            chunk = manifest[off : off + 64]
            plans = [{"id": r["id"], "text": r["text"], "body": r["body"], "english_speech": True} for r in chunk]
            daemon._call({"cmd": "plan", "plans": plans})
            jobs = []
            for r in chunk:
                mode = nrng.random()
                j: dict[str, Any] = {"plan_id": r["id"], "stem": r["id"]}
                if mode < 0.25:
                    pass  # pure B0 stock
                elif mode < 0.50:
                    j["profile"] = dict(iter1_cfg.get(f"profile_{r['body']}", {}))
                    j["v2"] = dict(iter1_cfg.get(f"v2_{r['body']}", {}))
                else:
                    j["profile"] = {
                        "mucosaR": round(float(nrng.uniform(0.35, 1.85)), 3),
                        "oralMucosa": round(float(nrng.uniform(0.0, 0.85)), 3),
                        "zipperWedgeMs": round(float(nrng.uniform(0.16, 0.55)), 3),
                        "returnFilletMs": round(float(nrng.uniform(0.04, 0.22)), 3),
                        "directivityDb": round(float(nrng.uniform(-3.5, 2.5)), 2),
                        "chestTilt": round(float(nrng.uniform(-0.55, 0.35)), 2),
                        "teethNoiseScale": round(float(nrng.uniform(0.55, 1.35)), 2),
                        "thermalLossScale": round(float(nrng.uniform(0.4, 2.0)), 2),
                    }
                    j["v2"] = {
                        "propHpHz": round(float(nrng.choice([0.0, 50.0, 90.0, 140.0])), 1),
                        "propWet": round(float(nrng.uniform(0.04, 0.26)), 3),
                        "propMidDb": round(float(nrng.uniform(-4.0, 2.0)), 2),
                    }
                jobs.append(j)
            raw_fake = data_dir / "fake_48k_tmp"
            raw_fake.mkdir(parents=True, exist_ok=True)
            daemon._call({"cmd": "render", "out_dir": str(raw_fake), "disable_cavity": True, "no_cavity_spans": False, "jobs": jobs})
            for r in chunk:
                wp48 = raw_fake / f"{r['id']}.wav"
                x24 = load_24k_file(wp48)
                out_f = fake_dir / f"{r['id']}.wav"
                sf.write(str(out_f), x24, SR, subtype="PCM_16")
                r["fake_wav"] = str(out_f)
                wp48.unlink(missing_ok=True)
            print(f"[DATA] Rendered & normalized {min(off + 64, len(manifest))}/{len(manifest)} FDTD fakes", flush=True)
    finally:
        daemon.close()

    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[DATA] DONE manifest={data_dir / 'manifest.json'}", flush=True)


def _eval_disc_val(
    model: MPDMRDDiscriminator,
    va_r: list[Path],
    va_f: list[Path],
    dev: torch.device,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        rs, fs = [], []
        rs_mpd, fs_mpd = [], []
        rs_mrd, fs_mrd = [], []
        for p in va_r[:80]:
            x = load_24k_file(p)
            if x.size < CROP_SAMPLES:
                x = np.tile(x, (CROP_SAMPLES // max(1, x.size)) + 1)[:CROP_SAMPLES]
            else:
                s = (x.size - CROP_SAMPLES) // 2
                x = x[s : s + CROP_SAMPLES]
            t, m, r = model(torch.from_numpy(x).unsqueeze(0).to(dev))
            rs.append(float(t.item()))
            rs_mpd.append(float(m.item()))
            rs_mrd.append(float(r.item()))
        for p in va_f[:80]:
            x = load_24k_file(p)
            if x.size < CROP_SAMPLES:
                x = np.tile(x, (CROP_SAMPLES // max(1, x.size)) + 1)[:CROP_SAMPLES]
            else:
                s = (x.size - CROP_SAMPLES) // 2
                x = x[s : s + CROP_SAMPLES]
            t, m, r = model(torch.from_numpy(x).unsqueeze(0).to(dev))
            fs.append(float(t.item()))
            fs_mpd.append(float(m.item()))
            fs_mrd.append(float(r.item()))
    return {
        "val_auroc": _auroc(rs, fs),
        "val_real": float(np.mean(rs)),
        "val_fake": float(np.mean(fs)),
        "val_mpd_gap": float(np.mean(rs_mpd) - np.mean(fs_mpd)),
        "val_mrd_gap": float(np.mean(rs_mrd) - np.mean(fs_mrd)),
        "val_mpd_real": float(np.mean(rs_mpd)),
        "val_mpd_fake": float(np.mean(fs_mpd)),
        "val_mrd_real": float(np.mean(rs_mrd)),
        "val_mrd_fake": float(np.mean(fs_mrd)),
    }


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
) -> dict[str, float]:
    """Online adversarial refresh: fine-tune D on LibriTTS-R real vs replay + newly found FDTD elites."""
    manifest = json.loads((data_dir / "manifest.json").read_text())
    tr_r = [Path(r["real_wav"]) for r in manifest if r["split"] == "train"]
    tr_f = [Path(r["fake_wav"]) for r in manifest if r["split"] == "train"]
    va_r = [Path(r["real_wav"]) for r in manifest if r["split"] == "val"]
    va_f = [Path(r["fake_wav"]) for r in manifest if r["split"] == "val"]
    hard_f = sorted(hard_fake_dir.glob("*.wav"))
    if not hard_f:
        raise ValueError(f"No hard fake WAVs found in {hard_fake_dir}")

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = MPDMRDDiscriminator().to(dev)
    sd = torch.load(str(base_ckpt), map_location=dev, weights_only=True)
    model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.5, 0.9), weight_decay=1e-4)
    dl_tr = DataLoader(
        CropDataset(tr_r, tr_f, train=True, hard_fake_files=hard_f),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        drop_last=True,
    )

    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        for xr, xf in dl_tr:
            xr = xr.to(dev)
            xf = xf.to(dev)
            step += 1
            use_r1 = (step % 8 == 0) and (r1_weight > 0.0)
            if use_r1:
                xr.requires_grad_(True)
            dr, dr_mpd, dr_mrd = model(xr)
            df, df_mpd, df_mrd = model(xf)
            loss_mpd = F.relu(1.0 - dr_mpd).mean() + F.relu(1.0 + df_mpd).mean()
            loss_mrd = F.relu(1.0 - dr_mrd).mean() + F.relu(1.0 + df_mrd).mean()
            loss_d = 0.5 * (loss_mpd + loss_mrd)
            if use_r1:
                g = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0]
                loss_d = loss_d + 0.5 * r1_weight * g.pow(2).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    val = _eval_disc_val(model, va_r, va_f, dev)
    model.eval()
    hard_scores = []
    with torch.no_grad():
        for p in hard_f[:64]:
            x = load_24k_file(p)
            if x.size < CROP_SAMPLES:
                x = np.tile(x, (CROP_SAMPLES // max(1, x.size)) + 1)[:CROP_SAMPLES]
            else:
                s = (x.size - CROP_SAMPLES) // 2
                x = x[s : s + CROP_SAMPLES]
            _, m, r = model(torch.from_numpy(x).unsqueeze(0).to(dev))
            hard_scores.append(float(0.5 * (m.item() + r.item())))
    hard_avg = float(np.mean(hard_scores)) if hard_scores else 0.0

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "val_auroc": val["val_auroc"],
            "val_real": val["val_real"],
            "val_fake": val["val_fake"],
            "val_mpd_gap": val["val_mpd_gap"],
            "val_mrd_gap": val["val_mrd_gap"],
            "hard_fake_logit": hard_avg,
        },
        str(out_ckpt),
    )
    print(
        f"[GAN ADV-REFRESH] hard_fakes={len(hard_f)} ep={epochs} "
        f"val_AUROC={val['val_auroc']:.4f} mpd_gap={val['val_mpd_gap']:+.3f} "
        f"mrd_gap={val['val_mrd_gap']:+.3f} hard_fake_avg={hard_avg:+.3f} -> {out_ckpt}",
        flush=True,
    )
    return {
        "val_auroc": val["val_auroc"],
        "val_mpd_gap": val["val_mpd_gap"],
        "val_mrd_gap": val["val_mrd_gap"],
        "hard_fake_logit": hard_avg,
        "n_hard_fakes": len(hard_f),
    }


def cmd_train(args: argparse.Namespace) -> None:
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    tr_r = [Path(r["real_wav"]) for r in manifest if r["split"] == "train"]
    tr_f = [Path(r["fake_wav"]) for r in manifest if r["split"] == "train"]
    va_r = [Path(r["real_wav"]) for r in manifest if r["split"] == "val"]
    va_f = [Path(r["fake_wav"]) for r in manifest if r["split"] == "val"]
    hard_f = sorted(args.extra_fake_dir.glob("*.wav")) if args.extra_fake_dir else []
    print(
        f"[GAN] train real={len(tr_r)} fake={len(tr_f)} hard_fake={len(hard_f)} | val real={len(va_r)} fake={len(va_f)} "
        f"| split_head={args.split_head_loss} r1_w={args.r1_weight}",
        flush=True,
    )

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = MPDMRDDiscriminator().to(dev)
    if args.init_ckpt is not None:
        sd = torch.load(str(args.init_ckpt), map_location=dev, weights_only=True)
        model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
        print(f"[GAN] Loaded init checkpoint: {args.init_ckpt}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[GAN] MPD+MRD params={n_params/1e6:.2f}M on {dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.5, 0.9), weight_decay=1e-4)
    dl_tr = DataLoader(
        CropDataset(tr_r, tr_f, train=True, hard_fake_files=hard_f),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_ckpt or (args.out_dir / "disc_v1.pt")
    rep_path = args.out_report or (args.out_dir / "report.json")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    step = 0
    t0 = time.monotonic()
    val: dict[str, float] = {}

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_b = 0
        for xr, xf in dl_tr:
            xr = xr.to(dev)
            xf = xf.to(dev)
            step += 1
            use_r1 = (step % 8 == 0) and (args.r1_weight > 0.0)
            if use_r1:
                xr.requires_grad_(True)
            dr, dr_mpd, dr_mrd = model(xr)
            df, df_mpd, df_mrd = model(xf)
            if args.split_head_loss:
                loss_mpd = F.relu(1.0 - dr_mpd).mean() + F.relu(1.0 + df_mpd).mean()
                loss_mrd = F.relu(1.0 - dr_mrd).mean() + F.relu(1.0 + df_mrd).mean()
                loss_d = 0.5 * (loss_mpd + loss_mrd)
            else:
                loss_d = F.relu(1.0 - dr).mean() + F.relu(1.0 + df).mean()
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
            val = _eval_disc_val(model, va_r, va_f, dev)
            print(
                f"[GAN ep {ep:02d}/{args.epochs}] loss={loss_sum/max(1,n_b):.4f} "
                f"val_real={val['val_real']:+.3f} val_fake={val['val_fake']:+.3f} gap={val['val_real']-val['val_fake']:.3f} "
                f"mpd_gap={val['val_mpd_gap']:+.3f} mrd_gap={val['val_mrd_gap']:+.3f} "
                f"AUROC={val['val_auroc']:.4f} elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "val_auroc": val["val_auroc"],
            "val_real": val["val_real"],
            "val_fake": val["val_fake"],
            "val_mpd_gap": val["val_mpd_gap"],
            "val_mrd_gap": val["val_mrd_gap"],
            "split_head_loss": args.split_head_loss,
            "r1_weight": args.r1_weight,
        },
        str(ckpt_path),
    )

    # Score dev16 arms with the trained real-human GAN discriminator!
    scorer = GANDiscScorer(ckpt_path, device=args.device)
    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    arm_report: dict[str, Any] = {}
    for arm in ("B_ref_chcv0008", "B0_pure_fdtd", "RouteA_Iter1"):
        wd = REPO / "exp_phys/runs" / arm / "dev16"
        if not wd.exists():
            continue
        recs = [scorer.score_wav(wd / f"{it['id']}.wav") for it in panel]
        arm_report[arm] = {}
        for grp, flt in [("all", lambda i: True), ("male", lambda i: panel[i]["body"] == "male"), ("female", lambda i: panel[i]["body"] == "female")]:
            sub = [r for i, r in enumerate(recs) if flt(i)]
            arm_report[arm][grp] = {
                k: round(float(np.mean([r[k] for r in sub])), 4)
                for k in ("gan_logit", "mpd_logit", "mrd_logit", "gan_avg", "gan_prob")
            }
        print(
            f"[GAN SCORE {arm:15s}] all={arm_report[arm]['all']['gan_logit']:+.3f} "
            f"(avg={arm_report[arm]['all']['gan_avg']:+.3f} mpd={arm_report[arm]['all']['mpd_logit']:+.3f} mrd={arm_report[arm]['all']['mrd_logit']:+.3f}) | "
            f"M={arm_report[arm]['male']['gan_logit']:+.3f} F={arm_report[arm]['female']['gan_logit']:+.3f}",
            flush=True,
        )

    rep = {
        "val_auroc": round(val["val_auroc"], 5),
        "val_real_logit": round(val["val_real"], 4),
        "val_fake_logit": round(val["val_fake"], 4),
        "val_mpd_gap": round(val["val_mpd_gap"], 4),
        "val_mrd_gap": round(val["val_mrd_gap"], 4),
        "split_head_loss": args.split_head_loss,
        "r1_weight": args.r1_weight,
        "n_params": n_params,
        "dev16_scores": arm_report,
    }
    rep_path.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[GAN] Saved {ckpt_path} and {rep_path}", flush=True)


def cmd_attribute(args: argparse.Namespace) -> None:
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = MPDMRDDiscriminator().to(dev)
    sd = torch.load(str(args.ckpt), map_location=dev, weights_only=True)
    model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
    model.eval()
    mrd2048 = model.mrds[2]
    freqs = torch.linspace(0.0, SR / 2.0, 1025, device=dev)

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
            Z = torch.stft(xt, n_fft=2048, hop_length=512, win_length=2048, window=mrd2048.window, return_complex=True)
            mag = Z.abs()
            log_mag = torch.log(mag.clamp_min(1e-5)).detach().requires_grad_(True)
            pow_mag = mag.clamp_min(1e-8).pow(0.3).detach()
            logit = mrd2048.forward_from_logmag(log_mag, pow_mag).sum()
            logit.backward()
            g_f = log_mag.grad.abs().mean(dim=(0, 2)).cpu().numpy()
            for bi, (a, b) in enumerate(zip(BAND_EDGES[:-1], BAND_EDGES[1:])):
                m = ((freqs >= a) & (freqs < b)).cpu().numpy()
                band_grads[bi] += float(np.mean(g_f[m]))
            n += 1
        band_grads /= max(1, n)
        tot = band_grads.sum() + 1e-12
        print(f"\n=== 13-BAND GAN ARTIFACT ATTRIBUTION ({args.arm} / {body.upper()}) ===")
        out[body] = {}
        for bi, (a, b) in enumerate(zip(BAND_EDGES[:-1], BAND_EDGES[1:])):
            lbl = f"{a}-{b}"
            pct = 100.0 * band_grads[bi] / tot
            bar = "#" * int(round(pct * 1.5))
            print(f"  {lbl:11s} Hz | {pct:5.2f}% | {bar}")
            out[body][lbl] = round(pct, 3)

    rep_path = args.ckpt.parent / "report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text())
        rep["attribution_13band"] = out
        rep_path.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[GAN] Saved attribution into {rep_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pd = sub.add_parser("prepare-data")
    pd.add_argument("--data-dir", type=Path, default=Path("/workspace/ut-phys/gan_data"))
    pd.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera"))
    pd.add_argument("--n-clips", type=int, default=600)
    pd.add_argument("--jobs", type=int, default=20)
    pt = sub.add_parser("train")
    pt.add_argument("--data-dir", type=Path, default=Path("/workspace/ut-phys/gan_data"))
    pt.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan"))
    pt.add_argument("--out-ckpt", type=Path, default=None)
    pt.add_argument("--out-report", type=Path, default=None)
    pt.add_argument("--init-ckpt", type=Path, default=None)
    pt.add_argument("--extra-fake-dir", type=Path, default=None)
    pt.add_argument("--split-head-loss", action="store_true")
    pt.add_argument("--r1-weight", type=float, default=1.0)
    pt.add_argument("--device", default="cuda:0")
    pt.add_argument("--epochs", type=int, default=16)
    pt.add_argument("--batch-size", type=int, default=16)
    pt.add_argument("--lr", type=float, default=2e-4)
    pa = sub.add_parser("attribute")
    pa.add_argument("--ckpt", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v1.pt"))
    pa.add_argument("--arm", default="B0_pure_fdtd")
    pa.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    {"prepare-data": cmd_prepare_data, "train": cmd_train, "attribute": cmd_attribute}[args.cmd](args)


if __name__ == "__main__":
    main()
