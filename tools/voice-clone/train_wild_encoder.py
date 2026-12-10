#!/usr/bin/env python3
"""Train Domain-Randomized Pure-Physical Wild Voice Encoder (`encoder_v9_wild.pt`).

100% pure-physical synthetic training (ZERO real human audio, ZERO neural vocoder audio):
  1. Samples N diverse Chassis v9-phys physical speakers (`sample_realistic_v7_u`), including
     expanded pharynx/oral tract lengths, epilarynx, glottal open-quotient & tension diversity.
  2. Renders 2 varied utterances per speaker from a 12-sentence bank (short, long, questions,
     nasal/sibilant/vowel-extreme sentences) via `PersistentRenderDaemon`.
  3. Applies synthetic Domain Randomization across 4 views per utterance:
       - Clean studio (25%)
       - Warm close-mic / bright laptop EQ biquad tilt ±7 dB (25%)
       - Narrowband phone / codec bandpass (250-350 Hz .. 3200-4500 Hz) + soft clip (15%)
       - Room reverberation RIR (RT60 0.15-0.55 s) + additive noise SNR 11-24 dB (35%)
  4. Runs `preprocess_wild_audio` -> batched GPU extraction (WavLM-SV, ECAPA2, Log-Mel,
     LPC-22, 6-band, 11-d source, 14-d dyn) -> trains `PhysicalVoiceEncoder` to recover
     the TRUE clean physical `u_v9` right through microphone/room/noise distortions!
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
from param_space import (
    CLEAN_GLOTTAL_KEYS,
    LASER_ALL_KEYS,
    V5_AFFINE_KEYS,
    V5_COSINE_KEYS,
    WALL_DAMP_KEYS,
    all_specs,
    sample_realistic_v7_u,
    u_to_profile,
)
from predict_profile import (
    FEAT_DIM_V8,
    PhysicalVoiceEncoder,
    build_feature_vector_v8,
    lpc_env_64_from_frames,
)
from tts_losses import (
    SR_SPEC,
    ModernTTSLossEngine,
    _effective_cpus,
    active_rms_normalize,
    enrich_src_stats,
)
from wild_clone import preprocess_wild_audio

REPO_ROOT = Path(__file__).resolve().parents[2]

WILD_TRAIN_SENTENCES: tuple[str, ...] = (
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls.",
    "Every sound here is air moving through a throat.",
    "She sells sea shells by the sea shore.",
    "Can you hear me clearly right now?",
    "That quick brown cat saw nine mice.",
    "She wears blue jeans and warm wool.",
    "How far away is the bright yellow moon?",
    "We need more fresh water and clean air.",
    "Many young musicians play violin at dawn.",
)


def _apply_domain_randomization(x: np.ndarray, sr: int, rng: np.random.Generator, kind: str) -> np.ndarray:
    """Apply strictly synthetic mic EQ / bandpass / room RIR / noise to clean CHIMERA audio."""
    y = np.asarray(x, dtype=np.float64)
    if kind == "clean":
        return active_rms_normalize(y, sr)

    if kind in ("warm_eq", "bright_eq", "noisy_eq"):
        # Random smooth spectral tilt via low-shelf / high-shelf mix
        if kind == "warm_eq" or (kind == "noisy_eq" and rng.random() < 0.5):
            fc_lo = float(rng.uniform(220.0, 480.0))
            fc_hi = float(rng.uniform(2200.0, 4200.0))
            sos_lo = scipy.signal.butter(2, fc_lo, btype="lowpass", fs=sr, output="sos")
            sos_hi = scipy.signal.butter(2, fc_hi, btype="highpass", fs=sr, output="sos")
            g_lo = float(rng.uniform(0.35, 1.15))
            g_hi = float(rng.uniform(-0.62, -0.15))
            y = y + g_lo * scipy.signal.sosfiltfilt(sos_lo, y) + g_hi * scipy.signal.sosfiltfilt(sos_hi, y)
        else:
            fc_hp = float(rng.uniform(100.0, 260.0))
            fc_hi = float(rng.uniform(2000.0, 4500.0))
            sos_hp = scipy.signal.butter(2, fc_hp, btype="highpass", fs=sr, output="sos")
            sos_hi = scipy.signal.butter(2, fc_hi, btype="highpass", fs=sr, output="sos")
            y = scipy.signal.sosfiltfilt(sos_hp, y)
            y = y + float(rng.uniform(0.35, 1.05)) * scipy.signal.sosfiltfilt(sos_hi, y)

    elif kind == "phone_bw":
        f_lo = float(rng.uniform(220.0, 420.0))
        f_hi = float(rng.uniform(3100.0, 4600.0))
        sos_bp = scipy.signal.butter(4, [f_lo, f_hi], btype="bandpass", fs=sr, output="sos")
        y = scipy.signal.sosfiltfilt(sos_bp, y)
        drive = float(rng.uniform(1.0, 2.2))
        y = np.tanh(y * drive) / drive

    if kind in ("reverb", "noisy_eq") and (kind == "reverb" or rng.random() < 0.45):
        rt60 = float(rng.uniform(0.16, 0.52))
        tau = rt60 / 6.91
        n_rir = int(min(0.60, rt60) * sr)
        t = np.arange(n_rir, dtype=np.float64) / sr
        rir = rng.normal(0.0, 1.0, size=n_rir) * np.exp(-t / max(tau, 0.02))
        # Direct sound + realistic early-to-late ratio
        drr = float(rng.uniform(1.2, 3.2))
        rir[0] = drr * float(np.sqrt(np.sum(rir[1:] ** 2) + 1e-12))
        rir /= float(np.sqrt(np.sum(rir ** 2)) + 1e-12)
        y = scipy.signal.fftconvolve(y, rir)[: len(y)]

    if kind in ("noisy_eq", "reverb") and (kind == "noisy_eq" or rng.random() < 0.45):
        snr_db = float(rng.uniform(11.0, 25.0))
        noise = rng.normal(0.0, 1.0, size=len(y))
        # Shape noise to pink/ambient floor
        sos_n = scipy.signal.butter(2, [80.0, float(rng.uniform(3500.0, 7500.0))], btype="bandpass", fs=sr, output="sos")
        noise = scipy.signal.sosfiltfilt(sos_n, noise)
        if rng.random() < 0.5:
            # 1/f pink tilt
            sp = np.fft.rfft(noise)
            fr = np.fft.rfftfreq(len(noise), d=1.0 / sr)
            sp *= 1.0 / np.sqrt(np.maximum(fr, 60.0))
            noise = np.fft.irfft(sp, n=len(noise))
        sig_rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
        noi_rms = float(np.sqrt(np.mean(noise ** 2) + 1e-12))
        y = y + noise * (sig_rms / (10.0 ** (snr_db / 20.0)) / noi_rms)

    return active_rms_normalize(y, sr)


def generate_wild_dataset(
    chimera_bin: Path,
    n_speakers: int,
    utts_per_spk: int,
    views_per_utt: int,
    num_jobs: int,
    seed: int,
    loss_engine: ModernTTSLossEngine,
    *,
    conformer_path: Path | None = DEFAULT_CONFORMER,
    daemon_fs: int = 32000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(feats_959, is_female, targets_u, spk_ids)` from pure CHIMERA + Domain Randomization."""
    rng = np.random.default_rng(seed)
    n_m = n_speakers // 2
    n_f = n_speakers - n_m
    u_m = sample_realistic_v7_u(rng, n_m, "male", include_f0=True)
    u_f = sample_realistic_v7_u(rng, n_f, "female", include_f0=True)

    meta: list[tuple[int, str, np.ndarray, int]] = []
    for i in range(n_m):
        sent_idxs = rng.choice(len(WILD_TRAIN_SENTENCES), size=utts_per_spk, replace=False)
        for si in sent_idxs:
            meta.append((i, "male", u_m[i], int(si)))
    for i in range(n_f):
        sent_idxs = rng.choice(len(WILD_TRAIN_SENTENCES), size=utts_per_spk, replace=False)
        for si in sent_idxs:
            meta.append((n_m + i, "female", u_f[i], int(si)))

    conf_p = conformer_path if (conformer_path is not None and conformer_path.exists()) else None
    t0 = time.time()
    all_feats: list[np.ndarray] = []
    all_isf: list[float] = []
    all_u: list[np.ndarray] = []
    all_sid: list[int] = []

    aug_kinds = ("clean", "warm_eq", "bright_eq", "phone_bw", "reverb", "noisy_eq")
    aug_probs = (0.20, 0.16, 0.16, 0.14, 0.14, 0.20)

    tmp_root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    chunk_size = 64
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=num_jobs, fs=daemon_fs, conformer_path=conf_p)
    try:
        base_plans = [
            {"id": f"{sex}_s{si}", "text": txt, "body": sex, "tail": 0.12}
            for sex in ("male", "female")
            for si, txt in enumerate(WILD_TRAIN_SENTENCES)
        ]
        daemon.plan(base_plans)

        with tempfile.TemporaryDirectory(prefix="chimera_wild_ds_", dir=tmp_root) as td:
            tmp_dir = Path(td)
            for start in range(0, len(meta), chunk_size):
                batch = meta[start : start + chunk_size]
                cdir = tmp_dir / f"b{start:05d}"
                cdir.mkdir(parents=True, exist_ok=True)
                jobs = []
                for bi, (sid, sex, u_vec, si) in enumerate(batch):
                    prof = u_to_profile(u_vec, sex, include_f0=True)
                    jobs.append({"stem": f"s{bi:04d}", "plan_id": f"{sex}_s{si}", "profile": prof})
                daemon.render(cdir, jobs)

                aug_paths: list[Path] = []
                aug_meta: list[tuple[int, str, np.ndarray]] = []
                for bi, (sid, sex, u_vec, _) in enumerate(batch):
                    wp = cdir / f"s{bi:04d}.wav"
                    if not wp.exists():
                        continue
                    x_dry, sr_dry = sf.read(str(wp), dtype="float32")
                    if x_dry.ndim > 1:
                        x_dry = x_dry.mean(axis=1)
                    for vi in range(views_per_utt):
                        kind = "clean" if vi == 0 else str(rng.choice(aug_kinds, p=aug_probs))
                        x_aug = _apply_domain_randomization(x_dry, int(sr_dry), rng, kind)
                        # Pass through same preprocessing as real wild upload!
                        _, x_clean, _ = preprocess_wild_audio(x_aug, int(sr_dry))
                        ap = cdir / f"aug_{bi:04d}_{vi}.wav"
                        sf.write(str(ap), x_clean.astype(np.float32), 48000)
                        aug_paths.append(ap)
                        aug_meta.append((sid, sex, u_vec))

                if aug_paths:
                    sexes_aug = [m[1] for m in aug_meta]
                    trimmed_24k, w16_cm_t, lens_16, _, _ = loss_engine._prep_batch_gpu(aug_paths)
                    sv_embs, _, _ = loss_engine._wavlm_forward_gpu(w16_cm_t, lens_16, need_sv=True, need_l13=False)
                    assert sv_embs is not None
                    ec2_embs = loss_engine._ecapa2_forward_gpu(w16_cm_t, lens_16)
                    spec_list = loss_engine.spectral_features_24k_batch(trimmed_24k, n_scales=2)
                    src_list = loss_engine._gpu_source_stats_batch(trimmed_24k, sexes_aug)
                    lpc_list = loss_engine._gpu_lpc_env_batch(trimmed_24k)

                    for ai, (sid, sex, u_vec) in enumerate(aug_meta):
                        _, mel_db_cpu, mel_mean, mel_std, _, band_db = spec_list[ai]
                        lpc64 = lpc_env_64_from_frames(lpc_list[ai], mel_db_cpu)
                        enrich_src_stats(src_list[ai], lpc_list[ai], mel_db_cpu, mel_std, sex)
                        ec2_i = ec2_embs[ai] if ec2_embs is not None else None
                        fv = build_feature_vector_v8(sv_embs[ai], ec2_i, mel_mean, mel_std, lpc64, band_db, src_list[ai])
                        if np.all(np.isfinite(fv)):
                            all_feats.append(fv)
                            all_isf.append(1.0 if sex == "female" else 0.0)
                            all_u.append(u_vec.astype(np.float32))
                            all_sid.append(sid)

                shutil.rmtree(cdir, ignore_errors=True)
                done_n = min(start + chunk_size, len(meta))
                if (start // chunk_size) % 3 == 0 or done_n == len(meta):
                    el = time.time() - t0
                    rate = done_n / max(el, 1e-3)
                    eta = (len(meta) - done_n) / max(rate, 1e-3)
                    print(
                        f"  [WildDR DataGen] {done_n}/{len(meta)} base clips ({len(all_feats)} views, {el:.1f}s, ETA {eta:.0f}s)",
                        flush=True,
                    )
    finally:
        daemon.close()

    return (
        np.stack(all_feats, axis=0),
        np.asarray(all_isf, dtype=np.float32),
        np.stack(all_u, axis=0),
        np.asarray(all_sid, dtype=np.int64),
    )


def train_wild_encoder(
    feats: np.ndarray,
    is_female: np.ndarray,
    targets_u: np.ndarray,
    spk_ids: np.ndarray,
    out_ckpt: Path,
    *,
    epochs: int = 130,
    batch_size: int = 256,
    lr: float = 1.3e-3,
    seed: int = 123,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    uniq = np.unique(spk_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(40, int(0.10 * len(uniq)))
    val_spks = set(uniq[:n_val].tolist())
    is_val = np.array([int(s) in val_spks for s in spk_ids], dtype=bool)
    is_tr = ~is_val

    f_tr = feats[is_tr]
    isf_tr = is_female[is_tr]
    u_tr = targets_u[is_tr]
    f_va = feats[is_val]
    isf_va = is_female[is_val]
    u_va = targets_u[is_val]

    feat_mean = f_tr.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(f_tr.std(axis=0), 1e-4).astype(np.float32)
    f_tr_n = (f_tr - feat_mean[None, :]) / feat_std[None, :]
    f_va_n = (f_va - feat_mean[None, :]) / feat_std[None, :]

    specs = all_specs("male", include_f0=True)
    w_list = []
    for i, s in enumerate(specs):
        if i == 0:
            w_list.append(2.2)
        elif s.key not in LASER_ALL_KEYS:
            w_list.append(0.1)
        elif s.key in {"pharynxScale", "oralScale", "epilarynx", "larynxOffset", "oqDelta", "tension", "skew2", "openSkew"}:
            w_list.append(2.0)
        elif s.key in CLEAN_GLOTTAL_KEYS or s.key in WALL_DAMP_KEYS:
            w_list.append(1.4)
        elif s.key in V5_COSINE_KEYS or s.key in V5_AFFINE_KEYS:
            w_list.append(1.2)
        else:
            w_list.append(1.0)
    w_vec = torch.tensor(w_list, dtype=torch.float32, device=device)
    w_vec = w_vec / w_vec.mean()

    model = PhysicalVoiceEncoder(in_dim=FEAT_DIM_V8, out_dim=len(specs), hidden=640, n_blocks=4, dropout=0.20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=4e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    tr_dl = DataLoader(
        TensorDataset(torch.from_numpy(f_tr_n), torch.from_numpy(isf_tr), torch.from_numpy(u_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    va_x = torch.from_numpy(f_va_n).to(device)
    va_isf = torch.from_numpy(isf_va).to(device)
    va_u = torch.from_numpy(u_va).to(device)

    best_val = float("inf")
    best_state = None
    best_pred = None
    for ep in range(epochs):
        model.train()
        for xb, isfb, ub in tr_dl:
            xb, isfb, ub = xb.to(device), isfb.to(device), ub.to(device)
            # Channel feature dropout encourages relying on speaker-invariant subspaces
            xb = xb + torch.randn_like(xb) * 0.12
            pred = model(xb, isfb)
            loss = (F.smooth_l1_loss(pred, ub, beta=0.05, reduction="none") * w_vec[None, :]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            vp = model(va_x, va_isf)
            vloss = float((F.smooth_l1_loss(vp, va_u, beta=0.05, reduction="none") * w_vec[None, :]).mean().item())
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_pred = vp.cpu().numpy()

    assert best_state is not None and best_pred is not None
    per_param: dict[str, dict[str, float]] = {}
    for j, s in enumerate(specs):
        yt = u_va[:, j]
        yp = best_pred[:, j]
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        if ss_tot < 1e-8:
            continue
        r2 = 1.0 - float(np.sum((yt - yp) ** 2)) / ss_tot
        per_param[s.key] = {"mae_u": round(float(np.mean(np.abs(yp - yt))), 4), "r2": round(r2, 3)}

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "in_dim": FEAT_DIM_V8,
            "out_dim": len(specs),
            "hidden": 640,
            "n_blocks": 4,
            "val_loss": best_val,
            "per_param_val": per_param,
        },
        str(out_ckpt),
    )
    top_r2 = sorted(per_param.items(), key=lambda kv: -kv[1]["r2"])[:14]
    print(f"Trained Domain-Randomized WildPhysicalVoiceEncoder -> {out_ckpt}  best_val={best_val:.5f}", flush=True)
    print("  Top recovered physical dims under wild DR (val R^2):", ", ".join(f"{k}={v['r2']:.2f}" for k, v in top_r2), flush=True)
    return {"val_loss": best_val, "per_param_val": per_param}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Domain-Randomized Pure-Physical Wild Voice Encoder.")
    ap.add_argument("--chimera-bin", type=Path, default=REPO_ROOT / "target/release/chimera")
    ap.add_argument("--n-speakers", type=int, default=1200)
    ap.add_argument("--utts-per-spk", type=int, default=2)
    ap.add_argument("--views-per-utt", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=min(16, _effective_cpus()))
    ap.add_argument("--daemon-fs", type=int, default=32000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "out/hill/voice-clone-v9/encoder_v9_wild.pt")
    ap.add_argument("--cache-npz", type=Path, default=REPO_ROOT / "out/hill/voice-clone-v9/wild_dr_dataset.npz")
    args = ap.parse_args()

    if args.cache_npz.exists():
        print(f"Loading cached Domain-Randomized dataset -> {args.cache_npz}", flush=True)
        d = np.load(str(args.cache_npz))
        feats, isf, targets_u, spk_ids = d["feats"], d["is_female"], d["targets_u"], d["spk_ids"]
    else:
        eng = ModernTTSLossEngine(load_wavlm_layers=False)
        feats, isf, targets_u, spk_ids = generate_wild_dataset(
            args.chimera_bin,
            args.n_speakers,
            args.utts_per_spk,
            args.views_per_utt,
            args.jobs,
            args.seed,
            eng,
            daemon_fs=args.daemon_fs,
        )
        args.cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(args.cache_npz), feats=feats, is_female=isf, targets_u=targets_u, spk_ids=spk_ids)
        print(f"Saved Domain-Randomized dataset -> {args.cache_npz} ({feats.shape})", flush=True)

    train_wild_encoder(feats, isf, targets_u, spk_ids, args.out, seed=args.seed)


if __name__ == "__main__":
    main()

