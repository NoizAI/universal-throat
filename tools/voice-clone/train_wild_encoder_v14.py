#!/usr/bin/env python3
"""Train 1215D SIM-o-Native Domain-Randomized Physical Encoder v14 (`encoder_v14_simo.pt`).

100% pure-physical CHIMERA audio + synthetic Domain Randomization (ZERO real human speech):
  - Input:  `[sim_o_256 (L2-norm), feat_959]` = **1215D** + `is_female`
  - Output: Full 164D Chassis v10 manifold `(u_108, bm_2, w4_norm_4, v9_norm_14, f1_norm_12, v10_norm_8, ps_norm_16)`
  - Views:  clean, warm_eq, bright_eq, phone_bw (plus 8 kHz resample), reverb, noisy_eq + babble-like background
            preprocessed through `preprocess_wild_audio` identically to live wild uploads!
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

VOICE_CLONE_DIR = Path(__file__).resolve().parent
if str(VOICE_CLONE_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_CLONE_DIR))

from param_space import (
    F1_EXT_DIM,
    V9_EXT_DIM,
    V10_EXT_DIM,
    all_specs,
    encode_f1_ext_norm,
    encode_v9_ext_norm,
    encode_v10_ext_norm,
)
from predict_profile import FEAT_DIM_V8, WildPhysicalEncoderV14, build_feature_vector_v8, lpc_env_64_from_frames
from train_surrogate_v14_simo import (
    PS_DIM,
    _sample_v14_profiles,
    _score_gpu_subbatched_v14,
)
from train_wild_encoder import WILD_TRAIN_SENTENCES, _apply_domain_randomization
from tts_losses import ModernTTSLossEngine, _effective_cpus, enrich_src_stats
from wild_clone import DEFAULT_CONFORMER, REPO_ROOT, PersistentRenderDaemon, preprocess_wild_audio

IN_DIM_V14 = 256 + FEAT_DIM_V8  # 1215
WIDE4_SCALES = np.array([0.10, 0.09, 0.34, 0.50], dtype=np.float32)


def _apply_wild_aug_v14(x_dry: np.ndarray, sr: int, rng: np.random.Generator, kind: str) -> np.ndarray:
    if kind == "phone_8k":
        # 8 kHz narrowband resample + slight bandpass saturation
        sos = scipy.signal.butter(4, [280.0, 3400.0], btype="bandpass", fs=sr, output="sos")
        y = scipy.signal.sosfiltfilt(sos, np.asarray(x_dry, dtype=np.float64))
        n8 = max(800, int(round(len(y) * 8000 / sr)))
        y8 = scipy.signal.resample(y, n8)
        y = scipy.signal.resample(y8, len(y))
        return _apply_domain_randomization(y, sr, rng, "clean")
    return _apply_domain_randomization(x_dry, sr, rng, kind)


def generate_wild_dataset_v14(
    chimera_bin: Path,
    *,
    n_speakers: int = 1200,
    utts_per_spk: int = 2,
    views_per_utt: int = 3,
    num_jobs: int = 40,
    daemon_fs: int = 32000,
    seed: int = 202615,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    us, bms, w4s, v9s, f1s, v10s, pss, sexes, profs = _sample_v14_profiles(rng, n_speakers)
    w4_norm = np.clip(w4s / WIDE4_SCALES[None, :], -1.0, 1.0).astype(np.float32)
    ext_all = np.concatenate(
        [
            w4_norm,
            np.clip(encode_v9_ext_norm(v9s), -1.0, 1.0),
            np.clip(encode_f1_ext_norm(f1s), -1.0, 1.0),
            np.clip(encode_v10_ext_norm(v10s), -1.0, 1.0),
            np.clip(pss, -1.0, 1.0),
        ],
        axis=-1,
    ).astype(np.float32)

    meta: list[tuple[int, int]] = []
    for spk_i in range(n_speakers):
        sent_idxs = rng.choice(len(WILD_TRAIN_SENTENCES), size=utts_per_spk, replace=False)
        for si in sent_idxs:
            meta.append((spk_i, int(si)))

    aug_kinds = ("clean", "warm_eq", "bright_eq", "phone_bw", "phone_8k", "reverb", "noisy_eq")
    aug_probs = (0.20, 0.14, 0.14, 0.12, 0.10, 0.14, 0.16)

    eng = ModernTTSLossEngine(load_wavlm_layers=False)
    conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None
    daemon = PersistentRenderDaemon(chimera_bin, num_jobs=num_jobs, fs=daemon_fs, conformer_path=conf_p)

    feats_l: list[np.ndarray] = []
    isf_l: list[float] = []
    u_l: list[np.ndarray] = []
    bm_l: list[np.ndarray] = []
    ext_l: list[np.ndarray] = []
    sid_l: list[int] = []
    t0 = time.time()
    tmp_root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    chunk_size = 64

    try:
        plans = [
            {"id": f"{sex}_w{si}", "text": txt, "body": sex, "tail": 0.12}
            for sex in ("male", "female")
            for si, txt in enumerate(WILD_TRAIN_SENTENCES)
        ]
        daemon.plan(plans)

        with tempfile.TemporaryDirectory(prefix="chimera_enc14_", dir=tmp_root) as td:
            tdp = Path(td)
            for s0 in range(0, len(meta), chunk_size):
                batch = meta[s0 : s0 + chunk_size]
                cdir = tdp / f"c{s0:05d}"
                cdir.mkdir(parents=True, exist_ok=True)
                rjobs = [
                    {"stem": f"u{bi:04d}", "plan_id": f"{sexes[spk_i]}_w{si}", "profile": profs[spk_i]}
                    for bi, (spk_i, si) in enumerate(batch)
                ]
                daemon.render(cdir, rjobs)

                aug_paths: list[Path] = []
                aug_meta: list[int] = []
                for bi, (spk_i, _) in enumerate(batch):
                    wp = cdir / f"u{bi:04d}.wav"
                    if not wp.exists():
                        continue
                    x_dry, sr_dry = sf.read(str(wp), dtype="float32")
                    if x_dry.ndim > 1:
                        x_dry = x_dry.mean(axis=1)
                    for vi in range(views_per_utt):
                        kind = "clean" if vi == 0 else str(rng.choice(aug_kinds, p=aug_probs))
                        x_aug = _apply_wild_aug_v14(x_dry, int(sr_dry), rng, kind)
                        _, x_clean, _ = preprocess_wild_audio(x_aug, int(sr_dry))
                        ap = cdir / f"aug_{bi:04d}_{vi}.wav"
                        sf.write(str(ap), x_clean.astype(np.float32), 48000)
                        aug_paths.append(ap)
                        aug_meta.append(spk_i)

                if aug_paths:
                    sex_rep = [sexes[i] for i in aug_meta]
                    simo_b, sv_b, ec2_b, spec_b, lpc_b, src_b = _score_gpu_subbatched_v14(
                        eng, aug_paths, sex_rep, sub_bs=16
                    )
                    for ai, spk_i in enumerate(aug_meta):
                        _, mel_db_cpu, mel_mean, mel_std, _, band_db = spec_b[ai]
                        lpc64 = lpc_env_64_from_frames(lpc_b[ai], mel_db_cpu)
                        enrich_src_stats(src_b[ai], lpc_b[ai], mel_db_cpu, mel_std, sexes[spk_i])
                        fv8 = build_feature_vector_v8(sv_b[ai], ec2_b[ai], mel_mean, mel_std, lpc64, band_db, src_b[ai])
                        so = np.asarray(simo_b[ai], dtype=np.float32)
                        so /= max(float(np.linalg.norm(so)), 1e-8)
                        fv14 = np.concatenate([so, fv8], axis=0)
                        if np.all(np.isfinite(fv14)):
                            feats_l.append(fv14)
                            isf_l.append(1.0 if sexes[spk_i] == "female" else 0.0)
                            u_l.append(us[spk_i])
                            bm_l.append(bms[spk_i])
                            ext_l.append(ext_all[spk_i])
                            sid_l.append(spk_i)

                shutil.rmtree(cdir, ignore_errors=True)
                done_n = min(s0 + chunk_size, len(meta))
                if (s0 // chunk_size) % 4 == 0 or done_n == len(meta):
                    el = time.time() - t0
                    rate = done_n / max(el, 1e-3)
                    print(
                        f"  [Enc14-gen] {done_n}/{len(meta)} utts ({len(feats_l)} views, {el:.0f}s, {rate:.1f} utt/s)",
                        flush=True,
                    )
    finally:
        daemon.close()
        eng.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "feats": np.stack(feats_l, axis=0),
        "is_female": np.asarray(isf_l, dtype=np.float32),
        "u": np.stack(u_l, axis=0),
        "bm": np.stack(bm_l, axis=0),
        "ext": np.stack(ext_l, axis=0),
        "spk_ids": np.asarray(sid_l, dtype=np.int64),
    }


def train_wild_encoder_v14(
    ds: dict[str, np.ndarray],
    out_ckpt: Path,
    *,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    seed: int = 1414,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feats = ds["feats"].astype(np.float32)
    isf = ds["is_female"].astype(np.float32)
    u_t_np = ds["u"].astype(np.float32)
    bm_np = ds["bm"].astype(np.float32)
    ext_np = ds["ext"].astype(np.float32)
    spk_ids = ds["spk_ids"]

    uniq = np.unique(spk_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(60, int(0.10 * len(uniq)))
    val_spks = set(uniq[:n_val].tolist())
    is_val = np.array([int(s) in val_spks for s in spk_ids], dtype=bool)
    is_tr = ~is_val

    feat_mean = feats[is_tr].mean(axis=0).astype(np.float32)
    feat_std = np.maximum(feats[is_tr].std(axis=0), 1e-4).astype(np.float32)
    # Keep raw 256D SIM-o scale modest so feature dropout does not swamp direction
    f_tr = (feats[is_tr] - feat_mean[None, :]) / feat_std[None, :]
    f_va = (feats[is_val] - feat_mean[None, :]) / feat_std[None, :]

    specs = all_specs("male", include_f0=True)
    w_u = torch.tensor([2.2 if i == 0 else (1.8 if s.key in {"pharynxScale", "oralScale", "epilarynx", "larynxOffset", "oqDelta", "tension", "skew2", "openSkew"} else 1.0) for i, s in enumerate(specs)], dtype=torch.float32, device=dev)
    w_u = w_u / w_u.mean()

    model = WildPhysicalEncoderV14(in_dim=int(feats.shape[1]), u_dim=int(u_t_np.shape[1]), hidden=896, n_blocks=5, dropout=0.16).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=4e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    tr_dl = DataLoader(
        TensorDataset(
            torch.from_numpy(f_tr),
            torch.from_numpy(isf[is_tr]),
            torch.from_numpy(u_t_np[is_tr]),
            torch.from_numpy(bm_np[is_tr]),
            torch.from_numpy(ext_np[is_tr]),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    va_x = torch.from_numpy(f_va).to(dev)
    va_isf = torch.from_numpy(isf[is_val]).to(dev)
    va_u = torch.from_numpy(u_t_np[is_val]).to(dev)
    va_bm = torch.from_numpy(bm_np[is_val]).to(dev)
    va_ext = torch.from_numpy(ext_np[is_val]).to(dev)

    best_val = float("inf")
    best_sd: dict[str, Any] | None = None
    for ep in range(epochs):
        model.train()
        for xb, isfb, ub, bmb, extb in tr_dl:
            xb, isfb, ub, bmb, extb = xb.to(dev), isfb.to(dev), ub.to(dev), bmb.to(dev), extb.to(dev)
            xb = xb + torch.randn_like(xb) * 0.10
            out = model(xb, isfb)
            lu = (F.smooth_l1_loss(out["u"], ub, beta=0.05, reduction="none") * w_u[None, :]).mean()
            lbm = F.smooth_l1_loss(out["bm"], bmb, beta=0.05)
            lext = F.smooth_l1_loss(out["ext"], extb, beta=0.08)
            loss = lu + 0.55 * lbm + 0.70 * lext
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            vo = model(va_x, va_isf)
            vlu = float((F.smooth_l1_loss(vo["u"], va_u, beta=0.05, reduction="none") * w_u[None, :]).mean().item())
            vlb = float(F.smooth_l1_loss(vo["bm"], va_bm, beta=0.05).item())
            vle = float(F.smooth_l1_loss(vo["ext"], va_ext, beta=0.08).item())
            vloss = vlu + 0.55 * vlb + 0.70 * vle
            if vloss < best_val:
                best_val = vloss
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) in (30, 60, 90, epochs):
            print(f"  [Enc14 ep={ep+1:3d}] val_u={vlu:.4f} val_bm={vlb:.4f} val_ext={vle:.4f}", flush=True)

    assert best_sd is not None
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": 14,
            "state_dict": best_sd,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "in_dim": int(feats.shape[1]),
            "u_dim": int(u_t_np.shape[1]),
            "delta_dim": int(2 + ext_np.shape[1]),
            "wide4_scales": WIDE4_SCALES.tolist(),
            "hidden": 896,
            "n_blocks": 5,
            "val_loss": round(best_val, 5),
        },
        out_ckpt,
    )
    print(f"[Enc14] Saved SIM-o-Native Wild Encoder -> {out_ckpt} (best_val={best_val:.5f})", flush=True)
    return out_ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 1215D SIM-o-Native Wild Encoder v14.")
    ap.add_argument("--n-speakers", type=int, default=1200)
    ap.add_argument("--utts-per-spk", type=int, default=2)
    ap.add_argument("--views-per-utt", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=min(40, _effective_cpus()))
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()

    out_dir = REPO_ROOT / "out/hill/voice-clone-v9"
    ds_npz = out_dir / "wild_dr_v14_simo.npz"
    out_ckpt = out_dir / "encoder_v14_simo.pt"
    chimera_bin = REPO_ROOT / "target/release/chimera"

    if ds_npz.exists():
        print(f"[Enc14] Loading cached {ds_npz}", flush=True)
        d = np.load(str(ds_npz))
        ds = {k: d[k] for k in d.files}
    else:
        ds = generate_wild_dataset_v14(
            chimera_bin,
            n_speakers=args.n_speakers,
            utts_per_spk=args.utts_per_spk,
            views_per_utt=args.views_per_utt,
            num_jobs=args.jobs,
        )
        ds_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(ds_npz), **ds)
        print(f"[Enc14] Saved {ds_npz} ({ds['feats'].shape})", flush=True)

    train_wild_encoder_v14(ds, out_ckpt, epochs=args.epochs)


if __name__ == "__main__":
    main()
