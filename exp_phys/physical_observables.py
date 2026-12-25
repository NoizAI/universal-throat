#!/usr/bin/env python3
"""GPU Analysis-by-Synthesis (AbS) physical observables extractor & comparator.

Computes physically interpretable acoustic observables directly on GPU tensors
(zero disk I/O, zero neural networks, strictly offline reference matching):
  1. 4-band subband Spectral Flatness Measure (SFM):
       0.5-1.5 kHz, 1.5-4.0 kHz, 4.0-8.0 kHz (@24 kHz) + 8.0-16.0 kHz (@48 kHz)
  2. Formant-band energy share (dB) & Peak-to-Valley sharpness (p95-p15 dB):
       F1 (0.3-1.0 kHz), F2 (1.0-2.4 kHz), F3 (2.4-3.8 kHz), F4 (3.8-5.5 kHz)
  3. Voiced CPP (Cepstral Peak Prominence) & HNR (Harmonic-to-Noise Ratio, dB)
  4. Voiced spectral tilt: H1-F2, H1-F3, F1-F3 (dB)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

SR_24 = 24000
SR_48 = 48000
FORMANT_BANDS = (
    (300.0, 1000.0),   # F1
    (1000.0, 2400.0),  # F2
    (2400.0, 3800.0),  # F3
    (3800.0, 5500.0),  # F4
)
SFM_BANDS_24 = (
    (500.0, 1500.0),
    (1500.0, 4000.0),
    (4000.0, 8000.0),
)
SFM_BAND_48 = (8000.0, 16000.0)


class PhysicalObservablesExtractor:
    def __init__(self, device: torch.device | str = "cuda:0"):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.win24 = torch.hann_window(2048, device=self.device)
        self.win48 = torch.hann_window(2048, device=self.device)
        freqs24 = torch.linspace(0.0, SR_24 / 2.0, 1025, device=self.device)
        freqs48 = torch.linspace(0.0, SR_48 / 2.0, 1025, device=self.device)
        self.f_masks = [(freqs24 >= lo) & (freqs24 < hi) for lo, hi in FORMANT_BANDS]
        self.h1_mask = (freqs24 >= 70.0) & (freqs24 < 380.0)
        self.sfm24_masks = [(freqs24 >= lo) & (freqs24 < hi) for lo, hi in SFM_BANDS_24]
        self.sfm48_mask = (freqs48 >= SFM_BAND_48[0]) & (freqs48 < SFM_BAND_48[1])

        # Cepstral quefrency range [2.5 ms, 14 ms] @ 24 kHz (71..400 Hz)
        self.q_lo = int(round(0.0025 * SR_24))
        self.q_hi = int(round(0.0140 * SR_24))
        # Normalized lag range for HNR autocorrelation @ 24 kHz (70..400 Hz)
        self.lag_lo = int(round(SR_24 / 400.0))
        self.lag_hi = int(round(SR_24 / 70.0))
        # Precompute linear baseline regressor for CPP over [q_lo, q_hi)
        q_idx = torch.arange(self.q_lo, self.q_hi, device=self.device, dtype=torch.float32)
        q_c = q_idx - q_idx.mean()
        self.q_c = q_c
        self.q_den = (q_c * q_c).sum().clamp_min(1e-8)

    @staticmethod
    def _band_sfm(pow_act: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bp = pow_act[mask].clamp_min(1e-12)
        geo = torch.exp(torch.log(bp).mean(dim=0))
        ari = bp.mean(dim=0).clamp_min(1e-12)
        return (geo / ari).clamp(0.0, 1.0).mean()

    @torch.no_grad()
    def extract(
        self,
        pow2048_24: torch.Tensor,
        w24_t: torch.Tensor,
        pow2048_48: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute physical observables from already-computed 24 kHz (and optional 48 kHz) GPU tensors.

        Args:
            pow2048_24: (1025, T) power spectrum |STFT(24k, n_fft=2048, hop=512)|^2 on `self.device`.
            w24_t: (N,) normalized 24 kHz waveform tensor on `self.device`.
            pow2048_48: optional (1025, T48) power spectrum |STFT(48k, n_fft=2048, hop=1024)|^2.
        """
        fr_e = pow2048_24.mean(dim=0)
        act = fr_e > (fr_e.max() * 1e-3)
        if not bool(act.any()):
            act = torch.ones_like(fr_e, dtype=torch.bool)
        pow_act = pow2048_24[:, act]
        tot_act = pow_act.sum(dim=0).clamp_min(1e-12)

        # 1) Subband SFM (active frames)
        sfms = [self._band_sfm(pow_act, m) for m in self.sfm24_masks]
        if pow2048_48 is not None and pow2048_48.shape[1] > 0:
            fe48 = pow2048_48.mean(dim=0)
            a48 = fe48 > (fe48.max() * 1e-3)
            if not bool(a48.any()):
                a48 = torch.ones_like(fe48, dtype=torch.bool)
            sfms.append(self._band_sfm(pow2048_48[:, a48], self.sfm48_mask))
        else:
            sfms.append(torch.zeros((), device=self.device))
        sfm_vec = torch.stack(sfms)  # (4,)

        # 2) Formant-band energy share (dB) & P2V sharpness (p95-p15 dB)
        f_shares = []
        f_p2vs = []
        for m in self.f_masks:
            bp = pow_act[m]
            sh = 10.0 * torch.log10((bp.sum(dim=0) / tot_act).clamp_min(1e-12))
            f_shares.append(sh.mean())
            lp = 10.0 * torch.log10(bp.clamp_min(1e-12))
            p2v = torch.quantile(lp, 0.95, dim=0) - torch.quantile(lp, 0.15, dim=0)
            f_p2vs.append(p2v.mean())
        f_share_vec = torch.stack(f_shares)  # (4,)
        f_p2v_vec = torch.stack(f_p2vs)      # (4,)

        # 3) Voiced frames via GPU batched normalized autocorrelation (2048 win, 512 hop)
        n_fft_ac = 4096
        if w24_t.numel() >= 2048:
            frames = w24_t.unfold(0, 2048, 512) * self.win24  # (T_ac, 2048)
            fr_en = frames.square().mean(dim=1)
            e_mask = fr_en > (fr_en.max() * 1e-2)
            # Cap voiced-frame batch to <=64 evenly spaced frames for bounded <2 ms cost
            idx_e = torch.nonzero(e_mask, as_tuple=False).squeeze(-1)
            if idx_e.numel() > 64:
                sel = torch.linspace(0, idx_e.numel() - 1, 64, device=self.device).long()
                idx_e = idx_e[sel]
            if idx_e.numel() == 0:
                idx_e = torch.zeros(1, device=self.device, dtype=torch.long)
            vf = frames[idx_e]  # (V, 2048)
            vf = vf - vf.mean(dim=1, keepdim=True)
            spec_ac = torch.fft.rfft(vf, n=n_fft_ac, dim=1)
            ac = torch.fft.irfft(spec_ac.real.square() + spec_ac.imag.square(), n=n_fft_ac, dim=1)
            r0 = ac[:, 0:1].clamp_min(1e-10)
            r_norm = ac[:, self.lag_lo : self.lag_hi] / r0
            r_max = r_norm.amax(dim=1)
            voiced = r_max > 0.35
            if not bool(voiced.any()):
                voiced = torch.ones_like(r_max, dtype=torch.bool)
            rm_v = r_max[voiced].clamp(0.01, 0.999)
            hnr_db = (10.0 * torch.log10(rm_v / (1.0 - rm_v).clamp_min(1e-4))).mean()

            # Real cepstrum CPP on voiced frames
            vf_v = vf[voiced]
            mag_v = torch.fft.rfft(vf_v, n=2048, dim=1).abs().clamp_min(1e-6)
            log_mag = torch.log(mag_v)
            ceps = torch.fft.irfft(log_mag, n=2048, dim=1)[:, self.q_lo : self.q_hi]  # (Vv, Q)
            c_mean = ceps.mean(dim=1, keepdim=True)
            slope = ((ceps - c_mean) * self.q_c[None, :]).sum(dim=1, keepdim=True) / self.q_den
            trend = c_mean + slope * self.q_c[None, :]
            cpp_val = (ceps - trend).amax(dim=1).mean() * (20.0 / math.log(10.0))  # dB scale

            # 4) Voiced spectral tilt: H1-F2, H1-F3, F1-F3 (dB)
            pw_v = mag_v.square()  # (Vv, 1025)
            h1_db = 10.0 * torch.log10(pw_v[:, self.h1_mask].amax(dim=1).clamp_min(1e-12))
            f1_db = 10.0 * torch.log10(pw_v[:, self.f_masks[0]].amax(dim=1).clamp_min(1e-12))
            f2_db = 10.0 * torch.log10(pw_v[:, self.f_masks[1]].amax(dim=1).clamp_min(1e-12))
            f3_db = 10.0 * torch.log10(pw_v[:, self.f_masks[2]].amax(dim=1).clamp_min(1e-12))
            tilt_vec = torch.stack([(h1_db - f2_db).mean(), (h1_db - f3_db).mean(), (f1_db - f3_db).mean()])
        else:
            hnr_db = torch.zeros((), device=self.device)
            cpp_val = torch.zeros((), device=self.device)
            tilt_vec = torch.zeros(3, device=self.device)

        return {
            "sfm": sfm_vec,
            "f_share": f_share_vec,
            "f_p2v": f_p2v_vec,
            "cpp": cpp_val,
            "hnr": hnr_db,
            "tilt": tilt_vec,
            "has_48": torch.tensor(1.0 if pow2048_48 is not None else 0.0, device=self.device),
        }

    @torch.no_grad()
    def compare(self, pred: dict[str, torch.Tensor], ref: dict[str, torch.Tensor]) -> dict[str, float]:
        has_48 = bool(float(pred["has_48"].item()) > 0.5 and float(ref["has_48"].item()) > 0.5)
        n_sfm = 4 if has_48 else 3
        sfm_err = (pred["sfm"][:n_sfm] - ref["sfm"][:n_sfm]).abs().mean() / 0.15
        f_sh_err = (pred["f_share"] - ref["f_share"]).abs().mean() / 6.0
        f_pv_err = (pred["f_p2v"] - ref["f_p2v"]).abs().mean() / 8.0
        formant_err = 0.6 * f_sh_err + 0.4 * f_pv_err
        cpp_err = (pred["cpp"] - ref["cpp"]).abs() / 4.0
        hnr_err = (pred["hnr"] - ref["hnr"]).abs() / 6.0
        cpp_hnr_err = 0.5 * (cpp_err + hnr_err)
        tilt_err = (pred["tilt"] - ref["tilt"]).abs().mean() / 8.0
        loss_abs = 0.35 * sfm_err + 0.30 * formant_err + 0.20 * cpp_hnr_err + 0.15 * tilt_err
        vals = torch.stack([loss_abs, sfm_err, formant_err, cpp_hnr_err, tilt_err]).cpu().tolist()
        return {
            "loss_abs": float(vals[0]),
            "abs_sfm": float(vals[1]),
            "abs_formant": float(vals[2]),
            "abs_cpp_hnr": float(vals[3]),
            "abs_tilt": float(vals[4]),
        }


def _self_test() -> None:
    import argparse
    import json
    import time
    from pathlib import Path
    import soundfile as sf
    import soxr
    from eval_harness import REPO

    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="B_ref_chcv0008,B0_pure_fdtd,RouteA_Iter1,RouteA_Iter3_v3ssl")
    ap.add_argument("--split", default="dev16")
    ap.add_argument("--device", default="cuda:2")
    args = ap.parse_args()

    panel = json.loads((REPO / "exp_phys/panel.json").read_text())[args.split]
    ext = PhysicalObservablesExtractor(args.device)
    win = torch.hann_window(2048, device=ext.device)

    def feat_dir(wd: Path) -> list[dict[str, torch.Tensor]]:
        out = []
        for it in panel:
            x, sr = sf.read(str(wd / f"{it['id']}.wav"), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            x = np.nan_to_num(x, nan=0.0)
            rms = float(np.sqrt(np.mean(x * x) + 1e-12))
            if rms > 1e-7:
                x = x * ((10.0 ** (-23.0 / 20.0)) / rms)
            x24 = soxr.resample(x, sr, SR_24).astype(np.float32) if sr != SR_24 else x
            x48 = soxr.resample(x, sr, SR_48).astype(np.float32) if sr != SR_48 else x
            t24 = torch.from_numpy(x24).to(ext.device)
            t48 = torch.from_numpy(x48).to(ext.device)
            p24 = torch.stft(t24, 2048, 512, 2048, window=win, return_complex=True).abs().square()
            p48 = torch.stft(t48, 2048, 1024, 2048, window=win, return_complex=True).abs().square()
            out.append(ext.extract(p24, t24, p48))
        return out

    ref_feats = feat_dir(REPO / "exp_phys/runs/B_ref_chcv0008" / args.split)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        wd = REPO / "exp_phys/runs" / arm / args.split
        if not wd.exists():
            print(f"SKIP {arm}")
            continue
        # Time pure GPU extract
        w_pairs = []
        for it in panel:
            x, sr = sf.read(str(wd / f"{it['id']}.wav"), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            x = x * ((10.0 ** (-23.0 / 20.0)) / max(float(np.sqrt(np.mean(x * x) + 1e-12)), 1e-7))
            t24 = torch.from_numpy(soxr.resample(x, sr, SR_24).astype(np.float32) if sr != SR_24 else x).to(ext.device)
            t48 = torch.from_numpy(soxr.resample(x, sr, SR_48).astype(np.float32) if sr != SR_48 else x).to(ext.device)
            p24 = torch.stft(t24, 2048, 512, 2048, window=win, return_complex=True).abs().square()
            p48 = torch.stft(t48, 2048, 1024, 2048, window=win, return_complex=True).abs().square()
            w_pairs.append((p24, t24, p48))
        torch.cuda.synchronize(ext.device)
        t0 = time.monotonic()
        pf = [ext.extract(p24, t24, p48) for p24, t24, p48 in w_pairs]
        comps = [ext.compare(p, r) for p, r in zip(pf, ref_feats)]
        torch.cuda.synchronize(ext.device)
        dt_ms = (time.monotonic() - t0) * 1000.0
        for grp, flt in [("ALL", lambda i: True), ("M", lambda i: panel[i]["body"] == "male"), ("F", lambda i: panel[i]["body"] == "female")]:
            sub = [c for i, c in enumerate(comps) if flt(i)]
            sub_p = [pf[i] for i in range(len(panel)) if flt(i)]
            print(
                f"{arm:18s} {grp:3s} | loss_abs={np.mean([c['loss_abs'] for c in sub]):.4f} "
                f"sfm={np.mean([c['abs_sfm'] for c in sub]):.3f} fmt={np.mean([c['abs_formant'] for c in sub]):.3f} "
                f"cpp_hnr={np.mean([c['abs_cpp_hnr'] for c in sub]):.3f} tilt={np.mean([c['abs_tilt'] for c in sub]):.3f} "
                f"| CPP={np.mean([float(p['cpp']) for p in sub_p]):.2f} HNR={np.mean([float(p['hnr']) for p in sub_p]):.2f}dB "
                f"(16clips={dt_ms:.1f}ms)"
            )


if __name__ == "__main__":
    _self_test()
