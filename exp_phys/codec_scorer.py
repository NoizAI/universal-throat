#!/usr/bin/env python3
"""48 kHz Pretrained Neural Codec Latent Distance + Multi-Band High-Freq MR-STFT scorer.

Uses `facebook/encodec_48khz` continuous pre-quantization encoder latents plus
native 48 kHz 8-16 kHz and 16-22 kHz MR-STFT (Spectral Convergence + Log-Mag L1).
Strictly an offline perceptual judge (zero neural networks in synthesis!).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SR_48 = 48000


class Codec48Scorer:
    def __init__(
        self,
        *,
        device: torch.device | str = "cuda:0",
        model_id: str = "facebook/encodec_48khz",
        batch_size: int = 16,
    ):
        from transformers import EncodecModel

        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.is_cuda = self.device.type == "cuda"
        self.batch_size = batch_size
        self.model = EncodecModel.from_pretrained(model_id)
        self.encoder = self.model.encoder.to(self.device).eval()
        self.audio_channels = int(getattr(self.model.config, "audio_channels", 2))
        # Determine exact encoder downsample ratio (320 for encodec_48khz -> 150 Hz latent rate)
        ratios = list(getattr(self.model.config, "upsampling_ratios", [8, 5, 4, 2]))
        hop = 1
        for r in ratios:
            hop *= int(r)
        self.hop_ratio = hop
        # Free decoder/quantizer weights immediately to save VRAM!
        del self.model
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        if self.is_cuda:
            torch.cuda.empty_cache()

        self.stft_cfgs = ((1024, 256, 1024), (2048, 512, 2048))
        self.wins = {n: torch.hann_window(n, device=self.device) for n, _, _ in self.stft_cfgs}
        self.hf_masks: dict[int, list[torch.Tensor]] = {}
        for n_fft, _, _ in self.stft_cfgs:
            freqs = torch.linspace(0.0, SR_48 / 2.0, n_fft // 2 + 1, device=self.device)
            self.hf_masks[n_fft] = [
                (freqs >= 8000.0) & (freqs < 16000.0),
                (freqs >= 16000.0) & (freqs <= 22000.0),
            ]

    @torch.no_grad()
    def extract_batch(self, wavs_48k: list[np.ndarray]) -> list[dict[str, Any]]:
        """Extract pre-quantization EnCodec-48kHz encoder latents & HF 48kHz MR-STFT mags."""
        latents: list[torch.Tensor] = []
        for s in range(0, len(wavs_48k), self.batch_size):
            chunk = wavs_48k[s : s + self.batch_size]
            lens = [w.shape[0] for w in chunk]
            max_l = max(lens)
            # Pad to multiple of hop_ratio so conv strides match cleanly
            pad_l = ((max_l + self.hop_ratio - 1) // self.hop_ratio) * self.hop_ratio
            buf = np.zeros((len(chunk), 1, pad_l), dtype=np.float32)
            for i, w in enumerate(chunk):
                buf[i, 0, : w.shape[0]] = w
            x = torch.from_numpy(buf).to(self.device, non_blocking=True)
            if self.audio_channels == 2:
                x = x.expand(-1, 2, -1).contiguous()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.is_cuda):
                z = self.encoder(x)  # (B, C, T_lat)
            z = z.float()
            for i, l in enumerate(lens):
                t_val = max(1, min(z.shape[2], l // self.hop_ratio))
                latents.append(z[i, :, :t_val].transpose(0, 1).contiguous())  # (T_lat, C)

        out: list[dict[str, Any]] = []
        for w, z in zip(wavs_48k, latents):
            wt = torch.from_numpy(w).to(self.device)
            hf_mags: dict[int, list[torch.Tensor]] = {}
            for n_fft, hop, wl in self.stft_cfgs:
                mag = torch.stft(wt, n_fft=n_fft, hop_length=hop, win_length=wl, window=self.wins[wl], return_complex=True).abs()
                hf_mags[n_fft] = [mag[m] for m in self.hf_masks[n_fft]]
            out.append({"z": z, "hf_mags": hf_mags})
        return out

    @torch.no_grad()
    def compare(self, pred: dict[str, Any], ref: dict[str, Any]) -> dict[str, float]:
        zp, zr = pred["z"], ref["z"]
        T = min(zp.shape[0], zr.shape[0])
        zp, zr = zp[:T], zr[:T]
        cos_d = 1.0 - F.cosine_similarity(zp, zr, dim=-1).mean()
        l1_d = (zp - zr).abs().mean()
        # High-band 48 kHz Multi-Res STFT (8-16 kHz & 16-22 kHz)
        hf_terms = []
        for n_fft, _, _ in self.stft_cfgs:
            for a, b in zip(pred["hf_mags"][n_fft], ref["hf_mags"][n_fft]):
                Th = min(a.shape[1], b.shape[1])
                a, b = a[:, :Th], b[:, :Th]
                sc = torch.linalg.norm(b - a) / (torch.linalg.norm(b) + 1e-6)
                lm = (torch.log(a.clamp_min(1e-5)) - torch.log(b.clamp_min(1e-5))).abs().mean()
                hf_terms.append(sc + 0.5 * lm)
        hf_mrd = torch.stack(hf_terms).mean()
        loss_c = cos_d + 0.25 * l1_d + 0.35 * hf_mrd
        vals = torch.stack([loss_c, cos_d, l1_d, hf_mrd]).cpu().tolist()
        return {
            "loss_codec48": float(vals[0]),
            "codec48_cos": float(vals[1]),
            "codec48_l1": float(vals[2]),
            "hf_mrd48": float(vals[3]),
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
    sc = Codec48Scorer(device=args.device, batch_size=8)
    print(f"Codec48Scorer loaded: channels={sc.audio_channels} hop={sc.hop_ratio} device={sc.device}", flush=True)

    def load_dir(wd: Path) -> list[np.ndarray]:
        ws = []
        for it in panel:
            x, sr = sf.read(str(wd / f"{it['id']}.wav"), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            x = np.nan_to_num(x, nan=0.0)
            rms = float(np.sqrt(np.mean(x * x) + 1e-12))
            if rms > 1e-7:
                x = x * ((10.0 ** (-23.0 / 20.0)) / rms)
            if sr != SR_48:
                x = soxr.resample(x, sr, SR_48).astype(np.float32)
            ws.append(np.clip(x, -1.0, 1.0))
        return ws

    ref_ws = load_dir(REPO / "exp_phys/runs/B_ref_chcv0008" / args.split)
    ref_fs = sc.extract_batch(ref_ws)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        wd = REPO / "exp_phys/runs" / arm / args.split
        if not wd.exists():
            print(f"SKIP {arm}")
            continue
        ws = load_dir(wd)
        torch.cuda.synchronize(sc.device)
        t0 = time.monotonic()
        pf = sc.extract_batch(ws)
        comps = [sc.compare(p, r) for p, r in zip(pf, ref_fs)]
        torch.cuda.synchronize(sc.device)
        dt_ms = (time.monotonic() - t0) * 1000.0
        for grp, flt in [("ALL", lambda i: True), ("M", lambda i: panel[i]["body"] == "male"), ("F", lambda i: panel[i]["body"] == "female")]:
            sub = [c for i, c in enumerate(comps) if flt(i)]
            print(
                f"{arm:18s} {grp:3s} | loss_codec48={np.mean([c['loss_codec48'] for c in sub]):.4f} "
                f"cos={np.mean([c['codec48_cos'] for c in sub]):.4f} l1={np.mean([c['codec48_l1'] for c in sub]):.4f} "
                f"hf_mrd48={np.mean([c['hf_mrd48'] for c in sub]):.4f} (16clips={dt_ms:.1f}ms)"
            )


if __name__ == "__main__":
    _self_test()
