#!/usr/bin/env python3
"""Fit the closed-form Ridge bridge W_ec2sv [192, 256] mapping pretrained ECAPA2
speaker embeddings (192D) into WavLM-Large-ECAPA-SV space (256D) across all 208
non-eval training speakers (LibriTTS-R 247 + non-eval TSP), with cross-validated
lambda selection on 16 held-out LibriTTS-R val speakers.

Strictly zero overlap with TSP eval speakers (dev6 + held6).
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly

TOOLS_VC_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_VC_DIR.parents[1]
if str(TOOLS_VC_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_VC_DIR))

from chcv_v7_runtime import SR as SR16, active_rms_normalize
from distill_browser_encoder import collect_audio_files
from wavlm_large_sv import WavLMLargeECAPASV


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-spk", type=int, default=12)
    ap.add_argument("--out", default=str(REPO_ROOT / "out/hill/voice-clone-chcv8/ecapa2_sv_bridge.pt"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    tr_items, va_items = collect_audio_files()
    rng = random.Random(20261224)

    def _cap(items: list[tuple[str, Path]], cap: int) -> list[tuple[str, Path]]:
        by_s: dict[str, list[Path]] = {}
        for s, p in items:
            by_s.setdefault(s, []).append(p)
        out: list[tuple[str, Path]] = []
        for s in sorted(by_s.keys()):
            ps = list(by_s[s])
            rng.shuffle(ps)
            for p in ps[:cap]:
                out.append((s, p))
        return out

    tr_sub = _cap(tr_items, args.max_per_spk)
    va_sub = _cap(va_items, 8)
    print(f"[Bridge] Using {len(tr_sub)} train + {len(va_sub)} val clips", flush=True)

    def _load_one(item: tuple[str, Path, bool]):
        spk, p, is_val = item
        try:
            w, sr = sf.read(str(p), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if len(w) < int(0.6 * sr):
                return None
            if len(w) > int(sr * 6):
                w = w[: int(sr * 6)]
            sr_i = int(sr)
            g = math.gcd(sr_i, 16000)
            x16 = resample_poly(w, 16000 // g, sr_i // g).astype(np.float32) if sr_i != 16000 else w
            x16 = np.asarray(active_rms_normalize(x16, SR16), dtype=np.float32)
            return (len(x16), x16, spk, is_val)
        except Exception:
            return None

    all_raw = [(s, p, False) for s, p in tr_sub] + [(s, p, True) for s, p in va_sub]
    with ThreadPoolExecutor(max_workers=12) as ex:
        prepped = [r for r in ex.map(_load_one, all_raw) if r is not None]
    prepped.sort(key=lambda r: r[0])
    print(f"[Bridge] Decoded {len(prepped)} clips in {time.time()-t0:.1f}s; running ECAPA2 + WavLM-Large...", flush=True)

    sv_model = WavLMLargeECAPASV.from_pretrained(device, local_files_only=True)
    ec2_path = hf_hub_download("Jenthe/ECAPA2", "ecapa2.pt", local_files_only=True)
    ec2 = torch.jit.load(ec2_path, map_location=device).eval()
    if device.type == "cuda":
        ec2.half()
        ec2.pre_processing.float()
    ec_dt = getattr(getattr(ec2, "conv_1", None), "0", None)

    tr_ec, tr_sv, va_ec, va_sv = [], [], [], []
    bs = 24
    with torch.no_grad():
        for s0 in range(0, len(prepped), bs):
            batch = prepped[s0 : s0 + bs]
            lens = [r[0] for r in batch]
            max_l = max(lens)
            t16 = torch.zeros((len(batch), max_l), device=device, dtype=torch.float32)
            for i, r in enumerate(batch):
                t16[i, : r[0]] = torch.from_numpy(r[1])
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sv_b = F.normalize(sv_model.forward_with_stats(t16, lengths=lens)[0].float(), dim=-1)
            for i, r in enumerate(batch):
                ti = torch.from_numpy(r[1]).to(device).unsqueeze(0)
                ec_in = ti.to(ec_dt.weight.dtype) if ec_dt is not None else ti
                ec_v = F.normalize(ec2(ec_in).float(), dim=-1)[0].cpu()
                sv_v = sv_b[i].cpu()
                if r[3]:
                    va_ec.append(ec_v)
                    va_sv.append(sv_v)
                else:
                    tr_ec.append(ec_v)
                    tr_sv.append(sv_v)

    Xtr = torch.stack(tr_ec).double()
    Ytr = torch.stack(tr_sv).double()
    Xva = torch.stack(va_ec).double()
    Yva = torch.stack(va_sv).double()

    best_lam, best_cos, best_W = 1.0, -1.0, None
    XtX = Xtr.T @ Xtr
    XtY = Xtr.T @ Ytr
    eye = torch.eye(192, dtype=torch.float64)
    for lam in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, 32.0):
        W = torch.linalg.solve(XtX + lam * eye, XtY)
        pred = F.normalize(Xva @ W, dim=-1)
        cos = float((pred * Yva).sum(dim=-1).mean().item())
        print(f"  lambda={lam:5.1f} -> val sv_cos={cos:.5f}", flush=True)
        if cos > best_cos:
            best_cos = cos
            best_lam = lam
            best_W = W.float()

    assert best_W is not None
    # Fit final W on train+val? Keep strictly train so val remains clean
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "W_ec2sv": best_W.T.contiguous(),  # [256, 192] matching Linear(192, 256) weight!
            "lambda": best_lam,
            "val_sv_cos": best_cos,
            "n_train": len(tr_ec),
            "n_val": len(va_ec),
        },
        str(out_p),
    )
    print(f"[Bridge] Saved {out_p} | best_lam={best_lam} | val_sv_cos={best_cos:.5f} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
