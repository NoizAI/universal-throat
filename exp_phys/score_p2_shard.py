#!/usr/bin/env python3
"""Single-GPU worker to score real-FDTD P2MotorNet rollout WAVs quickly.

Uses real-human-grounded judges (ZERO CHCV0008 ceiling, ZERO disc_v4 leakage!):
  - disc_v5.pt (MPD24 + cMRD24 + cMRD48 + WavLM-SSL)
  - FastGPUScorer (UTMOSv2 + Whisper WER)
  - Real VCTK-48k 4-band gender LTAS distance
  - Active-frame spectral flatness (SFM 0.5-4 kHz)
  - Optional continuous wav2vec2 CTC entropy/blank penalty (if enabled)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import acoustic_stats
from fast_gpu_scorer import FastGPUScorer
from gan_discriminator import _extract_ssl_feat_from_24k, _load_frozen_wavlm7
from polish_v6_p3_degrain import LTAS_BANDS, band_db
from train_disc_v5 import DiscV5, _crop48, _downsample_48_to_24, load_48k_norm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="JSON list of {key, wav, text, body}")
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--ltas-json", type=Path, required=True)
    ap.add_argument("--disc-v5", type=Path, default=Path("/workspace/ut-phys/runs/track5_gan_v5/disc_v5.pt"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    t0 = time.monotonic()
    dev = torch.device(args.device)
    rows = json.loads(args.manifest.read_text())
    target_ltas = json.loads(args.ltas_json.read_text())
    if not rows:
        args.out_jsonl.write_text("")
        return

    ckpt5 = torch.load(str(args.disc_v5), map_location=dev, weights_only=False)
    disc_v5 = DiscV5().to(dev).eval()
    disc_v5.load_state_dict(ckpt5["state_dict"])
    cal5 = ckpt5["cal_stats"]
    wavlm7 = _load_frozen_wavlm7(dev)
    fast_sc = FastGPUScorer(device=args.device, need_whisper=True, whisper_device="cuda", batch_size=args.batch_size)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    bs = args.batch_size
    n = len(rows)
    with args.out_jsonl.open("w") as out_f:
        for s in range(0, n, bs):
            chunk = rows[s : s + bs]
            paths = [Path(r["wav"]) for r in chunk]
            # 1) disc_v5 batched on GPU
            rng = random.Random(77)
            w48_np = np.stack([_crop48(load_48k_norm(p), False, rng) for p in paths])
            with torch.no_grad():
                w48 = torch.from_numpy(w48_np).to(dev)
                w24 = _downsample_48_to_24(w48)
                ssl_f = _extract_ssl_feat_from_24k(wavlm7, w24)
                mpd, m24, m48, ssl = disc_v5.forward_heads(w48, w24, ssl_f)
                hs = {
                    "mpd": mpd.cpu().numpy(),
                    "mrd24": m24.cpu().numpy(),
                    "mrd48": m48.cpu().numpy(),
                    "ssl": ssl.cpu().numpy(),
                }
            # 2) UTMOSv2 batched on GPU
            uv2_vals = fast_sc.score_utmos_paths(paths)
            uv2_map = {r["key"]: v for r, v in zip(chunk, uv2_vals)}
            # 3) Whisper WER + LTAS + SFM
            for i, r in enumerate(chunk):
                wp = paths[i]
                wr = fast_sc.score_whisper(wp, r["text"])
                ac = acoustic_stats(wp)
                bd = band_db(wp)
                tgt = target_ltas[r["body"]]
                d0 = bd["0_350"] - tgt["0_350"]
                d1 = bd["350_650"] - tgt["350_650"]
                d2 = bd["650_1100"] - tgt["650_1100"]
                d3 = bd["4k_8k"] - tgt["4k_8k"]
                ltas_err = (abs(d0) + abs(d1) + abs(d2) + 0.7 * abs(d3)) / 4.0
                zs = [(float(hs[k][i]) - cal5[k]["mean"]) / cal5[k]["std"] for k in ("mpd", "mrd24", "mrd48", "ssl")]
                rec = {
                    "key": r["key"],
                    "z_v5": round(float(np.mean(zs)), 5),
                    "v5_mpd": round(float(hs["mpd"][i]), 5),
                    "v5_mrd24": round(float(hs["mrd24"][i]), 5),
                    "v5_mrd48": round(float(hs["mrd48"][i]), 5),
                    "v5_ssl": round(float(hs["ssl"][i]), 5),
                    "uv2": round(float(uv2_map[r["key"]]), 5),
                    "wer": round(float(wr["wer"]), 5),
                    "wer_errs": int(wr["errs"]),
                    "wer_words": int(wr["n_words"]),
                    "sfm": round(float(ac["sfm_0k5_4k"]), 5),
                    "ltas_err": round(float(ltas_err), 5),
                    "d0": round(float(d0), 4),
                    "d1": round(float(d1), 4),
                    "d2": round(float(d2), 4),
                    "d3": round(float(d3), 4),
                }
                out_f.write(json.dumps(rec) + "\n")
    print(f"[SCORE SHARD] {n} clips in {time.monotonic()-t0:.1f}s -> {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
