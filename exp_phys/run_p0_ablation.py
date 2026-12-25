#!/usr/bin/env python3
"""P0-A causal ablations for Rust v3 pure-physics fixes (`chimera_v3`).

Tests `volAreaFix`, `lipRadFix`, `srcDriftFix`, `thermalLoScale=1.2`, and `route_a_iter2_perc` combo
on `dev16` (100% pure physics `disable_cavity=true`). Also measures:
  - PerceptualScorer (`loss_perc`, `w_lo`, `w_mid`, `ltas_l1`, `p2v_pred`, `WER`)
  - Real-human GAN `disc_v2.pt` (`gan_avg`, `mpd_logit`, `mrd_logit`)
  - Male/Female 0-80 Hz and 80-150 Hz LTAS dB
  - Exact 35-45 Hz peak amplitude (dB) on `d_f01_conv.wav` around `t=2.069s` (4096-pt Hann @ 48 kHz)!
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO
from gan_discriminator import GANDiscScorer
from perceptual_scorer import LTAS_EDGES, PerceptualScorer, _load_norm_mono

BAND_LABELS = [f"{a}-{b}" for a, b in zip(LTAS_EDGES[:-1], LTAS_EDGES[1:])]


def _peak_35_45_db(wav_path: Path, t_center: float = 2.069, n_fft: int = 4096) -> tuple[float, float]:
    x, sr = sf.read(str(wav_path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    c = int(round(t_center * sr))
    s = max(0, min(len(x) - n_fft, c - n_fft // 2))
    seg = x[s : s + n_fft].astype(np.float64)
    if seg.size < n_fft:
        return -120.0, 0.0
    win = np.hanning(n_fft)
    spec = np.abs(np.fft.rfft(seg * win)) / (win.sum() * 0.5 + 1e-12)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = (freqs >= 25.0) & (freqs <= 60.0)
    idx = np.argmax(spec[mask])
    f_pk = float(freqs[mask][idx])
    db_pk = float(20.0 * np.log10(max(1e-12, spec[mask][idx])))
    return round(db_pk, 2), round(f_pk, 1)


def _ltas_13(scorer: PerceptualScorer, wav_path: Path) -> dict[str, float]:
    w24, _ = _load_norm_mono(wav_path)
    vals = scorer._extract_spec_single(w24)["ltas"].cpu().numpy()
    return {lbl: float(v) for lbl, v in zip(BAND_LABELS, vals)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v3"))
    ap.add_argument("--gan-ckpt", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v2.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/p0_ablation"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    ref_dir = REPO / "exp_phys/runs/B_ref_chcv0008/dev16"
    iter2_cfg = json.loads((REPO / "exp_phys/configs/route_a_iter2_perc.json").read_text())

    arms: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = [
        ("B0_v3bin", {}, {}, {}, {}),
        ("fix_vol", {}, {"volAreaFix": 1.0}, {}, {"volAreaFix": 1.0}),
        ("fix_lip", {}, {"lipRadFix": 1.0}, {}, {"lipRadFix": 1.0}),
        ("fix_drift", {}, {"srcDriftFix": 1.0}, {}, {"srcDriftFix": 1.0}),
        ("fix_all3", {}, {"volAreaFix": 1.0, "lipRadFix": 1.0, "srcDriftFix": 1.0}, {}, {"volAreaFix": 1.0, "lipRadFix": 1.0, "srcDriftFix": 1.0}),
        ("fix_all3_therm12", {}, {"volAreaFix": 1.0, "lipRadFix": 1.0, "srcDriftFix": 1.0, "thermalLoScale": 1.2, "thermalLoHz": 700.0}, {}, {"volAreaFix": 1.0, "lipRadFix": 1.0, "srcDriftFix": 1.0, "thermalLoScale": 1.2, "thermalLoHz": 700.0}),
        (
            "iter2_perc_plus_v3",
            dict(iter2_cfg["profile_male"]),
            {**dict(iter2_cfg["v2_male"]), "volAreaFix": 1.0, "lipRadFix": 1.0, "srcDriftFix": 1.0, "thermalLoScale": 1.2, "thermalLoHz": 700.0},
            dict(iter2_cfg["profile_female"]),
            {**dict(iter2_cfg["v2_female"]), "volAreaFix": 1.0, "lipRadFix": 1.0, "srcDriftFix": 1.0, "thermalLoScale": 1.2, "thermalLoHz": 700.0},
        ),
    ]

    scorer = PerceptualScorer(items=panel, ref_dir=ref_dir, device=args.device, need_whisper=True)
    gan = GANDiscScorer(args.gan_ckpt, device=args.device)
    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
    results = []

    print(f"{'ARM':20s} | {'LOSS':>6s} {'GAN':>6s} {'M_MPD':>6s} {'F_MPD':>6s} {'WER':>6s} | {'F_0-80':>6s} {'F_80-150':>8s} {'M_0-80':>6s} | {'f01_37Hz':>13s} | {'r_s':>5s}")
    print("-" * 118)
    try:
        daemon.ensure_plans(panel)
        for name, pm, v2m, pf, v2f in arms:
            arm_dir = args.out_dir / name
            arm_dir.mkdir(parents=True, exist_ok=True)
            jobs = []
            for it in panel:
                prof = pm if it["body"] == "male" else pf
                v2 = v2m if it["body"] == "male" else v2f
                j: dict[str, Any] = {"plan_id": it["id"], "stem": it["id"]}
                if prof:
                    j["profile"] = prof
                if v2:
                    j["v2"] = v2
                jobs.append(j)
            t0 = time.monotonic()
            daemon._call({"cmd": "render", "out_dir": str(arm_dir), "disable_cavity": True, "no_cavity_spans": False, "jobs": jobs})
            dt_r = time.monotonic() - t0

            paths = [arm_dir / f"{it['id']}.wav" for it in panel]
            for p in paths:
                x, _ = sf.read(str(p), dtype="float32")
                assert x.size > 0 and np.all(np.isfinite(x)), f"Bad wav {p}"
            p_recs = scorer.score_items_paths(paths, [it["id"] for it in panel], [it["text"] for it in panel], with_whisper=True)
            g_recs = gan.score_paths(paths)
            ltas_recs = [_ltas_13(scorer, p) for p in paths]
            pk_db, pk_hz = _peak_35_45_db(arm_dir / "d_f01_conv.wav", 2.069)

            def grp(flt):
                idxs = [i for i in range(len(panel)) if flt(i)]
                errs = sum(p_recs[i]["whisper"]["errs"] for i in idxs)
                words = sum(p_recs[i]["whisper"]["n_words"] for i in idxs)
                return {
                    "loss_perc": round(float(np.mean([p_recs[i]["loss_perc"] for i in idxs])), 5),
                    "wavlm_lo": round(float(np.mean([p_recs[i]["wavlm_lo"] for i in idxs])), 5),
                    "wavlm_mid": round(float(np.mean([p_recs[i]["wavlm_mid"] for i in idxs])), 5),
                    "ltas_l1": round(float(np.mean([p_recs[i]["ltas_l1"] for i in idxs])), 2),
                    "p2v_pred": round(float(np.mean([p_recs[i]["p2v_pred"] for i in idxs])), 2),
                    "gan_avg": round(float(np.mean([g_recs[i]["gan_avg"] for i in idxs])), 4),
                    "mpd_logit": round(float(np.mean([g_recs[i]["mpd_logit"] for i in idxs])), 4),
                    "mrd_logit": round(float(np.mean([g_recs[i]["mrd_logit"] for i in idxs])), 4),
                    "wer": round(errs / max(1, words), 5),
                    "b_0_80": round(float(np.mean([ltas_recs[i]["0-80"] for i in idxs])), 2),
                    "b_80_150": round(float(np.mean([ltas_recs[i]["80-150"] for i in idxs])), 2),
                }

            rec = {
                "arm": name,
                "render_s": round(dt_r, 2),
                "f01_2069ms_peak_db": pk_db,
                "f01_2069ms_peak_hz": pk_hz,
                "all": grp(lambda i: True),
                "male": grp(lambda i: panel[i]["body"] == "male"),
                "female": grp(lambda i: panel[i]["body"] == "female"),
            }
            results.append(rec)
            a, m, f = rec["all"], rec["male"], rec["female"]
            print(
                f"{name:20s} | {a['loss_perc']:6.4f} {a['gan_avg']:+6.3f} {m['mpd_logit']:+6.3f} {f['mpd_logit']:+6.3f} {a['wer']*100:5.2f}% | "
                f"{f['b_0_80']:6.2f} {f['b_80_150']:8.2f} {m['b_0_80']:6.2f} | {pk_db:6.1f}dB@{pk_hz:4.1f} | {dt_r:5.2f}",
                flush=True,
            )
    finally:
        daemon.close()
        scorer.close()

    out_path = args.out_dir / "results.json"
    out_path.write_text(json.dumps({"bin": str(args.bin), "arms": results}, indent=2) + "\n")
    print(f"[P0-A] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
