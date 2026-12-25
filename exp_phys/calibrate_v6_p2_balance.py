#!/usr/bin/env python3
"""Targeted 10D un-muddying & LTAS balance calibration for chimera_v6_p2 on dev48.

Male (10D): restores natural B0 vocal-tract length (pharynx/oralScale in [0.98, 1.04]),
  removes giant chest shelf, speeds up zipper closure, restores brightness/skew2,
  cuts low-band aspiration/reverb/HF-visc mud, restores crisp 4-8 kHz presence.
Female (10D): removes propHpHz=178 Hz fundamental cut, restores H1 via openSkew,
  trims 500-800 Hz peaking bump & propWet, balances sibilants/directivity.
Fixed ON: glottisV6=1.0, v6DualArea=1.0, v6RadAlign=1.0, v6JetContinuous=0.0.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO, acoustic_stats
from fast_gpu_scorer import FastGPUScorer
from gan_discriminator import GANDiscScorer
from perceptual_scorer import PerceptualScorer

LTAS_BANDS = [
    ("0_350", 0.0, 350.0),
    ("350_650", 350.0, 650.0),
    ("650_1100", 650.0, 1100.0),
    ("4k_8k", 4000.0, 8000.0),
]


def band_db(wav_path: Path) -> dict[str, float]:
    x, sr = sf.read(str(wav_path), dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < 256:
        return {n: -120.0 for n, _, _ in LTAS_BANDS}
    n_fft, hop = 4096, 1024
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    psd = np.zeros_like(freqs)
    nf = 0
    for s in range(0, max(1, len(x) - n_fft + 1), hop):
        seg = x[s : s + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        sp = np.fft.rfft(seg * win)
        psd += sp.real * sp.real + sp.imag * sp.imag
        nf += 1
    psd /= max(1, nf)
    tot = float(np.sum(psd))
    if tot <= 1e-15:
        return {n: -120.0 for n, _, _ in LTAS_BANDS}
    psd /= tot
    return {
        n: float(10.0 * np.log10(max(float(np.sum(psd[(freqs >= f0) & (freqs < f1)])), 1e-12)))
        for n, f0, f1 in LTAS_BANDS
    }


def apply_fixed_overrides(cfg: dict[str, Any], body: str) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    p = out[f"profile_{body}"]
    v2 = out[f"v2_{body}"]
    v2["glottisV6"] = 1.0
    v2["v6DualArea"] = 1.0
    v2["v6RadAlign"] = 1.0
    v2["v6JetContinuous"] = 0.0
    if body == "male":
        v2["propHpHz"] = 75.0
        v2["propMidDb"] = 0.0
        v2["hfAirHz"] = 16500.0
        p["thermalLossScale"] = 1.15
        v2["thermalLoScale"] = 1.0
        p["tbXOffset"] = 0.0
        p["jawOffset"] = 0.0
        p["pharynxAreaScale"] = 1.0
    return out


def build_space(body: str) -> list[tuple[str, str, float, float]]:
    if body == "male":
        return [
            ("prof", "pharynxScale", 0.98, 1.04),
            ("prof", "oralScale", 0.98, 1.04),
            ("prof", "chestTilt", 0.00, 0.38),
            ("prof", "zipperWedgeMs", 0.18, 0.36),
            ("prof", "skew2", 0.70, 0.92),
            ("prof", "brightness", 0.40, 0.65),
            ("prof", "openAspLow", 0.04, 0.25),
            ("v2", "viscHiScale", 0.00, 0.25),
            ("v2", "propWet", 0.04, 0.14),
            ("prof", "directivityDb", 1.0, 4.5),
        ]
    return [
        ("v2", "propHpHz", 55.0, 115.0),
        ("prof", "chestTilt", 0.15, 0.65),
        ("prof", "chestFreqHz", 160.0, 280.0),
        ("prof", "openSkew", 0.75, 1.35),
        ("v2", "propMidHz", 550.0, 1300.0),
        ("v2", "propMidDb", -2.0, 1.2),
        ("v2", "propWet", 0.05, 0.16),
        ("prof", "zipperWedgeMs", 0.22, 0.42),
        ("prof", "teethNoiseScale", 0.75, 1.65),
        ("prof", "directivityDb", 0.5, 4.2),
    ]


def vec_to_cfg(
    x: np.ndarray,
    space: list[tuple[str, str, float, float]],
    base_cfg: dict[str, Any],
    body: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    for val, (grp, key, lo, hi) in zip(x, space):
        v = float(np.clip(val, lo, hi))
        if grp == "v2":
            cfg[f"v2_{body}"][key] = round(v, 5)
        else:
            cfg[f"profile_{body}"][key] = round(v, 5)
    return cfg


def cfg_to_vec(
    ov: dict[str, float],
    space: list[tuple[str, str, float, float]],
    base_cfg: dict[str, Any],
    body: str,
) -> np.ndarray:
    xs = []
    for grp, key, lo, hi in space:
        if key in ov:
            v = ov[key]
        else:
            src = base_cfg[f"v2_{body}"] if grp == "v2" else base_cfg[f"profile_{body}"]
            v = float(src.get(key, 0.5 * (lo + hi)))
        xs.append(float(np.clip(v, lo, hi)))
    return np.array(xs, dtype=np.float64)


def to_unit(x: np.ndarray, space: list[tuple[str, str, float, float]]) -> np.ndarray:
    lo = np.array([s[2] for s in space], dtype=np.float64)
    hi = np.array([s[3] for s in space], dtype=np.float64)
    return np.clip((x - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0)


def from_unit(u: np.ndarray, space: list[tuple[str, str, float, float]]) -> np.ndarray:
    lo = np.array([s[2] for s in space], dtype=np.float64)
    hi = np.array([s[3] for s in space], dtype=np.float64)
    return lo + np.clip(u, 0.0, 1.0) * (hi - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True, choices=["male", "female"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p2"))
    ap.add_argument("--base-config", type=Path, default=REPO / "exp_phys/configs/route_a_v6_p1.json")
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel_v2.json")
    ap.add_argument("--ref-dir", type=Path, default=REPO / "exp_phys/runs/dev48_B_ref_chcv0008/dev48")
    ap.add_argument("--gan-ckpt", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"))
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--evals", type=int, default=64)
    ap.add_argument("--seed", type=int, default=701)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads(args.base_config.read_text())
    base_cfg = apply_fixed_overrides(raw_cfg, args.body)
    panel_all = json.loads(args.panel.read_text())["dev48"]
    items = [it for it in panel_all if it["body"] == args.body]
    item_ids = [it["id"] for it in items]
    ref_texts = [it["text"] for it in items]
    ref_bands = [band_db(args.ref_dir / f"{iid}.wav") for iid in item_ids]
    space = build_space(args.body)

    wer_cap = 0.062 if args.body == "male" else 0.056
    uv2_floor = 3.05 if args.body == "male" else 2.98

    daemon = ChimeraDaemon(args.bin, jobs=args.jobs)
    plan_segs = daemon.get_cached_plan_info(items)
    fast_sc = FastGPUScorer(device=args.device, need_whisper=True, whisper_device="cuda", batch_size=32)
    perc = PerceptualScorer(
        items=items,
        ref_dir=args.ref_dir,
        device=args.device,
        need_whisper=False,
        hf48_weight=0.15,
        abs_weight=0.25,
        codec48_weight=0.35,
        phone_weight=0.30,
        ctc_weight=0.20,
        plan_segments=plan_segs,
    )
    disc_v4 = GANDiscScorer(args.gan_ckpt, device=args.device, shared_wavlm=perc.wavlm)

    if args.body == "male":
        seeds_ov = [
            {"pharynxScale": 1.00, "oralScale": 1.00, "chestTilt": 0.15, "zipperWedgeMs": 0.24, "skew2": 0.80, "brightness": 0.52, "openAspLow": 0.10, "viscHiScale": 0.05, "propWet": 0.08, "directivityDb": 2.5},
            {"pharynxScale": 1.02, "oralScale": 1.02, "chestTilt": 0.25, "zipperWedgeMs": 0.28, "skew2": 0.78, "brightness": 0.48, "openAspLow": 0.14, "viscHiScale": 0.10, "propWet": 0.10, "directivityDb": 3.2},
            {"pharynxScale": 0.99, "oralScale": 1.00, "chestTilt": 0.10, "zipperWedgeMs": 0.22, "skew2": 0.84, "brightness": 0.56, "openAspLow": 0.08, "viscHiScale": 0.00, "propWet": 0.06, "directivityDb": 2.0},
            {"pharynxScale": 1.03, "oralScale": 1.01, "chestTilt": 0.30, "zipperWedgeMs": 0.32, "skew2": 0.74, "brightness": 0.45, "openAspLow": 0.18, "viscHiScale": 0.15, "propWet": 0.12, "directivityDb": 3.8},
            {"pharynxScale": 1.01, "oralScale": 1.02, "chestTilt": 0.20, "zipperWedgeMs": 0.26, "skew2": 0.82, "brightness": 0.54, "openAspLow": 0.12, "viscHiScale": 0.08, "propWet": 0.09, "directivityDb": 2.8},
        ]
    else:
        seeds_ov = [
            {"propHpHz": 85.0, "chestTilt": 0.45, "chestFreqHz": 220.0, "openSkew": 1.05, "propMidHz": 800.0, "propMidDb": -0.5, "propWet": 0.10, "zipperWedgeMs": 0.30, "teethNoiseScale": 1.00, "directivityDb": 2.2},
            {"propHpHz": 70.0, "chestTilt": 0.55, "chestFreqHz": 240.0, "openSkew": 0.92, "propMidHz": 700.0, "propMidDb": -1.2, "propWet": 0.08, "zipperWedgeMs": 0.28, "teethNoiseScale": 1.15, "directivityDb": 2.8},
            {"propHpHz": 95.0, "chestTilt": 0.38, "chestFreqHz": 200.0, "openSkew": 1.18, "propMidHz": 950.0, "propMidDb": 0.0, "propWet": 0.12, "zipperWedgeMs": 0.34, "teethNoiseScale": 0.90, "directivityDb": 1.8},
            {"propHpHz": 75.0, "chestTilt": 0.60, "chestFreqHz": 260.0, "openSkew": 0.85, "propMidHz": 750.0, "propMidDb": -0.8, "propWet": 0.09, "zipperWedgeMs": 0.26, "teethNoiseScale": 1.25, "directivityDb": 3.2},
            {"propHpHz": 100.0, "chestTilt": 0.30, "chestFreqHz": 210.0, "openSkew": 1.25, "propMidHz": 1050.0, "propMidDb": 0.4, "propWet": 0.14, "zipperWedgeMs": 0.36, "teethNoiseScale": 0.95, "directivityDb": 2.4},
        ]
    init_u = [to_unit(cfg_to_vec(ov, space, base_cfg, args.body), space) for ov in seeds_ov]

    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    hist_f = args.out_dir / "history.jsonl"

    def evaluate(u: np.ndarray, idx: int, tag: str) -> dict[str, Any]:
        nonlocal best
        x = from_unit(u, space)
        cfg = vec_to_cfg(x, space, base_cfg, args.body)
        with tempfile.TemporaryDirectory(prefix=f"v6p2_{args.body}_", dir="/dev/shm") as td:
            wd = Path(td)
            rt = daemon.render_batch(
                items,
                wd,
                disable_cavity=True,
                profile_male=cfg["profile_male"],
                profile_female=cfg["profile_female"],
                v2_male=cfg["v2_male"],
                v2_female=cfg["v2_female"],
            )
            paths = [wd / f"{iid}.wav" for iid in item_ids]
            uv2_map = fast_sc.score_utmos_dir(wd, items)
            uv2 = float(np.mean([uv2_map[iid] for iid in item_ids]))
            p_rows = perc.score_items_paths(paths, item_ids, ref_texts, with_whisper=False)
            g_rows = disc_v4.score_paths(paths, full_coverage=True)
            errs = words = 0
            sfms, d0, d1, d2, d3 = [], [], [], [], []
            for i, it in enumerate(items):
                wp = wd / f"{it['id']}.wav"
                wr = fast_sc.score_whisper(wp, it["text"])
                errs += int(wr["errs"])
                words += int(wr["n_words"])
                sfms.append(float(acoustic_stats(wp)["sfm_0k5_4k"]))
                bd = band_db(wp)
                d0.append(bd["0_350"] - ref_bands[i]["0_350"])
                d1.append(bd["350_650"] - ref_bands[i]["350_650"])
                d2.append(bd["650_1100"] - ref_bands[i]["650_1100"])
                d3.append(bd["4k_8k"] - ref_bands[i]["4k_8k"])
        wer = errs / max(1, words)
        sfm = float(np.mean(sfms))
        m0, m1, m2, m3 = float(np.mean(d0)), float(np.mean(d1)), float(np.mean(d2)), float(np.mean(d3))
        loss_perc = float(np.mean([r["loss_perc"] for r in p_rows]))
        loss_abs = float(np.mean([r["loss_abs"] for r in p_rows]))
        loss_c48 = float(np.mean([r["loss_codec48"] for r in p_rows]))
        hf_mrd48 = float(np.mean([r["hf_mrd48"] for r in p_rows]))
        loss_phone = float(np.mean([r["loss_phone"] for r in p_rows]))
        loss_ctc = float(np.mean([r["loss_ctc"] for r in p_rows]))
        z_gan = float(np.mean([r["z_gan"] for r in g_rows]))
        z_ssl = float(np.mean([r["z_ssl"] for r in g_rows]))

        ltas_err = (abs(m0) + abs(m1) + abs(m2) + 0.7 * abs(m3)) / 4.0
        wer_pen = 18.0 * max(0.0, wer - wer_cap) + 60.0 * max(0.0, wer - (wer_cap + 0.015))
        uv2_pen = 0.80 * max(0.0, uv2_floor - uv2)
        obj = (
            loss_perc
            - 0.25 * z_gan
            - 0.18 * uv2
            + 0.20 * loss_ctc
            + 0.15 * hf_mrd48
            + 0.14 * ltas_err
            + wer_pen
            + uv2_pen
        )
        rec = {
            "idx": idx,
            "tag": tag,
            "body": args.body,
            "obj": round(obj, 5),
            "uv2": round(uv2, 4),
            "wer": round(wer, 5),
            "wer_errs": errs,
            "wer_words": words,
            "sfm": round(sfm, 4),
            "d0_350_db": round(m0, 3),
            "d350_650_db": round(m1, 3),
            "d650_1100_db": round(m2, 3),
            "d4k_8k_db": round(m3, 3),
            "ltas_err": round(ltas_err, 4),
            "loss_perc": round(loss_perc, 4),
            "loss_abs": round(loss_abs, 4),
            "loss_codec48": round(loss_c48, 4),
            "hf_mrd48": round(hf_mrd48, 4),
            "loss_phone": round(loss_phone, 4),
            "loss_ctc": round(loss_ctc, 4),
            "z_gan": round(z_gan, 4),
            "z_ssl": round(z_ssl, 4),
            "render_s": round(rt, 2),
            "params": {key: round(float(v), 5) for v, (_, key, _, _) in zip(x, space)},
            "u": [round(float(v), 5) for v in u],
            f"profile_{args.body}": cfg[f"profile_{args.body}"],
            f"v2_{args.body}": cfg[f"v2_{args.body}"],
        }
        history.append(rec)
        with hist_f.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        is_best = best is None or obj < best["obj"]
        if is_best:
            best = rec
            (args.out_dir / "best.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(
            f"[{args.body} {idx+1:02d}/{args.evals} {tag:8s}] obj={obj:.4f}{'*' if is_best else ' '} "
            f"UV2={uv2:.3f} WER={100*wer:.2f}%({errs}/{words}) sfm={sfm:.4f} "
            f"d0={m0:+.2f} d350={m1:+.2f} d650={m2:+.2f} d4k={m3:+.2f} "
            f"z_gan={z_gan:+.3f} hf={hf_mrd48:.2f} ctc={loss_ctc:.3f} ({rt:.1f}s)",
            flush=True,
        )
        return rec

    try:
        idx = 0
        for u in init_u:
            if idx >= args.evals:
                break
            evaluate(u, idx, "seed")
            idx += 1
        n_rand = min(11, max(0, args.evals - idx))
        for _ in range(n_rand):
            base_u = init_u[int(rng.integers(0, len(init_u)))]
            u = np.clip(base_u + rng.normal(0.0, 0.24, size=len(space)), 0.0, 1.0)
            evaluate(u, idx, "explore")
            idx += 1
        rnd = 1
        while idx < args.evals:
            elites = sorted(history, key=lambda r: r["obj"])[:6]
            sigma = max(0.05, 0.16 * (0.78 ** (rnd - 1)))
            for _ in range(min(8, args.evals - idx)):
                p1 = np.array(elites[int(rng.integers(0, len(elites)))]["u"], dtype=np.float64)
                p2 = np.array(elites[int(rng.integers(0, len(elites)))]["u"], dtype=np.float64)
                mask = rng.random(len(space)) < 0.5
                child = np.where(mask, p1, p2) + rng.normal(0.0, sigma, size=len(space))
                evaluate(np.clip(child, 0.0, 1.0), idx, f"evo_r{rnd}")
                idx += 1
            rnd += 1
    finally:
        daemon.close()

    assert best is not None
    print(
        f"DONE {args.body}: obj={best['obj']:.4f} UV2={best['uv2']:.3f} WER={100*best['wer']:.2f}% "
        f"sfm={best['sfm']:.4f} d0={best['d0_350_db']:+.2f} d350={best['d350_650_db']:+.2f} "
        f"d650={best['d650_1100_db']:+.2f} d4k={best['d4k_8k_db']:+.2f} z_gan={best['z_gan']:+.3f} "
        f"hf={best['hf_mrd48']:.2f} params={best['params']} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
