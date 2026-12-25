#!/usr/bin/env python3
"""Targeted 6D De-Grain & Smoothness Polish for chimera_v6_p3 on dev48.

Eliminates sustained-vowel grain/buzz identified by AB+BA blind test while keeping
natural vocal-tract lengths (pharynxScale, oralScale) LOCKED and crisp consonants.
Optimizes against native-48kHz disc_v5.pt + PerceptualScorer + CTC + real VCTK-48k
4-band LTAS + UTMOSv2 + hard WER cap. Leaves disc_v4.pt strictly OUTSIDE the
optimization loop (scored ONLY once post-hoc on the final best candidate).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import copy
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO, acoustic_stats
from fast_gpu_scorer import FastGPUScorer
from gan_discriminator import GANDiscScorer, _extract_ssl_feat_from_24k, _load_frozen_wavlm7
from perceptual_scorer import PerceptualScorer
from train_disc_v5 import DiscV5, _crop48, _downsample_48_to_24, load_48k_norm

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


def compute_vctk_target_ltas(manifest_path: Path, body: str, max_clips: int = 120) -> dict[str, float]:
    rows = json.loads(manifest_path.read_text())
    sub = [
        Path(r["real_flac"])
        for r in rows
        if r.get("split") == "train" and str(r.get("gender", "")).lower() == body
    ][:max_clips]
    bds = [band_db(p) for p in sub if p.is_file()]
    assert bds, f"No VCTK-48k train files found for {body} in {manifest_path}"
    return {n: float(np.mean([b[n] for b in bds])) for n, _, _ in LTAS_BANDS}


def build_space(body: str) -> list[tuple[str, str, float, float]]:
    if body == "male":
        return [
            ("prof", "sheenScale", 0.30, 1.50),
            ("prof", "voicedNoiseScale", 0.60, 1.60),
            ("v2", "viscHiScale", 0.15, 0.55),
            ("prof", "zipperWedgeMs", 0.28, 0.44),
            ("v2", "propWet", 0.06, 0.16),
            ("prof", "chestTilt", 0.20, 0.55),
        ]
    return [
        ("prof", "sheenScale", 0.15, 0.90),
        ("prof", "voicedNoiseScale", 0.60, 1.40),
        ("v2", "viscHiScale", 0.15, 0.55),
        ("prof", "zipperWedgeMs", 0.28, 0.46),
        ("v2", "propWet", 0.06, 0.18),
        ("prof", "openSkew", 0.90, 1.55),
    ]


def vec_to_cfg(
    x: np.ndarray,
    space: list[tuple[str, str, float, float]],
    base_cfg: dict[str, Any],
    body: str,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    for val, (grp, key, lo, hi) in zip(x, space):
        v = round(float(np.clip(val, lo, hi)), 5)
        if grp == "v2":
            cfg[f"v2_{body}"][key] = v
        else:
            cfg[f"profile_{body}"][key] = v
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


@torch.no_grad()
def score_disc_v5(
    model: DiscV5,
    wavlm7: torch.nn.Module,
    cal: dict[str, dict[str, float]],
    paths: list[Path],
    dev: torch.device,
) -> dict[str, float]:
    rng = random.Random(77)
    acc: dict[str, list[float]] = {"mpd": [], "mrd24": [], "mrd48": [], "ssl": [], "z_v5": []}
    for s in range(0, len(paths), 24):
        batch = [_crop48(load_48k_norm(p), False, rng) for p in paths[s : s + 24]]
        w48 = torch.from_numpy(np.stack(batch)).to(dev)
        w24 = _downsample_48_to_24(w48)
        ssl_f = _extract_ssl_feat_from_24k(wavlm7, w24)
        mpd, m24, m48, ssl = model.forward_heads(w48, w24, ssl_f)
        hs = {
            "mpd": mpd.cpu().numpy(),
            "mrd24": m24.cpu().numpy(),
            "mrd48": m48.cpu().numpy(),
            "ssl": ssl.cpu().numpy(),
        }
        zs = []
        for k in ("mpd", "mrd24", "mrd48", "ssl"):
            acc[k].extend(hs[k].tolist())
            zs.append((hs[k] - cal[k]["mean"]) / cal[k]["std"])
        acc["z_v5"].extend(np.mean(np.stack(zs, axis=0), axis=0).tolist())
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", required=True, choices=["male", "female"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v6_p3"))
    ap.add_argument("--base-config", type=Path, required=True)
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel_v2.json")
    ap.add_argument("--ref-dir", type=Path, default=REPO / "exp_phys/runs/dev48_B_ref_chcv0008/dev48")
    ap.add_argument("--vctk-manifest", type=Path, default=Path("/workspace/ut-phys/vctk48/manifest.json"))
    ap.add_argument("--disc-v5", type=Path, default=Path("/workspace/ut-phys/runs/track5_gan_v5/disc_v5.pt"))
    ap.add_argument("--disc-v4-audit", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--evals", type=int, default=36)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed + (0 if args.body == "male" else 17))
    dev = torch.device(args.device)

    base_cfg = json.loads(args.base_config.read_text())
    space = build_space(args.body)
    items = [it for it in json.loads(args.panel.read_text())["dev48"] if it["body"] == args.body]
    item_ids = [it["id"] for it in items]
    ref_texts = [it["text"] for it in items]
    target_ltas = compute_vctk_target_ltas(args.vctk_manifest, args.body)
    print(f"[{args.body}] VCTK-48k target LTAS: { {k: round(v, 2) for k, v in target_ltas.items()} }", flush=True)

    wer_cap = 0.0656 if args.body == "male" else 0.0563
    uv2_floor = 3.10 if args.body == "male" else 2.86

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs)
    plan_segs = daemon.get_cached_plan_info(items)
    fast_sc = FastGPUScorer(device=args.device, need_whisper=True, whisper_device="cuda", batch_size=24)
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
    ckpt5 = torch.load(str(args.disc_v5), map_location=dev, weights_only=False)
    disc_v5 = DiscV5().to(dev).eval()
    disc_v5.load_state_dict(ckpt5["state_dict"])
    cal5 = ckpt5["cal_stats"]
    wavlm7 = _load_frozen_wavlm7(dev)

    if args.body == "male":
        seeds_ov = [
            {},  # exact base
            {"sheenScale": 0.70, "voicedNoiseScale": 1.05, "viscHiScale": 0.30, "zipperWedgeMs": 0.36, "propWet": 0.11, "chestTilt": 0.38},
            {"sheenScale": 0.45, "voicedNoiseScale": 0.85, "viscHiScale": 0.38, "zipperWedgeMs": 0.38, "propWet": 0.12, "chestTilt": 0.42},
            {"sheenScale": 0.90, "voicedNoiseScale": 1.15, "viscHiScale": 0.24, "zipperWedgeMs": 0.34, "propWet": 0.10, "chestTilt": 0.35},
            {"sheenScale": 0.55, "voicedNoiseScale": 0.95, "viscHiScale": 0.45, "zipperWedgeMs": 0.40, "propWet": 0.14, "chestTilt": 0.32},
        ]
    else:
        seeds_ov = [
            {},  # exact base
            {"sheenScale": 0.35, "voicedNoiseScale": 0.95, "viscHiScale": 0.32, "zipperWedgeMs": 0.38, "propWet": 0.12, "openSkew": 1.25},
            {"sheenScale": 0.25, "voicedNoiseScale": 0.80, "viscHiScale": 0.40, "zipperWedgeMs": 0.42, "propWet": 0.14, "openSkew": 1.30},
            {"sheenScale": 0.50, "voicedNoiseScale": 1.10, "viscHiScale": 0.24, "zipperWedgeMs": 0.34, "propWet": 0.10, "openSkew": 1.15},
            {"sheenScale": 0.40, "voicedNoiseScale": 0.88, "viscHiScale": 0.36, "zipperWedgeMs": 0.36, "propWet": 0.11, "openSkew": 1.40},
        ]
    init_u = [to_unit(cfg_to_vec(ov, space, base_cfg, args.body), space) for ov in seeds_ov]

    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    hist_f = args.out_dir / "history.jsonl"

    def evaluate(u: np.ndarray, idx: int, tag: str) -> dict[str, Any]:
        nonlocal best
        x = from_unit(u, space)
        cfg = vec_to_cfg(x, space, base_cfg, args.body)
        with tempfile.TemporaryDirectory(prefix=f"v6p3_dg_{args.body}_", dir="/dev/shm") as td:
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
            v5 = score_disc_v5(disc_v5, wavlm7, cal5, paths, dev)
            errs = words = 0
            sfms, d0, d1, d2, d3 = [], [], [], [], []
            for it in items:
                wp = wd / f"{it['id']}.wav"
                wr = fast_sc.score_whisper(wp, it["text"])
                errs += int(wr["errs"])
                words += int(wr["n_words"])
                sfms.append(float(acoustic_stats(wp)["sfm_0k5_4k"]))
                bd = band_db(wp)
                d0.append(bd["0_350"] - target_ltas["0_350"])
                d1.append(bd["350_650"] - target_ltas["350_650"])
                d2.append(bd["650_1100"] - target_ltas["650_1100"])
                d3.append(bd["4k_8k"] - target_ltas["4k_8k"])

        wer = errs / max(1, words)
        sfm = float(np.mean(sfms))
        m0, m1, m2, m3 = float(np.mean(d0)), float(np.mean(d1)), float(np.mean(d2)), float(np.mean(d3))
        loss_perc = float(np.mean([r["loss_perc"] for r in p_rows]))
        hf_mrd48 = float(np.mean([r["hf_mrd48"] for r in p_rows]))
        loss_ctc = float(np.mean([r["loss_ctc"] for r in p_rows]))
        loss_abs = float(np.mean([r["loss_abs"] for r in p_rows]))
        loss_phone = float(np.mean([r["loss_phone"] for r in p_rows]))

        ltas_err = (abs(m0) + abs(m1) + abs(m2) + 0.7 * abs(m3)) / 4.0
        wer_pen = 22.0 * max(0.0, wer - wer_cap) + 60.0 * max(0.0, wer - (wer_cap + 0.015))
        uv2_pen = 0.80 * max(0.0, uv2_floor - uv2)
        obj = (
            -0.55 * v5["z_v5"]
            + loss_perc
            + 0.20 * loss_ctc
            + 0.25 * ltas_err
            - 0.22 * uv2
            + wer_pen
            + uv2_pen
        )
        rec = {
            "idx": idx,
            "tag": tag,
            "body": args.body,
            "obj": round(obj, 5),
            "z_v5": round(v5["z_v5"], 4),
            "v5_mpd": round(v5["mpd"], 4),
            "v5_mrd24": round(v5["mrd24"], 4),
            "v5_mrd48": round(v5["mrd48"], 4),
            "v5_ssl": round(v5["ssl"], 4),
            "uv2": round(uv2, 4),
            "wer": round(wer, 5),
            "wer_errs": errs,
            "wer_words": words,
            "sfm": round(sfm, 4),
            "d0_350_vs_vctk": round(m0, 3),
            "d350_650_vs_vctk": round(m1, 3),
            "d650_1100_vs_vctk": round(m2, 3),
            "d4k_8k_vs_vctk": round(m3, 3),
            "ltas_err": round(ltas_err, 4),
            "loss_perc": round(loss_perc, 4),
            "loss_abs": round(loss_abs, 4),
            "hf_mrd48": round(hf_mrd48, 4),
            "loss_phone": round(loss_phone, 4),
            "loss_ctc": round(loss_ctc, 4),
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
            f"z5={v5['z_v5']:+.3f}(mpd={v5['mpd']:+.2f},m24={v5['mrd24']:+.2f},m48={v5['mrd48']:+.2f},ssl={v5['ssl']:+.2f}) "
            f"UV2={uv2:.3f} WER={100*wer:.2f}%({errs}/{words}) ltas={ltas_err:.2f} hf={hf_mrd48:.2f} ctc={loss_ctc:.3f} ({rt:.1f}s)",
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
        n_rand = min(9, max(0, args.evals - idx))
        for _ in range(n_rand):
            base_u = init_u[int(rng.integers(0, len(init_u)))]
            u = np.clip(base_u + rng.normal(0.0, 0.25, size=len(space)), 0.0, 1.0)
            evaluate(u, idx, "explore")
            idx += 1
        rnd = 1
        while idx < args.evals:
            elites = sorted(history, key=lambda r: r["obj"])[:6]
            sigma = max(0.05, 0.16 * (0.78 ** (rnd - 1)))
            for _ in range(min(6, args.evals - idx)):
                p1 = np.array(elites[int(rng.integers(0, len(elites)))]["u"], dtype=np.float64)
                p2 = np.array(elites[int(rng.integers(0, len(elites)))]["u"], dtype=np.float64)
                mask = rng.random(len(space)) < 0.5
                child = np.where(mask, p1, p2) + rng.normal(0.0, sigma, size=len(space))
                evaluate(np.clip(child, 0.0, 1.0), idx, f"evo_r{rnd}")
                idx += 1
            rnd += 1

        # Post-hoc unseen audit on frozen disc_v4.pt ONLY for best (and base idx=0)
        assert best is not None
        disc_v4 = GANDiscScorer(args.disc_v4_audit, device=args.device, shared_wavlm=perc.wavlm)
        for lbl, rec in (("base", history[0]), ("best", best)):
            with tempfile.TemporaryDirectory(prefix=f"v6p3_aud_{args.body}_", dir="/dev/shm") as td:
                wd = Path(td)
                daemon.render_batch(
                    items,
                    wd,
                    disable_cavity=True,
                    profile_male=rec.get("profile_male", base_cfg["profile_male"]),
                    profile_female=rec.get("profile_female", base_cfg["profile_female"]),
                    v2_male=rec.get("v2_male", base_cfg["v2_male"]),
                    v2_female=rec.get("v2_female", base_cfg["v2_female"]),
                )
                paths = [wd / f"{iid}.wav" for iid in item_ids]
                g4 = disc_v4.score_paths(paths, full_coverage=True)
                rec["audit_z_v4_unseen"] = round(float(np.mean([r["z_gan"] for r in g4])), 4)
        (args.out_dir / "best.json").write_text(json.dumps(best, indent=2) + "\n")
    finally:
        daemon.close()

    assert best is not None
    print(
        f"DONE {args.body}: obj={best['obj']:.4f} z5={best['z_v5']:+.3f} (base {history[0]['z_v5']:+.3f}) "
        f"audit_z4={best.get('audit_z_v4_unseen')} (base {history[0].get('audit_z_v4_unseen')}) "
        f"UV2={best['uv2']:.3f} WER={100*best['wer']:.2f}% params={best['params']} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
