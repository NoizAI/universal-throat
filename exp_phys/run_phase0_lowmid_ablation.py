#!/usr/bin/env python3
"""Phase 0 low-mid (400-800 Hz) surgical ablation on dev16 (NOT held16/held64).

Isolates how much of the reported hollow/tubular 400-800 Hz coloration comes from:
  1. propMid peaking filter (`mid_db - 1.5 * chest_tilt` at `propMidHz`)
  2. propWet reflection comb taps
  3. Both propMid + propWet neutralized
  4. Mucosal oscillator branch (`oralMucosa=0.0, mucosaR=3.0`)
"""
from __future__ import annotations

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

BANDS = [
    ("300_500", 300.0, 500.0),
    ("500_800", 500.0, 800.0),
    ("800_1500", 800.0, 1500.0),
    ("1k5_4k", 1500.0, 4000.0),
    ("8k_16k", 8000.0, 16000.0),
]


def band_energy_db(wav_path: Path) -> dict[str, float]:
    x, sr = sf.read(str(wav_path), dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < 256:
        return {name: -120.0 for name, _, _ in BANDS}
    n_fft = 4096
    hop = 1024
    win = np.hanning(n_fft)
    win_pow = float(np.sum(win * win))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    psd = np.zeros_like(freqs)
    n_frames = 0
    for start in range(0, max(1, len(x) - n_fft + 1), hop):
        seg = x[start : start + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        spec = np.fft.rfft(seg * win)
        psd += (spec.real * spec.real + spec.imag * spec.imag) / max(win_pow, 1e-12)
        n_frames += 1
    psd /= max(1, n_frames)
    # Normalize per-utterance RMS to 0 dBFS so band deltas reflect spectral tilt/coloration
    total_pow = float(np.sum(psd))
    if total_pow <= 1e-15:
        return {name: -120.0 for name, _, _ in BANDS}
    psd /= total_pow
    out: dict[str, float] = {}
    for name, f0, f1 in BANDS:
        mask = (freqs >= f0) & (freqs < f1)
        bp = float(np.sum(psd[mask]))
        out[name] = float(10.0 * np.log10(max(bp, 1e-12)))
    return out


def make_variants(cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, float]]]:
    def eff_mid(c: dict[str, Any], body: str) -> float:
        p = c.get(f"profile_{body}") or {}
        v = c.get(f"v2_{body}") or {}
        ct = max(-0.60, min(0.80, float(p.get("chestTilt", 0.0))))
        md = max(-6.0, min(3.0, float(v.get("propMidDb", 0.0))))
        return round(md - 1.5 * ct, 3)

    variants: list[tuple[str, dict[str, Any]]] = []
    variants.append(("base", copy.deepcopy(cfg)))

    c_mid = copy.deepcopy(cfg)
    for body in ("male", "female"):
        p = c_mid.get(f"profile_{body}") or {}
        v = c_mid.get(f"v2_{body}") or {}
        ct = max(-0.60, min(0.80, float(p.get("chestTilt", 0.0))))
        v["propMidDb"] = max(-6.0, min(3.0, round(1.5 * ct, 5)))
    variants.append(("zero_prop_mid", c_mid))

    c_wet = copy.deepcopy(cfg)
    for body in ("male", "female"):
        v = c_wet.get(f"v2_{body}") or {}
        v["propWet"] = 0.0
    variants.append(("zero_prop_wet", c_wet))

    c_both = copy.deepcopy(c_mid)
    for body in ("male", "female"):
        v = c_both.get(f"v2_{body}") or {}
        v["propWet"] = 0.0
    variants.append(("zero_mid_and_wet", c_both))

    c_muc = copy.deepcopy(cfg)
    for body in ("male", "female"):
        p = c_muc.get(f"profile_{body}") or {}
        p["oralMucosa"] = 0.0
        p["mucosaR"] = 3.0
    variants.append(("low_mucosa", c_muc))

    out = []
    for name, c in variants:
        out.append((name, c, {"eff_mid_db_male": eff_mid(c, "male"), "eff_mid_db_female": eff_mid(c, "female")}))
    return out


def main() -> None:
    t_start = time.monotonic()
    bin_path = Path("/workspace/ut-phys/target/release/chimera_v5_fast")
    if not bin_path.exists():
        raise FileNotFoundError(bin_path)
    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    item_ids = [it["id"] for it in panel]
    ref_texts = [it["text"] for it in panel]
    ref_dir = REPO / "exp_phys/runs/B_ref_chcv0008/dev16"
    ref_bands = [band_energy_db(ref_dir / f"{iid}.wav") for iid in item_ids]

    out_root = REPO / "exp_phys/runs/phase0_lowmid_ablation"
    out_root.mkdir(parents=True, exist_ok=True)

    # Load scorers once
    eval_scorer = FastGPUScorer(device="cuda:0", need_whisper=True, whisper_device="cuda", batch_size=32)
    perc = PerceptualScorer(
        items=panel,
        ref_dir=ref_dir,
        device="cuda:0",
        need_whisper=False,
        hf48_weight=0.15,
        abs_weight=0.25,
        codec48_weight=0.35,
    )
    disc_v4 = GANDiscScorer(
        Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"),
        device="cuda:0",
        shared_wavlm=perc.wavlm,
    )
    daemon = ChimeraDaemon(bin_path, jobs=16)

    arms = [
        ("RouteA_Iter4_v5", REPO / "exp_phys/configs/route_a_iter4_v5.json"),
        ("RouteA_Iter5_turbo", REPO / "exp_phys/configs/route_a_iter5_turbo.json"),
    ]
    report: dict[str, Any] = {
        "split": "dev16",
        "bin": str(bin_path),
        "bands_hz": {n: [f0, f1] for n, f0, f1 in BANDS},
        "arms": {},
    }

    try:
        for arm_name, cfg_path in arms:
            cfg = json.loads(cfg_path.read_text())
            variants = make_variants(cfg)
            arm_res: dict[str, Any] = {}
            print(f"\n=== {arm_name} (dev16, n=16) ===", flush=True)
            for vname, vcfg, meta in variants:
                with tempfile.TemporaryDirectory(prefix=f"p0_{arm_name}_{vname}_", dir="/dev/shm") as td:
                    wd = Path(td)
                    rt = daemon.render_batch(
                        panel,
                        wd,
                        disable_cavity=True,
                        no_cavity_spans=False,
                        profile_male=vcfg.get("profile_male"),
                        profile_female=vcfg.get("profile_female"),
                        v2_male=vcfg.get("v2_male"),
                        v2_female=vcfg.get("v2_female"),
                    )
                    uv2 = eval_scorer.score_utmos_dir(wd, panel)
                    paths = [wd / f"{iid}.wav" for iid in item_ids]
                    p_rows = perc.score_items_paths(paths, item_ids, ref_texts, with_whisper=False)
                    g_rows = disc_v4.score_paths(paths, full_coverage=True)
                    wer_errs = 0
                    wer_words = 0
                    wer_by_body = {"male": [0, 0], "female": [0, 0]}
                    per_item = []
                    for i, it in enumerate(panel):
                        iid = it["id"]
                        b = it["body"]
                        wp = wd / f"{iid}.wav"
                        bd = band_energy_db(wp)
                        bd_rel = {bn: bd[bn] - ref_bands[i][bn] for bn, _, _ in BANDS}
                        st = acoustic_stats(wp)
                        wr = eval_scorer.score_whisper(wp, it["text"])
                        wer_errs += int(wr["errs"])
                        wer_words += int(wr["n_words"])
                        wer_by_body[b][0] += int(wr["errs"])
                        wer_by_body[b][1] += int(wr["n_words"])
                        per_item.append({
                            "id": iid,
                            "body": b,
                            "utmosv2": float(uv2[iid]),
                            "sfm_0k5_4k": float(st["sfm_0k5_4k"]),
                            "loss_abs": float(p_rows[i]["loss_abs"]),
                            "hf_mrd48": float(p_rows[i]["hf_mrd48"]),
                            "z_gan": float(g_rows[i]["z_gan"]),
                            "band_rel_db": bd_rel,
                        })
                    grp_out: dict[str, Any] = {}
                    for grp, flt in [
                        ("all", lambda r: True),
                        ("male", lambda r: r["body"] == "male"),
                        ("female", lambda r: r["body"] == "female"),
                    ]:
                        sub = [r for r in per_item if flt(r)]
                        if grp == "all":
                            wer_c = wer_errs / max(1, wer_words)
                            w_pair = f"{wer_errs}/{wer_words}"
                        else:
                            e, w = wer_by_body[grp]
                            wer_c = e / max(1, w)
                            w_pair = f"{e}/{w}"
                        grp_out[grp] = {
                            "n": len(sub),
                            "utmosv2": round(float(np.mean([r["utmosv2"] for r in sub])), 4),
                            "wer_corpus": round(wer_c, 5),
                            "wer_frac": w_pair,
                            "sfm_0k5_4k": round(float(np.mean([r["sfm_0k5_4k"] for r in sub])), 4),
                            "loss_abs": round(float(np.mean([r["loss_abs"] for r in sub])), 4),
                            "hf_mrd48": round(float(np.mean([r["hf_mrd48"] for r in sub])), 4),
                            "z_gan": round(float(np.mean([r["z_gan"] for r in sub])), 4),
                            "band_rel_ref_db": {
                                bn: round(float(np.mean([r["band_rel_db"][bn] for r in sub])), 3)
                                for bn, _, _ in BANDS
                            },
                        }
                    arm_res[vname] = {"meta": meta, "render_s": round(rt, 2), "summary": grp_out}
                    a, m, f = grp_out["all"], grp_out["male"], grp_out["female"]
                    print(
                        f"  [{vname:16s}] effMid(M={meta['eff_mid_db_male']:+.2f},F={meta['eff_mid_db_female']:+.2f}dB) "
                        f"| dRef(300-500={a['band_rel_ref_db']['300_500']:+.2f}, 500-800={a['band_rel_ref_db']['500_800']:+.2f}, "
                        f"800-1k5={a['band_rel_ref_db']['800_1500']:+.2f}, 1k5-4k={a['band_rel_ref_db']['1k5_4k']:+.2f}, "
                        f"8k-16k={a['band_rel_ref_db']['8k_16k']:+.2f}) "
                        f"| M_500_800={m['band_rel_ref_db']['500_800']:+.2f} F_500_800={f['band_rel_ref_db']['500_800']:+.2f} "
                        f"| sfm={a['sfm_0k5_4k']:.4f} abs={a['loss_abs']:.3f} hf_mrd48={a['hf_mrd48']:.2f} "
                        f"UV2={a['utmosv2']:.3f} WER={a['wer_corpus']*100:.2f}% z_gan={a['z_gan']:+.3f} ({rt:.1f}s)",
                        flush=True,
                    )
            report["arms"][arm_name] = arm_res
    finally:
        daemon.close()

    report["elapsed_s"] = round(time.monotonic() - t_start, 1)
    out_p = out_root / "report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSAVED {out_p} ({report['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
