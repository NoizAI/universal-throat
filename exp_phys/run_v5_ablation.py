#!/usr/bin/env python3
"""V5 causal 1-factor ablation on dev16 starting from RouteA_Iter3_v3ssl.

Uses `chimera_v5 --no-cavity` (100% pure physical FDTD, disable_cavity=True) and evaluates:
  - PerceptualScorer (loss_perc, wavlm_lo, wavlm_mid, mr_stft, mel_l1, ltas_l1, p2v_pred)
  - Whisper small.en WER
  - UTMOSv2 (M / F / ALL)
  - Full-coverage disc_v3 (and disc_v4 if available) z_gan/z_mpd/z_mrd/z_ssl
  - Spectral band diagnostics vs B_ref: 1-3.5 kHz dB, 8-16 kHz dB, sfm_0k5_4k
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
from fast_gpu_scorer import FastGPUScorer
from gan_discriminator import GANDiscScorer
from perceptual_scorer import PerceptualScorer


def _band_metrics(wav_path: Path) -> dict[str, float]:
    x, sr = sf.read(str(wav_path), dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    win = 2048
    hop = 512
    if x.size < win:
        x = np.pad(x, (0, win - x.size))
    hann = np.hanning(win)
    n_fr = max(1, (x.size - win) // hop + 1)
    frames = np.stack([x[i * hop : i * hop + win] * hann for i in range(n_fr)], axis=0)
    pow_sp = np.abs(np.fft.rfft(frames, n=win, axis=1)) ** 2
    fr_e = pow_sp.mean(axis=1)
    act = fr_e > (fr_e.max() * 1e-3)
    if not np.any(act):
        act = np.ones_like(fr_e, dtype=bool)
    psd = pow_sp[act].mean(axis=0)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    tot = float(psd.sum()) + 1e-18
    m_1k_3k5 = (freqs >= 1000.0) & (freqs < 3500.0)
    m_8k_16k = (freqs >= 8000.0) & (freqs < 16000.0)
    m_sfm = (freqs >= 500.0) & (freqs <= 4000.0)
    db_1k_3k5 = 10.0 * np.log10(float(psd[m_1k_3k5].sum()) / tot + 1e-18)
    db_8k_16k = 10.0 * np.log10(float(psd[m_8k_16k].sum()) / tot + 1e-18)
    sfm_vals = []
    for p_fr in pow_sp[act]:
        sub = p_fr[m_sfm] + 1e-18
        sfm_vals.append(float(np.exp(np.mean(np.log(sub))) / np.mean(sub)))
    return {
        "db_1k_3k5": db_1k_3k5,
        "db_8k_16k": db_8k_16k,
        "sfm_0k5_4k": float(np.mean(sfm_vals)) if sfm_vals else 0.0,
    }


def _eval_arm(
    name: str,
    daemon: ChimeraDaemon,
    scorer: PerceptualScorer,
    uv2_scorer: FastGPUScorer,
    gan_v3: GANDiscScorer,
    gan_v4: GANDiscScorer | None,
    panel: list[dict[str, Any]],
    ref_bands: dict[str, dict[str, float]],
    arm_dir: Path,
    pm_base: dict[str, Any],
    pf_base: dict[str, Any],
    v2m_base: dict[str, Any],
    v2f_base: dict[str, Any],
    prof_m_extra: dict[str, Any],
    prof_f_extra: dict[str, Any],
    v2_m_extra: dict[str, Any],
    v2_f_extra: dict[str, Any],
) -> dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for it in panel:
        is_f = it["body"] == "female"
        prof = {**(pf_base if is_f else pm_base), **(prof_f_extra if is_f else prof_m_extra)}
        v2 = {**(v2f_base if is_f else v2m_base), **(v2_f_extra if is_f else v2_m_extra)}
        jobs.append({"plan_id": it["id"], "stem": it["id"], "profile": prof, "v2": v2})
    t0 = time.monotonic()
    daemon._call({"cmd": "render", "out_dir": str(arm_dir), "disable_cavity": True, "no_cavity_spans": False, "jobs": jobs})
    dt_r = time.monotonic() - t0

    paths = [arm_dir / f"{it['id']}.wav" for it in panel]
    for p in paths:
        x, _ = sf.read(str(p), dtype="float32")
        assert x.size > 0 and np.all(np.isfinite(x)), f"Bad wav {p}"
    p_recs, wavs_24 = scorer.score_items_paths(
        paths, [it["id"] for it in panel], [it["text"] for it in panel], with_whisper=True, return_wavs_24k=True
    )
    uv2_recs = uv2_scorer.score_batch_candidates(paths, [it["text"] for it in panel], with_acoustics=False)
    g3_recs = gan_v3.score_wavs_24k(wavs_24, batch_size=64, full_coverage=True)
    g4_recs = gan_v4.score_wavs_24k(wavs_24, batch_size=64, full_coverage=True) if gan_v4 is not None else None
    b_recs = [_band_metrics(p) for p in paths]

    def grp(flt: Any) -> dict[str, Any]:
        idxs = [i for i in range(len(panel)) if flt(i)]
        errs = sum(p_recs[i]["whisper"]["errs"] for i in idxs)
        words = sum(p_recs[i]["whisper"]["n_words"] for i in idxs)
        out: dict[str, Any] = {
            "loss_perc": round(float(np.mean([p_recs[i]["loss_perc"] for i in idxs])), 5),
            "wavlm_lo": round(float(np.mean([p_recs[i]["wavlm_lo"] for i in idxs])), 5),
            "wavlm_mid": round(float(np.mean([p_recs[i]["wavlm_mid"] for i in idxs])), 5),
            "mr_stft": round(float(np.mean([p_recs[i]["mr_stft"] for i in idxs])), 5),
            "mel_l1": round(float(np.mean([p_recs[i]["mel_l1"] for i in idxs])), 5),
            "ltas_l1": round(float(np.mean([p_recs[i]["ltas_l1"] for i in idxs])), 2),
            "p2v_pred": round(float(np.mean([p_recs[i]["p2v_pred"] for i in idxs])), 2),
            "utmosv2": round(float(np.mean([uv2_recs[i]["utmosv2"] for i in idxs])), 4),
            "wer": round(errs / max(1, words), 5),
            "wer_errs": errs,
            "wer_words": words,
            "v3_z_gan": round(float(np.mean([g3_recs[i]["z_gan"] for i in idxs])), 4),
            "v3_z_mpd": round(float(np.mean([g3_recs[i]["z_mpd"] for i in idxs])), 4),
            "v3_z_mrd": round(float(np.mean([g3_recs[i]["z_mrd"] for i in idxs])), 4),
            "v3_z_ssl": round(float(np.mean([g3_recs[i].get("z_ssl", 0.0) for i in idxs])), 4),
            "d1k_3k5_vs_ref": round(float(np.mean([b_recs[i]["db_1k_3k5"] - ref_bands[panel[i]["id"]]["db_1k_3k5"] for i in idxs])), 2),
            "d8k_16k_vs_ref": round(float(np.mean([b_recs[i]["db_8k_16k"] - ref_bands[panel[i]["id"]]["db_8k_16k"] for i in idxs])), 2),
            "sfm_0k5_4k": round(float(np.mean([b_recs[i]["sfm_0k5_4k"] for i in idxs])), 4),
        }
        if g4_recs is not None:
            out["v4_z_gan"] = round(float(np.mean([g4_recs[i]["z_gan"] for i in idxs])), 4)
            out["v4_z_mpd"] = round(float(np.mean([g4_recs[i]["z_mpd"] for i in idxs])), 4)
            out["v4_z_mrd"] = round(float(np.mean([g4_recs[i]["z_mrd"] for i in idxs])), 4)
            out["v4_z_ssl"] = round(float(np.mean([g4_recs[i].get("z_ssl", 0.0) for i in idxs])), 4)
        return out

    rec = {
        "arm": name,
        "prof_m_extra": prof_m_extra,
        "prof_f_extra": prof_f_extra,
        "v2_m_extra": v2_m_extra,
        "v2_f_extra": v2_f_extra,
        "render_s": round(dt_r, 2),
        "all": grp(lambda i: True),
        "male": grp(lambda i: panel[i]["body"] == "male"),
        "female": grp(lambda i: panel[i]["body"] == "female"),
    }
    a, m, f = rec["all"], rec["male"], rec["female"]
    v4_s = f" v4={a['v4_z_gan']:+.3f}" if "v4_z_gan" in a else ""
    print(
        f"{name:22s} | loss={a['loss_perc']:.4f} UV2={a['utmosv2']:.3f}(M={m['utmosv2']:.3f} F={f['utmosv2']:.3f}) "
        f"WER={a['wer']*100:5.2f}% v3={a['v3_z_gan']:+.3f}({a['v3_z_mpd']:+.2f}/{a['v3_z_mrd']:+.2f}/{a['v3_z_ssl']:+.2f}){v4_s} "
        f"F[1-3.5={f['d1k_3k5_vs_ref']:+.2f} 8-16={f['d8k_16k_vs_ref']:+.2f} sfm={f['sfm_0k5_4k']:.3f}] r={dt_r:.2f}s",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v5"))
    ap.add_argument("--legacy-bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v4"))
    ap.add_argument("--gan-v3", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v3.pt"))
    ap.add_argument("--gan-v4", type=Path, default=Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"))
    ap.add_argument("--base-config", type=Path, default=REPO / "exp_phys/configs/route_a_iter3_v3ssl.json")
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/runs/v5_ablation"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads((REPO / "exp_phys/panel.json").read_text())["dev16"]
    ref_dir = REPO / "exp_phys/runs/B_ref_chcv0008/dev16"
    ref_bands = {it["id"]: _band_metrics(ref_dir / f"{it['id']}.wav") for it in panel}
    base_cfg = json.loads(args.base_config.read_text())

    pm_base = dict(base_cfg.get("profile_male", {}))
    pf_base = dict(base_cfg.get("profile_female", {}))
    v2m_base = dict(base_cfg.get("v2_male", {}))
    v2f_base = dict(base_cfg.get("v2_female", {}))

    # Bit-identity parity check: chimera_v5 --no-cavity vs chimera_v4 on base config
    parity_max_diff = None
    if args.legacy_bin.exists():
        d4 = ChimeraDaemon(bin_path=args.legacy_bin, jobs=8, no_cavity=False)
        d5 = ChimeraDaemon(bin_path=args.bin, jobs=8, no_cavity=True)
        try:
            d4.ensure_plans(panel[:2])
            d5.ensure_plans(panel[:2])
            p4_dir = args.out_dir / "_parity_v4"
            p5_dir = args.out_dir / "_parity_v5"
            p4_dir.mkdir(exist_ok=True)
            p5_dir.mkdir(exist_ok=True)
            pjobs = [
                {"plan_id": it["id"], "stem": it["id"], "profile": (pf_base if it["body"] == "female" else pm_base), "v2": (v2f_base if it["body"] == "female" else v2m_base)}
                for it in panel[:2]
            ]
            d4._call({"cmd": "render", "out_dir": str(p4_dir), "disable_cavity": True, "no_cavity_spans": False, "jobs": pjobs})
            d5._call({"cmd": "render", "out_dir": str(p5_dir), "disable_cavity": True, "no_cavity_spans": False, "jobs": pjobs})
            mx = 0.0
            for it in panel[:2]:
                a4, _ = sf.read(str(p4_dir / f"{it['id']}.wav"), dtype="float32")
                a5, _ = sf.read(str(p5_dir / f"{it['id']}.wav"), dtype="float32")
                if a4.shape != a5.shape:
                    raise RuntimeError(f"Parity shape mismatch on {it['id']}: {a4.shape} vs {a5.shape}")
                mx = max(mx, float(np.max(np.abs(a4 - a5))))
            parity_max_diff = mx
            print(f"[PARITY] chimera_v5(--no-cavity) vs chimera_v4 max_abs_diff={mx:.3e}", flush=True)
        finally:
            d4.close()
            d5.close()

    scorer = PerceptualScorer(items=panel, ref_dir=ref_dir, device=args.device, need_whisper=True)
    uv2_scorer = FastGPUScorer(device=args.device, need_whisper=False, batch_size=32, io_procs=0)
    gan_v3 = GANDiscScorer(args.gan_v3, device=args.device, shared_wavlm=scorer.wavlm)
    gan_v4 = GANDiscScorer(args.gan_v4, device=args.device, shared_wavlm=scorer.wavlm) if args.gan_v4.exists() else None
    print(f"[V5-ABL] device={args.device} bin={args.bin} disc_v4={'YES' if gan_v4 else 'NO'}", flush=True)

    # (name, prof_m_extra, prof_f_extra, v2_m_extra, v2_f_extra)
    arms: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = [
        ("base_v5_off", {}, {}, {}, {}),
        ("fix_epilarynx_1", {}, {}, {"epilarynxFix": 1.0}, {"epilarynxFix": 1.0}),
        ("fix_epilarynx_2", {}, {}, {"epilarynxFix": 2.0}, {"epilarynxFix": 2.0}),
        ("fix_vot", {}, {}, {"votFix": 1.0}, {"votFix": 1.0}),
        ("fix_final_burst", {}, {}, {"finalBurstFix": 1.0}, {"finalBurstFix": 1.0}),
        ("fix_artic_stable", {}, {}, {"articStable": 1.0}, {"articStable": 1.0}),
        ("fix_closed_port", {}, {}, {"closedPortFix": 1.0}, {"closedPortFix": 1.0}),
        ("fix_rebound_c1_05", {}, {}, {"closureRebound": 0.5}, {"closureRebound": 0.5}),
        ("fix_jet_latch_10", {}, {}, {"jetVortex": 1.0}, {"jetVortex": 1.0}),
        ("fem_mod0_off", {}, {}, {}, {"mod0B2Scale": 0.0, "mod0B3Scale": 0.0}),
        ("fem_mod0_half", {}, {}, {}, {"mod0B2Scale": 0.4, "mod0B3Scale": 0.4}),
        ("fem_contact_off", {}, {}, {}, {"femaleContactWiden": 0.0}),
        ("fem_hfair_22k", {}, {}, {"hfAirHz": 22000.0}, {"hfAirHz": 22000.0}),
        (
            "fem_dir_shade_unlock",
            {},
            {},
            {},
            {"hfAirHz": 22000.0, "mod0B2Scale": 0.3, "mod0B3Scale": 0.3, "femaleContactWiden": 0.0},
        ),
    ]
    # Add profile overrides for fem_dir_shade_unlock cleanly
    arms[-1] = (
        "fem_dir_shade_unlock",
        {},
        {"directivityDb": 1.0, "sonorantShadeScale": 0.6},
        {},
        {"hfAirHz": 22000.0, "mod0B2Scale": 0.3, "mod0B3Scale": 0.3, "femaleContactWiden": 0.0},
    )

    daemon = ChimeraDaemon(bin_path=args.bin, jobs=args.jobs, no_cavity=True)
    results: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    try:
        daemon.ensure_plans(panel)
        for name, pme, pfe, v2me, v2fe in arms:
            rec = _eval_arm(
                name, daemon, scorer, uv2_scorer, gan_v3, gan_v4, panel, ref_bands,
                args.out_dir / name, pm_base, pf_base, v2m_base, v2f_base, pme, pfe, v2me, v2fe,
            )
            results.append(rec)
            by_name[name] = rec

        # Build v5_combo_best dynamically from positive individual fixes vs base_v5_off
        base = by_name["base_v5_off"]["all"]
        def _is_better(arm_name: str) -> bool:
            a = by_name[arm_name]["all"]
            return (a["utmosv2"] > base["utmosv2"] + 0.002) or (a["v3_z_gan"] > base["v3_z_gan"] + 0.005 and a["utmosv2"] >= base["utmosv2"] - 0.015)

        combo_v2_m: dict[str, Any] = {"articStable": 1.0}
        combo_v2_f: dict[str, Any] = {"articStable": 1.0}
        e1 = by_name["fix_epilarynx_1"]["all"]
        e2 = by_name["fix_epilarynx_2"]["all"]
        e_win = 1.0 if (e1["utmosv2"] - 0.5 * e1["loss_perc"]) >= (e2["utmosv2"] - 0.5 * e2["loss_perc"]) else 2.0
        combo_v2_m["epilarynxFix"] = e_win
        combo_v2_f["epilarynxFix"] = e_win
        if _is_better("fix_vot"):
            combo_v2_m["votFix"] = 1.0
            combo_v2_f["votFix"] = 1.0
        if _is_better("fix_final_burst"):
            combo_v2_m["finalBurstFix"] = 1.0
            combo_v2_f["finalBurstFix"] = 1.0
        if _is_better("fix_closed_port"):
            combo_v2_m["closedPortFix"] = 1.0
            combo_v2_f["closedPortFix"] = 1.0
        combo_v2_f.update({"hfAirHz": 22000.0, "mod0B2Scale": 0.3, "mod0B3Scale": 0.3, "femaleContactWiden": 0.0})
        combo_pf = {"directivityDb": 1.0, "sonorantShadeScale": 0.6}
        combo_rec = _eval_arm(
            "v5_combo_best", daemon, scorer, uv2_scorer, gan_v3, gan_v4, panel, ref_bands,
            args.out_dir / "v5_combo_best", pm_base, pf_base, v2m_base, v2f_base, {}, combo_pf, combo_v2_m, combo_v2_f,
        )
        results.append(combo_rec)
    finally:
        daemon.close()
        uv2_scorer.close()
        scorer.close()

    out_path = args.out_dir / "results.json"
    out_path.write_text(
        json.dumps(
            {
                "bin": str(args.bin),
                "base_config": str(args.base_config),
                "gan_v3": str(args.gan_v3),
                "gan_v4": str(args.gan_v4) if gan_v4 is not None else None,
                "parity_max_diff": parity_max_diff,
                "full_coverage": True,
                "arms": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[V5-ABL] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
