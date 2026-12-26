#!/usr/bin/env python3
"""Quantitative pre-phonation gap audit: Real VCTK-48k vs B_ref vs v6_p3 vs P2v3 (+ CHCF/ProsodyConfig probe)."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import random
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO, Scorer, acoustic_stats, summarize_items
from gan_discriminator import GANDiscScorer
from p2_motor_model import (
    compute_am_flutter,
    extract_plan_features_daemon,
    load_p2_motor,
    predict_motor_tracks,
    render_with_motor_daemon,
)
from train_disc_v5 import DiscV5, _crop48, _downsample_48_to_24, _extract_ssl_feat_from_24k, _load_frozen_wavlm7, load_48k_norm


def analyze_one_wav(wav_path_str: str) -> dict[str, Any]:
    wp = Path(wav_path_str)
    x, sr = sf.read(str(wp), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    # Trim leading/trailing silence at -38 dB relative to peak
    peak = float(np.max(np.abs(x)) + 1e-9)
    hop = max(1, sr // 100)  # 10 ms
    n = len(x) // hop
    if n < 20:
        return {}
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms / peak + 1e-9)
    active = np.where(rms_db > -38.0)[0]
    if len(active) < 10:
        return {}
    i0, i1 = int(active[0]), int(active[-1]) + 1
    dur_s = (i1 - i0) * 0.01
    act_db = rms_db[i0:i1]
    is_sil = act_db < -34.0
    # Internal pauses >= 80 ms (8 frames)
    pauses = []
    islands = []
    cur_sil = 0
    cur_v = 0
    for s in is_sil:
        if s:
            if cur_v > 0:
                islands.append(cur_v * 0.01)
                cur_v = 0
            cur_sil += 1
        else:
            if cur_sil >= 8:
                pauses.append(cur_sil * 0.01)
            cur_sil = 0
            cur_v += 1
    if cur_v > 0:
        islands.append(cur_v * 0.01)
    pause_share = float(sum(pauses) / max(dur_s, 1e-6))
    isl_arr = np.array(islands, dtype=np.float32) if islands else np.array([dur_s], dtype=np.float32)
    isl_mean = float(np.mean(isl_arr))
    isl_cv = float(np.std(isl_arr) / (isl_mean + 1e-6)) if len(isl_arr) >= 2 else 0.0

    # Voiced RMS dynamic range & 2-6 Hz syllable modulation vs 10-35 Hz flutter
    v_db = act_db[~is_sil]
    rms_p90_p10 = float(np.percentile(v_db, 90) - np.percentile(v_db, 10)) if len(v_db) >= 5 else 0.0
    le = np.log(rms[i0:i1] + 1e-5)
    L = np.abs(np.fft.rfft(le - float(np.mean(le))))
    freqs = np.fft.rfftfreq(len(le), d=0.01)
    e_total = float(np.sum(L[(freqs >= 0.5) & (freqs <= 40.0)] ** 2)) + 1e-9
    e_2_6 = float(np.sum(L[(freqs >= 2.0) & (freqs <= 6.0)] ** 2))
    e_1_8 = float(np.sum(L[(freqs >= 1.0) & (freqs < 8.0)] ** 2)) + 1e-9
    e_10_35 = float(np.sum(L[(freqs >= 10.0) & (freqs <= 35.0)] ** 2))
    mod_2_6_share = e_2_6 / e_total
    am_flutter = e_10_35 / e_1_8

    # F0 via fast librosa.yin on 16 kHz resampled trimmed audio
    seg = x[i0 * hop : i1 * hop]
    if sr != 16000:
        seg16 = librosa.resample(seg, orig_sr=sr, target_sr=16000)
    else:
        seg16 = seg
    f0 = librosa.yin(seg16, fmin=55.0, fmax=420.0, sr=16000, frame_length=1024, hop_length=160)
    m_len = min(len(f0), len(is_sil))
    f0 = f0[:m_len]
    voiced_mask = (~is_sil[:m_len]) & np.isfinite(f0) & (f0 > 58.0) & (f0 < 410.0)
    if np.sum(voiced_mask) >= 10:
        fv = f0[voiced_mask]
        f0_med = float(np.median(fv))
        st = 12.0 * np.log2(fv / f0_med)
        f0_std_st = float(np.std(st))
        f0_rng_st = float(np.percentile(st, 90) - np.percentile(st, 10))
        ts = np.nonzero(voiced_mask)[0].astype(np.float64) * 0.01
        if ts[-1] - ts[0] > 0.2:
            slope_st_s = float(np.polyfit(ts, st, 1)[0])
        else:
            slope_st_s = 0.0
        # Contiguous frame-to-frame |dF0| (excluding jumps across silence)
        pair_ok = voiced_mask[1:] & voiced_mask[:-1]
        if np.any(pair_ok):
            df0 = np.abs(12.0 * np.log2(f0[1:][pair_ok] / f0[:-1][pair_ok]))
            df0_med = float(np.median(df0[df0 < 6.0])) if np.any(df0 < 6.0) else float(np.median(df0))
        else:
            df0_med = 0.0
    else:
        f0_med = f0_std_st = f0_rng_st = slope_st_s = df0_med = 0.0

    ac = acoustic_stats(wp)
    return {
        "dur_s": dur_s,
        "n_pauses": float(len(pauses)),
        "pause_share": pause_share,
        "isl_mean_s": isl_mean,
        "isl_cv": isl_cv,
        "rms_p90_p10_db": rms_p90_p10,
        "mod_2_6_share": mod_2_6_share,
        "am_flutter": am_flutter,
        "f0_med_hz": f0_med,
        "f0_std_st": f0_std_st,
        "f0_rng_st": f0_rng_st,
        "f0_slope_st_s": slope_st_s,
        "df0_st_10ms": df0_med,
        "tilt_db": float(ac["tilt_1k5_6k_vs_100_800_db"]),
        "sfm": float(ac["sfm_0k5_4k"]),
        "band_db": ac["band_db"],
    }


def sample_vctk_200(manifest_path: Path, seed: int = 2026) -> list[dict[str, Any]]:
    rows = json.loads(manifest_path.read_text())
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for gender in ("male", "female"):
        by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            if r.get("split") == "train" and r.get("gender") == gender and Path(r["real_flac"]).exists():
                by_spk[r["speaker"]].append(r)
        spks = sorted(by_spk.keys())
        for s in spks:
            rng.shuffle(by_spk[s])
        picked = []
        idx = 0
        while len(picked) < 100:
            added = False
            for s in spks:
                if idx < len(by_spk[s]) and len(picked) < 100:
                    r = by_spk[s][idx]
                    picked.append({
                        "id": "vctk_" + r["id"],
                        "body": gender,
                        "cat": "vctk",
                        "speaker": r["speaker"],
                        "text": r["text"],
                        "real_flac": r["real_flac"],
                    })
                    added = True
            idx += 1
            if not added:
                break
        selected.extend(picked)
    return selected


def aggregate_prosody(feats: list[dict[str, Any]], ref_durs: list[float] | None = None) -> dict[str, Any]:
    keys = [
        "dur_s", "n_pauses", "pause_share", "isl_mean_s", "isl_cv",
        "rms_p90_p10_db", "mod_2_6_share", "am_flutter",
        "f0_med_hz", "f0_std_st", "f0_rng_st", "f0_slope_st_s", "df0_st_10ms",
        "tilt_db", "sfm",
    ]
    valid = [f for f in feats if f]
    out: dict[str, Any] = {"n": len(valid)}
    for k in keys:
        out[k] = round(float(np.mean([f[k] for f in valid])), 4)
    if ref_durs is not None:
        ratios = [f["dur_s"] / max(rd, 0.2) for f, rd in zip(feats, ref_durs) if f and rd > 0.2]
        out["dur_ratio_vs_real"] = round(float(np.mean(ratios)), 4)
    bkeys = ["0_300", "300_1k", "1k_3k5", "3k5_8k", "8k_16k", "16k_24k"]
    out["band_db"] = {bk: round(float(np.mean([f["band_db"][bk] for f in valid])), 2) for bk in bkeys}
    return out


def score_v5_per_head(disc_v5: DiscV5, wavlm7: Any, cal5: dict[str, dict[str, float]], paths: list[Path], dev: torch.device) -> list[dict[str, float]]:
    rng = random.Random(77)
    out: list[dict[str, float]] = []
    for s in range(0, len(paths), 16):
        chunk = paths[s : s + 16]
        w48_np = np.stack([_crop48(load_48k_norm(p), False, rng) for p in chunk])
        with torch.no_grad():
            w48 = torch.from_numpy(w48_np).to(dev)
            w24 = _downsample_48_to_24(w48)
            ssl_f = _extract_ssl_feat_from_24k(wavlm7, w24)
            mpd, m24, m48, ssl = disc_v5.forward_heads(w48, w24, ssl_f)
            hs = {"mpd": mpd.cpu().numpy(), "mrd24": m24.cpu().numpy(), "mrd48": m48.cpu().numpy(), "ssl": ssl.cpu().numpy()}
        for i in range(len(chunk)):
            hz = {k: (float(hs[k][i]) - cal5[k]["mean"]) / cal5[k]["std"] for k in ("mpd", "mrd24", "mrd48", "ssl")}
            hz["z5"] = float(np.mean(list(hz.values())))
            out.append(hz)
    return out


def probe_prosody_config_dev48(bin_path: Path, cfg: dict[str, Any], dev: torch.device, scorer: Scorer, disc_v5: DiscV5, wavlm7: Any, cal5: dict[str, dict[str, float]], d4: GANDiscScorer) -> list[dict[str, Any]]:
    dev_items = json.loads((REPO / "exp_phys/panel_v2.json").read_text())["dev48"]
    probes = [
        ("v6p3_default", {"v6ShortChcf": True}),
        ("expr_f0_gain", {"v6ShortChcf": True, "f0Gain": 1.65, "postAcGain": 1.35, "slopeGain": 0.75}),
        ("dur_son_045", {"v6ShortChcf": True, "aDurSon": 0.45, "aDurZm": 0.70}),
        ("art_095", {"v6ShortChcf": True, "aArt": 0.95, "aSonArt": 0.50}),
    ]
    out_rows = []
    with tempfile.TemporaryDirectory(prefix="pros_probe_", dir="/dev/shm") as td:
        for tag, pc in probes:
            daemon = ChimeraDaemon(bin_path=bin_path, jobs=16)
            try:
                plan_items = [{
                    "id": it["id"], "text": it["text"], "body": it["body"],
                    "english_speech": True, "prosody_cfg": pc,
                } for it in dev_items]
                daemon._call({"cmd": "plan", "plans": plan_items})
                for it in dev_items:
                    daemon.planned.add(it["id"])
                wd = Path(td) / tag
                dt = daemon.render_batch(
                    dev_items, wd, disable_cavity=True,
                    profile_male=cfg.get("profile_male"), profile_female=cfg.get("profile_female"),
                    v2_male=cfg.get("v2_male"), v2_female=cfg.get("v2_female"),
                )
            finally:
                daemon.close()
            paths = [wd / (it["id"] + ".wav") for it in dev_items]
            ut = scorer.score_utmos_dir(wd, dev_items)
            errs = words = 0
            for it, wp in zip(dev_items, paths):
                wh = scorer.score_whisper(wp, it["text"])
                errs += int(wh["errs"])
                words += int(wh["n_words"])
            v5 = score_v5_per_head(disc_v5, wavlm7, cal5, paths, dev)
            z4 = [r["z_gan"] for r in d4.score_paths(paths, full_coverage=True)]
            with ProcessPoolExecutor(max_workers=16) as ex:
                pf = list(ex.map(analyze_one_wav, [str(p) for p in paths]))
            row = {
                "tag": tag,
                "prosody_cfg": pc,
                "uv2": round(float(np.mean(list(ut.values()))), 4),
                "wer": round(errs / max(1, words), 5),
                "z5": round(float(np.mean([r["z5"] for r in v5])), 4),
                "z4_unseen": round(float(np.mean(z4)), 4),
                "f0_std_st": round(float(np.mean([f["f0_std_st"] for f in pf if f])), 4),
                "f0_rng_st": round(float(np.mean([f["f0_rng_st"] for f in pf if f])), 4),
                "dur_s": round(float(np.mean([f["dur_s"] for f in pf if f])), 4),
                "isl_cv": round(float(np.mean([f["isl_cv"] for f in pf if f])), 4),
                "dt_s": round(dt, 2),
            }
            out_rows.append(row)
            print("[PROS PROBE %-14s] UV2=%.4f WER=%.2f%% z5=%+.4f z4=%+.4f f0_std=%.2fst f0_rng=%.2fst dur=%.2fs isl_cv=%.3f" % (
                tag, row["uv2"], 100 * row["wer"], row["z5"], row["z4_unseen"], row["f0_std_st"], row["f0_rng_st"], row["dur_s"], row["isl_cv"],
            ), flush=True)
    return out_rows


def main() -> None:
    t0 = time.monotonic()
    bin_path = Path("/workspace/ut-phys/target/release/chimera_v6_p3")
    cfg = json.loads((REPO / "exp_phys/configs/route_a_v6_p3.json").read_text())
    ckpt_v3 = Path("/workspace/ut-phys/runs/p2_motor_v3/best_p2_motor_v3.pt")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    items = sample_vctk_200(Path("/workspace/ut-phys/vctk48/manifest.json"), seed=2026)
    print("[SAMPLE] VCTK-48k n=%d (M=%d, F=%d, spks=%d)" % (
        len(items), sum(x["body"] == "male" for x in items), sum(x["body"] == "female" for x in items), len({x["speaker"] for x in items}),
    ), flush=True)

    scorer = Scorer(device="cuda", whisper_device="cuda", batch_size=16, num_workers=4)
    ckpt5 = torch.load("/workspace/ut-phys/runs/track5_gan_v5/disc_v5.pt", map_location=dev, weights_only=False)
    disc_v5 = DiscV5().to(dev).eval()
    disc_v5.load_state_dict(ckpt5["state_dict"])
    cal5 = ckpt5["cal_stats"]
    wavlm7 = _load_frozen_wavlm7(dev)
    d4 = GANDiscScorer(Path("/workspace/ut-phys/runs/track4_gan/disc_v4.pt"), device="cuda:0")

    results: dict[str, Any] = {}
    real_durs: list[float] | None = None
    bm = [i for i, it in enumerate(items) if it["body"] == "male"]
    bf = [i for i, it in enumerate(items) if it["body"] == "female"]

    with tempfile.TemporaryDirectory(prefix="vctk_gap_", dir="/dev/shm") as td:
        wd = Path(td)
        # Render 3 synthetic arms on the exact 200 VCTK texts
        daemon = ChimeraDaemon(bin_path=bin_path, jobs=16)
        try:
            daemon.render_batch(
                items, wd / "RouteA_v6_p3", disable_cavity=True,
                profile_male=cfg.get("profile_male"), profile_female=cfg.get("profile_female"),
                v2_male=cfg.get("v2_male"), v2_female=cfg.get("v2_female"),
            )
            pf = extract_plan_features_daemon(daemon, items, cfg)
            net3 = load_p2_motor(ckpt_v3, device=dev)
            ck3 = torch.load(str(ckpt_v3), map_location="cpu", weights_only=False)
            trs3 = predict_motor_tracks(net3, pf, device=dev, alpha=1.0, alpha_m=float(ck3["best_alpha_m"]), alpha_f=float(ck3["best_alpha_f"]))
            render_with_motor_daemon(daemon, items, trs3, wd / "RouteA_v6_p4_P2v3", cfg)
            daemon.render_batch(items, wd / "B_ref_chcv0008", disable_cavity=False)
        finally:
            daemon.close()

        arm_paths = {
            "Real_VCTK48": [Path(it["real_flac"]) for it in items],
            "B_ref_chcv0008": [wd / "B_ref_chcv0008" / (it["id"] + ".wav") for it in items],
            "RouteA_v6_p3": [wd / "RouteA_v6_p3" / (it["id"] + ".wav") for it in items],
            "RouteA_v6_p4_P2v3": [wd / "RouteA_v6_p4_P2v3" / (it["id"] + ".wav") for it in items],
        }

        for arm_name, paths in arm_paths.items():
            with ProcessPoolExecutor(max_workers=16) as ex:
                feats = list(ex.map(analyze_one_wav, [str(p) for p in paths]))
            if arm_name == "Real_VCTK48":
                real_durs = [f["dur_s"] if f else 0.0 for f in feats]
            # UTMOSv2 + Whisper WER
            ut_list = scorer.utmos.score_paths(paths) if hasattr(scorer, "utmos") and hasattr(scorer.utmos, "score_paths") else None
            if ut_list is None:
                from fast_gpu_scorer import FastGPUScorer
                fsc = FastGPUScorer(device="cuda:0", need_whisper=False, batch_size=24)
                ut_list = fsc.score_utmos_paths(paths)
                del fsc
            errs_list = []
            words_list = []
            for it, wp in zip(items, paths):
                wh = scorer.score_whisper(wp, it["text"])
                errs_list.append(int(wh["errs"]))
                words_list.append(int(wh["n_words"]))
            v5_rows = score_v5_per_head(disc_v5, wavlm7, cal5, paths, dev)
            z4_rows = [r["z_gan"] for r in d4.score_paths(paths, full_coverage=True)]

            row: dict[str, Any] = {}
            for g, idxs in [("all", list(range(len(items)))), ("male", bm), ("female", bf)]:
                sub_feats = [feats[i] for i in idxs]
                sub_rd = [real_durs[i] for i in idxs] if (real_durs is not None and arm_name != "Real_VCTK48") else None
                agg = aggregate_prosody(sub_feats, ref_durs=sub_rd)
                agg["utmosv2"] = round(float(np.mean([ut_list[i] for i in idxs])), 4)
                e = sum(errs_list[i] for i in idxs)
                w = sum(words_list[i] for i in idxs)
                agg["wer"] = round(e / max(1, w), 5)
                agg["z5"] = round(float(np.mean([v5_rows[i]["z5"] for i in idxs])), 4)
                agg["z5_mpd"] = round(float(np.mean([v5_rows[i]["mpd"] for i in idxs])), 4)
                agg["z5_mrd24"] = round(float(np.mean([v5_rows[i]["mrd24"] for i in idxs])), 4)
                agg["z5_mrd48"] = round(float(np.mean([v5_rows[i]["mrd48"] for i in idxs])), 4)
                agg["z5_ssl"] = round(float(np.mean([v5_rows[i]["ssl"] for i in idxs])), 4)
                agg["z4_unseen"] = round(float(np.mean([z4_rows[i] for i in idxs])), 4)
                row[g] = agg
            results[arm_name] = row
            print("\n=== %s ===" % arm_name, flush=True)
            for g in ("male", "female"):
                d = row[g]
                dr = d.get("dur_ratio_vs_real", 1.0)
                print(
                    "  [%s] UV2=%.3f WER=%.2f%% z5=%+.3f(mpd=%+.2f,m24=%+.2f,m48=%+.2f,ssl=%+.2f) z4=%+.3f | "
                    "dur=%.2fs(x%.2f) pause=%.2f(%.1f%%) isl=%.2fs(cv=%.2f) | "
                    "f0=%.0fHz(std=%.2fst,rng=%.2fst,sl=%.2f,|df0|=%.2f) | rms_rng=%.1fdB mod2_6=%.3f flut=%.4f tilt=%.1f" % (
                        g[0].upper(), d["utmosv2"], 100 * d["wer"], d["z5"], d["z5_mpd"], d["z5_mrd24"], d["z5_mrd48"], d["z5_ssl"], d["z4_unseen"],
                        d["dur_s"], dr, d["n_pauses"], 100 * d["pause_share"], d["isl_mean_s"], d["isl_cv"],
                        d["f0_med_hz"], d["f0_std_st"], d["f0_rng_st"], d["f0_slope_st_s"], d["df0_st_10ms"],
                        d["rms_p90_p10_db"], d["mod_2_6_share"], d["am_flutter"], d["tilt_db"],
                    ),
                    flush=True,
                )

    print("\n=== DEV48 ProsodyConfig Probe (testing has_full_prosody override) ===", flush=True)
    pros_probe = probe_prosody_config_dev48(bin_path, cfg, dev, scorer, disc_v5, wavlm7, cal5, d4)

    out_path = Path("/workspace/ut-phys/runs/prephonation_gap_audit.json")
    out_path.write_text(json.dumps({
        "vctk200": results,
        "dev48_prosody_probe": pros_probe,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }, indent=2) + "\n")
    print("DONE audit_prephonation_gap in %.1fs -> %s" % (time.monotonic() - t0, out_path), flush=True)


if __name__ == "__main__":
    main()
