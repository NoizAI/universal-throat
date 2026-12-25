#!/usr/bin/env python3
"""Build ~4,500-clip multi-domain F0-gender-matched dataset (`gan_data_v4`) for `disc_v4`.

Disk-safe sequential extraction: unpacks one archive at a time into a temp dir, writes
active-RMS (-23 dBFS) 24 kHz PCM16 WAVs + estimates median F0 (<165 Hz -> male, >=165 Hz -> female),
and immediately removes the temporary extracted folder.

Splits & Domains (strict speaker isolation across restored/unrestored domains):
  train:
    - librittsr_train100     (first half of sorted speaker IDs, up to 1,900 clips)
    - libritts_orig_train100 (disjoint second half of sorted speaker IDs, up to 1,900 clips)
    - ljspeech               (300 clips, independent studio/mic domain)
  val (strictly unseen speakers):
    - libritts_orig_test_clean (200 clips)
    - librittsr_dev_clean      (200 clips from existing /workspace/ut-phys/gan_data/extracted)

Output `manifest_f0.json` is directly consumable by `gan_discriminator.py train --v3-arch --diff-aug`.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import json
import random
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import ChimeraDaemon, REPO
from gan_discriminator import SR, V3_FIXES_DEFAULT, estimate_median_f0, load_24k_file


def _valid_text(text: str) -> bool:
    t = text.strip()
    return 18 <= len(t) <= 150


def _valid_dur(wav_path: Path) -> bool:
    try:
        info = sf.info(str(wav_path))
        dur = info.frames / max(1, info.samplerate)
        return 2.0 <= dur <= 8.0
    except Exception:
        return False


def _collect_libritts(root: Path, spk_filter: set[str] | None, max_clips: int, rng: random.Random) -> tuple[list[tuple[str, str, Path, str]], list[str]]:
    by_spk: dict[str, list[tuple[Path, str]]] = {}
    for wp in sorted(root.rglob("*.wav")):
        spk = wp.parent.parent.name
        if spk_filter is not None and spk not in spk_filter:
            continue
        txt_p = wp.with_suffix(".normalized.txt")
        if not txt_p.exists():
            txt_p = wp.with_suffix(".original.txt")
        if not txt_p.exists():
            continue
        text = txt_p.read_text(encoding="utf-8", errors="ignore").strip()
        if not _valid_text(text):
            continue
        by_spk.setdefault(spk, []).append((wp, text))

    spks = sorted(by_spk.keys())
    rng.shuffle(spks)
    selected: list[tuple[str, str, Path, str]] = []
    # Shuffle within each speaker once and round-robin for balanced speaker coverage
    for spk in spks:
        rng.shuffle(by_spk[spk])
    while len(selected) < max_clips and spks:
        progressed = False
        next_spks = []
        for spk in spks:
            lst = by_spk[spk]
            while lst:
                wp, text = lst.pop()
                if _valid_dur(wp):
                    selected.append((spk, wp.stem, wp, text))
                    progressed = True
                    break
            if lst:
                next_spks.append(spk)
            if len(selected) >= max_clips:
                break
        spks = next_spks
        if not progressed:
            break
    return selected, sorted(by_spk.keys())


def _extract_libritts_archive(
    archive: Path,
    tmp_dir: Path,
    domain: str,
    split: str,
    half: str,
    max_clips: int,
    real_dir: Path,
    rng: random.Random,
    prefix: str,
) -> list[dict[str, Any]]:
    if not archive.exists():
        print(f"[WARN] Archive missing, skipping {domain}: {archive}", flush=True)
        return []
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"[EXTRACT] {domain} <- {archive.name} ...", flush=True)
    try:
        with tarfile.open(str(archive), "r:*") as tf:
            tf.extractall(str(tmp_dir))
        all_spks = sorted({wp.parent.parent.name for wp in tmp_dir.rglob("*.wav")})
        if half == "first":
            spk_filter = set(all_spks[: len(all_spks) // 2])
        elif half == "second":
            spk_filter = set(all_spks[len(all_spks) // 2 :])
        else:
            spk_filter = set(all_spks)
        picked, _ = _collect_libritts(tmp_dir, spk_filter, max_clips, rng)
        rows = _write_real_rows(picked, real_dir, domain, split, prefix)
        print(f"[EXTRACT] {domain}: wrote {len(rows)}/{max_clips} clips across {len({r['speaker'] for r in rows})} spks (half={half}) in {time.monotonic()-t0:.1f}s", flush=True)
        return rows
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _extract_ljspeech(archive: Path, tmp_dir: Path, max_clips: int, real_dir: Path, rng: random.Random) -> list[dict[str, Any]]:
    if not archive.exists():
        print(f"[WARN] Archive missing, skipping ljspeech: {archive}", flush=True)
        return []
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"[EXTRACT] ljspeech <- {archive.name} ...", flush=True)
    try:
        with tarfile.open(str(archive), "r:*") as tf:
            tf.extractall(str(tmp_dir))
        meta_files = list(tmp_dir.rglob("metadata.csv"))
        if not meta_files:
            raise FileNotFoundError(f"metadata.csv not found in {archive}")
        lj_root = meta_files[0].parent
        wavs_dir = lj_root / "wavs"
        cands: list[tuple[str, str, Path, str]] = []
        with meta_files[0].open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f, delimiter="|")
            for rec in reader:
                if len(rec) < 2:
                    continue
                utt_id = rec[0].strip()
                text = (rec[2] if len(rec) >= 3 and rec[2].strip() else rec[1]).strip()
                wp = wavs_dir / f"{utt_id}.wav"
                if wp.exists() and _valid_text(text):
                    cands.append(("ljspeech", utt_id, wp, text))
        rng.shuffle(cands)
        picked: list[tuple[str, str, Path, str]] = []
        for item in cands:
            if _valid_dur(item[2]):
                picked.append(item)
                if len(picked) >= max_clips:
                    break
        rows = _write_real_rows(picked, real_dir, "ljspeech", "train", "lj")
        print(f"[EXTRACT] ljspeech: wrote {len(rows)}/{max_clips} clips in {time.monotonic()-t0:.1f}s", flush=True)
        return rows
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _write_real_rows(
    picked: list[tuple[str, str, Path, str]],
    real_dir: Path,
    domain: str,
    split: str,
    prefix: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (spk, utt_stem, wp, text) in enumerate(picked):
        stem = f"{prefix}_{i:04d}_{spk}"
        out_r = real_dir / f"{stem}.wav"
        x24 = load_24k_file(wp)
        sf.write(str(out_r), x24, SR, subtype="PCM_16")
        f0 = estimate_median_f0(x24, SR)
        rows.append({
            "id": stem,
            "utt_id": utt_stem,
            "domain": domain,
            "canonical_speaker": spk,
            "speaker": f"{domain}:{spk}",
            "text": text,
            "split": split,
            "body": "male" if f0 < 165.0 else "female",
            "real_f0_hz": round(f0, 1),
            "real_wav": str(out_r),
        })
    return rows


def _perturb_from_anchor(anchor: dict[str, Any], body: str, nrng: np.random.Generator) -> tuple[dict[str, float], dict[str, float]]:
    prof = dict(anchor.get(f"profile_{body}", {}))
    v2 = {**dict(anchor.get(f"v2_{body}", {})), **V3_FIXES_DEFAULT}
    def _jit(d: dict[str, float], key: str, lo: float, hi: float, scale: float, default: float) -> None:
        base = float(d.get(key, default))
        d[key] = round(float(np.clip(base + nrng.normal(0.0, scale), lo, hi)), 4)
    _jit(prof, "mucosaR", 0.30, 2.00, 0.25, 0.62)
    _jit(prof, "oralMucosa", 0.0, 0.90, 0.16, 0.32)
    _jit(prof, "zipperWedgeMs", 0.14, 0.54, 0.06, 0.26)
    _jit(prof, "returnFilletMs", 0.03, 0.27, 0.04, 0.09)
    _jit(prof, "openSkew", 0.80, 1.70, 0.14, 1.40)
    _jit(prof, "directivityDb", -4.5, 3.0, 1.0, 0.5)
    _jit(prof, "chestTilt", -0.58, 0.55, 0.16, -0.4)
    _jit(prof, "teethNoiseScale", 0.45, 1.45, 0.18, 1.0)
    _jit(prof, "voicedNoiseScale", 0.45, 1.65, 0.20, 1.1)
    _jit(prof, "thermalLossScale", 0.30, 2.15, 0.30, 1.0)
    _jit(prof, "sheenScale", 0.12, 1.20, 0.15, 0.40 if body == "male" else 0.18)
    _jit(v2, "propWet", 0.03, 0.30, 0.04, 0.15)
    _jit(v2, "propMidDb", -4.5, 2.5, 1.0, -2.5)
    _jit(v2, "propVelvet", 0.0, 1.0, 0.25, 0.0)
    _jit(v2, "thermalLoScale", 0.0, 2.2, 0.45, 0.6)
    _jit(v2, "ventricleArea", 0.0, 0.35, 0.08, 0.0)
    _jit(v2, "sublingualArea", 0.0, 0.38, 0.09, 0.0)
    _jit(v2, "buccalArea", 0.0, 0.38, 0.09, 0.0)
    _jit(v2, "alvBoostScale", 0.35, 1.30, 0.18, 1.0)
    v2["propHpHz"] = round(float(nrng.choice([0.0, 40.0, 80.0, 130.0])), 1)
    return prof, v2


def _render_diverse_fakes(
    rows: list[dict[str, Any]],
    data_dir: Path,
    bin_path: Path,
    jobs_n: int,
    iter3_cfg_path: Path | None,
) -> None:
    fake_dir = data_dir / "fake"
    raw_dir = data_dir / "fake_48k_tmp"
    fake_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    iter1_cfg = json.loads((REPO / "exp_phys/configs/route_a_iter1.json").read_text())
    iter2_cfg = json.loads((REPO / "exp_phys/configs/route_a_iter2_v2gan.json").read_text())
    iter3_cfg = json.loads(iter3_cfg_path.read_text()) if (iter3_cfg_path and iter3_cfg_path.exists()) else iter2_cfg
    print(f"[FAKES] Anchors: iter1 + iter2_v2gan + iter3={'loaded' if iter3_cfg is not iter2_cfg else 'fallback_iter2'}", flush=True)

    nrng = np.random.default_rng(20261225)
    t0 = time.monotonic()
    daemon = ChimeraDaemon(bin_path=bin_path, jobs=jobs_n)
    try:
        chunk_sz = 128
        for off in range(0, len(rows), chunk_sz):
            chunk = rows[off : off + chunk_sz]
            plans = [{"id": r["id"], "text": r["text"], "body": r["body"], "english_speech": True} for r in chunk]
            daemon._call({"cmd": "plan", "plans": plans})
            jobs = []
            for r in chunk:
                body = r["body"]
                u = float(nrng.random())
                j: dict[str, Any] = {"plan_id": r["id"], "stem": r["id"]}
                if u < 0.20:
                    r["fake_mode"] = "b0_stock"
                    j["v2"] = dict(V3_FIXES_DEFAULT)
                elif u < 0.35:
                    r["fake_mode"] = "iter1"
                    j["profile"] = dict(iter1_cfg.get(f"profile_{body}", {}))
                    j["v2"] = {**dict(iter1_cfg.get(f"v2_{body}", {})), **V3_FIXES_DEFAULT}
                elif u < 0.55:
                    r["fake_mode"] = "iter2_v2gan"
                    j["profile"] = dict(iter2_cfg.get(f"profile_{body}", {}))
                    j["v2"] = {**dict(iter2_cfg.get(f"v2_{body}", {})), **V3_FIXES_DEFAULT}
                elif u < 0.80:
                    r["fake_mode"] = "iter3_frontier"
                    j["profile"] = dict(iter3_cfg.get(f"profile_{body}", {}))
                    j["v2"] = {**dict(iter3_cfg.get(f"v2_{body}", {})), **V3_FIXES_DEFAULT}
                else:
                    r["fake_mode"] = "rand56_frontier"
                    anchor = iter3_cfg if nrng.random() < 0.6 else iter2_cfg
                    prof, v2 = _perturb_from_anchor(anchor, body, nrng)
                    j["profile"] = prof
                    j["v2"] = v2
                jobs.append(j)
            daemon._call({"cmd": "render", "out_dir": str(raw_dir), "disable_cavity": True, "no_cavity_spans": False, "jobs": jobs})
            for r in chunk:
                wp48 = raw_dir / f"{r['id']}.wav"
                x24 = load_24k_file(wp48)
                out_f = fake_dir / f"{r['id']}.wav"
                sf.write(str(out_f), x24, SR, subtype="PCM_16")
                r["fake_wav"] = str(out_f)
                wp48.unlink(missing_ok=True)
            done = min(off + chunk_sz, len(rows))
            dt = time.monotonic() - t0
            print(f"[FAKES] {done}/{len(rows)} ({done/max(dt,1e-3):.1f} clips/s, elapsed={dt:.1f}s)", flush=True)
    finally:
        daemon.close()
        shutil.rmtree(raw_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/workspace/ut-phys/gan_data_v4"))
    ap.add_argument("--downloads-dir", type=Path, default=Path("/workspace/ut-phys/gan_data_v4/downloads"))
    ap.add_argument("--devclean-extracted", type=Path, default=Path("/workspace/ut-phys/gan_data/extracted"))
    ap.add_argument("--bin", type=Path, default=Path("/workspace/ut-phys/target/release/chimera_v3"))
    ap.add_argument("--iter3-config", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-fakes", action="store_true")
    args = ap.parse_args()

    real_dir = args.data_dir / "real"
    tmp_dir = args.data_dir / "_extract_tmp"
    real_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    rows: list[dict[str, Any]] = []
    # 1) LibriTTS-R train-clean-100 (first half of speakers -> train)
    rows.extend(_extract_libritts_archive(
        args.downloads_dir / "librittsr_train_clean_100.tar.gz",
        tmp_dir, "librittsr_train100", "train", "first", 1900, real_dir, rng, "lr100"
    ))
    # 2) Original unrestored LibriTTS train-clean-100 (strictly disjoint second half -> train)
    rows.extend(_extract_libritts_archive(
        args.downloads_dir / "libritts_orig_train_clean_100.tar.gz",
        tmp_dir, "libritts_orig_train100", "train", "second", 1900, real_dir, rng, "lo100"
    ))
    # 3) Independent studio domain: LJSpeech-1.1 (300 train clips)
    rows.extend(_extract_ljspeech(
        args.downloads_dir / "LJSpeech-1.1.tar.bz2",
        tmp_dir, 300, real_dir, rng
    ))
    # 4) Val split: strictly unseen speakers from unrestored test-clean (200) + restored dev-clean (200)
    rows.extend(_extract_libritts_archive(
        args.downloads_dir / "libritts_orig_test_clean.tar.gz",
        tmp_dir, "libritts_orig_test_clean", "val", "all", 200, real_dir, rng, "vlo"
    ))
    if args.devclean_extracted.exists():
        picked_dc, _ = _collect_libritts(args.devclean_extracted, None, 200, rng)
        dc_rows = _write_real_rows(picked_dc, real_dir, "librittsr_dev_clean", "val", "vlr")
        print(f"[EXTRACT] librittsr_dev_clean (existing): wrote {len(dc_rows)}/200 val clips across {len({r['speaker'] for r in dc_rows})} spks", flush=True)
        rows.extend(dc_rows)

    assert len(rows) > 0, "No audio extracted! Check downloads directory."

    # Verify zero canonical speaker overlap between train and val (and between restored/unrestored train100)
    tr_canon = {r["canonical_speaker"] for r in rows if r["split"] == "train"}
    va_canon = {r["canonical_speaker"] for r in rows if r["split"] == "val"}
    assert tr_canon.isdisjoint(va_canon), f"Canonical speaker leak! overlap={sorted(tr_canon & va_canon)[:10]}"
    tr_r100 = {r["canonical_speaker"] for r in rows if r["domain"] == "librittsr_train100"}
    tr_o100 = {r["canonical_speaker"] for r in rows if r["domain"] == "libritts_orig_train100"}
    assert tr_r100.isdisjoint(tr_o100), f"train100 cross-domain speaker overlap! {sorted(tr_r100 & tr_o100)[:10]}"

    if not args.skip_fakes:
        _render_diverse_fakes(rows, args.data_dir, args.bin, args.jobs, args.iter3_config)

    manifest_path = args.data_dir / "manifest_f0.json"
    manifest_path.write_text(json.dumps(rows, indent=2) + "\n")
    summary: dict[str, Any] = {
        "total": len(rows),
        "train": sum(1 for r in rows if r["split"] == "train"),
        "val": sum(1 for r in rows if r["split"] == "val"),
        "male": sum(1 for r in rows if r["body"] == "male"),
        "female": sum(1 for r in rows if r["body"] == "female"),
        "n_speakers": len({r["speaker"] for r in rows}),
        "domains": {},
        "fake_modes": {},
    }
    for r in rows:
        d = r["domain"]
        summary["domains"][d] = summary["domains"].get(d, 0) + 1
        fm = r.get("fake_mode", "none")
        summary["fake_modes"][fm] = summary["fake_modes"].get(fm, 0) + 1
    (args.data_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[GAN-V4-DATA] DONE! {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
