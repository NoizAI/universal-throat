#!/usr/bin/env python3
"""Extract 1,600 speaker-disjoint 48 kHz studio clips from VCTK DS_10283_3443.zip directly.

Reads the zip central directory without full unzip, filters 1.8s <= dur <= 7.5s native 48 kHz
`mic1.flac` clips, balances Male/Female (~800 M + 800 F), splits strictly speaker-disjoint
(~90 train / ~10 val), saves native 48 kHz FLACs + manifest.json with 8-12 / 12-16 kHz dB shares,
and deletes the raw zip once >= 1,400 clips are verified.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _hf_band_db(x: np.ndarray, sr: int) -> tuple[float, float]:
    if sr < 36000 or x.size < 2048:
        return (-99.0, -99.0)
    win, hop = 2048, 1024
    hann = np.hanning(win)
    n_fr = max(1, (x.size - win) // hop + 1)
    # Stride so long clips stay fast while still representative
    stride = max(1, n_fr // 64)
    idxs = range(0, n_fr, stride)
    frames = np.stack([x[i * hop : i * hop + win] * hann for i in idxs], axis=0)
    pow_sp = np.abs(np.fft.rfft(frames, n=win, axis=1)) ** 2
    fr_e = pow_sp.mean(axis=1)
    act = fr_e > (fr_e.max() * 1e-3)
    if not np.any(act):
        act = np.ones_like(fr_e, dtype=bool)
    psd = pow_sp[act].mean(axis=0)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    tot = float(psd.sum()) + 1e-18
    m_8_12 = (freqs >= 8000.0) & (freqs < 12000.0)
    m_12_16 = (freqs >= 12000.0) & (freqs < 16000.0)
    db_8_12 = float(10.0 * np.log10(float(psd[m_8_12].sum()) / tot + 1e-18))
    db_12_16 = float(10.0 * np.log10(float(psd[m_12_16].sum()) / tot + 1e-18))
    return (round(db_8_12, 2), round(db_12_16, 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", dest="zip_path", type=Path, default=Path("/workspace/ut-phys/vctk48/DS_10283_3443.zip"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/ut-phys/vctk48"))
    ap.add_argument("--target-total", type=int, default=1600)
    ap.add_argument("--val-spks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    assert args.zip_path.exists(), f"Missing {args.zip_path}"

    with zipfile.ZipFile(str(args.zip_path), "r") as zf:
        names = zf.namelist()
        spk_info_name = next((n for n in names if n.endswith("speaker-info.txt")), None)
        assert spk_info_name is not None, "speaker-info.txt not found in zip"
        genders: dict[str, str] = {}
        for ln in zf.read(spk_info_name).decode("utf-8", errors="ignore").splitlines()[1:]:
            parts = ln.split()
            if len(parts) >= 3 and parts[2] in ("M", "F"):
                sid = parts[0] if parts[0].startswith("p") else f"p{parts[0]}"
                genders[sid] = "male" if parts[2] == "M" else "female"

        txt_map: dict[str, str] = {}
        flac_by_spk: dict[str, list[tuple[str, str]]] = defaultdict(list)
        pat_flac = re.compile(r"wav48_silence_trimmed/(p\d+)/(p\d+_\d+)_mic1\.flac$")
        pat_txt = re.compile(r"txt/(p\d+)/(p\d+_\d+)\.txt$")
        for n in names:
            mt = pat_txt.search(n)
            if mt:
                txt_map[mt.group(2)] = n
                continue
            mf = pat_flac.search(n)
            if mf:
                spk, uid = mf.group(1), mf.group(2)
                if spk in genders:
                    flac_by_spk[spk].append((uid, n))

        # Keep only speakers with matching transcripts
        for spk in list(flac_by_spk.keys()):
            pairs = [(uid, p) for uid, p in flac_by_spk[spk] if uid in txt_map]
            if len(pairs) < 5:
                del flac_by_spk[spk]
            else:
                rng.shuffle(pairs)
                flac_by_spk[spk] = pairs

        male_spks = sorted(s for s in flac_by_spk if genders[s] == "male")
        female_spks = sorted(s for s in flac_by_spk if genders[s] == "female")
        rng.shuffle(male_spks)
        rng.shuffle(female_spks)
        n_val_m = args.val_spks // 2
        n_val_f = args.val_spks - n_val_m
        val_spks = set(male_spks[:n_val_m] + female_spks[:n_val_f])
        train_spks = set(male_spks[n_val_m:] + female_spks[n_val_f:])
        assert len(val_spks & train_spks) == 0, "Speaker overlap!"

        print(
            f"[VCTK48] Indexed {len(male_spks)}M + {len(female_spks)}F speakers "
            f"(val={len(val_spks)}, train={len(train_spks)}); target={args.target_total}",
            flush=True,
        )

        # Round-robin balanced sampling: ~800 M + ~800 F, split roughly 1400 train / 200 val
        target_half = args.target_total // 2
        target_val_half = max(20, (200 // 2))
        quotas = {
            ("male", "train"): target_half - target_val_half,
            ("female", "train"): target_half - target_val_half,
            ("male", "val"): target_val_half,
            ("female", "val"): target_val_half,
        }
        counts: dict[tuple[str, str], int] = defaultdict(int)
        manifest: list[dict[str, Any]] = []
        for split in ("train", "val"):
            (args.out_dir / "real" / split).mkdir(parents=True, exist_ok=True)

        spk_order = {
            ("male", "train"): [s for s in male_spks if s in train_spks],
            ("female", "train"): [s for s in female_spks if s in train_spks],
            ("male", "val"): [s for s in male_spks if s in val_spks],
            ("female", "val"): [s for s in female_spks if s in val_spks],
        }
        cursors: dict[str, int] = defaultdict(int)

        for key, q in quotas.items():
            gender, split = key
            slist = spk_order[key]
            stalled = 0
            while counts[key] < q and slist and stalled < len(slist) * 2:
                progressed = False
                for spk in slist:
                    if counts[key] >= q:
                        break
                    cands = flac_by_spk[spk]
                    while cursors[spk] < len(cands):
                        uid, fpath = cands[cursors[spk]]
                        cursors[spk] += 1
                        txt = zf.read(txt_map[uid]).decode("utf-8", errors="ignore").strip()
                        txt = " ".join(txt.split())
                        if len(txt) < 12 or len(txt) > 220:
                            continue
                        raw = zf.read(fpath)
                        try:
                            info = sf.info(io.BytesIO(raw))
                        except Exception:
                            continue
                        if info.samplerate < 44100 or not (1.8 <= info.duration <= 7.5):
                            continue
                        x, sr = sf.read(io.BytesIO(raw), dtype="float32")
                        if x.ndim > 1:
                            x = x.mean(axis=1)
                        if x.size < int(1.8 * sr) or not np.all(np.isfinite(x)):
                            continue
                        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
                        if rms < 1e-4:
                            continue
                        db_8_12, db_12_16 = _hf_band_db(x, sr)
                        out_p = args.out_dir / "real" / split / f"{uid}.flac"
                        out_p.write_bytes(raw)
                        manifest.append({
                            "id": uid,
                            "speaker": spk,
                            "gender": gender,
                            "split": split,
                            "text": txt,
                            "sr": int(sr),
                            "dur_s": round(float(info.duration), 3),
                            "real_flac": str(out_p),
                            "db_8k_12k": db_8_12,
                            "db_12k_16k": db_12_16,
                        })
                        counts[key] += 1
                        progressed = True
                        break
                stalled = 0 if progressed else stalled + 1
                if len(manifest) % 200 == 0 and manifest:
                    print(f"[VCTK48] extracted {len(manifest)}/{args.target_total} ({time.monotonic()-t0:.1f}s)", flush=True)

    tr_s = {r["speaker"] for r in manifest if r["split"] == "train"}
    va_s = {r["speaker"] for r in manifest if r["split"] == "val"}
    assert len(tr_s & va_s) == 0, f"Speaker leakage: {tr_s & va_s}"
    assert len(manifest) >= 1400, f"Too few clips extracted: {len(manifest)}"

    m_path = args.out_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {
        "total": len(manifest),
        "train": sum(1 for r in manifest if r["split"] == "train"),
        "val": sum(1 for r in manifest if r["split"] == "val"),
        "male": sum(1 for r in manifest if r["gender"] == "male"),
        "female": sum(1 for r in manifest if r["gender"] == "female"),
        "train_spks": len(tr_s),
        "val_spks": len(va_s),
        "overlap_spks": len(tr_s & va_s),
        "male_db_8_12": round(float(np.mean([r["db_8k_12k"] for r in manifest if r["gender"] == "male"])), 2),
        "male_db_12_16": round(float(np.mean([r["db_12k_16k"] for r in manifest if r["gender"] == "male"])), 2),
        "female_db_8_12": round(float(np.mean([r["db_8k_12k"] for r in manifest if r["gender"] == "female"])), 2),
        "female_db_12_16": round(float(np.mean([r["db_12k_16k"] for r in manifest if r["gender"] == "female"])), 2),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[VCTK48-DONE]", json.dumps(summary), flush=True)
    if not args.keep_zip and args.zip_path.exists():
        args.zip_path.unlink()
        print(f"[VCTK48] Deleted raw zip {args.zip_path}", flush=True)


if __name__ == "__main__":
    main()
