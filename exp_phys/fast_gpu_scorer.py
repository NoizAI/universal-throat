#!/usr/bin/env python3
"""Persistent, zero-spawn GPU scorer for deterministic center-crop UTMOSv2 + Whisper WER.

Fixes OpenBLAS/OpenMP 72-thread thrashing and GIL-bound librosa extraction by:
  1. Pinning OMP/OPENBLAS/MKL/NUMEXPR threads to 1 before importing numpy/torch.
  2. Using a persistent spawn ProcessPoolExecutor for parallel CPU mel/SSL preprocessing.
  3. Keeping UTMOSv2._model permanently resident on CUDA and running single-batch forward.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch
from torch.utils.data.dataloader import default_collate

from eval_harness import acoustic_stats, edit_ops, normalize_text

# --- Worker-process globals (initialized once per worker via _init_worker) ---
_W_CFG: Any = None
_W_GET_DATASET: Any = None
_W_ITEM_CLS: Any = None
_W_ORIG_REMOVE_SILENT: Any = None


def _center_crop(y: np.ndarray, length: int) -> np.ndarray:
    if y.shape[0] <= length:
        return y
    start = (y.shape[0] - length) // 2
    return y[start : start + length]


def _patch_utmos_center_crop() -> None:
    import utmosv2.dataset._utils as _ut_u
    import utmosv2.dataset.multi_spec as _ut_ms
    import utmosv2.dataset.ssl as _ut_ssl

    _ut_u.select_random_start = _center_crop
    _ut_ms.select_random_start = _center_crop
    _ut_ssl.select_random_start = _center_crop


def _init_worker(cfg_pickle: Any) -> None:
    global _W_CFG, _W_GET_DATASET, _W_ITEM_CLS, _W_ORIG_REMOVE_SILENT
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    _patch_utmos_center_crop()
    from utmosv2.dataset._schema import DatasetItem
    from utmosv2.utils import get_dataset

    _W_CFG = cfg_pickle
    _W_GET_DATASET = get_dataset
    _W_ITEM_CLS = DatasetItem
    _W_ORIG_REMOVE_SILENT = getattr(_W_CFG.dataset, "remove_silent_section", None)


def _extract_one(arg: tuple[str, str]) -> tuple[Any, ...]:
    path_str, dataset_name = arg
    item = _W_ITEM_CLS(file_path=Path(path_str), dataset_name=dataset_name)
    _W_CFG.dataset.remove_silent_section = False
    try:
        ds = _W_GET_DATASET(_W_CFG, [item], _W_CFG.phase)
        sample = ds[0]
    finally:
        _W_CFG.dataset.remove_silent_section = _W_ORIG_REMOVE_SILENT
    # Convert tensors to numpy for fast pickle-free-overhead transfer back to main process
    out = []
    for t in sample[:-1]:
        out.append(t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t))
    return tuple(out)


class FastGPUScorer:
    def __init__(
        self,
        *,
        device: str = "cuda:0",
        need_whisper: bool = True,
        whisper_device: str = "auto",
        batch_size: int = 32,
        io_procs: int = 10,
    ):
        import utmosv2

        _patch_utmos_center_crop()
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.is_cuda = self.device.startswith("cuda")
        if self.is_cuda:
            torch.cuda.manual_seed_all(42)
        torch.set_num_threads(1)

        self.utmos = utmosv2.create_model(pretrained=True)
        self.utmos._model.eval().to(self.device)
        self._cfg = self.utmos._cfg
        self.batch_size = batch_size
        self.io_procs = io_procs
        self._orig_remove_silent = getattr(self._cfg.dataset, "remove_silent_section", None)

        from utmosv2.dataset._schema import DatasetItem
        from utmosv2.utils import get_dataset

        self._get_dataset = get_dataset
        self._DatasetItem = DatasetItem
        self._pool: ProcessPoolExecutor | None = None
        if io_procs > 1:
            ctx = mp.get_context("spawn")
            self._pool = ProcessPoolExecutor(
                max_workers=io_procs,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(self._cfg,),
            )

        self.whisper = None
        self.whisper_device = "cpu"
        if need_whisper:
            from faster_whisper import WhisperModel

            try_cuda = whisper_device == "cuda" or (whisper_device == "auto" and self.is_cuda)
            if try_cuda:
                try:
                    self.whisper = WhisperModel("small.en", device="cuda", compute_type="float16")
                    self.whisper_device = "cuda"
                except Exception as exc:
                    if whisper_device == "cuda":
                        raise
                    print(f"[FastGPUScorer] Whisper CUDA unavailable ({exc}); fallback CPU int8", flush=True)
            if self.whisper is None:
                self.whisper = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=8)
                self.whisper_device = "cpu"

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    def score_utmos_paths(self, wav_paths: list[Path], predict_dataset: str = "sarulab") -> list[float]:
        if not wav_paths:
            return []
        if self._pool is not None and len(wav_paths) > 1:
            tasks = [(str(p), predict_dataset) for p in wav_paths]
            raw_samples = list(self._pool.map(_extract_one, tasks, chunksize=max(1, len(tasks) // (self.io_procs * 2))))
            samples = [tuple(torch.from_numpy(a) for a in tup) for tup in raw_samples]
        else:
            items = [self._DatasetItem(file_path=Path(p), dataset_name=predict_dataset) for p in wav_paths]
            self._cfg.dataset.remove_silent_section = False
            try:
                ds = self._get_dataset(self._cfg, items, self._cfg.phase)
                samples = [tuple(ds[i][:-1]) for i in range(len(items))]
            finally:
                self._cfg.dataset.remove_silent_section = self._orig_remove_silent

        preds: list[float] = []
        with torch.no_grad():
            for start in range(0, len(samples), self.batch_size):
                chunk = samples[start : start + self.batch_size]
                batch = default_collate(chunk)
                x = [t.to(self.device, non_blocking=True) for t in batch]
                if self.is_cuda:
                    with torch.amp.autocast("cuda"):
                        out = self.utmos._model(*x).squeeze(1)
                else:
                    out = self.utmos._model(*x).squeeze(1)
                preds.extend(float(v) for v in out.float().cpu().numpy().tolist())
        return preds

    def score_utmos_dir(self, wav_dir: Path, items: list[dict[str, Any]]) -> dict[str, float]:
        paths = [wav_dir / f"{it['id']}.wav" for it in items]
        vals = self.score_utmos_paths(paths)
        return {it["id"]: v for it, v in zip(items, vals)}

    def score_whisper(self, wav_path: Path, ref_text: str) -> dict[str, Any]:
        assert self.whisper is not None
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = soxr.resample(audio, sr, 16000).astype(np.float32)
        segs, _ = self.whisper.transcribe(audio, language="en", beam_size=1, vad_filter=False)
        hyp_text = " ".join(s.text.strip() for s in segs).strip()
        ref = normalize_text(ref_text)
        hyp = normalize_text(hyp_text)
        sub, dele, ins = edit_ops(ref, hyp)
        errs = sub + dele + ins
        return {
            "ref": ref_text,
            "hyp": hyp_text,
            "n_words": len(ref),
            "sub": sub,
            "del": dele,
            "ins": ins,
            "errs": errs,
            "wer": round(errs / max(1, len(ref)), 5),
        }

    def score_batch_candidates(
        self,
        wav_paths: list[Path],
        ref_texts: list[str],
        *,
        with_acoustics: bool = False,
    ) -> list[dict[str, Any]]:
        uv2 = self.score_utmos_paths(wav_paths)
        out: list[dict[str, Any]] = []
        for wp, rt, u in zip(wav_paths, ref_texts, uv2):
            rec: dict[str, Any] = {"utmosv2": u}
            if self.whisper is not None:
                rec["whisper"] = self.score_whisper(wp, rt)
            if with_acoustics:
                rec["acoustics"] = acoustic_stats(wp)
            out.append(rec)
        return out


def _self_test() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", type=Path, required=True)
    ap.add_argument("--ref-metrics", type=Path, required=True)
    ap.add_argument("--split", default="dev16")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--io-procs", type=int, default=10)
    args = ap.parse_args()

    panel = json.loads((Path(__file__).resolve().parent / "panel.json").read_text())[args.split]
    ref_items = json.loads(args.ref_metrics.read_text())["splits"][args.split]["items"]
    ref_map = {r["id"]: r["utmosv2"] for r in ref_items}

    scorer = FastGPUScorer(device=args.device, need_whisper=True, batch_size=32, io_procs=args.io_procs)
    try:
        # Warm up workers + CUDA kernels
        _ = scorer.score_utmos_dir(args.wav_dir, panel)
        t0 = time.monotonic()
        s1 = scorer.score_utmos_dir(args.wav_dir, panel)
        t1 = time.monotonic() - t0
        t0 = time.monotonic()
        s2 = scorer.score_utmos_dir(args.wav_dir, panel)
        t2 = time.monotonic() - t0
        t0 = time.monotonic()
        wer_errs = 0
        wer_words = 0
        for it in panel:
            w = scorer.score_whisper(args.wav_dir / f"{it['id']}.wav", it["text"])
            wer_errs += w["errs"]
            wer_words += w["n_words"]
        tw = time.monotonic() - t0

        max_rep = max(abs(s1[k] - s2[k]) for k in s1)
        max_ref = max(abs(s1[k] - ref_map[k]) for k in s1)
        mean_uv2 = sum(s1.values()) / len(s1)
        print(
            f"FAST_SCORER dev={scorer.device} whisper_dev={scorer.whisper_device} io_procs={args.io_procs} "
            f"mean_uv2={mean_uv2:.4f} wer={wer_errs/max(1,wer_words)*100:.2f}% ({wer_errs}/{wer_words}) "
            f"max_diff_repeat={max_rep:.8f} max_diff_vs_ref={max_ref:.6f} "
            f"utmos_p1={t1:.3f}s utmos_p2={t2:.3f}s whisper={tw:.3f}s",
            flush=True,
        )
    finally:
        scorer.close()


if __name__ == "__main__":
    _self_test()
