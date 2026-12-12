#!/usr/bin/env python3
"""~30s 6-Speaker Clean + 2-Wild Canary Evaluator for 100x-Faster Voice Clone Iteration.

Compares cloning strategies on 6 maximally diverse unseen speakers:
  ML (83 Hz deep bass), MH (148 Hz bright tenor), libri_00m (warm male),
  libri_30f (expressive female), tsp_FB (clear female), tsp_FC (234 Hz soprano)
plus 2 wild cases (wild_phone_ML, wild_rev_30f) on 2 completely disjoint held-out sentences @ 48 kHz.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from clone_voice import DEFAULT_CONFORMER, PersistentRenderDaemon
from tts_losses import ModernTTSLossEngine, PersistentUTMOS, load_mono
from wild_clone import analyze_wild_acoustics, preprocess_wild_audio, wild_clone_voice

TEST_SENTENCES = (
    "Every sound here is air moving through a throat, shaped by the tongue and lips.",
    "The bright clear river runs swiftly over the smooth stones.",
)

CANARY_CLEAN = [
    ("tsp_ML", "male"),
    ("tsp_MH", "male"),
    ("libri_00m", "male"),
    ("libri_30f", "female"),
    ("tsp_FB", "female"),
    ("tsp_FC", "female"),
]
CANARY_WILD = [
    ("wild_phone_ML", "male"),
    ("wild_rev_30f", "female"),
]


def eval_canary(mode: str, *, include_wild: bool = True, jobs: int = 12, extra_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    in_dir = REPO_ROOT / "out/hill/wild-clone-ab/audio/input"
    chimera_bin = REPO_ROOT / "target/release/chimera"
    v9_enc = REPO_ROOT / "out/hill/voice-clone-v9/encoder_v9.pt"
    v9_surr = REPO_ROOT / "out/hill/voice-clone-v9/surrogate_v9.pt"
    w_enc = REPO_ROOT / "out/hill/voice-clone-v9/encoder_v9_wild.pt"
    conf_p = DEFAULT_CONFORMER if DEFAULT_CONFORMER.exists() else None

    loss_eng = ModernTTSLossEngine(load_wavlm_layers=False)
    utmos_d = PersistentUTMOS()
    d32 = PersistentRenderDaemon(chimera_bin, num_jobs=jobs, fs=24000, conformer_path=conf_p)
    d48 = PersistentRenderDaemon(chimera_bin, num_jobs=min(jobs, 8), fs=48000, conformer_path=conf_p)

    cases = list(CANARY_CLEAN) + (list(CANARY_WILD) if include_wild else [])
    t_all = time.time()
    try:
        d48.plan([
            {"id": f"ev_{s}_{si}", "text": txt, "body": s, "tail": 0.15}
            for s in ("male", "female")
            for si, txt in enumerate(TEST_SENTENCES)
        ])

        targets: dict[str, Any] = {}
        results: dict[str, dict[str, Any]] = {}
        sim_o_embs: dict[str, np.ndarray] = {}
        ec2_embs: dict[str, np.ndarray] = {}
        sv_embs: dict[str, np.ndarray] = {}

        with tempfile.TemporaryDirectory(prefix="chimera_canary_") as td:
            td_p = Path(td)
            for cid, sex in cases:
                enr = in_dir / f"{cid}.wav"
                ref = in_dir / f"{cid}_cleanref.wav"
                targets[cid] = loss_eng.prepare_target(cid, ref, "", sex_hint=sex)
                kw = dict(extra_kwargs or {})
                prof, diag = wild_clone_voice(
                    enr, loss_eng, chimera_bin, mode=mode, name=cid,
                    enc_ckpt_path=v9_enc, surr_ckpt_path=v9_surr, wild_enc_path=w_enc,
                    daemon=d32, utmos_scorer=utmos_d, conformer_path=conf_p,
                    **kw,
                )
                s_det = str(diag["sex"])
                d48.render(td_p, [{"stem": f"{cid}_s{si}", "plan_id": f"ev_{s_det}_{si}", "profile": prof} for si in (0, 1)])
                ws = [td_p / f"{cid}_s0.wav", td_p / f"{cid}_s1.wav"]
                _, w16, l16, w16_r, l16_r = loss_eng._prep_batch_gpu(ws)
                sv, _, _ = loss_eng._wavlm_forward_gpu(w16, l16, need_sv=True, need_l13=False)
                ec2 = loss_eng._ecapa2_forward_gpu(w16, l16)
                sim_o = loss_eng._sim_o_forward_gpu(w16_r if w16_r is not None else w16, l16_r if l16_r is not None else l16)
                utmos_d.submit_wavs(ws)
                u_sc = float(np.mean(utmos_d.collect_scores()))
                sv_m = sv.mean(0); sv_m /= max(float(np.linalg.norm(sv_m)), 1e-8)
                ec2_m = ec2.mean(0); ec2_m /= max(float(np.linalg.norm(ec2_m)), 1e-8)
                sim_o_m = sim_o.mean(0) if sim_o is not None else np.zeros(256, dtype=np.float32)
                sim_o_m /= max(float(np.linalg.norm(sim_o_m)), 1e-8)
                sim_o_embs[cid] = sim_o_m
                ec2_embs[cid] = ec2_m
                sv_embs[cid] = sv_m
                sim_o_cos = float(sim_o_m @ targets[cid].sim_o_emb_raw) if (sim_o is not None and targets[cid].sim_o_emb_raw is not None) else 0.0
                ec2_cos = float(ec2_m @ targets[cid].ecapa2_emb_cm)
                sv_cos = float(sv_m @ targets[cid].sv_emb_cm)
                results[cid] = {
                    "sex_ok": int(s_det == sex),
                    "sim_o": round(sim_o_cos, 4),
                    "ec2": round(ec2_cos, 4),
                    "sv": round(sv_cos, 4),
                    "utmos": round(u_sc, 3),
                    "sec": float(diag["elapsedSec"]),
                    "base": prof.get("base"),
                    "has_ps": bool(prof.get("phoneShift")),
                }
                print(
                    f"  {cid:14s} ({diag['elapsedSec']:4.1f}s) | SIM-o={sim_o_cos:+.4f} EC2={ec2_cos:+.4f} SV={sv_cos:.4f} UTM={u_sc:.3f} "
                    f"| base={str(prof.get('base')):26s} ps={int(bool(prof.get('phoneShift')))}",
                    flush=True,
                )

        # 6-way clean Top-1 speaker ID
        clean_ids = [c for c, _ in CANARY_CLEAN]
        hits_sim = hits_ec2 = hits_sv = 0
        margins_sim = []
        for cid in clean_ids:
            so_sc = {o: float(sim_o_embs[cid] @ targets[o].sim_o_emb_raw) for o in clean_ids}
            top_so = max(so_sc, key=lambda o: so_sc[o])
            margins_sim.append(so_sc[cid] - max(v for o, v in so_sc.items() if o != cid))
            top_e = max(clean_ids, key=lambda o: float(ec2_embs[cid] @ targets[o].ecapa2_emb_cm))
            top_s = max(clean_ids, key=lambda o: float(sv_embs[cid] @ targets[o].sv_emb_cm))
            hits_sim += int(top_so == cid)
            hits_ec2 += int(top_e == cid)
            hits_sv += int(top_s == cid)

        c_sim = float(np.mean([results[c]["sim_o"] for c in clean_ids]))
        c_mrg = float(np.mean(margins_sim))
        c_ec2 = float(np.mean([results[c]["ec2"] for c in clean_ids]))
        c_sv = float(np.mean([results[c]["sv"] for c in clean_ids]))
        c_utm = float(np.mean([results[c]["utmos"] for c in clean_ids]))
        c_sec = float(np.mean([results[c]["sec"] for c in clean_ids]))
        print(
            f"\nCLEAN-6 ({mode}): SIM-o={c_sim:.4f} (ID={100*hits_sim/len(clean_ids):.1f}%, mrg={c_mrg:+.4f})  "
            f"EC2={c_ec2:.4f} (ID={100*hits_ec2/len(clean_ids):.1f}%)  UTMOS={c_utm:.3f}  mean={c_sec:.1f}s (wall {time.time()-t_all:.1f}s)"
        )
        if include_wild:
            w_ids = [c for c, _ in CANARY_WILD]
            w_sim = float(np.mean([results[c]["sim_o"] for c in w_ids]))
            w_ec2 = float(np.mean([results[c]["ec2"] for c in w_ids]))
            w_sv = float(np.mean([results[c]["sv"] for c in w_ids]))
            w_utm = float(np.mean([results[c]["utmos"] for c in w_ids]))
            print(f"WILD-2  ({mode}): SIM-o={w_sim:.4f}  EC2={w_ec2:.4f}  SV={w_sv:.4f}  UTMOS={w_utm:.3f}")
        return {"clean6": {"sim_o": c_sim, "id_sim": 100 * hits_sim / len(clean_ids), "margin_sim": c_mrg, "ec2": c_ec2, "sv": c_sv, "id_ec2": 100 * hits_ec2 / len(clean_ids), "utmos": c_utm, "sec": c_sec}, "per_case": results}
    finally:
        d32.close(); d48.close(); utmos_d.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="refine", choices=["fast", "refine"])
    ap.add_argument("--no-wild", action="store_true")
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    eval_canary(args.mode, include_wild=not args.no_wild, jobs=args.jobs)
