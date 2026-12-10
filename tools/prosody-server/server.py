#!/usr/bin/env python3
"""Local GPU G384 Neural Prosody & Phrasing Server for CHIMERA GUI (http://127.0.0.1:8766).
Runs Kokoro PL-BERT (768-dim) + G384 (12.8M GatedPLBertConformerNet + 7-Ch Vowel HeadArt4Extra +
Zero-Auto-Cut Neural Phrasing HeadPause) on CUDA (~10-15 ms/utt)!

Endpoints:
  GET  /health   -> {"ok": true, "model": ..., "has_7ch": bool, "has_pause": bool}
  POST /rephrase -> punctuation-only phrases -> G384 HeadPause neural breaks & pause durations
  POST /prosody  -> planned base segments + 10 ms f0Frames -> {f0Knots, f0Strength, segSplines, endBr}
  POST /reload   -> hot-reload latest checkpoint (e.g. after Round 6 finishes)
"""
import argparse, json, math, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import torch

sys.path.insert(0, "/tmp/bline_eval")
import bon_dpo_r4 as br4
import eval_conformer_stage1 as ecs
import eval_plbert_stage1 as eps
import featurizer as fz
import plbert_embed as pe
import train_c256_plb_studio as tcps
import train_g384_head_pause as tghp
import train_son8ch_heads as ts8

DEFAULT_CKPTS = [
    "/tmp/bline_eval/gplb384_r7_b6a/gplb384_r7_b6a_pause.pt",
]
DEFAULT_CKPT2S = [
    "/tmp/bline_eval/gplb512_r6_b6a/gplb512_r6_b6a_swa.pt",
]


def pick_checkpoint(explicit: str = "") -> str:
    if explicit and os.path.exists(explicit):
        return explicit
    for p in DEFAULT_CKPTS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"No G384 checkpoint found in {DEFAULT_CKPTS}")


def camel_phrases_to_internal(phrases_js):
    out = []
    for p in phrases_js:
        segs = []
        for s in p.get("segments", []):
            segs.append({
                "ipa": s["ipa"],
                "stress": s.get("stress"),
                "wordEnd": bool(s.get("wordEnd", s.get("word_end", False))),
                "pitchRole": int(s.get("pitchRole", s.get("pitch_role", 0)) or 0),
                "dur": s.get("dur"),
            })
        tone_raw = str(p.get("intonation", "statement")).lower()
        tone_map = {
            "statement": "Statement",
            "continuation": "Continuation",
            "flat": "Flat",
            "question": "Question",
            "alternative": "Alternative",
            "exclamation": "Exclamation",
        }
        out.append({
            "intonation": tone_map.get(tone_raw, "Statement"),
            "pause": float(p.get("pause", 0.30)),
            "words": list(p.get("words", [])),
            "segments": segs,
        })
    return out


class G384Engine:
    def __init__(self, ckpt_path: str = "", ckpt2_path: str = "", device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.plb = pe.PLBertExtractor(str(self.device))
        self.ckpt_path = ""
        self.ckpt2_path = ""
        self.model = None
        self.head_ex = None
        self.head_pause = None
        self.model2 = None
        self.head_ex2 = None
        # b6a911f calibrated defaults + zero-mean vowel duration contrast (RHY_ZM_V35)
        self.cfg = dict(
            a_macro=0.78, macro_sigma=0.26, a_f0=0.58, a_f0_str=0.34,
            slope_gain=0.66, f0_gain=1.16, post_ac_gain=1.10,
            a_dur_zm=0.35,
            a_art=0.25, dc_3=0.15, g_ex=0.18, dc_ex=0.15, end_br=0.84,
            unpunct_break_prob=0.58, unpunct_break_dur=0.065,
        )
        self.load(ckpt_path, ckpt2_path)
        self._warmup()

    def _warmup(self):
        try:
            with self.lock, torch.inference_mode():
                c_t = torch.zeros((1, 8, 6), dtype=torch.long, device=self.device)
                k_t = torch.zeros((1, 8, 24), dtype=torch.float32, device=self.device)
                pl_t = torch.zeros((1, 8, 768), dtype=torch.float32, device=self.device)
                ln = torch.tensor([8])
                h = ts8.extract_frozen_h(self.model, c_t, k_t, pl_t, ln, True)
                _ = self.model.head_f0(h)
                if self.head_ex is not None: _ = self.head_ex(h)
                if self.head_pause is not None: _ = self.head_pause(h)
                if self.model2 is not None:
                    h2 = ts8.extract_frozen_h(self.model2, c_t, k_t, pl_t, ln, True)
                    _ = self.model2.head_f0(h2)
                    if self.head_ex2 is not None: _ = self.head_ex2(h2)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        except Exception:
            pass

    def load(self, explicit: str = "", explicit2: str = ""):
        path = pick_checkpoint(explicit)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = tcps.GatedPLBertConformerNet(
            d_model=ck["d_model"], n_blocks=ck["blocks"], dropout=0.0
        ).to(self.device).eval()
        model.load_state_dict(ck["state_dict"])
        head_ex = None
        if "head_art4_extra" in ck:
            head_ex = br4.HeadArt4Extra(ck["d_model"]).to(self.device).eval()
            head_ex.load_state_dict(ck["head_art4_extra"])
        head_pause = None
        if "head_pause" in ck:
            head_pause = tghp.HeadPause(ck["d_model"]).to(self.device).eval()
            head_pause.load_state_dict(ck["head_pause"])

        path2, model2, head_ex2 = "", None, None
        cand2 = explicit2 if (explicit2 and explicit2 != "none") else (
            next((p for p in DEFAULT_CKPT2S if os.path.exists(p)), "") if explicit2 != "none" else ""
        )
        if cand2 and os.path.exists(cand2):
            ck2 = torch.load(cand2, map_location="cpu", weights_only=False)
            model2 = tcps.GatedPLBertConformerNet(
                d_model=ck2["d_model"], n_blocks=ck2["blocks"], dropout=0.0
            ).to(self.device).eval()
            model2.load_state_dict(ck2["state_dict"])
            if "head_art4_extra" in ck2:
                head_ex2 = br4.HeadArt4Extra(ck2["d_model"]).to(self.device).eval()
                head_ex2.load_state_dict(ck2["head_art4_extra"])
            path2 = cand2

        with self.lock:
            self.ckpt_path = path
            self.ckpt2_path = path2
            self.model = model
            self.head_ex = head_ex
            self.head_pause = head_pause
            self.model2 = model2
            self.head_ex2 = head_ex2
        print(
            f"[G384 Server] Loaded {os.path.basename(path)}"
            + (f" + {os.path.basename(path2)} (Dual-Scale Ensemble)" if path2 else "")
            + f" on {self.device} (7ch={head_ex is not None}, pause={head_pause is not None})",
            flush=True,
        )

    def model_label(self) -> str:
        base = os.path.basename(self.ckpt_path)
        return f"{base}+{os.path.basename(self.ckpt2_path)}" if self.ckpt2_path else base

    def _infer(self, pj, body_female: bool, need_ensemble: bool = True):
        sfl = ecs.plan_to_segs_flat(pj)
        if not sfl:
            return sfl, None, None, None, None
        cat, cont = fz.encode_utterance(sfl, pj["phrases"], body_female, with_pos=True)
        emb = self.plb.extract_batch([(sfl, pj["phrases"])], batch_size=1)[0].astype(np.float32)
        with self.lock, torch.inference_mode():
            c_t = torch.from_numpy(cat).unsqueeze(0).to(self.device)
            k_t = torch.from_numpy(cont).unsqueeze(0).to(self.device)
            pl_t = torch.from_numpy(emb).unsqueeze(0).to(self.device)
            ln = torch.tensor([len(cat)])
            h = ts8.extract_frozen_h(self.model, c_t, k_t, pl_t, ln, True)
            pr17 = torch.cat([
                self.model.head_f0(h), self.model.head_dur(h),
                0.20 * torch.tanh(self.model.head_br(h)),
                0.38 * torch.tanh(self.model.head_art(h)),
            ], dim=-1)[0].cpu().numpy()
            ex12 = self.head_ex(h)[0].cpu().numpy() if self.head_ex is not None else None
            if self.head_pause is not None:
                logit, dur = self.head_pause(h)
                p_prob = torch.sigmoid(logit)[0].cpu().numpy()
                p_dur = (torch.sigmoid(logit) * dur)[0].cpu().numpy()
            else:
                p_prob, p_dur = None, None
            if need_ensemble and self.model2 is not None:
                h2 = ts8.extract_frozen_h(self.model2, c_t, k_t, pl_t, ln, True)
                pr17_2 = torch.cat([
                    self.model2.head_f0(h2), self.model2.head_dur(h2),
                    0.20 * torch.tanh(self.model2.head_br(h2)),
                    0.38 * torch.tanh(self.model2.head_art(h2)),
                ], dim=-1)[0].cpu().numpy()
                pr17 = 0.5 * pr17 + 0.5 * pr17_2
                if ex12 is not None and self.head_ex2 is not None:
                    ex12 = 0.5 * ex12 + 0.5 * self.head_ex2(h2)[0].cpu().numpy()
        return sfl, pr17, ex12, p_prob, p_dur

    def rephrase(self, req: dict) -> dict:
        t0 = time.time()
        phrases_js = req.get("phrases", [])
        if not phrases_js:
            return {"phrases": phrases_js, "ms": 0.0}
        if self.head_pause is None:
            return {"phrases": phrases_js, "ms": round((time.time() - t0) * 1000.0, 1), "usedPause": False}

        pj = {
            "phrases": camel_phrases_to_internal(phrases_js),
            "segments": req.get("planSegments", []),
            "f0Frames": req.get("f0Frames", []),
            "end": float(req.get("planEnd", 0.0)),
            "f0": float(req.get("f0", 84.5)),
        }
        is_fem = bool(req.get("female", False))
        sfl, _, _, p_prob, p_dur = self._infer(pj, is_fem, need_ensemble=False)
        if p_prob is None or not sfl:
            return {"phrases": phrases_js, "ms": round((time.time() - t0) * 1000.0, 1), "usedPause": False}

        # Map each phrase's segment indices in sfl (Neural HeadPause v3.5:
        # keep explicit punctuation pauses intact; guard questions/alternatives/exclamations;
        # Tier-1 audible Continuation pauses + Tier-2 balanced Flat prosodic junctures with
        # recursive splitting for >= 10-word unpunctuated chunks, never isolating a 1-word tail!)
        new_phrases = []
        offset = 0
        p_thr = self.cfg["unpunct_break_prob"]
        d_thr = self.cfg["unpunct_break_dur"]
        p_flat = 0.020
        p_light = 0.25

        for p_js in phrases_js:
            segs_js = p_js.get("segments", [])
            words_js = p_js.get("words", [])
            n_seg = len(segs_js)
            tone = str(p_js.get("intonation", "statement")).lower()
            orig_pause = float(p_js.get("pause", 0.30))

            word_spans = []  # (seg_start, seg_end_excl, sfl_word_end_idx)
            ws = 0
            for i, s in enumerate(segs_js):
                if s.get("wordEnd") or i == n_seg - 1:
                    word_spans.append((ws, i + 1, offset + i))
                    ws = i + 1
            n_w = len(word_spans)

            if tone in ("question", "alternative", "exclamation") or n_w < 7:
                new_phrases.append(dict(p_js))
                offset += n_seg
                continue

            # Tier-1: high-confidence audible pauses (p >= 0.58, d >= 0.065), min 3 words on each side
            cands_t1 = []
            for wi in range(2, n_w - 3):
                si = word_spans[wi][2]
                if si < len(p_prob):
                    pp = float(p_prob[si])
                    pd = float(p_dur[si])
                    if pp >= p_thr and pd >= d_thr:
                        cands_t1.append((pp * pd, wi + 1, "continuation", round(float(np.clip(pd, 0.06, 0.24)), 3)))
            cands_t1.sort(key=lambda x: x[0], reverse=True)
            splits = []
            for _, w_cut, b_tone, b_pause in cands_t1:
                if all(abs(w_cut - cw) >= 3 for cw, _, _ in splits):
                    splits.append((w_cut, b_tone, b_pause))

            # Tier-2: balance-weighted neural Flat prosodic junctures (0.04s if p >= 0.25 else 0.0s);
            # recurse only on unpunctuated chunks >= 10 words
            def _split_chunk(w0: int, w1: int, depth: int = 0):
                cw = w1 - w0
                if cw < (10 if depth > 0 else 7):
                    return
                min_l = 3
                min_r = 3 if cw >= 10 else 2
                best = None
                for wi in range(w0 + min_l - 1, w1 - min_r):
                    si = word_spans[wi][2]
                    if si < len(p_prob):
                        pp = float(p_prob[si])
                        if pp >= p_flat:
                            frac = ((wi + 1) - w0) / float(cw)
                            score = pp * (1.0 - 0.35 * abs(frac - 0.5))
                            if best is None or score > best[0]:
                                best = (score, wi + 1, pp)
                if best is None and cw >= 10:
                    for wi in range(w0 + min_l - 1, w1 - min_r):
                        si = word_spans[wi][2]
                        pp = float(p_prob[si]) if si < len(p_prob) else 0.0
                        frac = ((wi + 1) - w0) / float(cw)
                        score = (pp + 1e-4) * (1.0 - 0.50 * abs(frac - 0.5))
                        if best is None or score > best[0]:
                            best = (score, wi + 1, pp)
                if best is not None:
                    _, cut, pp = best
                    bp = 0.04 if pp >= p_light else 0.0
                    splits.append((cut, "flat", bp))
                    _split_chunk(w0, cut, depth + 1)
                    _split_chunk(cut, w1, depth + 1)

            splits.sort(key=lambda x: x[0])
            bounds = [0] + [c[0] for c in splits] + [n_w]
            for bi in range(len(bounds) - 1):
                _split_chunk(bounds[bi], bounds[bi + 1], 0)
            splits.sort(key=lambda x: x[0])

            if not splits:
                new_phrases.append(dict(p_js))
            else:
                prev_w = 0
                for cut_w, chunk_tone, br_pause in splits:
                    s_start = word_spans[prev_w][0]
                    s_end = word_spans[cut_w - 1][1]
                    new_phrases.append({
                        "segments": segs_js[s_start:s_end],
                        "intonation": chunk_tone,
                        "pause": br_pause,
                        "words": words_js[prev_w:cut_w] if words_js else [],
                    })
                    prev_w = cut_w
                s_start = word_spans[prev_w][0]
                new_phrases.append({
                    "segments": segs_js[s_start:],
                    "intonation": tone,
                    "pause": orig_pause,
                    "words": words_js[prev_w:] if words_js else [],
                })
            offset += n_seg

        return {
            "phrases": new_phrases,
            "ms": round((time.time() - t0) * 1000.0, 1),
            "usedPause": True,
            "nPhrasesBefore": len(phrases_js),
            "nPhrasesAfter": len(new_phrases),
        }

    def prosody(self, req: dict) -> dict:
        t0 = time.time()
        phrases_js = req.get("phrases", [])
        text = str(req.get("text", ""))
        is_fem = bool(req.get("female", False))
        body = "female" if is_fem else "male"
        pj = {
            "phrases": camel_phrases_to_internal(phrases_js),
            "segments": req.get("planSegments", []),
            "f0Frames": req.get("f0Frames", []),
            "end": float(req.get("planEnd", 0.0)),
            "f0": float(req.get("f0", 168.0 if is_fem else 84.5)),
        }
        has_q = ("?" in text) or any(
            str(p.get("intonation", "")).lower() in ("question", "alternative", "exclamation")
            for p in phrases_js
        )
        n_words = sum(1 for p in phrases_js for s in p.get("segments", []) if s.get("wordEnd"))
        if n_words <= 3 or has_q:
            return {"applied": False, "ms": round((time.time() - t0) * 1000.0, 1)}

        sfl, pr17, ex12, _, _ = self._infer(pj, is_fem)
        if pr17 is None or not sfl:
            return {"applied": False, "ms": round((time.time() - t0) * 1000.0, 1)}

        c = self.cfg
        # Duration-weighted zero-mean vowel rhythm contrast (matches CHCF0002 RHY_ZM_V35:
        # preserves ~1.000x utterance duration and exact consonant durations while improving
        # both UTMOS naturalness and Seed-TTS-Eval EN / Stage 2 WER).
        seg_muls = None
        pj_use = pj
        sfl_use = sfl
        if c.get("a_dur_zm", 0.0) > 1e-6 and pj.get("segments"):
            v_idx = [i for i, s in enumerate(sfl) if s["is_v"] and s["ipa"] not in ("ɾ", "ʔ")]
            if len(v_idx) >= 3:
                w_sum = sum(max(0.02, sfl[i]["base_dur"]) for i in v_idx)
                mean_log = sum(c["a_dur_zm"] * float(pr17[i, 3]) * max(0.02, sfl[i]["base_dur"]) for i in v_idx) / max(1e-6, w_sum)
                seg_muls_cand = []
                for i, s in enumerate(sfl):
                    if s["is_v"] and s["ipa"] not in ("ɾ", "ʔ"):
                        bd = max(0.015, float(s["base_dur"]))
                        dl = float(np.clip(c["a_dur_zm"] * float(pr17[i, 3]) - mean_log, -0.18, 0.22))
                        sc = math.exp(dl)
                        fl = 0.095 if s["diph"] else (0.075 if s["stress"] > 0 else 0.045)
                        sc = max(fl / bd, min(0.230 / bd, sc))
                        m = round(float(np.clip(sc, 0.78, 1.28)), 4)
                    else:
                        m = 1.0
                    seg_muls_cand.append(m)
                    if s["diph"]:
                        seg_muls_cand.append(m)
                if len(seg_muls_cand) == len(pj["segments"]) and any(abs(m - 1.0) > 1e-6 for m in seg_muls_cand):
                    seg_muls = seg_muls_cand
                    # Mirror Rust `apply_plan_time_warp` so F0 knots land on the warped timeline
                    segs = pj["segments"]
                    old_t = [0.0]; new_t = [0.0]
                    cur_o = 0.0; cur_n = 0.0
                    for idx_s, s in enumerate(segs):
                        ms = max(0.5, min(2.0, float(seg_muls[idx_s])))
                        st0 = max(float(s["t0"]), cur_o)
                        if st0 > cur_o + 1e-9:
                            cur_n += st0 - cur_o; cur_o = st0
                            old_t.append(cur_o); new_t.append(cur_n)
                        st1 = max(float(s["t1"]), st0)
                        if st1 > cur_o + 1e-9:
                            cur_n += (st1 - cur_o) * ms; cur_o = st1
                            old_t.append(cur_o); new_t.append(cur_n)
                    end_o = float(pj["end"])
                    if end_o > cur_o + 1e-9:
                        cur_n += end_o - cur_o; cur_o = end_o
                        old_t.append(cur_o); new_t.append(cur_n)
                    oa = np.array(old_t, dtype=np.float64); na = np.array(new_t, dtype=np.float64)
                    def _map_t(tv: float) -> float:
                        if tv <= oa[0]: return float(na[0])
                        if tv >= oa[-1]: return float(na[-1] + (tv - oa[-1]))
                        return float(np.interp(tv, oa, na))
                    def _inv_t(tn: float) -> float:
                        if tn <= na[0]: return float(oa[0])
                        if tn >= na[-1]: return float(oa[-1] + (tn - na[-1]))
                        return float(np.interp(tn, na, oa))
                    w_segs = [{**s, "t0": _map_t(float(s["t0"])), "t1": _map_t(float(s["t1"]))} for s in segs]
                    w_end = _map_t(end_o)
                    old_f0 = pj["f0Frames"]
                    w_f0 = [old_f0[max(0, min(len(old_f0) - 1, int(round(_inv_t(k * 0.01) * 100.0))))] for k in range(int(math.ceil(w_end * 100.0)) + 1)] if old_f0 else []
                    pj_use = {**pj, "segments": w_segs, "f0Frames": w_f0, "end": w_end}
                    sfl_use = ecs.plan_to_segs_flat(pj_use)

        ns = argparse.Namespace(
            a_macro=c["a_macro"], macro_sigma=c["macro_sigma"],
            a_f0=c["a_f0"], a_f0_str=c["a_f0_str"], a_f0_f=None,
            slope_gain=c["slope_gain"], slope_gain_f=None,
            f0_gain=c["f0_gain"], f0_gain_f=None,
            post_ac_gain=c["post_ac_gain"], post_ac_gain_f=None,
            q1_cap_m=0.0, q1_cap_f=0.0, f0_replace=True, f0_strength=4.0, f0_dt=0.010, hp_ms=0.0,
            no_f0_smooth=False, crisp_f0=False,
            a_dur=0.0, v_tempo=1.0, u_tempo=1.0, protect_stressed=True, vowels_only_dur=False,
            a_br=0.0, br_col=4, a_art=0.0, art_no_lip=True,
            son4ch=False, a_son=0.0, a_lipap=0.0, dur_scale_art=False,
            g_tbx=1.0, g_tby=1.0, g_jaw=1.0, dc_keep=0.0, f0_shift=0.0,
            res_v2v=0.0, v2v_asym=False, lip_rnd=0.0, end_br=c["end_br"],
            no_q_guard=False, preserve_cf0=False,
        )
        ov = eps.build_combined_override(pj_use, None, sfl_use, pr17, ns, {}, text=text, body=body)
        ssplines = []
        si = 0
        for i, s in enumerate(sfl):
            if s["is_v"]:
                d0 = pr17[i, 5:8].astype(np.float64)
                d1 = pr17[i, 9:12].astype(np.float64)
                d2 = pr17[i, 13:16].astype(np.float64)
                dc = 0.25 * d0 + 0.50 * d1 + 0.25 * d2
                v0 = np.zeros(8); v1 = np.zeros(8); v2 = np.zeros(8)
                v0[:3] = c["a_art"] * ((d0 - dc) + c["dc_3"] * dc)
                v1[:3] = c["a_art"] * ((d1 - dc) + c["dc_3"] * dc)
                v2[:3] = c["a_art"] * ((d2 - dc) + c["dc_3"] * dc)
                if ex12 is not None:
                    e0 = ex12[i, 0:4].astype(np.float64)
                    e1 = ex12[i, 4:8].astype(np.float64)
                    e2 = ex12[i, 8:12].astype(np.float64)
                    edc = 0.25 * e0 + 0.50 * e1 + 0.25 * e2
                    v0[3:7] = c["g_ex"] * ((e0 - edc) + c["dc_ex"] * edc)
                    v1[3:7] = c["g_ex"] * ((e1 - edc) + c["dc_ex"] * edc)
                    v2[3:7] = c["g_ex"] * ((e2 - edc) + c["dc_ex"] * edc)
                if s["diph"]:
                    ssplines.append({"segIdx": si, "dOn": [round(float(x), 4) for x in v0], "dMid": [round(float(x), 4) for x in 0.5 * (v0 + v1)], "dOff": [round(float(x), 4) for x in v1]})
                    ssplines.append({"segIdx": si + 1, "dOn": [round(float(x), 4) for x in v1], "dMid": [round(float(x), 4) for x in 0.5 * (v1 + v2)], "dOff": [round(float(x), 4) for x in v2]})
                else:
                    ssplines.append({"segIdx": si, "dOn": [round(float(x), 4) for x in v0], "dMid": [round(float(x), 4) for x in v1], "dOff": [round(float(x), 4) for x in v2]})
            si += 2 if s["diph"] else 1

        return {
            "applied": True,
            "model": self.model_label(),
            "ms": round((time.time() - t0) * 1000.0, 1),
            "override": {
                "segDurMuls": seg_muls,
                "f0Knots": ov.get("f0_knots"),
                "f0Strength": ov.get("f0_strength", 4.0),
                "segSplines": ssplines,
                "endBr": c["end_br"],
                "hasQ": has_q,
            },
        }


def make_handler(engine: G384Engine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            if self.path.rstrip("/") in ("", "/health"):
                self._send(200, {
                    "ok": True,
                    "model": engine.model_label(),
                    "device": str(engine.device),
                    "has7ch": engine.head_ex is not None,
                    "hasPause": engine.head_pause is not None,
                    "dualScale": engine.model2 is not None,
                })
            else:
                self._send(404, {"error": f"not found: {self.path}"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b"{}"
                req = json.loads(raw.decode("utf-8")) if raw else {}
                p = self.path.rstrip("/")
                if p == "/rephrase":
                    self._send(200, engine.rephrase(req))
                elif p == "/prosody":
                    self._send(200, engine.prosody(req))
                elif p == "/reload":
                    engine.load(req.get("ckpt", ""), req.get("ckpt2", ""))
                    self._send(200, {"ok": True, "model": engine.model_label()})
                else:
                    self._send(404, {"error": f"unknown endpoint: {p}"})
            except Exception as e:
                self._send(500, {"error": str(e)})

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--ckpt2", default="")
    args = ap.parse_args()
    eng = G384Engine(args.ckpt, args.ckpt2)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng))
    print(f"[G384 Server] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

