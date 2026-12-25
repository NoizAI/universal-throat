#!/usr/bin/env python3
"""Phoneme-Aligned Conditional Acoustic Scorer + Continuous CTC Clarity Margin.

Uses exact post-Conformer-warp `[t0, t1]` + IPA segment timings from
`ChimeraDaemon.get_cached_plan_info()` to stratify losses across 4 physical
speech classes (zero neural networks in synthesis — strictly offline judge!):

  - vowel:          WavLM L1-3 cosine + F1-F4 (0.3-5.5 kHz) log-mag + 0.5-4 kHz SFM
  - sibilant_fric:  4-16 kHz (48 kHz STFT) log-mag + normalized spectral centroid
  - stop_burst:     2-12 kHz log-mag + frame log-energy envelope on stop + release burst
  - nasal_sonorant: 0.2-3.0 kHz log-mag + WavLM L1-3 cosine

Optional `CTCScorer` uses `facebook/wav2vec2-base-960h` for a smooth continuous
phoneme-posterior clarity distance (KL + cosine on non-blank frames of B_ref)
before discrete Whisper WER flips whole words.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SR_16 = 16000
SR_24 = 24000
SR_48 = 48000

CLASSES = ("vowel", "sibilant_fric", "stop_burst", "nasal_sonorant")

_STRIP_CHARS = set("ˈˌːˑ̃ʰʷʲˠʼ̩̯̥̬̪̝̞̟̠͜͡‿. ")
_VOWEL_CHARS = set("iɪeɛæɑɒɔoʊuʌəɚɝaɐɨʉɯʏøœɤɘɵɜɞ")
_FRIC_CHARS = set("szʃʒfvθðhɦxçɣχʁ")
_STOP_SET = {"tʃ", "dʒ", "ʧ", "ʤ", "p", "t", "k", "b", "d", "g", "ɾ", "ʔ", "q", "c", "ɟ"}
_NASAL_SON_CHARS = set("mnŋɳɲlɫɭɹrɻwjɥʋ")


def classify_ipa(ipa: str) -> str | None:
    s = "".join(ch for ch in ipa if ch not in _STRIP_CHARS)
    if not s:
        return None
    if s in _STOP_SET or s[:2] in ("tʃ", "dʒ", "ʧ", "ʤ"):
        return "stop_burst"
    if any(ch in _VOWEL_CHARS for ch in s):
        return "vowel"
    if s[0] in _FRIC_CHARS:
        return "sibilant_fric"
    if s[0] in _STOP_SET:
        return "stop_burst"
    if s[0] in _NASAL_SON_CHARS:
        return "nasal_sonorant"
    return None


class PhonemeAlignedScorer:
    def __init__(
        self,
        plan_segments: dict[str, dict[str, Any]],
        *,
        device: torch.device | str = "cuda:0",
    ):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.plan_segments = plan_segments
        freqs24 = torch.linspace(0.0, SR_24 / 2.0, 513, device=self.device)  # n_fft=1024
        freqs48 = torch.linspace(0.0, SR_48 / 2.0, 1025, device=self.device)  # n_fft=2048
        self.f14_mask24 = (freqs24 >= 300.0) & (freqs24 <= 5500.0)
        self.sfm_mask24 = (freqs24 >= 500.0) & (freqs24 <= 4000.0)
        self.stop_mask24 = (freqs24 >= 2000.0) & (freqs24 <= 12000.0)
        self.nasal_mask24 = (freqs24 >= 200.0) & (freqs24 <= 3000.0)
        self.fric_mask48 = (freqs48 >= 4000.0) & (freqs48 <= 16000.0)
        self.fric_freqs48 = freqs48[self.fric_mask48]
        self._mask_cache: dict[tuple[str, int, int, int], dict[str, dict[str, torch.Tensor]]] = {}

    def segment_counts(self) -> dict[str, int]:
        counts = {c: 0 for c in CLASSES}
        for row in self.plan_segments.values():
            for seg in row.get("segments", []):
                cls = classify_ipa(str(seg.get("ipa", "")))
                if cls is not None:
                    counts[cls] += 1
        return counts

    def _build_masks(self, uid: str, t24: int, t48: int, t_wlm: int) -> dict[str, dict[str, torch.Tensor]]:
        key = (uid, t24, t48, t_wlm)
        if key in self._mask_cache:
            return self._mask_cache[key]
        segs = self.plan_segments.get(uid, {}).get("segments", [])
        m24 = {c: np.zeros(t24, dtype=bool) for c in CLASSES}
        m48 = {c: np.zeros(t48, dtype=bool) for c in CLASSES}
        mw = {c: np.zeros(t_wlm, dtype=bool) for c in CLASSES}

        times24 = np.arange(t24, dtype=np.float64) * (256.0 / SR_24)
        times48 = np.arange(t48, dtype=np.float64) * (512.0 / SR_48)
        times_w = (np.arange(t_wlm, dtype=np.float64) * 320.0 + 200.0) / SR_16

        for seg in segs:
            cls = classify_ipa(str(seg.get("ipa", "")))
            if cls is None:
                continue
            t0 = float(seg.get("t0", 0.0))
            t1 = float(seg.get("t1", t0))
            if cls == "stop_burst":
                # Include stop closure + release burst window
                a, b = t0, t1 + 0.025
            else:
                a, b = t0, t1
            m24[cls] |= (times24 >= a) & (times24 <= b)
            m48[cls] |= (times48 >= a) & (times48 <= b)
            mw[cls] |= (times_w >= a) & (times_w <= b)

        out = {
            "m24": {c: torch.from_numpy(m24[c]).to(self.device) for c in CLASSES},
            "m48": {c: torch.from_numpy(m48[c]).to(self.device) for c in CLASSES},
            "mw": {c: torch.from_numpy(mw[c]).to(self.device) for c in CLASSES},
        }
        self._mask_cache[key] = out
        return out

    @torch.no_grad()
    def compare(
        self,
        uid: str,
        pred_mag24: torch.Tensor,
        ref_mag24: torch.Tensor,
        pred_wlm_lo: torch.Tensor,
        ref_wlm_lo: torch.Tensor,
        pred_mag48: torch.Tensor | None = None,
        ref_mag48: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Compute class-stratified conditional losses using already-computed tensors.

        Args:
            pred_mag24 / ref_mag24: (513, T24) from STFT(24k, n_fft=1024, hop=256).
            pred_wlm_lo / ref_wlm_lo: (Tw, D) WavLM L1-3 representations (50 Hz).
            pred_mag48 / ref_mag48: optional (1025, T48) from STFT(48k, n_fft=2048, hop=512).
        """
        t24 = min(pred_mag24.shape[1], ref_mag24.shape[1])
        tw = min(pred_wlm_lo.shape[0], ref_wlm_lo.shape[0])
        has48 = pred_mag48 is not None and ref_mag48 is not None
        t48 = min(pred_mag48.shape[1], ref_mag48.shape[1]) if has48 else 0
        masks = self._build_masks(uid, t24, t48, tw)

        pm24, rm24 = pred_mag24[:, :t24], ref_mag24[:, :t24]
        pl, rl = pred_wlm_lo[:tw], ref_wlm_lo[:tw]

        terms: list[torch.Tensor] = []
        weights: list[float] = []
        out_vals: dict[str, float] = {}

        def _zero() -> torch.Tensor:
            return torch.zeros((), device=self.device)

        # 1) Vowel: WavLM L1-3 cosine + F1-F4 log-mag L1 + 0.5-4 kHz SFM L1
        mv24, mvw = masks["m24"]["vowel"], masks["mw"]["vowel"]
        if bool(mv24.any()) or bool(mvw.any()):
            l_v = _zero()
            n_t = 0.0
            if bool(mvw.any()):
                l_v = l_v + 1.5 * (1.0 - F.cosine_similarity(pl[mvw], rl[mvw], dim=-1).mean())
                n_t += 1.5
            if bool(mv24.any()):
                p_f = pm24[self.f14_mask24][:, mv24]
                r_f = rm24[self.f14_mask24][:, mv24]
                lm_f = (torch.log(p_f.clamp_min(1e-5)) - torch.log(r_f.clamp_min(1e-5))).abs().mean()
                p_s = pm24[self.sfm_mask24][:, mv24].square().clamp_min(1e-12)
                r_s = rm24[self.sfm_mask24][:, mv24].square().clamp_min(1e-12)
                sfm_p = (torch.exp(torch.log(p_s).mean(dim=0)) / p_s.mean(dim=0).clamp_min(1e-12)).clamp(0.0, 1.0)
                sfm_r = (torch.exp(torch.log(r_s).mean(dim=0)) / r_s.mean(dim=0).clamp_min(1e-12)).clamp(0.0, 1.0)
                l_v = l_v + 0.5 * lm_f + 1.0 * (sfm_p - sfm_r).abs().mean()
                n_t += 1.5
            v_loss = l_v / max(n_t, 1e-6)
            terms.append(v_loss)
            weights.append(0.35)
            out_vals["phone_vowel"] = float(v_loss.item())
        else:
            out_vals["phone_vowel"] = 0.0

        # 2) Sibilant / Fricative: 4-16 kHz (48 kHz STFT) log-mag L1 + centroid err
        if has48 and pred_mag48 is not None and ref_mag48 is not None and bool(masks["m48"]["sibilant_fric"].any()):
            mf = masks["m48"]["sibilant_fric"]
            pf = pred_mag48[self.fric_mask48][:, :t48][:, mf]
            rf = ref_mag48[self.fric_mask48][:, :t48][:, mf]
            lm_fr = (torch.log(pf.clamp_min(1e-5)) - torch.log(rf.clamp_min(1e-5))).abs().mean()
            pp = pf.square()
            rp = rf.square()
            pc = (self.fric_freqs48[:, None] * pp).sum(dim=0) / pp.sum(dim=0).clamp_min(1e-12)
            rc = (self.fric_freqs48[:, None] * rp).sum(dim=0) / rp.sum(dim=0).clamp_min(1e-12)
            c_err = (pc - rc).abs().mean() / 2000.0
            f_loss = 0.65 * lm_fr + 0.35 * c_err
            terms.append(f_loss)
            weights.append(0.25)
            out_vals["phone_fric"] = float(f_loss.item())
        else:
            out_vals["phone_fric"] = 0.0

        # 3) Stop burst: 2-12 kHz log-mag L1 + frame log-energy envelope L1
        ms = masks["m24"]["stop_burst"]
        if bool(ms.any()):
            ps = pm24[self.stop_mask24][:, ms]
            rs = rm24[self.stop_mask24][:, ms]
            lm_st = (torch.log(ps.clamp_min(1e-5)) - torch.log(rs.clamp_min(1e-5))).abs().mean()
            pe = 10.0 * torch.log10(ps.square().mean(dim=0).clamp_min(1e-10))
            re = 10.0 * torch.log10(rs.square().mean(dim=0).clamp_min(1e-10))
            env_err = (pe - re).abs().mean() / 10.0
            s_loss = 0.65 * lm_st + 0.35 * env_err
            terms.append(s_loss)
            weights.append(0.20)
            out_vals["phone_stop"] = float(s_loss.item())
        else:
            out_vals["phone_stop"] = 0.0

        # 4) Nasal / Sonorant: 0.2-3.0 kHz log-mag L1 + WavLM L1-3 cosine
        mn24, mnw = masks["m24"]["nasal_sonorant"], masks["mw"]["nasal_sonorant"]
        if bool(mn24.any()) or bool(mnw.any()):
            l_n = _zero()
            n_t = 0.0
            if bool(mnw.any()):
                l_n = l_n + 1.0 * (1.0 - F.cosine_similarity(pl[mnw], rl[mnw], dim=-1).mean())
                n_t += 1.0
            if bool(mn24.any()):
                pn = pm24[self.nasal_mask24][:, mn24]
                rn = rm24[self.nasal_mask24][:, mn24]
                lm_n = (torch.log(pn.clamp_min(1e-5)) - torch.log(rn.clamp_min(1e-5))).abs().mean()
                l_n = l_n + 0.5 * lm_n
                n_t += 0.5
            n_loss = l_n / max(n_t, 1e-6)
            terms.append(n_loss)
            weights.append(0.20)
            out_vals["phone_nasal"] = float(n_loss.item())
        else:
            out_vals["phone_nasal"] = 0.0

        if terms:
            w_sum = sum(weights)
            tot = sum((w / w_sum) * t for w, t in zip(weights, terms))
            out_vals["loss_phone"] = float(tot.item())
        else:
            out_vals["loss_phone"] = 0.0
        return out_vals


class CTCScorer:
    """Continuous phoneme/character posterior distance using Wav2Vec2-CTC."""

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda:0",
        model_id: str = "facebook/wav2vec2-base-960h",
        batch_size: int = 16,
    ):
        from transformers import Wav2Vec2ForCTC

        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.is_cuda = self.device.type == "cuda"
        self.batch_size = batch_size
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device).eval()
        self.blank_id = int(getattr(self.model.config, "pad_token_id", 0) or 0)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def extract_log_probs_batch(self, wavs_16k: list[np.ndarray]) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for s in range(0, len(wavs_16k), self.batch_size):
            chunk = wavs_16k[s : s + self.batch_size]
            lens = [w.shape[0] for w in chunk]
            max_l = max(lens)
            buf = np.zeros((len(chunk), max_l), dtype=np.float32)
            mask = np.zeros((len(chunk), max_l), dtype=np.int64)
            for i, w in enumerate(chunk):
                wn = w - float(np.mean(w))
                std = float(np.std(wn))
                if std > 1e-6:
                    wn = wn / std
                buf[i, : w.shape[0]] = wn
                mask[i, : w.shape[0]] = 1
            x_t = torch.from_numpy(buf).to(self.device, non_blocking=True)
            m_t = torch.from_numpy(mask).to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.is_cuda):
                logits = self.model(input_values=x_t, attention_mask=m_t).logits
            log_p = F.log_softmax(logits.float(), dim=-1)
            for i, l in enumerate(lens):
                t_fr = max(1, min(log_p.shape[1], (l - 400) // 320 + 1))
                out.append(log_p[i, :t_fr].contiguous())
        return out

    @torch.no_grad()
    def compare(self, pred_lp: torch.Tensor, ref_lp: torch.Tensor) -> float:
        T = min(pred_lp.shape[0], ref_lp.shape[0])
        pl, rl = pred_lp[:T], ref_lp[:T]
        pr = rl.exp()
        pp = pl.exp()
        act = pr[:, self.blank_id] < 0.85
        if not bool(act.any()):
            act = torch.ones(T, dtype=torch.bool, device=pl.device)
        pr_a, pp_a = pr[act], pp[act]
        rl_a, pl_a = rl[act], pl[act]
        kl = (pr_a * (rl_a - pl_a)).sum(dim=-1).clamp_min(0.0).mean()
        cos_d = (1.0 - F.cosine_similarity(pp_a, pr_a, dim=-1)).mean()
        return float((0.5 * kl + 0.5 * cos_d).item())
