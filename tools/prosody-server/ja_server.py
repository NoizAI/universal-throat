#!/usr/bin/env python3
"""Local Japanese Neural Prosody, Accent-Phrase & 12-Ch Articulation Server (http://127.0.0.1:8769).
Runs dedicated 6.78M JapaneseProsodyConformer (`prosody-ja.pt`, trained on
hexgrad/Kokoro-82M JA voices + JSUT + pyopenjtalk), completely independent of
English G384 (`127.0.0.1:8766`), Voice Clone (`127.0.0.1:8767`), and Mandarin Prosody-ZH (`127.0.0.1:8768`).

Endpoints:
  GET  /health   -> {"ok": true, "model": ..., "version": 2, "g2p": ..., "device": ...}
  POST /rephrase -> {"text": ..., "female": bool, "f0": float} -> {"phrases": [...], "f0Hz": float, "segMeta": ..., "hasQ": bool}
  POST /prosody  -> {"text": ..., "phrases": [...], "planSegments": [...], "female": bool, "f0Hz": float, "segMeta": ...}
                    -> {"applied": true, "model": ..., "override": {f0Knots, f0Strength, segSplines, breathSpans, endBr, hasQ}}
"""
import argparse
import json
import os
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

try:
    import pyopenjtalk
    HAS_OJT = True
except Exception:
    pyopenjtalk = None
    HAS_OJT = False

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ja_prosody_net as jpn

DEFAULT_CKPT = os.path.join(HERE, "prosody-ja.pt")

SMALL_V = {"ァ": "a", "ィ": "i", "ゥ": "ɯ", "ェ": "e", "ォ": "o"}
SMALL_Y = {"ャ": "a", "ュ": "ɯ", "ョ": "o"}

KATA_BASE = {
    "ア": ([], "a"), "イ": ([], "i"), "ウ": ([], "ɯ"), "エ": ([], "e"), "オ": ([], "o"),
    "ヲ": ([], "o"), "ヰ": ([], "i"), "ヱ": ([], "e"),
    "カ": (["k"], "a"), "キ": (["k"], "i"), "ク": (["k"], "ɯ"), "ケ": (["k"], "e"), "コ": (["k"], "o"),
    "ガ": (["g"], "a"), "ギ": (["g"], "i"), "グ": (["g"], "ɯ"), "ゲ": (["g"], "e"), "ゴ": (["g"], "o"),
    "サ": (["s"], "a"), "シ": (["ɕ"], "i"), "ス": (["s"], "ɯ"), "セ": (["s"], "e"), "ソ": (["s"], "o"),
    "ザ": (["z"], "a"), "ジ": (["dʑ"], "i"), "ズ": (["z"], "ɯ"), "ゼ": (["z"], "e"), "ゾ": (["z"], "o"),
    "タ": (["t"], "a"), "チ": (["tɕ"], "i"), "ツ": (["ts"], "ɯ"), "テ": (["t"], "e"), "ト": (["t"], "o"),
    "ダ": (["d"], "a"), "ヂ": (["dʑ"], "i"), "ヅ": (["z"], "ɯ"), "デ": (["d"], "e"), "ド": (["d"], "o"),
    "ナ": (["n"], "a"), "ニ": (["ɲ"], "i"), "ヌ": (["n"], "ɯ"), "ネ": (["n"], "e"), "ノ": (["n"], "o"),
    "ハ": (["h"], "a"), "ヒ": (["ç"], "i"), "フ": (["ɸ"], "ɯ"), "ヘ": (["h"], "e"), "ホ": (["h"], "o"),
    "バ": (["b"], "a"), "ビ": (["b"], "i"), "ブ": (["b"], "ɯ"), "ベ": (["b"], "e"), "ボ": (["b"], "o"),
    "パ": (["p"], "a"), "ピ": (["p"], "i"), "プ": (["p"], "ɯ"), "ペ": (["p"], "e"), "ポ": (["p"], "o"),
    "マ": (["m"], "a"), "ミ": (["m"], "i"), "ム": (["m"], "ɯ"), "メ": (["m"], "e"), "モ": (["m"], "o"),
    "ヤ": (["j"], "a"), "ユ": (["j"], "ɯ"), "ヨ": (["j"], "o"),
    "ラ": (["ɾ"], "a"), "リ": (["ɾ"], "i"), "ル": (["ɾ"], "ɯ"), "レ": (["ɾ"], "e"), "ロ": (["ɾ"], "o"),
    "ワ": (["w"], "a"), "ヴ": (["v"], "ɯ"), "ヵ": (["k"], "a"), "ヶ": (["k"], "e"),
}

PALATALS = {"ɕ", "tɕ", "dʑ", "ɲ", "ç"}
VOICELESS_OBST = {"p", "t", "k", "s", "ɕ", "tɕ", "ts", "h", "ç", "ɸ"}
POS_MAP = {
    "名詞": 1, "動詞": 2, "形容詞": 3, "副詞": 4, "助詞": 5, "助動詞": 6,
    "連体詞": 7, "接続詞": 8, "接頭詞": 9, "感動詞": 10,
}
COMMA_PUNCT = set("、，,：:；;・")
END_PUNCT = set("。.!！?？\n")


def _parse_pron_moras(pron: str):
    out = []
    i = 0
    n = len(pron)
    while i < n:
        ch = pron[i]
        if ch in ("’", "'"):
            if out:
                out[-1] = (out[-1][0], True)
            i += 1
            continue
        if ch in ("、", "。", " ", "\u3000"):
            i += 1
            continue
        if ch in ("ー", "ッ", "ン"):
            out.append((ch, False))
            i += 1
            continue
        if ch in SMALL_Y or ch in SMALL_V:
            if out and out[-1][0] not in ("ー", "ッ", "ン"):
                out[-1] = (out[-1][0] + ch, out[-1][1])
            else:
                full = {"ァ": "ア", "ィ": "イ", "ゥ": "ウ", "ェ": "エ", "ォ": "オ", "ャ": "ヤ", "ュ": "ユ", "ョ": "ヨ"}[ch]
                out.append((full, False))
            i += 1
            continue
        if ch in KATA_BASE:
            m = ch
            if i + 1 < n and (pron[i + 1] in SMALL_Y or pron[i + 1] in SMALL_V):
                m += pron[i + 1]
                i += 2
            else:
                i += 1
            out.append((m, False))
            continue
        i += 1
    return out


def _mora_to_chimera(mora_kata: str, word_initial: bool = False, after_nasal: bool = False):
    if mora_kata == "ー":
        return "long", [], "", False
    if mora_kata == "ッ":
        return "sokuon", [], "", False
    if mora_kata == "ン":
        return "nasal", [], "", False

    c0 = mora_kata[0]
    cons, vow = KATA_BASE.get(c0, ([], "a"))
    onset = list(cons)
    pal = False

    if len(mora_kata) == 2:
        c1 = mora_kata[1]
        if c1 in SMALL_Y:
            vow = SMALL_Y[c1]
            if not onset:
                onset = ["j"]
            elif onset[0] == "ç":
                onset = ["h", "j"]
                pal = True
            elif onset[0] in PALATALS or onset[0] == "j":
                pass
            else:
                if onset[0] != "g":
                    pal = True
                onset = onset + ["j"]
        elif c1 in SMALL_V:
            vow = SMALL_V[c1]
            if c0 == "ウ" and vow != "ɯ":
                onset = ["w"]
            elif c0 == "イ" and vow == "e":
                onset = ["j"]
            elif c0 in ("ク", "グ"):
                onset = onset + ["w"]
            elif c0 == "ト" and vow == "ɯ":
                onset = ["t"]
            elif c0 == "ド" and vow == "ɯ":
                onset = ["d"]
            elif c0 == "テ" and vow == "i":
                onset = ["t"]
            elif c0 == "デ" and vow == "i":
                onset = ["d"]

    if onset and onset[0] == "z" and (word_initial or after_nasal):
        onset[0] = "dz"

    return "cv", onset, vow, pal


def _nasal_place_before(next_mora):
    if not next_mora or next_mora["kind"] != "cv" or not next_mora["onset"]:
        return "ŋ"
    c = next_mora["onset"][0]
    if c in ("p", "b", "m"):
        return "m"
    if c in ("t", "d", "n", "ts", "dz", "z", "ɾ", "tɕ", "dʑ", "ɲ"):
        return "n"
    return "ŋ"


def _kana_fallback(text: str):
    kata = []
    for ch in text:
        cp = ord(ch)
        if 0x3041 <= cp <= 0x3096:
            kata.append(chr(cp + 0x60))
        else:
            kata.append(ch)
    ms = _parse_pron_moras("".join(kata))
    out = []
    for i, (mk, _) in enumerate(ms):
        kind, onset, vow, pal = _mora_to_chimera(mk, word_initial=(i == 0), after_nasal=(i > 0 and out[-1]["kind"] == "nasal"))
        if kind == "long" and out:
            vow = out[-1]["vowel"]
        out.append({
            "kata": mk, "surface": mk, "kind": kind, "onset": onset, "vowel": vow, "pal": pal,
            "devoiced": False, "ap_idx": 0, "ap_pos": i, "ap_len": len(ms), "acc": 0,
            "hl": 0 if (i == 0 and len(ms) > 1) else 1, "downstep": 0, "pos_id": 0,
            "is_func": False, "word_end": (i == len(ms) - 1), "ap_end": (i == len(ms) - 1),
            "phrase_end": (i == len(ms) - 1), "punct": 2 if i == len(ms) - 1 else 0,
        })
    for i, m in enumerate(out):
        if m["kind"] == "nasal":
            nxt = out[i + 1] if i + 1 < len(out) else None
            m["nasal_ipa"] = _nasal_place_before(nxt)
    return out


def text_to_ja_moras(text: str):
    text = unicodedata.normalize("NFKC", text).strip()
    if not text:
        return [], False
    is_q = ("?" in text or "？" in text or text.rstrip("。！？!? ").endswith("か"))

    if not HAS_OJT:
        return _kana_fallback(text), is_q

    fe = pyopenjtalk.run_frontend(text)
    moras = []
    ap_idx = -1
    ap_acc = 0
    cur_ap_indices = []
    downstep = 0
    prev_was_nasal = False

    def finalize_ap():
        nonlocal downstep, cur_ap_indices, ap_acc
        if not cur_ap_indices:
            return
        ap_len = len(cur_ap_indices)
        acc = min(ap_acc, ap_len) if ap_acc > 0 else 0
        for pos_in_ap, mi in enumerate(cur_ap_indices):
            m = moras[mi]
            m["ap_pos"] = pos_in_ap
            m["ap_len"] = ap_len
            m["acc"] = acc
            m["downstep"] = min(downstep, 3)
            if acc == 0:
                m["hl"] = 4 if ap_len == 1 else (0 if pos_in_ap == 0 else 1)
            elif acc == 1:
                m["hl"] = 2 if pos_in_ap == 0 else 3
            else:
                if pos_in_ap == 0:
                    m["hl"] = 0
                elif pos_in_ap < acc - 1:
                    m["hl"] = 1
                elif pos_in_ap == acc - 1:
                    m["hl"] = 2
                else:
                    m["hl"] = 3
        moras[cur_ap_indices[-1]]["ap_end"] = True
        if acc > 0:
            downstep += 1
        cur_ap_indices = []

    for w in fe:
        surf = w["string"]
        pos = w["pos"]
        mora_size = int(w["mora_size"])
        if mora_size <= 0:
            if any(c in COMMA_PUNCT for c in surf) and moras:
                finalize_ap()
                moras[-1]["phrase_end"] = True
                moras[-1]["punct"] = 1
                downstep = 0
                prev_was_nasal = False
            elif any(c in END_PUNCT for c in surf) and moras:
                finalize_ap()
                moras[-1]["phrase_end"] = True
                if "?" in surf or "？" in surf:
                    moras[-1]["punct"] = 3
                elif "!" in surf or "！" in surf:
                    moras[-1]["punct"] = 4
                else:
                    moras[-1]["punct"] = 2
                downstep = 0
                prev_was_nasal = False
            continue

        ms = _parse_pron_moras(w["pron"])
        if not ms:
            continue

        chain = bool(cur_ap_indices) and (int(w["chain_flag"]) == 1 or ms[0][0] == "ー")
        if not chain:
            finalize_ap()
            ap_idx += 1
            ap_acc = int(w["acc"])

        pos_id = POS_MAP.get(pos, 0)
        is_func = pos in ("助詞", "助動詞", "接続詞", "接頭詞")
        for k_m, (mk, dev_flag) in enumerate(ms):
            is_ap_start = (len(cur_ap_indices) == 0)
            kind, onset, vow, pal = _mora_to_chimera(mk, word_initial=is_ap_start, after_nasal=prev_was_nasal)
            devoiced = bool(
                dev_flag and kind == "cv" and vow in ("i", "ɯ")
                and onset and onset[0] in VOICELESS_OBST
            )
            if kind == "long" and moras:
                for pm in reversed(moras):
                    if pm["vowel"]:
                        vow = pm["vowel"]
                        break
            m = {
                "kata": mk,
                "surface": surf if k_m == 0 else "",
                "kind": kind,
                "onset": onset,
                "vowel": vow,
                "pal": pal,
                "devoiced": devoiced,
                "ap_idx": ap_idx,
                "ap_pos": 0,
                "ap_len": 1,
                "acc": 0,
                "hl": 1,
                "downstep": 0,
                "pos_id": pos_id,
                "is_func": is_func,
                "word_end": (k_m == len(ms) - 1),
                "ap_end": False,
                "phrase_end": False,
                "punct": 0,
            }
            cur_ap_indices.append(len(moras))
            moras.append(m)
            prev_was_nasal = (kind == "nasal")

    finalize_ap()
    if moras:
        moras[-1]["phrase_end"] = True
        if moras[-1]["punct"] == 0:
            moras[-1]["punct"] = 3 if is_q else 2
        for i, m in enumerate(moras):
            if m["kind"] == "nasal":
                nxt = moras[i + 1] if (i + 1 < len(moras) and not m["phrase_end"]) else None
                m["nasal_ipa"] = _nasal_place_before(nxt)
    return moras, is_q


def tokyo_hl_st(m, is_phrase_final=False, is_q_phrase=False, prev_m=None, ds_step=0.68, hl_scale=0.92):
    hl = m["hl"]
    ds = m["downstep"]
    ap_pos = m["ap_pos"]
    ds_off = -ds_step * ds
    if hl == 0:
        base = [-1.7, -1.1, 0.2]
    elif hl == 1:
        slope = -0.15 * max(0, ap_pos - 1)
        base = [1.9 + slope, 1.9 + slope, 1.8 + slope]
    elif hl == 2:
        base = [2.6, 2.4, 0.7] if ap_pos == 0 else [2.2, 2.4, 0.6]
    elif hl == 3:
        drop = -0.16 * max(0, ap_pos - m["acc"])
        if prev_m is not None and prev_m["hl"] == 2:
            base = [-0.5 + drop, -1.8 + drop, -2.1 + drop]
        else:
            base = [-1.9 + drop, -2.1 + drop, -2.2 + drop]
    else:
        base = [0.5, 0.3, 0.0]

    pts = [(v * hl_scale) + ds_off for v in base]
    if is_phrase_final:
        if is_q_phrase:
            pts = [pts[0] + 0.5, pts[1] + 2.2, pts[2] + 4.4]
        elif m["kata"] == "ネ":
            pts = [pts[0], pts[1] + 0.8, pts[2] + 1.8]
        elif m["kata"] == "ヨ":
            pts = [pts[0] + 0.3, pts[1] + 0.6, pts[2] + 0.2]
    return pts


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b >= int(1.5 * 1024**3):
                return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


class JapaneseProsodyEngine:
    def __init__(self, ckpt_path: str = DEFAULT_CKPT):
        self.ckpt_path = ckpt_path
        self.device = _pick_device()
        self.lock = threading.Lock()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.version = int(ck.get("version", 2))
        self.cfg = ck["cfg"]
        self.art12_max = np.array(ck.get("art12_max_delta", jpn.ART12_MAX_DELTA.tolist()), dtype=np.float32)
        self.onset4_max = np.array(ck.get("onset4_max_delta", jpn.ONSET4_MAX_DELTA.tolist()), dtype=np.float32)
        self.model = jpn.JapaneseProsodyConformer(
            d_model=ck["d_model"],
            n_blocks=ck["n_blocks"],
            n_heads=ck["n_heads"],
            kernel=ck["kernel"],
            dropout=0.0,
        ).to(self.device).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.g2p_name = "pyopenjtalk" if HAS_OJT else "kana-fallback"
        n_p = sum(p.numel() for p in self.model.parameters())
        print(
            f"[Prosody-JA Server] Loaded {os.path.basename(ckpt_path)} v{self.version} "
            f"({n_p/1e6:.2f}M) on {self.device} | g2p={self.g2p_name}",
            flush=True,
        )

    def plan_phrases_and_meta(self, text: str, female: bool, f0_req: float = 0.0):
        moras, is_q = text_to_ja_moras(text)
        if not moras:
            return None
        cfg = self.cfg
        default_f0 = float(cfg["f0_f"] if female else cfg["f0_m"])
        if f0_req > 40.0:
            ref_ui = 168.0 if female else 84.5
            f0_base = default_f0 * (f0_req / ref_ui)
        else:
            f0_base = default_f0

        cat, cont = jpn.encode_moras(moras, female, is_q)
        with self.lock, torch.inference_mode():
            out = self.model(
                torch.from_numpy(cat).unsqueeze(0).to(self.device),
                torch.from_numpy(cont).unsqueeze(0).to(self.device),
                torch.tensor([len(moras)], dtype=torch.long, device=self.device),
            )
            f0_p = out["f0"][0].cpu().numpy()
            dur_p = out["dur"][0].cpu().numpy()
            p_probs = torch.softmax(out["pause_logits"][0], dim=-1).cpu().numpy()
            p_dur = out["pause_dur"][0].cpu().numpy()
            en_p = out["energy"][0].cpu().numpy()
            art12_p = out["art12"][0].cpu().numpy() * self.art12_max[None, None, :]
            on4_p = out["onset4"][0].cpu().numpy() * self.onset4_max[None, :]

        L = len(moras)
        breaks = {}
        for i, m in enumerate(moras):
            if m["phrase_end"]:
                if m["punct"] == 1:
                    breaks[i] = float(np.clip(cfg["pause_comma_lo"] + 0.18 * p_dur[i], cfg["pause_comma_lo"], cfg["pause_comma_hi"]))
                else:
                    breaks[i] = float(np.clip(cfg["pause_end_lo"] + 0.15 * p_dur[i], cfg["pause_end_lo"], cfg["pause_end_hi"]))

        min_cut = int(cfg.get("min_ap_cut", 24))
        start = 0
        while start < L:
            end = start
            while end < L and end not in breaks:
                end += 1
            span_end = min(end, L - 1)
            span_len = span_end - start + 1
            if span_len >= min_cut:
                best_i, best_sc = None, 0.0
                for i in range(start + 5, span_end - 4):
                    if not moras[i]["ap_end"]:
                        continue
                    pb = float(p_probs[i, 2] + 0.5 * p_probs[i, 1] + 2.5 * p_dur[i])
                    frac = (i - start + 1) / float(span_len)
                    sc = pb * (1.0 - 0.35 * abs(frac - 0.5))
                    if sc > best_sc and pb >= 0.45:
                        best_sc, best_i = sc, i
                if best_i is not None:
                    breaks[best_i] = float(np.clip(0.04 + 0.14 * p_dur[best_i], 0.04, 0.08))
            start = span_end + 1

        ph_ranges = []
        p0 = 0
        for i in range(L):
            if i in breaks or i == L - 1:
                ph_ranges.append((p0, i + 1, breaks.get(i, cfg["pause_end_lo"]), moras[i]["punct"] == 3))
                p0 = i + 1

        macro_zm = f0_p[:, 0] - float(np.mean(f0_p[:, 0]))
        dur_f_zm = dur_p[:, 1] - float(np.mean(dur_p[:, 1]))
        dur_i_zm = dur_p[:, 0] - float(np.mean(dur_p[:, 0]))
        en_zm = en_p - float(np.mean(en_p))

        a_macro = cfg["a_macro_f"] if female else cfg["a_macro_m"]
        a_local = cfg["a_local"]
        a_dur_f = cfg["a_dur_f"]
        a_dur_i = cfg["a_dur_i"]
        a_en = cfg["a_en"]

        all_raw_st = []
        for pi_idx, (st, en, pause_s, ph_q_punct) in enumerate(ph_ranges):
            ph_moras = moras[st:en]
            n_m = len(ph_moras)
            ph_is_q = ph_q_punct or (is_q and pi_idx == len(ph_ranges) - 1)
            for k, m in enumerate(ph_moras):
                ig = st + k
                prev_m = ph_moras[k - 1] if k > 0 else None
                base_st = tokyo_hl_st(m, k == n_m - 1, ph_is_q, prev_m, cfg["ds_step"], cfg["hl_scale"])
                m_off = float(np.clip(a_macro * macro_zm[ig], -2.4, 2.8))
                loc = [float(np.clip(a_local * f0_p[ig, 1 + r], -1.2, 1.2)) for r in range(3)]
                all_raw_st.append([base_st[r] + m_off + loc[r] for r in range(3)])
        mean_st = float(np.mean([v for row in all_raw_st for v in row]))
        st_lo, st_hi = cfg["st_lo"], cfg["st_hi"]

        phrases = []
        seg_meta = []
        m_global = 0

        for pi_idx, (st, en, pause_s, ph_q_punct) in enumerate(ph_ranges):
            ph_moras = moras[st:en]
            n_m = len(ph_moras)
            ph_is_q = ph_q_punct or (is_q and pi_idx == len(ph_ranges) - 1)
            segs = []
            words = []
            k = 0
            pending_gem = False

            while k < n_m:
                m = ph_moras[k]
                nxt_m = ph_moras[k + 1] if k + 1 < n_m else None
                pos_frac = k / max(1, n_m - 1) if n_m > 1 else 0.0
                br_arch = cfg["br_hi"] - (cfg["br_hi"] - cfg["br_lo"]) * pos_frac
                br_en = 1.0 + float(np.clip(a_en * en_zm[m_global], -0.14, 0.16))
                if m["hl"] == 2:
                    br_val = min(1.36, br_arch * br_en * 1.08)
                elif m["hl"] == 3 or m["is_func"]:
                    br_val = max(0.68, br_arch * br_en * 0.92)
                else:
                    br_val = float(np.clip(br_arch * br_en, 0.68, 1.36))

                def get_st(idx_g):
                    return [round(float(np.clip(v - mean_st, st_lo, st_hi)), 3) for v in all_raw_st[idx_g]]

                if m["kind"] == "sokuon":
                    if nxt_m and nxt_m["kind"] == "cv" and nxt_m["onset"] and nxt_m["onset"][0] not in ("j", "w", "ɾ"):
                        pending_gem = True
                    else:
                        segs.append({"ipa": "ʔ", "dur": round(cfg["gem_glottal"], 4)})
                        seg_meta.append(None)
                    k += 1
                    m_global += 1
                    continue

                if m["kind"] == "long":
                    v_ipa = m["vowel"] or "a"
                    segs.append({"ipa": v_ipa, "dur": round(cfg["vow_short"], 4), "stress": 1})
                    seg_meta.append({
                        "is_nuc": True,
                        "st_list": [get_st(m_global)],
                        "ph_idx": pi_idx,
                        "breath": round(br_val, 4),
                        "art12": [[round(float(v), 4) for v in row] for row in art12_p[m_global].tolist()],
                    })
                    k += 1
                    m_global += 1
                    continue

                if m["kind"] == "nasal":
                    n_ipa = m.get("nasal_ipa", "ŋ")
                    rhy_n = float(np.exp(np.clip(a_dur_f * dur_f_zm[m_global], -0.18, 0.22)))
                    dur_n = float(np.clip(cfg["nasal_mora"] * rhy_n * (1.12 if k == n_m - 1 else 1.0), 0.068, 0.145))
                    segs.append({"ipa": n_ipa, "dur": round(dur_n, 4)})
                    seg_meta.append({
                        "is_voiced_mora": True,
                        "st_list": [get_st(m_global)],
                        "ph_idx": pi_idx,
                        "breath": round(br_val * 0.92, 4),
                    })
                    if m["word_end"]:
                        segs[-1]["wordEnd"] = True
                    k += 1
                    m_global += 1
                    continue

                long_moras = []
                kk = k + 1
                while kk < n_m and ph_moras[kk]["kind"] == "long":
                    long_moras.append(ph_moras[kk])
                    kk += 1

                onset = m["onset"]
                v_ipa = m["vowel"] or "a"
                on_mul = float(np.exp(np.clip(a_dur_i * dur_i_zm[m_global], -0.20, 0.22)))

                for oi, raw_c in enumerate(onset):
                    is_first_c = (oi == 0)
                    is_yoon_j = (oi == 1 and raw_c == "j")
                    c_ipa = raw_c
                    force_pal = False
                    if cfg.get("n_pal_replace", True) and c_ipa == "ɲ":
                        c_ipa = "n"
                        force_pal = True

                    if is_first_c and pending_gem:
                        if c_ipa in ("tɕ", "ts"):
                            segs.append({"ipa": "t", "dur": round(cfg["gem_aff_stop"], 4), "aspirated": False})
                            seg_meta.append(None)
                            segs.append({"ipa": c_ipa, "dur": round(cfg["aff_vl"], 4)})
                            seg_meta.append(None)
                        elif c_ipa in ("p", "t", "k"):
                            seg = {"ipa": c_ipa, "dur": round(cfg["gem_stop_hold"], 4), "aspirated": True, "vot": round(cfg["vot_k"] if c_ipa == "k" else cfg["vot_pt"], 4)}
                            if m["pal"]:
                                seg["palatalized"] = True
                            segs.append(seg)
                            seg_meta.append(None)
                        elif c_ipa in ("s", "ɕ", "h", "ç", "ɸ"):
                            segs.append({"ipa": c_ipa, "dur": round(cfg["gem_fric_hold"], 4)})
                            seg_meta.append(None)
                        else:
                            segs.append({"ipa": c_ipa, "dur": round(cfg["gem_stop_hold"], 4)})
                            seg_meta.append(None)
                        pending_gem = False
                        continue

                    seg = {"ipa": c_ipa}
                    if is_yoon_j:
                        d0 = cfg["yoon_j"]
                    elif c_ipa in ("p", "t", "k"):
                        d0 = cfg["stop_vl"]
                        seg["aspirated"] = True
                        seg["vot"] = round(cfg["vot_k"] if c_ipa == "k" else cfg["vot_pt"], 4)
                    elif c_ipa in ("b", "d", "g"):
                        d0 = cfg["stop_vd"]
                    elif c_ipa in ("tɕ", "ts"):
                        d0 = cfg["aff_vl"]
                    elif c_ipa in ("dʑ", "dz"):
                        d0 = cfg["aff_vd"]
                    elif c_ipa == "s":
                        d0 = cfg["fric_s"]
                    elif c_ipa == "ɕ":
                        d0 = cfg["fric_sh"]
                    elif c_ipa in ("h", "ç"):
                        d0 = cfg["fric_h"]
                    elif c_ipa == "ɸ":
                        d0 = cfg["fric_f"]
                    elif c_ipa in ("z", "v"):
                        d0 = cfg["fric_z"]
                    elif c_ipa in ("m", "n", "ɲ"):
                        d0 = cfg["nas_on"]
                    elif c_ipa == "ɾ":
                        d0 = cfg["tap"]
                    else:
                        d0 = cfg["glide"]

                    if is_first_c and (m["pal"] or force_pal or (cfg.get("pal_ri", True) and c_ipa == "ɾ" and v_ipa == "i")):
                        seg["palatalized"] = True
                    if c_ipa == "ɾ":
                        seg["dur"] = round(float(np.clip(d0 * on_mul, 0.020, 0.032)), 4)
                    else:
                        seg["dur"] = round(float(np.clip(d0 * on_mul, 0.024, 0.125)), 4)
                    segs.append(seg)
                    on_meta = {"is_onset": True, "on4": [round(float(x), 4) for x in on4_p[m_global]]} if is_first_c else None
                    seg_meta.append(on_meta)

                last_idx = kk - 1
                is_last = (last_idx == n_m - 1)
                is_ap_end = ph_moras[last_idx]["ap_end"]
                next_is_sokuon = (kk < n_m and ph_moras[kk]["kind"] == "sokuon")

                rhy_mul = float(np.exp(np.clip(a_dur_f * dur_f_zm[m_global], -0.20, 0.24)))
                if long_moras:
                    v_dur = (cfg["vow_short"] + cfg["vow_long_add"] * len(long_moras)) * (0.5 + 0.5 * rhy_mul)
                    if is_last:
                        v_dur *= 1.10
                    v_dur = float(np.clip(v_dur, 0.185, 0.34))
                elif m["devoiced"]:
                    v_dur = float(np.clip(cfg["vow_dev"] * rhy_mul, 0.062, 0.115))
                else:
                    v_dur = cfg["vow_short"] * rhy_mul
                    if next_is_sokuon:
                        v_dur *= cfg["pre_gem_vow"]
                    elif is_last:
                        v_dur *= 1.20
                    elif is_ap_end:
                        v_dur *= 1.05
                    v_dur = float(np.clip(v_dur, 0.072, 0.185))

                v_seg = {"ipa": v_ipa, "dur": round(v_dur, 4), "stress": 0 if (m["devoiced"] or m["hl"] in (0, 3)) else 1}
                if ph_moras[last_idx]["word_end"] or is_last:
                    v_seg["wordEnd"] = True
                segs.append(v_seg)

                st_list = [get_st(m_global + li) for li in range(1 + len(long_moras))]
                seg_meta.append({
                    "is_nuc": True,
                    "st_list": st_list,
                    "ph_idx": pi_idx,
                    "breath": round(br_val * (cfg["dev_br_mul"] if m["devoiced"] else 1.0), 4),
                    "art12": [[round(float(v), 4) for v in row] for row in art12_p[m_global].tolist()],
                })
                words.append(m["kata"] + "".join(lm["kata"] for lm in long_moras))
                m_global += 1 + len(long_moras)
                k = kk

            phrases.append({
                "segments": segs,
                "intonation": "question" if ph_is_q else "statement",
                "pause": round(pause_s, 3),
                "words": words,
            })

        return {"phrases": phrases, "f0Hz": round(f0_base, 2), "segMeta": seg_meta, "hasQ": is_q}

    def build_override(self, req: dict) -> dict:
        t0 = time.time()
        planned = req.get("planSegments", [])
        seg_meta = req.get("segMeta") or req.get("sylMeta") or []
        f0_base = float(req.get("f0Hz", 84.5))
        has_q = bool(req.get("hasQ", False))
        if not planned or not seg_meta:
            return {"applied": False, "ms": round((time.time() - t0) * 1000.0, 1)}

        raw_knots = []
        bspans = []
        ssplines = []
        n_p = min(len(planned), len(seg_meta))
        for i in range(n_p):
            m = seg_meta[i]
            if not m:
                continue
            if m.get("is_onset") and m.get("on4"):
                on4 = m["on4"]
                if max(abs(x) for x in on4) > 0.03:
                    d4 = [round(float(x), 4) if abs(x) > 0.025 else 0.0 for x in on4]
                    ssplines.append({
                        "segIdx": i,
                        "dOn": [0.0] * 8, "dMid": [0.0] * 8, "dOff": [0.0] * 8,
                        "dOnExt": d4, "dMidExt": d4, "dOffExt": d4,
                        "allowConsonant": True,
                    })
                continue

            p_item = planned[i]
            t0_s = float(p_item[2]) if isinstance(p_item, list) else float(p_item["t0"])
            t1_s = float(p_item[3]) if isinstance(p_item, list) else float(p_item["t1"])
            dur = t1_s - t0_s
            if dur <= 0.008:
                continue

            st_list = m.get("st_list", [])
            ph_i = int(m.get("ph_idx", 0))
            nm = len(st_list)
            for mi, (st0, st1, st2) in enumerate(st_list):
                sub_t0 = t0_s + (mi / nm) * dur
                sub_d = dur / nm
                for fr, st_v in ((0.12, st0), (0.32, 0.5 * (st0 + st1)), (0.52, st1), (0.72, 0.5 * (st1 + st2)), (0.90, st2)):
                    raw_knots.append((sub_t0 + fr * sub_d, st_v, ph_i))

            if "breath" in m:
                bspans.append([round(t0_s, 4), round(t1_s, 4), round(float(m["breath"]), 4)])

            if m.get("is_nuc") and "art12" in m:
                sp12 = np.array(m["art12"], dtype=np.float64)
                sp12[np.abs(sp12) < 0.025] = 0.0
                if float(np.abs(sp12).max()) > 1e-4:
                    sp8, sp4 = sp12[:, :8], sp12[:, 8:]
                    ssplines.append({
                        "segIdx": i,
                        "dOn": [round(float(x), 4) for x in sp8[0]],
                        "dMid": [round(float(x), 4) for x in sp8[1]],
                        "dOff": [round(float(x), 4) for x in sp8[2]],
                        "dOnExt": [round(float(x), 4) for x in sp4[0]],
                        "dMidExt": [round(float(x), 4) for x in sp4[1]],
                        "dOffExt": [round(float(x), 4) for x in sp4[2]],
                    })

        sm_w = float(self.cfg.get("smooth_w", 0.12))
        f0_knots = []
        for i, (t_i, st_i, ph_i) in enumerate(raw_knots):
            w_c = 1.0 - 2.0 * sm_w
            w_s, v_s = w_c, w_c * st_i
            if i > 0 and raw_knots[i - 1][2] == ph_i:
                w_s += sm_w
                v_s += sm_w * raw_knots[i - 1][1]
            if i + 1 < len(raw_knots) and raw_knots[i + 1][2] == ph_i:
                w_s += sm_w
                v_s += sm_w * raw_knots[i + 1][1]
            kf = f0_base * (2.0 ** ((v_s / w_s) / 12.0))
            if not f0_knots or t_i > f0_knots[-1][0] + 0.008:
                f0_knots.append([round(t_i, 4), round(kf, 2)])

        ov = {
            "f0Knots": f0_knots,
            "f0Strength": self.cfg.get("f0_strength", 4.2),
            "endBr": self.cfg.get("end_br", 0.78),
            "hasQ": has_q,
        }
        if ssplines:
            ov["segSplines"] = ssplines
        if bspans:
            ov["breathSpans"] = bspans

        return {
            "applied": True,
            "model": f"{os.path.basename(self.ckpt_path)}:v{self.version}",
            "ms": round((time.time() - t0) * 1000.0, 1),
            "override": ov,
        }


def make_handler(engine: JapaneseProsodyEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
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
                    "model": os.path.basename(engine.ckpt_path),
                    "version": engine.version,
                    "g2p": engine.g2p_name,
                    "device": str(engine.device),
                })
            else:
                self._send(404, {"error": f"not found: {self.path}"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                p = self.path.rstrip("/")
                if p == "/rephrase":
                    t0 = time.time()
                    res = engine.plan_phrases_and_meta(
                        str(req.get("text", "")),
                        bool(req.get("female", False)),
                        float(req.get("f0", 0.0) or 0.0),
                    )
                    if res is None:
                        self._send(200, {"phrases": [], "ms": round((time.time() - t0) * 1000.0, 1)})
                    else:
                        res["ms"] = round((time.time() - t0) * 1000.0, 1)
                        self._send(200, res)
                elif p == "/prosody":
                    self._send(200, engine.build_override(req))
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
    ap.add_argument("--port", type=int, default=8769)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    args = ap.parse_args()
    eng = JapaneseProsodyEngine(args.ckpt)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng))
    print(f"[Prosody-JA Server] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
