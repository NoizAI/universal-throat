#!/usr/bin/env python3
"""Local Mandarin Neural Prosody, Phrasing & 12-Ch Articulation Server (http://127.0.0.1:8768).
Runs dedicated 6.72M MandarinProsodyConformerV2 (`prosody-zh.pt`, trained on
hexgrad/Kokoro-82M-v1.1-zh + AISHELL-3), completely independent of English G384 (`127.0.0.1:8766`)
so English is 100% untouched.

Endpoints:
  GET  /health   -> {"ok": true, "model": ..., "version": 2, "g2p": ..., "device": ...}
  POST /rephrase -> {"text": ..., "female": bool, "f0": float} -> {"phrases": [...], "f0Hz": float, "sylMeta": ...}
  POST /prosody  -> {"text": ..., "phrases": [...], "planSegments": [...], "female": bool, "f0Hz": float, "sylMeta": ...}
                    -> {"applied": true, "model": ..., "override": {f0Knots, f0Strength, segSplines, endBr, hasQ, unaspiratedAbdScale}}
"""
import argparse, gzip, json, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import torch

try:
    import jieba.posseg as _jieba_psg
    from misaki.zh_frontend import ZHFrontend as _ZHFrontend
    _HAS_ZHF = True
except Exception:
    _jieba_psg = None
    _ZHFrontend = None
    _HAS_ZHF = False

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import zh_prosody_net as zpn

DEFAULT_CKPT = os.path.join(HERE, "prosody-zh.pt")
LEXICON_PATH = os.path.join(REPO, "public/data/mandarin.txt.gz")

INITIALS_MAP = {
    "b": ("p", False), "p": ("p", True), "m": ("m", None), "f": ("f", None),
    "d": ("t", False), "t": ("t", True), "n": ("n", None), "l": ("l", None),
    "g": ("k", False), "k": ("k", True), "h": ("x", None),
    "j": ("tɕ", False), "q": ("tɕ", True), "x": ("ɕ", None),
    "zh": ("tʂ", False), "ch": ("tʂ", True), "sh": ("ʂ", None), "r": ("ɻ", None),
    "z": ("ts", False), "c": ("ts", True), "s": ("s", None),
}
FINALS_MAP = {
    "a": ([], "a", []), "o": (["w"], "ɔ", []), "e": ([], "ɤ", []), "i": ([], "i", []),
    "u": ([], "u̠", []), "v": ([], "y", []), "er": ([], "ɝ", []),
    "ai": ([], "aɪ", []), "ei": ([], "eɪ", []), "ao": ([], "aʊ̠", []), "ou": ([], "əʊ̠", []),
    "an": ([], "a", ["n"]), "en": ([], "ə", ["n"]), "ang": ([], "ɑ", ["ŋ"]),
    "eng": ([], "ɤ", ["ŋ"]), "ong": ([], "ʊ̠", ["ŋ"]),
    "ia": (["j"], "a", []), "io": (["j"], "ɔ", []), "ie": (["j"], "ɛ", []),
    "iao": (["j"], "aʊ̠", []), "iu": (["j"], "əʊ̠", []), "iou": (["j"], "əʊ̠", []),
    "ian": (["j"], "ɛ", ["n"]), "in": ([], "i", ["n"]), "iang": (["j"], "ɑ", ["ŋ"]),
    "ing": ([], "i", ["ŋ"]), "iong": (["j"], "ʊ̠", ["ŋ"]),
    "ua": (["w"], "a", []), "uo": (["w"], "ɔ", []), "uai": (["w"], "aɪ", []),
    "ui": (["w"], "eɪ", []), "uei": (["w"], "eɪ", []), "uan": (["w"], "a", ["n"]),
    "un": (["w"], "ə", ["n"]), "uen": (["w"], "ə", ["n"]), "uang": (["w"], "ɑ", ["ŋ"]),
    "ueng": (["w"], "ə", ["ŋ"]), "ve": (["ɥ"], "ɛ", []), "ue": (["ɥ"], "ɛ", []),
    "van": (["ɥ"], "ɛ", ["n"]), "vn": ([], "y", ["n"]),
    "n": ([], "ə", ["n"]), "ng": ([], "ə", ["n"]), "m": ([], "ə", ["n"]),
}
RISING_MAP = {
    ("j", "a"): "ia", ("j", "ɛ"): "iɛ", ("j", "ɑ"): "iɑ", ("j", "ʊ̠"): "iʊ̠",
    ("w", "a"): "u̠a", ("w", "ɔ"): "u̠ɔ", ("w", "ɑ"): "u̠ɑ", ("w", "ə"): "u̠ə",
    ("ɥ", "ɛ"): "yɛ",
    ("j", "aʊ̠"): "iaʊ̠", ("j", "əʊ̠"): "iəʊ̠", ("w", "aɪ"): "u̠aɪ", ("w", "eɪ"): "u̠eɪ",
}
UNFOLD_Y = {"ia": ("j", "a"), "iɛ": ("j", "ɛ"), "iɑ": ("j", "ɑ"), "iaʊ̠": ("j", "aʊ̠"), "iəʊ̠": ("j", "əʊ̠")}
UNFOLD_W = {"u̠a": ("w", "a"), "u̠ɔ": ("w", "ɔ"), "u̠ɑ": ("w", "ɑ"), "u̠ə": ("w", "ə"), "u̠aɪ": ("w", "aɪ"), "u̠eɪ": ("w", "eɪ")}
OPEN_HIATUS_NUCS = {"əɝ", "aɝ", "ɤ", "a", "ɑ", "aɪ", "aʊ̠", "əʊ̠", "ə"}
FUNC_WORDS = set("的了在和并是把着过给对从向为而与也就都还能可有这那地得")
ERHUA_AFTER = set("哪这那")
ER_SYLLABLE_AFTER = set("女婴孤幼男健宠胎孙侄托")
ER_PREFIX_FOLLOW = set("童女子歌科媳孙戏话")
DEGREE_WORDS = (
    "很", "太", "真", "挺", "好", "多", "更", "最", "极", "蛮", "超", "够", "越",
    "那么", "这么", "多么", "非常", "特别", "比较", "有点", "这样", "那样",
)
PUNCT_BREAK = set("，。！？；：、,.!?;:—…\n")


def is_han(c: str) -> bool:
    cp = ord(c)
    return (0x3400 <= cp <= 0x4DBF) or (0x4E00 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF)


def tone_of(py: str) -> int:
    return int(py[-1]) if py and py[-1].isdigit() else 5


def set_tone(py: str, t: int) -> str:
    return py[:-1] + str(t) if py and py[-1].isdigit() else py


def tone_st_curve(t: int, is_final: bool, prev_t: int, next_t: int):
    if t == 1: return [2.8, 3.0, 2.7]
    if t == 2: return [-1.2, -0.3, 3.0]
    if t == 3:
        return [-2.0, -4.4, -1.2] if is_final else [-1.8, -4.2, -3.4]
    if t == 4:
        end_st = -2.4 if next_t == 4 else -3.9
        return [3.8, 0.8, end_st]
    if prev_t == 1: return [-0.5, -1.5, -2.0]
    if prev_t == 2: return [0.8, -0.5, -1.2]
    if prev_t == 3: return [1.2, 1.4, 0.8]
    if prev_t == 4: return [-2.5, -3.5, -3.8]
    return [-0.5, -1.0, -1.5]


def py_to_segs(py: str, tone: int):
    body = py.rstrip("012345").replace("ü", "v")
    ini = ""
    for cand in ("zh", "ch", "sh"):
        if body.startswith(cand) and len(body) > len(cand):
            ini = cand
            break
    if not ini and len(body) > 1 and (body[0] in INITIALS_MAP or body[0] in ("y", "w")):
        ini = body[0]
    fin = body[len(ini):] if ini else body
    if ini == "y":
        if fin in ("i", "in", "ing"): pass
        elif fin.startswith("u"): fin = "v" + fin[1:]
        elif not fin.startswith("i"): fin = "i" + fin
        ini = ""
    elif ini == "w":
        if fin == "u": pass
        elif fin == "o": fin = "uo"
        else: fin = "u" + fin
        ini = ""
    elif ini in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]

    apical = ini in ("z", "c", "s", "zh", "ch", "sh", "r") and fin == "i"
    if apical:
        glide, nuc, coda = [], ("ɿ" if ini in ("z", "c", "s") else "ʅ"), []
    else:
        if fin not in FINALS_MAP:
            return None
        glide, nuc, coda = FINALS_MAP[fin]
    if fin == "er":
        nuc = "aɝ" if tone == 4 else "əɝ"
    if tone == 5 and nuc == "ɤ":
        nuc = "ə"
    if len(glide) == 1 and (glide[0], nuc) in RISING_MAP:
        nuc = RISING_MAP[(glide[0], nuc)]
        glide = []

    onset = []
    if ini in INITIALS_MAP:
        ipa, asp = INITIALS_MAP[ini]
        seg = {"ipa": ipa}
        if asp is not None:
            seg["aspirated"] = asp
        if asp is True:
            seg["vot"] = 0.072
        onset.append(seg)
    for g in glide:
        onset.append({"ipa": g})
    return onset, {"ipa": nuc, "stress": 0 if tone == 5 else 1}, [{"ipa": c} for c in coda]


class MandarinLexiconPy:
    def __init__(self, path: str = LEXICON_PATH):
        self.chars = {}
        self.phrases = {}
        self.longest = 1
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for ln in f:
                ln = ln.rstrip("\n")
                if "\t" not in ln:
                    continue
                w, py = ln.split("\t", 1)
                syls = [s for s in py.split(" ") if s]
                if len(w) == 1 and len(syls) == 1:
                    self.chars[w] = syls[0]
                elif len(w) == len(syls) and len(w) > 1:
                    self.longest = max(self.longest, len(w))
                    self.phrases[w] = syls

    def text_to_syllables(self, text: str):
        syls = []
        i = 0
        n_txt = len(text)
        while i < n_txt:
            if is_han(text[i]):
                j = i
                while j < n_txt and is_han(text[j]):
                    j += 1
                run = text[i:j]
                # Longest phrase match + word boundaries
                pys, from_ph, w_ends = [], [], []
                k = 0
                while k < len(run):
                    took = False
                    for L in range(min(self.longest, len(run) - k), 1, -1):
                        w = run[k:k + L]
                        if w in self.phrases:
                            pys.extend(self.phrases[w])
                            from_ph.extend([True] * L)
                            w_ends.extend([False] * (L - 1) + [True])
                            k += L
                            took = True
                            break
                    if not took:
                        pys.append(self.chars.get(run[k], ""))
                        from_ph.append(False)
                        w_ends.append(True)
                        k += 1
                # Degree word + 长 -> chang2
                for k in range(1, len(run)):
                    if run[k] == "长" and not from_ph[k]:
                        before = run[max(0, k - 2):k]
                        if any(before.endswith(dw) for dw in DEGREE_WORDS):
                            pys[k] = "chang2"
                # 不 / 一 sandhi
                for k in range(len(run)):
                    nxt = tone_of(pys[k + 1]) if k + 1 < len(run) else None
                    if run[k] == "不" and nxt == 4:
                        pys[k] = set_tone(pys[k], 2)
                    elif run[k] == "一" and nxt == 4:
                        pys[k] = set_tone(pys[k], 2)
                    elif run[k] == "一" and nxt in (1, 2, 3):
                        pys[k] = set_tone(pys[k], 4)
                # Third-tone sandhi
                k = 0
                while k < len(pys):
                    m = k
                    while m < len(pys) and tone_of(pys[m]) == 3 and pys[m]:
                        m += 1
                    for ti in range(k, max(k, m - 1)):
                        pys[ti] = set_tone(pys[ti], 2)
                    k = max(m, k + 1)

                # Build syllable dicts with fixed 儿童 erhua guard
                for k, (ch, py, is_ph, we) in enumerate(zip(run, pys, from_ph, w_ends)):
                    if not py:
                        continue
                    prev_ch = run[k - 1] if k > 0 else None
                    next_ch = run[k + 1] if k + 1 < len(run) else None
                    erhua = (
                        ch == "儿"
                        and prev_ch is not None
                        and (next_ch is None or next_ch not in ER_PREFIX_FOLLOW)
                        and (prev_ch in ERHUA_AFTER or (prev_ch not in ER_SYLLABLE_AFTER and (py == "er5" or not is_ph)))
                    )
                    if erhua and syls:
                        syls[-1]["coda"] = [{"ipa": "ɻ"}]
                        syls[-1]["text"] += "儿"
                        if we:
                            syls[-1]["wordEnd"] = True
                        continue
                    t = tone_of(py)
                    parts = py_to_segs(py, t)
                    if parts is None:
                        continue
                    onset, nuc, coda = parts
                    syls.append({
                        "text": ch, "onset": onset, "nucleus": nuc, "coda": coda,
                        "tone": t, "wordEnd": we, "phraseEnd": False,
                    })
                i = j
            else:
                if text[i] in PUNCT_BREAK and syls:
                    syls[-1]["phraseEnd"] = True
                i += 1
        if syls:
            syls[-1]["phraseEnd"] = True
        return syls


def _zhf_text_to_syllables(zhf, text: str):
    """Use Kokoro-82M-v1.1-zh ZHFrontend (jieba POS + polyphone + tone sandhi) when available."""
    syls = []
    for seg in re.findall(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+", text):
        if "\u4e00" <= seg[0] <= "\u9fff":
            seg_cut = [(w.word, w.flag) for w in _jieba_psg.lcut(seg)]
            seg_cut = zhf.tone_modifier.pre_merge_for_modify(seg_cut)
            for wi, (word, pos) in enumerate(seg_cut):
                inis, fins = zhf._get_initials_finals(word)
                if word == "地":
                    next_pos = seg_cut[wi + 1][1] if wi + 1 < len(seg_cut) else None
                    if next_pos is None or next_pos[0] in ("n", "j", "s", "f"):
                        inis, fins = ["d"], ["i4"]
                pys_raw = []
                for ini, fin in zip(inis, fins):
                    f_clean = fin.replace("iii", "i").replace("ii", "i").replace("iou", "iu").replace("uei", "ui").replace("uen", "un")
                    pys_raw.append(ini + f_clean)
                try:
                    pys_mod = zhf.tone_modifier.modified_tone(word, pos, pys_raw)
                except Exception:
                    pys_mod = pys_raw
                for ci, (ch, ini, fin, pym) in enumerate(zip(word, inis, fins, pys_mod)):
                    t = int(pym[-1]) if pym and pym[-1].isdigit() else (int(fin[-1]) if fin and fin[-1].isdigit() else 5)
                    f_base = fin.rstrip("12345").replace("iii", "i").replace("ii", "i")
                    if ini == "":
                        if f_base == "i": py_use = f"yi{t}"
                        elif f_base == "in": py_use = f"yin{t}"
                        elif f_base == "ing": py_use = f"ying{t}"
                        elif f_base.startswith("i"): py_use = f"y{f_base[1:]}{t}"
                        elif f_base == "u": py_use = f"wu{t}"
                        elif f_base.startswith("u"): py_use = f"w{f_base[1:]}{t}"
                        elif f_base.startswith("v"): py_use = f"yu{f_base[1:]}{t}"
                        else: py_use = f"{f_base}{t}"
                    else:
                        f_norm = f_base.replace("iou", "iu").replace("uei", "ui").replace("uen", "un")
                        if ini in ("j", "q", "x") and f_norm.startswith("v"):
                            f_norm = "u" + f_norm[1:]
                        py_use = f"{ini}{f_norm}{t}"
                    parts = py_to_segs(py_use, t)
                    if parts is None:
                        continue
                    onset, nuc, coda = parts
                    syls.append({
                        "text": ch, "onset": onset, "nucleus": nuc, "coda": coda,
                        "tone": t, "wordEnd": (ci == len(word) - 1), "phraseEnd": False,
                    })
        else:
            if any(c in PUNCT_BREAK for c in seg) and syls:
                syls[-1]["phraseEnd"] = True
    if syls:
        syls[-1]["phraseEnd"] = True
    for i in range(len(syls) - 1):
        if not syls[i]["phraseEnd"] and syls[i]["tone"] == 3 and syls[i + 1]["tone"] == 3:
            syls[i]["tone"] = 2
    return syls


class MandarinProsodyEngine:
    def __init__(self, ckpt_path: str = DEFAULT_CKPT, device: str = "auto"):
        if device == "auto":
            use_cuda = False
            if torch.cuda.is_available():
                try:
                    free_b, _ = torch.cuda.mem_get_info()
                    use_cuda = free_b >= 1500 * 1024 * 1024
                except Exception:
                    use_cuda = False
            self.device = torch.device("cuda" if use_cuda else "cpu")
        else:
            self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.lock = threading.Lock()
        self.lex = MandarinLexiconPy()
        self.zhf = _ZHFrontend() if _HAS_ZHF else None
        self.g2p_name = "zh_frontend_v1.1" if self.zhf is not None else "mandarin_lexicon"
        self.ckpt_path = ckpt_path
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.version = int(ck.get("version", 1))
        self.cfg = ck["cfg"]
        self.bert_tok = None
        self.bert_model = None
        self.bert_name = None
        if self.version >= 3:
            self.model = zpn.MandarinProsodyConformerV3(
                d_model=ck["d_model"], n_blocks=ck["n_blocks"], n_heads=ck["n_heads"], kernel=ck["kernel"],
                dropout=0.0, bert_dim=int(ck.get("bert_dim", 768)),
            ).to(self.device).eval()
            self.art12_max = np.array(self.cfg.get("art12_max_delta", ck.get("art12_max_delta", zpn.ART12_V3_MAX_DELTA)), dtype=np.float32)
            self.onset12_max = np.array(self.cfg.get("onset12_max_delta", ck.get("onset12_max_delta", zpn.ONSET12_MAX_DELTA)), dtype=np.float32)
            self.coda8_max = np.array(self.cfg.get("coda8_max_delta", ck.get("coda8_max_delta", zpn.CODA8_MAX_DELTA)), dtype=np.float32)
            self.onset4_max = None
            bname = ck.get("bert_model", "hfl/rbt3")
            if bname:
                try:
                    from transformers import AutoTokenizer, AutoModel
                    try:
                        self.bert_tok = AutoTokenizer.from_pretrained(bname, use_fast=True, local_files_only=True)
                        self.bert_model = AutoModel.from_pretrained(bname, local_files_only=True).to(self.device).eval()
                    except Exception:
                        self.bert_tok = AutoTokenizer.from_pretrained(bname, use_fast=True)
                        self.bert_model = AutoModel.from_pretrained(bname).to(self.device).eval()
                    self.bert_name = bname
                except Exception as e:
                    print(f"[Prosody-ZH Server] Warning: {bname} unavailable ({e}); using zero-BERT fallback", flush=True)
        elif self.version >= 2:
            self.model = zpn.MandarinProsodyConformerV2(
                d_model=ck["d_model"], n_blocks=ck["n_blocks"], n_heads=ck["n_heads"], kernel=ck["kernel"], dropout=0.0
            ).to(self.device).eval()
            self.art12_max = np.array(ck.get("art12_max_delta", zpn.ART12_MAX_DELTA), dtype=np.float32)
            self.onset4_max = np.array(ck.get("onset4_max_delta", zpn.ONSET4_MAX_DELTA), dtype=np.float32)
            self.onset12_max = None
            self.coda8_max = None
        else:
            self.model = zpn.MandarinProsodyConformer(
                d_model=ck["d_model"], n_blocks=ck["n_blocks"], n_heads=ck["n_heads"], kernel=ck["kernel"], dropout=0.0
            ).to(self.device).eval()
            self.art12_max = None
            self.onset4_max = None
            self.onset12_max = None
            self.coda8_max = None
        self.model.load_state_dict(ck["state_dict"])
        self._warmup()
        print(
            f"[Prosody-ZH Server] Loaded {os.path.basename(ckpt_path)} (v{self.version}, g2p={self.g2p_name}, bert={self.bert_name or 'none'}) on {self.device}",
            flush=True,
        )

    def _warmup(self):
        with self.lock, torch.inference_mode():
            c = torch.zeros((1, 8, 6), dtype=torch.long, device=self.device)
            k = torch.zeros((1, 8, 16), dtype=torch.float32, device=self.device)
            ln = torch.tensor([8], dtype=torch.long, device=self.device)
            if self.version >= 3:
                b = torch.zeros((1, 8, int(getattr(self.model, "bert_dim", 768))), dtype=torch.float32, device=self.device) if self.bert_model is not None else None
                _ = self.model(c, k, ln, bert_emb=b)
                if self.bert_model is not None and self.bert_tok is not None:
                    enc = self.bert_tok("你好世界", return_tensors="pt")
                    _ = self.bert_model(**{kk: vv.to(self.device) for kk, vv in enc.items()})
            else:
                _ = self.model(c, k, ln)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _extract_bert_emb(self, text: str, syls: list):
        if self.bert_model is None or self.bert_tok is None:
            return None
        enc = self.bert_tok(text, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=256)
        offs = enc.pop("offset_mapping")[0].tolist()
        hs = self.bert_model(**{k: v.to(self.device) for k, v in enc.items()}).last_hidden_state[0].cpu().numpy()
        mean_h = hs[1:-1].mean(axis=0) if len(hs) > 2 else hs[0]
        bert_arr = np.zeros((len(syls), hs.shape[-1]), dtype=np.float32)
        pos = 0
        for si, s in enumerate(syls):
            w = s["text"]
            found = text.find(w, pos)
            if found >= 0:
                cs, ce = found, found + len(w)
                pos = ce
            else:
                cs, ce = pos, pos + len(w)
            sel = [ti for ti, (a, b) in enumerate(offs) if b > a and b > cs and a < ce]
            bert_arr[si] = hs[sel].mean(axis=0) if sel else mean_h
        return torch.from_numpy(bert_arr).unsqueeze(0).to(self.device)

    def _text_to_syllables(self, text: str):
        if self.zhf is not None:
            try:
                syls = _zhf_text_to_syllables(self.zhf, text)
                if syls:
                    return syls
            except Exception:
                pass
        return self.lex.text_to_syllables(text)

    def plan_phrases_and_meta(self, text: str, female: bool, f0_req: float = 0.0):
        syls = self._text_to_syllables(text)
        if not syls:
            return None
        cfg = self.cfg
        is_q = ("?" in text or "？" in text or "吗" in text)
        default_f0 = cfg["f0_f"] if female else cfg["f0_m"]
        # Respect explicit user F0 slider shift while anchoring default 168/84.5 to calibrated Mandarin register
        if f0_req > 40.0:
            ref_ui = 168.0 if female else 84.5
            f0_base = default_f0 * (f0_req / ref_ui)
        else:
            f0_base = default_f0

        enc_syls = [{
            "onset": [o["ipa"] for o in s["onset"]],
            "onset_asp": [o.get("aspirated") for o in s["onset"]],
            "nuc": s["nucleus"]["ipa"],
            "coda": [c["ipa"] for c in s["coda"]],
            "tone": int(s["tone"]),
            "wordEnd": bool(s["wordEnd"]),
            "phraseEnd": bool(s["phraseEnd"]),
        } for s in syls]

        cat, cont = zpn.encode_syllables(enc_syls, female, is_q)
        with self.lock, torch.inference_mode():
            if self.version >= 3:
                bert_t = self._extract_bert_emb(text, syls)
                out = self.model(
                    torch.from_numpy(cat).unsqueeze(0).to(self.device),
                    torch.from_numpy(cont).unsqueeze(0).to(self.device),
                    torch.tensor([len(enc_syls)], dtype=torch.long, device=self.device),
                    bert_emb=bert_t,
                )
            else:
                out = self.model(
                    torch.from_numpy(cat).unsqueeze(0).to(self.device),
                    torch.from_numpy(cont).unsqueeze(0).to(self.device),
                    torch.tensor([len(enc_syls)], dtype=torch.long, device=self.device),
                )
            f0_p = out["f0"][0].cpu().numpy()
            dur_p = out["dur"][0].cpu().numpy()
            p_probs = torch.softmax(out["pause_logits"][0], dim=-1).cpu().numpy()
            p_dur = out["pause_dur"][0].cpu().numpy()
            if self.version >= 3:
                br_p = out["breath"][0].cpu().numpy()
                art12_p = out["art12"][0].cpu().numpy() * self.art12_max[None, None, :]
                on12_p = out["onset12"][0].cpu().numpy() * self.onset12_max[None, :]
                co8_p = out["coda8"][0].cpu().numpy() * self.coda8_max[None, :]
                on4_p = None
                art8_p = None
            elif self.version >= 2:
                br_p = None
                art12_p = out["art12"][0].cpu().numpy() * self.art12_max[None, None, :]
                on4_p = out["onset4"][0].cpu().numpy() * self.onset4_max[None, :]
                on12_p = None
                co8_p = None
                art8_p = None
            else:
                br_p = None
                art8_p = out["art"][0].cpu().numpy() * zpn.ART_MAX_DELTA[None, None, :]
                art12_p = None
                on4_p = None
                on12_p = None
                co8_p = None

        L = len(syls)
        p_lo = float(cfg.get("pause_lo", 0.08))
        p_hi = float(cfg.get("pause_hi", 0.13))
        min_cut = int(cfg.get("min_cut_span", 10))
        breaks = {}
        for i, s in enumerate(syls):
            if s["phraseEnd"]:
                breaks[i] = float(np.clip(p_lo + 0.12 * p_dur[i], p_lo, p_hi))

        start = 0
        while start < L:
            end = start
            while end < L and end not in breaks:
                end += 1
            span_end = min(end, L - 1)
            span_len = span_end - start + 1
            if span_len >= min_cut:
                best_i, best_sc = None, 0.0
                for i in range(start + 2, span_end - 2):
                    pb = float(p_probs[i, 2] + 0.45 * p_probs[i, 1])
                    if syls[i]["wordEnd"]:
                        pb *= 1.35
                    frac = (i - start + 1) / float(span_len)
                    sc = pb * (1.0 - 0.35 * abs(frac - 0.5))
                    if sc > best_sc and pb >= 0.45:
                        best_sc, best_i = sc, i
                if best_i is not None:
                    breaks[best_i] = float(np.clip(0.03 + 0.14 * p_dur[best_i], 0.03, 0.07))
            start = span_end + 1

        a_macro = cfg["a_macro_f"] if female else cfg["a_macro_m"]
        a_local = cfg["a_local"]
        a_dur_f = cfg.get("a_dur_f", cfg.get("a_dur", 0.24))
        a_dur_i = cfg.get("a_dur_i", 0.26)
        tone_sc = float(cfg.get("tone_scale", 0.90))
        br_hi = float(cfg.get("br_hi", 1.18))
        br_lo = float(cfg.get("br_lo", 0.86))
        cons_scale = cfg["cons_scale"]
        dur_nuc_zm = dur_p[:, 1] - float(np.mean(dur_p[:, 1]))
        dur_ini_zm = dur_p[:, 0] - float(np.mean(dur_p[:, 0]))
        macro_zm = f0_p[:, 0] - float(np.mean(f0_p[:, 0]))

        ph_ranges = []
        ps0 = 0
        for i in range(L):
            if i in breaks or i == L - 1:
                ph_ranges.append((ps0, i + 1, breaks.get(i, 0.14)))
                ps0 = i + 1

        phrases, syl_meta = [], []
        for pi_idx, (st, en, pause_s) in enumerate(ph_ranges):
            n_g = en - st
            ph_is_q = is_q and (pi_idx == len(ph_ranges) - 1)
            segs, words = [], []
            for k, i in enumerate(range(st, en)):
                s = syls[i]
                t = int(s["tone"])
                prev_t = int(syls[i - 1]["tone"]) if k > 0 else 0
                next_t = int(syls[i + 1]["tone"]) if k + 1 < n_g else 0
                last = (k + 1 == n_g)
                lengthen = bool(s["wordEnd"]) and not last

                on_mul = float(np.exp(np.clip(a_dur_i * dur_ini_zm[i], -0.22, 0.24)))
                orig_onsets = s["onset"]
                nuc_ipa = s["nucleus"]["ipa"]
                has_onset = len(orig_onsets) > 0

                for o in orig_onsets:
                    ipa = o["ipa"]
                    asp = o.get("aspirated")
                    if ipa == "x":
                        seg = {"ipa": "h"}
                        d0 = cons_scale.get("h_open", cons_scale.get("x", 0.078))
                    else:
                        seg = {"ipa": ipa}
                        if ipa in ("p", "t", "k") and asp is False: d0 = cons_scale["stop_u"]
                        elif ipa in ("p", "t", "k") and asp is True: d0 = cons_scale["stop_a"]
                        elif ipa in ("tɕ", "tʂ", "ts") and asp is False: d0 = cons_scale["aff_u"]
                        elif ipa in ("tɕ", "tʂ", "ts") and asp is True: d0 = cons_scale["aff_a"]
                        elif ipa == "f": d0 = cons_scale["f"]
                        elif ipa in ("ʂ", "ɕ", "s"): d0 = cons_scale["sib"]
                        elif ipa in ("m", "n"): d0 = cons_scale.get("nas_on", cons_scale.get("son", 0.092))
                        elif ipa == "ɻ": d0 = cons_scale.get("r_on", cons_scale.get("son", 0.072))
                        elif ipa == "l": d0 = cons_scale.get("l_on", cons_scale.get("son", 0.052))
                        else: d0 = 0.065
                    # Omit 'aspirated' on unaspirated affricates so planner uses crisp affricate_folds (0.36)
                    if self.version >= 2 and ipa in ("tɕ", "tʂ", "ts") and asp is False:
                        pass
                    elif asp is not None:
                        seg["aspirated"] = asp
                    if "vot" in o:
                        v_use = (
                            cfg.get("vot_aff", 0.046)
                            if (self.version >= 2 and ipa in ("tɕ", "tʂ", "ts"))
                            else cfg.get("vot_stop", cfg.get("vot", 0.072))
                        )
                        seg["vot"] = round(v_use, 4)
                    seg["dur"] = round(float(np.clip(d0 * on_mul, 0.022, 0.145)), 4)
                    segs.append(seg)
                    if self.version >= 3:
                        syl_meta.append({"is_onset": True, "on12": [round(float(x), 4) for x in on12_p[i]]})
                    elif self.version >= 2:
                        syl_meta.append({"is_onset": True, "on4": [round(float(x), 4) for x in on4_p[i]]})
                    else:
                        syl_meta.append(None)

                rem_ipa = nuc_ipa
                glide_sub = 0.0
                if self.version >= 2 and not has_onset:
                    if nuc_ipa in UNFOLD_Y:
                        g_ipa, rem_ipa = UNFOLD_Y[nuc_ipa]
                        segs.append({"ipa": g_ipa, "dur": 0.042}); syl_meta.append({"is_onset": True, "on4": None})
                        glide_sub = 0.030
                    elif nuc_ipa in UNFOLD_W:
                        g_ipa, rem_ipa = UNFOLD_W[nuc_ipa]
                        segs.append({"ipa": g_ipa, "dur": 0.046}); syl_meta.append({"is_onset": True, "on4": None})
                        glide_sub = 0.032
                    elif nuc_ipa == "i" and k > 0:
                        segs.append({"ipa": "j", "dur": 0.036}); syl_meta.append({"is_onset": True, "on4": None})
                        glide_sub = 0.018
                    elif nuc_ipa == "u̠" and k > 0:
                        segs.append({"ipa": "w", "dur": 0.042}); syl_meta.append({"is_onset": True, "on4": None})
                        glide_sub = 0.020
                    elif nuc_ipa in ("y", "yɛ") and k > 0:
                        segs.append({"ipa": "ɥ", "dur": 0.032}); syl_meta.append({"is_onset": True, "on4": None})
                        glide_sub = 0.016
                    elif nuc_ipa in OPEN_HIATUS_NUCS and k > 0:
                        segs.append({"ipa": "ʔ", "dur": 0.014}); syl_meta.append({"is_onset": True, "on4": None})

                is_diph = zpn.EXP_LEN.get(rem_ipa, 1) > 1
                nuc_sc = cfg.get("nuc_scale_f" if female else "nuc_scale_m", cfg.get("nuc_scale", cfg.get("nuc_scale_glob", 1.34)))
                if t == 5:
                    base_d = (0.104 if is_diph else 0.080) * nuc_sc - glide_sub
                else:
                    base_d = (0.154 if is_diph else 0.138) * nuc_sc - glide_sub
                stretch = 1.09 if lengthen else (1.16 if last else 1.0)
                rhy_mul = float(np.exp(np.clip(a_dur_f * dur_nuc_zm[i], -0.22, 0.26)))
                nuc_d = float(np.clip(base_d * stretch * rhy_mul, 0.058 if t == 5 else 0.090, 0.30))
                segs.append({"ipa": rem_ipa, "dur": round(nuc_d, 4), "stress": 0 if t == 5 else 1})

                st_pts = [v * tone_sc for v in tone_st_curve(t, last, prev_t, next_t)]
                if ph_is_q and last:
                    st_pts = [st_pts[0], st_pts[1] + 1.0, st_pts[2] + 3.0]
                pos_frac = k / max(1, n_g - 1) if n_g > 1 else 0.0
                decl_st = 0.85 - 2.2 * pos_frac
                m_off = float(np.clip(a_macro * macro_zm[i], -2.2, 2.6))
                loc_res = [float(np.clip(a_local * f0_p[i, 1 + r], -1.2, 1.2)) for r in range(3)]
                final_st = [round(float(np.clip(st_pts[r] + decl_st + m_off + loc_res[r], -4.6, 7.5)), 3) for r in range(3)]
                br_arch = br_hi - (br_hi - br_lo) * pos_frac
                if self.version >= 3 and br_p is not None:
                    br_center = float(cfg.get("br_center", 1.04))
                    br_gain = float(cfg.get("br_gain", 0.22))
                    br_t = br_center + br_gain * float(br_p[i, 0]) + 0.35 * (br_arch - 1.02)
                    br_val = round(float(np.clip(br_t, 0.68, 1.38)), 4)
                else:
                    is_func = (s["text"] in FUNC_WORDS) and (not s["phraseEnd"])
                    if t == 5:
                        br_t = br_arch * 0.78
                    elif is_func:
                        br_t = br_arch * 0.88
                    elif lengthen or k == 0:
                        br_t = br_arch * 1.08
                    else:
                        br_t = br_arch * (1.0 + 0.08 * float(np.clip(macro_zm[i] / 2.5, -1.0, 1.0)))
                    br_val = round(float(np.clip(br_t, 0.66, 1.38)), 4)
                if self.version >= 2:
                    sp12 = [[round(float(v), 4) for v in row] for row in art12_p[i].tolist()]
                    syl_meta.append({"st": final_st, "is_nuc": True, "art12": sp12, "breath": br_val, "ph_idx": pi_idx})
                else:
                    sp8 = [[round(float(v), 4) for v in row] for row in art8_p[i].tolist()]
                    syl_meta.append({"st": final_st, "is_nuc": True, "sp": sp8, "breath": br_val, "ph_idx": pi_idx})

                for c in s["coda"]:
                    c0 = cons_scale["coda_n"] if c["ipa"] == "n" else cons_scale["coda_ng"]
                    segs.append({"ipa": c["ipa"], "dur": round(float(c0), 4)})
                    if self.version >= 3 and co8_p is not None:
                        syl_meta.append({"coda_of_prev": True, "coda8": [round(float(x), 4) for x in co8_p[i]]})
                    else:
                        syl_meta.append({"coda_of_prev": True})

                if segs:
                    segs[-1]["wordEnd"] = True
                words.append(s["text"])

            phrases.append({
                "segments": segs,
                "intonation": "question" if ph_is_q else "statement",
                "pause": round(pause_s, 3),
                "words": words,
            })

        res = {"phrases": phrases, "f0Hz": round(f0_base, 2), "sylMeta": syl_meta, "hasQ": is_q}
        ch_f = float(cfg.get("child_f", 0.0)) if female else 0.0
        if ch_f > 0.0:
            res["bodyMix"] = {"female": 1.0, "child": round(ch_f, 4)}
        return res

    def build_override(self, req: dict) -> dict:
        t0 = time.time()
        phrases = req.get("phrases", [])
        planned = req.get("planSegments", [])
        syl_meta = req.get("sylMeta", [])
        f0_base = float(req.get("f0Hz", 91.0))
        has_q = bool(req.get("hasQ", False))
        if not phrases or not planned or not syl_meta:
            return {"applied": False, "ms": round((time.time() - t0) * 1000.0, 1)}

        flat_segs = [s for ph in phrases for s in ph.get("segments", [])]
        spans, seg_p_indices = [], []
        pi = 0
        for s in flat_segs:
            el = zpn.EXP_LEN.get(s["ipa"], 1)
            if pi < len(planned):
                t_s = float(planned[pi]["t0"])
                t_e = float(planned[min(len(planned) - 1, pi + el - 1)]["t1"])
                spans.append((t_s, t_e))
                seg_p_indices.append(list(range(pi, min(len(planned), pi + el))))
                pi += el
            else:
                spans.append((0.0, 0.0))
                seg_p_indices.append([])

        raw_knots = []
        ssplines = []
        bspans = []
        for idx, m in enumerate(syl_meta):
            if not m:
                continue
            if m.get("is_onset"):
                on12 = m.get("on12")
                on4 = m.get("on4")
                p_idxs = seg_p_indices[idx]
                if on12 is not None and p_idxs and max(abs(x) for x in on12) > 0.04:
                    d8 = [round(float(x), 4) if abs(x) > 0.03 else 0.0 for x in on12[:8]]
                    d4 = [round(float(x), 4) if abs(x) > 0.03 else 0.0 for x in on12[8:]]
                    ssplines.append({
                        "segIdx": p_idxs[0],
                        "dOn": d8, "dMid": d8, "dOff": d8,
                        "dOnExt": d4, "dMidExt": d4, "dOffExt": d4,
                        "allowConsonant": True,
                    })
                elif on4 is not None and p_idxs and max(abs(x) for x in on4) > 0.04:
                    d4 = [round(float(x), 4) if abs(x) > 0.03 else 0.0 for x in on4]
                    ssplines.append({
                        "segIdx": p_idxs[0],
                        "dOn": [0.0] * 8, "dMid": [0.0] * 8, "dOff": [0.0] * 8,
                        "dOnExt": d4, "dMidExt": d4, "dOffExt": d4,
                        "allowConsonant": True,
                    })
                continue
            if m.get("coda_of_prev"):
                c8 = m.get("coda8")
                p_idxs = seg_p_indices[idx]
                if c8 is not None and p_idxs and max(abs(x) for x in c8) > 0.04:
                    d8 = [round(float(x), 4) if abs(x) > 0.03 else 0.0 for x in c8]
                    ssplines.append({
                        "segIdx": p_idxs[0],
                        "dOn": d8, "dMid": d8, "dOff": d8,
                        "allowConsonant": True,
                    })
                continue
            if not m.get("is_nuc"):
                continue
            t0_s, t1_s = spans[idx]
            if idx + 1 < len(syl_meta) and syl_meta[idx + 1] and syl_meta[idx + 1].get("coda_of_prev"):
                t1_s = t1_s + 0.55 * max(0.0, spans[idx + 1][1] - t1_s)
            dur = t1_s - t0_s
            if dur > 0.008:
                st0, st1, st2 = m["st"]
                ph_i = int(m.get("ph_idx", 0))
                for fr, st_v in (
                    (0.10, st0),
                    (0.30, 0.5 * (st0 + st1)),
                    (0.52, st1),
                    (0.72, 0.5 * (st1 + st2)),
                    (0.90, st2),
                ):
                    raw_knots.append((t0_s + fr * dur, st_v, ph_i))
                if "breath" in m:
                    bspans.append([round(t0_s, 4), round(t1_s, 4), round(float(m["breath"]), 4)])

            p_idxs = seg_p_indices[idx]
            if "art12" in m:
                sp12 = np.array(m["art12"], dtype=np.float64)
                sp12[np.abs(sp12) < 0.025] = 0.0
                if float(np.abs(sp12).max()) > 1e-4:
                    sp8, sp4 = sp12[:, :8], sp12[:, 8:]
                    def mk(pi_seg, a0, a1, a2, e0, e1, e2):
                        return {
                            "segIdx": pi_seg,
                            "dOn": [round(float(x), 4) for x in a0], "dMid": [round(float(x), 4) for x in a1], "dOff": [round(float(x), 4) for x in a2],
                            "dOnExt": [round(float(x), 4) for x in e0], "dMidExt": [round(float(x), 4) for x in e1], "dOffExt": [round(float(x), 4) for x in e2],
                        }
                    if len(p_idxs) == 1:
                        ssplines.append(mk(p_idxs[0], sp8[0], sp8[1], sp8[2], sp4[0], sp4[1], sp4[2]))
                    elif len(p_idxs) == 2:
                        ssplines.append(mk(p_idxs[0], sp8[0], 0.5*(sp8[0]+sp8[1]), sp8[1], sp4[0], 0.5*(sp4[0]+sp4[1]), sp4[1]))
                        ssplines.append(mk(p_idxs[1], sp8[1], 0.5*(sp8[1]+sp8[2]), sp8[2], sp4[1], 0.5*(sp4[1]+sp4[2]), sp4[2]))
                    elif len(p_idxs) == 3:
                        ssplines.append(mk(p_idxs[0], sp8[0], sp8[0], 0.5*(sp8[0]+sp8[1]), sp4[0], sp4[0], 0.5*(sp4[0]+sp4[1])))
                        ssplines.append(mk(p_idxs[1], 0.5*(sp8[0]+sp8[1]), sp8[1], 0.5*(sp8[1]+sp8[2]), 0.5*(sp4[0]+sp4[1]), sp4[1], 0.5*(sp4[1]+sp4[2])))
                        ssplines.append(mk(p_idxs[2], 0.5*(sp8[1]+sp8[2]), sp8[2], sp8[2], 0.5*(sp4[1]+sp4[2]), sp4[2], sp4[2]))
            elif "sp" in m:
                sp = np.array(m["sp"], dtype=np.float64)
                if float(np.abs(sp).max()) > 1e-4:
                    v0, v1, v2 = sp[0], sp[1], sp[2]
                    if len(p_idxs) == 1:
                        ssplines.append({"segIdx": p_idxs[0], "dOn": [round(float(x), 4) for x in v0], "dMid": [round(float(x), 4) for x in v1], "dOff": [round(float(x), 4) for x in v2]})
                    elif len(p_idxs) == 2:
                        ssplines.append({"segIdx": p_idxs[0], "dOn": [round(float(x), 4) for x in v0], "dMid": [round(float(x), 4) for x in 0.5*(v0+v1)], "dOff": [round(float(x), 4) for x in v1]})
                        ssplines.append({"segIdx": p_idxs[1], "dOn": [round(float(x), 4) for x in v1], "dMid": [round(float(x), 4) for x in 0.5*(v1+v2)], "dOff": [round(float(x), 4) for x in v2]})
                    elif len(p_idxs) == 3:
                        ssplines.append({"segIdx": p_idxs[0], "dOn": [round(float(x), 4) for x in v0], "dMid": [round(float(x), 4) for x in v0], "dOff": [round(float(x), 4) for x in 0.5*(v0+v1)]})
                        ssplines.append({"segIdx": p_idxs[1], "dOn": [round(float(x), 4) for x in 0.5*(v0+v1)], "dMid": [round(float(x), 4) for x in v1], "dOff": [round(float(x), 4) for x in 0.5*(v1+v2)]})
                        ssplines.append({"segIdx": p_idxs[2], "dOn": [round(float(x), 4) for x in 0.5*(v1+v2)], "dMid": [round(float(x), 4) for x in v2], "dOff": [round(float(x), 4) for x in v2]})

        sm_w = float(self.cfg.get("smooth_w", 0.12))
        f0_knots = []
        for i, (t_i, st_i, ph_i) in enumerate(raw_knots):
            w_c = 1.0 - 2.0 * sm_w
            w_s, v_s = w_c, w_c * st_i
            if i > 0 and raw_knots[i - 1][2] == ph_i:
                w_s += sm_w; v_s += sm_w * raw_knots[i - 1][1]
            if i + 1 < len(raw_knots) and raw_knots[i + 1][2] == ph_i:
                w_s += sm_w; v_s += sm_w * raw_knots[i + 1][1]
            kf = f0_base * (2.0 ** ((v_s / w_s) / 12.0))
            if not f0_knots or t_i > f0_knots[-1][0] + 0.008:
                f0_knots.append([round(t_i, 4), round(kf, 2)])

        ov = {
            "f0Knots": f0_knots,
            "f0Strength": self.cfg.get("f0_strength", 4.2),
            "segSplines": ssplines,
            "endBr": self.cfg.get("end_br", 0.78),
            "hasQ": has_q,
        }
        if bspans:
            ov["breathSpans"] = bspans
        if "abd_scale" in self.cfg:
            ov["unaspiratedAbdScale"] = self.cfg["abd_scale"]
        if "fric_abd_scale" in self.cfg and abs(float(self.cfg["fric_abd_scale"]) - 1.0) > 1e-4:
            ov["fricAbdScale"] = float(self.cfg["fric_abd_scale"])

        resp = {
            "applied": True,
            "model": f"{os.path.basename(self.ckpt_path)}:v{self.version}",
            "ms": round((time.time() - t0) * 1000.0, 1),
            "override": ov,
        }
        female_req = bool(req.get("female", f0_base > 145.0))
        pp = self.cfg.get("profile_patch_f" if female_req else "profile_patch_m")
        if isinstance(pp, dict) and pp:
            resp["profilePatch"] = pp
        return resp


def make_handler(engine: MandarinProsodyEngine):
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
                    "bert": engine.bert_name,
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
                        str(req.get("text", "")), bool(req.get("female", False)), float(req.get("f0", 0.0) or 0.0)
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
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    args = ap.parse_args()
    eng = MandarinProsodyEngine(args.ckpt)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng))
    print(f"[Prosody-ZH Server] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
