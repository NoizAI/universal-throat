#!/usr/bin/env python3
"""MandarinProsodyConformer: Dedicated Mandarin Neural Prosody, Phrasing & 8-Ch Articulation Controller.
100% independent of English G384 / prosody-en.chcf.gz (zero English regression possible).
Outputs directly to Chimera's existing ExternalProsodyOverride + phrasing pipeline.
"""
import math, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ONSET_VOCAB = [
    "<none>", "ʔ", "p˭", "pʰ", "m", "f", "t˭", "tʰ", "n", "l",
    "k˭", "kʰ", "x", "tɕ˭", "tɕʰ", "ɕ", "tʂ˭", "tʂʰ", "ʂ", "ɻ",
    "ts˭", "tsʰ", "s", "j", "w", "ɥ", "<unk>",
]
NUC_VOCAB = [
    "<unk>", "a", "ɑ", "ɔ", "ɤ", "ə", "ɛ", "i", "u̠", "ʊ̠", "y", "ɿ", "ʅ", "ɝ",
    "aɪ", "eɪ", "aʊ̠", "əʊ̠", "ia", "iɛ", "iɑ", "iʊ̠", "u̠a", "u̠ɔ", "u̠ɑ", "u̠ə", "yɛ",
    "əɝ", "aɝ", "iaʊ̠", "iəʊ̠", "u̠aɪ", "u̠eɪ", "aʊ", "oʊ", "əʊ", "u", "ʊ", "ɪ", "e", "o",
]
CODA_VOCAB = ["<none>", "n", "ŋ", "ɻ", "<unk>"]

ONSET2ID = {s: i for i, s in enumerate(ONSET_VOCAB)}
NUC2ID = {s: i for i, s in enumerate(NUC_VOCAB)}
CODA2ID = {s: i for i, s in enumerate(CODA_VOCAB)}

EXP_LEN = {
    "u̠aɪ": 3, "u̠eɪ": 3, "iaʊ̠": 3, "iəʊ̠": 3, "iaʊ": 3, "iəʊ": 3, "uaɪ": 3, "ueɪ": 3,
    "aɪ": 2, "aʊ": 2, "ɔɪ": 2, "eɪ": 2, "oʊ": 2, "ia": 2, "iɛ": 2, "iɑ": 2, "iʊ": 2,
    "ua": 2, "uo": 2, "uɑ": 2, "uə": 2, "yɛ": 2, "əɝ": 2, "aɝ": 2, "uɔ": 2,
    "u̠a": 2, "u̠ɔ": 2, "u̠ɑ": 2, "u̠ə": 2, "iʊ̠": 2, "aʊ̠": 2, "əʊ̠": 2, "əʊ": 2,
}

# Physical spline channel ceilings
ART_MAX_DELTA = np.array([0.45, 0.45, 0.35, 0.25, 0.20, 0.25, 0.20, 0.12], dtype=np.float32)
ART12_MAX_DELTA = np.array([
    0.78, 0.55, 0.45, 0.55, 0.50, 0.30, 0.25, 0.22,  # TbX, TbY, Jaw, LipAp, LipWidth, Root, Epilarynx, Velum
    0.85, 0.45, 0.45, 0.40,                          # LipProt, TtX, TtY, TtCurl
], dtype=np.float32)
ONSET4_MAX_DELTA = np.array([0.45, 0.35, 0.38, 0.40], dtype=np.float32)

def onset_key(onset_list, asp_list):
    if not onset_list:
        return "<none>"
    ipa = onset_list[0]
    asp = asp_list[0] if asp_list else None
    if asp is True:
        return ipa + "ʰ"
    if asp is False:
        return ipa + "˭"
    return ipa

def encode_syllables(syls, is_female: bool, is_question: bool = False):
    """Encode Mandarin syllable list into categorical [L, 6] and continuous [L, 16] feature arrays."""
    L = len(syls)
    cat = np.zeros((L, 6), dtype=np.int64)
    cont = np.zeros((L, 16), dtype=np.float32)

    # Identify phrase spans (by explicit phraseEnd or bound==2)
    ph_starts = [0]
    ph_id = [0] * L
    p_cur = 0
    for i, s in enumerate(syls):
        ph_id[i] = p_cur
        if s.get("phraseEnd") or s.get("bound", 0) == 2:
            p_cur += 1
            if i + 1 < L:
                ph_starts.append(i + 1)
    ph_spans = []
    for k, st in enumerate(ph_starts):
        en = ph_starts[k + 1] if k + 1 < len(ph_starts) else L
        ph_spans.append((st, en))

    tones = [int(s.get("tone", 5)) for s in syls]
    for i, s in enumerate(syls):
        ok = onset_key(s.get("onset", []), s.get("onset_asp", []))
        nk = s.get("nuc", "")
        ck = s["coda"][0] if s.get("coda") else "<none>"
        t = tones[i]
        pt = tones[i - 1] if i > 0 else 0
        nt = tones[i + 1] if i + 1 < L else 0
        cat[i] = [
            ONSET2ID.get(ok, ONSET2ID["<unk>"]),
            NUC2ID.get(nk, NUC2ID["<unk>"]),
            CODA2ID.get(ck, CODA2ID["<unk>"]),
            min(5, max(0, t)),
            min(5, max(0, pt)),
            min(5, max(0, nt)),
        ]

        st, en = ph_spans[ph_id[i]]
        plen = max(1, en - st)
        pos_p = i - st
        rem_p = (en - 1) - i
        el = EXP_LEN.get(nk, 1)
        w_end = 1.0 if s.get("wordEnd") or s.get("bound", 0) >= 1 else 0.0
        p_end = 1.0 if (i == en - 1) else 0.0
        prev_we = 1.0 if (i > 0 and (syls[i - 1].get("wordEnd") or syls[i - 1].get("bound", 0) >= 1)) else 0.0
        next_pe = 1.0 if (i + 1 < L and (i + 1 == en - 1)) else 0.0

        cont[i] = [
            1.0 if is_female else 0.0,
            w_end,
            p_end,
            1.0 if is_question else 0.0,
            1.0 if el == 2 else 0.0,
            1.0 if el == 3 else 0.0,
            1.0 if s.get("coda") else 0.0,
            1.0 if t == 5 else 0.0,
            i / max(1.0, L - 1.0),
            pos_p / max(1.0, plen - 1.0),
            min(1.0, pos_p / 12.0),
            min(1.0, rem_p / 12.0),
            min(1.0, plen / 20.0),
            min(1.0, L / 30.0),
            prev_we,
            next_pe,
        ]
    return cat, cont


class ConformerBlock(nn.Module):
    def __init__(self, d_model=192, n_heads=6, kernel=7, dropout=0.1):
        super().__init__()
        self.ff1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_ln = nn.LayerNorm(d_model)
        self.conv_pw1 = nn.Linear(d_model, d_model * 2)
        self.conv_dw = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model)
        self.conv_gn = nn.GroupNorm(8, d_model)
        self.conv_pw2 = nn.Linear(d_model, d_model)
        self.conv_drop = nn.Dropout(dropout)

        self.ff2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.out_ln = nn.LayerNorm(d_model)

    def forward(self, x, pad_mask=None):
        x = x + 0.5 * self.ff1(x)
        h = self.attn_ln(x)
        h, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.attn_drop(h)

        c = self.conv_ln(x)
        c = F.glu(self.conv_pw1(c), dim=-1).transpose(1, 2)
        if pad_mask is not None:
            c = c.masked_fill(pad_mask.unsqueeze(1), 0.0)
        c = self.conv_dw(c)
        c = F.silu(self.conv_gn(c)).transpose(1, 2)
        c = self.conv_drop(self.conv_pw2(c))
        x = x + c

        x = x + 0.5 * self.ff2(x)
        return self.out_ln(x)


class MandarinProsodyConformer(nn.Module):
    def __init__(self, d_model=192, n_blocks=4, n_heads=6, kernel=7, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_blocks = n_blocks
        self.e_onset = nn.Embedding(len(ONSET_VOCAB), 24)
        self.e_nuc = nn.Embedding(len(NUC_VOCAB), 32)
        self.e_coda = nn.Embedding(len(CODA_VOCAB), 12)
        self.e_tone = nn.Embedding(6, 16)
        self.e_ptone = nn.Embedding(6, 12)
        self.e_ntone = nn.Embedding(6, 12)
        in_dim = 24 + 32 + 12 + 16 + 12 + 12 + 16
        self.in_proj = nn.Linear(in_dim, d_model)
        self.in_ln = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList([
            ConformerBlock(d_model, n_heads, kernel, dropout) for _ in range(n_blocks)
        ])
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.post_ln = nn.LayerNorm(d_model)

        # Output heads
        self.head_f0 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        self.head_dur = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 3))
        self.head_pause = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        self.head_art = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 24))
        # Zero-init head_art final layer so Stage 1 starts cleanly with 0 articulation shift!
        nn.init.zeros_(self.head_art[-1].weight)
        nn.init.zeros_(self.head_art[-1].bias)

    def encode(self, cat, cont, lengths):
        emb = torch.cat([
            self.e_onset(cat[..., 0]),
            self.e_nuc(cat[..., 1]),
            self.e_coda(cat[..., 2]),
            self.e_tone(cat[..., 3]),
            self.e_ptone(cat[..., 4]),
            self.e_ntone(cat[..., 5]),
            cont,
        ], dim=-1)
        x = self.in_ln(self.in_proj(emb))
        B, T, _ = x.shape
        pad_mask = torch.arange(T, device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, pad_mask)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        gh, _ = self.gru(packed)
        gh, _ = nn.utils.rnn.pad_packed_sequence(gh, batch_first=True, total_length=T)
        return self.post_ln(x + gh)

    def forward(self, cat, cont, lengths):
        h = self.encode(cat, cont, lengths)
        f0 = self.head_f0(h)  # [B, T, 4]: macro_st, d_on, d_mid, d_off
        dur = 0.55 * torch.tanh(self.head_dur(h))  # [B, T, 3]: log mul onset, nuc, coda
        p_out = self.head_pause(h)
        p_logits = p_out[..., :3]  # none / minor % / major $
        p_dur = 0.40 * torch.sigmoid(p_out[..., 3])
        art = torch.tanh(self.head_art(h)).view(h.shape[0], h.shape[1], 3, 8)
        return {"f0": f0, "dur": dur, "pause_logits": p_logits, "pause_dur": p_dur, "art": art}


class MandarinProsodyConformerV2(nn.Module):
    """6.72M Mandarin Prosody Conformer v2 trained on hexgrad/Kokoro-82M-v1.1-zh + AISHELL-3.
    Predicts F0 (macro + 3-pt local residual), initial + final durations, prosodic pauses,
    12-ch vowel articulation splines (head_art12), and 4-ch onset splines (head_onset4).
    """
    def __init__(self, d_model=256, n_blocks=6, n_heads=8, kernel=7, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.kernel = kernel
        self.e_onset = nn.Embedding(len(ONSET_VOCAB), 28)
        self.e_nuc = nn.Embedding(len(NUC_VOCAB), 36)
        self.e_coda = nn.Embedding(len(CODA_VOCAB), 12)
        self.e_tone = nn.Embedding(6, 16)
        self.e_ptone = nn.Embedding(6, 12)
        self.e_ntone = nn.Embedding(6, 12)
        in_dim = 28 + 36 + 12 + 16 + 12 + 12 + 16
        self.in_proj = nn.Linear(in_dim, d_model)
        self.in_ln = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList([
            ConformerBlock(d_model, n_heads, kernel, dropout) for _ in range(n_blocks)
        ])
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.post_ln = nn.LayerNorm(d_model)

        self.head_f0 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        self.head_dur = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 3))
        self.head_pause = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        self.head_art12 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 36))
        self.head_onset4 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        nn.init.zeros_(self.head_art12[-1].weight)
        nn.init.zeros_(self.head_art12[-1].bias)
        nn.init.zeros_(self.head_onset4[-1].weight)
        nn.init.zeros_(self.head_onset4[-1].bias)

    def encode(self, cat, cont, lengths):
        emb = torch.cat([
            self.e_onset(cat[..., 0]),
            self.e_nuc(cat[..., 1]),
            self.e_coda(cat[..., 2]),
            self.e_tone(cat[..., 3]),
            self.e_ptone(cat[..., 4]),
            self.e_ntone(cat[..., 5]),
            cont,
        ], dim=-1)
        x = self.in_ln(self.in_proj(emb))
        B, T, _ = x.shape
        pad_mask = torch.arange(T, device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, pad_mask)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        gh, _ = self.gru(packed)
        gh, _ = nn.utils.rnn.pad_packed_sequence(gh, batch_first=True, total_length=T)
        return self.post_ln(x + gh)

    def forward(self, cat, cont, lengths):
        h = self.encode(cat, cont, lengths)
        f0 = self.head_f0(h)
        dur = 0.60 * torch.tanh(self.head_dur(h))
        p_out = self.head_pause(h)
        art12 = torch.tanh(self.head_art12(h)).view(h.shape[0], h.shape[1], 3, 12)
        onset4 = torch.tanh(self.head_onset4(h))
        return {
            "f0": f0, "dur": dur,
            "pause_logits": p_out[..., :3],
            "pause_dur": 0.40 * torch.sigmoid(p_out[..., 3]),
            "art12": art12, "onset4": onset4,
        }


ART12_V3_MAX_DELTA = np.array([
    0.90, 0.72, 0.68, 0.80, 0.55, 0.35, 0.35, 0.45, 0.85, 0.50, 0.78, 0.48,
], dtype=np.float32)

ONSET12_MAX_DELTA = np.array([
    0.50, 0.50, 0.40, 0.45, 0.40, 0.30, 0.25, 0.15, 0.45, 0.42, 0.48, 0.40,
], dtype=np.float32)

CODA8_MAX_DELTA = np.array([
    0.45, 0.45, 0.35, 0.25, 0.25, 0.25, 0.20, 0.12,
], dtype=np.float32)


class MandarinProsodyConformerV3(nn.Module):
    """V3 Mandarin Conformer:
    - Gated Chinese BERT (hfl/rbt3 768-dim) semantic injection with graceful zero-BERT fallback
    - head_breath: distilled from Kokoro-82M-v1.1-zh real per-syllable RMS energy + boundary decay
    - head_art12 (vowel 3x12) + head_onset12 (12-ch onset) + head_coda8 (8-ch coda)
    """

    def __init__(self, d_model=256, n_blocks=6, n_heads=8, kernel=7, dropout=0.0, bert_dim=768):
        super().__init__()
        self.d_model = d_model
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.kernel = kernel
        self.bert_dim = bert_dim

        self.e_onset = nn.Embedding(len(ONSET_VOCAB), 28)
        self.e_nuc = nn.Embedding(len(NUC_VOCAB), 36)
        self.e_coda = nn.Embedding(len(CODA_VOCAB), 12)
        self.e_tone = nn.Embedding(6, 16)
        self.e_ptone = nn.Embedding(6, 12)
        self.e_ntone = nn.Embedding(6, 12)
        in_dim = 28 + 36 + 12 + 16 + 12 + 12 + 16
        self.in_proj = nn.Linear(in_dim, d_model)
        self.in_ln = nn.LayerNorm(d_model)

        self.bert_proj = nn.Sequential(
            nn.Linear(bert_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.bert_gate = nn.Linear(d_model * 2, d_model)
        self.bert_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            ConformerBlock(d_model, n_heads, kernel, dropout) for _ in range(n_blocks)
        ])
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.post_ln = nn.LayerNorm(d_model)

        self.head_f0 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        self.head_dur = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 3))
        self.head_pause = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        self.head_breath = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.head_art12 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 36))
        self.head_onset12 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 12))
        self.head_coda8 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 8))

        for h in (self.head_art12, self.head_onset12, self.head_coda8):
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)

    def encode(self, cat, cont, lengths, bert_emb=None):
        emb = torch.cat([
            self.e_onset(cat[..., 0]),
            self.e_nuc(cat[..., 1]),
            self.e_coda(cat[..., 2]),
            self.e_tone(cat[..., 3]),
            self.e_ptone(cat[..., 4]),
            self.e_ntone(cat[..., 5]),
            cont,
        ], dim=-1)
        x_ph = self.in_proj(emb)
        if bert_emb is not None:
            b_h = self.bert_drop(self.bert_proj(bert_emb))
            g = torch.sigmoid(self.bert_gate(torch.cat([x_ph, b_h], dim=-1)))
            x = self.in_ln(x_ph + g * b_h)
        else:
            x = self.in_ln(x_ph)

        B, T, _ = x.shape
        pad_mask = torch.arange(T, device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)
        for blk in self.blocks:
            x = blk(x, pad_mask)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        gh, _ = self.gru(packed)
        gh, _ = nn.utils.rnn.pad_packed_sequence(gh, batch_first=True, total_length=T)
        return self.post_ln(x + gh)

    def forward(self, cat, cont, lengths, bert_emb=None):
        h = self.encode(cat, cont, lengths, bert_emb=bert_emb)
        f0 = self.head_f0(h)
        dur = 0.60 * torch.tanh(self.head_dur(h))
        p_out = self.head_pause(h)
        breath = self.head_breath(h)
        art12 = torch.tanh(self.head_art12(h)).view(h.shape[0], h.shape[1], 3, 12)
        onset12 = torch.tanh(self.head_onset12(h))
        coda8 = torch.tanh(self.head_coda8(h))
        return {
            "f0": f0, "dur": dur,
            "pause_logits": p_out[..., :3],
            "pause_dur": 0.40 * torch.sigmoid(p_out[..., 3]),
            "breath": breath,
            "art12": art12, "onset12": onset12, "coda8": coda8,
        }

