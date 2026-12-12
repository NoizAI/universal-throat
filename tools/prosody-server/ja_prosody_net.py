#!/usr/bin/env python3
"""JapaneseProsodyConformer: Dedicated Japanese Neural Prosody, Accent-Phrase & 12-Ch Articulation Controller.
100% independent of English G384 / prosody-en.chcf.gz and Mandarin Prosody-ZH (zero EN/ZH regression possible).
Outputs directly to Chimera's ExternalProsodyOverride + phrasing pipeline.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ONSET_VOCAB = [
    "<none>", "p", "t", "k", "b", "d", "g", "s", "ɕ", "z", "dz", "dʑ", "ts", "tɕ",
    "h", "ç", "ɸ", "m", "n", "ɲ", "ɾ", "j", "w", "v",
    "pj", "bj", "kj", "gj", "mj", "ɾj", "hj", "kw", "gw", "ɸj", "dj", "tj", "<unk>",
]
VOWEL_VOCAB = ["<none>", "a", "i", "ɯ", "e", "o", "<unk>"]
KIND_VOCAB = ["cv", "long", "sokuon", "nasal"]

ONSET2ID = {s: i for i, s in enumerate(ONSET_VOCAB)}
VOWEL2ID = {s: i for i, s in enumerate(VOWEL_VOCAB)}
KIND2ID = {s: i for i, s in enumerate(KIND_VOCAB)}

# Physical spline channel ceilings (matching ExternalSegSpline 12-ch layout)
ART12_MAX_DELTA = np.array([
    0.65, 0.50, 0.40, 0.45, 0.45, 0.30, 0.25, 0.22,  # TbX, TbY, Jaw, LipAp, LipWidth, Root, Epilarynx, Velum
    0.70, 0.45, 0.45, 0.35,                          # LipProt, TtX, TtY, TtCurl
], dtype=np.float32)
ONSET4_MAX_DELTA = np.array([0.45, 0.35, 0.40, 0.35], dtype=np.float32)


def onset_key(onset_list) -> str:
    if not onset_list:
        return "<none>"
    return "".join(onset_list)


def encode_moras(moras, is_female: bool, is_question: bool = False):
    """Encode Japanese mora list into categorical [L, 8] and continuous [L, 18] feature arrays."""
    L = len(moras)
    cat = np.zeros((L, 8), dtype=np.int64)
    cont = np.zeros((L, 18), dtype=np.float32)

    # Identify intonational phrase spans by phrase_end (pe)
    ph_starts = [0]
    ph_id = [0] * L
    p_cur = 0
    for i, m in enumerate(moras):
        ph_id[i] = p_cur
        if m.get("phrase_end") or m.get("pe"):
            p_cur += 1
            if i + 1 < L:
                ph_starts.append(i + 1)
    ph_spans = []
    for k, st in enumerate(ph_starts):
        en = ph_starts[k + 1] if k + 1 < len(ph_starts) else L
        ph_spans.append((st, en))

    hls = [int(m.get("hl", 1)) for m in moras]
    for i, m in enumerate(moras):
        ok = onset_key(m.get("onset", m.get("on", [])))
        vk = m.get("vowel", m.get("v", "")) or "<none>"
        kd = m.get("kind", m.get("kd", "cv"))
        hl = min(4, max(0, hls[i]))
        phl = min(4, max(0, hls[i - 1])) if i > 0 else 5
        nhl = min(4, max(0, hls[i + 1])) if i + 1 < L else 5
        pos_id = min(10, max(0, int(m.get("pos_id", m.get("pos", 0)))))
        punct_id = min(4, max(0, int(m.get("punct", m.get("pu", 0)))))

        cat[i] = [
            ONSET2ID.get(ok, ONSET2ID["<unk>"]),
            VOWEL2ID.get(vk, VOWEL2ID["<unk>"]),
            KIND2ID.get(kd, 0),
            hl,
            phl,
            nhl,
            pos_id,
            punct_id,
        ]

        st, en = ph_spans[ph_id[i]]
        plen = max(1, en - st)
        pos_p = i - st
        rem_p = (en - 1) - i
        ap_pos = int(m.get("ap_pos", m.get("ap_p", 0)))
        ap_len = max(1, int(m.get("ap_len", m.get("ap_l", 1))))
        acc = int(m.get("acc", 0))
        ds = int(m.get("downstep", m.get("ds", 0)))
        dist_acc = float(np.clip((ap_pos - (acc - 1)) / 6.0, -1.0, 1.0)) if acc > 0 else 0.0
        nxt_special = 1.0 if (i + 1 < L and moras[i + 1].get("kind", moras[i + 1].get("kd", "cv")) != "cv") else 0.0

        cont[i] = [
            1.0 if is_female else 0.0,
            1.0 if is_question else 0.0,
            1.0 if (m.get("devoiced") or m.get("dev")) else 0.0,
            1.0 if (m.get("is_func") or m.get("fn")) else 0.0,
            1.0 if (m.get("word_end") or m.get("we")) else 0.0,
            1.0 if (m.get("ap_end") or m.get("ae")) else 0.0,
            1.0 if (i == en - 1) else 0.0,
            1.0 if acc == 0 else 0.0,
            min(1.0, acc / float(ap_len)),
            ap_pos / max(1.0, ap_len - 1.0),
            min(1.0, ap_len / 12.0),
            dist_acc,
            min(1.0, ds / 3.0),
            i / max(1.0, L - 1.0),
            pos_p / max(1.0, plen - 1.0),
            min(1.0, rem_p / 20.0),
            min(1.0, plen / 30.0),
            nxt_special,
        ]
    return cat, cont


class ConformerBlock(nn.Module):
    def __init__(self, d_model=256, n_heads=8, kernel=7, dropout=0.1):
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


class JapaneseProsodyConformer(nn.Module):
    """~6.76M Japanese Prosody Conformer trained on hexgrad/Kokoro-82M + JSUT + pyopenjtalk.
    Predicts F0 superposition residual (macro + 3-pt local), onset + nucleus log-durations,
    prosodic pauses, mora prominence energy, 12-ch vowel articulation splines, and 4-ch onset splines.
    """
    def __init__(self, d_model=256, n_blocks=6, n_heads=8, kernel=7, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.kernel = kernel

        self.e_onset = nn.Embedding(len(ONSET_VOCAB), 28)
        self.e_vowel = nn.Embedding(len(VOWEL_VOCAB), 20)
        self.e_kind = nn.Embedding(len(KIND_VOCAB), 8)
        self.e_hl = nn.Embedding(6, 16)
        self.e_phl = nn.Embedding(6, 12)
        self.e_nhl = nn.Embedding(6, 12)
        self.e_pos = nn.Embedding(12, 16)
        self.e_punct = nn.Embedding(6, 10)
        in_dim = 28 + 20 + 8 + 16 + 12 + 12 + 16 + 10 + 18
        self.in_proj = nn.Linear(in_dim, d_model)
        self.in_ln = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList([
            ConformerBlock(d_model, n_heads, kernel, dropout) for _ in range(n_blocks)
        ])
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.post_ln = nn.LayerNorm(d_model)

        self.head_f0 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        self.head_dur = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.head_pause = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        self.head_energy = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_art12 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 36))
        self.head_onset4 = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 4))
        nn.init.zeros_(self.head_art12[-1].weight)
        nn.init.zeros_(self.head_art12[-1].bias)
        nn.init.zeros_(self.head_onset4[-1].weight)
        nn.init.zeros_(self.head_onset4[-1].bias)

    def encode(self, cat, cont, lengths):
        emb = torch.cat([
            self.e_onset(cat[..., 0]),
            self.e_vowel(cat[..., 1]),
            self.e_kind(cat[..., 2]),
            self.e_hl(cat[..., 3]),
            self.e_phl(cat[..., 4]),
            self.e_nhl(cat[..., 5]),
            self.e_pos(cat[..., 6]),
            self.e_punct(cat[..., 7]),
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
        f0 = self.head_f0(h)                       # [B, T, 4]: macro_st, d_on, d_mid, d_off
        dur = 0.60 * torch.tanh(self.head_dur(h))  # [B, T, 2]: log mul onset, nuc
        p_out = self.head_pause(h)
        energy = self.head_energy(h).squeeze(-1)   # [B, T]: relative prominence
        art12 = torch.tanh(self.head_art12(h)).view(h.shape[0], h.shape[1], 3, 12)
        onset4 = torch.tanh(self.head_onset4(h))
        return {
            "f0": f0,
            "dur": dur,
            "pause_logits": p_out[..., :3],
            "pause_dur": 0.40 * torch.sigmoid(p_out[..., 3]),
            "energy": energy,
            "art12": art12,
            "onset4": onset4,
        }


if __name__ == "__main__":
    m = JapaneseProsodyConformer()
    n_p = sum(p.numel() for p in m.parameters())
    print(f"JapaneseProsodyConformer params: {n_p/1e6:.2f}M")
