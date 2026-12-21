#!/usr/bin/env python3
"""Official Seed-TTS-Eval / Microsoft UniSpeech WavLM-Large + ECAPA-TDNN Speaker Similarity (SIM-o).

Loads the standard `bezzam/wavlm_large_finetune_seed_tts_eval` (`wavlm_large_finetune.pth`,
710 weights mapped 1-to-1 with `strict=True`) onto `transformers.WavLMModel` + `ECAPA_TDNN_SMALL`
with zero external fairseq dependencies.

Produces 256D L2-normalized speaker embeddings (VoxCeleb1-O EER ~0.38%):
  - Same real speaker cross-sentence cosine: ~0.75-0.88
  - Different real speakers cosine: ~0.00-0.10 (zero cone collapse)
  - Direct apples-to-apples standard used across Seed-TTS, CosyVoice, F5-TTS, and MaskGCT.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import WavLMConfig, WavLMModel

SEED_TTS_WAVLM_REPO = "bezzam/wavlm_large_finetune_seed_tts_eval"
SEED_TTS_WAVLM_FILE = "wavlm_large_finetune.pth"


class Conv1dReluBn(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = True):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=bias)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(F.relu(self.conv(x)))


class Res2Conv1dReluBn(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, dilation: int = 1, bias: bool = True, scale: int = 8):
        super().__init__()
        assert channels % scale == 0
        self.scale = scale
        self.width = channels // scale
        self.nums = scale - 1
        self.convs = nn.ModuleList([
            nn.Conv1d(self.width, self.width, kernel_size, stride, padding, dilation, bias=bias)
            for _ in range(self.nums)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm1d(self.width) for _ in range(self.nums)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spx = torch.split(x, self.width, dim=1)
        out_parts = []
        sp = spx[0]
        for i in range(self.nums):
            sp = spx[i] if i == 0 else (sp + spx[i])
            sp = self.bns[i](F.relu(self.convs[i](sp)))
            out_parts.append(sp)
        out_parts.append(spx[self.nums])
        return torch.cat(out_parts, dim=1)


class SE_Connect(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 128):
        super().__init__()
        self.linear1 = nn.Linear(channels, bottleneck)
        self.linear2 = nn.Linear(bottleneck, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=2)
        s = F.relu(self.linear1(s))
        s = torch.sigmoid(self.linear2(s))
        return x * s.unsqueeze(2)


class SE_Res2Block(nn.Module):
    def __init__(self, channels: int, kernel_size: int, stride: int, padding: int, dilation: int, scale: int):
        super().__init__()
        self.Conv1dReluBn1 = Conv1dReluBn(channels, channels, kernel_size=1, stride=1, padding=0)
        self.Res2Conv1dReluBn = Res2Conv1dReluBn(channels, kernel_size, stride, padding, dilation, scale=scale)
        self.Conv1dReluBn2 = Conv1dReluBn(channels, channels, kernel_size=1, stride=1, padding=0)
        self.SE_Connect = SE_Connect(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.Conv1dReluBn1(x)
        out = self.Res2Conv1dReluBn(out)
        out = self.Conv1dReluBn2(out)
        out = self.SE_Connect(out)
        return out + x


class AttentiveStatsPool(nn.Module):
    def __init__(self, in_dim: int, bottleneck_dim: int = 128):
        super().__init__()
        self.linear1 = nn.Conv1d(in_dim, bottleneck_dim, kernel_size=1)
        self.linear2 = nn.Conv1d(bottleneck_dim, in_dim, kernel_size=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        alpha = torch.tanh(self.linear1(x))
        logits = self.linear2(alpha)
        if mask is not None:
            logits = logits.masked_fill(~mask.unsqueeze(1), -1e4)
        weights = torch.softmax(logits, dim=2)
        mean = torch.sum(weights * x, dim=2)
        residuals = torch.sum(weights * (x ** 2), dim=2) - mean ** 2
        std = torch.sqrt(residuals.clamp(min=1e-9))
        return torch.cat([mean, std], dim=1)


class WavLMLargeECAPASV(nn.Module):
    """Exact Microsoft UniSpeech / Seed-TTS-Eval WavLM-Large + ECAPA-TDNN-SMALL speaker encoder (256D)."""

    def __init__(self) -> None:
        super().__init__()
        cfg = WavLMConfig(
            hidden_size=1024,
            num_hidden_layers=24,
            num_attention_heads=16,
            intermediate_size=4096,
            feat_extract_norm="layer",
            conv_bias=False,
            do_stable_layer_norm=True,
            num_buckets=320,
            max_bucket_distance=800,
        )
        self.wavlm = WavLMModel(cfg)
        self.feature_weight = nn.Parameter(torch.zeros(25))
        self.instance_norm = nn.InstanceNorm1d(1024)
        channels = 512
        self.layer1 = Conv1dReluBn(1024, channels, kernel_size=5, padding=2)
        self.layer2 = SE_Res2Block(channels, kernel_size=3, stride=1, padding=2, dilation=2, scale=8)
        self.layer3 = SE_Res2Block(channels, kernel_size=3, stride=1, padding=3, dilation=3, scale=8)
        self.layer4 = SE_Res2Block(channels, kernel_size=3, stride=1, padding=4, dilation=4, scale=8)
        cat_channels = channels * 3
        self.conv = nn.Conv1d(cat_channels, cat_channels, kernel_size=1)
        self.pooling = AttentiveStatsPool(cat_channels, bottleneck_dim=128)
        self.bn = nn.BatchNorm1d(cat_channels * 2)
        self.linear = nn.Linear(cat_channels * 2, 256)

    @staticmethod
    def _remap_checkpoint(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith("loss_calculator."):
                continue
            if not k.startswith("feature_extract.model."):
                out[k] = v
                continue
            sub = k[len("feature_extract.model."):]
            if sub == "mask_emb":
                nk = "wavlm.masked_spec_embed"
            elif sub.startswith("feature_extractor.conv_layers."):
                parts = sub.split(".")
                idx = parts[2]
                rest = ".".join(parts[3:])
                if rest == "0.weight":
                    nk = f"wavlm.feature_extractor.conv_layers.{idx}.conv.weight"
                elif rest == "2.1.weight":
                    nk = f"wavlm.feature_extractor.conv_layers.{idx}.layer_norm.weight"
                elif rest == "2.1.bias":
                    nk = f"wavlm.feature_extractor.conv_layers.{idx}.layer_norm.bias"
                else:
                    raise KeyError(f"Unexpected conv key: {k}")
            elif sub == "layer_norm.weight":
                nk = "wavlm.feature_projection.layer_norm.weight"
            elif sub == "layer_norm.bias":
                nk = "wavlm.feature_projection.layer_norm.bias"
            elif sub == "post_extract_proj.weight":
                nk = "wavlm.feature_projection.projection.weight"
            elif sub == "post_extract_proj.bias":
                nk = "wavlm.feature_projection.projection.bias"
            elif sub == "encoder.pos_conv.0.bias":
                nk = "wavlm.encoder.pos_conv_embed.conv.bias"
            elif sub == "encoder.pos_conv.0.weight_g":
                nk = "wavlm.encoder.pos_conv_embed.conv.parametrizations.weight.original0"
            elif sub == "encoder.pos_conv.0.weight_v":
                nk = "wavlm.encoder.pos_conv_embed.conv.parametrizations.weight.original1"
            elif sub == "encoder.layer_norm.weight":
                nk = "wavlm.encoder.layer_norm.weight"
            elif sub == "encoder.layer_norm.bias":
                nk = "wavlm.encoder.layer_norm.bias"
            elif sub.startswith("encoder.layers."):
                parts = sub.split(".")
                li = parts[2]
                rest = ".".join(parts[3:])
                rep = {
                    "self_attn.q_proj.weight": "attention.q_proj.weight",
                    "self_attn.q_proj.bias": "attention.q_proj.bias",
                    "self_attn.k_proj.weight": "attention.k_proj.weight",
                    "self_attn.k_proj.bias": "attention.k_proj.bias",
                    "self_attn.v_proj.weight": "attention.v_proj.weight",
                    "self_attn.v_proj.bias": "attention.v_proj.bias",
                    "self_attn.out_proj.weight": "attention.out_proj.weight",
                    "self_attn.out_proj.bias": "attention.out_proj.bias",
                    "self_attn.grep_a": "attention.gru_rel_pos_const",
                    "self_attn.grep_linear.weight": "attention.gru_rel_pos_linear.weight",
                    "self_attn.grep_linear.bias": "attention.gru_rel_pos_linear.bias",
                    "self_attn.relative_attention_bias.weight": "attention.rel_attn_embed.weight",
                    "self_attn_layer_norm.weight": "layer_norm.weight",
                    "self_attn_layer_norm.bias": "layer_norm.bias",
                    "fc1.weight": "feed_forward.intermediate_dense.weight",
                    "fc1.bias": "feed_forward.intermediate_dense.bias",
                    "fc2.weight": "feed_forward.output_dense.weight",
                    "fc2.bias": "feed_forward.output_dense.bias",
                    "final_layer_norm.weight": "final_layer_norm.weight",
                    "final_layer_norm.bias": "final_layer_norm.bias",
                }
                if rest not in rep:
                    raise KeyError(f"Unexpected transformer layer key: {k}")
                nk = f"wavlm.encoder.layers.{li}.{rep[rest]}"
            else:
                raise KeyError(f"Unexpected backbone key: {k}")
            out[nk] = v
        return out

    @classmethod
    def from_pretrained(cls, device: torch.device | str = "cuda", local_files_only: bool = True) -> "WavLMLargeECAPASV":
        try:
            ckpt_path = hf_hub_download(SEED_TTS_WAVLM_REPO, SEED_TTS_WAVLM_FILE, local_files_only=local_files_only)
        except Exception:
            ckpt_path = hf_hub_download(SEED_TTS_WAVLM_REPO, SEED_TTS_WAVLM_FILE, local_files_only=False)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model = cls()
        remapped = cls._remap_checkpoint(sd)
        model.load_state_dict(remapped, strict=True)
        model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def forward(self, wav_16k: torch.Tensor, lengths: list[int] | torch.Tensor | None = None) -> torch.Tensor:
        """wav_16k: [B, L] float32 @ 16 kHz. Returns L2-normalized [B, 256] speaker embeddings."""
        bsz, max_l = wav_16k.shape
        device = wav_16k.device
        # Per-sample zero-mean unit-variance normalization on valid region (matching fairseq WavLM-Large)
        if lengths is not None:
            lens_t = torch.as_tensor(lengths, device=device, dtype=torch.long)
            attn_mask = torch.arange(max_l, device=device)[None, :] < lens_t[:, None]
            cnt = lens_t.to(wav_16k.dtype).clamp_min(1.0)[:, None]
            x_masked = wav_16k * attn_mask.to(wav_16k.dtype)
            mean = x_masked.sum(dim=1, keepdim=True) / cnt
            var = (((wav_16k - mean) ** 2) * attn_mask.to(wav_16k.dtype)).sum(dim=1, keepdim=True) / cnt
            x_norm = ((wav_16k - mean) / torch.sqrt(var + 1e-7)) * attn_mask.to(wav_16k.dtype)
            feat_lens = self.wavlm._get_feat_extract_output_lengths(lens_t)
        else:
            attn_mask = None
            x_norm = F.layer_norm(wav_16k, (max_l,))
            feat_lens = None

        out_w = self.wavlm(x_norm, attention_mask=attn_mask, output_hidden_states=True)
        hs = torch.stack(out_w.hidden_states, dim=0)  # [25, B, T, 1024]
        w = F.softmax(self.feature_weight, dim=0).view(25, 1, 1, 1)
        x = (hs * w).sum(dim=0).transpose(1, 2) + 1e-6  # [B, 1024, T]
        if feat_lens is not None:
            # Per-sample InstanceNorm1d strictly over valid frames (zero padding leakage!)
            t_len = x.shape[2]
            t_mask = torch.arange(t_len, device=device)[None, :] < feat_lens[:, None]
            t_cnt = feat_lens.to(x.dtype).clamp_min(1.0).view(bsz, 1, 1)
            xm = x * t_mask.unsqueeze(1).to(x.dtype)
            mu = xm.sum(dim=2, keepdim=True) / t_cnt
            var = (((x - mu) ** 2) * t_mask.unsqueeze(1).to(x.dtype)).sum(dim=2, keepdim=True) / t_cnt
            x = ((x - mu) / torch.sqrt(var + 1e-5)) * t_mask.unsqueeze(1).to(x.dtype)
        else:
            t_mask = None
            x = self.instance_norm(x)

        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)
        cat = torch.cat([out2, out3, out4], dim=1)
        feat = F.relu(self.conv(cat))

        pooled = self.bn(self.pooling(feat, mask=t_mask))
        emb = self.linear(pooled)
        return F.normalize(emb, dim=-1)

    def forward_with_stats(
        self, wav_16k: torch.Tensor, lengths: list[int] | torch.Tensor, return_xraw: bool = False
    ) -> tuple[Any, ...]:
        """Exact read-only forward returning (emb_256, pool_3072, pre_in_stats_2048[, x_raw_1024_t, feat_lens])."""
        bsz, max_l = wav_16k.shape
        device = wav_16k.device
        lens_t = torch.as_tensor(lengths, device=device, dtype=torch.long)
        attn_mask = torch.arange(max_l, device=device)[None, :] < lens_t[:, None]
        cnt = lens_t.to(wav_16k.dtype).clamp_min(1.0)[:, None]
        x_masked = wav_16k * attn_mask.to(wav_16k.dtype)
        mean = x_masked.sum(dim=1, keepdim=True) / cnt
        var = (((wav_16k - mean) ** 2) * attn_mask.to(wav_16k.dtype)).sum(dim=1, keepdim=True) / cnt
        x_norm = ((wav_16k - mean) / torch.sqrt(var + 1e-7)) * attn_mask.to(wav_16k.dtype)
        feat_lens = self.wavlm._get_feat_extract_output_lengths(lens_t)

        out_w = self.wavlm(x_norm, attention_mask=attn_mask, output_hidden_states=True)
        hs = torch.stack(out_w.hidden_states, dim=0)
        w = F.softmax(self.feature_weight, dim=0).view(25, 1, 1, 1)
        x_raw = (hs * w).sum(dim=0).transpose(1, 2) + 1e-6

        t_len = x_raw.shape[2]
        t_mask = torch.arange(t_len, device=device)[None, :] < feat_lens[:, None]
        t_cnt = feat_lens.to(x_raw.dtype).clamp_min(1.0).view(bsz, 1, 1)
        xm = x_raw * t_mask.unsqueeze(1).to(x_raw.dtype)
        mu = xm.sum(dim=2, keepdim=True) / t_cnt
        var_t = (((x_raw - mu) ** 2) * t_mask.unsqueeze(1).to(x_raw.dtype)).sum(dim=2, keepdim=True) / t_cnt
        std_t = torch.sqrt(var_t + 1e-5)
        pre_in_2048 = torch.cat([mu.squeeze(2), std_t.squeeze(2)], dim=1)
        x = ((x_raw - mu) / std_t) * t_mask.unsqueeze(1).to(x_raw.dtype)

        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)
        feat = F.relu(self.conv(torch.cat([out2, out3, out4], dim=1)))
        pooled = self.bn(self.pooling(feat, mask=t_mask))
        emb = F.normalize(self.linear(pooled), dim=-1)
        if return_xraw:
            return emb, pooled, pre_in_2048, x_raw, feat_lens
        return emb, pooled, pre_in_2048
