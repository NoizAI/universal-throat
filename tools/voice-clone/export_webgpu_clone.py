#!/usr/bin/env python3
"""Export pretrained ECAPA2 (row-wise INT8) + Ridge ec->sv bridge + pretrained
Perceiver/spk_net/global_tok + VocosSTFTClone24k (inference, FP16) + StudioPolish24k (FP16)
into a single compact WebGPU binary bundle `public/data/voice-clone.chvc.gz` (`CHVC0002`),
and generate a golden numerical parity fixture for TypeScript / WebGPU unit tests.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

TOOLS_VC_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_VC_DIR.parents[1]
if str(TOOLS_VC_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_VC_DIR))

from chcv8_clone_runtime import (
    CHCV8CloneRuntime,
    CHCV8SpeakerPack,
    DEFAULT_CKPT_PATH,
    DEFAULT_POLISH_PATH,
    SR48,
    estimate_median_f0_hz,
)
from distill_browser_encoder import extract_browser_spec64_50hz

MAGIC = b"CHVC0002"

ECAPA2_CONV_BLOCKS = [
    ("conv_1", 1, 164, 1, False, None),
    ("conv_2", 164, 164, 1, True, None),
    ("conv_17", 164, 164, 1, True, None),
    ("conv_3", 164, 164, 2, True, "downsample_1"),
    ("conv_4", 164, 164, 1, True, None),
    ("conv_5", 164, 164, 1, True, None),
    ("conv_18", 164, 164, 1, True, None),
    ("conv_6", 164, 164, 2, True, "downsample_2"),
    ("conv_7", 164, 164, 1, True, None),
    ("conv_8", 164, 192, 1, False, None),
    ("conv_19", 192, 192, 1, True, None),
    ("conv_9", 192, 192, 2, True, "downsample_3"),
    ("conv_10", 192, 192, 1, True, None),
    ("conv_11", 192, 192, 1, True, None),
    ("conv_20", 192, 192, 1, True, None),
    ("conv_12", 192, 192, 2, True, "downsample_4"),
    ("conv_13", 192, 192, 1, True, None),
    ("conv_14", 192, 192, 1, True, None),
    ("conv_15", 192, 192, 1, True, None),
    ("conv_16", 192, 192, 1, True, None),
]


def bn_params(bn_mod: Any, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Convert eval BatchNorm(weight, bias, running_mean, running_var) -> (scale, shift) where y = x*scale + shift."""
    w = bn_mod.weight.detach().cpu().float().numpy()
    b = bn_mod.bias.detach().cpu().float().numpy()
    mu = bn_mod.running_mean.detach().cpu().float().numpy()
    var = bn_mod.running_var.detach().cpu().float().numpy()
    s = w / np.sqrt(var + eps)
    sh = b - mu * s
    return s.astype(np.float32), sh.astype(np.float32)


class WebGpuPackerV2:
    """Packs FP16 matrices (`w16`), row-wise symmetric INT8 matrices (`q8`), and FP32 vectors (`p32`)."""

    def __init__(self) -> None:
        self.w16_chunks: list[np.ndarray] = []
        self.w16_u32_off = 0
        self.q8_chunks: list[np.ndarray] = []
        self.q8_u32_off = 0
        self.p32_chunks: list[np.ndarray] = []
        self.p32_f32_off = 0
        self.manifest: dict[str, dict[str, Any]] = {}

    def add_w16(self, name: str, arr: np.ndarray | torch.Tensor) -> None:
        a = arr.detach().cpu().float().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr, dtype=np.float32)
        assert a.ndim == 2, f"w16 tensor {name} must be 2D [N, K], got {a.shape}"
        N, K = a.shape
        K2 = (K + 1) // 2
        padded = np.zeros((N, K2 * 2), dtype=np.float16)
        padded[:, :K] = np.clip(a, -65504.0, 65504.0).astype(np.float16)
        packed = np.ascontiguousarray(padded).view(np.uint32).reshape(-1)
        off = self.w16_u32_off
        self.w16_chunks.append(packed)
        self.w16_u32_off += int(packed.size)
        self.manifest[name] = {"buf": "w16", "off": off, "shape": [int(N), int(K)], "k2": int(K2)}

    def add_q8(self, name: str, arr: np.ndarray | torch.Tensor) -> None:
        """Row-wise symmetric INT8 quantization: stores packed 4xi8/u32 in q8 and per-row f32 scale as `{name}.s` in p32."""
        a = arr.detach().cpu().float().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr, dtype=np.float32)
        assert a.ndim == 2, f"q8 tensor {name} must be 2D [N, K], got {a.shape}"
        N, K = a.shape
        K4 = (K + 3) // 4
        sc = np.maximum(np.max(np.abs(a), axis=1), 1e-8) / 127.0  # [N]
        q = np.clip(np.round(a / sc[:, None]), -127, 127).astype(np.int8)
        padded = np.zeros((N, K4 * 4), dtype=np.int8)
        padded[:, :K] = q
        packed = np.ascontiguousarray(padded).view(np.uint32).reshape(-1)
        off = self.q8_u32_off
        self.q8_chunks.append(packed)
        self.q8_u32_off += int(packed.size)
        self.manifest[name] = {"buf": "q8", "off": off, "shape": [int(N), int(K)], "k4": int(K4)}
        self.add_p32(f"{name}.s", sc.astype(np.float32))

    def add_p32(self, name: str, arr: np.ndarray | torch.Tensor) -> None:
        a = arr.detach().cpu().float().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr, dtype=np.float32)
        flat = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
        off = self.p32_f32_off
        self.p32_chunks.append(flat)
        self.p32_f32_off += int(flat.size)
        self.manifest[name] = {"buf": "p32", "off": off, "shape": [int(s) for s in a.shape]}

    def add_linear(self, prefix: str, lin: torch.nn.Linear) -> None:
        self.add_w16(f"{prefix}.w", lin.weight)
        if lin.bias is not None:
            self.add_p32(f"{prefix}.b", lin.bias)
        else:
            self.add_p32(f"{prefix}.b", np.zeros((lin.out_features,), dtype=np.float32))

    def add_q8_mat(
        self,
        prefix: str,
        w_2d: np.ndarray,
        bias: np.ndarray | None,
        bn_mod: Any | None = None,
    ) -> None:
        self.add_q8(f"{prefix}.w", w_2d)
        self.add_p32(f"{prefix}.b", bias if bias is not None else np.zeros((w_2d.shape[0],), dtype=np.float32))
        if bn_mod is not None:
            bs, bsh = bn_params(bn_mod)
            self.add_p32(f"{prefix}.bs", bs)
            self.add_p32(f"{prefix}.bsh", bsh)

    def add_ln(self, prefix: str, ln: torch.nn.LayerNorm) -> None:
        self.add_p32(f"{prefix}.w", ln.weight)
        self.add_p32(f"{prefix}.b", ln.bias)

    def add_dwconv1d(self, prefix: str, conv: torch.nn.Conv1d) -> None:
        w = conv.weight.detach().cpu().float().numpy()[:, 0, :].T.copy()
        self.add_p32(f"{prefix}.w", w)
        self.add_p32(f"{prefix}.b", conv.bias if conv.bias is not None else np.zeros((w.shape[1],), dtype=np.float32))

    def add_conv1d_as_linear(self, prefix: str, conv: torch.nn.Conv1d) -> None:
        w = conv.weight.detach().cpu().float().numpy()
        w_t = np.transpose(w, (0, 2, 1)).reshape(w.shape[0], -1).copy()
        self.add_w16(f"{prefix}.w", w_t)
        self.add_p32(f"{prefix}.b", conv.bias if conv.bias is not None else np.zeros((w.shape[0],), dtype=np.float32))

    def add_mha_block(self, prefix: str, blk: torch.nn.Module) -> None:
        self.add_ln(f"{prefix}.q_ln", blk.q_ln)
        self.add_ln(f"{prefix}.kv_ln", blk.kv_ln)
        self.add_linear(f"{prefix}.q_proj", blk.q_proj)
        self.add_linear(f"{prefix}.k_proj", blk.k_proj)
        self.add_linear(f"{prefix}.v_proj", blk.v_proj)
        self.add_linear(f"{prefix}.out_proj", blk.out_proj)
        self.add_ln(f"{prefix}.ffn_ln", blk.ffn_ln)
        self.add_linear(f"{prefix}.ffn1", blk.ffn1)
        self.add_linear(f"{prefix}.ffn2", blk.ffn2)

    def add_xattn_res(self, prefix: str, blk: torch.nn.Module) -> None:
        self.add_ln(f"{prefix}.q_ln", blk.q_ln)
        self.add_ln(f"{prefix}.kv_ln", blk.kv_ln)
        self.add_linear(f"{prefix}.q_proj", blk.q_proj)
        self.add_linear(f"{prefix}.k_proj", blk.k_proj)
        self.add_linear(f"{prefix}.v_proj", blk.v_proj)
        self.add_linear(f"{prefix}.out_proj", blk.out_proj)

    def add_convnext1d(self, prefix: str, blk: torch.nn.Module, has_film: bool = False) -> None:
        self.add_dwconv1d(f"{prefix}.dw", blk.dw)
        self.add_ln(f"{prefix}.ln", blk.ln)
        if has_film:
            self.add_linear(f"{prefix}.film", blk.film)
        self.add_linear(f"{prefix}.pw1", blk.pw1)
        self.add_linear(f"{prefix}.pw2", blk.pw2)

    def finalize(self, arch: dict[str, Any]) -> bytes:
        w16 = np.concatenate(self.w16_chunks) if self.w16_chunks else np.zeros((0,), dtype=np.uint32)
        q8 = np.concatenate(self.q8_chunks) if self.q8_chunks else np.zeros((0,), dtype=np.uint32)
        p32 = np.concatenate(self.p32_chunks) if self.p32_chunks else np.zeros((0,), dtype=np.float32)
        w16_b = w16.tobytes()
        q8_b = q8.tobytes()
        p32_b = p32.tobytes()

        meta_obj = {"version": 2, "arch": arch, "tensors": self.manifest}
        meta_b = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
        pad_len = (-len(meta_b)) % 4
        meta_padded = meta_b + (b" " * pad_len)

        header = MAGIC + struct.pack("<IIII", len(meta_padded), len(w16_b), len(q8_b), len(p32_b))
        return header + meta_padded + w16_b + q8_b + p32_b


def pack_ecapa2(pk: WebGpuPackerV2, ec2: Any, w_ec2sv: torch.Tensor) -> None:
    """Pack pretrained ECAPA2 into row-wise INT8 (`q8`) + BN scale/shift (`p32`)."""
    win400 = getattr(ec2.pre_processing, "0").window.detach().cpu().float().numpy()
    pk.add_p32("dsp.ecapa2_win400", win400)
    pk.add_p32("ec2.w_ec2sv", w_ec2sv)  # [256, 192]

    def _conv2d_3x3_mat(conv_mod: Any) -> tuple[np.ndarray, np.ndarray]:
        # [Cout, Cin, 3, 3] -> [Cout, 3, 3, Cin] -> [Cout, 9 * Cin] matching im2col_2d
        w = conv_mod.weight.detach().cpu().float().numpy()
        w2 = np.transpose(w, (0, 2, 3, 1)).reshape(w.shape[0], -1).copy()
        b = conv_mod.bias.detach().cpu().float().numpy() if conv_mod.bias is not None else np.zeros((w.shape[0],), dtype=np.float32)
        return w2, b

    def _pack_se(prefix: str, se_mod: Any) -> None:
        fc0 = getattr(se_mod.fc, "0")
        bn = getattr(se_mod.fc, "2")
        fc3 = getattr(se_mod.fc, "3")
        pk.add_q8_mat(f"{prefix}.fc0", fc0.weight.detach().cpu().float().numpy(), fc0.bias.detach().cpu().float().numpy(), bn)
        pk.add_q8_mat(f"{prefix}.fc3", fc3.weight.detach().cpu().float().numpy(), fc3.bias.detach().cpu().float().numpy(), None)

    for bname, _, _, _, _, ds_name in ECAPA2_CONV_BLOCKS:
        blk = getattr(ec2, bname)
        for ci, (c_idx, bn_idx) in enumerate(((0, 2), (3, 5), (6, 8))):
            w2, b = _conv2d_3x3_mat(getattr(blk, str(c_idx)))
            pk.add_q8_mat(f"ec2.{bname}.c{ci}", w2, b, getattr(blk, str(bn_idx)))
        _pack_se(f"ec2.{bname}.se", getattr(blk, "9"))
        if ds_name is not None:
            ds = getattr(ec2, ds_name)
            # Fold BN directly into 1x1 Conv2d (no ReLU between them!)
            w1 = getattr(ds, "0").weight.detach().cpu().float().numpy()[:, :, 0, 0]  # [Cout, Cin]
            b1 = getattr(ds, "0").bias.detach().cpu().float().numpy() if getattr(ds, "0").bias is not None else np.zeros((w1.shape[0],), dtype=np.float32)
            bs, bsh = bn_params(getattr(ds, "1"))
            w_folded = (w1 * bs[:, None]).astype(np.float32)
            b_folded = (b1 * bs + bsh).astype(np.float32)
            pk.add_q8_mat(f"ec2.{ds_name}", w_folded, b_folded, None)

    # tdnn_1: Conv1d(3072->1024, k=1) + ReLU + BN
    t1_c = getattr(ec2.tdnn_1, "0")
    pk.add_q8_mat("ec2.tdnn1", t1_c.weight.detach().cpu().float().numpy()[:, :, 0], t1_c.bias.detach().cpu().float().numpy(), getattr(ec2.tdnn_1, "2"))

    # tdnn_2: Conv1d(1024->1024, k=1)+ReLU+BN -> Res2Net(7x Conv1d(128->128, k=3, dil=2)+ReLU+BN) -> Conv1d(1024->1024, k=1)+ReLU+BN -> SE
    t2_c0 = getattr(ec2.tdnn_2, "0")
    pk.add_q8_mat("ec2.tdnn2.c0", t2_c0.weight.detach().cpu().float().numpy()[:, :, 0], t2_c0.bias.detach().cpu().float().numpy(), getattr(ec2.tdnn_2, "2"))
    r2 = getattr(ec2.tdnn_2, "3")
    for gi in range(7):
        cf = getattr(r2.conv_filters, str(gi))
        bn = getattr(r2.batch_norms, str(gi))
        # [128, 128, 3] -> [128, 3, 128] -> [128, 384] matching im2col (ki * 128 + c)
        w = np.transpose(cf.weight.detach().cpu().float().numpy(), (0, 2, 1)).reshape(128, 384).copy()
        pk.add_q8_mat(f"ec2.tdnn2.r{gi}", w, cf.bias.detach().cpu().float().numpy(), bn)
    t2_c4 = getattr(ec2.tdnn_2, "4")
    pk.add_q8_mat("ec2.tdnn2.c4", t2_c4.weight.detach().cpu().float().numpy()[:, :, 0], t2_c4.bias.detach().cpu().float().numpy(), getattr(ec2.tdnn_2, "6"))
    _pack_se("ec2.tdnn2.se", getattr(ec2.tdnn_2, "7"))

    # dense_1: Conv1d(1024->1536, k=1) + ReLU (no BN)
    d1_c = getattr(ec2.dense_1, "0")
    pk.add_q8_mat("ec2.dense1", d1_c.weight.detach().cpu().float().numpy()[:, :, 0], d1_c.bias.detach().cpu().float().numpy(), None)

    # pooling_1: attention.0 (4608->128) + ReLU + BN + attention.3 (128->1536), then pooling_1.1 BN(3072)
    att = getattr(ec2.pooling_1, "0").attention
    a0 = getattr(att, "0")
    a3 = getattr(att, "3")
    pk.add_q8_mat("ec2.pool.a0", a0.weight.detach().cpu().float().numpy()[:, :, 0], a0.bias.detach().cpu().float().numpy(), getattr(att, "2"))
    pk.add_q8_mat("ec2.pool.a3", a3.weight.detach().cpu().float().numpy()[:, :, 0], a3.bias.detach().cpu().float().numpy(), None)
    p_bs, p_bsh = bn_params(getattr(ec2.pooling_1, "1"))
    pk.add_p32("ec2.pool.bs", p_bs)
    pk.add_p32("ec2.pool.bsh", p_bsh)

    # dense_2: Linear(3072 -> 192)
    d2_l = getattr(ec2.dense_2, "0")
    pk.add_q8_mat("ec2.dense2", d2_l.weight.detach().cpu().float().numpy(), d2_l.bias.detach().cpu().float().numpy(), None)


def export_bundle(
    bridge_ckpt: Path,
    clone_ckpt: Path,
    polish_ckpt: Path | None,
    out_gz: Path,
    golden_json: Path | None = None,
) -> None:
    ec2_path = hf_hub_download("Jenthe/ECAPA2", "ecapa2.pt", local_files_only=True)
    ec2 = torch.jit.load(ec2_path, map_location="cpu").eval()

    br_sd = torch.load(str(bridge_ckpt), map_location="cpu", weights_only=False)
    w_ec2sv = br_sd["W_ec2sv"].float()  # [256, 192]

    rt = CHCV8CloneRuntime(
        ckpt_path=clone_ckpt,
        polish_path=polish_ckpt if (polish_ckpt is not None and polish_ckpt.exists()) else None,
        device="cpu",
    )
    mod = rt.mod
    pol = rt.polisher

    pk = WebGpuPackerV2()

    # ── Shared DSP bases / filterbanks ──
    pk.add_p32("dsp.W_ana64_16", rt.W_ana64_16)
    pk.add_p32("dsp.W_ana64_24", rt.W_ana64_24_t)
    pk.add_p32("dsp.B128", mod.B128)
    pk.add_p32("dsp.B64", mod.B64)
    pk.add_p32("dsp.B24", mod.B24)
    pk.add_p32("dsp.warp_taper_5k", mod.warp_taper_5k)

    # ── 1. Pretrained ECAPA2 (row-wise INT8) + Ridge bridge ──
    pack_ecapa2(pk, ec2, w_ec2sv)

    # ── 2. Pretrained Perceiver (spec-only with xr=0) + spk_net + global_tok from chcv8_clone_best.pt ──
    re_t = mod.ref_enc
    pk.add_linear("enc.spec_stem.l", re_t.spec_stem[0])
    pk.add_ln("enc.spec_stem.ln", re_t.spec_stem[1])
    pk.add_linear("enc.fuse_stem.l", re_t.fuse_stem[0])
    pk.add_ln("enc.fuse_stem.ln", re_t.fuse_stem[1])
    pk.add_p32("enc.latents", re_t.latents[0])  # [32, 256]
    for i, ca in enumerate(re_t.cross_layers):
        pk.add_mha_block(f"enc.cross.{i}", ca)
    for i, sa in enumerate(re_t.self_layers):
        pk.add_mha_block(f"enc.self.{i}", sa)
    pk.add_ln("enc.out_ln", re_t.out_ln)
    # Also export xraw_stem.ln bias (when xraw=0, xraw_stem(0) = silu(ln(0)) = silu(ln.bias)!)
    with torch.no_grad():
        xr_zero_out = re_t.xraw_stem(torch.zeros((1, 1024), dtype=torch.float32))[0]  # [96]
    pk.add_p32("enc.xr_zero_96", xr_zero_out)

    pk.add_linear("enc.spk_net.l0", mod.spk_net[0])
    pk.add_ln("enc.spk_net.ln0", mod.spk_net[1])
    pk.add_linear("enc.spk_net.l1", mod.spk_net[3])
    pk.add_ln("enc.spk_net.ln1", mod.spk_net[4])
    pk.add_linear("enc.global_trunk.l", mod.global_tok.trunk[0])
    pk.add_ln("enc.global_trunk.ln", mod.global_tok.trunk[1])
    pk.add_linear("enc.global_out", mod.global_tok.tok_out)

    # ── 3. VocosSTFTClone24k inference backbone (`clone.*`) ──
    pk.add_linear("clone.spk_in", mod.spk_in)
    pk.add_linear("clone.inp", mod.inp)
    for i, blk in enumerate(mod.blocks):
        pk.add_convnext1d(f"clone.blk.{i}", blk, has_film=True)
    pk.add_xattn_res("clone.mid_xattn", mod.mid_xattn)
    pk.add_w16("clone.gru.w_ih_f", mod.gru.weight_ih_l0)
    pk.add_p32("clone.gru.b_ih_f", mod.gru.bias_ih_l0)
    pk.add_w16("clone.gru.w_hh_f", mod.gru.weight_hh_l0)
    pk.add_p32("clone.gru.b_hh_f", mod.gru.bias_hh_l0)
    pk.add_w16("clone.gru.w_ih_b", mod.gru.weight_ih_l0_reverse)
    pk.add_p32("clone.gru.b_ih_b", mod.gru.bias_ih_l0_reverse)
    pk.add_w16("clone.gru.w_hh_b", mod.gru.weight_hh_l0_reverse)
    pk.add_p32("clone.gru.b_hh_b", mod.gru.bias_hh_l0_reverse)
    pk.add_ln("clone.out_ln", mod.out_ln)
    pk.add_linear("clone.spk_gate", mod.spk_gate)
    pk.add_linear("clone.spk_shift", mod.spk_shift)
    pk.add_linear("clone.phon_proj", mod.phon_proj)
    pk.add_xattn_res("clone.hc_xattn", mod.hc_xattn)
    pk.add_linear("clone.head_smooth", mod.head_smooth)
    pk.add_linear("clone.spk_lti", mod.spk_lti)
    pk.add_linear("clone.hg32_head", mod.hg32_head)
    pk.add_linear("clone.hg32_lti", mod.hg32_lti)
    pk.add_p32("clone.studio_eq", mod.studio_eq)
    if mod.is_crown_gen13:
        pk.add_linear("clone.hp16_head", mod.hp16_head)
        pk.add_linear("clone.hp16_lti", mod.hp16_lti)
        pk.add_linear("clone.cpol.inp", mod.polisher.inp)
        for i, blk in enumerate(mod.polisher.blocks):
            pk.add_convnext1d(f"clone.cpol.blk.{i}", blk, has_film=True)
        pk.add_ln("clone.cpol.ln", mod.polisher.ln)
        pk.add_linear("clone.cpol.out", mod.polisher.out)

    # ── 4. StudioPolish24k (`pol.*`) ──
    has_polish = pol is not None
    if pol is not None:
        pk.add_linear("pol.inp", pol.inp)
        for i, blk in enumerate(pol.blocks):
            pk.add_convnext1d(f"pol.blk.{i}", blk, has_film=False)
        pk.add_ln("pol.ln", pol.ln)
        pk.add_linear("pol.head_lm", pol.head_lm)
        pk.add_linear("pol.head_cplx", pol.head_cplx)
        pk.add_conv1d_as_linear("pol.td_in", pol.td_in)
        for i in range(len(pol.dils)):
            pk.add_dwconv1d(f"pol.td_dw.{i}", pol.td_dws[i])
            pk.add_conv1d_as_linear(f"pol.td_fg.{i}", pol.td_fg[i])
            pk.add_conv1d_as_linear(f"pol.td_res.{i}", pol.td_res[i])
            pk.add_conv1d_as_linear(f"pol.td_sk.{i}", pol.td_sk[i])
        pk.add_conv1d_as_linear("pol.td_o1", pol.td_o1)
        pk.add_conv1d_as_linear("pol.td_o2", pol.td_o2)

    arch = {
        "encoderType": "ecapa2",
        "ecapa2Blocks": [
            {"name": b, "cin": ci, "cout": co, "sF": sf, "res": res, "ds": ds}
            for b, ci, co, sf, res, ds in ECAPA2_CONV_BLOCKS
        ],
        "dRef": 256,
        "spkD": 192,
        "mProtos": 32,
        "cloneDim": 416,
        "cloneBlocks": len(mod.blocks),
        "isCrownGen13": bool(mod.is_crown_gen13),
        "cpolDim": 256,
        "cpolBlocks": len(mod.polisher.blocks) if mod.is_crown_gen13 else 0,
        "cpolMaxScale": float(mod.polisher.max_scale) if mod.is_crown_gen13 else 0.0,
        "hasPolish": has_polish,
        "polDim": 320 if has_polish else 0,
        "polBlocks": len(pol.blocks) if has_polish else 0,
        "polTdC": 64 if has_polish else 0,
        "polDils": [int(d) for d in pol.dils] if has_polish else [],
        "bassCap": float(rt.bass_cap),
        "sub260RatioCap": float(rt.sub260_ratio_cap) if rt.sub260_ratio_cap is not None else 0.0,
    }

    raw = pk.finalize(arch)
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(out_gz), "wb", compresslevel=6) as f:
        f.write(raw)
    print(
        f"[Export] Wrote {out_gz} | raw={len(raw)/1e6:.2f} MB | gz={out_gz.stat().st_size/1e6:.2f} MB "
        f"(w16={pk.w16_u32_off*4/1e6:.2f} MB, q8={pk.q8_u32_off*4/1e6:.2f} MB, p32={pk.p32_f32_off*4/1e6:.2f} MB, tensors={len(pk.manifest)})",
        flush=True,
    )

    if golden_json is not None:
        # Deterministic 0.5s 16 kHz ref (fast for CPU/WebGPU unit test) + 0.5s 48 kHz carrier
        from chcv_v7_runtime import active_rms_normalize, SR as SR16
        t_ref = np.arange(8000, dtype=np.float32) / 16000.0
        ref16_raw = (
            0.12 * np.sin(2.0 * np.pi * 185.0 * t_ref)
            + 0.06 * np.sin(2.0 * np.pi * 370.0 * t_ref + 0.4)
            + 0.03 * np.sin(2.0 * np.pi * 740.0 * t_ref + 1.1)
        ).astype(np.float32)
        ref16 = np.asarray(active_rms_normalize(ref16_raw, SR16), dtype=np.float32)

        with torch.no_grad():
            f0_med = estimate_median_f0_hz(ref16)
            ec_v = F.normalize(ec2(torch.from_numpy(ref16).unsqueeze(0)).float(), dim=-1)[0]
            sv_v = F.normalize(w_ec2sv @ ec_v, dim=-1)
            spec64, act_idx = extract_browser_spec64_50hz(ref16, rt.W_ana64_16, rt.win16_np)
            s_cat = torch.from_numpy(spec64[act_idx]).unsqueeze(0)
            xr_zero = torch.zeros((1, s_cat.shape[1], 1024), dtype=torch.float32)
            mask_t = torch.ones((1, s_cat.shape[1]), dtype=torch.bool)
            R_32, _ = mod.ref_enc(xr_zero, s_cat, mask_t)
            pvec = torch.tensor([[math.log2(max(f0_med, 50.0) / 150.0), 0.16, 0.0]], dtype=torch.float32)
            spk_raw = torch.cat([sv_v.unsqueeze(0) * 16.0, ec_v.unsqueeze(0) * 14.0, torch.zeros((1, 64)), pvec], dim=-1)
            c_spk = mod.encode_spk(spk_raw)
            R_8 = mod.global_tok(spk_raw)
            R_tot = torch.cat([R_32, R_8], dim=1)
            pack = CHCV8SpeakerPack(
                name="golden",
                f0_prior_hz=f0_med,
                sv=sv_v,
                ec=ec_v,
                c_spk=c_spk,
                R_tot=R_tot,
                sex=("male" if f0_med < 155.0 else "female"),
            )

            t_car = np.arange(SR48 // 2, dtype=np.float32) / SR48
            car48 = (
                0.08 * np.sin(2.0 * np.pi * 180.0 * t_car)
                + 0.04 * np.sin(2.0 * np.pi * 540.0 * t_car + 0.2)
                + 0.02 * np.sin(2.0 * np.pi * 1620.0 * t_car + 0.9)
            ).astype(np.float32)
            out48 = rt.apply_wav48(car48, pack, enabled=True)

        fixture = {
            "version": 2,
            "refLen16k": int(len(ref16_raw)),
            "f0PriorHz": float(pack.f0_prior_hz),
            "sex": pack.sex,
            "ec192": [round(float(x), 5) for x in ec_v.numpy()],
            "sv256First16": [round(float(x), 5) for x in sv_v[:16].numpy()],
            "cSpk": [round(float(x), 5) for x in c_spk[0].numpy()],
            "rTotFirst16": [round(float(x), 5) for x in R_tot[0, 0, :16].numpy()],
            "rTotNorm": round(float(R_tot.norm().item()), 5),
            "out48Len": int(len(out48)),
            "out48Rms": round(float(np.sqrt(np.mean(out48 ** 2))), 6),
            "out48SampleSlice": [round(float(x), 6) for x in out48[4000:4064]],
        }
        golden_json.parent.mkdir(parents=True, exist_ok=True)
        golden_json.write_text(json.dumps(fixture, indent=2))
        print(f"[Export] Wrote CHVC0002 parity fixture to {golden_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default=str(REPO_ROOT / "out/hill/voice-clone-chcv8/ecapa2_sv_bridge.pt"))
    ap.add_argument("--clone", default=str(DEFAULT_CKPT_PATH))
    ap.add_argument("--polish", default=str(DEFAULT_POLISH_PATH))
    ap.add_argument("--out", default=str(REPO_ROOT / "web/public/data/voice-clone.chvc.gz"))
    ap.add_argument("--golden", default=str(REPO_ROOT / "web/tests/fixtures/voice_clone_golden.json"))
    args = ap.parse_args()
    export_bundle(
        Path(args.bridge),
        Path(args.clone),
        Path(args.polish) if args.polish else None,
        Path(args.out),
        Path(args.golden) if args.golden else None,
    )


if __name__ == "__main__":
    main()
