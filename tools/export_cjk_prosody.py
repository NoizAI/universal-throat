#!/usr/bin/env python3
"""Export pure-Rust/WASM CJK neural prosody & Japanese lexicon binary artifacts:
  1. public/data/prosody-zh.chcz.gz  (CHCZ0001: INT8 MandarinProsodyConformerV3 zero-BERT)
  2. public/data/prosody-ja.chcj.gz  (CHCJ0001: INT8 JapaneseProsodyConformer)
  3. public/data/ja-lexicon.bin.gz   (JLEX0001: compact MeCab-lite NAIST-jdic reading + pitch accent)

100% independent of English (`prosody-en.chcf.gz` is never touched).
"""
import argparse
import gzip
import os
import struct
import sys
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools", "prosody-server"))


def write_f32_arr(buf: bytearray, arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    buf.extend(a.tobytes())


def write_f16_arr(buf: bytearray, arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype=np.float16)
    buf.extend(a.tobytes())


def write_i8_linear(buf: bytearray, w: torch.Tensor, b: torch.Tensor):
    """Row-wise symmetric int8 linear: [rows, cols] -> scales[rows] f32 + q[rows*cols] i8 + bias[rows] f32."""
    wf = w.detach().cpu().float().numpy()
    bf = b.detach().cpu().float().numpy()
    rows, cols = wf.shape
    amax = np.max(np.abs(wf), axis=1)
    scales = np.where(amax > 1e-8, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(wf / scales[:, None]), -127, 127).astype(np.int8)
    buf.extend(struct.pack("<HH", rows, cols))
    write_f32_arr(buf, scales)
    buf.extend(np.ascontiguousarray(q).tobytes())
    write_f32_arr(buf, bf)


def write_ln(buf: bytearray, sd: dict, prefix: str):
    write_f32_arr(buf, sd[f"{prefix}.weight"].cpu().numpy())
    write_f32_arr(buf, sd[f"{prefix}.bias"].cpu().numpy())


def write_conformer_backbone(buf: bytearray, sd: dict, d_model: int, n_blocks: int, n_heads: int, kernel: int):
    write_i8_linear(buf, sd["in_proj.weight"], sd["in_proj.bias"])
    write_ln(buf, sd, "in_ln")
    for i in range(n_blocks):
        p = f"blocks.{i}"
        # ff1
        write_ln(buf, sd, f"{p}.ff1.0")
        write_i8_linear(buf, sd[f"{p}.ff1.1.weight"], sd[f"{p}.ff1.1.bias"])
        write_i8_linear(buf, sd[f"{p}.ff1.4.weight"], sd[f"{p}.ff1.4.bias"])
        # attn
        write_ln(buf, sd, f"{p}.attn_ln")
        write_i8_linear(buf, sd[f"{p}.attn.in_proj_weight"], sd[f"{p}.attn.in_proj_bias"])
        write_i8_linear(buf, sd[f"{p}.attn.out_proj.weight"], sd[f"{p}.attn.out_proj.bias"])
        # conv
        write_ln(buf, sd, f"{p}.conv_ln")
        write_i8_linear(buf, sd[f"{p}.conv_pw1.weight"], sd[f"{p}.conv_pw1.bias"])
        # dw: [d_model, 1, kernel] -> [d_model, kernel] f32 + bias[d_model] f32
        write_f32_arr(buf, sd[f"{p}.conv_dw.weight"].cpu().numpy().reshape(d_model, kernel))
        write_f32_arr(buf, sd[f"{p}.conv_dw.bias"].cpu().numpy())
        write_ln(buf, sd, f"{p}.conv_gn")
        write_i8_linear(buf, sd[f"{p}.conv_pw2.weight"], sd[f"{p}.conv_pw2.bias"])
        # ff2
        write_ln(buf, sd, f"{p}.ff2.0")
        write_i8_linear(buf, sd[f"{p}.ff2.1.weight"], sd[f"{p}.ff2.1.bias"])
        write_i8_linear(buf, sd[f"{p}.ff2.4.weight"], sd[f"{p}.ff2.4.bias"])
        # out_ln
        write_ln(buf, sd, f"{p}.out_ln")

    # 2-layer BiGRU: l0_f, l0_b, l1_f, l1_b
    for layer in (0, 1):
        for suffix in ("", "_reverse"):
            write_i8_linear(buf, sd[f"gru.weight_ih_l{layer}{suffix}"], sd[f"gru.bias_ih_l{layer}{suffix}"])
            write_i8_linear(buf, sd[f"gru.weight_hh_l{layer}{suffix}"], sd[f"gru.bias_hh_l{layer}{suffix}"])
    write_ln(buf, sd, "post_ln")


def write_mlp2(buf: bytearray, sd: dict, prefix: str):
    write_i8_linear(buf, sd[f"{prefix}.0.weight"], sd[f"{prefix}.0.bias"])
    write_i8_linear(buf, sd[f"{prefix}.2.weight"], sd[f"{prefix}.2.bias"])


def export_zh(ckpt_path: str, out_path: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    d_model = int(ck["d_model"])
    n_blocks = int(ck["n_blocks"])
    n_heads = int(ck["n_heads"])
    kernel = int(ck["kernel"])
    cfg = ck["cfg"]

    buf = bytearray()
    buf.extend(b"CHCZ0001")
    buf.extend(struct.pack("<HHHH", d_model, n_blocks, n_heads, kernel))

    # 6 embedding tables (f16)
    for key in ("e_onset.weight", "e_nuc.weight", "e_coda.weight", "e_tone.weight", "e_ptone.weight", "e_ntone.weight"):
        t = sd[key].cpu().numpy()
        buf.extend(struct.pack("<HH", t.shape[0], t.shape[1]))
        write_f16_arr(buf, t)

    write_conformer_backbone(buf, sd, d_model, n_blocks, n_heads, kernel)

    for head in ("head_f0", "head_dur", "head_pause", "head_breath", "head_art12", "head_onset12", "head_coda8"):
        write_mlp2(buf, sd, head)

    art12_max = np.array(cfg.get("art12_max_delta", ck.get("art12_max_delta")), dtype=np.float32)
    on12_max = np.array(cfg.get("onset12_max_delta", ck.get("onset12_max_delta")), dtype=np.float32)
    co8_max = np.array(cfg.get("coda8_max_delta", ck.get("coda8_max_delta")), dtype=np.float32)
    write_f32_arr(buf, art12_max)
    write_f32_arr(buf, on12_max)
    write_f32_arr(buf, co8_max)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    gz = gzip.compress(bytes(buf), compresslevel=9)
    with open(out_path, "wb") as f:
        f.write(gz)
    print(f"[CHCZ0001] Exported {out_path}: raw={len(buf)/1048576:.2f} MB, gz={len(gz)/1048576:.2f} MB")


def export_ja(ckpt_path: str, out_path: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    d_model = int(ck["d_model"])
    n_blocks = int(ck["n_blocks"])
    n_heads = int(ck["n_heads"])
    kernel = int(ck["kernel"])

    buf = bytearray()
    buf.extend(b"CHCJ0001")
    buf.extend(struct.pack("<HHHH", d_model, n_blocks, n_heads, kernel))

    # 8 embedding tables (f16)
    for key in (
        "e_onset.weight", "e_vowel.weight", "e_kind.weight",
        "e_hl.weight", "e_phl.weight", "e_nhl.weight",
        "e_pos.weight", "e_punct.weight",
    ):
        t = sd[key].cpu().numpy()
        buf.extend(struct.pack("<HH", t.shape[0], t.shape[1]))
        write_f16_arr(buf, t)

    write_conformer_backbone(buf, sd, d_model, n_blocks, n_heads, kernel)

    for head in ("head_f0", "head_dur", "head_pause", "head_energy", "head_art12", "head_onset4"):
        write_mlp2(buf, sd, head)

    art12_max = np.array(ck["art12_max_delta"], dtype=np.float32)
    on4_max = np.array(ck["onset4_max_delta"], dtype=np.float32)
    write_f32_arr(buf, art12_max)
    write_f32_arr(buf, on4_max)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    gz = gzip.compress(bytes(buf), compresslevel=9)
    with open(out_path, "wb") as f:
        f.write(gz)
    print(f"[CHCJ0001] Exported {out_path}: raw={len(buf)/1048576:.2f} MB, gz={len(gz)/1048576:.2f} MB")


# ---------------- JLEX0001: Pure-Rust MeCab-lite NAIST-jdic extractor ----------------

POS_LIST = [
    "その他", "名詞", "動詞", "形容詞", "副詞", "助詞", "助動詞",
    "連体詞", "接続詞", "接頭詞", "感動詞", "記号", "フィラー",
]
POS2ID = {p: i for i, p in enumerate(POS_LIST)}

POS_G1_LIST = [
    "*", "一般", "固有名詞", "自立", "非自立", "接尾", "数", "代名詞",
    "サ変接続", "形容動詞語幹", "副詞可能", "格助詞", "接続助詞", "係助詞",
    "終助詞", "副助詞", "並立助詞", "連体化", "名詞接続", "読点", "句点",
    "括弧開", "括弧閉", "空白", "アルファベット",
]
POSG1_2ID = {p: i for i, p in enumerate(POS_G1_LIST)}

CHAIN_MAP = {
    "*": 0, "C1": 1, "C2": 2, "C3": 3, "C4": 4, "C5": 5,
    "F1": 6, "F2": 7, "F3": 8, "F4": 9, "F5": 10, "F6": 11,
    "P1": 12, "P2": 13, "P4": 14, "P6": 15, "P14": 16,
}


def walk_mecab_darts(sb: bytes, dsize: int):
    """Walk MeCab Double-Array Trie (Darts) to recover exact (surface_bytes, token_start, token_count)."""
    n_units = dsize // 8
    units = np.frombuffer(sb, dtype=np.int32, offset=72, count=n_units * 2).reshape(n_units, 2)
    base_arr = units[:, 0]
    check_arr = units[:, 1]

    # Build adjacency from check_arr: children[parent] = list of (byte_val, child_idx)
    # In MeCab Darts: child = base[parent] + byte_val + 1 (or +0 for leaf '\0'), and check[child] == base[parent]
    # Note: multiple nodes can share the same base? No, in Darts check[child] stores base[parent] (non-negative).
    # Actually let's verify MeCab Darts convention directly on node 0!
    b0 = int(base_arr[0])
    # Map base_val -> node indices that have that base_val
    base_to_nodes = {}
    for idx in range(n_units):
        b = int(base_arr[idx])
        if b > 0:
            base_to_nodes.setdefault(b, []).append(idx)

    # For each node, find its children by scanning check_arr
    # In standard Darts: for parent p, b = base[p], child c = b + code; check[c] == b.
    # For terminal leaf: code = 0, c = b, check[b] == b, base[b] < 0, val = -base[b] - 1.
    # Let's group by check value!
    by_check = {}
    for c in range(1, n_units):
        chk = int(check_arr[c])
        if chk >= 0:
            by_check.setdefault(chk, []).append(c)

    results = []
    # Iterative DFS from root node 0
    stack = [(0, bytearray())]
    while stack:
        node, prefix = stack.pop()
        b = int(base_arr[node])
        if b < 0:
            continue
        kids = by_check.get(b)
        if not kids:
            continue
        for c in kids:
            code = c - b
            if code == 0:
                val = -int(base_arr[c]) - 1
                if val >= 0:
                    t_idx = val >> 8
                    t_cnt = val & 0xFF
                    results.append((bytes(prefix), t_idx, t_cnt))
            elif 1 <= code <= 256:
                nxt = bytearray(prefix)
                nxt.append(code - 1)
                stack.append((c, nxt))
    return results


def parse_chain_code(raw: str) -> int:
    if not raw or raw == "*":
        return 0
    # E.g. "C1" or "名詞%F2@0/動詞%F1" -> take primary rule or fallback
    if raw in CHAIN_MAP:
        return CHAIN_MAP[raw]
    for tok in raw.replace("/", ",").replace("%", ",").replace("@", ",").split(","):
        if tok in CHAIN_MAP:
            return CHAIN_MAP[tok]
    return 0


def export_ja_lexicon(dic_dir: str, out_path: str, max_proper_cost: int = 5000, max_general_cost: int = 7500):
    sb = open(os.path.join(dic_dir, "sys.dic"), "rb").read()
    magic, version, dtype, lexsize, lsize, rsize, dsize, tsize, fsize, _ = struct.unpack_from("<10I", sb, 0)
    tok_off = 72 + dsize
    feat_off = tok_off + tsize

    print(f"[JLEX0001] Walking MeCab Darts trie ({dsize // 8} units)...", flush=True)
    surfaces = walk_mecab_darts(sb, dsize)
    print(f"[JLEX0001] Recovered {len(surfaces)} surface keys from sys.dic", flush=True)

    # Filter and pack entries:
    # Keep ALL particles, auxiliaries, conjunctions, adverbs, interjections, pronouns, numbers,
    # prefixes, suffixes, symbols, fillers, adjectives, verbs (cost <= 9200),
    # general nouns (cost <= max_general_cost, or single-kanji), and common proper nouns (cost <= max_proper_cost).
    ALWAYS_KEEP_POS = {"助詞", "助動詞", "接続詞", "連体詞", "感動詞", "接頭詞", "記号", "フィラー", "副詞"}
    entries = []  # (surface_str, lc, rc, wcost, pos_id, posg1_id, acc, mora_size, chain_code, pron_str)

    kept_tokens = 0
    for surf_b, t_idx, t_cnt in surfaces:
        try:
            surf = surf_b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if not surf:
            continue
        is_single_char = (len(surf) == 1)
        for ti in range(t_idx, t_idx + t_cnt):
            lc, rc, posid, wcost, foff, _ = struct.unpack_from("<HHHhII", sb, tok_off + ti * 16)
            fend = sb.index(b"\x00", feat_off + foff)
            feat = sb[feat_off + foff:fend].decode("utf-8", "replace")
            parts = feat.split(",")
            pos = parts[0] if len(parts) > 0 else "その他"
            posg1 = parts[1] if len(parts) > 1 else "*"
            pron = parts[8] if len(parts) > 8 else (parts[7] if len(parts) > 7 else "*")
            acc_str = parts[9] if len(parts) > 9 else "*/*"
            chain_str = parts[10] if len(parts) > 10 else "*"

            keep = False
            if pos in ALWAYS_KEEP_POS or is_single_char:
                keep = True
            elif pos == "形容詞":
                keep = True
            elif pos == "動詞":
                keep = True
            elif pos == "名詞":
                if posg1 in ("数", "代名詞", "非自立", "接尾", "副詞可能", "形容動詞語幹"):
                    keep = True
                elif posg1 == "固有名詞":
                    keep = (wcost <= max_proper_cost)
                else:
                    keep = (wcost <= max_general_cost)
            if not keep:
                continue

            if pron == "*" or not pron:
                pron = ""
            acc, mora_sz = 0, 0
            if "/" in acc_str:
                a_s, m_s = acc_str.split("/", 1)
                a_s = a_s.split(":")[0]
                m_s = m_s.split(":")[0]
                if a_s.isdigit():
                    acc = min(255, int(a_s))
                if m_s.isdigit():
                    mora_sz = min(255, int(m_s))

            entries.append((
                surf,
                lc,
                rc,
                wcost,
                POS2ID.get(pos, 0),
                POSG1_2ID.get(posg1, 0),
                acc,
                mora_sz,
                parse_chain_code(chain_str),
                pron,
            ))
            kept_tokens += 1

    # Group by surface, sorted by UTF-8 byte order for fast Rust binary search
    by_surf = {}
    for e in entries:
        by_surf.setdefault(e[0], []).append(e[1:])
    sorted_surfs = sorted(by_surf.keys(), key=lambda s: s.encode("utf-8"))
    print(f"[JLEX0001] Kept {len(sorted_surfs)} surfaces / {kept_tokens} tokens (from {lexsize})", flush=True)

    # MeCab matrix.bin stores cost(rc -> lc) at index `lc * rsize + rc`.
    # Transpose to [rsize, lsize] so runtime lookup is simply `uniq_mat[rc_q * n_lc + lc_q] * mat_scale`.
    mb = open(os.path.join(dic_dir, "matrix.bin"), "rb").read()
    m_lsize, m_rsize = struct.unpack_from("<HH", mb, 0)
    mat_full = np.frombuffer(mb, dtype=np.int16, offset=4).reshape(m_lsize, m_rsize).T.copy()
    # Note: MeCab matrix indexing is mat[rc * lsize + lc] (where BOS has rc=0, EOS has lc=0).
    # Quantize to i8 with scale=128 (covers [-16256, +16256] cleanly; clamp outliers).
    MAT_SCALE = 128
    mat_q = np.clip(np.round(mat_full.astype(np.float32) / MAT_SCALE), -127, 127).astype(np.int8)

    # Deduplicate identical rows/cols AFTER quantization -> massive lossless shrinkage!
    uniq_rows, rc_remap = np.unique(mat_q, axis=0, return_inverse=True)
    uniq_mat, lc_remap = np.unique(uniq_rows, axis=1, return_inverse=True)
    n_rc, n_lc = uniq_mat.shape
    print(
        f"[JLEX0001] Quantized matrix (scale={MAT_SCALE}): {m_rsize}x{m_lsize} -> {n_rc}x{n_lc} "
        f"(raw={uniq_mat.nbytes/1024:.1f}KB, gz={len(gzip.compress(uniq_mat.tobytes(), 9))/1024:.1f}KB)",
        flush=True,
    )

    # Build binary JLEX0001:
    # Header: magic "JLEX0001" (8B)
    #   n_surfs: u32, n_tokens: u32, n_rc: u16, n_lc: u16, mat_scale: u16, max_surf_bytes: u16
    #   bos_rc: u16, eos_lc: u16
    # Matrix: uniq_mat[n_rc * n_lc] i8
    # String pool (surfaces concatenated UTF-8) + surface index:
    #   surf_pool_len: u32, surf_pool[surf_pool_len] u8
    #   surf_recs[n_surfs]: (surf_off: u32, tok_start: u32, surf_len: u8, tok_cnt: u8) -> 10B each (packed tightly)
    # Pron string pool (unique prons concatenated UTF-8):
    #   pron_pool_len: u32, pron_pool[pron_pool_len] u8
    # Tokens[n_tokens]: (lc_q: u16, rc_q: u16, wcost: i16, pos_id: u8, posg1_id: u8, acc: u8, mora_sz: u8, chain: u8, pron_len: u8, pron_off: u32) -> 16B
    # Wait: even smaller! We can sort tokens and pack surf_off/tok_start as u32 + surf_len/tok_cnt u8, pron_off u32!
    surf_pool = bytearray()
    pron_pool = bytearray()
    pron_map = {}

    def intern_pron(p: str) -> tuple[int, int]:
        if p in pron_map:
            return pron_map[p]
        pb = p.encode("utf-8")
        off = len(pron_pool)
        pron_pool.extend(pb)
        res = (off, min(255, len(pb)))
        pron_map[p] = res
        return res

    surf_recs = bytearray()
    tok_recs = bytearray()
    tok_cursor = 0
    max_surf_b = 0

    for surf in sorted_surfs:
        sb_u8 = surf.encode("utf-8")
        if len(sb_u8) > 255:
            continue
        max_surf_b = max(max_surf_b, len(sb_u8))
        toks = by_surf[surf][:255]
        s_off = len(surf_pool)
        surf_pool.extend(sb_u8)
        surf_recs.extend(struct.pack("<IIBB", s_off, tok_cursor, len(sb_u8), len(toks)))
        for (lc, rc, wcost, pos_id, posg1_id, acc, mora_sz, chain, pron) in toks:
            lc_q = int(lc_remap[lc]) if lc < len(lc_remap) else int(lc_remap[0])
            rc_q = int(rc_remap[rc]) if rc < len(rc_remap) else int(rc_remap[0])
            p_off, p_len = intern_pron(pron)
            tok_recs.extend(struct.pack(
                "<HHhBBBBBB I".replace(" ", ""),
                lc_q, rc_q, wcost, pos_id, posg1_id, acc, mora_sz, chain, p_len, p_off,
            ))
            tok_cursor += 1

    n_surfs_out = len(surf_recs) // 10
    bos_rc = int(rc_remap[0])
    eos_lc = int(lc_remap[0])

    out = bytearray()
    out.extend(b"JLEX0001")
    out.extend(struct.pack("<IIHHHHHH", n_surfs_out, tok_cursor, n_rc, n_lc, MAT_SCALE, max_surf_b, bos_rc, eos_lc))
    out.extend(np.ascontiguousarray(uniq_mat).tobytes())
    out.extend(struct.pack("<I", len(surf_pool)))
    out.extend(surf_pool)
    out.extend(surf_recs)
    out.extend(struct.pack("<I", len(pron_pool)))
    out.extend(pron_pool)
    out.extend(tok_recs)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    gz = gzip.compress(bytes(out), compresslevel=9)
    with open(out_path, "wb") as f:
        f.write(gz)
    print(f"[JLEX0001] Exported {out_path}: raw={len(out)/1048576:.2f} MB, gz={len(gz)/1048576:.2f} MB (surfs={n_surfs_out}, toks={tok_cursor})")

    # Copy BSD-3-Clause license notice beside the data files
    lic_src = os.path.join(dic_dir, "COPYING")
    lic_dst = os.path.join(os.path.dirname(out_path), "OPENJTALK-DIC-LICENSE.txt")
    if os.path.isfile(lic_src):
        with open(lic_src, "rb") as fs, open(lic_dst, "wb") as fd:
            fd.write(fs.read())
        print(f"[JLEX0001] Copied license -> {lic_dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dic-dir", default="/tmp/ojt_dic/open_jtalk_dic_utf_8-1.11")
    ap.add_argument("--skip-lex", action="store_true")
    args = ap.parse_args()
    export_zh(
        os.path.join(REPO, "tools/prosody-server/prosody-zh.pt"),
        os.path.join(REPO, "web/public/data/prosody-zh.chcz.gz"),
    )
    export_ja(
        os.path.join(REPO, "tools/prosody-server/prosody-ja.pt"),
        os.path.join(REPO, "web/public/data/prosody-ja.chcj.gz"),
    )
    if not args.skip_lex and os.path.isdir(args.dic_dir):
        export_ja_lexicon(args.dic_dir, os.path.join(REPO, "web/public/data/ja-lexicon.bin.gz"))


if __name__ == "__main__":
    main()
