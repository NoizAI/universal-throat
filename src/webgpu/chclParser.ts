/**
 * Binary parser and zero-overhead weight folder for `CHCL0003` CJK LoRA Acoustic Cavity weights
 * on WebGPU (`S1 + RFM + SymVocos`).
 *
 * Folding `W_eff = W_base + B[lang] @ A[lang]` into `w16` and LayerNorm FiLM into `p32` once on
 * language/gender switch costs < 5 ms, uses 0% extra GPU FLOPs during synthesis, and restores the
 * exact `baseW16` / `baseP32` when switching back to English (`cavityLang === 0`, 100% bit-exact).
 */

import {
  f16ToF32,
  f32ToF16,
  type DenseDesc,
  type LayerNormDesc,
  type ParsedChcv8Gpu,
} from "./chcv8Parser.ts";

const N_MELS = 100;
const N_BINS_24 = 513;
const FLAG_HAS_S1 = 1 << 0;
const FLAG_HAS_RFM = 1 << 1;
const FLAG_HAS_S2 = 1 << 2;
const FLAG_APPLY_DEFOG = 1 << 3;

export interface LoRaPairJs {
  nLangs: number;
  inDim: number;
  outDim: number;
  rank: number;
  a: Float32Array; // [nLangs, rank, inDim]
  b: Float32Array; // [nLangs, outDim, rank]
}

export interface S1CjkLoRaJs {
  dS1: number;
  nBase: number;
  nSym: number;
  inFilm: Float32Array;
  hFilm: Float32Array;
  baseFilm: Float32Array;
  symFilm: Float32Array;
  outFilm: Float32Array;
  symOutFilm: Float32Array;
  melBias: Float32Array;
  inConv: LoRaPairJs;
  fwd0Ih: LoRaPairJs;
  fwd0Hh: LoRaPairJs;
  fwd1Ih: LoRaPairJs;
  fwd1Hh: LoRaPairJs;
  bwd0Ih: LoRaPairJs;
  bwd0Hh: LoRaPairJs;
  bwd1Ih: LoRaPairJs;
  bwd1Hh: LoRaPairJs;
  basePw1: LoRaPairJs[];
  basePw2: LoRaPairJs[];
  symPw1: LoRaPairJs[];
  symPw2: LoRaPairJs[];
  outProj: LoRaPairJs;
  symOutProj: LoRaPairJs;
}

export interface RfmCjkLoRaJs {
  dim: number;
  nCond: number;
  nVel: number;
  condFilm: Float32Array;
  condOutFilm: Float32Array;
  velFilm: Float32Array;
  velOutFilm: Float32Array;
  condPw1: LoRaPairJs[];
  condPw2: LoRaPairJs[];
  velPw1: LoRaPairJs[];
  velPw2: LoRaPairJs[];
  velOut: LoRaPairJs;
}

export interface S2CjkLoRaJs {
  d: number;
  nBlk: number;
  normInFilm: Float32Array;
  blkFilm: Float32Array;
  normOutFilm: Float32Array;
  embed: LoRaPairJs;
  blkPw1: LoRaPairJs[];
  blkPw2: LoRaPairJs[];
  head: LoRaPairJs;
}

export interface ParsedChclGpu {
  flags: number;
  nLangs: number;
  nBanks: number;
  rfmSteps: number;
  rfmTemp: number;
  rfmCfg: number;
  dtSharp: number;
  applyDefog: boolean;
  s1: S1CjkLoRaJs | null;
  rfm: RfmCjkLoRaJs | null;
  s2: S2CjkLoRaJs | null;
}

class BinReader {
  readonly view: DataView;
  readonly bytes: Uint8Array;
  pos = 0;

  constructor(bytes: Uint8Array) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  magic(): string {
    const s = String.fromCharCode(...this.bytes.subarray(this.pos, this.pos + 8));
    this.pos += 8;
    return s;
  }
  u16(): number {
    const v = this.view.getUint16(this.pos, true);
    this.pos += 2;
    return v;
  }
  u32(): number {
    const v = this.view.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }
  f32(): number {
    const v = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }
  slice(n: number): Uint8Array {
    const s = this.bytes.subarray(this.pos, this.pos + n);
    this.pos += n;
    return s;
  }
  f16Vec(n: number): Float32Array {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = f16ToF32(this.view.getUint16(this.pos + i * 2, true));
    }
    this.pos += n * 2;
    return out;
  }
}

function readLoRa(r: BinReader, nLangs: number, inDim: number, outDim: number, rank: number): LoRaPairJs {
  const a = r.f16Vec(nLangs * rank * inDim);
  const b = r.f16Vec(nLangs * outDim * rank);
  return { nLangs, inDim, outDim, rank, a, b };
}

function permuteConv1dIn(lo: LoRaPairJs, inCh: number, k: number): void {
  const out = new Float32Array(lo.a.length);
  for (let l = 0; l < lo.nLangs; l++) {
    for (let rk = 0; rk < lo.rank; rk++) {
      const base = (l * lo.rank + rk) * lo.inDim;
      for (let ic = 0; ic < inCh; ic++) {
        for (let ki = 0; ki < k; ki++) {
          out[base + ki * inCh + ic] = lo.a[base + ic * k + ki];
        }
      }
    }
  }
  lo.a = out;
}

function parseS1(bytes: Uint8Array): S1CjkLoRaJs | null {
  const r = new BinReader(bytes);
  if (r.magic() !== "CHCL0002") return null;
  r.u16(); // flags
  const nLangs = r.u16();
  const nBanks = r.u16();
  const rank = r.u16();
  const dS1 = r.u16();
  const uDim = r.u16();
  const hBase = r.u16();
  const nBase = r.u16();
  const hSym = r.u16();
  const nSym = r.u16();
  r.f32(); // dt_sharp

  const inFilm = r.f16Vec(nBanks * 2 * dS1);
  const hFilm = r.f16Vec(nBanks * 2 * dS1);
  const baseFilm = r.f16Vec(nBanks * nBase * 2 * dS1);
  const symFilm = r.f16Vec(nBanks * nSym * 2 * dS1);
  const outFilm = r.f16Vec(nBanks * 2 * dS1);
  const symOutFilm = r.f16Vec(nBanks * 2 * dS1);
  const melBias = r.f16Vec(nBanks * N_MELS);

  const inConv = readLoRa(r, nLangs, uDim * 5, dS1, rank);
  permuteConv1dIn(inConv, uDim, 5);
  const fwd0Ih = readLoRa(r, nLangs, dS1, 3 * dS1, rank);
  const fwd0Hh = readLoRa(r, nLangs, dS1, 3 * dS1, rank);
  const fwd1Ih = readLoRa(r, nLangs, dS1, 3 * dS1, rank);
  const fwd1Hh = readLoRa(r, nLangs, dS1, 3 * dS1, rank);
  const bwd0Ih = readLoRa(r, nLangs, dS1, 3 * dS1, rank);
  const bwd0Hh = readLoRa(r, nLangs, dS1, 3 * dS1, rank);
  const bwd1Ih = readLoRa(r, nLangs, dS1, 3 * dS1, rank);
  const bwd1Hh = readLoRa(r, nLangs, dS1, 3 * dS1, rank);

  const basePw1: LoRaPairJs[] = [];
  const basePw2: LoRaPairJs[] = [];
  for (let i = 0; i < nBase; i++) {
    basePw1.push(readLoRa(r, nLangs, dS1, hBase, rank));
    basePw2.push(readLoRa(r, nLangs, hBase, dS1, rank));
  }
  const symPw1: LoRaPairJs[] = [];
  const symPw2: LoRaPairJs[] = [];
  for (let i = 0; i < nSym; i++) {
    symPw1.push(readLoRa(r, nLangs, dS1, hSym, rank));
    symPw2.push(readLoRa(r, nLangs, hSym, dS1, rank));
  }
  const outProj = readLoRa(r, nLangs, dS1, N_MELS, rank);
  const symOutProj = readLoRa(r, nLangs, dS1, N_MELS, rank);
  return {
    dS1, nBase, nSym, inFilm, hFilm, baseFilm, symFilm, outFilm, symOutFilm, melBias,
    inConv, fwd0Ih, fwd0Hh, fwd1Ih, fwd1Hh, bwd0Ih, bwd0Hh, bwd1Ih, bwd1Hh,
    basePw1, basePw2, symPw1, symPw2, outProj, symOutProj,
  };
}

function parseRfm(bytes: Uint8Array): RfmCjkLoRaJs | null {
  const r = new BinReader(bytes);
  if (r.magic() !== "CHRF0001") return null;
  const nLangs = r.u16();
  const nBanks = r.u16();
  const rank = r.u16();
  const dim = r.u16();
  const hidden = r.u16();
  const nCond = r.u16();
  const nVel = r.u16();
  const nLo = r.u16();

  const condFilm = r.f16Vec(nBanks * nCond * 2 * dim);
  const condOutFilm = r.f16Vec(nBanks * 2 * dim);
  const velFilm = r.f16Vec(nBanks * nVel * 2 * dim);
  const velOutFilm = r.f16Vec(nBanks * 2 * dim);
  const condPw1: LoRaPairJs[] = [];
  const condPw2: LoRaPairJs[] = [];
  for (let i = 0; i < nCond; i++) {
    condPw1.push(readLoRa(r, nLangs, dim, hidden, rank));
    condPw2.push(readLoRa(r, nLangs, hidden, dim, rank));
  }
  const velPw1: LoRaPairJs[] = [];
  const velPw2: LoRaPairJs[] = [];
  for (let i = 0; i < nVel; i++) {
    velPw1.push(readLoRa(r, nLangs, dim, hidden, rank));
    velPw2.push(readLoRa(r, nLangs, hidden, dim, rank));
  }
  const velOut = readLoRa(r, nLangs, dim, nLo, rank);
  return { dim, nCond, nVel, condFilm, condOutFilm, velFilm, velOutFilm, condPw1, condPw2, velPw1, velPw2, velOut };
}

function parseS2(bytes: Uint8Array): S2CjkLoRaJs | null {
  const r = new BinReader(bytes);
  if (r.magic() !== "CHVS0001") return null;
  const nLangs = r.u16();
  const nBanks = r.u16();
  const rank = r.u16();
  const d = r.u16();
  const h = r.u16();
  const nBlk = r.u16();

  const normInFilm = r.f16Vec(nBanks * 2 * d);
  const blkFilm = r.f16Vec(nBanks * nBlk * 2 * d);
  const normOutFilm = r.f16Vec(nBanks * 2 * d);
  const embed = readLoRa(r, nLangs, N_MELS * 7, d, rank);
  permuteConv1dIn(embed, N_MELS, 7);
  const blkPw1: LoRaPairJs[] = [];
  const blkPw2: LoRaPairJs[] = [];
  for (let i = 0; i < nBlk; i++) {
    blkPw1.push(readLoRa(r, nLangs, d, h, rank));
    blkPw2.push(readLoRa(r, nLangs, h, d, rank));
  }
  const head = readLoRa(r, nLangs, d, 2 * N_BINS_24, rank);
  return { d, nBlk, normInFilm, blkFilm, normOutFilm, embed, blkPw1, blkPw2, head };
}

export function parseChclForWebGpu(bytes: Uint8Array): ParsedChclGpu | null {
  if (bytes.length < 24) return null;
  const r = new BinReader(bytes);
  if (r.magic() !== "CHCL0003") return null;
  const flags = r.u32();
  const nLangs = r.u16();
  const nBanks = r.u16();
  const rfmSteps = Math.max(1, r.u16());
  const rfmTemp = r.u16() * 0.001;
  const rfmCfg = r.u16() * 0.001;
  const dtSharp = r.u16() * 0.001;
  const s1 = (flags & FLAG_HAS_S1) !== 0 ? parseS1(r.slice(r.u32())) : null;
  const rfm = (flags & FLAG_HAS_RFM) !== 0 ? parseRfm(r.slice(r.u32())) : null;
  const s2 = (flags & FLAG_HAS_S2) !== 0 ? parseS2(r.slice(r.u32())) : null;
  return {
    flags,
    nLangs,
    nBanks,
    rfmSteps,
    rfmTemp,
    rfmCfg,
    dtSharp,
    applyDefog: (flags & FLAG_APPLY_DEFOG) !== 0,
    s1,
    rfm,
    s2,
  };
}

function foldLoRaIntoW16(w16: Uint32Array, desc: DenseDesc, lo: LoRaPairJs, lang: number): void {
  const { rows, cols, k2, wOff } = desc;
  if (rows !== lo.outDim || cols !== lo.inDim || lang >= lo.nLangs) return;
  const rk = lo.rank;
  const aOff = lang * rk * cols;
  const bOff = lang * rows * rk;
  const a = lo.a;
  const b = lo.b;
  for (let r = 0; r < rows; r++) {
    const rowW = wOff + r * k2;
    const bRow = bOff + r * rk;
    for (let c = 0; c < cols; c += 2) {
      const packed = w16[rowW + (c >> 1)];
      let d0 = 0;
      for (let k = 0; k < rk; k++) d0 += b[bRow + k] * a[aOff + k * cols + c];
      const v0 = f16ToF32(packed & 0xffff) + d0;
      let hiBits = (packed >>> 16) & 0xffff;
      if (c + 1 < cols) {
        let d1 = 0;
        for (let k = 0; k < rk; k++) d1 += b[bRow + k] * a[aOff + k * cols + c + 1];
        const v1 = f16ToF32(hiBits) + d1;
        hiBits = f32ToF16(v1);
      }
      w16[rowW + (c >> 1)] = (f32ToF16(v0) | (hiBits << 16)) >>> 0;
    }
  }
}

function foldFilmIntoLn(p32: Float32Array, ln: LayerNormDesc, film: Float32Array, filmOff: number): void {
  const d = ln.dim;
  for (let c = 0; c < d; c++) {
    const scale = 1.0 + film[filmOff + c];
    const shift = film[filmOff + d + c];
    p32[ln.wOff + c] *= scale;
    p32[ln.bOff + c] = p32[ln.bOff + c] * scale + shift;
  }
}

/**
 * Materialize folded `(w16, p32)` for CJK `(lang, bank)` directly from immutable English base
 * buffers (`baseW16`, `baseP32`). Zero extra GPU FLOPs during inference!
 */
export function foldChclIntoGpuBuffers(
  parsed: ParsedChcv8Gpu,
  chcl: ParsedChclGpu,
  baseW16: Uint32Array,
  baseP32: Float32Array,
  lang: number,
  bank: number,
  cjkHFilmOff: number,
  cjkMelBiasOff: number,
): { w16: Uint32Array; p32: Float32Array } {
  const w16 = baseW16.slice();
  const p32 = baseP32.slice();

  if (chcl.s1 && parsed.s1) {
    const s1 = parsed.s1;
    const cs1 = chcl.s1;
    const d = s1.d;
    foldLoRaIntoW16(w16, s1.inConv.mat, cs1.inConv, lang);
    foldFilmIntoLn(p32, s1.inLn, cs1.inFilm, bank * 2 * d);
    foldLoRaIntoW16(w16, s1.fwdGru0.wIh, cs1.fwd0Ih, lang);
    foldLoRaIntoW16(w16, s1.fwdGru0.wHh, cs1.fwd0Hh, lang);
    foldLoRaIntoW16(w16, s1.fwdGru1.wIh, cs1.fwd1Ih, lang);
    foldLoRaIntoW16(w16, s1.fwdGru1.wHh, cs1.fwd1Hh, lang);
    if (s1.ext) {
      foldLoRaIntoW16(w16, s1.ext.bwdGru0.wIh, cs1.bwd0Ih, lang);
      foldLoRaIntoW16(w16, s1.ext.bwdGru0.wHh, cs1.bwd0Hh, lang);
      foldLoRaIntoW16(w16, s1.ext.bwdGru1.wIh, cs1.bwd1Ih, lang);
      foldLoRaIntoW16(w16, s1.ext.bwdGru1.wHh, cs1.bwd1Hh, lang);
    }
    p32.set(cs1.hFilm.subarray(bank * 2 * d, (bank + 1) * 2 * d), cjkHFilmOff);
    for (let i = 0; i < Math.min(s1.baseBlocks.length, cs1.nBase); i++) {
      foldFilmIntoLn(p32, s1.baseBlocks[i].ln, cs1.baseFilm, (bank * cs1.nBase + i) * 2 * d);
      foldLoRaIntoW16(w16, s1.baseBlocks[i].pw1, cs1.basePw1[i], lang);
      foldLoRaIntoW16(w16, s1.baseBlocks[i].pw2, cs1.basePw2[i], lang);
    }
    foldFilmIntoLn(p32, s1.outLn, cs1.outFilm, bank * 2 * d);
    foldLoRaIntoW16(w16, s1.outProj, cs1.outProj, lang);
    if (s1.ext) {
      for (let i = 0; i < Math.min(s1.ext.symBlocks.length, cs1.nSym); i++) {
        foldFilmIntoLn(p32, s1.ext.symBlocks[i].ln, cs1.symFilm, (bank * cs1.nSym + i) * 2 * d);
        foldLoRaIntoW16(w16, s1.ext.symBlocks[i].pw1, cs1.symPw1[i], lang);
        foldLoRaIntoW16(w16, s1.ext.symBlocks[i].pw2, cs1.symPw2[i], lang);
      }
      foldFilmIntoLn(p32, s1.ext.symOutLn, cs1.symOutFilm, bank * 2 * d);
      foldLoRaIntoW16(w16, s1.ext.symOutProj, cs1.symOutProj, lang);
    }
    p32.set(cs1.melBias.subarray(bank * N_MELS, (bank + 1) * N_MELS), cjkMelBiasOff);
  }

  if (chcl.rfm && parsed.rfm) {
    const rfm = parsed.rfm;
    const cr = chcl.rfm;
    const dim = rfm.dim;
    for (let i = 0; i < Math.min(rfm.condBlocks.length, cr.nCond); i++) {
      foldFilmIntoLn(p32, rfm.condBlocks[i].ln, cr.condFilm, (bank * cr.nCond + i) * 2 * dim);
      foldLoRaIntoW16(w16, rfm.condBlocks[i].pw1, cr.condPw1[i], lang);
      foldLoRaIntoW16(w16, rfm.condBlocks[i].pw2, cr.condPw2[i], lang);
    }
    foldFilmIntoLn(p32, rfm.condOutLn, cr.condOutFilm, bank * 2 * dim);
    for (let i = 0; i < Math.min(rfm.velBlocks.length, cr.nVel); i++) {
      foldFilmIntoLn(p32, rfm.velBlocks[i].ln, cr.velFilm, (bank * cr.nVel + i) * 2 * dim);
      foldLoRaIntoW16(w16, rfm.velBlocks[i].pw1, cr.velPw1[i], lang);
      foldLoRaIntoW16(w16, rfm.velBlocks[i].pw2, cr.velPw2[i], lang);
    }
    foldFilmIntoLn(p32, rfm.velOutLn, cr.velOutFilm, bank * 2 * dim);
    foldLoRaIntoW16(w16, rfm.velOut, cr.velOut, lang);
  }

  if (chcl.s2 && parsed.s2) {
    const s2 = parsed.s2;
    const cs2 = chcl.s2;
    const d = s2.d;
    foldLoRaIntoW16(w16, s2.embed.mat, cs2.embed, lang);
    foldFilmIntoLn(p32, s2.normIn, cs2.normInFilm, bank * 2 * d);
    for (let i = 0; i < Math.min(s2.blocks.length, cs2.nBlk); i++) {
      foldFilmIntoLn(p32, s2.blocks[i].ln, cs2.blkFilm, (bank * cs2.nBlk + i) * 2 * d);
      foldLoRaIntoW16(w16, s2.blocks[i].pw1, cs2.blkPw1[i], lang);
      foldLoRaIntoW16(w16, s2.blocks[i].pw2, cs2.blkPw2[i], lang);
    }
    foldFilmIntoLn(p32, s2.normOut, cs2.normOutFilm, bank * 2 * d);
    foldLoRaIntoW16(w16, s2.head, cs2.head, lang);
  }

  return { w16, p32 };
}

export interface GpuFoldOp {
  desc: DenseDesc;
  rank: number;
  aOff: number;
  bOff: number;
}

export interface PackedChclGpuLora {
  /** Concatenated f32 LoRA A/B weights uploaded once to a GPU storage buffer. */
  loraF32: Float32Array;
  /** Per-language fold dispatch descriptors (`opsByLang[lang]`, `lang` in `0..nLangs-1`). */
  opsByLang: GpuFoldOp[][];
}

/**
 * Pack all `CHCL0003` LoRA A/B matrices into one flat `Float32Array` + per-language GPU fold op list
 * so `Chcv8WebGpuEngine` folds `W_eff = W_base + B @ A` directly on the GPU in < 2 ms (vs ~1.5 s JS CPU).
 */
export function packChclLoraForGpu(parsed: ParsedChcv8Gpu, chcl: ParsedChclGpu): PackedChclGpuLora {
  const pairs: Array<{ desc: DenseDesc; lo: LoRaPairJs }> = [];
  const push = (desc: DenseDesc, lo: LoRaPairJs) => {
    if (desc.rows === lo.outDim && desc.cols === lo.inDim) {
      pairs.push({ desc, lo });
    }
  };

  if (chcl.s1 && parsed.s1) {
    const s1 = parsed.s1;
    const cs1 = chcl.s1;
    push(s1.inConv.mat, cs1.inConv);
    push(s1.fwdGru0.wIh, cs1.fwd0Ih);
    push(s1.fwdGru0.wHh, cs1.fwd0Hh);
    push(s1.fwdGru1.wIh, cs1.fwd1Ih);
    push(s1.fwdGru1.wHh, cs1.fwd1Hh);
    if (s1.ext) {
      push(s1.ext.bwdGru0.wIh, cs1.bwd0Ih);
      push(s1.ext.bwdGru0.wHh, cs1.bwd0Hh);
      push(s1.ext.bwdGru1.wIh, cs1.bwd1Ih);
      push(s1.ext.bwdGru1.wHh, cs1.bwd1Hh);
    }
    for (let i = 0; i < Math.min(s1.baseBlocks.length, cs1.nBase); i++) {
      push(s1.baseBlocks[i].pw1, cs1.basePw1[i]);
      push(s1.baseBlocks[i].pw2, cs1.basePw2[i]);
    }
    push(s1.outProj, cs1.outProj);
    if (s1.ext) {
      for (let i = 0; i < Math.min(s1.ext.symBlocks.length, cs1.nSym); i++) {
        push(s1.ext.symBlocks[i].pw1, cs1.symPw1[i]);
        push(s1.ext.symBlocks[i].pw2, cs1.symPw2[i]);
      }
      push(s1.ext.symOutProj, cs1.symOutProj);
    }
  }
  if (chcl.rfm && parsed.rfm) {
    const rfm = parsed.rfm;
    const cr = chcl.rfm;
    for (let i = 0; i < Math.min(rfm.condBlocks.length, cr.nCond); i++) {
      push(rfm.condBlocks[i].pw1, cr.condPw1[i]);
      push(rfm.condBlocks[i].pw2, cr.condPw2[i]);
    }
    for (let i = 0; i < Math.min(rfm.velBlocks.length, cr.nVel); i++) {
      push(rfm.velBlocks[i].pw1, cr.velPw1[i]);
      push(rfm.velBlocks[i].pw2, cr.velPw2[i]);
    }
    push(rfm.velOut, cr.velOut);
  }
  if (chcl.s2 && parsed.s2) {
    const s2 = parsed.s2;
    const cs2 = chcl.s2;
    push(s2.embed.mat, cs2.embed);
    for (let i = 0; i < Math.min(s2.blocks.length, cs2.nBlk); i++) {
      push(s2.blocks[i].pw1, cs2.blkPw1[i]);
      push(s2.blocks[i].pw2, cs2.blkPw2[i]);
    }
    push(s2.head, cs2.head);
  }

  let totalFloats = 0;
  for (const { lo } of pairs) totalFloats += lo.a.length + lo.b.length;
  const loraF32 = new Float32Array(Math.max(4, totalFloats));
  const opsByLang: GpuFoldOp[][] = Array.from({ length: chcl.nLangs }, () => []);

  let cursor = 0;
  for (const { desc, lo } of pairs) {
    const aBase = cursor;
    loraF32.set(lo.a, aBase);
    cursor += lo.a.length;
    const bBase = cursor;
    loraF32.set(lo.b, bBase);
    cursor += lo.b.length;

    const aStride = lo.rank * lo.inDim;
    const bStride = lo.outDim * lo.rank;
    const nL = Math.min(chcl.nLangs, lo.nLangs);
    for (let l = 0; l < nL; l++) {
      opsByLang[l].push({
        desc,
        rank: lo.rank,
        aOff: aBase + l * aStride,
        bOff: bBase + l * bStride,
      });
    }
  }
  return { loraF32, opsByLang };
}

/** Fold only the small `p32` LayerNorm FiLM + `h_film` + `mel_bias` (~0.3 ms on CPU). */
export function foldChclP32Only(
  parsed: ParsedChcv8Gpu,
  chcl: ParsedChclGpu,
  baseP32: Float32Array,
  bank: number,
  cjkHFilmOff: number,
  cjkMelBiasOff: number,
): Float32Array {
  const p32 = baseP32.slice();
  if (chcl.s1 && parsed.s1) {
    const s1 = parsed.s1;
    const cs1 = chcl.s1;
    const d = s1.d;
    foldFilmIntoLn(p32, s1.inLn, cs1.inFilm, bank * 2 * d);
    p32.set(cs1.hFilm.subarray(bank * 2 * d, (bank + 1) * 2 * d), cjkHFilmOff);
    for (let i = 0; i < Math.min(s1.baseBlocks.length, cs1.nBase); i++) {
      foldFilmIntoLn(p32, s1.baseBlocks[i].ln, cs1.baseFilm, (bank * cs1.nBase + i) * 2 * d);
    }
    foldFilmIntoLn(p32, s1.outLn, cs1.outFilm, bank * 2 * d);
    if (s1.ext) {
      for (let i = 0; i < Math.min(s1.ext.symBlocks.length, cs1.nSym); i++) {
        foldFilmIntoLn(p32, s1.ext.symBlocks[i].ln, cs1.symFilm, (bank * cs1.nSym + i) * 2 * d);
      }
      foldFilmIntoLn(p32, s1.ext.symOutLn, cs1.symOutFilm, bank * 2 * d);
    }
    p32.set(cs1.melBias.subarray(bank * N_MELS, (bank + 1) * N_MELS), cjkMelBiasOff);
  }
  if (chcl.rfm && parsed.rfm) {
    const rfm = parsed.rfm;
    const cr = chcl.rfm;
    const dim = rfm.dim;
    for (let i = 0; i < Math.min(rfm.condBlocks.length, cr.nCond); i++) {
      foldFilmIntoLn(p32, rfm.condBlocks[i].ln, cr.condFilm, (bank * cr.nCond + i) * 2 * dim);
    }
    foldFilmIntoLn(p32, rfm.condOutLn, cr.condOutFilm, bank * 2 * dim);
    for (let i = 0; i < Math.min(rfm.velBlocks.length, cr.nVel); i++) {
      foldFilmIntoLn(p32, rfm.velBlocks[i].ln, cr.velFilm, (bank * cr.nVel + i) * 2 * dim);
    }
    foldFilmIntoLn(p32, rfm.velOutLn, cr.velOutFilm, bank * 2 * dim);
  }
  if (chcl.s2 && parsed.s2) {
    const s2 = parsed.s2;
    const cs2 = chcl.s2;
    const d = s2.d;
    foldFilmIntoLn(p32, s2.normIn, cs2.normInFilm, bank * 2 * d);
    for (let i = 0; i < Math.min(s2.blocks.length, cs2.nBlk); i++) {
      foldFilmIntoLn(p32, s2.blocks[i].ln, cs2.blkFilm, (bank * cs2.nBlk + i) * 2 * d);
    }
    foldFilmIntoLn(p32, s2.normOut, cs2.normOutFilm, bank * 2 * d);
  }
  return p32;
}
