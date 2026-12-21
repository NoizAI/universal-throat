/**
 * Binary parser for `CHCV0008` neural acoustic cavity weights tailored for WebGPU.
 *
 * Matches `Chcv8Weights::parse_after_v4` in `crates/chimera/src/voice/cavity_v8.rs` exactly:
 * - Skips `WarmS1MaxW` (kept on WASM where it costs only ~0.6% of total FLOPs).
 * - Packs every `DenseW` and `Conv1dW` matrix of `RfmV3MaxW` and `SymVocosW` as `u32` pairs of
 *   IEEE-754 binary16 floats (`w16`, unpacked on-GPU via standard WGSL `unpack2x16float`).
 *   For `F16` blobs (100% of shipped `prosody-en.chcf.gz`), matrix bytes copy straight into `w16`
 *   with zero precision loss and 2x lower VRAM & DRAM bandwidth.
 * - Packs small float tensors (biases, LayerNorm, transposed `[k, ch]` DwConv1d, Conv2d, gamma,
 *   `null_cond`, and precomputed Heun `tmod` tables) into one flat `Float32Array` (`p32`).
 */

const N_MELS = 100;
const N_BINS_24 = 513;
const KAISER_TAPS = 49;

const FLAG_HAS_RFM = 1 << 0;
const FLAG_HAS_NSF_S2 = 1 << 1;
const FLAG_SKIP_NC_S1 = 1 << 3;
const FLAG_HAS_EMO_FILM = 1 << 4;

export interface DenseDesc {
  rows: number;
  cols: number;
  k2: number; // ceil(cols / 2) u32s per row
  wOff: number; // u32 offset in w16
  bOff: number; // f32 offset in p32
}

export interface Conv1dDesc {
  inCh: number;
  outCh: number;
  k: number;
  padL: number;
  padR: number;
  mat: DenseDesc;
}

export interface DwConv1dDesc {
  ch: number;
  k: number;
  dil: number;
  padL: number;
  padR: number;
  wOff: number; // f32 offset in p32, layout [k, ch]
  bOff: number; // f32 offset in p32, layout [ch]
}

export interface Conv2dDesc {
  inCh: number;
  outCh: number;
  kh: number;
  kw: number;
  wOff: number; // f32 offset in p32, layout [outCh, inCh, kh, kw]
  bOff: number; // f32 offset in p32, layout [outCh]
}

export interface LayerNormDesc {
  dim: number;
  wOff: number;
  bOff: number;
}

export interface GruLayerDesc {
  inDim: number;
  hidDim: number;
  wIh: DenseDesc;
  wHh: DenseDesc;
}

export interface BiGru2Desc {
  dim: number;
  l0F: GruLayerDesc;
  l0B: GruLayerDesc;
  l1F: GruLayerDesc;
  l1B: GruLayerDesc;
}

export interface ConvNeXtBlkDesc {
  dim: number;
  hidden: number;
  dw: DwConv1dDesc;
  ln: LayerNormDesc;
  pw1: DenseDesc;
  pw2: DenseDesc;
  gammaOff: number; // f32 offset in p32
}

export interface RfmGpuDesc {
  nLo: number;
  nHi: number;
  dim: number;
  hidden: number;
  condCin: number;
  velCin: number;
  condIn: Conv1dDesc;
  condLn: LayerNormDesc;
  condBiGru: BiGru2Desc;
  condBlocks: ConvNeXtBlkDesc[];
  condOutLn: LayerNormDesc;
  nullCondOff: number; // f32 offset in p32 [dim]
  stem2dC0: Conv2dDesc;
  stem2dC1: Conv2dDesc;
  stem2dC2: Conv2dDesc;
  velIn: Conv1dDesc;
  velInLn: LayerNormDesc;
  velBiGru: BiGru2Desc;
  velBlocks: ConvNeXtBlkDesc[];
  velOutLn: LayerNormDesc;
  velOut: DenseDesc;
  /** Precomputed `vel_t_inp(silu(time_emb(tv)))` offsets in `p32`, indexed by eval slot `0..2*nSteps-1`. */
  tmodVelInOffs: number[];
  /** Precomputed `vel_blocks[b].t_proj(silu(time_emb(tv)))` offsets in `p32`, `[slot][blk]`. */
  tmodBlkOffs: number[][];
  /** Precomputed 8-step Heun `tmod` tables for `CHCL0003` CJK LoRA (`rfmSteps = 8`). */
  tmod8VelInOffs: number[];
  tmod8BlkOffs: number[][];
}

export interface SymVocosGpuDesc {
  d: number;
  h: number;
  embed: Conv1dDesc;
  normIn: LayerNormDesc;
  blocks: ConvNeXtBlkDesc[];
  normOut: LayerNormDesc;
  head: DenseDesc;
}

export interface NcS1ExtGpuDesc {
  hSym: number;
  bwdLn: LayerNormDesc;
  bwdGru0: GruLayerDesc;
  bwdGru1: GruLayerDesc;
  bwdGammaOff: number; // f32 offset in p32 [d]
  symBlocks: ConvNeXtBlkDesc[];
  symOutLn: LayerNormDesc;
  symOutProj: DenseDesc;
}

export interface S1GpuDesc {
  d: number;
  h: number;
  nCond: number;
  uDim: number; // 300 + nCond
  inConv: Conv1dDesc; // uDim -> d, k=5, pad=0/0
  inLn: LayerNormDesc; // eps = 1e-5!
  fwdGru0: GruLayerDesc; // d -> d
  fwdGru1: GruLayerDesc; // d -> d
  baseBlocks: ConvNeXtBlkDesc[];
  outLn: LayerNormDesc; // eps = 1e-6
  outProj: DenseDesc; // d -> 100
  ext: NcS1ExtGpuDesc | null;
  mDctOff: number; // f32 offset in p32 [100 * 100]
  lEnvOff: number; // f32 offset in p32 [100 * 100]
  dtSharp: number;
}

export interface EmoFilmGpuDesc {
  nBanks: number;
  dS1: number;
  nS1Base: number;
  nS1Sym: number;
  /** Offset in `p32` reserved for one active phrase's scaled S1 FiLM `(k*gamma, k*beta)` + `k*melBias`. */
  dynBaseOff: number;
  dynOutOff: number;
  dynSymOff: number;
  dynSymOutOff: number;
  dynMelBiasOff: number;
  dynTotalFloats: number;
  /** Raw unscaled FP32 banks `[8][dynTotalFloats]` packed in exact `dyn*` layout for O(1) upload. */
  banks: Float32Array[];
}

export interface ParsedChcv8Gpu {
  flags: number;
  nLo: number;
  nHi: number;
  nStepsDefault: number;
  tempDefault: number;
  cfgDefault: number;
  dtSharp: number;
  s1: S1GpuDesc | null;
  rfm: RfmGpuDesc | null;
  s2: SymVocosGpuDesc;
  emoFilm: EmoFilmGpuDesc | null;
  /** Reserved offsets in `p32` for optional `CHCL0003` CJK `h_film [2*dS1]` and `mel_bias [100]`. */
  cjkHFilmOff: number;
  cjkMelBiasOff: number;
  /** Packed IEEE-754 f16 matrix weights (`2 x f16` per `u32`). */
  w16: Uint32Array;
  /** Flat f32 small tensors (biases, LNs, DwConv1d, Conv2d, gammas, null_cond, precomputed tmods, DCT/L_env). */
  p32: Float32Array;
}

// ---------- IEEE-754 binary16 conversion helpers (matching cavity_v8.rs) ----------

const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);

export function f16ToF32(bits: number): number {
  const sign = (bits & 0x8000) << 16;
  const exp = (bits >> 10) & 0x1f;
  const mant = bits & 0x03ff;
  if (exp === 0) {
    if (mant === 0) {
      _u32View[0] = sign >>> 0;
      return _f32View[0];
    }
    let m = mant;
    let e = -14;
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e -= 1;
    }
    m &= 0x03ff;
    _u32View[0] = (sign | ((e + 127) << 23) | (m << 13)) >>> 0;
    return _f32View[0];
  }
  if (exp === 31) {
    _u32View[0] = (sign | 0x7f800000 | (mant << 13)) >>> 0;
    return _f32View[0];
  }
  _u32View[0] = (sign | ((exp - 15 + 127) << 23) | (mant << 13)) >>> 0;
  return _f32View[0];
}

export function f32ToF16(val: number): number {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    if ((mant & 0x00001000) !== 0) mant += 0x00002000;
    return sign | (mant >>> 13);
  }
  if (exp >= 31) {
    if (exp === 143 && mant !== 0) return sign | 0x7e00 | (mant >>> 13);
    return sign | 0x7c00;
  }
  if ((mant & 0x00001000) !== 0) {
    mant += 0x00002000;
    if ((mant & 0x00800000) !== 0) {
      mant = 0;
      return sign | ((exp + 1) << 10);
    }
  }
  return sign | (exp << 10) | (mant >>> 13);
}

function siluF32(x: number): number {
  const xc = x < -60 ? -60 : x > 60 ? 60 : x;
  return x / (1.0 + Math.exp(-xc));
}

// ---------- Dynamic growable arenas for w16 and p32 ----------

class U32Arena {
  buf: Uint32Array;
  len = 0;
  constructor(initialCap: number) {
    this.buf = new Uint32Array(initialCap);
  }
  reserve(add: number): number {
    const off = this.len;
    const need = off + add;
    if (need > this.buf.length) {
      let cap = this.buf.length;
      while (cap < need) cap = Math.max(cap * 2, need);
      const next = new Uint32Array(cap);
      next.set(this.buf.subarray(0, off));
      this.buf = next;
    }
    this.len = need;
    return off;
  }
  finish(): Uint32Array {
    return this.buf.slice(0, this.len);
  }
}

class F32Arena {
  buf: Float32Array;
  len = 0;
  constructor(initialCap: number) {
    this.buf = new Float32Array(initialCap);
  }
  push(src: Float32Array): number {
    const off = this.reserve(src.length);
    this.buf.set(src, off);
    return off;
  }
  reserve(add: number): number {
    const off = this.len;
    const need = off + add;
    if (need > this.buf.length) {
      let cap = this.buf.length;
      while (cap < need) cap = Math.max(cap * 2, need);
      const next = new Float32Array(cap);
      next.set(this.buf.subarray(0, off));
      this.buf = next;
    }
    this.len = need;
    return off;
  }
  finish(): Float32Array {
    return this.buf.slice(0, this.len);
  }
}

// ---------- Binary Reader ----------

class BinReader {
  readonly u8: Uint8Array;
  readonly dv: DataView;
  pos: number;
  constructor(bytes: Uint8Array, start = 0) {
    this.u8 = bytes;
    this.dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.pos = start;
  }
  u8v(): number {
    if (this.pos + 1 > this.u8.length) throw new Error("CHCV0008 EOF (u8)");
    return this.u8[this.pos++];
  }
  u16(): number {
    if (this.pos + 2 > this.u8.length) throw new Error("CHCV0008 EOF (u16)");
    const v = this.dv.getUint16(this.pos, true);
    this.pos += 2;
    return v;
  }
  u32(): number {
    if (this.pos + 4 > this.u8.length) throw new Error("CHCV0008 EOF (u32)");
    const v = this.dv.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }
  f32(): number {
    if (this.pos + 4 > this.u8.length) throw new Error("CHCV0008 EOF (f32)");
    const v = this.dv.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }
  skip(n: number): void {
    if (this.pos + n > this.u8.length) throw new Error("CHCV0008 EOF (skip)");
    this.pos += n;
  }
  f32Vec(n: number): Float32Array {
    const bytes = n * 4;
    if (this.pos + bytes > this.u8.length) throw new Error("CHCV0008 EOF (f32Vec)");
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = this.dv.getFloat32(this.pos + i * 4, true);
    }
    this.pos += bytes;
    return out;
  }
  skipTensor(n: number): void {
    const dt = this.u8v();
    if (dt === 0) this.skip(n * 4);
    else if (dt === 1) this.skip(n * 2);
    else if (dt === 2) this.skip(4 + n);
    else throw new Error(`CHCV0008 unknown tensor dtype ${dt}`);
  }
  readTensorF32(n: number): Float32Array {
    const dt = this.u8v();
    if (dt === 0) return this.f32Vec(n);
    if (dt === 1) {
      if (this.pos + n * 2 > this.u8.length) throw new Error("CHCV0008 EOF (f16 tensor)");
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        out[i] = f16ToF32(this.dv.getUint16(this.pos + i * 2, true));
      }
      this.pos += n * 2;
      return out;
    }
    if (dt === 2) {
      const sc = this.f32();
      if (this.pos + n > this.u8.length) throw new Error("CHCV0008 EOF (q8 tensor)");
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const b = this.dv.getInt8(this.pos + i);
        out[i] = b * sc;
      }
      this.pos += n;
      return out;
    }
    throw new Error(`CHCV0008 unknown tensor dtype ${dt}`);
  }
  skipDense(expRows: number, expCols: number): void {
    const dt = this.u8v();
    const rows = this.u32();
    const cols = this.u32();
    if (rows !== expRows || cols !== expCols) {
      throw new Error(`CHCV0008 mat shape mismatch: got (${rows},${cols}), want (${expRows},${expCols})`);
    }
    const n = rows * cols;
    if (dt === 0) this.skip(n * 4);
    else if (dt === 1) this.skip(n * 2);
    else if (dt === 2) this.skip(rows * 4 + n);
    else throw new Error(`CHCV0008 unknown mat dtype ${dt}`);
    this.skip(rows * 4); // bias
  }
  readDenseCpuF32(expRows: number, expCols: number): { rows: number; cols: number; w: Float32Array; b: Float32Array } {
    const dt = this.u8v();
    const rows = this.u32();
    const cols = this.u32();
    if (rows !== expRows || cols !== expCols) {
      throw new Error(`CHCV0008 mat shape mismatch: got (${rows},${cols}), want (${expRows},${expCols})`);
    }
    const n = rows * cols;
    const w = new Float32Array(n);
    if (dt === 0) {
      for (let i = 0; i < n; i++) w[i] = this.dv.getFloat32(this.pos + i * 4, true);
      this.pos += n * 4;
    } else if (dt === 1) {
      for (let i = 0; i < n; i++) w[i] = f16ToF32(this.dv.getUint16(this.pos + i * 2, true));
      this.pos += n * 2;
    } else if (dt === 2) {
      const scales = this.f32Vec(rows);
      for (let r = 0; r < rows; r++) {
        const sc = scales[r];
        const base = r * cols;
        for (let c = 0; c < cols; c++) {
          w[base + c] = this.dv.getInt8(this.pos + base + c) * sc;
        }
      }
      this.pos += n;
    } else {
      throw new Error(`CHCV0008 unknown mat dtype ${dt}`);
    }
    const b = this.f32Vec(rows);
    return { rows, cols, w, b };
  }
  readDenseGpu(expRows: number, expCols: number, w16: U32Arena, p32: F32Arena): DenseDesc {
    const dt = this.u8v();
    const rows = this.u32();
    const cols = this.u32();
    if (rows !== expRows || cols !== expCols) {
      throw new Error(`CHCV0008 mat shape mismatch: got (${rows},${cols}), want (${expRows},${expCols})`);
    }
    const k2 = (cols + 1) >> 1;
    const wOff = w16.reserve(rows * k2);
    const dst = w16.buf;
    if (dt === 1) {
      const byteLen = rows * cols * 2;
      if (this.pos + byteLen > this.u8.length) throw new Error("CHCV0008 EOF (f16 mat)");
      if ((cols & 1) === 0) {
        // Fast path: even cols (100% of RFM & Vocos layers) -> direct 32-bit LE copy!
        const totalU32 = rows * k2;
        if (((this.u8.byteOffset + this.pos) & 3) === 0) {
          dst.set(new Uint32Array(this.u8.buffer, this.u8.byteOffset + this.pos, totalU32), wOff);
        } else {
          const dv = this.dv;
          let p = this.pos;
          for (let i = 0; i < totalU32; i++, p += 4) {
            dst[wOff + i] = dv.getUint32(p, true);
          }
        }
      } else {
        const dv = this.dv;
        let p = this.pos;
        for (let r = 0; r < rows; r++) {
          const rowOut = wOff + r * k2;
          let c = 0;
          for (; c + 1 < cols; c += 2, p += 4) {
            dst[rowOut + (c >> 1)] = dv.getUint32(p, true);
          }
          dst[rowOut + (c >> 1)] = dv.getUint16(p, true);
          p += 2;
        }
      }
      this.pos += byteLen;
    } else if (dt === 0) {
      const byteLen = rows * cols * 4;
      if (this.pos + byteLen > this.u8.length) throw new Error("CHCV0008 EOF (f32 mat)");
      const dv = this.dv;
      let p = this.pos;
      for (let r = 0; r < rows; r++) {
        const rowOut = wOff + r * k2;
        for (let c = 0; c < cols; c += 2) {
          const h0 = f32ToF16(dv.getFloat32(p, true));
          p += 4;
          let h1 = 0;
          if (c + 1 < cols) {
            h1 = f32ToF16(dv.getFloat32(p, true));
            p += 4;
          }
          dst[rowOut + (c >> 1)] = (h0 | (h1 << 16)) >>> 0;
        }
      }
      this.pos += byteLen;
    } else if (dt === 2) {
      const scales = this.f32Vec(rows);
      const n = rows * cols;
      if (this.pos + n > this.u8.length) throw new Error("CHCV0008 EOF (q8 mat)");
      const dv = this.dv;
      let p = this.pos;
      for (let r = 0; r < rows; r++) {
        const sc = scales[r];
        const rowOut = wOff + r * k2;
        for (let c = 0; c < cols; c += 2) {
          const h0 = f32ToF16(dv.getInt8(p++) * sc);
          let h1 = 0;
          if (c + 1 < cols) h1 = f32ToF16(dv.getInt8(p++) * sc);
          dst[rowOut + (c >> 1)] = (h0 | (h1 << 16)) >>> 0;
        }
      }
      this.pos += n;
    } else {
      throw new Error(`CHCV0008 unknown mat dtype ${dt}`);
    }
    const b = this.f32Vec(rows);
    const bOff = p32.push(b);
    return { rows, cols, k2, wOff, bOff };
  }
}

function cpuDenseApply(
  m: { rows: number; cols: number; w: Float32Array; b: Float32Array },
  x: Float32Array,
): Float32Array {
  const out = new Float32Array(m.rows);
  const cols = m.cols;
  for (let r = 0; r < m.rows; r++) {
    let acc = m.b[r];
    const base = r * cols;
    for (let c = 0; c < cols; c++) acc += m.w[base + c] * x[c];
    out[r] = acc;
  }
  return out;
}

function findMagicV8(bytes: Uint8Array): number {
  // Check exact start first (`CHCV0008`), else scan for embedded blob inside `CHCF`.
  const m = [0x43, 0x48, 0x43, 0x56, 0x30, 0x30, 0x30, 0x38];
  const end = bytes.length - 8;
  for (let i = 0; i <= end; i++) {
    if (
      bytes[i] === m[0] &&
      bytes[i + 1] === m[1] &&
      bytes[i + 2] === m[2] &&
      bytes[i + 3] === m[3] &&
      bytes[i + 4] === m[4] &&
      bytes[i + 5] === m[5] &&
      bytes[i + 6] === m[6] &&
      bytes[i + 7] === m[7]
    ) {
      return i;
    }
  }
  return -1;
}

function skipLn(r: BinReader, dim: number): void {
  r.skipTensor(dim);
  r.skipTensor(dim);
}

function skipGru(r: BinReader, inDim: number, hidDim: number): void {
  r.skipDense(3 * hidDim, inDim);
  r.skipDense(3 * hidDim, hidDim);
}

function skipConvNeXt(r: BinReader, dim: number, hidden: number, k: number, condTime: boolean): void {
  r.skipTensor(dim * k);
  r.skip(dim * 4); // dw bias
  skipLn(r, dim);
  if (condTime) r.skipDense(2 * dim, 128);
  r.skipDense(hidden, dim);
  r.skipDense(dim, hidden);
  r.skipTensor(dim); // gamma
}

function makeDctBasis(n: number): Float32Array {
  const d = new Float32Array(n * n);
  const s0 = Math.sqrt(1.0 / n);
  const s1 = Math.sqrt(2.0 / n);
  for (let k = 0; k < n; k++) {
    const sc = k === 0 ? s0 : s1;
    for (let j = 0; j < n; j++) {
      d[k * n + j] = sc * Math.cos((Math.PI * k * (j + 0.5)) / n);
    }
  }
  return d;
}

function makeEnvFilterMat(kFlat: number, kZero: number, n: number): Float32Array {
  const d = makeDctBasis(n);
  const g = new Float32Array(n);
  for (let k = 0; k < Math.min(kFlat, n); k++) g[k] = 1.0;
  if (kZero > kFlat) {
    const span = kZero - kFlat;
    for (let k = kFlat; k < Math.min(kZero, n); k++) {
      g[k] = 0.5 * (1.0 + Math.cos((Math.PI * (k - kFlat + 0.5)) / span));
    }
  }
  const out = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let acc = 0.0;
      for (let k = 0; k < n; k++) acc += d[k * n + i] * g[k] * d[k * n + j];
      out[i * n + j] = acc;
    }
  }
  return out;
}

function makeRustDctMat(bf: number, bh: number, n: number): Float32Array {
  const d = makeDctBasis(n);
  const g = new Float32Array(n);
  g.fill(1.0);
  for (let k = 14; k < Math.min(28, n); k++) g[k] = bf;
  for (let k = 28; k < n; k++) g[k] = bh;
  const out = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let acc = 0.0;
      for (let k = 0; k < n; k++) acc += d[k * n + i] * g[k] * d[k * n + j];
      out[i * n + j] = acc;
    }
  }
  return out;
}

function parseOrSkipWarmS1(
  r: BinReader,
  skipNcS1: boolean,
  dctBf: number,
  dctBh: number,
  dtSharp: number,
  envC0: number,
  envC1: number,
  w16: U32Arena,
  p32: F32Arena,
): S1GpuDesc | null {
  const d = r.u16();
  const h = r.u16();
  const nBBase = r.u16();
  const nBSym = r.u16();
  const nCond = r.u16();
  const hSym = r.u16();
  const dilsB: number[] = [];
  for (let i = 0; i < nBBase; i++) dilsB.push(r.u16());
  const ftapsB: number[] = [];
  for (let i = 0; i < nBBase; i++) ftapsB.push(r.u16());
  const dilsS: number[] = [];
  for (let i = 0; i < nBSym; i++) dilsS.push(r.u16());
  r.skipTensor(12 * 5);
  r.skip(12 * 4);
  r.skipTensor(2 * 12 * 5);
  r.skip(2 * 4);

  const uDim = 300 + nCond;
  if (d > 256) {
    // >256 GRU dim exceeds single-workgroup GRU kernel: keep S1 on WASM CPU cleanly.
    r.skipDense(d, 5 * uDim);
    skipLn(r, d);
    skipGru(r, d, d);
    skipGru(r, d, d);
    for (let i = 0; i < nBBase; i++) skipConvNeXt(r, d, h, 7, false);
    skipLn(r, d);
    r.skipDense(N_MELS, d);
    if (!skipNcS1) {
      skipLn(r, d);
      skipGru(r, d, d);
      skipGru(r, d, d);
      r.skipTensor(d);
      for (let i = 0; i < nBSym; i++) skipConvNeXt(r, d, hSym, 7, false);
      skipLn(r, d);
      r.skipDense(N_MELS, d);
    }
    return null;
  }

  const inConv = parseConv1d(r, uDim, d, 5, 0, 0, w16, p32);
  const inLn = parseLn(r, d, p32);
  const fwdGru0 = parseGru(r, d, d, w16, p32);
  const fwdGru1 = parseGru(r, d, d, w16, p32);
  const baseBlocks: ConvNeXtBlkDesc[] = [];
  for (let i = 0; i < nBBase; i++) {
    const dil = dilsB[i];
    const ft = ftapsB[i];
    const past = 6 - ft;
    baseBlocks.push(parseConvNeXt(r, d, h, 7, dil, past * dil, ft * dil, false, w16, p32).blk);
  }
  const outLn = parseLn(r, d, p32);
  const outProj = r.readDenseGpu(N_MELS, d, w16, p32);

  let ext: NcS1ExtGpuDesc | null = null;
  if (!skipNcS1) {
    const bwdLn = parseLn(r, d, p32);
    const bwdGru0 = parseGru(r, d, d, w16, p32);
    const bwdGru1 = parseGru(r, d, d, w16, p32);
    const bwdGammaOff = p32.push(r.readTensorF32(d));
    const symBlocks: ConvNeXtBlkDesc[] = [];
    for (let i = 0; i < nBSym; i++) {
      const dil = dilsS[i];
      const pad = 3 * dil;
      symBlocks.push(parseConvNeXt(r, d, hSym, 7, dil, pad, pad, false, w16, p32).blk);
    }
    const symOutLn = parseLn(r, d, p32);
    const symOutProj = r.readDenseGpu(N_MELS, d, w16, p32);
    ext = { hSym, bwdLn, bwdGru0, bwdGru1, bwdGammaOff, symBlocks, symOutLn, symOutProj };
  }

  const mDctOff = p32.push(makeRustDctMat(dctBf, dctBh, N_MELS));
  const lEnvOff = p32.push(makeEnvFilterMat(envC0, envC1, N_MELS));
  return { d, h, nCond, uDim, inConv, inLn, fwdGru0, fwdGru1, baseBlocks, outLn, outProj, ext, mDctOff, lEnvOff, dtSharp };
}

function parseLn(r: BinReader, dim: number, p32: F32Arena): LayerNormDesc {
  const w = r.readTensorF32(dim);
  const b = r.readTensorF32(dim);
  return { dim, wOff: p32.push(w), bOff: p32.push(b) };
}

function parseConv1d(
  r: BinReader,
  inCh: number,
  outCh: number,
  k: number,
  padL: number,
  padR: number,
  w16: U32Arena,
  p32: F32Arena,
): Conv1dDesc {
  const mat = r.readDenseGpu(outCh, k * inCh, w16, p32);
  return { inCh, outCh, k, padL, padR, mat };
}

function parseDwConv1d(
  r: BinReader,
  ch: number,
  k: number,
  dil: number,
  padL: number,
  padR: number,
  p32: F32Arena,
): DwConv1dDesc {
  const raw = r.readTensorF32(ch * k); // [ch, k]
  // Transpose to [k, ch] for coalesced GPU loads across channels.
  const tr = new Float32Array(ch * k);
  for (let c = 0; c < ch; c++) {
    for (let ki = 0; ki < k; ki++) {
      tr[ki * ch + c] = raw[c * k + ki];
    }
  }
  const b = r.f32Vec(ch);
  return { ch, k, dil, padL, padR, wOff: p32.push(tr), bOff: p32.push(b) };
}

function parseConv2d(
  r: BinReader,
  inCh: number,
  outCh: number,
  kh: number,
  kw: number,
  p32: F32Arena,
): Conv2dDesc {
  const w = r.readTensorF32(outCh * inCh * kh * kw);
  const b = r.f32Vec(outCh);
  return { inCh, outCh, kh, kw, wOff: p32.push(w), bOff: p32.push(b) };
}

function parseGru(r: BinReader, inDim: number, hidDim: number, w16: U32Arena, p32: F32Arena): GruLayerDesc {
  const wIh = r.readDenseGpu(3 * hidDim, inDim, w16, p32);
  const wHh = r.readDenseGpu(3 * hidDim, hidDim, w16, p32);
  return { inDim, hidDim, wIh, wHh };
}

function parseBiGru2(r: BinReader, dim: number, w16: U32Arena, p32: F32Arena): BiGru2Desc {
  const h = dim >> 1;
  const l0F = parseGru(r, dim, h, w16, p32);
  const l0B = parseGru(r, dim, h, w16, p32);
  const l1F = parseGru(r, dim, h, w16, p32);
  const l1B = parseGru(r, dim, h, w16, p32);
  return { dim, l0F, l0B, l1F, l1B };
}

function parseConvNeXt(
  r: BinReader,
  dim: number,
  hidden: number,
  k: number,
  dil: number,
  padL: number,
  padR: number,
  condTime: boolean,
  w16: U32Arena,
  p32: F32Arena,
): { blk: ConvNeXtBlkDesc; tProj: { rows: number; cols: number; w: Float32Array; b: Float32Array } | null } {
  const dw = parseDwConv1d(r, dim, k, dil, padL, padR, p32);
  const ln = parseLn(r, dim, p32);
  const tProj = condTime ? r.readDenseCpuF32(2 * dim, 128) : null;
  const pw1 = r.readDenseGpu(hidden, dim, w16, p32);
  const pw2 = r.readDenseGpu(dim, hidden, w16, p32);
  const gammaOff = p32.push(r.readTensorF32(dim));
  return { blk: { dim, hidden, dw, ln, pw1, pw2, gammaOff }, tProj };
}

/**
 * Parse a `CHCV0008` binary payload for WebGPU execution.
 * Returns `null` if the payload is not `CHCV0008` or enables NSF (`flags & 2`, handled by WASM).
 */
export function parseChcv8ForWebGpu(bytes: Uint8Array): ParsedChcv8Gpu | null {
  const magicOff = findMagicV8(bytes);
  if (magicOff < 0) return null;
  const r = new BinReader(bytes, magicOff + 8);
  const v4Len = r.u32();
  r.skip(v4Len);

  const flags = r.u16();
  if ((flags & FLAG_HAS_NSF_S2) !== 0) return null;

  const nLo = r.u16();
  const nHi = r.u16();
  const nStepsDefault = r.u16();
  const tempDefault = r.f32();
  const cfgDefault = r.f32();
  const dctBf = r.f32();
  const dctBh = r.f32();
  const dtSharp = r.f32();
  const envC0 = r.u16();
  const envC1 = r.u16();
  if (nLo + nHi !== N_MELS || nLo < 4) {
    throw new Error(`CHCV0008 invalid band split (${nLo}, ${nHi})`);
  }
  const kt = r.u16();
  if (kt !== KAISER_TAPS) throw new Error(`CHCV0008 expected kaiser taps=${KAISER_TAPS}, got ${kt}`);
  r.skip(kt * 4);
  const nm = r.u16();
  const nb = r.u16();
  if (nm !== N_MELS || nb !== N_BINS_24) throw new Error(`CHCV0008 bad mel_fb (${nm},${nb})`);
  r.skip(nm * nb * 4);
  r.skip(nLo * 4 * 2); // mel_hz_lo, df_hz_lo

  // Pre-size arenas close to production size (~17.2M u32, ~524K f32) to minimize reallocs.
  const w16 = new U32Arena(Math.min(20_000_000, Math.max(65536, bytes.length >> 2)));
  const p32 = new F32Arena(524_288);

  const s1 = parseOrSkipWarmS1(r, (flags & FLAG_SKIP_NC_S1) !== 0, dctBf, dctBh, dtSharp, envC0, envC1, w16, p32);

  let rfm: RfmGpuDesc | null = null;
  if ((flags & FLAG_HAS_RFM) !== 0) {
    const dim = r.u16();
    const hidden = r.u16();
    const nCb = r.u16();
    const nVb = r.u16();
    if ((dim >> 1) > 256 || dim > 512) {
      throw new Error(`CHCV0008 RFM dim=${dim} exceeds WebGPU kernel limits`);
    }
    const cDils: number[] = [];
    for (let i = 0; i < nCb; i++) cDils.push(r.u16());
    const vDils: number[] = [];
    for (let i = 0; i < nVb; i++) vDils.push(r.u16());

    const condCin = N_MELS + nHi + 4 + 3 * nLo;
    const condIn = parseConv1d(r, condCin, dim, 5, 2, 2, w16, p32);
    const condLn = parseLn(r, dim, p32);
    const condBiGru = parseBiGru2(r, dim, w16, p32);
    const condBlocks: ConvNeXtBlkDesc[] = [];
    for (const dil of cDils) {
      condBlocks.push(parseConvNeXt(r, dim, hidden, 7, dil, 3 * dil, 3 * dil, false, w16, p32).blk);
    }
    const condOutLn = parseLn(r, dim, p32);
    const nullCondOff = p32.push(r.readTensorF32(dim));

    const tFc1 = r.readDenseCpuF32(256, 128);
    const tFc2 = r.readDenseCpuF32(128, 256);

    const stem2dC0 = parseConv2d(r, 3, 32, 5, 5, p32);
    const stem2dC1 = parseConv2d(r, 32, 32, 5, 5, p32);
    const stem2dC2 = parseConv2d(r, 32, 4, 3, 3, p32);

    const velCin = 5 * nLo + dim;
    const velIn = parseConv1d(r, velCin, dim, 3, 1, 1, w16, p32);
    const velInLn = parseLn(r, dim, p32);
    const velTInp = r.readDenseCpuF32(2 * dim, 128);
    const velBiGru = parseBiGru2(r, dim, w16, p32);
    const velBlocks: ConvNeXtBlkDesc[] = [];
    const blkTProjs: Array<{ rows: number; cols: number; w: Float32Array; b: Float32Array }> = [];
    for (const dil of vDils) {
      const parsed = parseConvNeXt(r, dim, hidden, 7, dil, 3 * dil, 3 * dil, true, w16, p32);
      velBlocks.push(parsed.blk);
      blkTProjs.push(parsed.tProj!);
    }
    const velOutLn = parseLn(r, dim, p32);
    const velOut = r.readDenseGpu(nLo, dim, w16, p32);

    // Precompute exact time-conditioning adaLN vectors for every Heun eval (t0, t1).
    const log10k = Math.log(10_000.0);
    const buildTmodTable = (steps: number) => {
      const nSt = Math.max(1, steps);
      const dt = 1.0 / nSt;
      const vOffs: number[] = [];
      const bTable: number[][] = [];
      const evalTs: number[] = [];
      for (let s = 0; s < nSt; s++) {
        evalTs.push(s * dt);
        if (nSt >= 2) evalTs.push(Math.min((s + 1) * dt, 1.0));
      }
      for (const tv of evalTs) {
        const sinCos = new Float32Array(128);
        for (let i = 0; i < 64; i++) {
          const freq = Math.exp((-log10k * i) / 64.0);
          const ang = tv * freq;
          sinCos[i] = Math.sin(ang);
          sinCos[64 + i] = Math.cos(ang);
        }
        const h1 = cpuDenseApply(tFc1, sinCos);
        for (let i = 0; i < 256; i++) h1[i] = siluF32(h1[i]);
        const te = cpuDenseApply(tFc2, h1);
        const siluTe = new Float32Array(128);
        for (let i = 0; i < 128; i++) siluTe[i] = siluF32(te[i]);
        vOffs.push(p32.push(cpuDenseApply(velTInp, siluTe)));
        const bOffs: number[] = [];
        for (let b = 0; b < blkTProjs.length; b++) {
          bOffs.push(p32.push(cpuDenseApply(blkTProjs[b], siluTe)));
        }
        bTable.push(bOffs);
      }
      return { vOffs, bTable };
    };
    const tmodDef = buildTmodTable(nStepsDefault);
    const tmod8 = nStepsDefault === 8 ? tmodDef : buildTmodTable(8);
    const tmodVelInOffs = tmodDef.vOffs;
    const tmodBlkOffs = tmodDef.bTable;
    const tmod8VelInOffs = tmod8.vOffs;
    const tmod8BlkOffs = tmod8.bTable;

    rfm = {
      nLo,
      nHi,
      dim,
      hidden,
      condCin,
      velCin,
      condIn,
      condLn,
      condBiGru,
      condBlocks,
      condOutLn,
      nullCondOff,
      stem2dC0,
      stem2dC1,
      stem2dC2,
      velIn,
      velInLn,
      velBiGru,
      velBlocks,
      velOutLn,
      velOut,
      tmodVelInOffs,
      tmodBlkOffs,
      tmod8VelInOffs,
      tmod8BlkOffs,
    };
  }

  const s2D = r.u16();
  const s2H = r.u16();
  const s2Nb = r.u16();
  if (s2D > 512) throw new Error(`CHCV0008 SymVocos d=${s2D} exceeds WebGPU kernel limits`);
  const embed = parseConv1d(r, N_MELS, s2D, 7, 3, 3, w16, p32);
  const normIn = parseLn(r, s2D, p32);
  const blocks: ConvNeXtBlkDesc[] = [];
  for (let i = 0; i < s2Nb; i++) {
    blocks.push(parseConvNeXt(r, s2D, s2H, 7, 1, 3, 3, false, w16, p32).blk);
  }
  const normOut = parseLn(r, s2D, p32);
  const head = r.readDenseGpu(N_BINS_24 * 2, s2D, w16, p32);

  // Optional trailing EMOF0001 Zero-Init Emotion FiLM block (~138 KB FP16)
  let emoFilm: EmoFilmGpuDesc | null = null;
  const hasEmofMagic =
    r.pos + 8 <= r.u8.length &&
    r.u8[r.pos] === 0x45 &&
    r.u8[r.pos + 1] === 0x4d &&
    r.u8[r.pos + 2] === 0x4f &&
    r.u8[r.pos + 3] === 0x46 &&
    r.u8[r.pos + 4] === 0x30 &&
    r.u8[r.pos + 5] === 0x30 &&
    r.u8[r.pos + 6] === 0x30 &&
    r.u8[r.pos + 7] === 0x31;
  if ((flags & FLAG_HAS_EMO_FILM) !== 0 || hasEmofMagic) {
    if (!hasEmofMagic) throw new Error("CHCV0008 missing EMOF0001 magic");
    r.skip(8);
    const nBanks = r.u16();
    const dS1 = r.u16();
    const nS1Base = r.u16();
    const nS1Sym = r.u16();
    const dRfm = r.u16();
    const nRfmC = r.u16();
    const nRfmV = r.u16();
    const readF16Arr = (n: number): Float32Array => {
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        out[i] = f16ToF32(r.dv.getUint16(r.pos + i * 2, true));
      }
      r.pos += n * 2;
      return out;
    };
    const s1Base = readF16Arr(nBanks * nS1Base * 2 * dS1);
    const s1Sym = readF16Arr(nBanks * nS1Sym * 2 * dS1);
    const s1Out = readF16Arr(nBanks * 2 * dS1);
    const s1SymOut = readF16Arr(nBanks * 2 * dS1);
    const s1MelBias = readF16Arr(nBanks * N_MELS);
    // Skip RFM FiLM arrays (S1-only EMOF0001 keeps them zero/empty).
    r.skip((nBanks * (nRfmC + nRfmV + 2) * 2 * dRfm) * 2);

    const stride = 2 * dS1;
    const baseFloats = nS1Base * stride;
    const symFloats = nS1Sym * stride;
    const dynTotalFloats = baseFloats + stride + symFloats + stride + N_MELS;
    const dynBaseOff = p32.reserve(dynTotalFloats);
    const dynOutOff = dynBaseOff + baseFloats;
    const dynSymOff = dynOutOff + stride;
    const dynSymOutOff = dynSymOff + symFloats;
    const dynMelBiasOff = dynSymOutOff + stride;

    const banks: Float32Array[] = [];
    for (let b = 0; b < nBanks; b++) {
      const packed = new Float32Array(dynTotalFloats);
      let off = 0;
      packed.set(s1Base.subarray(b * baseFloats, (b + 1) * baseFloats), off);
      off += baseFloats;
      packed.set(s1Out.subarray(b * stride, (b + 1) * stride), off);
      off += stride;
      packed.set(s1Sym.subarray(b * symFloats, (b + 1) * symFloats), off);
      off += symFloats;
      packed.set(s1SymOut.subarray(b * stride, (b + 1) * stride), off);
      off += stride;
      packed.set(s1MelBias.subarray(b * N_MELS, (b + 1) * N_MELS), off);
      banks.push(packed);
    }
    emoFilm = {
      nBanks,
      dS1,
      nS1Base,
      nS1Sym,
      dynBaseOff,
      dynOutOff,
      dynSymOff,
      dynSymOutOff,
      dynMelBiasOff,
      dynTotalFloats,
      banks,
    };
  }

  const cjkHFilmOff = p32.push(new Float32Array(2 * (s1?.d ?? 256)));
  const cjkMelBiasOff = p32.push(new Float32Array(N_MELS));

  return {
    flags,
    nLo,
    nHi,
    nStepsDefault,
    tempDefault,
    cfgDefault,
    dtSharp,
    s1,
    rfm,
    s2: { d: s2D, h: s2H, embed, normIn, blocks, normOut, head },
    emoFilm,
    cjkHFilmOff,
    cjkMelBiasOff,
    w16: w16.finish(),
    p32: p32.finish(),
  };
}
