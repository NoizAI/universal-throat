/**
 * Pure TypeScript CPU fallback & numerical-parity reference engine for `CHVC0001`.
 *
 * Uses the EXACT same `ParsedChvcGpu` (`w16`/`p32`) weights and DSP as `VoiceCloneWebGpuEngine`,
 * guaranteeing:
 *   1. Browsers without WebGPU can still enroll & synthesize cloned voices 100% locally (zero server).
 *   2. Headless Bun unit tests can verify bit-close PyTorch <-> TS parity for every layer.
 */

import {
  MAX_REF_TOTAL,
  N_FFT24,
  SR16,
  SR24,
  SR48,
  activeRmsNormalize,
  applyDiffeoFormantWarp24k,
  applyHNAspiration24k,
  applyMonotonicFormantWarp24k,
  applyRefiner2DOut,
  buildEncFeat192,
  buildFeat159FromS24,
  buildPolisherFeat24k,
  buildRefiner2DFeat,
  capSub260Ratio,
  computeLtas64_16k,
  computeMinPhase24k,
  computeSmoothCepstralEnv24k,
  ecapa2Preprocess16k,
  estimateF0Autocorr24k,
  estimateMedianF0Hz,
  extractBrowserSpec64_50hz,
  istft24k,
  resample24To48,
  resample48To24,
  resampleAudio,
  smoothTime3,
  stft24k,
} from "./voiceCloneDsp.ts";
import type { BrowserSpeakerPack, EnrollPcmClip } from "./voiceCloneEngine.ts";
import { type ParsedChvcGpu, getP32Slice, parseChvcForWebGpu } from "./voiceCloneParser.ts";

function f16ToF32(h: number): number {
  const s = (h >>> 15) & 1;
  const e = (h >>> 10) & 31;
  const f = h & 1023;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

// Fast 65536-entry LUT for IEEE-754 half -> float32
const F16_LUT = new Float32Array(65536);
for (let i = 0; i < 65536; i++) F16_LUT[i] = f16ToF32(i);

function sigmoid(x: number): number {
  return 1.0 / (1.0 + Math.exp(x < -60 ? 60 : x > 60 ? -60 : -x));
}
function silu(x: number): number {
  return x * sigmoid(x);
}
function l2Norm(v: Float32Array): Float32Array {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const inv = 1.0 / Math.max(Math.sqrt(s), 1e-12);
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] * inv;
  return out;
}

export class VoiceCloneCpuEngine {
  readonly parsed: ParsedChvcGpu;
  private readonly wCache = new Map<string, Float32Array>();
  private readonly wAna64_16: Float32Array;
  private readonly wAna64_24: Float32Array;
  private readonly B128: Float32Array;
  private readonly B64: Float32Array;
  private readonly B24: Float32Array | null;
  private readonly B32: Float32Array | null;
  private readonly warpTaper5k: Float32Array | null;
  private readonly warpTaper7k5: Float32Array | null;
  private readonly aspHp: Float32Array | null;
  private readonly studioEq: Float32Array;
  private readonly encLatents: Float32Array | null;
  private readonly freqs24: Float32Array;

  constructor(chvcBytes: Uint8Array) {
    this.parsed = parseChvcForWebGpu(chvcBytes);
    this.wAna64_16 = getP32Slice(this.parsed, "dsp.W_ana64_16");
    this.wAna64_24 = getP32Slice(this.parsed, "dsp.W_ana64_24");
    this.B128 = getP32Slice(this.parsed, "dsp.B128");
    this.B64 = getP32Slice(this.parsed, "dsp.B64");
    this.B24 = this.parsed.tensors["dsp.B24"] ? getP32Slice(this.parsed, "dsp.B24") : null;
    this.B32 = this.parsed.tensors["dsp.B32"] ? getP32Slice(this.parsed, "dsp.B32") : null;
    this.warpTaper5k = this.parsed.tensors["dsp.warp_taper_5k"] ? getP32Slice(this.parsed, "dsp.warp_taper_5k") : null;
    this.warpTaper7k5 = this.parsed.tensors["dsp.warp_taper_7k5"] ? getP32Slice(this.parsed, "dsp.warp_taper_7k5") : null;
    this.aspHp = this.parsed.tensors["dsp.asp_hp"] ? getP32Slice(this.parsed, "dsp.asp_hp") : null;
    this.studioEq = getP32Slice(this.parsed, "clone.studio_eq");
    this.encLatents = this.parsed.tensors["enc.latents"] ? getP32Slice(this.parsed, "enc.latents") : null;
    this.freqs24 = new Float32Array(513);
    for (let k = 0; k < 513; k++) this.freqs24[k] = (k * SR24) / N_FFT24;
  }

  private getW(name: string): Float32Array {
    let cached = this.wCache.get(name);
    if (cached) return cached;
    const d = this.parsed.tensors[name];
    if (!d) throw new Error(`Missing weight tensor ${name}`);
    const N = d.shape[0];
    const K = d.shape[1];
    const out = new Float32Array(N * K);
    if (d.buf === "w16") {
      const K2 = d.k2 ?? ((K + 1) >> 1);
      const w16 = this.parsed.w16;
      for (let n = 0; n < N; n++) {
        const rOff = d.off + n * K2;
        const oOff = n * K;
        for (let k = 0; k < K; k += 2) {
          const u = w16[rOff + (k >> 1)];
          out[oOff + k] = F16_LUT[u & 0xffff];
          if (k + 1 < K) out[oOff + k + 1] = F16_LUT[u >>> 16];
        }
      }
    } else if (d.buf === "q8") {
      const K4 = d.k4 ?? ((K + 3) >> 2);
      const q8 = this.parsed.q8;
      const sc = getP32Slice(this.parsed, `${name}.s`);
      for (let n = 0; n < N; n++) {
        const rOff = d.off + n * K4;
        const oOff = n * K;
        const s = sc[n];
        for (let k = 0; k < K; k += 4) {
          const u = q8[rOff + (k >> 2)];
          out[oOff + k] = ((u << 24) >> 24) * s;
          if (k + 1 < K) out[oOff + k + 1] = ((u << 16) >> 24) * s;
          if (k + 2 < K) out[oOff + k + 2] = ((u << 8) >> 24) * s;
          if (k + 3 < K) out[oOff + k + 3] = (u >> 24) * s;
        }
      }
    } else {
      throw new Error(`Unsupported weight buffer ${d.buf} for ${name}`);
    }
    this.wCache.set(name, out);
    return out;
  }

  private linearActBn(prefix: string, x: Float32Array, M: number, mode: 0 | 1 | 2): Float32Array {
    const out = this.linear(prefix, x, M);
    const N = this.parsed.tensors[`${prefix}.w`].shape[0];
    if (mode === 1) {
      const bs = getP32Slice(this.parsed, `${prefix}.bs`);
      const bsh = getP32Slice(this.parsed, `${prefix}.bsh`);
      for (let m = 0; m < M; m++) {
        const off = m * N;
        for (let n = 0; n < N; n++) {
          const v = out[off + n];
          out[off + n] = (v > 0 ? v : 0) * bs[n] + bsh[n];
        }
      }
    } else if (mode === 2) {
      for (let i = 0; i < out.length; i++) if (out[i] < 0) out[i] = 0;
    }
    return out;
  }

  private conv2dCpu(
    prefix: string,
    x: Float32Array,
    Fin: number,
    T: number,
    Cin: number,
    sF: number,
    k: 1 | 3,
    mode: 0 | 1,
  ): Float32Array {
    const Fout = sF === 2 ? Math.floor((Fin + (k === 3 ? 2 : 0) - k) / 2) + 1 : Fin;
    const pad = k === 3 ? 1 : 0;
    const colDim = k * k * Cin;
    const col = new Float32Array(Fout * T * colDim);
    for (let fo = 0; fo < Fout; fo++) {
      for (let t = 0; t < T; t++) {
        const dstBase = (fo * T + t) * colDim;
        for (let kh = 0; kh < k; kh++) {
          const sf = fo * sF + kh - pad;
          if (sf < 0 || sf >= Fin) continue;
          for (let kw = 0; kw < k; kw++) {
            const st = t + kw - pad;
            if (st < 0 || st >= T) continue;
            const srcBase = (sf * T + st) * Cin;
            const kiBase = dstBase + (kh * k + kw) * Cin;
            for (let c = 0; c < Cin; c++) col[kiBase + c] = x[srcBase + c];
          }
        }
      }
    }
    return this.linearActBn(prefix, col, Fout * T, mode);
  }

  private seBlockCpu(prefix: string, x: Float32Array, M: number, C: number, skip?: Float32Array): Float32Array {
    const mean = new Float32Array(C);
    for (let m = 0; m < M; m++) {
      const off = m * C;
      for (let c = 0; c < C; c++) mean[c] += x[off + c];
    }
    for (let c = 0; c < C; c++) mean[c] /= M;
    const h = this.linearActBn(`${prefix}.fc0`, mean, 1, 1);
    const s = this.linear(`${prefix}.fc3`, h, 1);
    for (let c = 0; c < C; c++) s[c] = sigmoid(s[c]);
    const out = new Float32Array(M * C);
    for (let m = 0; m < M; m++) {
      const off = m * C;
      if (skip) {
        for (let c = 0; c < C; c++) out[off + c] = x[off + c] * s[c] + skip[off + c];
      } else {
        for (let c = 0; c < C; c++) out[off + c] = x[off + c] * s[c];
      }
    }
    return out;
  }

  runEcapa2Clip(x16: Float32Array): Float32Array {
    const win400 = getP32Slice(this.parsed, "dsp.ecapa2_win400");
    const { spec, tLen: T } = ecapa2Preprocess16k(x16, win400, 16000 * 3.5);
    const blocks = this.parsed.arch.ecapa2Blocks!;

    let cur = spec;
    let Fcur = 256;
    for (const blk of blocks) {
      const Fout = blk.sF === 2 ? Fcur >>> 1 : Fcur;
      let a = this.conv2dCpu(`ec2.${blk.name}.c0`, cur, Fcur, T, blk.cin, blk.sF, 3, 1);
      a = this.conv2dCpu(`ec2.${blk.name}.c1`, a, Fout, T, blk.cout, 1, 3, 1);
      a = this.conv2dCpu(`ec2.${blk.name}.c2`, a, Fout, T, blk.cout, 1, 3, 1);
      const skip = blk.ds
        ? this.conv2dCpu(`ec2.${blk.ds}`, cur, Fcur, T, blk.cin, blk.sF, 1, 0)
        : blk.res
          ? cur
          : undefined;
      cur = this.seBlockCpu(`ec2.${blk.name}.se`, a, Fout * T, blk.cout, skip);
      Fcur = Fout;
    }

    // Reshape [16, T, 192] -> [T, 3072] (col = c*16 + f)
    const flat = new Float32Array(T * 3072);
    for (let t = 0; t < T; t++) {
      const dst = t * 3072;
      for (let c = 0; c < 192; c++) {
        for (let f = 0; f < 16; f++) {
          flat[dst + c * 16 + f] = cur[(f * T + t) * 192 + c];
        }
      }
    }

    const x24 = this.linearActBn("ec2.tdnn1", flat, T, 1);
    const h0 = this.linearActBn("ec2.tdnn2.c0", x24, T, 1);

    // Res2NetConv1d
    const rOut = new Float32Array(T * 1024);
    for (let t = 0; t < T; t++) rOut.set(h0.subarray(t * 1024, t * 1024 + 128), t * 1024);
    let prev: Float32Array | null = null;
    for (let gi = 0; gi < 7; gi++) {
      const cOff = (gi + 1) * 128;
      const col = new Float32Array(T * 384);
      for (let t = 0; t < T; t++) {
        for (let ki = 0; ki < 3; ki++) {
          const st = t + ki * 2 - 2;
          if (st >= 0 && st < T) {
            const dst = t * 384 + ki * 128;
            const src = st * 1024 + cOff;
            if (prev) {
              const pSrc = st * 128;
              for (let c = 0; c < 128; c++) col[dst + c] = h0[src + c] + prev[pSrc + c];
            } else {
              for (let c = 0; c < 128; c++) col[dst + c] = h0[src + c];
            }
          }
        }
      }
      const yg = this.linearActBn(`ec2.tdnn2.r${gi}`, col, T, 1);
      prev = yg;
      for (let t = 0; t < T; t++) rOut.set(yg.subarray(t * 128, (t + 1) * 128), t * 1024 + cOff);
    }

    const h2 = this.linearActBn("ec2.tdnn2.c4", rOut, T, 1);
    const x25 = this.seBlockCpu("ec2.tdnn2.se", h2, T, 1024, x24);
    const x27 = this.linearActBn("ec2.dense1", x25, T, 2);

    // AttentiveStatPooling
    const mean = new Float32Array(1536);
    for (let t = 0; t < T; t++) for (let c = 0; c < 1536; c++) mean[c] += x27[t * 1536 + c];
    for (let c = 0; c < 1536; c++) mean[c] /= T;
    const std = new Float32Array(1536);
    const denom = T > 1 ? T - 1 : 1;
    for (let t = 0; t < T; t++) {
      for (let c = 0; c < 1536; c++) {
        const d = x27[t * 1536 + c] - mean[c];
        std[c] += d * d;
      }
    }
    for (let c = 0; c < 1536; c++) std[c] = Math.sqrt(std[c] / denom + 1e-5);

    const attIn = new Float32Array(T * 4608);
    for (let t = 0; t < T; t++) {
      const o = t * 4608;
      attIn.set(x27.subarray(t * 1536, (t + 1) * 1536), o);
      attIn.set(mean, o + 1536);
      attIn.set(std, o + 3072);
    }
    const a0 = this.linearActBn("ec2.pool.a0", attIn, T, 1);
    const logits = this.linear("ec2.pool.a3", a0, T);
    const poolBs = getP32Slice(this.parsed, "ec2.pool.bs");
    const poolBsh = getP32Slice(this.parsed, "ec2.pool.bsh");
    const pool3072 = new Float32Array(3072);
    for (let c = 0; c < 1536; c++) {
      let maxL = -1e30;
      for (let t = 0; t < T; t++) {
        const v = logits[t * 1536 + c];
        if (v > maxL) maxL = v;
      }
      let wSum = 0, mu = 0, m2 = 0;
      for (let t = 0; t < T; t++) {
        const e = Math.exp(logits[t * 1536 + c] - maxL);
        wSum += e;
        const xv = x27[t * 1536 + c];
        mu += e * xv;
        m2 += e * xv * xv;
      }
      const invW = 1.0 / Math.max(wSum, 1e-12);
      mu *= invW;
      m2 *= invW;
      const sig = Math.sqrt(Math.abs(m2 - mu * mu) + 1e-5);
      pool3072[c] = mu * poolBs[c] + poolBsh[c];
      pool3072[1536 + c] = sig * poolBs[1536 + c] + poolBsh[1536 + c];
    }
    return l2Norm(this.linear("ec2.dense2", pool3072, 1));
  }

  private linear(prefix: string, x: Float32Array, M: number): Float32Array {
    const wd = this.parsed.tensors[`${prefix}.w`];
    const W = this.getW(`${prefix}.w`);
    const b = getP32Slice(this.parsed, `${prefix}.b`);
    const N = wd.shape[0];
    const K = wd.shape[1];
    const K4 = K & ~3;
    const out = new Float32Array(M * N);
    for (let m = 0; m < M; m++) {
      const xOff = m * K;
      const oOff = m * N;
      for (let n = 0; n < N; n++) {
        let a0 = b[n], a1 = 0, a2 = 0, a3 = 0;
        const wOff = n * K;
        let k = 0;
        for (; k < K4; k += 4) {
          a0 += x[xOff + k] * W[wOff + k];
          a1 += x[xOff + k + 1] * W[wOff + k + 1];
          a2 += x[xOff + k + 2] * W[wOff + k + 2];
          a3 += x[xOff + k + 3] * W[wOff + k + 3];
        }
        let acc = a0 + a1 + a2 + a3;
        for (; k < K; k++) acc += x[xOff + k] * W[wOff + k];
        out[oOff + n] = acc;
      }
    }
    return out;
  }

  private ln(prefix: string, x: Float32Array, T: number, D: number, eps = 1e-5): Float32Array {
    const w = getP32Slice(this.parsed, `${prefix}.w`);
    const b = getP32Slice(this.parsed, `${prefix}.b`);
    const out = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
      const off = t * D;
      let mean = 0;
      for (let c = 0; c < D; c++) mean += x[off + c];
      mean /= D;
      let v = 0;
      for (let c = 0; c < D; c++) {
        const d = x[off + c] - mean;
        v += d * d;
      }
      const inv = 1.0 / Math.sqrt(v / D + eps);
      for (let c = 0; c < D; c++) out[off + c] = (x[off + c] - mean) * inv * w[c] + b[c];
    }
    return out;
  }

  private dwConv1d(prefix: string, x: Float32Array, T: number, D: number, k: number, dil: number): Float32Array {
    const w = getP32Slice(this.parsed, `${prefix}.w`); // [k, D]
    const b = getP32Slice(this.parsed, `${prefix}.b`);
    const padL = ((k - 1) >>> 1) * dil;
    const out = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
      const oOff = t * D;
      for (let c = 0; c < D; c++) out[oOff + c] = b[c];
      for (let ki = 0; ki < k; ki++) {
        const st = t + ki * dil - padL;
        if (st >= 0 && st < T) {
          const xOff = st * D;
          const wOff = ki * D;
          for (let c = 0; c < D; c++) out[oOff + c] += x[xOff + c] * w[wOff + c];
        }
      }
    }
    return out;
  }

  private convNeXt1d(prefix: string, x: Float32Array, T: number, D: number, dil: number, cSpk?: Float32Array): Float32Array {
    const H = D * 2;
    let h = this.ln(`${prefix}.ln`, this.dwConv1d(`${prefix}.dw`, x, T, D, 7, dil), T, D, 1e-6);
    if (cSpk) {
      const film = this.linear(`${prefix}.film`, cSpk, 1);
      for (let t = 0; t < T; t++) {
        const off = t * D;
        for (let c = 0; c < D; c++) {
          h[off + c] = h[off + c] * (1.0 + 0.5 * Math.tanh(film[c])) + 0.5 * film[D + c];
        }
      }
    }
    const pw1 = this.linear(`${prefix}.pw1`, h, T);
    const glu = new Float32Array(T * H);
    for (let t = 0; t < T; t++) {
      const pOff = t * 2 * H;
      const gOff = t * H;
      for (let c = 0; c < H; c++) glu[gOff + c] = pw1[pOff + c] * sigmoid(pw1[pOff + H + c]);
    }
    const pw2 = this.linear(`${prefix}.pw2`, glu, T);
    const out = new Float32Array(T * D);
    for (let i = 0; i < T * D; i++) out[i] = x[i] + pw2[i];
    return out;
  }

  private mhaBlock(
    prefix: string,
    qIn: Float32Array,
    kvIn: Float32Array,
    Lq: number,
    Lkv: number,
    qDim: number,
    kvDim: number,
    dModel: number,
    hasFfn: boolean,
  ): Float32Array {
    const qn = this.ln(`${prefix}.q_ln`, qIn, Lq, qDim);
    const kvn = this.ln(`${prefix}.kv_ln`, kvIn, Lkv, kvDim);
    const Q = this.linear(`${prefix}.q_proj`, qn, Lq);
    const K = this.linear(`${prefix}.k_proj`, kvn, Lkv);
    const V = this.linear(`${prefix}.v_proj`, kvn, Lkv);
    const nHeads = 8;
    const hd = dModel / nHeads;
    const scale = 1.0 / Math.sqrt(hd);
    const ctx = new Float32Array(Lq * dModel);
    const scores = new Float32Array(Lkv);

    for (let qi = 0; qi < Lq; qi++) {
      for (let h = 0; h < nHeads; h++) {
        const qOff = qi * dModel + h * hd;
        let maxS = -1e30;
        for (let ki = 0; ki < Lkv; ki++) {
          const kOff = ki * dModel + h * hd;
          let dot = 0;
          for (let d = 0; d < hd; d++) dot += Q[qOff + d] * K[kOff + d];
          const s = dot * scale;
          scores[ki] = s;
          if (s > maxS) maxS = s;
        }
        let sumE = 0;
        for (let ki = 0; ki < Lkv; ki++) {
          scores[ki] = Math.exp(scores[ki] - maxS);
          sumE += scores[ki];
        }
        const inv = 1.0 / Math.max(sumE, 1e-12);
        for (let d = 0; d < hd; d++) {
          let acc = 0;
          for (let ki = 0; ki < Lkv; ki++) acc += scores[ki] * inv * V[ki * dModel + h * hd + d];
          ctx[qOff + d] = acc;
        }
      }
    }
    const proj = this.linear(`${prefix}.out_proj`, ctx, Lq);
    if (!hasFfn) return proj;
    const x = new Float32Array(Lq * qDim);
    for (let i = 0; i < x.length; i++) x[i] = qIn[i] + proj[i];
    const f1 = this.linear(`${prefix}.ffn1`, this.ln(`${prefix}.ffn_ln`, x, Lq, qDim), Lq);
    for (let i = 0; i < f1.length; i++) f1[i] = silu(f1[i]);
    const f2 = this.linear(`${prefix}.ffn2`, f1, Lq);
    for (let i = 0; i < x.length; i++) x[i] += f2[i];
    return x;
  }

  private biGruAdd(x: Float32Array, T: number, D: number): Float32Array {
    const H = D >>> 1;
    const out = x.slice();
    const dirs: Array<[string, boolean, number]> = [
      ["f", false, 0],
      ["b", true, H],
    ];
    for (const [tag, rev, dirOff] of dirs) {
      const wIh = this.getW(`clone.gru.w_ih_${tag}`);
      const bIh = getP32Slice(this.parsed, `clone.gru.b_ih_${tag}`);
      const wHh = this.getW(`clone.gru.w_hh_${tag}`);
      const bHh = getP32Slice(this.parsed, `clone.gru.b_hh_${tag}`);
      const st = new Float32Array(H);
      const nextSt = new Float32Array(H);
      const gi = new Float32Array(3 * H);
      for (let step = 0; step < T; step++) {
        const t = rev ? T - 1 - step : step;
        const xOff = t * D;
        for (let r = 0; r < 3 * H; r++) {
          let acc = bIh[r];
          const wOff = r * D;
          for (let k = 0; k < D; k++) acc += x[xOff + k] * wIh[wOff + k];
          gi[r] = acc;
        }
        for (let i = 0; i < H; i++) {
          let ghR = bHh[i], ghZ = bHh[H + i], ghN = bHh[2 * H + i];
          const rR = i * H, rZ = (H + i) * H, rN = (2 * H + i) * H;
          for (let k = 0; k < H; k++) {
            const sk = st[k];
            ghR += wHh[rR + k] * sk;
            ghZ += wHh[rZ + k] * sk;
            ghN += wHh[rN + k] * sk;
          }
          const rr = sigmoid(gi[i] + ghR);
          const zz = sigmoid(gi[H + i] + ghZ);
          const nn = Math.tanh(gi[2 * H + i] + rr * ghN);
          nextSt[i] = (1.0 - zz) * nn + zz * st[i];
        }
        st.set(nextSt);
        for (let i = 0; i < H; i++) out[xOff + dirOff + i] += st[i];
      }
    }
    return out;
  }

  enrollSpeaker(clips: readonly EnrollPcmClip[], opts: { name?: string; sexHint?: "male" | "female" } = {}): BrowserSpeakerPack {
    if (this.parsed.arch.encoderType === "ecapa2_ridge_v20") {
      return this.enrollSpeakerApexV3(clips, opts);
    }
    if (this.parsed.arch.encoderType === "ecapa2") {
      return this.enrollSpeakerEcapa2(clips, opts);
    }
    const dim = this.parsed.arch.encDim!;
    const dRef = this.parsed.arch.dRef;
    const dils = this.parsed.arch.encDils!;
    const svs: Float32Array[] = [];
    const ecs: Float32Array[] = [];
    const hRefs: Float32Array[] = [];
    const sRefs: Float32Array[] = [];
    const f0s: number[] = [];

    for (const clip of clips.slice(0, 6)) {
      const x16 = activeRmsNormalize(resampleAudio(clip.samples, clip.sampleRate, SR16), SR16);
      f0s.push(estimateMedianF0Hz(x16));
      const { spec64, tLen, actIdx } = extractBrowserSpec64_50hz(x16, this.wAna64_16);
      const feat192 = buildEncFeat192(spec64, tLen);

      let x = this.ln("enc.in_ln", this.linear("enc.in_proj", feat192, tLen), tLen, dim);
      for (let i = 0; i < x.length; i++) x[i] = silu(x[i]);
      for (let i = 0; i < dils.length; i++) x = this.convNeXt1d(`enc.blk.${i}`, x, tLen, dim, dils[i]);
      const H = this.ln("enc.trunk_ln", x, tLen, dim);

      const p1 = this.linear("enc.pool_l1", H, tLen);
      for (let i = 0; i < p1.length; i++) p1[i] = Math.tanh(p1[i]);
      const logits = this.linear("enc.pool_l2", p1, tLen);
      let maxL = -1e30;
      for (let t = 0; t < tLen; t++) if (logits[t] > maxL) maxL = logits[t];
      const w = new Float32Array(tLen);
      let wSum = 0;
      for (let t = 0; t < tLen; t++) { w[t] = Math.exp(logits[t] - maxL); wSum += w[t]; }
      for (let t = 0; t < tLen; t++) w[t] /= Math.max(wSum, 1e-12);

      const stats = new Float32Array(dim * 2);
      for (let t = 0; t < tLen; t++) {
        for (let c = 0; c < dim; c++) stats[c] += w[t] * H[t * dim + c];
      }
      for (let t = 0; t < tLen; t++) {
        for (let c = 0; c < dim; c++) {
          const d = H[t * dim + c] - stats[c];
          stats[dim + c] += w[t] * d * d;
        }
      }
      for (let c = 0; c < dim; c++) stats[dim + c] = Math.sqrt(Math.max(stats[dim + c], 1e-6));

      const e1 = this.ln("enc.emb_ln", this.linear("enc.emb_l1", stats, 1), 1, 512);
      for (let i = 0; i < e1.length; i++) e1[i] = silu(e1[i]);
      const emb = this.linear("enc.emb_l2", e1, 1);
      svs.push(l2Norm(emb.subarray(0, 256)));
      ecs.push(l2Norm(emb.subarray(256, 448)));

      const hSel = new Float32Array(actIdx.length * dim);
      const sSel = new Float32Array(actIdx.length * 64);
      for (let i = 0; i < actIdx.length; i++) {
        const ti = actIdx[i];
        hSel.set(H.subarray(ti * dim, (ti + 1) * dim), i * dim);
        sSel.set(spec64.subarray(ti * 64, (ti + 1) * 64), i * 64);
      }
      hRefs.push(hSel);
      sRefs.push(sSel);
    }

    f0s.sort((a, b) => a - b);
    const f0Med = f0s[f0s.length >>> 1];
    const svAvg = new Float32Array(256);
    const ecAvg = new Float32Array(192);
    for (let i = 0; i < svs.length; i++) {
      for (let c = 0; c < 256; c++) svAvg[c] += svs[i][c];
      for (let c = 0; c < 192; c++) ecAvg[c] += ecs[i][c];
    }
    const svP = l2Norm(svAvg);
    const ecP = l2Norm(ecAvg);

    let totalRef = 0;
    for (const h of hRefs) totalRef += h.length / dim;
    let hCat = new Float32Array(totalRef * dim);
    let sCat = new Float32Array(totalRef * 64);
    let offF = 0;
    for (let i = 0; i < hRefs.length; i++) {
      const n = hRefs[i].length / dim;
      hCat.set(hRefs[i], offF * dim);
      sCat.set(sRefs[i], offF * 64);
      offF += n;
    }
    if (totalRef > MAX_REF_TOTAL) {
      const hSub = new Float32Array(MAX_REF_TOTAL * dim);
      const sSub = new Float32Array(MAX_REF_TOTAL * 64);
      for (let i = 0; i < MAX_REF_TOTAL; i++) {
        const src = Math.round((i * (totalRef - 1)) / (MAX_REF_TOTAL - 1));
        hSub.set(hCat.subarray(src * dim, (src + 1) * dim), i * dim);
        sSub.set(sCat.subarray(src * 64, (src + 1) * 64), i * 64);
      }
      hCat = hSub;
      sCat = sSub;
      totalRef = MAX_REF_TOTAL;
    }

    const L = totalRef;
    const xrF = this.ln("enc.h_to_xr_ln", this.linear("enc.h_to_xr_l", hCat, L), L, 96);
    for (let i = 0; i < xrF.length; i++) xrF[i] = silu(xrF[i]);

    const s128 = new Float32Array(L * 128);
    for (let i = 0; i < L; i++) {
      let m = 0;
      for (let b = 0; b < 64; b++) m += sCat[i * 64 + b];
      m /= 64;
      for (let b = 0; b < 64; b++) {
        s128[i * 128 + b] = sCat[i * 64 + b];
        s128[i * 128 + 64 + b] = sCat[i * 64 + b] - m;
      }
    }
    const spF = this.ln("enc.spec_stem.ln", this.linear("enc.spec_stem.l", s128, L), L, 128);
    for (let i = 0; i < spF.length; i++) spF[i] = silu(spF[i]);

    const fuseIn = new Float32Array(L * 224);
    for (let i = 0; i < L; i++) {
      fuseIn.set(xrF.subarray(i * 96, (i + 1) * 96), i * 224);
      fuseIn.set(spF.subarray(i * 128, (i + 1) * 128), i * 224 + 96);
    }
    const frEmb = this.ln("enc.fuse_stem.ln", this.linear("enc.fuse_stem.l", fuseIn, L), L, dRef);
    for (let i = 0; i < frEmb.length; i++) frEmb[i] = silu(frEmb[i]);

    let lat: Float32Array = new Float32Array(this.encLatents!);
    const M = this.parsed.arch.mProtos;
    for (let li = 0; li < 2; li++) {
      lat = this.mhaBlock(`enc.cross.${li}`, lat, frEmb, M, L, dRef, dRef, dRef, true);
      lat = this.mhaBlock(`enc.self.${li}`, lat, lat, M, M, dRef, dRef, dRef, true);
    }
    const r32 = this.ln("enc.out_ln", lat, M, dRef);

    const p0 = Math.log2(Math.max(f0Med, 50.0) / 150.0);
    const spkRaw = new Float32Array(515);
    const gtIn = new Float32Array(515);
    for (let c = 0; c < 256; c++) { spkRaw[c] = svP[c] * 16.0; gtIn[c] = svP[c]; }
    for (let c = 0; c < 192; c++) { spkRaw[256 + c] = ecP[c] * 14.0; gtIn[256 + c] = ecP[c]; }
    spkRaw[512] = p0; spkRaw[513] = 0.16;
    gtIn[512] = p0; gtIn[513] = 0.16;

    const s1 = this.ln("enc.spk_net.ln0", this.linear("enc.spk_net.l0", spkRaw, 1), 1, 384);
    for (let i = 0; i < s1.length; i++) s1[i] = silu(s1[i]);
    const cSpk = this.ln("enc.spk_net.ln1", this.linear("enc.spk_net.l1", s1, 1), 1, 192);

    const g1 = this.ln("enc.global_trunk.ln", this.linear("enc.global_trunk.l", gtIn, 1), 1, 256);
    for (let i = 0; i < g1.length; i++) g1[i] = silu(g1[i]);
    const r8 = this.linear("enc.global_out", g1, 1);

    const rTot = new Float32Array((M + 8) * dRef);
    rTot.set(r32, 0);
    rTot.set(r8, M * dRef);

    return {
      name: opts.name || "Custom",
      f0PriorHz: f0Med,
      sex: opts.sexHint ?? (f0Med < 155.0 ? "male" : "female"),
      cSpk,
      rTot,
    };
  }

  private enrollSpeakerEcapa2(
    clips: readonly EnrollPcmClip[],
    opts: { name?: string; sexHint?: "male" | "female" } = {},
  ): BrowserSpeakerPack {
    const dRef = this.parsed.arch.dRef;
    const ecs: Float32Array[] = [];
    const sRefs: Float32Array[] = [];
    const f0s: number[] = [];

    for (const clip of clips.slice(0, 6)) {
      const x16 = activeRmsNormalize(resampleAudio(clip.samples, clip.sampleRate, SR16), SR16);
      f0s.push(estimateMedianF0Hz(x16));
      ecs.push(this.runEcapa2Clip(x16));
      const { spec64, actIdx } = extractBrowserSpec64_50hz(x16, this.wAna64_16);
      const sSel = new Float32Array(actIdx.length * 64);
      for (let i = 0; i < actIdx.length; i++) {
        const ti = actIdx[i];
        sSel.set(spec64.subarray(ti * 64, (ti + 1) * 64), i * 64);
      }
      sRefs.push(sSel);
    }

    f0s.sort((a, b) => a - b);
    const f0Med = f0s[f0s.length >>> 1];
    const ecAvg = new Float32Array(192);
    for (const e of ecs) for (let c = 0; c < 192; c++) ecAvg[c] += e[c];
    const ecP = l2Norm(ecAvg);

    const wBridge = getP32Slice(this.parsed, "ec2.w_ec2sv");
    const svRaw = new Float32Array(256);
    for (let r = 0; r < 256; r++) {
      let acc = 0;
      const off = r * 192;
      for (let c = 0; c < 192; c++) acc += wBridge[off + c] * ecP[c];
      svRaw[r] = acc;
    }
    const svP = l2Norm(svRaw);

    let totalRef = 0;
    for (const s of sRefs) totalRef += s.length / 64;
    let sCat = new Float32Array(totalRef * 64);
    let offF = 0;
    for (const s of sRefs) { sCat.set(s, offF * 64); offF += s.length / 64; }
    if (totalRef > MAX_REF_TOTAL) {
      const sSub = new Float32Array(MAX_REF_TOTAL * 64);
      for (let i = 0; i < MAX_REF_TOTAL; i++) {
        const src = Math.round((i * (totalRef - 1)) / (MAX_REF_TOTAL - 1));
        sSub.set(sCat.subarray(src * 64, (src + 1) * 64), i * 64);
      }
      sCat = sSub;
      totalRef = MAX_REF_TOTAL;
    }

    const L = totalRef;
    const xrZero96 = getP32Slice(this.parsed, "enc.xr_zero_96");
    const s128 = new Float32Array(L * 128);
    for (let i = 0; i < L; i++) {
      let m = 0;
      for (let b = 0; b < 64; b++) m += sCat[i * 64 + b];
      m /= 64;
      for (let b = 0; b < 64; b++) {
        s128[i * 128 + b] = sCat[i * 64 + b];
        s128[i * 128 + 64 + b] = sCat[i * 64 + b] - m;
      }
    }
    const spF = this.ln("enc.spec_stem.ln", this.linear("enc.spec_stem.l", s128, L), L, 128);
    for (let i = 0; i < spF.length; i++) spF[i] = silu(spF[i]);

    const fuseIn = new Float32Array(L * 224);
    for (let i = 0; i < L; i++) {
      fuseIn.set(xrZero96, i * 224);
      fuseIn.set(spF.subarray(i * 128, (i + 1) * 128), i * 224 + 96);
    }
    const frEmb = this.ln("enc.fuse_stem.ln", this.linear("enc.fuse_stem.l", fuseIn, L), L, dRef);
    for (let i = 0; i < frEmb.length; i++) frEmb[i] = silu(frEmb[i]);

    let lat: Float32Array = new Float32Array(this.encLatents!);
    const M = this.parsed.arch.mProtos;
    for (let li = 0; li < 2; li++) {
      lat = this.mhaBlock(`enc.cross.${li}`, lat, frEmb, M, L, dRef, dRef, dRef, true);
      lat = this.mhaBlock(`enc.self.${li}`, lat, lat, M, M, dRef, dRef, dRef, true);
    }
    const r32 = this.ln("enc.out_ln", lat, M, dRef);

    const p0 = Math.log2(Math.max(f0Med, 50.0) / 150.0);
    const spkRaw = new Float32Array(515);
    const gtIn = new Float32Array(515);
    for (let c = 0; c < 256; c++) { spkRaw[c] = svP[c] * 16.0; gtIn[c] = svP[c]; }
    for (let c = 0; c < 192; c++) { spkRaw[256 + c] = ecP[c] * 14.0; gtIn[256 + c] = ecP[c]; }
    spkRaw[512] = p0; spkRaw[513] = 0.16;
    gtIn[512] = p0; gtIn[513] = 0.16;

    const s1 = this.ln("enc.spk_net.ln0", this.linear("enc.spk_net.l0", spkRaw, 1), 1, 384);
    for (let i = 0; i < s1.length; i++) s1[i] = silu(s1[i]);
    const cSpk = this.ln("enc.spk_net.ln1", this.linear("enc.spk_net.l1", s1, 1), 1, 192);

    const g1 = this.ln("enc.global_trunk.ln", this.linear("enc.global_trunk.l", gtIn, 1), 1, 256);
    for (let i = 0; i < g1.length; i++) g1[i] = silu(g1[i]);
    const r8 = this.linear("enc.global_out", g1, 1);

    const rTot = new Float32Array((M + 8) * dRef);
    rTot.set(r32, 0);
    rTot.set(r8, M * dRef);

    return {
      name: opts.name || "Custom",
      f0PriorHz: f0Med,
      sex: opts.sexHint ?? (f0Med < 155.0 ? "male" : "female"),
      cSpk,
      rTot,
    };
  }

  private enrollSpeakerApexV3(
    clips: readonly EnrollPcmClip[],
    opts: { name?: string; sexHint?: "male" | "female" } = {},
  ): BrowserSpeakerPack {
    const arch = this.parsed.arch;
    const dRef = arch.dRef;
    const spkD = arch.spkD;
    const mProtos = arch.mProtos;
    const nGlob = arch.nGlobalTok ?? 12;

    const ecs: Float32Array[] = [];
    const ltasList: Float32Array[] = [];
    const r260s: number[] = [];
    const tilts: number[] = [];
    const f0s: number[] = [];

    for (const clip of clips.slice(0, 6)) {
      const x16 = activeRmsNormalize(resampleAudio(clip.samples, clip.sampleRate, SR16), SR16);
      f0s.push(estimateMedianF0Hz(x16));
      ecs.push(this.runEcapa2Clip(x16));
      const { ltas64, r260, tilt } = computeLtas64_16k(x16, this.wAna64_16);
      ltasList.push(ltas64);
      r260s.push(r260);
      tilts.push(tilt);
    }

    f0s.sort((a, b) => a - b);
    const f0Med = f0s[f0s.length >>> 1];
    const ecAvg = new Float32Array(192);
    for (const e of ecs) for (let c = 0; c < 192; c++) ecAvg[c] += e[c];
    const ecP = l2Norm(ecAvg);

    const ltasP = new Float32Array(64);
    for (const l of ltasList) for (let c = 0; c < 64; c++) ltasP[c] += l[c];
    for (let c = 0; c < 64; c++) ltasP[c] /= ltasList.length;

    let r260Mean = 0;
    let tiltMean = 0;
    for (let i = 0; i < r260s.length; i++) {
      r260Mean += r260s[i];
      tiltMean += tilts[i];
    }
    r260Mean /= r260s.length;
    tiltMean /= tilts.length;

    const p0 = Math.log2(Math.max(f0Med, 50.0) / 150.0);
    const p1 = (r260Mean - 0.25) * 2.0;
    const p2 = tiltMean;

    const wBridge = getP32Slice(this.parsed, "ec2.w_ec2sv");
    const svRaw = new Float32Array(256);
    for (let r = 0; r < 256; r++) {
      let acc = 0;
      const off = r * 192;
      for (let c = 0; c < 192; c++) acc += wBridge[off + c] * ecP[c];
      svRaw[r] = acc;
    }
    const svP = l2Norm(svRaw);

    const x260 = new Float32Array(260);
    x260.set(ecP, 0);
    x260.set(ltasP, 192);
    x260[256] = p0;
    x260[257] = p1;
    x260[258] = p2;
    x260[259] = 1.0;

    const r48 = this.linear("enc.feat2r48", x260, 1);

    const spkRaw = new Float32Array(515);
    const gtIn = new Float32Array(515);
    for (let c = 0; c < 256; c++) { spkRaw[c] = svP[c] * 16.0; gtIn[c] = svP[c]; }
    for (let c = 0; c < 192; c++) { spkRaw[256 + c] = ecP[c] * 14.0; gtIn[256 + c] = ecP[c]; }
    for (let c = 0; c < 64; c++) { spkRaw[448 + c] = ltasP[c] * 2.5; gtIn[448 + c] = ltasP[c]; }
    spkRaw[512] = p0; spkRaw[513] = p1; spkRaw[514] = p2;
    gtIn[512] = p0; gtIn[513] = p1; gtIn[514] = p2;

    const s1 = this.ln("enc.spk_net.ln0", this.linear("enc.spk_net.l0", spkRaw, 1), 1, 512);
    for (let i = 0; i < s1.length; i++) s1[i] = silu(s1[i]);
    const cSpk = this.ln("enc.spk_net.ln1", this.linear("enc.spk_net.l1", s1, 1), 1, spkD);

    const g1 = this.ln("enc.global_trunk.ln", this.linear("enc.global_trunk.l", gtIn, 1), 1, dRef);
    for (let i = 0; i < g1.length; i++) g1[i] = silu(g1[i]);
    const r12 = this.linear("enc.global_out", g1, 1);

    const rTot = new Float32Array((mProtos + nGlob) * dRef);
    rTot.set(r48, 0);
    rTot.set(r12, mProtos * dRef);

    return {
      name: opts.name || "Custom",
      f0PriorHz: f0Med,
      sex: opts.sexHint ?? (f0Med < 155.0 ? "male" : "female"),
      cSpk,
      rTot,
    };
  }

  applyWav48(wav48: Float32Array, pack: BrowserSpeakerPack | null | undefined): Float32Array {
    if (!pack) return wav48;
    const L48 = wav48.length;
    if (L48 < 1024) return wav48;
    if (this.parsed.arch.isApexV3Gen20) {
      return this.applyWav48ApexV3(wav48, pack);
    }

    const yB24 = resample48To24(wav48);
    const L24 = yB24.length;
    const yB48Lo = resample24To48(yB24, L48);
    const yBHi = new Float32Array(L48);
    for (let i = 0; i < L48; i++) yBHi[i] = wav48[i] - yB48Lo[i];

    const { re: sRe, im: sIm, tLen: T } = stft24k(yB24);
    const { feat159, voicAc } = buildFeat159FromS24(sRe, sIm, T, this.wAna64_24);
    const logEnv = computeSmoothCepstralEnv24k(sRe, sIm, T);
    const f0Hz = estimateF0Autocorr24k(yB24, T, pack.f0PriorHz);

    const arch = this.parsed.arch;
    const hDim = arch.cloneDim;
    const dRef = arch.dRef;

    const cIn = this.linear("clone.spk_in", pack.cSpk, 1);
    for (let i = 0; i < 64; i++) cIn[i] = silu(cIn[i]);
    const inCat = new Float32Array(T * 223);
    for (let t = 0; t < T; t++) {
      inCat.set(feat159.subarray(t * 159, (t + 1) * 159), t * 223);
      inCat.set(cIn, t * 223 + 159);
    }
    let x = this.linear("clone.inp", inCat, T);
    for (let i = 0; i < x.length; i++) x[i] = silu(x[i]);

    for (let bi = 0; bi < arch.cloneBlocks; bi++) {
      x = this.convNeXt1d(`clone.blk.${bi}`, x, T, hDim, 1, pack.cSpk);
      if (bi === 2) {
        const dx = this.mhaBlock("clone.mid_xattn", x, pack.rTot, T, 40, hDim, dRef, dRef, false);
        for (let i = 0; i < x.length; i++) x[i] += dx[i];
      }
    }

    x = this.biGruAdd(x, T, hDim);
    const h = this.ln("clone.out_ln", x, T, hDim);
    for (let i = 0; i < h.length; i++) h[i] = silu(h[i]);

    const gate = this.linear("clone.spk_gate", pack.cSpk, 1);
    const shift = this.linear("clone.spk_shift", pack.cSpk, 1);
    const pp = this.linear("clone.phon_proj", h, T);
    const hc = new Float32Array(T * hDim);
    for (let t = 0; t < T; t++) {
      const off = t * hDim;
      for (let c = 0; c < hDim; c++) hc[off + c] = silu(pp[off + c] * (1.0 + Math.tanh(gate[c])) + 0.5 * shift[c]);
    }

    const hCat = new Float32Array(T * hDim * 2);
    for (let t = 0; t < T; t++) {
      hCat.set(h.subarray(t * hDim, (t + 1) * hDim), t * hDim * 2);
      hCat.set(hc.subarray(t * hDim, (t + 1) * hDim), t * hDim * 2 + hDim);
    }
    const dhc = this.mhaBlock("clone.hc_xattn", hCat, pack.rTot, T, 40, hDim * 2, dRef, dRef, false);
    for (let i = 0; i < hc.length; i++) hc[i] += dhc[i];

    const raw = this.linear("clone.head_smooth", hc, T);
    const lti = this.linear("clone.spk_lti", pack.cSpk, 1);
    for (let t = 0; t < T; t++) for (let c = 0; c < 216; c++) raw[t * 216 + c] += lti[c];

    const hg = this.linear("clone.hg32_head", hc, T);
    const hgLti = this.linear("clone.hg32_lti", pack.cSpk, 1);
    for (let t = 0; t < T; t++) for (let c = 0; c < 32; c++) hg[t * 32 + c] += hgLti[c];

    let hp: Float32Array | null = null;
    if (arch.isCrownGen13) {
      hp = this.linear("clone.hp16_head", hc, T);
      const hpLti = this.linear("clone.hp16_lti", pack.cSpk, 1);
      for (let t = 0; t < T; t++) for (let c = 0; c < 16; c++) hp[t * 16 + c] += hpLti[c];
    }

    const voicW = new Float32Array(T);
    for (let t = 0; t < T; t++) {
      const v = 0.6 * (f0Hz[t] > 55.0 ? 1.0 : 0.0) + 0.4 * voicAc[t];
      voicW[t] = v < 0 ? 0 : v > 1 ? 1 : v;
    }

    const lgCap = arch.isCrownGen13 ? 1.55 : 1.50;
    const wpCap = arch.isCrownGen13 ? 0.32 : 0.24;
    const hgCap = arch.isCrownGen13 ? 0.88 : 0.85;
    const stCap = arch.isCrownGen13 ? 0.28 : 0.25;

    const lgVRaw = new Float32Array(T * 128);
    const lgURaw = new Float32Array(T * 64);
    const wpRaw = new Float32Array(T * 24);
    for (let t = 0; t < T; t++) {
      const rOff = t * 216;
      for (let b = 0; b < 128; b++) lgVRaw[t * 128 + b] = lgCap * Math.tanh(raw[rOff + b] / lgCap);
      for (let b = 0; b < 64; b++) lgURaw[t * 64 + b] = 0.2 * Math.tanh(raw[rOff + 128 + b] / 0.2);
      for (let b = 0; b < 24; b++) wpRaw[t * 24 + b] = wpCap * Math.tanh(raw[rOff + 192 + b] / wpCap);
    }
    const lgV = smoothTime3(lgVRaw, T, 128);
    const lgU = smoothTime3(lgURaw, T, 64);
    const wp24 = smoothTime3(wpRaw, T, 24);
    const hgRaw = new Float32Array(T * 32);
    for (let i = 0; i < T * 32; i++) hgRaw[i] = hgCap * Math.tanh(hg[i] / hgCap);
    const hg32 = smoothTime3(hgRaw, T, 32);

    const stEq513 = new Float32Array(513);
    for (let b = 0; b < 128; b++) {
      const v = stCap * Math.tanh(this.studioEq[b] / stCap);
      for (let f = 0; f < 513; f++) stEq513[f] += v * this.B128[b * 513 + f];
    }
    const warpLm = applyMonotonicFormantWarp24k(logEnv, wp24, this.B24!, this.warpTaper5k!, T);

    const lmTot = new Float32Array(T * 513);
    const bassCap = arch.bassCap;
    for (let t = 0; t < T; t++) {
      const vw = voicW[t];
      const invF0 = 1.0 / Math.max(55.0, Math.min(460.0, f0Hz[t]));
      for (let f = 0; f < 513; f++) {
        let lvF = stEq513[f];
        for (let b = 0; b < 128; b++) lvF += lgV[t * 128 + b] * this.B128[b * 513 + f];
        let luF = stEq513[f];
        for (let b = 0; b < 64; b++) luF += lgU[t * 64 + b] * this.B64[b * 513 + f];
        const hPos = this.freqs24[f] * invF0 - 1.0;
        let hTaper = (32.5 - (hPos + 1.0)) * 0.25;
        if (hTaper < 0) hTaper = 0;
        else if (hTaper > 1) hTaper = 1;
        if (hPos < -0.5) hTaper = 0;
        let hoLm = 0;
        if (hTaper > 0) {
          const hIdx = hPos < 0 ? 0 : hPos > 30.999 ? 30.999 : hPos;
          const hi0 = Math.floor(hIdx);
          hoLm = (hg32[t * 32 + hi0] + (hIdx - hi0) * (hg32[t * 32 + hi0 + 1] - hg32[t * 32 + hi0])) * hTaper * vw;
        }
        let tot = vw * (lvF + warpLm[t * 513 + f] * vw + hoLm) + (1.0 - vw) * luF;
        if (tot < -1.75) tot = -1.75;
        else if (tot > 1.75) tot = 1.75;
        let bw = (280.0 - this.freqs24[f]) * 0.01;
        if (bw < 0) bw = 0;
        else if (bw > 1) bw = 1;
        if (bw > 0 && tot > bassCap) tot = tot * (1.0 - bw) + bassCap * bw;
        lmTot[t * 513 + f] = tot;
      }
    }

    const mp = computeMinPhase24k(lmTot, T);
    const sMidRe = new Float32Array(T * 513);
    const sMidIm = new Float32Array(T * 513);
    let hp16: Float32Array | null = null;
    if (hp) {
      const hpRaw = new Float32Array(T * 16);
      for (let i = 0; i < T * 16; i++) hpRaw[i] = 0.35 * Math.tanh(hp[i] / 0.35);
      hp16 = smoothTime3(hpRaw, T, 16);
      for (let t = 0; t < T; t++) hp16[t * 16] = 0;
    }
    for (let t = 0; t < T; t++) {
      const vw = voicW[t];
      const invF0 = 1.0 / Math.max(55.0, Math.min(460.0, f0Hz[t]));
      const off = t * 513;
      for (let f = 0; f < 513; f++) {
        let ar = sRe[off + f] * mp.re[off + f] - sIm[off + f] * mp.im[off + f];
        let ai = sRe[off + f] * mp.im[off + f] + sIm[off + f] * mp.re[off + f];
        if (hp16) {
          const hPos = this.freqs24[f] * invF0 - 1.0;
          if (hPos >= 0) {
            let pTaper = (16.5 - (hPos + 1.0)) / 3.0;
            if (pTaper > 1) pTaper = 1;
            if (pTaper > 0) {
              const pIdx = hPos > 14.999 ? 14.999 : hPos;
              const pi0 = Math.floor(pIdx);
              const rad = (hp16[t * 16 + pi0] + (pIdx - pi0) * (hp16[t * 16 + pi0 + 1] - hp16[t * 16 + pi0])) * pTaper * vw;
              const cr = Math.cos(rad), ci = Math.sin(rad);
              const nr = ar * cr - ai * ci, ni = ar * ci + ai * cr;
              ar = nr; ai = ni;
            }
          }
        }
        sMidRe[off + f] = ar;
        sMidIm[off + f] = ai;
      }
    }

    let sOutRe = sMidRe;
    let sOutIm = sMidIm;
    if (arch.isCrownGen13 && arch.cpolBlocks > 0) {
      const { feat: cpolFeat } = buildPolisherFeat24k(sMidRe, sMidIm, T, this.wAna64_24, voicW);
      const cpDim = arch.cpolDim;
      let cx = this.linear("clone.cpol.inp", cpolFeat, T);
      for (let i = 0; i < cx.length; i++) cx[i] = silu(cx[i]);
      for (let bi = 0; bi < arch.cpolBlocks; bi++) cx = this.convNeXt1d(`clone.cpol.blk.${bi}`, cx, T, cpDim, 1, pack.cSpk);
      const cpOut = this.linear("clone.cpol.out", this.ln("clone.cpol.ln", cx, T, cpDim), T);
      const ms = arch.cpolMaxScale;
      sOutRe = new Float32Array(T * 513);
      sOutIm = new Float32Array(T * 513);
      for (let t = 0; t < T; t++) {
        for (let f = 0; f < 513; f++) {
          let dr = 0, di = 0;
          for (let b = 0; b < 64; b++) {
            const bw = this.B64[b * 513 + f];
            dr += cpOut[t * 128 + b] * bw;
            di += cpOut[t * 128 + 64 + b] * bw;
          }
          dr = ms * Math.tanh(dr / ms);
          di = ms * Math.tanh(di / ms);
          const off = t * 513 + f;
          sOutRe[off] = sMidRe[off] * (1.0 + dr) - sMidIm[off] * di;
          sOutIm[off] = sMidRe[off] * di + sMidIm[off] * (1.0 + dr);
        }
      }
    }

    let y24Out = istft24k(sOutRe, sOutIm, T, L24);
    if (arch.hasPolish) y24Out = this.runStudioPolish24k(y24Out);

    const yC48 = resample24To48(y24Out, L48);
    let out48: Float32Array = new Float32Array(L48);
    for (let i = 0; i < L48; i++) {
      const v = yC48[i] + yBHi[i];
      out48[i] = v > 0.99 ? 0.99 : v < -0.99 ? -0.99 : v;
    }
    if (arch.sub260RatioCap > 0) out48 = capSub260Ratio(out48, wav48, SR48, arch.sub260RatioCap);
    return out48;
  }

  private runStudioPolish24k(y24: Float32Array): Float32Array {
    const L = y24.length;
    let s2 = 0;
    for (let i = 0; i < L; i++) s2 += y24[i] * y24[i];
    const g = Math.sqrt(Math.max(s2 / L, 1e-8)) / 0.0708;
    const yn = new Float32Array(L);
    for (let i = 0; i < L; i++) yn[i] = y24[i] / g;

    const { re: sRe, im: sIm, tLen: T } = stft24k(yn);
    const { feat, actFr } = buildPolisherFeat24k(sRe, sIm, T, this.wAna64_24);
    const pDim = this.parsed.arch.polDim;
    let x = this.linear("pol.inp", feat, T);
    for (let i = 0; i < x.length; i++) x[i] = silu(x[i]);
    for (let bi = 0; bi < this.parsed.arch.polBlocks; bi++) x = this.convNeXt1d(`pol.blk.${bi}`, x, T, pDim, 1);
    const h = this.ln("pol.ln", x, T, pDim);
    const lmB = this.linear("pol.head_lm", h, T);
    const cplxB = this.linear("pol.head_cplx", h, T);

    const lm513 = new Float32Array(T * 513);
    const cr513 = new Float32Array(T * 513);
    const ci513 = new Float32Array(T * 513);
    for (let t = 0; t < T; t++) {
      const af = actFr![t];
      const lb = new Float32Array(128);
      for (let b = 0; b < 128; b++) lb[b] = 0.55 * Math.tanh(lmB[t * 128 + b] / 0.55) * af;
      for (let f = 0; f < 513; f++) {
        let lv = 0, cr = 0, ci = 0;
        for (let b = 0; b < 128; b++) {
          const bw = this.B128[b * 513 + f];
          lv += lb[b] * bw;
          cr += cplxB[t * 256 + b] * bw;
          ci += cplxB[t * 256 + 128 + b] * bw;
        }
        let bwLow = (280.0 - this.freqs24[f]) * 0.01;
        if (bwLow < 0) bwLow = 0;
        else if (bwLow > 1) bwLow = 1;
        if (bwLow > 0 && lv > 0) lv *= 1.0 - bwLow;
        lm513[t * 513 + f] = lv;
        cr513[t * 513 + f] = 0.22 * Math.tanh(cr / 0.22) * af;
        ci513[t * 513 + f] = 0.22 * Math.tanh(ci / 0.22) * af;
      }
    }
    const mp = computeMinPhase24k(lm513, T);
    const soRe = new Float32Array(T * 513);
    const soIm = new Float32Array(T * 513);
    for (let i = 0; i < T * 513; i++) {
      const ar = sRe[i] * mp.re[i] - sIm[i] * mp.im[i];
      const ai = sRe[i] * mp.im[i] + sIm[i] * mp.re[i];
      soRe[i] = ar * (1 + cr513[i]) - ai * ci513[i];
      soIm[i] = ar * ci513[i] + ai * (1 + cr513[i]);
    }
    const yStft = istft24k(soRe, soIm, T, L);

    // Time-domain WaveNet
    const tdC = this.parsed.arch.polTdC;
    const dils = this.parsed.arch.polDils;
    const col = new Float32Array(L * 14);
    const wPre = new Float32Array(L);
    for (let i = 0; i < L; i++) wPre[i] = yStft[i] - 0.95 * (i > 0 ? yStft[i - 1] : 0);
    for (let t = 0; t < L; t++) {
      for (let ki = 0; ki < 7; ki++) {
        const st = t + ki - 3;
        if (st >= 0 && st < L) {
          col[t * 14 + ki * 2] = yStft[st];
          col[t * 14 + ki * 2 + 1] = wPre[st];
        }
      }
    }
    const ht = this.linear("pol.td_in", col, L);
    for (let i = 0; i < ht.length; i++) ht[i] = silu(ht[i]);
    const sk = new Float32Array(L * tdC);
    for (let li = 0; li < dils.length; li++) {
      const u = this.dwConv1d(`pol.td_dw.${li}`, ht, L, tdC, 5, dils[li]);
      const fg = this.linear(`pol.td_fg.${li}`, u, L);
      const z = new Float32Array(L * tdC);
      for (let t = 0; t < L; t++) {
        for (let c = 0; c < tdC; c++) z[t * tdC + c] = Math.tanh(fg[t * 2 * tdC + c]) * sigmoid(fg[t * 2 * tdC + tdC + c]);
      }
      const res = this.linear(`pol.td_res.${li}`, z, L);
      const skD = this.linear(`pol.td_sk.${li}`, z, L);
      for (let i = 0; i < ht.length; i++) {
        ht[i] += 0.5 * res[i];
        sk[i] += skD[i];
      }
    }
    const invSq = 1.0 / Math.sqrt(dils.length);
    for (let i = 0; i < sk.length; i++) sk[i] = silu(sk[i] * invSq);
    const o1 = this.linear("pol.td_o1", sk, L);
    for (let i = 0; i < o1.length; i++) o1[i] = silu(o1[i]);
    const tdRaw = this.linear("pol.td_o2", o1, L);

    const prefixSq = new Float64Array(L + 385);
    for (let i = 0; i < L + 384; i++) {
      let src = i - 192;
      if (src < 0) src = -src;
      else if (src >= L) src = 2 * L - 2 - src;
      src = Math.max(0, Math.min(L - 1, src));
      prefixSq[i + 1] = prefixSq[i] + yStft[src] * yStft[src];
    }
    const out = new Float32Array(L);
    for (let i = 0; i < L; i++) {
      const gate = Math.min(1.0, Math.sqrt((prefixSq[i + 385] - prefixSq[i]) / 385.0 + 1e-10) / 0.008);
      out[i] = (yStft[i] + gate * (0.16 * Math.tanh(tdRaw[i]))) * g;
    }
    return out;
  }

  private groupNorm2dCpu(
    prefix: string,
    x: Float32Array,
    F: number,
    T: number,
    C: number,
    film?: Float32Array,
    actSilu = true,
  ): Float32Array {
    const G = Math.min(8, C);
    const Cg = C / G;
    const FT = F * T;
    const w = getP32Slice(this.parsed, `${prefix}.w`);
    const b = getP32Slice(this.parsed, `${prefix}.b`);
    const out = new Float32Array(FT * C);

    for (let g = 0; g < G; g++) {
      const c0 = g * Cg;
      const n = FT * Cg;
      let sum = 0;
      for (let ft = 0; ft < FT; ft++) {
        const off = ft * C + c0;
        for (let k = 0; k < Cg; k++) sum += x[off + k];
      }
      const mean = sum / n;
      let v2 = 0;
      for (let ft = 0; ft < FT; ft++) {
        const off = ft * C + c0;
        for (let k = 0; k < Cg; k++) {
          const d = x[off + k] - mean;
          v2 += d * d;
        }
      }
      const invStd = 1.0 / Math.sqrt(v2 / n + 1e-5);
      for (let ft = 0; ft < FT; ft++) {
        const off = ft * C + c0;
        for (let k = 0; k < Cg; k++) {
          const c = c0 + k;
          let v = (x[off + k] - mean) * invStd * w[c] + b[c];
          if (film) v = v * (1.0 + 0.5 * Math.tanh(film[c])) + 0.5 * film[C + c];
          out[off + k] = actSilu ? silu(v) : v;
        }
      }
    }
    return out;
  }

  private conv2dRectCpu(
    prefix: string,
    x: Float32Array,
    Fin: number,
    T: number,
    Cin: number,
    sF: number,
    kF: number,
    kT: number,
    pF: number,
    pT: number,
  ): Float32Array {
    const Fout = Math.floor((Fin + 2 * pF - kF) / sF) + 1;
    const colDim = kF * kT * Cin;
    const col = new Float32Array(Fout * T * colDim);
    for (let fo = 0; fo < Fout; fo++) {
      for (let t = 0; t < T; t++) {
        const dstBase = (fo * T + t) * colDim;
        for (let kf = 0; kf < kF; kf++) {
          const sf = fo * sF + kf - pF;
          if (sf < 0 || sf >= Fin) continue;
          for (let kt = 0; kt < kT; kt++) {
            const st = t + kt - pT;
            if (st < 0 || st >= T) continue;
            const srcBase = (sf * T + st) * Cin;
            const kiBase = dstBase + (kf * kT + kt) * Cin;
            for (let c = 0; c < Cin; c++) col[kiBase + c] = x[srcBase + c];
          }
        }
      }
    }
    return this.linear(prefix, col, Fout * T);
  }

  private res2dBlockCpu(
    prefix: string,
    x: Float32Array,
    F: number,
    T: number,
    C: number,
    cSpk: Float32Array,
  ): Float32Array {
    const h1 = this.groupNorm2dCpu(`${prefix}.gn1`, x, F, T, C, undefined, true);
    const c1 = this.conv2dRectCpu(`${prefix}.c1`, h1, F, T, C, 1, 3, 3, 1, 1);
    const film = this.linear(`${prefix}.film`, cSpk, 1);
    const h2 = this.groupNorm2dCpu(`${prefix}.gn2`, c1, F, T, C, film, true);
    const c2 = this.conv2dRectCpu(`${prefix}.c2`, h2, F, T, C, 1, 3, 3, 1, 1);
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = x[i] + c2[i];
    return out;
  }

  private upsampleConcatF(
    a: Float32Array,
    b: Float32Array,
    Fin: number,
    Fout: number,
    T: number,
    Ca: number,
    Cb: number,
  ): Float32Array {
    const Ctot = Ca + Cb;
    const out = new Float32Array(Fout * T * Ctot);
    for (let fo = 0; fo < Fout; fo++) {
      const src = Math.max(0.0, ((fo + 0.5) * Fin) / Fout - 0.5);
      const f0 = Math.min(Math.floor(src), Fin - 1);
      const f1 = Math.min(f0 + 1, Fin - 1);
      const frac = Math.max(0.0, Math.min(1.0, src - f0));
      const inv = 1.0 - frac;
      for (let t = 0; t < T; t++) {
        const dst = (fo * T + t) * Ctot;
        const a0 = (f0 * T + t) * Ca;
        const a1 = (f1 * T + t) * Ca;
        for (let c = 0; c < Ca; c++) out[dst + c] = a[a0 + c] * inv + a[a1 + c] * frac;
        const bOff = (fo * T + t) * Cb;
        for (let c = 0; c < Cb; c++) out[dst + Ca + c] = b[bOff + c];
      }
    }
    return out;
  }

  private applyWav48ApexV3(wav48: Float32Array, pack: BrowserSpeakerPack): Float32Array {
    const arch = this.parsed.arch;
    const hDim = arch.cloneDim; // 512
    const dRef = arch.dRef;     // 320
    const spkD = arch.spkD;     // 256
    const Mref = arch.mProtos + (arch.nGlobalTok ?? 12); // 60
    if (pack.cSpk.length !== spkD || pack.rTot.length !== Mref * dRef) {
      console.warn(
        `[CHVC0003] Incompatible legacy speaker pack (cSpk=${pack.cSpk.length}, rTot=${pack.rTot.length}; expected ${spkD}/${Mref * dRef}) — please re-enroll voice.`,
      );
      return wav48;
    }

    const L48 = wav48.length;
    const yB24 = resample48To24(wav48);
    const L24 = yB24.length;
    const yB48Lo = resample24To48(yB24, L48);
    const yBHi = new Float32Array(L48);
    for (let i = 0; i < L48; i++) yBHi[i] = wav48[i] - yB48Lo[i];

    const { re: sRe, im: sIm, tLen: T } = stft24k(yB24);
    const { feat159, voicAc } = buildFeat159FromS24(sRe, sIm, T, this.wAna64_24);
    const logEnv = computeSmoothCepstralEnv24k(sRe, sIm, T);
    const f0Hz = estimateF0Autocorr24k(yB24, T, pack.f0PriorHz);

    const voicW = new Float32Array(T);
    const cIn = this.linear("clone.spk_in", pack.cSpk, 1);
    for (let i = 0; i < 64; i++) cIn[i] = silu(cIn[i]);
    const inCat = new Float32Array(T * 198);
    for (let t = 0; t < T; t++) {
      const vf = f0Hz[t] > 55.0 ? 1.0 : 0.0;
      const vw = Math.max(0.0, Math.min(1.0, 0.6 * vf + 0.4 * voicAc[t]));
      voicW[t] = vw;
      inCat.set(feat159.subarray(t * 159, t * 159 + 132), t * 198);
      inCat.set(cIn, t * 198 + 132);
      inCat[t * 198 + 196] = f0Hz[t] > 55.0 ? Math.log2(f0Hz[t] / 150.0) : 0.0;
      inCat[t * 198 + 197] = vw;
    }

    let x = this.linear("clone.inp", inCat, T);
    for (let i = 0; i < x.length; i++) x[i] = silu(x[i]);

    for (let bi = 0; bi < arch.cloneBlocks; bi++) {
      x = this.convNeXt1d(`clone.blk.${bi}`, x, T, hDim, 1, pack.cSpk);
      if (bi === 2) {
        const dx = this.mhaBlock("clone.xattn_b2", x, pack.rTot, T, Mref, hDim, dRef, dRef, false);
        for (let i = 0; i < x.length; i++) x[i] += dx[i];
      } else if (bi === 5) {
        const dx = this.mhaBlock("clone.xattn_b5", x, pack.rTot, T, Mref, hDim, dRef, dRef, false);
        for (let i = 0; i < x.length; i++) x[i] += dx[i];
      }
    }

    x = this.biGruAdd(x, T, hDim);
    const h = this.ln("clone.out_ln", x, T, hDim);
    for (let i = 0; i < h.length; i++) h[i] = silu(h[i]);

    const gate = this.linear("clone.spk_gate", pack.cSpk, 1);
    const shift = this.linear("clone.spk_shift", pack.cSpk, 1);
    const pp = this.linear("clone.phon_proj", h, T);
    const hc = new Float32Array(T * hDim);
    for (let t = 0; t < T; t++) {
      const off = t * hDim;
      for (let c = 0; c < hDim; c++) hc[off + c] = silu(pp[off + c] * (1.0 + Math.tanh(gate[c])) + 0.5 * shift[c]);
    }

    const hCat = new Float32Array(T * hDim * 2);
    for (let t = 0; t < T; t++) {
      hCat.set(h.subarray(t * hDim, (t + 1) * hDim), t * hDim * 2);
      hCat.set(hc.subarray(t * hDim, (t + 1) * hDim), t * hDim * 2 + hDim);
    }
    const dhc = this.mhaBlock("clone.hc_xattn", hCat, pack.rTot, T, Mref, hDim * 2, dRef, dRef, false);
    for (let i = 0; i < hc.length; i++) hc[i] += dhc[i];

    const raw = this.linear("clone.head_smooth", hc, T);
    const lti = this.linear("clone.spk_lti", pack.cSpk, 1);
    for (let t = 0; t < T; t++) for (let c = 0; c < 224; c++) raw[t * 224 + c] += lti[c];

    const hg = this.linear("clone.hg48_head", hc, T);
    const hgLti = this.linear("clone.hg48_lti", pack.cSpk, 1);
    for (let t = 0; t < T; t++) for (let c = 0; c < 48; c++) hg[t * 48 + c] += hgLti[c];

    const hp = this.linear("clone.hp24_head", hc, T);
    const hpLti = this.linear("clone.hp24_lti", pack.cSpk, 1);
    for (let t = 0; t < T; t++) for (let c = 0; c < 24; c++) hp[t * 24 + c] += hpLti[c];

    const hn = this.linear("clone.hn.fc_h", hc, T);
    const hnLti = this.linear("clone.hn.fc_s", pack.cSpk, 1);
    for (let t = 0; t < T; t++) for (let c = 0; c < 128; c++) hn[t * 128 + c] += hnLti[c];

    // Stage 1 spectral transfer
    const lgvCap = 2.20, lguCap = 0.70, hgCap = 1.25, hpCap = 0.75, lmLim = 2.40, stCap = 0.35;
    const lgVRaw = new Float32Array(T * 128);
    const lgURaw = new Float32Array(T * 64);
    const wpRaw = new Float32Array(T * 32);
    for (let t = 0; t < T; t++) {
      const rOff = t * 224;
      for (let b = 0; b < 128; b++) lgVRaw[t * 128 + b] = lgvCap * Math.tanh(raw[rOff + b] / lgvCap);
      for (let b = 0; b < 64; b++) lgURaw[t * 64 + b] = lguCap * Math.tanh(raw[rOff + 128 + b] / lguCap);
      for (let b = 0; b < 32; b++) wpRaw[t * 32 + b] = raw[rOff + 192 + b];
    }
    const lgV = smoothTime3(lgVRaw, T, 128);
    const lgU = smoothTime3(lgURaw, T, 64);
    const wp32 = smoothTime3(wpRaw, T, 32);
    const hgRaw = new Float32Array(T * 48);
    for (let i = 0; i < T * 48; i++) hgRaw[i] = hgCap * Math.tanh(hg[i] / hgCap);
    const hg48 = smoothTime3(hgRaw, T, 48);
    const hpRaw = new Float32Array(T * 24);
    for (let i = 0; i < T * 24; i++) hpRaw[i] = hpCap * Math.tanh(hp[i] / hpCap);
    const hp24 = smoothTime3(hpRaw, T, 24);
    for (let t = 0; t < T; t++) hp24[t * 24] = 0;

    const stEq513 = new Float32Array(513);
    for (let b = 0; b < 128; b++) {
      const v = stCap * Math.tanh(this.studioEq[b] / stCap);
      for (let f = 0; f < 513; f++) stEq513[f] += v * this.B128[b * 513 + f];
    }
    const warpLm = applyDiffeoFormantWarp24k(logEnv, wp32, this.B32!, this.warpTaper7k5!, T, 0.62);

    const lmTot = new Float32Array(T * 513);
    const bassCap = arch.bassCap;
    for (let t = 0; t < T; t++) {
      const vw = voicW[t];
      const invF0 = 1.0 / Math.max(55.0, Math.min(460.0, f0Hz[t]));
      for (let f = 0; f < 513; f++) {
        let lvF = stEq513[f];
        for (let b = 0; b < 128; b++) lvF += lgV[t * 128 + b] * this.B128[b * 513 + f];
        let luF = stEq513[f];
        for (let b = 0; b < 64; b++) luF += lgU[t * 64 + b] * this.B64[b * 513 + f];
        const hPos = this.freqs24[f] * invF0 - 1.0;
        let hTaper = (48.5 - (hPos + 1.0)) * 0.2;
        if (hTaper < 0) hTaper = 0;
        else if (hTaper > 1) hTaper = 1;
        if (hPos < -0.5) hTaper = 0;
        let hoLm = 0;
        if (hTaper > 0) {
          const hIdx = hPos < 0 ? 0 : hPos > 46.999 ? 46.999 : hPos;
          const hi0 = Math.floor(hIdx);
          hoLm = (hg48[t * 48 + hi0] + (hIdx - hi0) * (hg48[t * 48 + hi0 + 1] - hg48[t * 48 + hi0])) * hTaper * vw;
        }
        let tot = vw * (lvF + warpLm[t * 513 + f] * vw + hoLm) + (1.0 - vw) * luF;
        if (tot < -lmLim) tot = -lmLim;
        else if (tot > lmLim) tot = lmLim;
        let bw = (280.0 - this.freqs24[f]) * 0.01;
        if (bw < 0) bw = 0;
        else if (bw > 1) bw = 1;
        if (bw > 0 && tot > bassCap) tot = tot * (1.0 - bw) + bassCap * bw;
        lmTot[t * 513 + f] = tot;
      }
    }

    const mp = computeMinPhase24k(lmTot, T);
    const sMidRe = new Float32Array(T * 513);
    const sMidIm = new Float32Array(T * 513);
    for (let t = 0; t < T; t++) {
      const vw = voicW[t];
      const invF0 = 1.0 / Math.max(55.0, Math.min(460.0, f0Hz[t]));
      const off = t * 513;
      for (let f = 0; f < 513; f++) {
        let ar = sRe[off + f] * mp.re[off + f] - sIm[off + f] * mp.im[off + f];
        let ai = sRe[off + f] * mp.im[off + f] + sIm[off + f] * mp.re[off + f];
        const hPos = this.freqs24[f] * invF0 - 1.0;
        if (hPos >= 0) {
          let pTaper = (24.5 - (hPos + 1.0)) * 0.25;
          if (pTaper > 1) pTaper = 1;
          if (pTaper > 0) {
            const pIdx = hPos > 22.999 ? 22.999 : hPos;
            const pi0 = Math.floor(pIdx);
            const rad = (hp24[t * 24 + pi0] + (pIdx - pi0) * (hp24[t * 24 + pi0 + 1] - hp24[t * 24 + pi0])) * pTaper * vw;
            const cr = Math.cos(rad), ci = Math.sin(rad);
            const nr = ar * cr - ai * ci, ni = ar * ci + ai * cr;
            ar = nr; ai = ni;
          }
        }
        sMidRe[off + f] = ar;
        sMidIm[off + f] = ai;
      }
    }

    // ComplexBandRefiner24k on CPU
    const { featFT7, envGate: refEnvGate, frRms } = buildRefiner2DFeat(sMidRe, sMidIm, f0Hz, voicW, this.freqs24, T);
    const c1 = arch.ref2dBaseCh ?? 24, c2 = c1 * 2, c3 = c1 * 3, c4 = c1 * 4;
    const F1 = 513, F2 = 256, F3 = 128, F4 = 64;

    let e1 = this.conv2dRectCpu("clone.ref2d.stem", featFT7, F1, T, 7, 1, 3, 3, 1, 1);
    for (let i = 0; i < e1.length; i++) e1[i] = silu(e1[i]);
    e1 = this.res2dBlockCpu("clone.ref2d.enc1", e1, F1, T, c1, pack.cSpk);

    let e2 = this.conv2dRectCpu("clone.ref2d.down1", e1, F1, T, c1, 2, 4, 3, 1, 1);
    for (let i = 0; i < e2.length; i++) e2[i] = silu(e2[i]);
    e2 = this.res2dBlockCpu("clone.ref2d.enc2", e2, F2, T, c2, pack.cSpk);

    let e3 = this.conv2dRectCpu("clone.ref2d.down2", e2, F2, T, c2, 2, 4, 3, 1, 1);
    for (let i = 0; i < e3.length; i++) e3[i] = silu(e3[i]);
    e3 = this.res2dBlockCpu("clone.ref2d.enc3", e3, F3, T, c3, pack.cSpk);

    let m = this.conv2dRectCpu("clone.ref2d.down3", e3, F3, T, c3, 2, 4, 3, 1, 1);
    for (let i = 0; i < m.length; i++) m[i] = silu(m[i]);
    m = this.res2dBlockCpu("clone.ref2d.mid1", m, F4, T, c4, pack.cSpk);

    // mid_xattn
    const mQ = new Float32Array(T * c4);
    for (let f = 0; f < F4; f++) {
      for (let t = 0; t < T; t++) {
        const sOff = (f * T + t) * c4;
        const dOff = t * c4;
        for (let c = 0; c < c4; c++) mQ[dOff + c] += m[sOff + c];
      }
    }
    for (let i = 0; i < mQ.length; i++) mQ[i] /= F4;
    const mCtx = this.mhaBlock("clone.ref2d.mid_xattn", mQ, pack.rTot, T, Mref, c4, dRef, 256, false);
    for (let f = 0; f < F4; f++) {
      for (let t = 0; t < T; t++) {
        const dOff = (f * T + t) * c4;
        const sOff = t * c4;
        for (let c = 0; c < c4; c++) m[dOff + c] += mCtx[sOff + c];
      }
    }
    m = this.res2dBlockCpu("clone.ref2d.mid2", m, F4, T, c4, pack.cSpk);

    let d3 = this.conv2dRectCpu("clone.ref2d.dec3", this.upsampleConcatF(m, e3, F4, F3, T, c4, c3), F3, T, c4 + c3, 1, 3, 3, 1, 1);
    for (let i = 0; i < d3.length; i++) d3[i] = silu(d3[i]);
    d3 = this.res2dBlockCpu("clone.ref2d.dblk3", d3, F3, T, c3, pack.cSpk);

    let d2 = this.conv2dRectCpu("clone.ref2d.dec2", this.upsampleConcatF(d3, e2, F3, F2, T, c3, c2), F2, T, c3 + c2, 1, 3, 3, 1, 1);
    for (let i = 0; i < d2.length; i++) d2[i] = silu(d2[i]);
    d2 = this.res2dBlockCpu("clone.ref2d.dblk2", d2, F2, T, c2, pack.cSpk);

    let d1 = this.conv2dRectCpu("clone.ref2d.dec1", this.upsampleConcatF(d2, e1, F2, F1, T, c2, c1), F1, T, c2 + c1, 1, 3, 3, 1, 1);
    for (let i = 0; i < d1.length; i++) d1[i] = silu(d1[i]);
    d1 = this.res2dBlockCpu("clone.ref2d.dblk1", d1, F1, T, c1, pack.cSpk);

    const outGn = this.groupNorm2dCpu("clone.ref2d.out_gn", d1, F1, T, c1, undefined, true);
    const rawFT5 = this.conv2dRectCpu("clone.ref2d.out_conv", outGn, F1, T, c1, 1, 3, 3, 1, 1);

    const phaseGateVal = getP32Slice(this.parsed, "clone.phase_gate")[0];
    const sRef = applyRefiner2DOut(
      sMidRe, sMidIm, rawFT5, refEnvGate, frRms, voicW, lmTot, this.freqs24, T, bassCap, phaseGateVal,
    );

    const sOut = applyHNAspiration24k(
      sRef.re, sRef.im, hn, f0Hz, voicW, this.B64, this.aspHp!, this.freqs24, T,
    );
    const yStft = istft24k(sOut.re, sOut.im, T, L24);

    // SpkWaveGlottalHead24k on CPU
    const tdC = arch.waveTdC ?? 80;
    const dils = arch.waveDils ?? [1, 2, 4, 8, 16, 32];
    const col = new Float32Array(L24 * 14);
    const wPre = new Float32Array(L24);
    for (let i = 0; i < L24; i++) wPre[i] = yStft[i] - 0.95 * (i > 0 ? yStft[i - 1] : 0);
    for (let t = 0; t < L24; t++) {
      for (let ki = 0; ki < 7; ki++) {
        const st = t + ki - 3;
        if (st >= 0 && st < L24) {
          col[t * 14 + ki * 2] = yStft[st];
          col[t * 14 + ki * 2 + 1] = wPre[st];
        }
      }
    }
    const ht = this.linear("clone.wave.td_in", col, L24);
    for (let i = 0; i < ht.length; i++) ht[i] = silu(ht[i]);
    const sk = new Float32Array(L24 * tdC);
    for (let li = 0; li < dils.length; li++) {
      const u = this.dwConv1d(`clone.wave.td_dw.${li}`, ht, L24, tdC, 5, dils[li]);
      const film = this.linear(`clone.wave.td_film.${li}`, pack.cSpk, 1);
      for (let t = 0; t < L24; t++) {
        const off = t * tdC;
        for (let c = 0; c < tdC; c++) u[off + c] = u[off + c] * (1.0 + 0.5 * Math.tanh(film[c])) + 0.5 * film[tdC + c];
      }
      const fg = this.linear(`clone.wave.td_fg.${li}`, u, L24);
      const z = new Float32Array(L24 * tdC);
      for (let t = 0; t < L24; t++) {
        for (let c = 0; c < tdC; c++) z[t * tdC + c] = Math.tanh(fg[t * 2 * tdC + c]) * sigmoid(fg[t * 2 * tdC + tdC + c]);
      }
      const res = this.linear(`clone.wave.td_res.${li}`, z, L24);
      const skD = this.linear(`clone.wave.td_sk.${li}`, z, L24);
      for (let i = 0; i < ht.length; i++) {
        ht[i] += 0.5 * res[i];
        sk[i] += skD[i];
      }
    }
    const invSq = 1.0 / Math.sqrt(dils.length);
    for (let i = 0; i < sk.length; i++) sk[i] = silu(sk[i] * invSq);
    const o1 = this.linear("clone.wave.td_o1", sk, L24);
    for (let i = 0; i < o1.length; i++) o1[i] = silu(o1[i]);
    const tdRaw = this.linear("clone.wave.td_o2", o1, L24);

    const prefixSq = new Float64Array(L24 + 385);
    for (let i = 0; i < L24 + 384; i++) {
      let src = i - 192;
      if (src < 0) src = -src;
      else if (src >= L24) src = 2 * L24 - 2 - src;
      src = Math.max(0, Math.min(L24 - 1, src));
      prefixSq[i + 1] = prefixSq[i] + yStft[src] * yStft[src];
    }
    const y24Out = new Float32Array(L24);
    const inv022 = 1.0 / 0.22;
    for (let i = 0; i < L24; i++) {
      const gate = Math.min(1.0, Math.sqrt((prefixSq[i + 385] - prefixSq[i]) / 385.0 + 1e-10) / 0.008);
      y24Out[i] = yStft[i] + gate * (0.22 * Math.tanh(tdRaw[i] * inv022));
    }

    const yC48 = resample24To48(y24Out, L48);
    let out48: Float32Array = new Float32Array(L48);
    for (let i = 0; i < L48; i++) {
      const v = yC48[i] + yBHi[i];
      out48[i] = v > 0.99 ? 0.99 : v < -0.99 ? -0.99 : v;
    }
    if (arch.sub260RatioCap > 0) out48 = capSub260Ratio(out48, wav48, SR48, arch.sub260RatioCap);
    return out48;
  }
}
