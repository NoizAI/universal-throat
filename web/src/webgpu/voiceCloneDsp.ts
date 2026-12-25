/**
 * Pure TypeScript DSP primitives for 100% browser-side Voice Cloning (`CHVC0001`),
 * mirroring `tools/voice-clone/chcv8_clone_runtime.py` and `distill_browser_encoder.py`:
 *   - Radix-2 real/complex FFT & iFFT (512 / 1024 / 2048 / arbitrary pow2)
 *   - Kaiser-windowed polyphase resampling (48<->24 kHz, arbitrary SR -> 16 kHz)
 *   - Active-RMS normalization, silence trimming, 24 kHz autocorrelation F0 tracker
 *   - 16 kHz 50 Hz 64-band ERB feature extraction (`extractBrowserSpec64_50hz`)
 *   - 24 kHz STFT/iSTFT (`N_FFT=1024, HOP=256, WIN=1024`, center=True reflect pad)
 *   - `buildFeat159FromS24`, `computeSmoothCepstralEnv24k`, `minPhase24k`,
 *     `applyMonotonicFormantWarp24k`, `capSub260Ratio`
 */

export const SR16 = 16000;
export const SR24 = 24000;
export const SR48 = 48000;
export const N_FFT16 = 1024;
export const WIN16 = 512;
export const HOP16 = 128;
export const HOP_ENC16 = 320;
export const N_FFT24 = 1024;
export const WIN24_VOC = 1024;
export const HOP24_VOC = 256;
export const NB_FEAT = 64;
export const EMA_TAU_S = 0.25;
export const MAX_ENC_FRAMES = 300;
export const MAX_REF_PER_CLIP = 80;
export const MAX_REF_TOTAL = 256;

// ── Cached radix-2 FFT twiddles & bit-reversal tables ─────────────────────────
interface FftPlan {
  n: number;
  rev: Uint32Array;
  cos: Float32Array;
  sin: Float32Array;
}

const fftPlans = new Map<number, FftPlan>();

function getFftPlan(n: number): FftPlan {
  let p = fftPlans.get(n);
  if (p) return p;
  const bits = Math.round(Math.log2(n));
  if ((1 << bits) !== n) throw new Error(`FFT size must be power of 2, got ${n}`);
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>>= 1;
    }
    rev[i] = r;
  }
  const half = n >>> 1;
  const cos = new Float32Array(half);
  const sin = new Float32Array(half);
  const angStep = (-2 * Math.PI) / n;
  for (let k = 0; k < half; k++) {
    const a = angStep * k;
    cos[k] = Math.cos(a);
    sin[k] = Math.sin(a);
  }
  p = { n, rev, cos, sin };
  fftPlans.set(n, p);
  return p;
}

/** In-place radix-2 Cooley-Tukey complex FFT (inverse=true scales by 1/N). */
export function fftComplexInPlace(re: Float32Array, im: Float32Array, inverse = false): void {
  const n = re.length;
  const { rev, cos, sin } = getFftPlan(n);
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  const sinSign = inverse ? -1 : 1;
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >>> 1;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      let twIdx = 0;
      for (let j = 0; j < half; j++) {
        const wr = cos[twIdx];
        const wi = sinSign * sin[twIdx];
        twIdx += step;
        const k = i + j;
        const l = k + half;
        const tr = wr * re[l] - wi * im[l];
        const ti = wr * im[l] + wi * re[l];
        re[l] = re[k] - tr;
        im[l] = im[k] - ti;
        re[k] += tr;
        im[k] += ti;
      }
    }
  }
  if (inverse) {
    const inv = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= inv;
      im[i] *= inv;
    }
  }
}

/** Real-to-complex FFT -> outputs length N/2 + 1 into outRe, outIm. */
export function rfft(
  input: Float32Array,
  n: number,
  outRe: Float32Array,
  outIm: Float32Array,
  tmpRe: Float32Array,
  tmpIm: Float32Array,
): void {
  const len = Math.min(input.length, n);
  for (let i = 0; i < len; i++) tmpRe[i] = input[i];
  tmpRe.fill(0, len, n);
  tmpIm.fill(0, 0, n);
  fftComplexInPlace(tmpRe, tmpIm, false);
  const bins = (n >>> 1) + 1;
  for (let k = 0; k < bins; k++) {
    outRe[k] = tmpRe[k];
    outIm[k] = tmpIm[k];
  }
}

/** Complex conjugate-symmetric spectrum [N/2+1] -> real time signal [N]. */
export function irfft(
  inRe: Float32Array,
  inIm: Float32Array,
  n: number,
  out: Float32Array,
  tmpRe: Float32Array,
  tmpIm: Float32Array,
): void {
  const half = n >>> 1;
  tmpRe[0] = inRe[0];
  tmpIm[0] = 0;
  tmpRe[half] = inRe[half];
  tmpIm[half] = 0;
  for (let k = 1; k < half; k++) {
    tmpRe[k] = inRe[k];
    tmpIm[k] = inIm[k];
    tmpRe[n - k] = inRe[k];
    tmpIm[n - k] = -inIm[k];
  }
  fftComplexInPlace(tmpRe, tmpIm, true);
  for (let i = 0; i < n; i++) out[i] = tmpRe[i];
}

// ── Windows & Kaiser FIR Resampling ───────────────────────────────────────────
let _hann24: Float32Array | null = null;
export function getHann24(): Float32Array {
  if (!_hann24) {
    _hann24 = new Float32Array(WIN24_VOC);
    for (let i = 0; i < WIN24_VOC; i++) {
      _hann24[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / WIN24_VOC));
    }
  }
  return _hann24;
}

let _win16: Float32Array | null = null;
export function getSinWin16(): Float32Array {
  if (!_win16) {
    _win16 = new Float32Array(WIN16);
    for (let i = 0; i < WIN16; i++) {
      _win16[i] = Math.sin((Math.PI * (i + 0.5)) / WIN16);
    }
  }
  return _win16;
}

function besselI0(x: number): number {
  let sum = 1.0;
  let term = 1.0;
  const x2 = 0.25 * x * x;
  for (let k = 1; k <= 20; k++) {
    term *= x2 / (k * k);
    sum += term;
    if (term < 1e-12 * sum) break;
  }
  return sum;
}

function buildKaiserLowpass(numTaps: number, cutoffNorm: number, beta = 5.0): Float32Array {
  // cutoffNorm in (0, 1) where 1 = Nyquist (0.5 * fs)
  const h = new Float32Array(numTaps);
  const mid = (numTaps - 1) / 2;
  const i0b = besselI0(beta);
  let sum = 0;
  for (let i = 0; i < numTaps; i++) {
    const n = i - mid;
    const sinc = Math.abs(n) < 1e-12 ? cutoffNorm : Math.sin(Math.PI * cutoffNorm * n) / (Math.PI * n);
    const r = (2 * i) / (numTaps - 1) - 1;
    const w = besselI0(beta * Math.sqrt(Math.max(0, 1 - r * r))) / i0b;
    h[i] = sinc * w;
    sum += h[i];
  }
  for (let i = 0; i < numTaps; i++) h[i] /= sum;
  return h;
}

const _lpHalf = buildKaiserLowpass(49, 0.5, 5.0);

/** Decimate 48 kHz -> 24 kHz with zero-phase 49-tap Kaiser lowpass (matches scipy resample_poly(x, 1, 2)). */
export function resample48To24(x48: Float32Array): Float32Array {
  const nIn = x48.length;
  const nOut = Math.ceil(nIn / 2);
  const out = new Float32Array(nOut);
  const half = (_lpHalf.length - 1) >>> 1;
  for (let i = 0; i < nOut; i++) {
    const center = i * 2;
    let acc = 0;
    for (let k = 0; k < _lpHalf.length; k++) {
      const idx = center + k - half;
      if (idx >= 0 && idx < nIn) acc += x48[idx] * _lpHalf[k];
    }
    out[i] = acc;
  }
  return out;
}

/** Upsample 24 kHz -> 48 kHz with zero-phase 49-tap Kaiser lowpass (matches scipy resample_poly(x, 2, 1)). */
export function resample24To48(x24: Float32Array, outLen?: number): Float32Array {
  const nIn = x24.length;
  const nOut = outLen ?? nIn * 2;
  const out = new Float32Array(nOut);
  const half = (_lpHalf.length - 1) >>> 1;
  for (let i = 0; i < nOut; i++) {
    let acc = 0;
    // Only indices where (i + k - half) is even have non-zero zero-stuffed input
    const parity = (i - half) & 1;
    for (let k = parity; k < _lpHalf.length; k += 2) {
      const idx = (i + k - half) >> 1;
      if (idx >= 0 && idx < nIn) acc += x24[idx] * _lpHalf[k];
    }
    out[i] = 2 * acc;
  }
  return out;
}

/** Bandlimited Kaiser-sinc resampler from arbitrary sample rate -> targetSr (used for 16 kHz / 24 kHz enrollment). */
export function resampleAudio(x: Float32Array, srIn: number, srOut: number): Float32Array {
  if (srIn === srOut) return x.slice();
  if (srIn === 48000 && srOut === 24000) return resample48To24(x);
  if (srIn === 24000 && srOut === 48000) return resample24To48(x);
  const ratio = srOut / srIn;
  const nOut = Math.max(1, Math.round(x.length * ratio));
  const out = new Float32Array(nOut);
  const cutoff = Math.min(1.0, ratio) * 0.96;
  const halfLobes = 12;
  const radius = halfLobes / cutoff;
  const beta = 5.0;
  const i0b = besselI0(beta);
  const nIn = x.length;
  for (let i = 0; i < nOut; i++) {
    const pos = i / ratio;
    const j0 = Math.max(0, Math.ceil(pos - radius));
    const j1 = Math.min(nIn - 1, Math.floor(pos + radius));
    let acc = 0;
    let wSum = 0;
    for (let j = j0; j <= j1; j++) {
      const d = pos - j;
      const u = d / radius;
      const win = besselI0(beta * Math.sqrt(Math.max(0, 1 - u * u))) / i0b;
      const xArg = Math.PI * cutoff * d;
      const sinc = Math.abs(xArg) < 1e-9 ? 1.0 : Math.sin(xArg) / xArg;
      const w = sinc * win;
      acc += x[j] * w;
      wSum += w;
    }
    out[i] = wSum > 1e-8 ? acc / wSum : 0;
  }
  return out;
}

// ── Active RMS normalization & silence trimming ───────────────────────────────
function percentile(vals: Float32Array, p: number): number {
  if (vals.length === 0) return 0;
  const sorted = Float32Array.from(vals).sort();
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(sorted.length - 1, lo + 1);
  return sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
}

export function activeRmsNormalize(xIn: Float32Array, sr: number, targetDbfs = -23.0): Float32Array {
  const n = xIn.length;
  if (n === 0) return new Float32Array(0);
  let mean = 0;
  for (let i = 0; i < n; i++) mean += xIn[i];
  mean /= n;
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = xIn[i] - mean;

  const hop = Math.max(1, Math.round(sr * 0.01));
  const win = hop * 2;
  let rms = 0;
  if (n >= win) {
    const nFr = 1 + Math.floor((n - win) / hop);
    const frRms = new Float32Array(nFr);
    for (let f = 0; f < nFr; f++) {
      let s = 0;
      const base = f * hop;
      for (let k = 0; k < win; k++) {
        const v = x[base + k];
        s += v * v;
      }
      frRms[f] = Math.sqrt(s / win + 1e-12);
    }
    const thr = percentile(frRms, 98) * Math.pow(10, -28 / 20);
    const diff = new Int32Array(n + 1);
    let anyAct = false;
    for (let f = 0; f < nFr; f++) {
      if (frRms[f] >= thr) {
        anyAct = true;
        diff[f * hop] += 1;
        diff[Math.min(n, f * hop + win)] -= 1;
      }
    }
    if (anyAct) {
      let cur = 0;
      let s2 = 0;
      let cnt = 0;
      for (let i = 0; i < n; i++) {
        cur += diff[i];
        if (cur > 0) {
          s2 += x[i] * x[i];
          cnt++;
        }
      }
      rms = cnt > 0 ? Math.sqrt(s2 / cnt + 1e-12) : 0;
    }
  }
  if (rms < 1e-7) {
    let s2 = 0;
    for (let i = 0; i < n; i++) s2 += x[i] * x[i];
    rms = Math.sqrt(s2 / n + 1e-12);
  }
  if (rms < 1e-7) return x;
  const gain = Math.pow(10, targetDbfs / 20) / rms;
  for (let i = 0; i < n; i++) {
    const v = x[i] * gain;
    x[i] = v > 0.99 ? 0.99 : v < -0.99 ? -0.99 : v;
  }
  return x;
}

// ── Autocorrelation F0 estimator (24 kHz) ─────────────────────────────────────
export function estimateF0Autocorr24k(y24: Float32Array, nFrames: number, f0Prior: number): Float32Array {
  const win = 960;
  const padL = win >>> 1;
  const needLen = Math.max((nFrames - 1) * HOP24_VOC + win, y24.length + win);
  const yPad = new Float32Array(needLen);
  yPad.set(y24, padL);

  const nfft = 2048;
  const bins = (nfft >>> 1) + 1;
  const frame = new Float32Array(win);
  const specRe = new Float32Array(bins);
  const specIm = new Float32Array(bins);
  const pwrRe = new Float32Array(bins);
  const pwrIm = new Float32Array(bins);
  const ac = new Float32Array(nfft);
  const tmpRe = new Float32Array(nfft);
  const tmpIm = new Float32Array(nfft);

  const loHz = Math.max(55.0, f0Prior * 0.52);
  const hiHz = Math.min(440.0, f0Prior * 1.85);
  const lagMin = Math.max(48, Math.floor(SR24 / hiHz));
  const lagMax = Math.min(440, Math.floor(SR24 / loHz));

  const out = new Float32Array(nFrames);
  for (let t = 0; t < nFrames; t++) {
    const base = t * HOP24_VOC;
    let m = 0;
    for (let i = 0; i < win; i++) m += yPad[base + i];
    m /= win;
    let e0 = 0;
    for (let i = 0; i < win; i++) {
      const v = yPad[base + i] - m;
      frame[i] = v;
      e0 += v * v;
    }
    if (e0 < 1e-5) {
      out[t] = 0;
      continue;
    }
    rfft(frame, nfft, specRe, specIm, tmpRe, tmpIm);
    for (let k = 0; k < bins; k++) {
      pwrRe[k] = specRe[k] * specRe[k] + specIm[k] * specIm[k];
      pwrIm[k] = 0;
    }
    irfft(pwrRe, pwrIm, nfft, ac, tmpRe, tmpIm);
    let bestVal = -1e9;
    let bestLag = lagMin;
    for (let lag = lagMin; lag <= lagMax; lag++) {
      const v = ac[lag] / e0;
      if (v > bestVal) {
        bestVal = v;
        bestLag = lag;
      }
    }
    out[t] = bestVal > 0.28 ? SR24 / bestLag : 0;
  }
  return out;
}

export function estimateMedianF0Hz(wav16: Float32Array): number {
  const y24 = resampleAudio(wav16, SR16, SR24);
  const nFr = Math.max(1, Math.floor(y24.length / HOP24_VOC));
  const f0 = estimateF0Autocorr24k(y24, nFr, 155.0);
  const voiced: number[] = [];
  for (let i = 0; i < f0.length; i++) {
    if (f0[i] > 55.0) voiced.push(f0[i]);
  }
  if (voiced.length < 3) return 150.0;
  voiced.sort((a, b) => a - b);
  const med = voiced[voiced.length >>> 1];
  return Math.max(70.0, Math.min(320.0, med));
}

// ── 16 kHz 50 Hz 64-band ERB extraction for BrowserSpeakerEncoder ─────────────
export function extractBrowserSpec64_50hz(
  x16: Float32Array,
  wAna64_16: Float32Array, // [64, 513] row-major
): { spec64: Float32Array; tLen: number; actIdx: Int32Array } {
  const win = getSinWin16();
  const padL = WIN16 - HOP_ENC16;
  const xPad = new Float32Array(padL + x16.length + WIN16);
  xPad.set(x16, padL);
  const nF = Math.max(1, Math.floor((xPad.length - WIN16) / HOP_ENC16) + 1);

  const bins = (N_FFT16 >>> 1) + 1; // 513
  const frame = new Float32Array(WIN16);
  const re = new Float32Array(bins);
  const im = new Float32Array(bins);
  const pwr = new Float32Array(bins);
  const tmpRe = new Float32Array(N_FFT16);
  const tmpIm = new Float32Array(N_FFT16);

  const logB = new Float32Array(nF * NB_FEAT); // [nF, 64]
  const en = new Float32Array(nF);

  for (let t = 0; t < nF; t++) {
    const base = t * HOP_ENC16;
    for (let i = 0; i < WIN16; i++) frame[i] = xPad[base + i] * win[i];
    rfft(frame, N_FFT16, re, im, tmpRe, tmpIm);
    for (let k = 0; k < bins; k++) pwr[k] = re[k] * re[k] + im[k] * im[k];

    let sumDb = 0;
    const rowOff = t * NB_FEAT;
    for (let b = 0; b < NB_FEAT; b++) {
      const wOff = b * bins;
      let acc = 0;
      for (let k = 0; k < bins; k++) acc += wAna64_16[wOff + k] * pwr[k];
      const db = 10.0 * Math.log10(acc > 1e-8 ? acc : 1e-8);
      logB[rowOff + b] = db;
      sumDb += db;
    }
    en[t] = sumDb / NB_FEAT;
  }

  const pkDb = percentile(en, 92);
  let act: number[] = [];
  for (let t = 0; t < nF; t++) if (en[t] >= pkDb - 26.0) act.push(t);
  if (act.length < Math.min(12, nF)) {
    const p35 = percentile(en, 35);
    act = [];
    for (let t = 0; t < nF; t++) if (en[t] >= p35) act.push(t);
  }
  if (act.length === 0) {
    for (let t = 0; t < nF; t++) act.push(t);
  }

  let i0 = act[0];
  let i1 = act[act.length - 1] + 1;
  if (i1 - i0 > MAX_ENC_FRAMES) {
    const mid = (i0 + i1) >>> 1;
    i0 = Math.max(0, mid - (MAX_ENC_FRAMES >>> 1));
    i1 = Math.min(nF, i0 + MAX_ENC_FRAMES);
  }
  const tLen = i1 - i0;
  const subEn = en.subarray(i0, i1);
  const subPk = percentile(subEn, 92);
  let subAct: number[] = [];
  for (let t = 0; t < tLen; t++) if (subEn[t] >= subPk - 26.0) subAct.push(t);
  if (subAct.length < Math.min(12, tLen)) {
    const p35 = percentile(subEn, 35);
    subAct = [];
    for (let t = 0; t < tLen; t++) if (subEn[t] >= p35) subAct.push(t);
  }
  if (subAct.length === 0) {
    for (let t = 0; t < tLen; t++) subAct.push(t);
  }

  let uttMean = 0;
  for (const idx of subAct) uttMean += subEn[idx];
  uttMean /= subAct.length;

  const spec64 = new Float32Array(tLen * NB_FEAT);
  for (let t = 0; t < tLen; t++) {
    const srcOff = (i0 + t) * NB_FEAT;
    const dstOff = t * NB_FEAT;
    for (let b = 0; b < NB_FEAT; b++) {
      let v = (logB[srcOff + b] - uttMean) / 10.0;
      if (v < -4.0) v = -4.0;
      else if (v > 3.0) v = 3.0;
      spec64[dstOff + b] = v;
    }
  }

  let actIdx: Int32Array;
  if (subAct.length > MAX_REF_PER_CLIP) {
    actIdx = new Int32Array(MAX_REF_PER_CLIP);
    for (let i = 0; i < MAX_REF_PER_CLIP; i++) {
      const pos = Math.round((i * (subAct.length - 1)) / (MAX_REF_PER_CLIP - 1));
      actIdx[i] = subAct[pos];
    }
  } else {
    actIdx = Int32Array.from(subAct);
  }
  return { spec64, tLen, actIdx };
}

/** Build [tLen, 192] = concat([spec64, rel64, delta_spec64]). */
export function buildEncFeat192(spec64: Float32Array, tLen: number): Float32Array {
  const out = new Float32Array(tLen * 192);
  for (let t = 0; t < tLen; t++) {
    const sOff = t * 64;
    const oOff = t * 192;
    let m = 0;
    for (let b = 0; b < 64; b++) m += spec64[sOff + b];
    m /= 64;
    for (let b = 0; b < 64; b++) {
      const v = spec64[sOff + b];
      out[oOff + b] = v;
      out[oOff + 64 + b] = v - m;
      if (t > 0) {
        let d = v - spec64[sOff - 64 + b];
        if (d < -2.5) d = -2.5;
        else if (d > 2.5) d = 2.5;
        out[oOff + 128 + b] = d;
      }
    }
  }
  return out;
}

// ── 24 kHz STFT / iSTFT (exact PyTorch center=True reflect pad) ───────────────
function reflectIndex(idx: number, len: number): number {
  if (len <= 1) return 0;
  let i = idx;
  while (i < 0 || i >= len) {
    if (i < 0) i = -i;
    if (i >= len) i = 2 * len - 2 - i;
  }
  return i;
}

export interface Stft24Result {
  re: Float32Array; // [T, 513]
  im: Float32Array; // [T, 513]
  tLen: number;
  bins: number;
}

export function stft24k(y24: Float32Array): Stft24Result {
  const win = getHann24();
  const pad = N_FFT24 >>> 1; // 512
  const nPad = y24.length + 2 * pad;
  const tLen = Math.floor((nPad - N_FFT24) / HOP24_VOC) + 1;
  const bins = (N_FFT24 >>> 1) + 1; // 513

  const re = new Float32Array(tLen * bins);
  const im = new Float32Array(tLen * bins);
  const frame = new Float32Array(N_FFT24);
  const fRe = new Float32Array(bins);
  const fIm = new Float32Array(bins);
  const tmpRe = new Float32Array(N_FFT24);
  const tmpIm = new Float32Array(N_FFT24);

  for (let t = 0; t < tLen; t++) {
    const start = t * HOP24_VOC - pad;
    for (let i = 0; i < N_FFT24; i++) {
      const idx = reflectIndex(start + i, y24.length);
      frame[i] = y24[idx] * win[i];
    }
    rfft(frame, N_FFT24, fRe, fIm, tmpRe, tmpIm);
    re.set(fRe, t * bins);
    im.set(fIm, t * bins);
  }
  return { re, im, tLen, bins };
}

export function istft24k(re: Float32Array, im: Float32Array, tLen: number, length: number): Float32Array {
  const win = getHann24();
  const pad = N_FFT24 >>> 1;
  const bins = (N_FFT24 >>> 1) + 1;
  const outPadLen = (tLen - 1) * HOP24_VOC + N_FFT24;
  const outPad = new Float32Array(outPadLen);
  const wSum = new Float32Array(outPadLen);

  const fRe = new Float32Array(bins);
  const fIm = new Float32Array(bins);
  const frame = new Float32Array(N_FFT24);
  const tmpRe = new Float32Array(N_FFT24);
  const tmpIm = new Float32Array(N_FFT24);

  for (let t = 0; t < tLen; t++) {
    const off = t * bins;
    for (let k = 0; k < bins; k++) {
      fRe[k] = re[off + k];
      fIm[k] = k === 0 || k === bins - 1 ? 0 : im[off + k];
    }
    irfft(fRe, fIm, N_FFT24, frame, tmpRe, tmpIm);
    const base = t * HOP24_VOC;
    for (let i = 0; i < N_FFT24; i++) {
      const w = win[i];
      outPad[base + i] += frame[i] * w;
      wSum[base + i] += w * w;
    }
  }
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const idx = i + pad;
    const denom = wSum[idx];
    out[i] = denom > 1e-8 ? outPad[idx] / denom : 0;
  }
  return out;
}

// ── Feature & spectral helpers for VocosSTFTClone24k / StudioPolish24k ────────
export function buildFeat159FromS24(
  sRe: Float32Array,
  sIm: Float32Array,
  tLen: number,
  wAna64_24: Float32Array, // [64, 513]
): { feat159: Float32Array; voicAc: Float32Array } {
  const bins = 513;
  const logE = new Float32Array(tLen * NB_FEAT);
  const totE = new Float32Array(tLen);
  const pwr = new Float32Array(bins);

  for (let t = 0; t < tLen; t++) {
    const sOff = t * bins;
    for (let k = 0; k < bins; k++) {
      const r = sRe[sOff + k];
      const im = sIm[sOff + k];
      pwr[k] = r * r + im * im;
    }
    let bpMean = 0;
    const lOff = t * NB_FEAT;
    for (let b = 0; b < NB_FEAT; b++) {
      const wOff = b * bins;
      let acc = 0;
      for (let k = 0; k < bins; k++) acc += pwr[k] * wAna64_24[wOff + k];
      bpMean += acc;
      logE[lOff + b] = 10.0 * Math.log10(acc > 1e-8 ? acc : 1e-8);
    }
    bpMean /= NB_FEAT;
    totE[t] = 10.0 * Math.log10(bpMean > 1e-8 ? bpMean : 1e-8);
  }

  const a = Math.exp(-10.667e-3 / EMA_TAU_S);
  const runTot = new Float32Array(tLen);
  let cur = totE[0];
  for (let t = 0; t < tLen; t++) {
    cur = a * cur + (1 - a) * totE[t];
    runTot[t] = cur;
  }

  const feat159 = new Float32Array(tLen * 159);
  const voicAc = new Float32Array(tLen);
  const relPrev = new Float32Array(NB_FEAT);
  let relTotPrev = 0;

  const iLo = Math.floor(NB_FEAT / 3);
  const iHi = Math.floor((2 * NB_FEAT) / 3);
  const iM0 = Math.floor(NB_FEAT / 12);
  const iM1 = iM0 + Math.floor(NB_FEAT / 3);
  const iVh = Math.floor((17 * NB_FEAT + 12) / 24);

  for (let t = 0; t < tLen; t++) {
    const fOff = t * 159;
    const lOff = t * NB_FEAT;
    const rt = runTot[t];
    for (let b = 0; b < NB_FEAT; b++) {
      let rv = (logE[lOff + b] - rt) / 15.0;
      if (rv < -3.0) rv = -3.0;
      else if (rv > 1.8) rv = 1.8;
      feat159[fOff + b] = rv;
      if (t > 0) {
        let dv = rv - relPrev[b];
        if (dv < -2.5) dv = -2.5;
        else if (dv > 2.5) dv = 2.5;
        feat159[fOff + 64 + b] = dv;
      }
      relPrev[b] = rv;
    }
    let relTot = (totE[t] - rt) / 15.0;
    if (relTot < -2.5) relTot = -2.5;
    else if (relTot > 1.5) relTot = 1.5;
    feat159[fOff + 128] = relTot;
    if (t > 0) {
      let dt = relTot - relTotPrev;
      if (dt < -2.5) dt = -2.5;
      else if (dt > 2.5) dt = 2.5;
      feat159[fOff + 129] = dt;
    }
    relTotPrev = relTot;

    let mHi = 0;
    for (let b = iHi; b < NB_FEAT; b++) mHi += feat159[fOff + b];
    mHi /= NB_FEAT - iHi;
    let mLo = 0;
    for (let b = 0; b < iLo; b++) mLo += feat159[fOff + b];
    mLo /= iLo;
    feat159[fOff + 130] = mHi - mLo;

    let mMid = 0;
    for (let b = iM0; b < iM1; b++) mMid += feat159[fOff + b];
    mMid /= iM1 - iM0;
    let mVh = 0;
    for (let b = iVh; b < NB_FEAT; b++) mVh += feat159[fOff + b];
    mVh /= NB_FEAT - iVh;
    const vFeat = mMid - mVh;
    feat159[fOff + 131] = vFeat;
    voicAc[t] = 1.0 / (1.0 + Math.exp(-(vFeat + 0.1) * 3.2));
    // [132..158] remain 0 (cd_zero)
  }
  return { feat159, voicAc };
}

export function computeSmoothCepstralEnv24k(
  sRe: Float32Array,
  sIm: Float32Array,
  tLen: number,
  lifterOrder = 34,
): Float32Array {
  const bins = 513;
  const mask = new Float32Array(N_FFT24);
  mask[0] = 1.0;
  for (let k = 1; k <= lifterOrder; k++) {
    const w = 0.5 * (1.0 + Math.cos((Math.PI * k) / (lifterOrder + 1)));
    mask[k] = w;
    mask[N_FFT24 - k] = w;
  }

  const out = new Float32Array(tLen * bins);
  const lmRe = new Float32Array(bins);
  const lmIm = new Float32Array(bins);
  const cep = new Float32Array(N_FFT24);
  const outRe = new Float32Array(bins);
  const outIm = new Float32Array(bins);
  const tmpRe = new Float32Array(N_FFT24);
  const tmpIm = new Float32Array(N_FFT24);

  for (let t = 0; t < tLen; t++) {
    const off = t * bins;
    for (let k = 0; k < bins; k++) {
      const r = sRe[off + k];
      const im = sIm[off + k];
      lmRe[k] = 0.5 * Math.log(r * r + im * im + 1e-10);
      lmIm[k] = 0;
    }
    irfft(lmRe, lmIm, N_FFT24, cep, tmpRe, tmpIm);
    for (let i = 0; i < N_FFT24; i++) cep[i] *= mask[i];
    rfft(cep, N_FFT24, outRe, outIm, tmpRe, tmpIm);
    out.set(outRe, off);
  }
  return out;
}

/** Complex min-phase transfer function exp(rfft(irfft(lm) * causal_mask)) applied frame-by-frame. */
export function computeMinPhase24k(
  lm: Float32Array, // [T, 513]
  tLen: number,
): { re: Float32Array; im: Float32Array } {
  const bins = 513;
  const outRe = new Float32Array(tLen * bins);
  const outIm = new Float32Array(tLen * bins);
  const lmRe = new Float32Array(bins);
  const lmIm = new Float32Array(bins);
  const cep = new Float32Array(N_FFT24);
  const cRe = new Float32Array(bins);
  const cIm = new Float32Array(bins);
  const tmpRe = new Float32Array(N_FFT24);
  const tmpIm = new Float32Array(N_FFT24);

  const half = N_FFT24 >>> 1;
  for (let t = 0; t < tLen; t++) {
    const off = t * bins;
    for (let k = 0; k < bins; k++) {
      lmRe[k] = lm[off + k];
      lmIm[k] = 0;
    }
    irfft(lmRe, lmIm, N_FFT24, cep, tmpRe, tmpIm);
    // w[0]=1, w[1..half-1]=2, w[half]=1, w[half+1..N-1]=0
    for (let i = 1; i < half; i++) cep[i] *= 2.0;
    cep.fill(0, half + 1, N_FFT24);
    rfft(cep, N_FFT24, cRe, cIm, tmpRe, tmpIm);
    for (let k = 0; k < bins; k++) {
      const mag = Math.exp(cRe[k]);
      outRe[off + k] = mag * Math.cos(cIm[k]);
      outIm[off + k] = mag * Math.sin(cIm[k]);
    }
  }
  return { re: outRe, im: outIm };
}

/** Smooth [T, C] along time with [0.25, 0.50, 0.25] reflect-padded kernel. */
export function smoothTime3(x: Float32Array, tLen: number, C: number): Float32Array {
  if (tLen < 3) return x.slice();
  const out = new Float32Array(tLen * C);
  for (let t = 0; t < tLen; t++) {
    const tm = t === 0 ? 1 : t - 1;
    const tp = t === tLen - 1 ? tLen - 2 : t + 1;
    const oOff = t * C;
    const mOff = tm * C;
    const pOff = tp * C;
    for (let c = 0; c < C; c++) {
      out[oOff + c] = 0.25 * x[mOff + c] + 0.5 * x[oOff + c] + 0.25 * x[pOff + c];
    }
  }
  return out;
}

/** Build [T, 129] = [le64, dle64, voicW] for ComplexSTFTPolisher24k, or [T, 130] = [le64, dle64, totE, dTot] for StudioPolish24k. */
export function buildPolisherFeat24k(
  sRe: Float32Array,
  sIm: Float32Array,
  tLen: number,
  wAna64_24: Float32Array,
  voicW?: Float32Array,
): { feat: Float32Array; actFr?: Float32Array } {
  const bins = 513;
  const outDim = voicW ? 129 : 130;
  const feat = new Float32Array(tLen * outDim);
  const actFr = voicW ? undefined : new Float32Array(tLen);
  const pwr = new Float32Array(bins);
  const lePrev = new Float32Array(64);

  for (let t = 0; t < tLen; t++) {
    const sOff = t * bins;
    for (let k = 0; k < bins; k++) {
      const r = sRe[sOff + k];
      const im = sIm[sOff + k];
      pwr[k] = r * r + im * im;
    }
    const fOff = t * outDim;
    let sumLe = 0;
    let sumDle = 0;
    for (let b = 0; b < 64; b++) {
      const wOff = b * bins;
      let acc = 0;
      for (let k = 0; k < bins; k++) acc += pwr[k] * wAna64_24[wOff + k];
      let le = (10.0 * Math.log10(acc > 1e-8 ? acc : 1e-8) + 40.0) / 20.0;
      if (le < -3.0) le = -3.0;
      else if (le > 2.5) le = 2.5;
      feat[fOff + b] = le;
      sumLe += le;
      let dle = 0;
      if (t > 0) {
        dle = le - lePrev[b];
        if (dle < -2.0) dle = -2.0;
        else if (dle > 2.0) dle = 2.0;
      }
      feat[fOff + 64 + b] = dle;
      sumDle += dle;
      lePrev[b] = le;
    }
    if (voicW) {
      feat[fOff + 128] = voicW[t];
    } else {
      const totE = sumLe / 64;
      const dTot = sumDle / 64;
      feat[fOff + 128] = totE;
      feat[fOff + 129] = dTot;
      actFr![t] = 1.0 / (1.0 + Math.exp(-(totE + 1.2) * 4.0));
    }
  }
  return { feat, actFr };
}

/** Zero-phase FFT sub-260 Hz ratio limiter (exact mirror of cap_sub260_ratio). */
export function capSub260Ratio(
  w48: Float32Array,
  base48: Float32Array,
  sr = SR48,
  capRatioMult = 0.85,
): Float32Array {
  const L = w48.length;
  let nfft = 1024;
  while (nfft < L) nfft <<= 1;
  const bins = (nfft >>> 1) + 1;
  const wRe = new Float32Array(bins);
  const wIm = new Float32Array(bins);
  const bRe = new Float32Array(bins);
  const bIm = new Float32Array(bins);
  const tmpRe = new Float32Array(nfft);
  const tmpIm = new Float32Array(nfft);

  rfft(w48, nfft, wRe, wIm, tmpRe, tmpIm);
  rfft(base48, nfft, bRe, bIm, tmpRe, tmpIm);

  let pLo = 0, pHi = 0, pbLo = 0, pbHi = 0;
  const df = sr / nfft;
  for (let k = 0; k < bins; k++) {
    const f = k * df;
    const pw = wRe[k] * wRe[k] + wIm[k] * wIm[k];
    const pb = bRe[k] * bRe[k] + bIm[k] * bIm[k];
    if (f >= 40 && f < 260) {
      pLo += pw;
      pbLo += pb;
    } else if (f >= 260 && f < 8000) {
      pHi += pw;
      pbHi += pb;
    }
  }
  const rC = pLo / (pHi + 1e-12);
  const rB = pbLo / (pbHi + 1e-12);
  const target = rB * capRatioMult;
  if (rC <= target) return w48;

  const gLo = Math.max(0.45, Math.sqrt(target / (rC + 1e-12)));
  for (let k = 0; k < bins; k++) {
    const f = k * df;
    let taper = (320.0 - f) / 100.0;
    if (taper < 0) taper = 0;
    else if (taper > 1) taper = 1;
    taper = 0.5 - 0.5 * Math.cos(Math.PI * taper);
    const gain = 1.0 + taper * (gLo - 1.0);
    wRe[k] *= gain;
    wIm[k] *= gain;
  }
  const outFull = new Float32Array(nfft);
  irfft(wRe, wIm, nfft, outFull, tmpRe, tmpIm);
  const out = new Float32Array(L);
  for (let i = 0; i < L; i++) {
    const v = outFull[i];
    out[i] = v > 0.99 ? 0.99 : v < -0.99 ? -0.99 : v;
  }
  return out;
}

/** Monotonic formant warp delta on log_env [T, 513] given wp24 [T, 24], B24 [24, 513], warpTaper5k [513]. */
export function applyMonotonicFormantWarp24k(
  logEnv: Float32Array,
  wp24: Float32Array,
  b24: Float32Array,
  warpTaper5k: Float32Array,
  tLen: number,
): Float32Array {
  const Fb = 513;
  const out = new Float32Array(tLen * Fb);
  const invFb1 = 1.0 / (Fb - 1);
  for (let t = 0; t < tLen; t++) {
    const eOff = t * Fb;
    const wOff = t * 24;
    for (let f = 0; f < Fb; f++) {
      let df = 0;
      for (let b = 0; b < 24; b++) df += wp24[wOff + b] * b24[b * Fb + f];
      df *= warpTaper5k[f];
      let src = f * invFb1 * (1.0 + df);
      if (src < 0) src = 0;
      else if (src > 1) src = 1;
      src *= Fb - 1;
      let i0 = Math.floor(src);
      if (i0 > Fb - 2) i0 = Fb - 2;
      const frac = src - i0;
      let delta = logEnv[eOff + i0] + frac * (logEnv[eOff + i0 + 1] - logEnv[eOff + i0]) - logEnv[eOff + f];
      if (delta < -0.9) delta = -0.9;
      else if (delta > 0.9) delta = 0.9;
      out[eOff + f] = delta;
    }
  }
  return out;
}

// ── ECAPA2 511-pt Log-Power STFT Preprocessing (exact mirror of torchaudio spectrogram) ──
let _ec2Cos: Float32Array | null = null;
let _ec2Sin: Float32Array | null = null;

function getEc2DftTables(): { cos: Float32Array; sin: Float32Array } {
  if (_ec2Cos && _ec2Sin) return { cos: _ec2Cos, sin: _ec2Sin };
  const bins = 256;
  const winLen = 400;
  const nfft = 511;
  const pleft = 55;
  const cos = new Float32Array(bins * winLen);
  const sin = new Float32Array(bins * winLen);
  const base = (-2 * Math.PI) / nfft;
  for (let k = 0; k < bins; k++) {
    const kBase = base * k;
    const rowOff = k * winLen;
    for (let j = 0; j < winLen; j++) {
      const a = kBase * (j + pleft);
      cos[rowOff + j] = Math.cos(a);
      sin[rowOff + j] = Math.sin(a);
    }
  }
  _ec2Cos = cos;
  _ec2Sin = sin;
  return { cos, sin };
}

/**
 * Exact mirror of `ECAPA2.pre_processing` (n_fft=511, hop=160, win=400, pleft=55,
 * center=True reflect pad 255, power=2, log(pwr+1e-6), frequency-wise mean subtraction).
 * Returns `[F=256, T]` row-major `Float32Array` (`index = f * T + t`).
 */
export function ecapa2Preprocess16k(
  x16: Float32Array,
  win400: Float32Array,
  maxSamples = 16000 * 4,
): { spec: Float32Array; tLen: number } {
  const x = x16.length > maxSamples ? x16.subarray(0, maxSamples) : x16;
  const nIn = x.length;
  const pad = 255;
  const nfft = 511;
  const hop = 160;
  const pleft = 55;
  const winLen = 400;
  const bins = 256;
  const tLen = Math.max(1, Math.floor((nIn + 2 * pad - nfft) / hop) + 1);

  const { cos, sin } = getEc2DftTables();
  const spec = new Float32Array(bins * tLen);
  const frame = new Float32Array(winLen);

  for (let t = 0; t < tLen; t++) {
    const start = t * hop - pad + pleft;
    for (let j = 0; j < winLen; j++) {
      const idx = reflectIndex(start + j, nIn);
      frame[j] = x[idx] * win400[j];
    }
    for (let k = 0; k < bins; k++) {
      const rowOff = k * winLen;
      let re = 0;
      let im = 0;
      for (let j = 0; j < winLen; j++) {
        const fv = frame[j];
        re += fv * cos[rowOff + j];
        im += fv * sin[rowOff + j];
      }
      spec[k * tLen + t] = Math.log(re * re + im * im + 1e-6);
    }
  }
  // Subtract time-mean per frequency bin
  for (let k = 0; k < bins; k++) {
    const off = k * tLen;
    let m = 0;
    for (let t = 0; t < tLen; t++) m += spec[off + t];
    m /= tLen;
    for (let t = 0; t < tLen; t++) spec[off + t] -= m;
  }
  return { spec, tLen };
}

// ── Gen 20 VocosSTFTApexV3 (`CHVC0003`) DSP helpers ───────────────────────────

/** Exact mirror of `compute_ltas64_16k_np`: mean-centered 64-ERB LTAS + sub-260 ratio + spectral tilt. */
export function computeLtas64_16k(
  x16In: Float32Array,
  wAna64_16: Float32Array, // [64, 513]
): { ltas64: Float32Array; r260: number; tilt: number } {
  let x16 = activeRmsNormalize(x16In, SR16);
  if (x16.length < WIN16) {
    const pad = new Float32Array(WIN16);
    pad.set(x16);
    x16 = pad;
  }
  const win = getSinWin16();
  const nF = Math.floor((x16.length - WIN16) / HOP16) + 1;
  const bins = (N_FFT16 >>> 1) + 1; // 513
  const frame = new Float32Array(WIN16);
  const re = new Float32Array(bins);
  const im = new Float32Array(bins);
  const tmpRe = new Float32Array(N_FFT16);
  const tmpIm = new Float32Array(N_FFT16);

  const pwrAll = new Float32Array(nF * bins);
  const leAll = new Float32Array(nF * NB_FEAT);
  const fe = new Float32Array(nF);
  let feMax = -1e30;

  for (let t = 0; t < nF; t++) {
    const base = t * HOP16;
    for (let i = 0; i < WIN16; i++) frame[i] = x16[base + i] * win[i];
    rfft(frame, N_FFT16, re, im, tmpRe, tmpIm);
    const pOff = t * bins;
    for (let k = 0; k < bins; k++) pwrAll[pOff + k] = re[k] * re[k] + im[k] * im[k];

    let sumDb = 0;
    const lOff = t * NB_FEAT;
    for (let b = 0; b < NB_FEAT; b++) {
      const wOff = b * bins;
      let acc = 0;
      for (let k = 0; k < bins; k++) acc += pwrAll[pOff + k] * wAna64_16[wOff + k];
      const db = 10.0 * Math.log10(acc > 1e-8 ? acc : 1e-8);
      leAll[lOff + b] = db;
      sumDb += db;
    }
    const fm = sumDb / NB_FEAT;
    fe[t] = fm;
    if (fm > feMax) feMax = fm;
  }

  const actIdx: number[] = [];
  for (let t = 0; t < nF; t++) if (fe[t] > feMax - 25.0) actIdx.push(t);
  if (actIdx.length === 0) for (let t = 0; t < nF; t++) actIdx.push(t);

  const m = new Float32Array(NB_FEAT);
  const pAct = new Float32Array(bins);
  const invAct = 1.0 / actIdx.length;
  for (const t of actIdx) {
    const lOff = t * NB_FEAT;
    for (let b = 0; b < NB_FEAT; b++) m[b] += leAll[lOff + b] * invAct;
    const pOff = t * bins;
    for (let k = 0; k < bins; k++) pAct[k] += pwrAll[pOff + k] * invAct;
  }
  let mMean = 0;
  for (let b = 0; b < NB_FEAT; b++) mMean += m[b];
  mMean /= NB_FEAT;

  const ltas64 = new Float32Array(NB_FEAT);
  for (let b = 0; b < NB_FEAT; b++) ltas64[b] = (m[b] - mMean) / 10.0;

  let pLo = 0;
  let pHi = 0;
  const df = SR16 / N_FFT16;
  for (let k = 0; k < bins; k++) {
    const f = k * df;
    if (f >= 40.0 && f < 260.0) pLo += pAct[k];
    else if (f >= 260.0 && f < 7500.0) pHi += pAct[k];
  }
  const r260 = pLo / (pHi + 1e-12);

  let hiM = 0;
  for (let b = 40; b < 64; b++) hiM += ltas64[b];
  hiM /= 24;
  let loM = 0;
  for (let b = 0; b < 20; b++) loM += ltas64[b];
  loM /= 20;
  return { ltas64, r260, tilt: hiM - loM };
}

/** Exact mirror of `apply_diffeo_formant_warp_24k` (strictly monotonic diffeomorphic formant warp). */
export function applyDiffeoFormantWarp24k(
  logEnv: Float32Array,     // [T, 513]
  wp32: Float32Array,       // [T, 32]
  b32: Float32Array,        // [32, 513]
  warpTaper7k5: Float32Array, // [513]
  tLen: number,
  maxLogSlope = 0.62,
): Float32Array {
  const Fb = 513;
  const out = new Float32Array(tLen * Fb);
  const cdf = new Float32Array(Fb);
  const invMax = 1.0 / maxLogSlope;
  for (let t = 0; t < tLen; t++) {
    const eOff = t * Fb;
    const wOff = t * 32;
    let run = 0;
    for (let f = 0; f < Fb; f++) {
      let s = 0;
      for (let b = 0; b < 32; b++) s += wp32[wOff + b] * b32[b * Fb + f];
      const logS = maxLogSlope * Math.tanh(s * invMax) * warpTaper7k5[f];
      run += Math.exp(logS);
      cdf[f] = run;
    }
    const cdf0 = cdf[0];
    const span = Math.max(cdf[Fb - 1] - cdf0, 1e-6);
    const scale = (Fb - 1) / span;
    for (let f = 0; f < Fb; f++) {
      const src = (cdf[f] - cdf0) * scale;
      let i0 = Math.floor(src);
      if (i0 < 0) i0 = 0;
      else if (i0 > Fb - 2) i0 = Fb - 2;
      const frac = src - i0;
      let delta = logEnv[eOff + i0] + frac * (logEnv[eOff + i0 + 1] - logEnv[eOff + i0]) - logEnv[eOff + f];
      if (delta < -1.35) delta = -1.35;
      else if (delta > 1.35) delta = 1.35;
      out[eOff + f] = delta;
    }
  }
  return out;
}

/** Build [F=513, T, C=7] input tensor for `ComplexBandRefiner24k` (exact mirror of Python `x_in`). */
export function buildRefiner2DFeat(
  sMidRe: Float32Array, // [T, 513]
  sMidIm: Float32Array, // [T, 513]
  f0Hz: Float32Array,   // [T]
  voicW: Float32Array,  // [T]
  freqs24: Float32Array, // [513]
  tLen: number,
): { featFT7: Float32Array; envGate: Float32Array; frRms: Float32Array } {
  const Fb = 513;
  const lmN = new Float32Array(tLen * Fb);
  const uRe = new Float32Array(tLen * Fb);
  const uIm = new Float32Array(tLen * Fb);
  const frRms = new Float32Array(tLen);
  const envGate = new Float32Array(tLen);

  for (let t = 0; t < tLen; t++) {
    const off = t * Fb;
    let sqSum = 0;
    for (let f = 0; f < Fb; f++) {
      const r = sMidRe[off + f];
      const im = sMidIm[off + f];
      const p2 = r * r + im * im;
      sqSum += p2;
      const mag = Math.sqrt(p2 + 1e-10);
      let l = (Math.log(mag) + 4.5) * 0.4;
      if (l < -3.5) l = -3.5;
      else if (l > 3.0) l = 3.0;
      lmN[off + f] = l;
      uRe[off + f] = r / mag;
      uIm[off + f] = im / mag;
    }
    const rms = Math.sqrt(sqSum / Fb + 1e-10);
    frRms[t] = rms;
    const g = rms / 0.015;
    envGate[t] = g > 1.0 ? 1.0 : g;
  }

  const featFT7 = new Float32Array(Fb * tLen * 7);
  for (let t = 0; t < tLen; t++) {
    const off = t * Fb;
    const prevOff = (t - 1) * Fb;
    const f0Safe = Math.max(55.0, Math.min(460.0, f0Hz[t]));
    const twoPiInvF0 = (2.0 * Math.PI) / f0Safe;
    const vw = voicW[t];
    for (let f = 0; f < Fb; f++) {
      const l = lmN[off + f];
      let dt = 0;
      let dCos = 0;
      let dSin = 0;
      if (t > 0) {
        dt = l - lmN[prevOff + f];
        if (dt < -2.5) dt = -2.5;
        else if (dt > 2.5) dt = 2.5;
        const r1 = uRe[off + f], i1 = uIm[off + f];
        const r0 = uRe[prevOff + f], i0 = uIm[prevOff + f];
        dCos = r1 * r0 + i1 * i0;
        dSin = i1 * r0 - r1 * i0;
      }
      let df = 0;
      if (f > 0) {
        df = l - lmN[off + f - 1];
        if (df < -2.5) df = -2.5;
        else if (df > 2.5) df = 2.5;
      }
      const hCos = Math.cos(twoPiInvF0 * freqs24[f]) * vw;
      const dst = (f * tLen + t) * 7;
      featFT7[dst] = l;
      featFT7[dst + 1] = dt;
      featFT7[dst + 2] = df;
      featFT7[dst + 3] = dCos;
      featFT7[dst + 4] = dSin;
      featFT7[dst + 5] = hCos;
      featFT7[dst + 6] = vw;
    }
  }
  return { featFT7, envGate, frRms };
}

/** Apply `ComplexBandRefiner24k` (`unit_phase` mode) output `[F=513, T, 5]` to `S_mid`. */
export function applyRefiner2DOut(
  sMidRe: Float32Array,   // [T, 513]
  sMidIm: Float32Array,   // [T, 513]
  rawFT5: Float32Array,   // [513, T, 5]
  envGate: Float32Array,  // [T]
  frRms: Float32Array,    // [T]
  voicW: Float32Array,    // [T]
  lmBase: Float32Array,   // [T, 513]
  freqs24: Float32Array,  // [513]
  tLen: number,
  bassCap: number,
  phaseGateVal: number,
): { re: Float32Array; im: Float32Array } {
  const Fb = 513;
  const dLm = new Float32Array(tLen * Fb);
  const inv055 = 1.0 / 0.55;

  for (let t = 0; t < tLen; t++) {
    const eg = envGate[t];
    const tOff = t * Fb;
    for (let f = 0; f < Fb; f++) {
      const r0 = rawFT5[(f * tLen + t) * 5];
      let d = 0.55 * Math.tanh(r0 * inv055) * eg;
      let bw = (280.0 - freqs24[f]) * 0.01;
      if (bw < 0) bw = 0;
      else if (bw > 1) bw = 1;
      if (bw > 0) {
        const avail = Math.max(0.0, bassCap - lmBase[tOff + f]);
        if (d > avail) d = d * (1.0 - bw) + avail * bw;
      }
      dLm[tOff + f] = d;
    }
  }

  const mp = computeMinPhase24k(dLm, tLen);
  const pScale = 1.25 * Math.tanh(phaseGateVal);
  const outRe = new Float32Array(tLen * Fb);
  const outIm = new Float32Array(tLen * Fb);

  for (let t = 0; t < tLen; t++) {
    const eg = envGate[t];
    const vw = voicW[t];
    const addScale = eg * frRms[t] * 0.16;
    const tOff = t * Fb;
    for (let f = 0; f < Fb; f++) {
      const idx = tOff + f;
      const rOff = (f * tLen + t) * 5;
      const phi = pScale * Math.tanh(rawFT5[rOff + 2]) * eg * vw;
      const cr = Math.cos(phi);
      const ci = Math.sin(phi);

      const mr = sMidRe[idx] * mp.re[idx] - sMidIm[idx] * mp.im[idx];
      const mi = sMidRe[idx] * mp.im[idx] + sMidIm[idx] * mp.re[idx];
      const rr = mr * cr - mi * ci;
      const ri = mr * ci + mi * cr;

      let abW = (freqs24[f] - 160.0) / 120.0;
      if (abW < 0) abW = 0;
      else if (abW > 1) abW = 1;
      const aRe = Math.tanh(rawFT5[rOff + 3]) * addScale * abW;
      const aIm = Math.tanh(rawFT5[rOff + 4]) * addScale * abW;
      outRe[idx] = rr + aRe;
      outIm[idx] = ri + aIm;
    }
  }
  return { re: outRe, im: outIm };
}

/** Bit-identical cross-platform Murmur3-finalizer uniform `[0, 2pi)` phase hash for `HNAspirationHead24k`. */
export function detHnPhi(t: number, f: number): number {
  let u = (Math.imul(t + 1, 73856093) ^ Math.imul(f + 1, 19349663) ^ 0x9e3779b9) >>> 0;
  u = Math.imul(u ^ (u >>> 16), 0x85ebca6b) >>> 0;
  u = Math.imul(u ^ (u >>> 13), 0xc2b2ae35) >>> 0;
  u = (u ^ (u >>> 16)) >>> 0;
  return (u / 4294967296.0) * (2.0 * Math.PI);
}

/** Apply `HNAspirationHead24k` given `rawHn [T, 128]` = `fc_h(hc) + fc_s(c_spk)`. */
export function applyHNAspiration24k(
  sRe: Float32Array,      // [T, 513]
  sIm: Float32Array,      // [T, 513]
  rawHn: Float32Array,    // [T, 128]
  f0Hz: Float32Array,     // [T]
  voicW: Float32Array,    // [T]
  b64: Float32Array,      // [64, 513]
  aspHp: Float32Array,    // [513]
  freqs24: Float32Array,  // [513]
  tLen: number,
): { re: Float32Array; im: Float32Array } {
  const Fb = 513;
  const outRe = new Float32Array(tLen * Fb);
  const outIm = new Float32Array(tLen * Fb);
  const magRow = new Float32Array(Fb);
  const aspB = new Float32Array(64);
  const dampB = new Float32Array(64);
  const inv028 = 1.0 / 0.28;
  const inv035 = 1.0 / 0.35;

  for (let t = 0; t < tLen; t++) {
    const tOff = t * Fb;
    let sqSum = 0;
    for (let f = 0; f < Fb; f++) {
      const r = sRe[tOff + f];
      const im = sIm[tOff + f];
      const p2 = r * r + im * im;
      sqSum += p2;
      magRow[f] = Math.sqrt(p2 + 1e-10);
    }
    const eg = Math.min(1.0, Math.sqrt(sqSum / Fb + 1e-10) / 0.015);
    const rOff = t * 128;
    for (let b = 0; b < 64; b++) {
      aspB[b] = 0.28 * Math.tanh(rawHn[rOff + b] * inv028) * eg;
      dampB[b] = 0.35 * Math.tanh(rawHn[rOff + 64 + b] * inv035) * eg;
    }
    const f0Safe = Math.max(55.0, Math.min(460.0, f0Hz[t]));
    const twoPiInvF0 = (2.0 * Math.PI) / f0Safe;
    const vw = voicW[t];

    for (let f = 0; f < Fb; f++) {
      let aF = 0;
      let dF = 0;
      for (let b = 0; b < 64; b++) {
        const w = b64[b * Fb + f];
        aF += aspB[b] * w;
        dF += dampB[b] * w;
      }
      const hp = aspHp[f];
      aF *= hp;
      dF *= hp;

      const hCos = Math.cos(twoPiInvF0 * freqs24[f]);
      const z = 5.5 * (hCos - 0.30);
      const mHarm = 1.0 / (1.0 + Math.exp(z < -60 ? 60 : z > 60 ? -60 : -z));
      const valleyW = (1.0 - 0.70 * mHarm) * vw + 0.35 * (1.0 - vw);

      // Reflect-padded 9-bin average of magRow around f
      let envSum = 0;
      for (let k = -4; k <= 4; k++) {
        let j = f + k;
        if (j < 0) j = -j;
        else if (j >= Fb) j = 2 * Fb - 2 - j;
        envSum += magRow[j];
      }
      const envSmooth = envSum / 9.0;

      const dampScale = 1.0 - dF * (1.0 - mHarm) * vw;
      const aspMag = envSmooth * aF * valleyW;
      const phi = detHnPhi(t, f);
      outRe[tOff + f] = sRe[tOff + f] * dampScale + aspMag * Math.cos(phi);
      outIm[tOff + f] = sIm[tOff + f] * dampScale + aspMag * Math.sin(phi);
    }
  }
  return { re: outRe, im: outIm };
}

