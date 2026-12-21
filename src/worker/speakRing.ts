/**
 * Zero-allocation circular PCM ring buffer used by the AudioWorklet to play audio streamed from
 * the Speak Web Worker (48 kHz native, with linear resampling fallback for 16/32 kHz devices).
 * Shared between `processor.ts` and Bun unit tests; uses no DOM or AudioWorklet globals.
 */
import { SPEAK_RING_CAPACITY, SPEAK_STOP_FADE_SAMPLES } from "./speakProtocol.ts";

export class SpeakPcmRing {
  private readonly buf: Float32Array;
  private read = 0;
  private write = 0;
  private count = 0;
  private resampFrac = 0;
  private lastSample = 0;
  private fadeLeft = 0;
  private fadeTotal = SPEAK_STOP_FADE_SAMPLES;
  private fadeStart = 0;
  playedSamples = 0;
  srcRate = 48_000;

  constructor(capacity = SPEAK_RING_CAPACITY) {
    this.buf = new Float32Array(capacity);
  }

  get capacity(): number {
    return this.buf.length;
  }

  get buffered(): number {
    return this.count;
  }

  get fading(): boolean {
    return this.fadeLeft > 0;
  }

  /** Reset for a fresh utterance while optionally preserving an in-progress cancel fade. */
  reset(srcRate = 48_000, preserveFade = false): void {
    this.read = 0;
    this.write = 0;
    this.count = 0;
    this.resampFrac = 0;
    this.playedSamples = 0;
    this.srcRate = srcRate > 0 ? srcRate : 48_000;
    if (!preserveFade) {
      this.lastSample = 0;
      this.fadeLeft = 0;
      this.fadeStart = 0;
    }
  }

  /** Clear immediately and ramp the last emitted sample to 0 over `fadeSamples` (<= 64). */
  stopWithFade(fadeSamples = SPEAK_STOP_FADE_SAMPLES): void {
    this.read = 0;
    this.write = 0;
    this.count = 0;
    this.resampFrac = 0;
    this.playedSamples = 0;
    if (Math.abs(this.lastSample) > 1e-6 && fadeSamples > 0) {
      this.fadeStart = this.lastSample;
      this.fadeTotal = fadeSamples;
      this.fadeLeft = fadeSamples;
    } else {
      this.fadeLeft = 0;
      this.fadeStart = 0;
    }
    this.lastSample = 0;
  }

  /** Append PCM samples; returns the number of samples accepted (drops excess if full). */
  push(src: Float32Array): number {
    const cap = this.buf.length;
    const n = Math.min(src.length, cap - this.count);
    if (n <= 0) return 0;
    const first = Math.min(n, cap - this.write);
    this.buf.set(src.subarray(0, first), this.write);
    if (n > first) this.buf.set(src.subarray(first, n), 0);
    this.write = (this.write + n) % cap;
    this.count += n;
    return n;
  }

  /**
   * Fill `out` with any active stop-fade tail, returning the sample offset where normal playback
   * may resume (or `out.length` if the whole block was consumed by the fade).
   */
  drainFade(out: Float32Array): number {
    let i = 0;
    while (i < out.length && this.fadeLeft > 0) {
      out[i++] = this.fadeStart * (this.fadeLeft / this.fadeTotal);
      this.fadeLeft--;
    }
    if (this.fadeLeft === 0) this.fadeStart = 0;
    return i;
  }

  /**
   * Pull up to `out.length - offset` samples into `out[offset..]`, returning the RMS of the
   * entire `out` buffer and whether an underrun occurred before `ended`.
   */
  pull(out: Float32Array, outRate: number, ended: boolean, offset = 0): { rms: number; underrun: boolean } {
    const n = out.length;
    const cap = this.buf.length;
    let underrun = false;

    if (offset >= n) {
      return { rms: rmsOf(out), underrun: false };
    }

    if (outRate === this.srcRate) {
      const want = n - offset;
      const avail = Math.min(want, this.count);
      if (avail > 0) {
        const first = Math.min(avail, cap - this.read);
        out.set(this.buf.subarray(this.read, this.read + first), offset);
        if (avail > first) out.set(this.buf.subarray(0, avail - first), offset + first);
        this.read = (this.read + avail) % cap;
        this.count -= avail;
        this.playedSamples += avail;
        this.lastSample = out[offset + avail - 1];
      }
      if (avail < want) {
        const rem = want - avail;
        if (!ended && Math.abs(this.lastSample) > 1e-6) {
          underrun = true;
          const s0 = this.lastSample;
          for (let i = 0; i < rem; i++) {
            out[offset + avail + i] = s0 * (1 - (i + 1) / rem);
          }
          this.lastSample = 0;
        } else {
          if (!ended) underrun = true;
          out.fill(0, offset + avail, n);
          this.lastSample = 0;
        }
      }
      return { rms: rmsOf(out), underrun };
    }

    // Linear resampling path for non-48 kHz devices (e.g. 16 kHz Bluetooth headset, 32 kHz fallback).
    const step = this.srcRate / outRate;
    let i = offset;
    while (i < n) {
      if (this.count === 0 || (!ended && this.count < 2 && this.resampFrac > 0)) {
        underrun = !ended;
        break;
      }
      const s0 = this.buf[this.read];
      const s1 = this.count >= 2 ? this.buf[(this.read + 1) % cap] : s0;
      const y = s0 + (s1 - s0) * this.resampFrac;
      out[i++] = y;
      this.lastSample = y;
      this.resampFrac += step;
      const adv = Math.floor(this.resampFrac);
      if (adv > 0) {
        const take = Math.min(adv, this.count);
        this.read = (this.read + take) % cap;
        this.count -= take;
        this.playedSamples += take;
        this.resampFrac -= adv;
        if (take < adv) {
          this.resampFrac = 0;
          if (!ended) {
            underrun = true;
            break;
          }
        }
      }
    }
    if (i < n) {
      const rem = n - i;
      if (!ended && Math.abs(this.lastSample) > 1e-6) {
        const s0 = this.lastSample;
        for (let j = 0; j < rem; j++) out[i + j] = s0 * (1 - (j + 1) / rem);
      } else {
        out.fill(0, i, n);
      }
      this.lastSample = 0;
    }
    return { rms: rmsOf(out), underrun };
  }
}

function rmsOf(buf: Float32Array): number {
  if (buf.length === 0) return 0;
  let s = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = buf[i];
    s += v * v;
  }
  return Math.sqrt(s / buf.length);
}
