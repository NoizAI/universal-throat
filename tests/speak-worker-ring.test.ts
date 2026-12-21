/**
 * Unit tests for the Phase 3 Speak Web Worker streaming pipeline:
 * - WASM `engine_cavity_latency_samples` and `engine_has_noncausal_cavity` C ABI
 * - Circular PCM ring buffer wraparound, 48 kHz pass-through, 16/32 kHz resampling,
 *   underrun fade, and instant 64-sample cancel fade with zero tail leak
 * - Latency-trimmed PCM & telemetry 1:1 alignment with full CHCV0007 lookahead flush
 */
import { fileURLToPath } from "node:url";
import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { SpeakPcmRing } from "../src/worker/speakRing.ts";
import { SPEAK_CHUNK_SAMPLES, SPEAK_STOP_FADE_SAMPLES } from "../src/worker/speakProtocol.ts";
import { TELE_HEADER, TELE_LABELS, decodeTelemetry, telemetryLength } from "../src/worklet/telemetry.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const WASM = `${ROOT}src/wasm/chimera.wasm`;
const CHCF_GZ = `${ROOT}public/data/prosody-en.chcf.gz`;

type Fn = (...a: number[]) => number;
type Exports = { memory: WebAssembly.Memory } & Record<string, Fn>;

function loadWasm(): Exports {
  const mod = new WebAssembly.Module(readFileSync(WASM));
  expect(WebAssembly.Module.imports(mod)).toEqual([]);
  return new WebAssembly.Instance(mod, {}).exports as unknown as Exports;
}

describe("SpeakPcmRing", () => {
  test("passes 48 kHz audio identically across ring wraparound", () => {
    const ring = new SpeakPcmRing(300);
    const a = Float32Array.from({ length: 200 }, (_, i) => i / 200);
    const b = Float32Array.from({ length: 200 }, (_, i) => -(i + 1) / 200);

    expect(ring.push(a)).toBe(200);
    const out1 = new Float32Array(150);
    const r1 = ring.pull(out1, 48_000, false);
    expect(r1.underrun).toBe(false);
    expect(Array.from(out1)).toEqual(Array.from(a.subarray(0, 150)));
    expect(ring.playedSamples).toBe(150);
    expect(ring.buffered).toBe(50);

    // Push across wrap boundary (write=200, cap=300, space=250).
    expect(ring.push(b)).toBe(200);
    const out2 = new Float32Array(250);
    const r2 = ring.pull(out2, 48_000, true);
    expect(r2.underrun).toBe(false);
    for (let i = 0; i < 50; i++) expect(out2[i]).toBeCloseTo(a[150 + i], 6);
    for (let i = 0; i < 200; i++) expect(out2[50 + i]).toBeCloseTo(b[i], 6);
    expect(ring.playedSamples).toBe(400);
    expect(ring.buffered).toBe(0);
  });

  test("resamples 48 kHz stream cleanly for 32 kHz fallback and 16 kHz Bluetooth headsets", () => {
    for (const outRate of [32_000, 16_000]) {
      const ring = new SpeakPcmRing(4096);
      const src = new Float32Array(2400);
      // 400 Hz sine at 48 kHz.
      for (let i = 0; i < src.length; i++) src[i] = Math.sin((2 * Math.PI * 400 * i) / 48_000);
      ring.push(src);
      const nOut = Math.floor((src.length * outRate) / 48_000);
      const out = new Float32Array(nOut);
      const r = ring.pull(out, outRate, true);
      expect(r.underrun).toBe(false);
      expect(r.rms).toBeGreaterThan(0.6);
      expect(r.rms).toBeLessThan(0.75);
      for (let i = 0; i < nOut - 2; i++) {
        const expected = Math.sin((2 * Math.PI * 400 * i) / outRate);
        expect(Math.abs(out[i] - expected)).toBeLessThan(0.02);
      }
    }
  });

  test("stopWithFade silences within 64 samples with monotonic decay and zero tail leak", () => {
    const ring = new SpeakPcmRing(1024);
    ring.push(new Float32Array(256).fill(0.8));
    const head = new Float32Array(128);
    ring.pull(head, 48_000, false);
    expect(head[127]).toBeCloseTo(0.8, 6);

    ring.stopWithFade(SPEAK_STOP_FADE_SAMPLES);
    expect(ring.buffered).toBe(0);
    expect(ring.playedSamples).toBe(0);
    expect(ring.fading).toBe(true);

    const tail = new Float32Array(128);
    const off = ring.drainFade(tail);
    expect(off).toBe(SPEAK_STOP_FADE_SAMPLES);
    expect(ring.fading).toBe(false);
    for (let i = 1; i < SPEAK_STOP_FADE_SAMPLES; i++) {
      expect(tail[i]).toBeLessThanOrEqual(tail[i - 1]);
      expect(tail[i]).toBeGreaterThan(0);
    }
    for (let i = SPEAK_STOP_FADE_SAMPLES; i < 128; i++) {
      expect(tail[i]).toBe(0);
    }
  });

  test("underrun fades gently to zero without advancing playedSamples past buffered audio", () => {
    const ring = new SpeakPcmRing(512);
    ring.push(new Float32Array(64).fill(0.5));
    const out = new Float32Array(128);
    const r = ring.pull(out, 48_000, false);
    expect(r.underrun).toBe(true);
    expect(ring.playedSamples).toBe(64);
    expect(out[63]).toBeCloseTo(0.5, 6);
    expect(out[127]).toBeCloseTo(0, 6);
    expect(out[96]).toBeGreaterThan(0);
    expect(out[96]).toBeLessThan(0.5);
  });
});

describe("chimera-wasm speak worker exports", () => {
  test.skipIf(!existsSync(WASM) || !existsSync(CHCF_GZ))(
    "reports cavity latency, trims pre-roll 1:1 with telemetry clock, and flushes tail",
    () => {
      const x = loadWasm();
      const mem = () => x.memory.buffer;
      const h = x.engine_new(48_000);
      expect(x.engine_cavity_latency_samples(h)).toBe(0);
      expect(x.engine_has_noncausal_cavity(h)).toBe(0);

      x.engine_set_spoken_english(h, 1);
      const raw = gunzipSync(readFileSync(CHCF_GZ));
      const idx8 = raw.indexOf(Buffer.from("CHCV0008"));
      const idx7 = raw.indexOf(Buffer.from("CHCV0007"));
      const isV8 = idx8 > 0;
      const idx = isV8 ? idx8 : idx7;
      expect(idx).toBeGreaterThan(0);
      const cav = raw.subarray(idx);
      const pCav = x.chimera_alloc(cav.length);
      new Uint8Array(mem(), pCav, cav.length).set(cav);
      expect(x.engine_set_cavity_weights(h, pCav, cav.length)).toBe(1);
      x.chimera_free(pCav, cav.length);

      const lat = x.engine_cavity_latency_samples(h);
      if (isV8) {
        expect(lat).toBe(0);
        expect(x.engine_has_noncausal_cavity(h)).toBe(1);
      } else {
        expect(lat).toBeGreaterThan(15_000);
        expect(lat).toBeLessThan(24_000);
        expect(x.engine_has_noncausal_cavity(h)).toBe(0);
      }

      // Simulate worker chunking with latency trimming & telemetry capture at rawRendered.
      x.engine_set_gate(h, 1.0);
      const totalSamples = 4_800;
      const rawTotal = totalSamples + lat;
      let rawRendered = 0;
      let latencyToSkip = lat;
      let emitted = 0;
      const tele: { sampleIdx: number; clock: number }[] = [];
      let peakPre = 0;
      let peakPost = 0;
      const rawBuf = new Float32Array(totalSamples);

      while (rawRendered < rawTotal) {
        const n = Math.min(SPEAK_CHUNK_SAMPLES, rawTotal - rawRendered);
        if (rawRendered < totalSamples) {
          const tp = x.engine_telemetry(h);
          const len = telemetryLength(new Float64Array(mem(), tp, TELE_HEADER));
          const { t } = decodeTelemetry(
            new Float64Array(mem(), tp, len),
            new Uint8Array(mem(), x.engine_tele_labels(h), TELE_LABELS),
          );
          tele.push({ sampleIdx: rawRendered, clock: t.clock });
        }
        const op = x.engine_render(h, n);
        const block = new Float32Array(mem(), op, n);
        rawRendered += n;
        if (latencyToSkip >= n) {
          for (let i = 0; i < n; i++) peakPre = Math.max(peakPre, Math.abs(block[i]));
          latencyToSkip -= n;
        } else {
          for (let i = 0; i < latencyToSkip; i++) peakPre = Math.max(peakPre, Math.abs(block[i]));
          for (let i = latencyToSkip; i < n; i++) {
            peakPost = Math.max(peakPost, Math.abs(block[i]));
            rawBuf[emitted + i - latencyToSkip] = block[i];
          }
          emitted += n - latencyToSkip;
          latencyToSkip = 0;
        }
      }

      expect(emitted).toBe(totalSamples);
      expect(peakPre).toBeLessThan(1e-3);
      expect(peakPost).toBeGreaterThan(0.01);
      if (isV8) {
        const pBuf = x.chimera_alloc(totalSamples * 4);
        new Float32Array(mem(), pBuf, totalSamples).set(rawBuf);
        expect(x.engine_process_noncausal_phrase(h, pBuf, totalSamples, 0.0, 1234)).toBe(1);
        const proc = new Float32Array(mem(), pBuf, totalSamples);
        let peakNc = 0;
        let maxDiff = 0;
        for (let i = 0; i < totalSamples; i++) {
          expect(Number.isFinite(proc[i])).toBe(true);
          peakNc = Math.max(peakNc, Math.abs(proc[i]));
          maxDiff = Math.max(maxDiff, Math.abs(proc[i] - rawBuf[i]));
        }
        x.chimera_free(pBuf, totalSamples * 4);
        expect(peakNc).toBeGreaterThan(0.01);
        expect(maxDiff).toBeGreaterThan(0.01);
      }
      expect(tele[0].sampleIdx).toBe(0);
      expect(tele[0].clock).toBe(0);
      for (const f of tele) {
        expect(Math.abs(f.clock - f.sampleIdx / 48_000)).toBeLessThan(1e-6);
      }

      // Resetting via engine_set_body clears state without re-parsing cavity weights.
      x.engine_set_body(h, 0, 0);
      x.engine_set_spoken_english(h, 1);
      expect(x.engine_clock(h)).toBe(0);
      expect(x.engine_cavity_latency_samples(h)).toBe(lat);
      expect(x.engine_has_noncausal_cavity(h)).toBe(isV8 ? 1 : 0);
      x.engine_free(h);
    },
    30_000,
  );
});
