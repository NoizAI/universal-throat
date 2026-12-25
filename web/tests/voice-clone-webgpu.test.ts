import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { resolve } from "node:path";
import {
  SR48,
  activeRmsNormalize,
  computeMinPhase24k,
  estimateMedianF0Hz,
  istft24k,
  resample24To48,
  resample48To24,
  stft24k,
} from "../src/webgpu/voiceCloneDsp.ts";
import { VoiceCloneCpuEngine } from "../src/webgpu/voiceCloneCpu.ts";
import { parseChvcForWebGpu } from "../src/webgpu/voiceCloneParser.ts";
import { deleteSpeakerPack, getSpeakerPackSync, loadSpeakerPack, saveSpeakerPack } from "../src/ui/voiceCloneStore.ts";

const REPO = resolve(import.meta.dir, "..");
const BUNDLE_PATH = resolve(REPO, "public/data/voice-clone.chvc.gz");
const GOLDEN_PATH = resolve(REPO, "tests/fixtures/voice_clone_golden.json");

function cosine(a: Float32Array, b: Float32Array | number[]): number {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / Math.max(Math.sqrt(na * nb), 1e-12);
}

describe("Serverless WebGPU Voice Clone DSP & Store", () => {
  test("STFT/iSTFT round-trip at 24 kHz is near bit-exact", () => {
    const n = 24000;
    const x = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = 0.2 * Math.sin((2 * Math.PI * 220 * i) / 24000) + 0.1 * Math.cos((2 * Math.PI * 880 * i) / 24000);
    }
    const { re, im, tLen } = stft24k(x);
    const y = istft24k(re, im, tLen, n);
    let maxErr = 0;
    for (let i = 512; i < n - 512; i++) {
      const e = Math.abs(x[i] - y[i]);
      if (e > maxErr) maxErr = e;
    }
    expect(maxErr).toBeLessThan(1e-4);
  });

  test("48<->24 kHz Kaiser resampler preserves low-band sine & F0 tracker tracks 185 Hz", () => {
    const n48 = SR48;
    const x48 = new Float32Array(n48);
    for (let i = 0; i < n48; i++) x48[i] = 0.3 * Math.sin((2 * Math.PI * 185 * i) / SR48);
    const x24 = resample48To24(x48);
    expect(x24.length).toBe(24000);
    const back48 = resample24To48(x24, n48);
    let err = 0;
    for (let i = 200; i < n48 - 200; i++) err = Math.max(err, Math.abs(x48[i] - back48[i]));
    expect(err).toBeLessThan(5e-3);

    const x16 = new Float32Array(16000);
    for (let i = 0; i < 16000; i++) x16[i] = 0.15 * Math.sin((2 * Math.PI * 185 * i) / 16000);
    const f0 = estimateMedianF0Hz(activeRmsNormalize(x16, 16000));
    expect(Math.abs(f0 - 185)).toBeLessThan(3.0);
  });

  test("min-phase transform of zero log-mag is exact unity", () => {
    const lm = new Float32Array(4 * 513);
    const mp = computeMinPhase24k(lm, 4);
    for (let i = 0; i < 4 * 513; i++) {
      expect(Math.abs(mp.re[i] - 1.0)).toBeLessThan(1e-4);
      expect(Math.abs(mp.im[i])).toBeLessThan(1e-4);
    }
  });

  test("speaker pack local store saves, loads, and deletes cleanly", async () => {
    const id = "test_voice_pack_unit";
    const pack = {
      name: "Unit",
      f0PriorHz: 192.5,
      sex: "female" as const,
      cSpk: new Float32Array(192).fill(0.25),
      rTot: new Float32Array(40 * 256).fill(-0.125),
    };
    await saveSpeakerPack(id, pack);
    const sync = getSpeakerPackSync(id);
    expect(sync).not.toBeNull();
    expect(sync!.f0PriorHz).toBe(192.5);
    expect(sync!.cSpk[0]).toBeCloseTo(0.25, 5);
    const loaded = await loadSpeakerPack(id);
    expect(loaded).not.toBeNull();
    expect(loaded!.rTot[100]).toBeCloseTo(-0.125, 5);
    await deleteSpeakerPack(id);
    expect(getSpeakerPackSync(id)).toBeNull();
  });
});

describe("CHVC0003 Bundle & PyTorch Numerical Parity (ECAPA2 + Ridge + Gen 20 VocosSTFTApexV3)", () => {
  test("parses CHVC0003 bundle, runs ECAPA2+Ridge enroll & Gen 20 ApexV3 apply with exact hard-bypass and PyTorch parity", () => {
    expect(existsSync(BUNDLE_PATH)).toBe(true);
    expect(existsSync(GOLDEN_PATH)).toBe(true);

    const gz = readFileSync(BUNDLE_PATH);
    const raw = new Uint8Array(gunzipSync(gz));
    const parsed = parseChvcForWebGpu(raw);
    expect(parsed.version).toBe(3);
    expect(parsed.arch.encoderType).toBe("ecapa2_ridge_v20");
    expect(parsed.arch.cloneDim).toBe(512);
    expect(parsed.arch.spkD).toBe(256);
    expect(parsed.arch.dRef).toBe(320);
    expect(parsed.arch.isApexV3Gen20).toBe(true);
    expect(parsed.arch.hasPolish).toBe(false);
    expect(parsed.q8.length).toBeGreaterThan(12_000_000);

    const eng = new VoiceCloneCpuEngine(raw);
    const golden = JSON.parse(readFileSync(GOLDEN_PATH, "utf8")) as {
      version: number;
      refLen16k: number;
      f0PriorHz: number;
      sex: string;
      ec192: number[];
      cSpk: number[];
      rTotFirst16: number[];
      rTotNorm: number;
      out48Len: number;
      out48Rms: number;
      out48SampleSlice: number[];
    };

    // 1. Recreate exact synthetic reference & carrier from export_webgpu_clone.py
    const ref16 = new Float32Array(golden.refLen16k);
    for (let i = 0; i < ref16.length; i++) {
      const t = i / 16000;
      ref16[i] =
        0.12 * Math.sin(2 * Math.PI * 185 * t) +
        0.06 * Math.sin(2 * Math.PI * 370 * t + 0.4) +
        0.03 * Math.sin(2 * Math.PI * 740 * t + 1.1);
    }
    const pack = eng.enrollSpeaker([{ samples: ref16, sampleRate: 16000 }], { name: "golden" });
    expect(pack.sex).toBe(golden.sex as "male" | "female");
    expect(Math.abs(pack.f0PriorHz - golden.f0PriorHz)).toBeLessThan(2.0);
    const cSpkCos = cosine(pack.cSpk, golden.cSpk);
    expect(cSpkCos).toBeGreaterThan(0.995);

    let rNorm2 = 0;
    for (let i = 0; i < pack.rTot.length; i++) rNorm2 += pack.rTot[i] * pack.rTot[i];
    expect(Math.abs(Math.sqrt(rNorm2) - golden.rTotNorm) / golden.rTotNorm).toBeLessThan(0.02);

    // 2. Hard bypass when speaker_pack is null
    const car48 = new Float32Array(SR48 / 2);
    for (let i = 0; i < car48.length; i++) {
      const t = i / SR48;
      car48[i] =
        0.08 * Math.sin(2 * Math.PI * 180 * t) +
        0.04 * Math.sin(2 * Math.PI * 540 * t + 0.2) +
        0.02 * Math.sin(2 * Math.PI * 1620 * t + 0.9);
    }
    const bypass = eng.applyWav48(car48, null);
    expect(bypass).toBe(car48);

    // 3. Active conversion parity against PyTorch CHCV8CloneRuntime.apply_wav48
    const out48 = eng.applyWav48(car48, pack);
    expect(out48.length).toBe(golden.out48Len);
    let s2 = 0;
    for (let i = 0; i < out48.length; i++) {
      expect(Number.isFinite(out48[i])).toBe(true);
      s2 += out48[i] * out48[i];
    }
    const rms = Math.sqrt(s2 / out48.length);
    expect(Math.abs(rms - golden.out48Rms) / Math.max(golden.out48Rms, 1e-6)).toBeLessThan(0.05);
    const sliceCos = cosine(out48.subarray(4000, 4064), golden.out48SampleSlice);
    expect(sliceCos).toBeGreaterThan(0.98);
  }, 240_000);
});
