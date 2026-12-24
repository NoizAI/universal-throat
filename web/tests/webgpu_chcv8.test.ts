import { describe, expect, test } from "bun:test";
import fs from "node:fs";
import zlib from "node:zlib";
import { f16ToF32, f32ToF16, parseChcv8ForWebGpu } from "../src/webgpu/chcv8Parser.ts";

describe("CHCV0008 WebGPU binary parser", () => {
  test("f16 <-> f32 roundtrip preserves standard values exactly", () => {
    const cases = [0, -0, 1, -1, 0.5, -0.25, 2.5, 65504, 6.103515625e-5];
    for (const v of cases) {
      const h = f32ToF16(v);
      const r = f16ToF32(h);
      if (Object.is(v, -0)) expect(Object.is(r, -0)).toBe(true);
      else expect(r).toBeCloseTo(v, 5);
    }
  });

  test("returns null cleanly on non-CHCV0008 payloads", () => {
    expect(parseChcv8ForWebGpu(new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8]))).toBeNull();
    expect(parseChcv8ForWebGpu(new TextEncoder().encode("CHCV0007dummy"))).toBeNull();
  });

  test("parses shipped public/data/prosody-en.chcf.gz CHCV0008 into compact F16 GPU buffers", () => {
    const gzPath = "public/data/prosody-en.chcf.gz";
    if (!fs.existsSync(gzPath)) return;
    const raw = zlib.gunzipSync(fs.readFileSync(gzPath));
    const parsed = parseChcv8ForWebGpu(raw);
    expect(parsed).not.toBeNull();
    const p = parsed!;
    expect(p.nLo).toBe(60);
    expect(p.nHi).toBe(40);
    expect(p.nStepsDefault).toBe(12);
    expect(p.s1).not.toBeNull();
    expect(p.s1!.d).toBe(256);
    expect(p.s1!.h).toBe(640);
    expect(p.s1!.baseBlocks.length).toBe(8);
    if ((p.flags & 8) === 0) {
      expect(p.s1!.ext).not.toBeNull();
      expect(p.s1!.ext!.symBlocks.length).toBeGreaterThan(0);
    } else {
      expect(p.s1!.ext).toBeNull();
    }
    expect(p.rfm).not.toBeNull();
    expect(p.rfm!.dim).toBe(384);
    expect(p.rfm!.hidden).toBe(1024);
    expect(p.rfm!.velBlocks.length).toBe(10);
    expect(p.rfm!.tmodVelInOffs.length).toBe(24);
    expect(p.rfm!.tmodBlkOffs.length).toBe(24);
    expect(p.s2.d).toBe(512);
    expect(p.s2.h).toBe(1536);
    expect(p.s2.blocks.length).toBe(8);
    // All packed f16 weights must fit well under WebGPU's guaranteed 128 MiB storage limit.
    expect(p.w16.byteLength).toBeGreaterThan(50_000_000);
    expect(p.w16.byteLength).toBeLessThan(128 * 1024 * 1024);
    // All precomputed tmod values must be finite.
    for (const off of p.rfm!.tmodVelInOffs) {
      for (let i = 0; i < p.rfm!.dim * 2; i++) {
        expect(Number.isFinite(p.p32[off + i])).toBe(true);
      }
    }
  });
});
