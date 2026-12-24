import { fileURLToPath } from "node:url";
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { initChimera } from "../src/wasm/chimera.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const WASM = readFileSync(`${ROOT}src/wasm/chimera.wasm`);

await initChimera(WASM);
const { planJapaneseWithProsodyJa } = await import("../src/wasm/engine.ts");

describe("Prosody-JA bridge (planJapaneseWithProsodyJa)", () => {
  test("returns null cleanly when the local JA prosody endpoint is unreachable", async () => {
    const res = await planJapaneseWithProsodyJa(
      "今日はいい天気ですね。",
      { body: { female: 1, child: 0 }, t0: 0, f0: 168, rate: 1.0, englishSpeech: false },
      "http://127.0.0.1:1",
    );
    expect(res).toBeNull();
  });

  test("applies ExternalProsodyOverride splines and F0 knots from /rephrase + /prosody", async () => {
    const srv = Bun.serve({
      port: 0,
      async fetch(req) {
        const url = new URL(req.url);
        if (url.pathname === "/rephrase") {
          return Response.json({
            f0Hz: 168.0,
            hasQ: false,
            phrases: [
              {
                segments: [
                  { ipa: "k", dur: 0.062, aspirated: true, vot: 0.042 },
                  { ipa: "o", dur: 0.116, stress: 1, wordEnd: true },
                  { ipa: "n", dur: 0.096, wordEnd: true },
                  { ipa: "n", dur: 0.058, palatalized: true },
                  { ipa: "i", dur: 0.116, stress: 1, wordEnd: true },
                ],
                intonation: "statement",
                pause: 0.14,
                words: ["コ", "ン", "ニ"],
              },
            ],
            segMeta: [null, { is_nuc: true }, null, null, { is_nuc: true }],
          });
        }
        if (url.pathname === "/prosody") {
          const body = (await req.json()) as { planSegments?: { t0: number; t1: number }[] };
          const segs = body.planSegments ?? [];
          expect(segs.length).toBe(5);
          return Response.json({
            applied: true,
            model: "prosody-ja.pt:v2",
            override: {
              f0Knots: [
                [segs[1].t0 + 0.02, 162.0],
                [segs[1].t1 - 0.02, 178.0],
                [segs[4].t0 + 0.02, 185.0],
                [segs[4].t1 - 0.02, 165.0],
              ],
              f0Strength: 4.2,
              endBr: 0.78,
              hasQ: false,
              breathSpans: [
                [segs[1].t0, segs[1].t1, 1.12],
                [segs[4].t0, segs[4].t1, 0.96],
              ],
              segSplines: [
                {
                  segIdx: 4,
                  dOn: [0.22, 0.18, -0.1, 0, 0, 0, 0, 0.1],
                  dMid: [0.22, 0.18, -0.1, 0, 0, 0, 0, 0],
                  dOff: [0.22, 0.18, -0.1, 0, 0, 0, 0, 0],
                  dOnExt: [0, 0, 0, 0],
                  dMidExt: [0, 0, 0, 0],
                  dOffExt: [0, 0, 0, 0],
                },
              ],
            },
          });
        }
        return new Response("not found", { status: 404 });
      },
    });
    try {
      const out = await planJapaneseWithProsodyJa(
        "こんにちは",
        { body: { female: 1, child: 0 }, t0: 0, f0: 168, rate: 1.0, englishSpeech: false },
        `http://127.0.0.1:${srv.port}`,
      );
      expect(out).not.toBeNull();
      expect(out!.model).toBe("prosody-ja.pt:v2");
      expect(out!.phrases.length).toBe(1);
      expect(out!.plan.gestures.some((g) => g.label === "ctrl-f0")).toBe(true);
      expect(out!.plan.end).toBeGreaterThan(0.3);
      for (const g of out!.plan.gestures) {
        expect(Number.isFinite(g.t0)).toBe(true);
        expect(Number.isFinite(g.t1)).toBe(true);
      }
    } finally {
      srv.stop(true);
    }
  });
});
