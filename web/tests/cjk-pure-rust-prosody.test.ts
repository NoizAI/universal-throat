import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { initChimera } from "../src/wasm/chimera.ts";
import { planJapaneseNeural, planMandarinNeural } from "../src/wasm/engine.ts";
import { call } from "../src/wasm/chimera.ts";

await initChimera();

function loadGzB64(rel: string): string {
  return gunzipSync(readFileSync(rel)).toString("base64");
}

describe("Pure-Rust/WASM CJK neural prosody (zero Python servers)", () => {
  test("Mandarin CHCZ0001 plans natural phrases, F0 knots, splines, and P4 profile patch offline", () => {
    const dictText = gunzipSync(readFileSync("public/data/mandarin.txt.gz")).toString("utf8");
    call("zhLoad", { text: dictText });
    call("zhProsodyLoad", { b64: loadGzB64("public/data/prosody-zh.chcz.gz") });

    const res = planMandarinNeural("你好，听得见吗？", { body: { female: 1, child: 0 }, f0: 168, rate: 1.0, t0: 0 }, true);
    expect(res).not.toBeNull();
    expect(res!.phrases.length).toBe(2);
    expect(res!.plan.end).toBeGreaterThan(1.0);
    expect(res!.plan.end).toBeLessThan(4.0);
    expect(res!.profilePatch).toBeDefined();
    expect(res!.bodyMix?.child).toBeCloseTo(0.06, 3);
    expect(res!.model).toContain("prosody-zh.chcz");
  });

  test("Japanese JLEX0001 + CHCJ0001 parses kanji with Tokyo pitch accent and plans offline", () => {
    call("jaLexiconLoad", { b64: loadGzB64("public/data/ja-lexicon.bin.gz") });
    call("jaProsodyLoad", { b64: loadGzB64("public/data/prosody-ja.chcj.gz") });

    for (const text of ["こんにちは、聞こえますか？", "今日はいい天気ですね。", "海辺で貝殻を売っています。"]) {
      const res = planJapaneseNeural(text, { body: { female: 1, child: 0 }, f0: 168, rate: 1.0, t0: 0 });
      expect(res).not.toBeNull();
      expect(res!.phrases.length).toBeGreaterThanOrEqual(1);
      expect(res!.plan.end).toBeGreaterThan(0.8);
      expect(res!.plan.end).toBeLessThan(5.0);
      expect(res!.model).toContain("prosody-ja.chcj");
    }
  });
});
