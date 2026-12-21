import { fileURLToPath } from "node:url";
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { initChimera } from "../src/wasm/chimera.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const WASM = readFileSync(`${ROOT}src/wasm/chimera.wasm`);
const DICT = gunzipSync(readFileSync(`${ROOT}public/data/cmudict.txt.gz`)).toString("utf8");
const CHCF = new Uint8Array(gunzipSync(readFileSync(`${ROOT}public/data/prosody-en.chcf.gz`)));

await initChimera(WASM);
const { EnglishG2P, planPhrases, rephraseEnglishRaw } = await import("../src/wasm/engine.ts");

describe("pure-Rust CHCF0002 C256 neural prosody & phrasing in WASM", () => {
  test("modulates connected English reading and preserves IPA, singing, questions, and short lines", () => {
    const g2p = new EnglishG2P();
    g2p.setDictionaryText(DICT);
    g2p.clearProsody();

    const text = "Still they betrayed no intention to depart.";
    const phrases = g2p.toPhrases(text);
    const opts = { body: { female: 0, child: 0 }, t0: 0, f0: 84.5, rate: 1.18, englishSpeech: true };

    const rulePlan = planPhrases(phrases, opts);
    expect(rulePlan.gestures.some((g) => g.label === "ctrl-f0")).toBe(false);

    g2p.setProsodyBytes(CHCF);
    expect(g2p.prosodyLoaded).toBe(true);
    expect(g2p.cavityBytes).not.toBeNull();
    expect(g2p.cavityBytes!.length).toBeGreaterThan(200_000);
    expect(["CHCV0002", "CHCV0003", "CHCV0004", "CHCV0005", "CHCV0006", "CHCV0007", "CHCV0008"]).toContain(new TextDecoder().decode(g2p.cavityBytes!.slice(0, 8)));

    const t0 = performance.now();
    const neuralPlan = planPhrases(phrases, opts);
    const ms = performance.now() - t0;
    console.log(`[WASM CHCF0002 C256] planPhrases latency: ${ms.toFixed(1)} ms (${neuralPlan.gestures.length} gestures)`);

    expect(neuralPlan.gestures.some((g) => g.label === "ctrl-f0")).toBe(true);
    expect(neuralPlan.gestures.some((g) => g.targets.epilarynx !== undefined || g.targets.root !== undefined)).toBe(true);
    expect(neuralPlan.srcSpans?.length ?? 0).toBeGreaterThan(0);
    expect(neuralPlan.cavitySpans?.length ?? 0).toBeGreaterThan(0);
    expect(Math.abs(neuralPlan.end / rulePlan.end - 1)).toBeLessThan(0.25);

    // Zero-auto-cut neural phrasing via Pure-Rust CHCF0002 HeadPause
    const rawLong = g2p.toPhrasesRaw("Additional usage beyond limits consumes Other Models quota or on-demand spend.");
    expect(rawLong.length).toBe(1);
    const rephrased = rephraseEnglishRaw(rawLong, false);
    expect(rephrased).not.toBeNull();
    expect(rephrased!.length).toBeGreaterThanOrEqual(1);
    for (const p of rephrased!) {
      expect((p.words ?? []).length).toBeGreaterThanOrEqual(3);
    }
    for (const g of neuralPlan.gestures) {
      expect(Number.isFinite(g.t0)).toBe(true);
      expect(Number.isFinite(g.t1)).toBe(true);
    }

    // Typed IPA input stays untouched
    const ipaPlan = planPhrases(phrases, { ...opts, ipaInput: true });
    expect(ipaPlan.gestures.some((g) => g.label === "ctrl-f0")).toBe(false);
    expect(ipaPlan.srcSpans?.length ?? 0).toBe(0);
    expect(ipaPlan.cavitySpans?.length ?? 0).toBe(0);

    // Singing / openEnd / non-English stay untouched
    const sungPlan = planPhrases(phrases, { ...opts, sung: true });
    expect(sungPlan.gestures.some((g) => g.label === "ctrl-f0")).toBe(false);
    expect(sungPlan.cavitySpans?.length ?? 0).toBe(0);
    const livePlan = planPhrases(phrases, { ...opts, openEnd: true });
    expect(livePlan.gestures.some((g) => g.label === "ctrl-f0")).toBe(false);
    const nonEnPlan = planPhrases(phrases, { ...opts, englishSpeech: false });
    expect(nonEnPlan.gestures.some((g) => g.label === "ctrl-f0")).toBe(false);

    // Rising/alternative questions and short utterances (<=3 words) stay on rule-based contours,
    // while Exclamations receive CHCF0002 expressivity prosody.
    const qPlan = planPhrases(g2p.toPhrases("Did they go to the store today?"), opts);
    expect(qPlan.gestures.some((g) => g.label === "ctrl-f0")).toBe(false);
    const exclPlan = planPhrases(g2p.toPhrases("What a great day to go!"), opts);
    expect(exclPlan.gestures.some((g) => g.label === "ctrl-f0")).toBe(true);
    const shortPlan = planPhrases(g2p.toPhrases("Hello world."), opts);
    expect(shortPlan.gestures.some((g) => g.label === "ctrl-f0")).toBe(false);

    g2p.clearProsody();
  });
});
