import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { initChimera } from "../src/wasm/chimera.ts";
import { VOICE_PROFILE_KEYS } from "../src/wasm/types.ts";
import {
  JAPANESE_VOICE_PRESETS,
  defaultJapanesePresetId,
  isEnglishClonePreset,
  isJapaneseVoicePreset,
  isMandarinVoicePreset,
  presetBodyMix,
  voicePresetById,
} from "../src/ui/voicePresets.ts";

type Fn = (...a: number[]) => number;
const bytes = readFileSync(new URL("../src/wasm/chimera.wasm", import.meta.url));

describe("curated Japanese voice presets", () => {
  test("all 4 JAPANESE_VOICE_PRESETS resolve cleanly, map default selection by body, and render finite non-silent audio in WASM", async () => {
    await initChimera(bytes);
    expect(JAPANESE_VOICE_PRESETS.length).toBe(4);
    expect(defaultJapanesePresetId({ female: 1, child: 0 })).toBe("ja_haruka");
    expect(defaultJapanesePresetId({ female: 0, child: 0 })).toBe("ja_kenji");

    const mod = new WebAssembly.Module(bytes);
    for (const preset of JAPANESE_VOICE_PRESETS) {
      expect(isJapaneseVoicePreset(preset.id)).toBe(true);
      expect(isMandarinVoicePreset(preset.id)).toBe(false);
      expect(isEnglishClonePreset(preset.id)).toBe(false);
      expect(voicePresetById(preset.id)?.id).toBe(preset.id);

      const body = presetBodyMix(preset);
      const x = new WebAssembly.Instance(mod, {}).exports as { memory: WebAssembly.Memory } & Record<string, Fn>;
      const h = x.engine_new(48000);
      if (body.female > 0 || body.child > 0) x.engine_set_body(h, body.female, body.child);
      x.engine_set_spoken_english(h, 1);
      const vals = new Float64Array(x.memory.buffer, x.engine_values(h), 128).fill(NaN);
      for (const [k, v] of Object.entries(preset.profile)) {
        const idx = VOICE_PROFILE_KEYS.indexOf(k);
        if (idx >= 0 && typeof v === "number") vals[idx] = v;
      }
      x.engine_set_voice_profile(h);
      x.engine_set_gate(h, 1.0);

      let energy = 0;
      for (let i = 0; i < 2400; i += 128) {
        const n = Math.min(128, 2400 - i);
        const p = x.engine_render(h, n);
        const buf = new Float32Array(x.memory.buffer, p, n);
        for (let j = 0; j < n; j++) {
          expect(Number.isFinite(buf[j])).toBe(true);
          energy += buf[j] * buf[j];
        }
      }
      expect(energy).toBeGreaterThan(1e-4);
      x.engine_free(h);
    }
  });
});
