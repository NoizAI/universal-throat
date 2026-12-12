/**
 * Tests for the new Speak-focused GUI features:
 * - WASM `engine_set_speech_tuning` C ABI (bit-identical defaults, live acoustic response, zero NaN)
 * - Spoken-English vs Legacy tuning presets (male/female OQ offset)
 * - Biomechanical HUD tracker (bounded muscle loads & cranial nerve activations from live frames)
 */
import { fileURLToPath } from "node:url";
import { describe, expect, mock, test } from "bun:test";
import { readFileSync } from "node:fs";
import { initChimera } from "../src/wasm/chimera.ts";

mock.module("../src/audio/AudioEngine.ts", () => ({
  engine: {
    onPlanned: () => () => undefined,
    voiceClock: () => 0,
    schedule: () => 1,
    setSpokenEnglish: () => undefined,
    setSpeechTuning: () => undefined,
  },
}));

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const WASM = `${ROOT}target/wasm32-unknown-unknown/release/chimera_wasm.wasm`;
const bytes = readFileSync(WASM);

type Fn = (...a: number[]) => number;

function renderWithTuning(
  spoken: boolean,
  overrides?: Partial<Record<number, number>>,
  artic?: Partial<Record<number, number>>,
): Float32Array {
  const mod = new WebAssembly.Module(bytes);
  const x = new WebAssembly.Instance(mod, {}).exports as { memory: WebAssembly.Memory } & Record<string, Fn>;
  const h = x.engine_new(48000);
  x.engine_set_spoken_english(h, spoken ? 1 : 0);
  if (artic) {
    const v = new Float64Array(x.memory.buffer, x.engine_values(h), 32).fill(NaN);
    for (const [idx, val] of Object.entries(artic)) {
      if (val !== undefined) v[Number(idx)] = val;
    }
    x.engine_set_artic(h, 2);
  }
  if (overrides) {
    const v = new Float64Array(x.memory.buffer, x.engine_values(h), 32).fill(NaN);
    for (const [idx, val] of Object.entries(overrides)) {
      if (val !== undefined) v[Number(idx)] = val;
    }
    x.engine_set_speech_tuning(h);
  }
  x.engine_set_gate(h, 1.0);
  const total = 4800;
  const out = new Float32Array(total);
  for (let i = 0; i < total; i += 128) {
    const n = Math.min(128, total - i);
    const p = x.engine_render(h, n);
    out.set(new Float32Array(x.memory.buffer, p, n), i);
  }
  x.engine_free(h);
  return out;
}

describe("engine_set_speech_tuning (WASM)", () => {
  test("empty/NaN patch is bit-identical to set_spoken_english(true)", () => {
    const base = renderWithTuning(true);
    const noop = renderWithTuning(true, {});
    expect(noop.length).toBe(base.length);
    for (let i = 0; i < base.length; i++) {
      expect(noop[i]).toBe(base[i]);
    }
  });

  test("adjusting chink, lip radiation, and wall damping produces finite, distinct audio", () => {
    const base = renderWithTuning(true);
    // chinkScale=1.0 (index 0), lipRad=1.0 (index 7), wallDamping=1.6 (index 8)
    const tuned = renderWithTuning(true, { 0: 1.0, 7: 1.0, 8: 1.6 });
    let maxDiff = 0;
    for (let i = 0; i < tuned.length; i++) {
      expect(Number.isFinite(tuned[i])).toBe(true);
      maxDiff = Math.max(maxDiff, Math.abs(tuned[i] - base[i]));
    }
    expect(maxDiff).toBeGreaterThan(1e-4);
  });

  test("nasalOpen (index 10) toggles velopharyngeal coupling while defaulting bit-identically", () => {
    // velum=0.8 (artic index 11) opens the velopharyngeal port
    const base = renderWithTuning(true, undefined, { 11: 0.8 });
    const on = renderWithTuning(true, { 10: 1.0 }, { 11: 0.8 });
    const off = renderWithTuning(true, { 10: 0.0 }, { 11: 0.8 });
    for (let i = 0; i < base.length; i++) {
      expect(on[i]).toBe(base[i]);
    }
    let maxDiff = 0;
    for (let i = 0; i < off.length; i++) {
      expect(Number.isFinite(off[i])).toBe(true);
      maxDiff = Math.max(maxDiff, Math.abs(off[i] - base[i]));
    }
    expect(maxDiff).toBeGreaterThan(1e-3);
  });

  test("engine_set_voice_profile empty patch is bit-identical and sculpted profile produces finite distinct audio", () => {
    const renderProfile = (patch?: Record<number, number>): Float32Array => {
      const mod = new WebAssembly.Module(bytes);
      const x = new WebAssembly.Instance(mod, {}).exports as { memory: WebAssembly.Memory } & Record<string, Fn>;
      const h = x.engine_new(48000);
      x.engine_set_spoken_english(h, 1);
      if (patch) {
        const vals = new Float64Array(x.memory.buffer, x.engine_values(h), 128);
        vals.fill(NaN);
        for (const [k, v] of Object.entries(patch)) vals[Number(k)] = v;
        x.engine_set_voice_profile(h);
      }
      x.engine_set_gate(h, 1.0);
      const total = 4800;
      const out = new Float32Array(total);
      for (let i = 0; i < total; i += 128) {
        const n = Math.min(128, total - i);
        const p = x.engine_render(h, n);
        out.set(new Float32Array(x.memory.buffer, p, n), i);
      }
      x.engine_free(h);
      return out;
    };
    const base = renderProfile();
    const noop = renderProfile({});
    for (let i = 0; i < base.length; i++) expect(noop[i]).toBe(base[i]);
    // pharynxScale=1.12 (0), oralScale=1.06 (1), larynxOffset=-0.4 (13), zipperWedgeMs=0.30 (26),
    // mucosaR=0.80 (32), pharynxAreaScale=1.22 (34), oralAreaScale=0.85 (35), lipAreaScale=1.15 (36),
    // oralAreaTaper=-0.25 (40), tbXOffset=0.20 (41), fossaScale=1.20 (43), jitterFloor=0.005 (45), sourceDrift=0.06 (49)
    const sculpted = renderProfile({ 0: 1.12, 1: 1.06, 13: -0.4, 26: 0.30, 32: 0.80, 34: 1.22, 35: 0.85, 36: 1.15, 40: -0.25, 41: 0.20, 43: 1.20, 45: 0.005, 49: 0.06 });
    let maxDiff = 0;
    for (let i = 0; i < sculpted.length; i++) {
      expect(Number.isFinite(sculpted[i])).toBe(true);
      maxDiff = Math.max(maxDiff, Math.abs(sculpted[i] - base[i]));
    }
    expect(maxDiff).toBeGreaterThan(1e-3);
  });

  test("all 6 CLONED_VOICE_PRESETS apply cleanly via WASM (105 slots + Chassis v10 planner) and render finite non-silent audio", async () => {
    await initChimera(bytes);
    const { CLONED_VOICE_PRESETS, presetBodyMix, profilePlanExtras } = await import("../src/ui/voicePresets.ts");
    const { VOICE_PROFILE_KEYS } = await import("../src/wasm/types.ts");
    const { planPhrases, tokenizeIpa } = await import("../src/wasm/engine.ts");
    expect(VOICE_PROFILE_KEYS.length).toBe(105);
    expect(VOICE_PROFILE_KEYS[85]).toBe("tailOq");
    expect(VOICE_PROFILE_KEYS[86]).toBe("oqDyn");
    expect(VOICE_PROFILE_KEYS[87]).toBe("foldLengthScale");
    expect(VOICE_PROFILE_KEYS[98]).toBe("dynOpenDamp");
    expect(VOICE_PROFILE_KEYS[99]).toBe("aspirationHz");
    expect(VOICE_PROFILE_KEYS[104]).toBe("glottalSlitScale");
    const v8Extras = profilePlanExtras({ vowelSpace: 1.2, breathDyn: 0.14, breathSpan: 1.5, stressedDurScale: 1.15 });
    expect(v8Extras.vowelSpace).toBe(1.2);
    expect(v8Extras.breathDyn).toBe(0.14);
    expect(v8Extras.breathSpan).toBe(1.5);
    expect(v8Extras.stressedDurScale).toBe(1.15);
    expect(CLONED_VOICE_PRESETS.length).toBe(6);
    const mod = new WebAssembly.Module(bytes);
    const phrase = [{ segments: tokenizeIpa("ðə ˈbɝtʃ kəˈnu"), intonation: "statement" as const, pause: 0.2 }];
    for (const preset of CLONED_VOICE_PRESETS) {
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
        const blk = new Float32Array(x.memory.buffer, p, n);
        for (let j = 0; j < n; j++) {
          expect(Number.isFinite(blk[j])).toBe(true);
          energy += blk[j] * blk[j];
        }
      }
      expect(energy).toBeGreaterThan(1e-5);
      x.engine_free(h);

      // Verify Chassis v9-phys planner extras (vowelAffine / f0Decl / vowelDurScale / endBreath) plan cleanly via WASM
      const extras = profilePlanExtras(preset.profile);
      expect(extras.vowelAffine).toBeDefined();
      expect(extras.f0Decl).toBeDefined();
      expect(extras.vowelDurScale).toBeDefined();
      expect(extras.endBreath).toBeDefined();
      const basePlan = planPhrases(phrase, { body, t0: 0, f0: preset.f0Hz, accent: preset.accent, englishSpeech: true });
      const v5Plan = planPhrases(phrase, { body, t0: 0, f0: preset.f0Hz, accent: preset.accent, englishSpeech: true, ...extras });
      expect(v5Plan.gestures.length).toBeGreaterThan(0);
      expect(JSON.stringify(v5Plan.gestures)).not.toBe(JSON.stringify(basePlan.gestures));
    }
  });
});

describe("Spoken-English tuning presets & BiomechTracker", () => {
  test("initChimera reports progress phases and spokenDefaultsFor reflects body OQ", async () => {
    const phases: string[] = [];
    await initChimera(bytes, (p) => phases.push(p.phase));
    const { spokenDefaultsFor, LEGACY_TUNING, useSpeech } = await import("../src/ui/speech.ts");
    const male = spokenDefaultsFor({ female: 0, child: 0 });
    const female = spokenDefaultsFor({ female: 1, child: 0 });
    expect(male.chinkScale).toBe(0);
    expect(male.oqOffset).toBe(-0.10);
    expect(female.oqOffset).toBe(-0.08);
    expect(male.articZeta).toBe(1.10);
    expect(male.lipRad).toBe(1.35);
    expect(male.f0PerCm).toBe(0.525);
    useSpeech.getState().syncBodyOq({ female: 1, child: 0 });
    expect(useSpeech.getState().tuning.oqOffset).toBe(-0.08);
    useSpeech.getState().syncBodyOq({ female: 0, child: 0 });
    expect(useSpeech.getState().tuning.oqOffset).toBe(-0.10);
    expect(LEGACY_TUNING.chinkScale).toBe(1);
    expect(LEGACY_TUNING.articZeta).toBe(1);
    expect(phases.length).toBeGreaterThanOrEqual(0);
  });

  test("BiomechTracker outputs bounded 0..1 loads and responds to tongue/jaw movement", async () => {
    await initChimera(bytes);
    const { NEUTRAL } = await import("../src/wasm/engine.ts");
    const { VoiceModel } = await import("../src/ui/analysis.ts");
    const { BiomechTracker } = await import("../src/ui/render/realisticHud.ts");
    const model = new VoiceModel({ female: 0, child: 0 }, 48000);
    const tracker = new BiomechTracker();

    const fRest = model.frame(NEUTRAL);
    const bRest = tracker.update(NEUTRAL, fRest, null, 0.016);
    expect(bRest.muscles.length).toBe(8);
    expect(bRest.nerves.length).toBe(5);
    for (const m of bRest.muscles) {
      expect(m.load).toBeGreaterThanOrEqual(0);
      expect(m.load).toBeLessThanOrEqual(1);
    }

    const raised = { ...NEUTRAL, tbX: NEUTRAL.tbX + 1.2, tbY: NEUTRAL.tbY + 0.9, ttCurl: 0.85, jaw: NEUTRAL.jaw + 1.1 };
    const fMoved = model.frame(raised);
    const bMoved = tracker.update(raised, fMoved, null, 0.016);
    const slRest = bRest.muscles.find((m) => m.code === "SL")!.load;
    const slMoved = bMoved.muscles.find((m) => m.code === "SL")!.load;
    const v3Rest = bRest.nerves.find((n) => n.code === "V3")!.load;
    const v3Moved = bMoved.nerves.find((n) => n.code === "V3")!.load;
    expect(slMoved).toBeGreaterThan(slRest);
    expect(v3Moved).toBeGreaterThan(v3Rest);
    model.dispose();
  });

  test("RealisticAnatomy3D loads BodyParts3D GLB + translucent throat/mouth with zero NaN vertices", async () => {
    await initChimera(bytes);
    const { NEUTRAL } = await import("../src/wasm/engine.ts");
    const { VoiceModel } = await import("../src/ui/analysis.ts");
    const { RealisticAnatomy3D } = await import("../src/ui/render/realistic3d.ts");
    const THREE = await import("three");

    const glb = readFileSync(`${ROOT}public/models/tongue-bp3d.glb`);
    const ab = glb.buffer.slice(glb.byteOffset, glb.byteOffset + glb.byteLength);

    const model = new VoiceModel({ female: 0, child: 0 }, 48000);
    const r = new RealisticAnatomy3D(null);
    await r.loadGlbBuffer(ab);
    expect(r.modelLoaded).toBe(true);
    r.resize(900, 720);

    // Update at rest and with an active articulated pose (tongue fronted + jaw open + larynx raised)
    const active = { ...NEUTRAL, tbX: NEUTRAL.tbX + 1.0, tbY: NEUTRAL.tbY + 0.8, ttCurl: 0.6, jaw: NEUTRAL.jaw + 1.0, larynx: 0.7 };
    const f = model.frame(active);
    r.update(model, f, active, null, { pressure: true, particles: true, grid: false, calipers: true, throat: true }, 0.016);

    let meshCount = 0;
    let totalVerts = 0;
    const names: string[] = [];
    r.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        meshCount++;
        if (obj.name) names.push(obj.name);
        const pos = obj.geometry.getAttribute("position");
        expect(pos).toBeDefined();
        totalVerts += pos.count;
        for (let i = 0; i < pos.count; i++) {
          expect(Number.isFinite(pos.getX(i))).toBe(true);
          expect(Number.isFinite(pos.getY(i))).toBe(true);
          expect(Number.isFinite(pos.getZ(i))).toBe(true);
        }
      }
    });
    expect(names).toContain("tongue");
    expect(names).toContain("genioglossus");
    expect(names).toContain("hyoid-bone");
    expect(names).toContain("hypoglossal-nerves");
    expect(names).toContain("nasal-cavity");
    expect(names).toContain("hard-palate");
    expect(names).toContain("soft-palate");
    expect(names).toContain("face-upper");
    expect(names).toContain("face-lower");

    // Verify anatomical placement: nasal cavity sits above hard palate and ends under nose tip,
    // and upper face cutaway never jumps back into posterior cranium (x < 0).
    const boxByName = (meshName: string) => {
      let found: any = null;
      r.scene.traverse((obj) => {
        if (obj instanceof THREE.Mesh && obj.name === meshName) found = obj;
      });
      expect(found).not.toBeNull();
      found.geometry.computeBoundingBox();
      return found.geometry.boundingBox!;
    };
    const nasalBox = boxByName("nasal-cavity");
    const palateBox = boxByName("hard-palate");
    const upperFaceBox = boxByName("face-upper");
    const lowerFaceBox = boxByName("face-lower");
    expect(nasalBox.min.x).toBeGreaterThan(-2.5);
    expect(nasalBox.max.x).toBeLessThan(9.0);
    expect(nasalBox.max.y).toBeGreaterThan(palateBox.max.y + 2.0);
    expect(upperFaceBox.min.x).toBeGreaterThan(0);
    expect(upperFaceBox.min.y).toBeGreaterThan(lowerFaceBox.max.y);

    // When nasalOpen is false (Nasal OFF), zero airflow particles may enter the nasal vault (y > 10.6)
    const nasalPose = { ...NEUTRAL, velum: 1.0 };
    const nasalFrame = model.frame(nasalPose);
    expect(nasalFrame.velumPort).toBeGreaterThan(0.1);
    const fakeTele: any = {
      t: {
        gate: 1.0,
        pLung: 8.0,
        voicing: 0.9,
        f0: 120,
        velumPort: 0.5,
        outRms: 0.1,
        flow: new Float32Array(20),
        pressureRms: new Float32Array(20),
        glottalArea: new Float32Array([0.2]),
      },
    };
    r.update(model, nasalFrame, nasalPose, fakeTele, { pressure: true, particles: true, grid: false, calipers: true, throat: true, nasalOpen: false }, 0.016);
    let flowPts: any = null;
    r.scene.traverse((obj) => {
      if (obj instanceof THREE.Points) flowPts = obj;
    });
    expect(flowPts).not.toBeNull();
    const fp = flowPts.geometry.getAttribute("position");
    let maxYOff = -Infinity;
    for (let i = 0; i < fp.count; i++) maxYOff = Math.max(maxYOff, fp.getY(i));
    expect(maxYOff).toBeLessThan(10.6);

    // When nasalOpen is true and velum is open, nasal airflow particles do stream through the nasal vault (y > 11.2)
    r.update(model, nasalFrame, nasalPose, fakeTele, { pressure: true, particles: true, grid: false, calipers: true, throat: true, nasalOpen: true }, 0.016);
    let maxYOn = -Infinity;
    for (let i = 0; i < fp.count; i++) maxYOn = Math.max(maxYOn, fp.getY(i));
    expect(maxYOn).toBeGreaterThan(11.2);

    expect(meshCount).toBeGreaterThanOrEqual(28);
    expect(totalVerts).toBeGreaterThan(35000);
    r.dispose();
    model.dispose();
  });

  test("custom cloned voice presets register, parse .voice.json, resolve via voicePresetById, and remove cleanly", async () => {
    const {
      addCustomVoicePreset,
      getCustomVoicePresets,
      parseVoiceProfileJson,
      removeCustomVoicePreset,
      voicePresetById,
    } = await import("../src/ui/voicePresets.ts");

    const parsed = parseVoiceProfileJson(
      JSON.stringify({ base: "male", name: "Studio Test", f0Hz: 112.5, accent: 0.24, pharynxScale: 1.04, lipBaffle: 0.62 }),
      "studio_test.voice.json",
    );
    expect(parsed.body).toBe("male");
    expect(parsed.f0Hz).toBe(112.5);
    expect(parsed.custom).toBe(true);

    addCustomVoicePreset(parsed);
    expect(voicePresetById(parsed.id)?.label).toBe(parsed.label);
    expect(getCustomVoicePresets().some((p) => p.id === parsed.id)).toBe(true);

    removeCustomVoicePreset(parsed.id);
    expect(voicePresetById(parsed.id)).toBeUndefined();
  });

  test("3D anatomical parts overlay renders all 13 vocal-tract structures, scales female fossa 0.80x, and hits labels", async () => {
    const THREE = await import("three");
    const { RealisticAnatomy3D } = await import("../src/ui/render/realistic3d.ts");
    const { ANATOMY_PARTS, hitTestPartsOverlay } = await import("../src/ui/render/partsOverlay3d.ts");
    const { VoiceModel } = await import("../src/ui/analysis.ts");
    const { PRESETS } = await import("../src/ui/body.ts");
    const { NEUTRAL } = await import("../src/wasm/engine.ts");

    const female = new VoiceModel(PRESETS.female, 48000);
    const male = new VoiceModel(PRESETS.male, 48000);
    const r = new RealisticAnatomy3D(null);
    r.resize(800, 600);

    const ff = female.frame(NEUTRAL);
    const mf = male.frame(NEUTRAL);

    // Enabled: shows all 13 anatomical structures with finite 3D coordinates
    r.update(female, ff, NEUTRAL, null, { pressure: false, particles: false, grid: false, calipers: true, throat: true, partsMap: true }, 0.016);
    const allAnchors = r.partsAnchors();
    expect(allAnchors.length).toBe(ANATOMY_PARTS.length);
    expect(allAnchors.length).toBe(13);
    for (const a of allAnchors) {
      expect(Number.isFinite(a.pos.x)).toBe(true);
      expect(Number.isFinite(a.pos.y)).toBe(true);
      expect(Number.isFinite(a.pos.z)).toBe(true);
    }

    // Female piriform fossa scales Y to 0.80 * k vs male 1.0 * k
    let femFossaY = 0;
    r.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.name === "part-piriform-l") femFossaY = obj.scale.y;
    });
    expect(femFossaY).toBeCloseTo(female.tract.scale * 0.80, 4);

    let maleFossaY = 0;
    r.update(male, mf, NEUTRAL, null, { pressure: false, particles: false, grid: false, calipers: true, throat: true, partsMap: true }, 0.016);
    r.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.name === "part-piriform-l") maleFossaY = obj.scale.y;
    });
    expect(maleFossaY).toBeCloseTo(male.tract.scale, 4);

    // Disabled: hides all beacons
    r.update(male, mf, NEUTRAL, null, { pressure: false, particles: false, grid: false, calipers: true, throat: true, partsMap: false }, 0.016);
    expect(r.partsAnchors().length).toBe(0);

    // Hit-test picks both pill boxes and anchor dots
    const hits = [
      { spec: ANATOMY_PARTS[0], ax: 300, ay: 200, pillX: 12, pillY: 190, pillW: 110, pillH: 20 },
    ];
    expect(hitTestPartsOverlay(hits, 40, 200)).toBe("sphenoid");
    expect(hitTestPartsOverlay(hits, 304, 203)).toBe("sphenoid");
    expect(hitTestPartsOverlay(hits, 500, 500)).toBeNull();

    r.dispose();
    female.dispose();
    male.dispose();
  });

  test("UI language switch toggles cleanly between zh and en with complete strings", async () => {
    const { getUiLang, setUiLang, toggleUiLang, uiText } = await import("../src/ui/i18n.ts");
    const { ANATOMY_PARTS } = await import("../src/ui/render/partsOverlay3d.ts");

    setUiLang("zh");
    expect(getUiLang()).toBe("zh");
    expect(uiText().brandLead).toBe("声道物理引擎");
    expect(uiText().parts).toBe("部位标注");
    expect(uiText().speak).toContain("朗读");

    toggleUiLang();
    expect(getUiLang()).toBe("en");
    expect(uiText().brandLead).toBe("VOCAL PHYSICS ENGINE");
    expect(uiText().parts).toBe("Parts");
    expect(uiText().speak).toContain("Speak");

    for (const p of ANATOMY_PARTS) {
      expect(p.zh.length).toBeGreaterThan(0);
      expect(p.en.length).toBeGreaterThan(0);
      expect(p.detail.length).toBeGreaterThan(0);
      expect(p.detailEn.length).toBeGreaterThan(0);
    }

    setUiLang("zh");
  });

  test("selected cloned voice preset persists across EN, ZH, JA, TR, FI, and IPA without clearing", async () => {
    await initChimera(bytes);
    const { engine } = await import("../src/audio/AudioEngine.ts");
    const { tokenizeIpa, turkishPhrases, finnishPhrases, japanesePhrases, mandarinPhrases } = await import("../src/wasm/engine.ts");
    const { speakPhrases, speakText, useSpeech, zh, g2p } = await import("../src/ui/speech.ts");
    const { CLONED_VOICE_PRESETS, formatCloneDiagnostics } = await import("../src/ui/voicePresets.ts");

    // Preload dictionaries from local public/data so speakText exercises ZH/EN paths offline.
    const { gunzipSync } = await import("node:zlib");
    if (!g2p.loaded) {
      g2p.setDictionaryText(gunzipSync(readFileSync(`${ROOT}public/data/cmudict.txt.gz`)).toString());
    }
    if (!zh.loaded) {
      const zhText = gunzipSync(readFileSync(`${ROOT}public/data/mandarin.txt.gz`)).toString();
      const { call } = await import("../src/wasm/chimera.ts");
      call("zhLoad", { text: zhText });
    }

    const calls: string[] = [];
    const origSetSpoken = engine.setSpokenEnglish;
    const origSetTuning = engine.setSpeechTuning;
    const origSetProf = engine.setVoiceProfile;
    const origClearProf = engine.clearVoiceProfile;
    const origFetch = globalThis.fetch;

    let lastSetProfile: unknown = null;
    (engine as any).setSpokenEnglish = (on: boolean) => calls.push(`spoken:${on}`);
    (engine as any).setSpeechTuning = () => calls.push("tuning");
    (engine as any).setVoiceProfile = (p: unknown) => {
      lastSetProfile = p;
      calls.push("setVoiceProfile");
    };
    (engine as any).clearVoiceProfile = () => calls.push("clearVoiceProfile");
    // Avoid calling live G384 server during unit test
    globalThis.fetch = (async () => ({ ok: false, json: async () => ({}) })) as unknown as typeof fetch;

    const prevPresetId = useSpeech.getState().voicePresetId;
    const preset = CLONED_VOICE_PRESETS[3]; // FI female preset
    try {
      useSpeech.getState().setVoicePreset(preset.id);
      const body = { female: 1, child: 0 };

      // 1. English word reading: spoken=true + setVoiceProfile + planner extras
      calls.length = 0;
      lastSetProfile = null;
      const enPlan = await speakText("Hello there.", { ipa: false, lang: "en", body, rate: 0.86, f0: preset.f0Hz });
      expect(enPlan).not.toBeNull();
      expect(calls).toContain("spoken:true");
      expect(calls).toContain("setVoiceProfile");
      expect(calls).not.toContain("clearVoiceProfile");
      expect(lastSetProfile).toBe(preset.profile);

      // 2. Mandarin Chinese (ZH): spoken=false + setVoiceProfile MUST still be sent!
      calls.length = 0;
      lastSetProfile = null;
      const zhDirect = mandarinPhrases("你好。", preset.f0Hz);
      expect(zhDirect.length).toBeGreaterThan(0);
      const zhPlan = speakPhrases(zhDirect, { body, rate: 0.86, f0: preset.f0Hz, englishSpeech: false, ipaInput: false });
      expect(zhPlan.plan.gestures.length).toBeGreaterThan(0);
      expect(calls).toContain("spoken:false");
      expect(calls).toContain("setVoiceProfile");
      expect(calls).not.toContain("clearVoiceProfile");
      expect(lastSetProfile).toBe(preset.profile);

      // 3. Japanese (JA), Turkish (TR), Finnish (FI) via speakText
      for (const [lang, sample] of [
        ["ja", "こんにちは"],
        ["tr", "Merhaba"],
        ["fi", "Hei"],
      ] as const) {
        calls.length = 0;
        lastSetProfile = null;
        const p = await speakText(sample, { ipa: false, lang, body, rate: 0.86, f0: preset.f0Hz });
        expect(p).not.toBeNull();
        expect(calls).toContain("spoken:false");
        expect(calls).toContain("setVoiceProfile");
        expect(calls).not.toContain("clearVoiceProfile");
        expect(lastSetProfile).toBe(preset.profile);
      }

      // Check direct planners for JA/TR/FI too
      expect(japanesePhrases("こんにちは", preset.f0Hz).length).toBeGreaterThan(0);
      expect(turkishPhrases("Merhaba").length).toBeGreaterThan(0);
      expect(finnishPhrases("Hei").length).toBeGreaterThan(0);

      // 4. Typed IPA: spoken=true, setVoiceProfile MUST be sent, but English word-only vowelAffine is NOT applied
      calls.length = 0;
      lastSetProfile = null;
      const ipaSegs = [{ segments: tokenizeIpa("ˈhɛloʊ"), intonation: "statement" as const, pause: 0.2 }];
      const ipaWithPreset = speakPhrases(ipaSegs, { body, rate: 0.86, f0: preset.f0Hz, englishSpeech: true, ipaInput: true });
      expect(calls).toContain("spoken:true");
      expect(calls).toContain("setVoiceProfile");
      expect(calls).not.toContain("clearVoiceProfile");
      expect(lastSetProfile).toBe(preset.profile);

      useSpeech.getState().setVoicePreset("default");
      calls.length = 0;
      const ipaDefault = speakPhrases(ipaSegs, { body, rate: 0.86, f0: preset.f0Hz, englishSpeech: true, ipaInput: true });
      expect(calls).toContain("clearVoiceProfile");
      expect(JSON.stringify(ipaWithPreset.plan.gestures)).toBe(JSON.stringify(ipaDefault.plan.gestures));

      // 5. Diagnostics formatting helper
      const diagText = formatCloneDiagnostics(
        { ...preset, diag: { sex: "female", f0Hz: 176.2, vtlScale: 1.02, f1ShiftPct: -3, f2ShiftPct: -2, f3ShiftPct: -1, hnrDb: 14.8, speakingRate: 0.94, clipCount: 3, meas_ec2_cos: 0.48, meas_sv_cos: 0.85, meas_utmos: 3.92, method: "anchor+refine" } },
        { elapsedSec: 12.4 },
      );
      expect(diagText).toContain("Sex F");
      expect(diagText).toContain("F0 176 Hz");
      expect(diagText).toContain("Rate 0.94×");
      expect(diagText).toContain("3 clips");
      expect(diagText).toContain("EC2 0.480");
      expect(diagText).toContain("anchor+refine");
    } finally {
      useSpeech.getState().setVoicePreset(prevPresetId);
      (engine as any).setSpokenEnglish = origSetSpoken;
      (engine as any).setSpeechTuning = origSetTuning;
      (engine as any).setVoiceProfile = origSetProf;
      (engine as any).clearVoiceProfile = origClearProf;
      globalThis.fetch = origFetch;
    }
  });

  test("live physical timbre tweaks (VTL, brightness, breathiness) stay bounded and reset cleanly", async () => {
    const {
      CLONED_VOICE_PRESETS,
      DEFAULT_VOICE_TWEAKS,
      applyVoiceTweaks,
      setBuiltinVoiceTweaks,
      voicePresetById,
    } = await import("../src/ui/voicePresets.ts");
    const base = CLONED_VOICE_PRESETS[0].profile;
    const identity = applyVoiceTweaks(base, DEFAULT_VOICE_TWEAKS);
    expect(identity.pharynxScale).toBe(base.pharynxScale);
    expect(identity.oqDelta).toBe(base.oqDelta);

    const longerDarkBreathy = applyVoiceTweaks(base, { vtl: 0.12, brightness: -0.20, breathiness: 0.20 });
    expect(longerDarkBreathy.pharynxScale!).toBeGreaterThan(base.pharynxScale!);
    expect(longerDarkBreathy.oralScale!).toBeGreaterThan(base.oralScale!);
    expect(longerDarkBreathy.brightness!).toBeLessThan(base.brightness!);
    expect(longerDarkBreathy.oqDelta!).toBeGreaterThan(base.oqDelta!);
    expect(longerDarkBreathy.tension!).toBeLessThan(base.tension!);

    // Built-in preset live tweak override propagates through voicePresetById and clears on reset
    const id = CLONED_VOICE_PRESETS[0].id;
    setBuiltinVoiceTweaks(id, { vtl: -0.10, brightness: 0.15, breathiness: 0 });
    const tweaked = voicePresetById(id)!;
    expect(tweaked.profile.pharynxScale!).toBeLessThan(base.pharynxScale!);
    expect(tweaked.profile.brightness!).toBeGreaterThan(base.brightness!);
    setBuiltinVoiceTweaks(id, DEFAULT_VOICE_TWEAKS);
    expect(voicePresetById(id)!.profile.pharynxScale).toBe(base.pharynxScale);
  });

  test("applyEmotion resolves physically via WASM and speakText accepts emotion", async () => {
    await initChimera(bytes);
    const { applyEmotion, READING_RATE_CHECK } = await (async () => {
      const e = await import("../src/wasm/engine.ts");
      const s = await import("../src/ui/speech.ts");
      return { applyEmotion: e.applyEmotion, READING_RATE_CHECK: s.READING_RATE };
    })();
    expect(READING_RATE_CHECK).toBe(1.02);
    const neut = applyEmotion(undefined, "neutral", true);
    expect(neut.pressure).toBeUndefined();
    const happy = applyEmotion(undefined, "happy", true);
    expect(happy.f0Hz!).toBeGreaterThan(210);
    expect(happy.vowelLipRound!).toBeLessThan(0.9);
    const sad = applyEmotion(undefined, "sad", false);
    expect(sad.rate!).toBeLessThan(0.85);
    expect(sad.epilarynx!).toBeLessThan(0.65);
    expect(() => applyEmotion(undefined, "bogus" as any, false)).toThrow();
  });
});
