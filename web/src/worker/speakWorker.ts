/**
 * Dedicated Web Worker for Speak-mode neural rendering (`raw FDTD + CHCV0007`, with an extension
 * hook for whole-phrase non-causal `CHCV0008`).
 *
 * Keeps heavy neural synthesis completely off the 2.667 ms AudioWorklet callback thread:
 * - Renders 48 kHz Float32Array PCM in 768-sample chunks (aligned to CHCV0007's 256-sample hop).
 * - Trims algorithmic cavity pre-roll silence (`engine_cavity_latency_samples`) so acoustic
 *   playback sample 0 aligns 1:1 with vocal-tract telemetry `clock = 0.0` (0 ms lip-sync drift).
 * - Streams transferable PCM chunks + telemetry frames directly to the AudioWorklet over a
 *   dedicated `MessageChannel`, honoring ring-buffer backpressure and instant generation-id cancel.
 */
import { writeGestures, CONTROL_KEYS } from "../wasm/wire.ts";
import { TELE_HEADER, TELE_LABELS, decodeTelemetry, telemetryLength } from "../worklet/telemetry.ts";
import { VOICE_PROFILE_KEYS, type BodyMix } from "../wasm/types.ts";
import { Chcv8WebGpuEngine } from "../webgpu/chcv8Engine.ts";
import { VoiceCloneCpuEngine } from "../webgpu/voiceCloneCpu.ts";
import { VoiceCloneWebGpuEngine } from "../webgpu/voiceCloneEngine.ts";
import { maybeGunzip } from "../webgpu/voiceCloneParser.ts";
import {
  SPEAK_CHUNK_SAMPLES,
  SPEAK_LEAD_S,
  SPEAK_LOW_WATER_SAMPLES,
  SPEAK_MAX_BUFFERED_SAMPLES,
  SPEAK_PREBUFFER_SAMPLES,
  SPEAK_SAMPLE_RATE,
  SPEAK_TAIL_S,
  type EnrollPcmClipPayload,
  type FromSpeakWorker,
  type SpeakEngineState,
  type SpeakRequestPayload,
  type SpeakTeleFrame,
  type ToSpeakWorker,
  type VoiceClonePackPayload,
  type WorkletToWorker,
  type WorkerToWorklet,
} from "./speakProtocol.ts";

type Fn = (...a: number[]) => number;
type Exports = { memory: WebAssembly.Memory } & Record<string, Fn>;

const ARTIC_KEYS = CONTROL_KEYS.slice(0, 17);
const SOURCE_KEYS = [
  "f0",
  "glide",
  "pressure",
  "breathiness",
  "tension",
  "fry",
  "roughness",
  "vibratoDepth",
  "vibratoRate",
  "drift",
  "voiced",
  "brightness",
];
/** Fields preserved from `set_spoken_english(true)` unless overridden by profile/tuning. */
const SPOKEN_PROTECTED_SOURCE = new Set(["breathiness", "tension", "brightness"]);
const SPEECH_TUNING_KEYS = [
  "chinkScale",
  "oqOffset",
  "f0PerCm",
  "effortSharp",
  "sheenScale",
  "phraseRough",
  "articZeta",
  "lipRad",
  "wallDamping",
  "turbScale",
  "nasalOpen",
];
const MAX_GESTURES = 4000;
const STATS_INTERVAL_CHUNKS = 8;

interface ActiveJob {
  streamId: number;
  planId: number;
  renderMode: "stream" | "phrase";
  planOffset: number;
  planEnd: number;
  latencySamples: number;
  latencyToSkip: number;
  totalSamples: number;
  rawTotal: number;
  rawRendered: number;
  emittedSamples: number;
  pendingTele: SpeakTeleFrame[];
  phraseChunks: Float32Array[];
  phraseTele: SpeakTeleFrame[];
  phraseCursor: number;
  phraseProcessed: boolean;
  phraseProcessing: boolean;
  voiceClonePack?: VoiceClonePackPayload;
  voiceCloneModelUrl?: string;
  body: BodyMix;
  cavityLang: number;
  cavityEmotion: number;
  cavityEmotionIntensity: number;
  startWallMs: number;
  firstChunkMs: number;
  renderCpuMs: number;
  chunkCount: number;
  backend?: "webgpu" | "wasm-cpu";
  waitingForCredit: boolean;
  bufferedEstimate: number;
}

// Minimal worker global scope typing (tsconfig uses DOM lib without WebWorker).
interface WorkerGlobal {
  onmessage: ((ev: MessageEvent<ToSpeakWorker>) => void) | null;
  postMessage: (msg: FromSpeakWorker, transfer?: Transferable[]) => void;
}
declare const self: WorkerGlobal;

let x: Exports | null = null;
let h = 0;
let workerRate = SPEAK_SAMPLE_RATE;
let workletPort: MessagePort | null = null;
let dirty = false;
let currentBody: BodyMix = { female: 0, child: 0 };
let loadedCavityVersion = 0;
let loadedCjkLoraVersion = 0;
let cachedCjkLoraBytes: Uint8Array | null = null;
let wasmHasCpuCjkLora = false;
let loadedZhCavityVersion = 0;
let cachedZhCavityBytes: Uint8Array | null = null;
let wasmHasCpuZhCavity = false;
let loadedJaCavityVersion = 0;
let cachedJaCavityBytes: Uint8Array | null = null;
let wasmHasCpuJaCavity = false;
let minStreamId = 0;
let active: ActiveJob | null = null;
let tickQueued = false;

// Optional WebGPU accelerator for `CHCV0008` (S1 + RFM + Vocos-24k). Transparently falls back to
// WASM SIMD128 if WebGPU is unavailable, software-only, lost, or errors during execution.
let gpuEngine: Chcv8WebGpuEngine | null = null;
let zhGpuEngine: Chcv8WebGpuEngine | null = null;
let zhGpuInitSeq = 0;
let zhGpuInitPromise: Promise<void> | null = null;
let jaGpuEngine: Chcv8WebGpuEngine | null = null;
let jaGpuInitSeq = 0;
let jaGpuInitPromise: Promise<void> | null = null;

// Lazy-loaded 100% browser-side `CHVC0002` Voice Clone engine (shares WebGPU device when available,
// transparent pure-TS CPU fallback otherwise). Never loaded unless user enrolls or speaks a clone.
let vcGpuEngine: VoiceCloneWebGpuEngine | null = null;
let vcCpuEngine: VoiceCloneCpuEngine | null = null;
let vcModelUrlLoaded = "";
let vcInitPromise: Promise<{ gpu: VoiceCloneWebGpuEngine | null; cpu: VoiceCloneCpuEngine | null }> | null = null;

const VC_CACHE_NAME = "ut-data-v1";
const _vcEnv = (import.meta as { env?: { BASE_URL?: string } }).env;
const VC_LOCAL_DATA_BASE = `${_vcEnv?.BASE_URL ?? "/"}data/`;
const VC_DATA_VERSIONS: Readonly<Record<string, string>> =
  typeof __UT_DATA_VERSIONS__ !== "undefined" && __UT_DATA_VERSIONS__ ? __UT_DATA_VERSIONS__ : {};

function versionedVoiceCloneUrl(url: string): string {
  if (/[?&]v=/.test(url)) return url;
  const ver = VC_DATA_VERSIONS["voice-clone.chvc.gz"];
  if (!ver) return url;
  return `${url}${url.includes("?") ? "&" : "?"}v=${ver}`;
}

async function fetchVoiceCloneBundle(modelUrl: string): Promise<Uint8Array> {
  const targetUrl = versionedVoiceCloneUrl(modelUrl);
  const origin = (globalThis as { location?: { origin?: string } }).location?.origin;
  const localFallback = versionedVoiceCloneUrl(
    origin
      ? new URL(`${VC_LOCAL_DATA_BASE}voice-clone.chvc.gz`, origin).href
      : `${VC_LOCAL_DATA_BASE}voice-clone.chvc.gz`,
  );

  const tryFetchCached = async (url: string): Promise<ArrayBuffer> => {
    if (typeof caches !== "undefined") {
      try {
        const cache = await caches.open(VC_CACHE_NAME);
        const cached = await cache.match(url);
        if (cached && cached.ok) return await cached.arrayBuffer();
      } catch {
        // Cache API unavailable; fall through to network fetch.
      }
    }
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Voice clone model not found at ${url} (HTTP ${resp.status})`);
    }
    const buf = await resp.arrayBuffer();
    if (typeof caches !== "undefined") {
      try {
        const cache = await caches.open(VC_CACHE_NAME);
        await cache.put(
          url,
          new Response(buf.slice(0), { status: 200, headers: { "Content-Type": "application/octet-stream" } }),
        );
        const keys = await cache.keys();
        for (const req of keys) {
          if (req.url === url || req.url.endsWith(url)) continue;
          const clean = req.url.split(/[?#]/, 1)[0] ?? "";
          if (clean.endsWith("/voice-clone.chvc.gz") || clean === "voice-clone.chvc.gz") {
            await cache.delete(req);
          }
        }
      } catch {
        // Ignore cache write/evict errors.
      }
    }
    return buf;
  };

  let buf: ArrayBuffer;
  try {
    buf = await tryFetchCached(targetUrl);
  } catch (err) {
    if (localFallback !== targetUrl) {
      buf = await tryFetchCached(localFallback);
    } else {
      throw err;
    }
  }
  return maybeGunzip(new Uint8Array(buf));
}

async function ensureVoiceCloneEngine(
  modelUrl = "/data/voice-clone.chvc.gz",
): Promise<{ gpu: VoiceCloneWebGpuEngine | null; cpu: VoiceCloneCpuEngine | null }> {
  if ((vcGpuEngine || vcCpuEngine) && vcModelUrlLoaded === modelUrl) {
    return { gpu: vcGpuEngine, cpu: vcCpuEngine };
  }
  if (vcInitPromise && vcModelUrlLoaded === modelUrl) return vcInitPromise;
  vcModelUrlLoaded = modelUrl;
  vcInitPromise = (async () => {
    const raw = await fetchVoiceCloneBundle(modelUrl);
    if (gpuInitPromise) {
      try {
        await gpuInitPromise;
      } catch {
        // proceed independently
      }
    }
    try {
      const shared = gpuEngine
        ? { device: gpuEngine.device, hasShaderF16: gpuEngine.hasShaderF16 }
        : undefined;
      const g = await VoiceCloneWebGpuEngine.create(raw, shared);
      if (g) {
        vcGpuEngine = g;
        vcCpuEngine = null;
        return { gpu: g, cpu: null };
      }
    } catch (err) {
      console.warn("voice-clone WebGPU init failed, falling back to CPU:", err);
    }
    const c = new VoiceCloneCpuEngine(raw);
    vcCpuEngine = c;
    vcGpuEngine = null;
    return { gpu: null, cpu: c };
  })();
  try {
    return await vcInitPromise;
  } catch (err) {
    vcInitPromise = null;
    vcModelUrlLoaded = "";
    throw err;
  }
}

async function handleEnrollVoiceClone(m: {
  reqId: number;
  name: string;
  sexHint?: "male" | "female";
  clips: EnrollPcmClipPayload[];
  modelUrl: string;
}): Promise<void> {
  const t0 = performance.now();
  try {
    const { gpu, cpu } = await ensureVoiceCloneEngine(m.modelUrl);
    let pack: VoiceClonePackPayload;
    let backend: "webgpu" | "cpu";
    if (gpu) {
      pack = await gpu.enrollSpeaker(m.clips, { name: m.name, sexHint: m.sexHint });
      backend = "webgpu";
    } else if (cpu) {
      pack = cpu.enrollSpeaker(m.clips, { name: m.name, sexHint: m.sexHint });
      backend = "cpu";
    } else {
      throw new Error("Voice clone engine failed to initialize");
    }
    const cCopy = pack.cSpk.slice();
    const rCopy = pack.rTot.slice();
    self.postMessage(
      {
        type: "voiceCloneEnrolled",
        reqId: m.reqId,
        ok: true,
        pack: { name: pack.name, f0PriorHz: pack.f0PriorHz, sex: pack.sex, cSpk: cCopy, rTot: rCopy },
        backend,
        elapsedMs: Math.round(performance.now() - t0),
      },
      [cCopy.buffer as ArrayBuffer, rCopy.buffer as ArrayBuffer],
    );
  } catch (err) {
    postMain({
      type: "voiceCloneEnrolled",
      reqId: m.reqId,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
}
let gpuInitPromise: Promise<void> | null = null;
let gpuInitSeq = 0;
let gpuInFlight: Promise<void> = Promise.resolve();
let wasmHasCpuCavity = false;
let pendingCpuWeights: Array<{ version: number; resolve: (ok: boolean) => void }> = [];

function resolvePendingCpuWeights(ok: boolean): void {
  if (pendingCpuWeights.length === 0) return;
  const list = pendingCpuWeights;
  pendingCpuWeights = [];
  for (const p of list) p.resolve(ok);
}

function isChcv8Blob(bytes: Uint8Array): boolean {
  return (
    bytes.length >= 12 &&
    bytes[0] === 0x43 && // C
    bytes[1] === 0x48 && // H
    bytes[2] === 0x43 && // C
    bytes[3] === 0x56 && // V
    bytes[4] === 0x30 && // 0
    bytes[5] === 0x30 && // 0
    bytes[6] === 0x30 && // 0
    bytes[7] === 0x38 // 8
  );
}

function loadWasmCjkLora(bytes: Uint8Array | null): boolean {
  if (!x || !h || typeof x.engine_set_cavity_cjk_lora !== "function") return false;
  if (!bytes || bytes.length === 0) {
    x.engine_set_cavity_cjk_lora(h, 0, 0);
    wasmHasCpuCjkLora = false;
    return true;
  }
  const p = x.chimera_alloc(bytes.length);
  new Uint8Array(mem(), p, bytes.length).set(bytes);
  const ok = x.engine_set_cavity_cjk_lora(h, p, bytes.length) !== 0;
  x.chimera_free(p, bytes.length);
  wasmHasCpuCjkLora = ok;
  return ok;
}

function loadWasmZhCavityFull(bytes: Uint8Array | null): boolean {
  if (!x || !h || typeof x.engine_set_cavity_zh !== "function") return false;
  if (!bytes || bytes.length === 0) {
    x.engine_set_cavity_zh(h, 0, 0);
    wasmHasCpuZhCavity = false;
    return true;
  }
  const p = x.chimera_alloc(bytes.length);
  new Uint8Array(mem(), p, bytes.length).set(bytes);
  const ok = x.engine_set_cavity_zh(h, p, bytes.length) !== 0;
  x.chimera_free(p, bytes.length);
  wasmHasCpuZhCavity = ok;
  return ok;
}

function loadWasmZhCavityDspOnly(bytes: Uint8Array): boolean {
  if (!x || !h || typeof x.engine_set_cavity_zh_dsp_only !== "function") {
    return loadWasmZhCavityFull(bytes);
  }
  const v4Len = new DataView(bytes.buffer, bytes.byteOffset + 8, 4).getUint32(0, true);
  const prefixLen = Math.min(bytes.length, 12 + v4Len + 512 * 1024);
  const p = x.chimera_alloc(prefixLen);
  new Uint8Array(mem(), p, prefixLen).set(bytes.subarray(0, prefixLen));
  const ok = x.engine_set_cavity_zh_dsp_only(h, p, prefixLen) !== 0;
  x.chimera_free(p, prefixLen);
  if (!ok) return loadWasmZhCavityFull(bytes);
  wasmHasCpuZhCavity = false;
  return true;
}

function disposeZhGpuEngine(): void {
  zhGpuInitSeq++;
  zhGpuInitPromise = null;
  if (zhGpuEngine) {
    try {
      zhGpuEngine.dispose();
    } catch {
      // Ignore cleanup errors on already-lost GPU devices.
    }
    zhGpuEngine = null;
  }
}

function startZhGpuEngineInit(bytes: Uint8Array): void {
  disposeZhGpuEngine();
  const seq = zhGpuInitSeq;
  zhGpuInitPromise = Chcv8WebGpuEngine.create(bytes)
    .then((eng) => {
      if (seq !== zhGpuInitSeq) {
        eng?.dispose();
        return;
      }
      zhGpuEngine = eng;
      if (eng) {
        console.info(`[CHCV0008-ZH] WebGPU ready: ${eng.adapterName} (f16=${eng.hasShaderF16}, s1=${eng.hasS1})`);
        eng.device.lost.then((info) => {
          console.warn("[CHCV0008-ZH] WebGPU device lost:", info?.message ?? "unknown");
          if (zhGpuEngine === eng) zhGpuEngine = null;
        });
      }
      if ((!eng || !eng.hasS1) && !wasmHasCpuZhCavity && cachedZhCavityBytes) {
        loadWasmZhCavityFull(cachedZhCavityBytes);
      }
    })
    .catch((err) => {
      if (seq === zhGpuInitSeq) {
        console.warn("[CHCV0008-ZH] WebGPU init failed; using WASM CPU fallback:", err);
        zhGpuEngine = null;
        if (!wasmHasCpuZhCavity && cachedZhCavityBytes) {
          loadWasmZhCavityFull(cachedZhCavityBytes);
        }
      }
    });
}

function loadWasmJaCavityFull(bytes: Uint8Array | null): boolean {
  if (!x || !h || typeof x.engine_set_cavity_ja !== "function") return false;
  if (!bytes || bytes.length === 0) {
    x.engine_set_cavity_ja(h, 0, 0);
    wasmHasCpuJaCavity = false;
    return true;
  }
  const p = x.chimera_alloc(bytes.length);
  new Uint8Array(mem(), p, bytes.length).set(bytes);
  const ok = x.engine_set_cavity_ja(h, p, bytes.length) !== 0;
  x.chimera_free(p, bytes.length);
  wasmHasCpuJaCavity = ok;
  return ok;
}

function loadWasmJaCavityDspOnly(bytes: Uint8Array): boolean {
  if (!x || !h || typeof x.engine_set_cavity_ja_dsp_only !== "function") {
    return loadWasmJaCavityFull(bytes);
  }
  const v4Len = new DataView(bytes.buffer, bytes.byteOffset + 8, 4).getUint32(0, true);
  const prefixLen = Math.min(bytes.length, 12 + v4Len + 512 * 1024);
  const p = x.chimera_alloc(prefixLen);
  new Uint8Array(mem(), p, prefixLen).set(bytes.subarray(0, prefixLen));
  const ok = x.engine_set_cavity_ja_dsp_only(h, p, prefixLen) !== 0;
  x.chimera_free(p, prefixLen);
  if (!ok) return loadWasmJaCavityFull(bytes);
  wasmHasCpuJaCavity = false;
  return true;
}

function disposeJaGpuEngine(): void {
  jaGpuInitSeq++;
  jaGpuInitPromise = null;
  if (jaGpuEngine) {
    try {
      jaGpuEngine.dispose();
    } catch {
      // Ignore cleanup errors on already-lost GPU devices.
    }
    jaGpuEngine = null;
  }
}

function startJaGpuEngineInit(bytes: Uint8Array): void {
  disposeJaGpuEngine();
  const seq = jaGpuInitSeq;
  jaGpuInitPromise = Chcv8WebGpuEngine.create(bytes)
    .then((eng) => {
      if (seq !== jaGpuInitSeq) {
        eng?.dispose();
        return;
      }
      jaGpuEngine = eng;
      if (eng) {
        console.info(`[CHCV0008-JA] WebGPU ready: ${eng.adapterName} (f16=${eng.hasShaderF16}, s1=${eng.hasS1})`);
        eng.device.lost.then((info) => {
          console.warn("[CHCV0008-JA] WebGPU device lost:", info?.message ?? "unknown");
          if (jaGpuEngine === eng) jaGpuEngine = null;
        });
      }
      if ((!eng || !eng.hasS1) && !wasmHasCpuJaCavity && cachedJaCavityBytes) {
        loadWasmJaCavityFull(cachedJaCavityBytes);
      }
    })
    .catch((err) => {
      if (seq === jaGpuInitSeq) {
        console.warn("[CHCV0008-JA] WebGPU init failed; using WASM CPU fallback:", err);
        jaGpuEngine = null;
        if (!wasmHasCpuJaCavity && cachedJaCavityBytes) {
          loadWasmJaCavityFull(cachedJaCavityBytes);
        }
      }
    });
}

function loadWasmCavityFull(bytes: Uint8Array): boolean {
  if (!x || !h) return false;
  const p = x.chimera_alloc(bytes.length);
  new Uint8Array(mem(), p, bytes.length).set(bytes);
  const ok = x.engine_set_cavity_weights(h, p, bytes.length) !== 0;
  x.chimera_free(p, bytes.length);
  wasmHasCpuCavity = ok;
  return ok;
}

function loadWasmCavityDspOnly(bytes: Uint8Array): boolean {
  if (!x || !h || typeof x.engine_set_cavity_weights_dsp_only !== "function") {
    return loadWasmCavityFull(bytes);
  }
  const v4Len = new DataView(bytes.buffer, bytes.byteOffset + 8, 4).getUint32(0, true);
  // Copy only the leading prefix (header + embedded CHCV0004 + ~207 KB DSP tables/fstem) so
  // Worker WASM linear memory never grows by the 80 MB blob or ~165 MB CPU neural matrices.
  const prefixLen = Math.min(bytes.length, 12 + v4Len + 512 * 1024);
  const p = x.chimera_alloc(prefixLen);
  new Uint8Array(mem(), p, prefixLen).set(bytes.subarray(0, prefixLen));
  const ok = x.engine_set_cavity_weights_dsp_only(h, p, prefixLen) !== 0;
  x.chimera_free(p, prefixLen);
  if (!ok) {
    return loadWasmCavityFull(bytes);
  }
  wasmHasCpuCavity = false;
  return true;
}

function requestCpuCavityWeights(version: number): Promise<boolean> {
  if (wasmHasCpuCavity) return Promise.resolve(true);
  if (version <= 0 || version !== loadedCavityVersion) return Promise.resolve(false);
  return new Promise<boolean>((resolve) => {
    const first = pendingCpuWeights.length === 0;
    const entry = {
      version,
      resolve: (ok: boolean) => {
        clearTimeout(timer);
        resolve(ok);
      },
    };
    const timer = setTimeout(() => {
      const idx = pendingCpuWeights.indexOf(entry);
      if (idx >= 0) pendingCpuWeights.splice(idx, 1);
      resolve(false);
    }, 5000);
    pendingCpuWeights.push(entry);
    if (first) {
      postMain({ type: "needCpuCavityWeights", version });
    }
  });
}

function disposeGpuEngine(): void {
  gpuInitSeq++;
  gpuInitPromise = null;
  if (gpuEngine) {
    try {
      gpuEngine.dispose();
    } catch {
      // Ignore cleanup errors on already-lost GPU devices.
    }
    gpuEngine = null;
  }
}

function startGpuEngineInit(bytes: Uint8Array, fallbackToCpuOnFail: boolean): void {
  disposeGpuEngine();
  const seq = gpuInitSeq;
  gpuInitPromise = Chcv8WebGpuEngine.create(bytes)
    .then((eng) => {
      if (seq !== gpuInitSeq) {
        eng?.dispose();
        return;
      }
      gpuEngine = eng;
      if (eng) {
        console.info(`[CHCV0008] WebGPU ready: ${eng.adapterName} (f16=${eng.hasShaderF16}, s1=${eng.hasS1})`);
        if (cachedCjkLoraBytes) eng.setCjkLora(cachedCjkLoraBytes);
        eng.device.lost.then((info) => {
          console.warn("[CHCV0008] WebGPU device lost:", info?.message ?? "unknown");
          if (gpuEngine === eng) gpuEngine = null;
        });
      } else {
        console.warn("[CHCV0008] WebGPU unavailable (non-secure HTTP or unsupported adapter); using WASM CPU fallback");
      }
      if (fallbackToCpuOnFail && (!eng || !eng.hasS1) && !wasmHasCpuCavity) {
        loadWasmCavityFull(bytes);
      }
    })
    .catch((err) => {
      if (seq === gpuInitSeq) {
        console.warn("[CHCV0008] WebGPU init failed; using WASM CPU fallback:", err);
        gpuEngine = null;
        if (fallbackToCpuOnFail && !wasmHasCpuCavity) {
          loadWasmCavityFull(bytes);
        }
      }
    });
}

function readWasmF32Copy(ptr: number, len: number): Float32Array {
  const out = new Float32Array(len);
  if (len > 0 && ptr !== 0) {
    out.set(new Float32Array(mem(), ptr, len));
  }
  return out;
}

function writeWasmF32(arr: Float32Array): { ptr: number; bytes: number } {
  const bytes = arr.length * 4;
  const ptr = x!.chimera_alloc(bytes);
  new Float32Array(mem(), ptr, arr.length).set(arr);
  return { ptr, bytes };
}

function splitIntoChunks(outView: Float32Array): Float32Array[] {
  const totalLen = outView.length;
  const nextChunks: Float32Array[] = [];
  for (let s = 0; s < totalLen; s += SPEAK_CHUNK_SAMPLES) {
    const len = Math.min(SPEAK_CHUNK_SAMPLES, totalLen - s);
    const chunk = new Float32Array(len);
    chunk.set(outView.subarray(s, s + len));
    nextChunks.push(chunk);
  }
  return nextChunks;
}

async function runPhraseNoncausalAsync(job: ActiveJob): Promise<void> {
  const isStale = () => job.streamId < minStreamId || active !== job || !x || !h;
  const prevInFlight = gpuInFlight;
  let releaseInFlight!: () => void;
  gpuInFlight = new Promise<void>((resolve) => {
    releaseInFlight = resolve;
  });

  try {
    // Serialize against any prior async GPU work & wait for pending GPU init.
    await prevInFlight;
    if (gpuInitPromise) await gpuInitPromise;
    if (isStale()) return;

    const ex = x!;
    if (
      hasNoncausalCavity() &&
      typeof ex.engine_process_noncausal_phrase === "function" &&
      job.phraseChunks.length > 0
    ) {
      const totalLen = job.phraseChunks.reduce((s, c) => s + c.length, 0);
      if (totalLen > 0) {
        const bytes = totalLen * 4;
        const p = ex.chimera_alloc(bytes);
        let applied = false;
        try {
          const view = new Float32Array(mem(), p, totalLen);
          let off = 0;
          for (const c of job.phraseChunks) {
            view.set(c, off);
            off += c.length;
          }
          const tc0 = performance.now();

          // Try hardware WebGPU path (100% of neural FLOPs on GPU when S1-V9 is eligible, exact DSP in WASM).
          const useNativeZh = job.cavityLang === 1 && cachedZhCavityBytes !== null;
          const useNativeJa = job.cavityLang === 2 && cachedJaCavityBytes !== null;
          const useNativeCjk = useNativeZh || useNativeJa;
          if (useNativeZh && !zhGpuEngine && zhGpuInitPromise) {
            await zhGpuInitPromise;
            if (isStale()) return;
          }
          if (useNativeJa && !jaGpuEngine && jaGpuInitPromise) {
            await jaGpuInitPromise;
            if (isStale()) return;
          }
          const eng = useNativeZh ? zhGpuEngine : useNativeJa ? jaGpuEngine : gpuEngine;
          if (eng && typeof ex.engine_chcv8_gpu_begin === "function") {
            try {
              const isCjk = !useNativeCjk && job.cavityLang > 0;
              const useGpuS1 = eng.hasS1;
              if (isCjk && (!useGpuS1 || !eng.hasCjkLora)) {
                // Fall back cleanly to WASM CPU when CJK LoRA isn't ready on GPU.
                throw new Error("CJK WebGPU LoRA unavailable");
              }
              const emoIdEff = useNativeCjk ? 0 : job.cavityEmotion;
              const emoIntEff = useNativeCjk ? 0.0 : job.cavityEmotionIntensity;
              const tLen = ex.engine_chcv8_gpu_begin(h, p, totalLen, 0.0, 1234, useGpuS1 ? 1 : 0) >>> 0;
              if (tLen > 0) {
                const hasRfm = (ex.engine_chcv8_gpu_has_rfm(h) | 0) !== 0;
                const r0 = hasRfm
                  ? readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 2), ex.engine_chcv8_gpu_buf_len(h, 2))
                  : null;

                let finalHead: Float32Array;
                let envMel: Float32Array | null = null;
                if ((isCjk || (eng.useX24F0 && useGpuS1)) && hasRfm) {
                  // Single-pass S1 + RFM + SymVocos using x24 F0 (skips draft Vocos completely!).
                  const uPadded = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 5), ex.engine_chcv8_gpu_buf_len(h, 5));
                  const melRaw = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 6), ex.engine_chcv8_gpu_buf_len(h, 6));
                  const f0Vec = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 7), ex.engine_chcv8_gpu_buf_len(h, 7));
                  const harm3 = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 4), ex.engine_chcv8_gpu_buf_len(h, 4));
                  finalHead = isCjk
                    ? await eng.runCjkS1RfmVocos(uPadded, melRaw, f0Vec, harm3, r0!, tLen, job.cavityLang)
                    : await eng.runSinglePassS1RfmVocos(uPadded, melRaw, f0Vec, harm3, r0!, tLen);
                  if (isStale()) {
                    if (x && h) x.engine_chcv8_gpu_clear(h);
                    return;
                  }
                } else {
                  if (useGpuS1) {
                    const uPadded = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 5), ex.engine_chcv8_gpu_buf_len(h, 5));
                    const melRaw = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 6), ex.engine_chcv8_gpu_buf_len(h, 6));
                    finalHead = await eng.runS1AndDraftVocos(uPadded, melRaw, tLen, emoIdEff, emoIntEff);
                  } else {
                    const mS1Sh = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 0), ex.engine_chcv8_gpu_buf_len(h, 0));
                    envMel = hasRfm
                      ? readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 1), ex.engine_chcv8_gpu_buf_len(h, 1))
                      : null;
                    finalHead = await eng.decodeVocosHead(mS1Sh, tLen);
                  }
                  if (isStale()) {
                    if (x && h) x.engine_chcv8_gpu_clear(h);
                    return;
                  }

                  if (hasRfm) {
                    const dBuf = writeWasmF32(finalHead);
                    let s2Ok = false;
                    try {
                      s2Ok = (ex.engine_chcv8_gpu_after_draft(h, dBuf.ptr, finalHead.length) | 0) !== 0;
                    } finally {
                      ex.chimera_free(dBuf.ptr, dBuf.bytes);
                    }
                    if (!s2Ok) throw new Error("CHCV0008 stage2 failed");
                    const harm3 = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 4), ex.engine_chcv8_gpu_buf_len(h, 4));
                    if (useGpuS1) {
                      const f0Vec = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 7), ex.engine_chcv8_gpu_buf_len(h, 7));
                      finalHead = await eng.runRfmAndFinalVocosFromF0(f0Vec, harm3, r0!, tLen, emoIdEff, emoIntEff);
                    } else {
                      const condIn = readWasmF32Copy(ex.engine_chcv8_gpu_buf_ptr(h, 3), ex.engine_chcv8_gpu_buf_len(h, 3));
                      finalHead = await eng.runRfmAndFinalVocos(condIn, harm3, envMel!, r0!, tLen, emoIdEff, emoIntEff);
                    }
                    if (isStale()) {
                      if (x && h) x.engine_chcv8_gpu_clear(h);
                      return;
                    }
                  }
                }

                const fBuf = writeWasmF32(finalHead);
                try {
                  applied = (ex.engine_chcv8_gpu_finish(h, fBuf.ptr, finalHead.length, p, totalLen) | 0) !== 0;
                  if (applied) job.backend = "webgpu";
                } finally {
                  ex.chimera_free(fBuf.ptr, fBuf.bytes);
                }
              }
            } catch (err) {
              // Transparent fallback to WASM CPU on any GPU error / device loss.
              console.warn("[CHCV0008] WebGPU execution fallback to WASM CPU:", err);
              if (x && h && typeof x.engine_chcv8_gpu_clear === "function") {
                x.engine_chcv8_gpu_clear(h);
              }
              if (gpuEngine === eng) disposeGpuEngine();
              if (zhGpuEngine === eng) disposeZhGpuEngine();
              if (jaGpuEngine === eng) disposeJaGpuEngine();
              applied = false;
            }
          }

          if (!applied) {
            if (isStale()) return;
            if (useNativeZh) {
              if (cachedZhCavityBytes && !wasmHasCpuZhCavity) {
                loadWasmZhCavityFull(cachedZhCavityBytes);
              }
            } else if (useNativeJa) {
              if (cachedJaCavityBytes && !wasmHasCpuJaCavity) {
                loadWasmJaCavityFull(cachedJaCavityBytes);
              }
            } else {
              if (!wasmHasCpuCavity) {
                await requestCpuCavityWeights(loadedCavityVersion);
                if (isStale()) return;
              }
              if (job.cavityLang > 0 && cachedCjkLoraBytes && !wasmHasCpuCjkLora) {
                loadWasmCjkLora(cachedCjkLoraBytes);
              }
            }
            applied = ex.engine_process_noncausal_phrase(h, p, totalLen, 0.0, 1234) !== 0;
            if (applied) job.backend = "wasm-cpu";
          }

          job.renderCpuMs += performance.now() - tc0;
          if (applied) {
            // Re-acquire view because WASM memory may have grown inside inference.
            let phrasePcm: Float32Array = new Float32Array(mem(), p, totalLen).slice();
            if (job.voiceClonePack) {
              try {
                const { gpu, cpu } = await ensureVoiceCloneEngine(job.voiceCloneModelUrl);
                if (isStale()) return;
                if (gpu) {
                  phrasePcm = await gpu.applyWav48(phrasePcm, job.voiceClonePack);
                } else if (cpu) {
                  phrasePcm = cpu.applyWav48(phrasePcm, job.voiceClonePack);
                }
                if (isStale()) return;
              } catch (err) {
                console.warn("voice-clone WebGPU/CPU apply failed, falling back to carrier:", err);
              }
            }
            job.phraseChunks = splitIntoChunks(phrasePcm);
          }
        } finally {
          if (x) x.chimera_free(p, bytes);
        }
      }
    }

    if (isStale()) return;
    job.phraseProcessed = true;
    job.phraseProcessing = false;
    scheduleTick();
  } catch (err) {
    if (!isStale()) {
      active = null;
      postMain({
        type: "error",
        streamId: job.streamId,
        planId: job.planId,
        message: `speak worker render failed: ${String(err)}`,
      });
    }
  } finally {
    releaseInFlight();
  }
}

// Low-overhead event-loop yield (avoids setTimeout's 4 ms clamp after nesting in Chromium).
const yieldCh = new MessageChannel();
yieldCh.port1.onmessage = () => {
  tickQueued = false;
  tick();
};

function scheduleTick(): void {
  if (tickQueued || !active) return;
  tickQueued = true;
  yieldCh.port2.postMessage(0);
}

function postMain(msg: FromSpeakWorker): void {
  self.postMessage(msg);
}

function postWorklet(msg: WorkerToWorklet, transfer?: Transferable[]): void {
  if (!workletPort) return;
  if (transfer && transfer.length) workletPort.postMessage(msg, transfer);
  else workletPort.postMessage(msg);
}

function mem(): ArrayBuffer {
  return x!.memory.buffer;
}

function values(): Float64Array {
  return new Float64Array(mem(), x!.engine_values(h), 128).fill(NaN);
}

function bodyNow(): BodyMix {
  return {
    female: x!.engine_body_female(h),
    child: x!.engine_body_child(h),
  };
}

function cavityLatency(): number {
  if (!x || typeof x.engine_cavity_latency_samples !== "function") return 0;
  return x.engine_cavity_latency_samples(h) | 0;
}

function hasNoncausalCavity(): boolean {
  if (!x || typeof x.engine_has_noncausal_cavity !== "function") return false;
  return (x.engine_has_noncausal_cavity(h) | 0) !== 0;
}

function setSourceFields(source: SpeakEngineState["source"], skipSpokenProtected: boolean): void {
  const v = values();
  let any = false;
  for (const [k, val] of Object.entries(source)) {
    if (skipSpokenProtected && SPOKEN_PROTECTED_SOURCE.has(k)) continue;
    const i = SOURCE_KEYS.indexOf(k);
    if (i >= 0 && val !== undefined) {
      v[i] = typeof val === "boolean" ? (val ? 1 : 0) : (val as number);
      any = true;
    }
  }
  if (any) x!.engine_set_source(h);
}

function applyState(state: SpeakEngineState): void {
  const ex = x!;
  const bodyChanged = state.body.female !== currentBody.female || state.body.child !== currentBody.child;
  // Resetting via set_body wipes residual FDTD pressure, cavity ring buffers, GRU state, and
  // resets the clock to 0.0 while keeping the already-parsed Arc<CavityWeights> (O(1) clone).
  if (dirty || bodyChanged) {
    ex.engine_set_body(h, state.body.female, state.body.child);
    currentBody = { female: state.body.female, child: state.body.child };
    dirty = false;
  }

  // Match store.ts / speech.ts application order:
  // artic -> baseline source -> spokenEnglish (calibrates glottis & female p9 switch) ->
  // non-protected source (notably f0 for CHCV0007 gender conditioning) -> emotion -> profile -> tuning.
  const av = values();
  let hasArtic = false;
  for (const [k, val] of Object.entries(state.artic)) {
    const i = ARTIC_KEYS.indexOf(k as never);
    if (i >= 0 && typeof val === "number") {
      av[i] = val;
      hasArtic = true;
    }
  }
  if (hasArtic) ex.engine_set_artic(h, state.tipFree ? 1 : 0);

  setSourceFields(state.source, false);
  if (typeof ex.engine_set_cavity_lang === "function") {
    ex.engine_set_cavity_lang(h, (state.cavityLang ?? 0) | 0);
  }
  if (typeof ex.engine_set_cavity_enabled === "function") {
    ex.engine_set_cavity_enabled(h, state.useCavity ? 1 : 0);
  }
  ex.engine_set_spoken_english(h, state.spokenEnglish ? 1 : 0);
  if (state.spokenEnglish) {
    setSourceFields(state.source, true);
  }

  if (typeof ex.engine_set_cavity_emotion === "function") {
    ex.engine_set_cavity_emotion(h, state.cavityEmotion | 0);
  }
  if (typeof ex.engine_set_cavity_emotion_intensity === "function" && typeof state.cavityEmotionIntensity === "number") {
    ex.engine_set_cavity_emotion_intensity(h, state.cavityEmotionIntensity);
  }
  if (state.voiceProfile) {
    ex.engine_clear_voice_profile(h);
    const pv = values();
    for (const [k, val] of Object.entries(state.voiceProfile)) {
      const i = VOICE_PROFILE_KEYS.indexOf(k);
      if (i >= 0 && typeof val === "number") pv[i] = val;
    }
    ex.engine_set_voice_profile(h);
  } else {
    ex.engine_clear_voice_profile(h);
  }
  if (state.speechTuning) {
    const tv = values();
    let hasTuning = false;
    for (const [k, val] of Object.entries(state.speechTuning)) {
      const i = SPEECH_TUNING_KEYS.indexOf(k);
      if (i >= 0 && typeof val === "number") {
        tv[i] = val;
        hasTuning = true;
      }
    }
    if (hasTuning) ex.engine_set_speech_tuning(h);
  }
}

function captureTele(sampleIdx: number, body: BodyMix): SpeakTeleFrame {
  const ex = x!;
  const p = ex.engine_telemetry(h);
  const len = telemetryLength(new Float64Array(mem(), p, TELE_HEADER));
  const block = new Float64Array(mem(), p, len);
  const labels = new Uint8Array(mem(), ex.engine_tele_labels(h), TELE_LABELS);
  const { t, nPh, nOr } = decodeTelemetry(block, labels);
  return { sampleIdx, t, body, nPh, nOr };
}

function drainTeleForRange(queue: SpeakTeleFrame[], endSample: number): SpeakTeleFrame[] {
  let take = 0;
  while (take < queue.length && queue[take].sampleIdx < endSample) take++;
  if (take === 0) return [];
  return queue.splice(0, take);
}

function emitStats(job: ActiveJob, done: boolean): void {
  const audioMs = job.rawRendered > 0 ? (job.rawRendered / workerRate) * 1000 : 1;
  postMain({
    type: "stats",
    streamId: job.streamId,
    planId: job.planId,
    firstChunkMs: job.firstChunkMs,
    rtf: job.renderCpuMs / audioMs,
    latencySamples: job.latencySamples,
    renderMode: job.renderMode,
    ...(job.backend ? { backend: job.backend } : {}),
    renderedSamples: job.emittedSamples,
    totalSamples: job.totalSamples,
    done,
  });
}

function startSpeak(req: SpeakRequestPayload): void {
  if (!x || !h) {
    postMain({ type: "error", streamId: req.streamId, planId: req.planId, message: "speak worker not initialized" });
    return;
  }
  if (req.streamId < minStreamId) return;

  const t0 = performance.now();
  // Cancel any prior job immediately.
  active = null;

  applyState(req.state);

  const lead = req.lead ?? SPEAK_LEAD_S;
  const tail = req.tail ?? SPEAK_TAIL_S;
  const n = writeGestures(mem(), x.engine_records(h), req.gestures, MAX_GESTURES);
  const planOffset = x.engine_schedule(h, n, lead, 1);

  if (req.srcSpans && req.srcSpans.length > 0 && typeof x.engine_set_src_spans === "function") {
    const count = req.srcSpans.length;
    const bytes = count * 5 * 8;
    const p = x.chimera_alloc(bytes);
    const f64 = new Float64Array(mem(), p, count * 5);
    for (let i = 0; i < count; i++) {
      const sp = req.srcSpans[i];
      const base = i * 5;
      for (let j = 0; j < 5; j++) f64[base + j] = sp[j] ?? 0;
    }
    x.engine_set_src_spans(h, p, count, planOffset);
    x.chimera_free(p, bytes);
  }
  if (req.cavitySpans && req.cavitySpans.length > 0 && typeof x.engine_set_cavity_spans === "function") {
    const count = req.cavitySpans.length;
    const bytes = count * 17 * 8;
    const p = x.chimera_alloc(bytes);
    const f64 = new Float64Array(mem(), p, count * 17);
    for (let i = 0; i < count; i++) {
      const sp = req.cavitySpans[i];
      const base = i * 17;
      for (let j = 0; j < 17; j++) f64[base + j] = sp[j] ?? 0;
    }
    x.engine_set_cavity_spans(h, p, count, planOffset);
    x.chimera_free(p, bytes);
  }

  const latencySamples = cavityLatency();
  const mode: "stream" | "phrase" =
    req.voiceClonePack || req.renderMode === "phrase" || (req.renderMode !== "stream" && hasNoncausalCavity())
      ? "phrase"
      : "stream";
  const totalSamples = Math.max(1, Math.round(workerRate * (planOffset + req.end + tail)));
  const rawTotal = totalSamples + latencySamples;
  const body = bodyNow();

  const job: ActiveJob = {
    streamId: req.streamId,
    planId: req.planId,
    renderMode: mode,
    planOffset,
    planEnd: req.end,
    latencySamples,
    latencyToSkip: latencySamples,
    totalSamples,
    rawTotal,
    rawRendered: 0,
    emittedSamples: 0,
    pendingTele: [],
    phraseChunks: [],
    phraseTele: [],
    phraseCursor: 0,
    phraseProcessed: false,
    phraseProcessing: false,
    voiceClonePack: req.voiceClonePack,
    voiceCloneModelUrl: req.voiceCloneModelUrl,
    cavityLang: (req.state.cavityLang ?? 0) | 0,
    cavityEmotion: req.state.cavityEmotion | 0,
    cavityEmotionIntensity:
      typeof req.state.cavityEmotionIntensity === "number"
        ? req.state.cavityEmotionIntensity
        : req.state.cavityEmotion
          ? 1.0
          : 0.0,
    body,
    startWallMs: t0,
    firstChunkMs: -1,
    renderCpuMs: 0,
    chunkCount: 0,
    waitingForCredit: false,
    bufferedEstimate: 0,
  };
  active = job;

  const setupMs = performance.now() - t0;
  postMain({
    type: "started",
    streamId: req.streamId,
    planId: req.planId,
    latencySamples,
    renderMode: mode,
    setupMs,
  });

  postWorklet({
    type: "speakStart",
    streamId: req.streamId,
    planId: req.planId,
    sampleRate: workerRate,
    planOffset,
    planEnd: req.end,
    segments: req.segments,
    totalSamples,
    prebufferSamples: SPEAK_PREBUFFER_SAMPLES,
  });

  scheduleTick();
}

function renderOneChunk(job: ActiveJob): { pcm: Float32Array | null; done: boolean } {
  const ex = x!;
  const rem = job.rawTotal - job.rawRendered;
  if (rem <= 0) return { pcm: null, done: true };
  const n = Math.min(SPEAK_CHUNK_SAMPLES, rem);

  // Capture vocal-tract telemetry at the start of this slice (`rawRendered`), which aligns
  // 1:1 with acoustic playback sample `rawRendered` after trimming `latencySamples` of pre-roll.
  if (job.rawRendered < job.totalSamples) {
    job.pendingTele.push(captureTele(job.rawRendered, job.body));
  }

  const tc0 = performance.now();
  const ptr = ex.engine_render(h, n);
  job.renderCpuMs += performance.now() - tc0;
  dirty = true;
  job.rawRendered += n;
  job.chunkCount++;

  let pcm: Float32Array | null = null;
  if (job.latencyToSkip >= n) {
    job.latencyToSkip -= n;
  } else {
    const start = job.latencyToSkip;
    job.latencyToSkip = 0;
    const len = n - start;
    pcm = new Float32Array(len);
    pcm.set(new Float32Array(mem(), ptr + start * 4, len));
  }

  return { pcm, done: job.rawRendered >= job.rawTotal };
}

function emitChunk(job: ActiveJob, pcm: Float32Array): void {
  const chunkEnd = job.emittedSamples + pcm.length;
  const tele = drainTeleForRange(job.pendingTele, chunkEnd);
  job.emittedSamples = chunkEnd;
  job.bufferedEstimate += pcm.length;

  if (job.firstChunkMs < 0) {
    job.firstChunkMs = performance.now() - job.startWallMs;
    emitStats(job, false);
  } else if (job.chunkCount % STATS_INTERVAL_CHUNKS === 0) {
    emitStats(job, false);
  }

  postWorklet(
    {
      type: "speakChunk",
      streamId: job.streamId,
      planId: job.planId,
      pcm,
      tele,
    },
    [pcm.buffer],
  );
}

function finishJob(job: ActiveJob): void {
  if (job.pendingTele.length > 0) {
    const tailTele = job.pendingTele.splice(0);
    postWorklet({
      type: "speakChunk",
      streamId: job.streamId,
      planId: job.planId,
      pcm: new Float32Array(0),
      tele: tailTele,
    });
  }
  postWorklet({
    type: "speakEnd",
    streamId: job.streamId,
    planId: job.planId,
  });
  emitStats(job, true);
  if (active === job) active = null;
}

function tick(): void {
  const job = active;
  if (!job || !x || !h) return;
  if (job.streamId < minStreamId) {
    active = null;
    return;
  }

  try {
    if (job.renderMode === "phrase") {
      // Whole-phrase non-causal path (`CHCV0008` bidirectional S1 + RFM + Vocos-24k).
      // Buffers raw 48 kHz FDTD chunks first, runs the sample-0 aligned non-causal pass once,
      // then streams chunks through the identical AudioWorklet ring buffer.
      if (job.rawRendered < job.rawTotal) {
        let done = false;
        let buffered = job.phraseChunks.reduce((s, c) => s + c.length, 0);
        // Batch up to 4 chunks (3072 samples) per event-loop turn while preserving 768-sample telemetry.
        for (let b = 0; b < 4 && !done; b++) {
          const res = renderOneChunk(job);
          done = res.done;
          if (res.pcm) {
            job.phraseChunks.push(res.pcm);
            buffered += res.pcm.length;
            job.phraseTele.push(...drainTeleForRange(job.pendingTele, buffered));
          }
        }
        if (!done) {
          scheduleTick();
          return;
        }
      }
      if (!job.phraseProcessed) {
        if (!job.phraseProcessing) {
          job.phraseProcessing = true;
          void runPhraseNoncausalAsync(job);
        }
        return;
      }
      if (job.waitingForCredit) return;
      if (job.phraseCursor < job.phraseChunks.length) {
        const pcm = job.phraseChunks[job.phraseCursor++];
        const chunkEnd = job.emittedSamples + pcm.length;
        const tele = drainTeleForRange(job.phraseTele, chunkEnd);
        job.emittedSamples = chunkEnd;
        job.bufferedEstimate += pcm.length;
        if (job.firstChunkMs < 0) {
          job.firstChunkMs = performance.now() - job.startWallMs;
          emitStats(job, false);
        }
        postWorklet(
          { type: "speakChunk", streamId: job.streamId, planId: job.planId, pcm, tele },
          [pcm.buffer],
        );
        if (job.bufferedEstimate >= SPEAK_MAX_BUFFERED_SAMPLES && job.phraseCursor < job.phraseChunks.length) {
          job.waitingForCredit = true;
          return;
        }
        if (job.phraseCursor < job.phraseChunks.length) {
          scheduleTick();
          return;
        }
      }
      finishJob(job);
      return;
    }

    // Streaming mode (`raw FDTD + CHCV0007` or no cavity).
    if (job.waitingForCredit) return;
    const { pcm, done } = renderOneChunk(job);
    if (pcm) {
      emitChunk(job, pcm);
    }
    if (done) {
      finishJob(job);
      return;
    }
    if (job.bufferedEstimate >= SPEAK_MAX_BUFFERED_SAMPLES) {
      job.waitingForCredit = true;
      return;
    }
    scheduleTick();
  } catch (err) {
    active = null;
    postMain({
      type: "error",
      streamId: job.streamId,
      planId: job.planId,
      message: `speak worker render failed: ${String(err)}`,
    });
  }
}

function handleWorkletMsg(msg: WorkletToWorker): void {
  if (msg.type === "credit") {
    if (!active || msg.streamId !== active.streamId) return;
    active.bufferedEstimate = msg.bufferedSamples;
    if (active.waitingForCredit && active.bufferedEstimate < SPEAK_LOW_WATER_SAMPLES) {
      active.waitingForCredit = false;
      scheduleTick();
    }
  }
}

self.onmessage = (e: MessageEvent<ToSpeakWorker>) => {
  const m = e.data;
  try {
    switch (m.type) {
      case "init": {
        disposeGpuEngine();
        disposeZhGpuEngine();
        resolvePendingCpuWeights(false);
        wasmHasCpuCavity = false;
        if (x && h) x.engine_free(h);
        workerRate = m.sampleRate || SPEAK_SAMPLE_RATE;
        x = new WebAssembly.Instance(m.module, {}).exports as unknown as Exports;
        h = x.engine_new(workerRate);
        dirty = false;
        currentBody = bodyNow();
        loadedCavityVersion = 0;
        loadedCjkLoraVersion = 0;
        cachedCjkLoraBytes = null;
        wasmHasCpuCjkLora = false;
        loadedZhCavityVersion = 0;
        cachedZhCavityBytes = null;
        wasmHasCpuZhCavity = false;
        loadedJaCavityVersion = 0;
        cachedJaCavityBytes = null;
        wasmHasCpuJaCavity = false;
        postMain({ type: "ready", sampleRate: workerRate, noncausal: hasNoncausalCavity() });
        break;
      }
      case "attachPort": {
        if (workletPort) workletPort.onmessage = null;
        workletPort = m.port;
        workletPort.onmessage = (ev: MessageEvent<WorkletToWorker>) => handleWorkletMsg(ev.data);
        break;
      }
      case "cavityWeights": {
        if (!x || !h) break;
        if (m.version === loadedCavityVersion) break;
        resolvePendingCpuWeights(false);
        if (!m.bytes || m.bytes.length === 0) {
          disposeGpuEngine();
          x.engine_set_cavity_weights(h, 0, 0);
          wasmHasCpuCavity = false;
          loadedCavityVersion = m.version;
          postMain({ type: "cavityLoaded", version: m.version, ok: true, latencySamples: cavityLatency() });
        } else if (
          isChcv8Blob(m.bytes) &&
          typeof navigator !== "undefined" &&
          "gpu" in navigator &&
          typeof x.engine_set_cavity_weights_dsp_only === "function"
        ) {
          const ok = loadWasmCavityDspOnly(m.bytes);
          if (ok) {
            loadedCavityVersion = m.version;
            startGpuEngineInit(m.bytes, !wasmHasCpuCavity);
          }
          postMain({ type: "cavityLoaded", version: m.version, ok, latencySamples: cavityLatency() });
        } else {
          disposeGpuEngine();
          const ok = loadWasmCavityFull(m.bytes);
          if (ok) {
            loadedCavityVersion = m.version;
            if (isChcv8Blob(m.bytes)) startGpuEngineInit(m.bytes, false);
          }
          postMain({ type: "cavityLoaded", version: m.version, ok, latencySamples: cavityLatency() });
        }
        break;
      }
      case "cavityWeightsCpu": {
        if (!x || !h) break;
        if (m.version !== loadedCavityVersion || m.bytes.length === 0) {
          resolvePendingCpuWeights(false);
          break;
        }
        const ok = wasmHasCpuCavity ? true : loadWasmCavityFull(m.bytes);
        resolvePendingCpuWeights(ok);
        break;
      }
      case "cavityCjkLora": {
        if (!x || !h) break;
        if (m.version === loadedCjkLoraVersion) break;
        loadedCjkLoraVersion = m.version;
        cachedCjkLoraBytes = m.bytes && m.bytes.length > 0 ? m.bytes : null;
        wasmHasCpuCjkLora = false;
        if (gpuEngine) {
          gpuEngine.setCjkLora(cachedCjkLoraBytes);
        }
        // Only parse 35 MB FP32 Rust ChclWeights into WASM immediately when WebGPU is absent;
        // otherwise defer until CPU fallback is actually needed.
        if (!cachedCjkLoraBytes || (!gpuEngine && !gpuInitPromise)) {
          loadWasmCjkLora(cachedCjkLoraBytes);
        }
        break;
      }
      case "cavityZh": {
        if (!x || !h) break;
        if (m.version === loadedZhCavityVersion) break;
        loadedZhCavityVersion = m.version;
        cachedZhCavityBytes = m.bytes && m.bytes.length > 0 ? m.bytes : null;
        wasmHasCpuZhCavity = false;
        disposeZhGpuEngine();
        if (!cachedZhCavityBytes) {
          loadWasmZhCavityFull(null);
        } else if (
          isChcv8Blob(cachedZhCavityBytes) &&
          typeof navigator !== "undefined" &&
          "gpu" in navigator &&
          typeof x.engine_set_cavity_zh_dsp_only === "function"
        ) {
          if (loadWasmZhCavityDspOnly(cachedZhCavityBytes)) {
            startZhGpuEngineInit(cachedZhCavityBytes);
          }
        } else {
          loadWasmZhCavityFull(cachedZhCavityBytes);
        }
        break;
      }
      case "cavityJa": {
        if (!x || !h) break;
        if (m.version === loadedJaCavityVersion) break;
        loadedJaCavityVersion = m.version;
        cachedJaCavityBytes = m.bytes && m.bytes.length > 0 ? m.bytes : null;
        wasmHasCpuJaCavity = false;
        disposeJaGpuEngine();
        if (!cachedJaCavityBytes) {
          loadWasmJaCavityFull(null);
        } else if (
          isChcv8Blob(cachedJaCavityBytes) &&
          typeof navigator !== "undefined" &&
          "gpu" in navigator &&
          typeof x.engine_set_cavity_ja_dsp_only === "function"
        ) {
          if (loadWasmJaCavityDspOnly(cachedJaCavityBytes)) {
            startJaGpuEngineInit(cachedJaCavityBytes);
          }
        } else {
          loadWasmJaCavityFull(cachedJaCavityBytes);
        }
        break;
      }
      case "enrollVoiceClone":
        void handleEnrollVoiceClone(m);
        break;
      case "speak":
        startSpeak(m);
        break;
      case "stop":
        minStreamId = Math.max(minStreamId, m.streamId);
        if (active && active.streamId < minStreamId) {
          active = null;
        }
        break;
    }
  } catch (err) {
    active = null;
    postMain({ type: "error", message: `speak worker error: ${String(err)}` });
  }
};
