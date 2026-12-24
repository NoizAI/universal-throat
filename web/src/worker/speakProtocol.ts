/**
 * Protocol shared between the main thread (`AudioEngine` / `SpeakClient`), the Speak Web Worker
 * (`speakWorker.ts`), and the AudioWorklet (`processor.ts`) for asynchronous 48 kHz neural speech
 * synthesis (current streaming `CHCV0007`, with a reserved whole-phrase hook for `CHCV0008`).
 */
import type {
  BodyMix,
  Gesture,
  HumanArtic,
  PlannedSegment,
  SpeechTuning,
  VoiceProfile,
  VoiceSource,
  VoiceTelemetry,
} from "../wasm/types.ts";

/** Native synthesis rate for the Speak Web Worker (keeps CHCV0007/CHCV0008 active at 48 kHz). */
export const SPEAK_SAMPLE_RATE = 48_000;
/**
 * Render/telemetry quantum inside the worker: 768 = 3 × 256 (aligned to CHCV0007's 256-sample
 * 24 kHz hop boundary at 48 kHz and matching the worklet's 6 × 128 = 16 ms / 62.5 Hz telemetry rate).
 */
export const SPEAK_CHUNK_SAMPLES = 768;
/** Minimum buffered samples before AudioWorklet begins emitting PCM (15 ms @ 48 kHz: starts on the first post-latency chunk). */
export const SPEAK_PREBUFFER_SAMPLES = 720;
/** Worker backpressure high/low watermarks (1.5 s / 0.75 s @ 48 kHz). */
export const SPEAK_MAX_BUFFERED_SAMPLES = SPEAK_SAMPLE_RATE * 1.5;
export const SPEAK_LOW_WATER_SAMPLES = SPEAK_SAMPLE_RATE * 0.75;
/** Pre-allocated AudioWorklet PCM ring buffer capacity (4.0 s @ 48 kHz = 768 KB). */
export const SPEAK_RING_CAPACITY = SPEAK_SAMPLE_RATE * 4;
/** Fade-out ramp applied on instant cancellation (64 samples = 1.33 ms @ 48 kHz). */
export const SPEAK_STOP_FADE_SAMPLES = 64;
/** Default gesture lead-in and utterance release tail (matches CLI `render text`). */
export const SPEAK_LEAD_S = 0.03;
export const SPEAK_TAIL_S = 0.30;

export type SpeakRenderMode = "auto" | "stream" | "phrase";

export interface SpeakEngineState {
  body: BodyMix;
  source: Partial<VoiceSource>;
  artic: Partial<HumanArtic>;
  tipFree: boolean;
  spokenEnglish: boolean;
  useCavity: boolean;
  cavityLang?: number;
  cavityEmotion: number;
  cavityEmotionIntensity?: number;
  voiceProfile: VoiceProfile | null;
  speechTuning: Partial<SpeechTuning> | null;
  cavityVersion: number;
}

export interface VoiceClonePackPayload {
  name: string;
  f0PriorHz: number;
  sex: "male" | "female";
  cSpk: Float32Array;
  rTot: Float32Array;
}

export interface EnrollPcmClipPayload {
  samples: Float32Array;
  sampleRate: number;
}

export interface SpeakRequestPayload {
  streamId: number;
  planId: number;
  state: SpeakEngineState;
  gestures: Gesture[];
  segments: PlannedSegment[];
  end: number;
  srcSpans?: number[][];
  cavitySpans?: number[][];
  lead?: number;
  tail?: number;
  renderMode?: SpeakRenderMode;
  /** Optional local WebGPU/CPU `CHVC0002` speaker pack for custom cloned voices (undefined for all built-in voices). */
  voiceClonePack?: VoiceClonePackPayload;
  /** Asset URL for lazy-loading `/data/voice-clone.chvc.gz` on first clone use. */
  voiceCloneModelUrl?: string;
}

export type ToSpeakWorker =
  | { type: "init"; module: WebAssembly.Module; sampleRate: number }
  | { type: "attachPort"; port: MessagePort }
  | { type: "cavityWeights"; version: number; bytes: Uint8Array | null }
  | { type: "cavityWeightsCpu"; version: number; bytes: Uint8Array }
  | { type: "cavityCjkLora"; version: number; bytes: Uint8Array | null }
  | { type: "cavityZh"; version: number; bytes: Uint8Array | null }
  | { type: "cavityJa"; version: number; bytes: Uint8Array | null }
  | {
      type: "enrollVoiceClone";
      reqId: number;
      name: string;
      sexHint?: "male" | "female";
      clips: EnrollPcmClipPayload[];
      modelUrl: string;
    }
  | ({ type: "speak" } & SpeakRequestPayload)
  | { type: "stop"; streamId: number };

export interface SpeakStats {
  streamId: number;
  planId: number;
  firstChunkMs: number;
  rtf: number;
  latencySamples: number;
  renderMode: "stream" | "phrase";
  backend?: "webgpu" | "wasm-cpu";
  renderedSamples: number;
  totalSamples: number;
  done: boolean;
}

export type FromSpeakWorker =
  | { type: "ready"; sampleRate: number; noncausal: boolean }
  | { type: "cavityLoaded"; version: number; ok: boolean; latencySamples: number }
  | { type: "needCpuCavityWeights"; version: number }
  | { type: "started"; streamId: number; planId: number; latencySamples: number; renderMode: "stream" | "phrase"; setupMs: number }
  | ({ type: "stats" } & SpeakStats)
  | {
      type: "voiceCloneEnrolled";
      reqId: number;
      ok: true;
      pack: VoiceClonePackPayload;
      backend: "webgpu" | "cpu";
      elapsedMs: number;
    }
  | { type: "voiceCloneEnrolled"; reqId: number; ok: false; error: string }
  | { type: "error"; streamId?: number; planId?: number; message: string };

export interface SpeakTeleFrame {
  /** Acoustic playback sample index (0 = start of post-latency audio). */
  sampleIdx: number;
  t: VoiceTelemetry;
  body: BodyMix;
  nPh: number;
  nOr: number;
}

export type WorkerToWorklet =
  | {
      type: "speakStart";
      streamId: number;
      planId: number;
      sampleRate: number;
      planOffset: number;
      planEnd: number;
      segments: PlannedSegment[];
      totalSamples: number;
      prebufferSamples: number;
    }
  | {
      type: "speakChunk";
      streamId: number;
      planId: number;
      pcm: Float32Array;
      tele: SpeakTeleFrame[];
    }
  | { type: "speakEnd"; streamId: number; planId: number };

export type WorkletToWorker = {
  type: "credit";
  streamId: number;
  bufferedSamples: number;
  playedSamples: number;
};
