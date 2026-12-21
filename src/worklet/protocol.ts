/** Messages between the main thread and the CHIMERA AudioWorklet. */
import type { HumanArtic } from "../wasm/types.ts";
import type { VoiceSource, SpeechTuning, VoiceProfile, VoiceTelemetry } from "../wasm/types.ts";
import type { Intonation, Segment, PlannedSegment } from "../wasm/types.ts";
import type { Gesture } from "../wasm/types.ts";
import type { CreatureTelemetry } from "../wasm/types.ts";
import type { BeatStep, BodyMix } from "../wasm/types.ts";

export interface PhraseMsg {
  segments: Segment[];
  intonation?: Intonation;
  pause?: number;
}

export type BodyName = "male" | "female" | "child";

export type ToWorklet =
  | { type: "body"; body: BodyMix }
  | { type: "artic"; values: Partial<HumanArtic>; tipFree?: boolean }
  | { type: "source"; values: Partial<VoiceSource> }
  /** spoken-English voice profile (CLI `say_phrases`); off restores the constructor voice */
  | { type: "spokenEnglish"; on: boolean }
  /** optional spoken-English CHCV0002 causal WOLA acoustic cavity weights */
  | { type: "cavityWeights"; bytes: Uint8Array | null }
  /** fast zero-allocation bypass toggle for loaded cavity weights */
  | { type: "cavityEnabled"; on: boolean }
  /** optional spoken-English cavity emotion id (0=neutral,1=happy,2=angry,3=sad,4=surprise) */
  | { type: "cavityEmotion"; emoId: number; intensity?: number }
  /** live overrides for the spoken-English physics & voice-quality stack */
  | { type: "speechTuning"; values: Partial<SpeechTuning> }
  /** pure-physical speaker identity profile (zero-allocation sculpting / cloning) */
  | { type: "voiceProfile"; profile: VoiceProfile }
  | { type: "clearVoiceProfile" }
  | { type: "gate"; level: number }
  | { type: "telemetry"; enabled: boolean }
  /** gestures planned on the main thread with times relative to "now" (the worklet adds its clock) */
  | { type: "schedule"; gestures: Gesture[]; segments: PlannedSegment[]; end: number; srcSpans?: number[][]; cavitySpans?: number[][]; id: number; replace: boolean; lead?: number }
  | { type: "stopSpeech" }
  /** dedicated MessagePort directly from the Speak Web Worker */
  | { type: "speakPort"; port: MessagePort }
  /** immediately cancel any Speak Worker stream with streamId < minStreamId (zero tail bleed) */
  | { type: "speakStreamStop"; minStreamId: number }
  /** switch the active voice: "human" or a creature id */
  | { type: "creature"; id: string; params?: Record<string, number> }
  | { type: "cparams"; values: Record<string, number> }
  | { type: "call"; id: string; pitch?: number; amp?: number }
  | { type: "stopCall" }
  /** beatbox sequencer: any subset of its state */
  | { type: "beat"; steps?: (BeatStep | null)[]; bpm?: number; swing?: number; playing?: boolean; preset?: string | null }
  /** end the open-ended gestures with this tag now (a sung note released) */
  | { type: "release"; tag: number }
  /** play one beatbox sound as soon as the mouth can make it */
  | { type: "beatHit"; id: string; note?: number; accent?: number };

export interface TelemetryMessage {
  type: "telemetry";
  t: VoiceTelemetry;
  /** fraction of the render-quantum budget used by the engine (smoothed) */
  load: number;
  body: BodyMix;
  nPh: number;
  nOr: number;
  /** beatbox step under the playhead (−1 when the sequencer is stopped) */
  beatStep: number;
  /** set when emitted from the Speak Web Worker stream (used to drop stale frames) */
  streamId?: number;
}

export interface PlannedMessage {
  type: "planned";
  id: number;
  t0: number;
  end: number;
  segments: PlannedSegment[];
  streamId?: number;
}

export interface CreatureTelemetryMessage {
  type: "ctelemetry";
  t: CreatureTelemetry;
  load: number;
}

export type FromWorklet =
  | { type: "ready"; sampleRate: number; body: BodyMix; nPh: number; nOr: number; creature: string }
  | TelemetryMessage
  | CreatureTelemetryMessage
  | PlannedMessage
  | { type: "speakStreamEnded"; streamId: number; planId: number; playedSamples: number }
  | { type: "error"; message: string };
