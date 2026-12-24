/**
 * Main-thread handle for the dedicated Speak Web Worker.
 * Keeps lifecycle, cavity-weight caching, and direct Worker↔AudioWorklet port wiring out of
 * `AudioEngine.ts`.
 */
import SpeakWorkerCtor from "./speakWorker.ts?worker";
import {
  SPEAK_SAMPLE_RATE,
  type EnrollPcmClipPayload,
  type FromSpeakWorker,
  type SpeakRequestPayload,
  type ToSpeakWorker,
  type VoiceClonePackPayload,
} from "./speakProtocol.ts";

export class SpeakClient {
  private readonly worker: Worker;
  private sentCavityVersion = 0;
  private sentCjkLoraVersion = 0;
  private sentZhCavityVersion = 0;
  private sentJaCavityVersion = 0;
  private enrollSeq = 0;
  private readonly enrollPending = new Map<
    number,
    {
      resolve: (res: { pack: VoiceClonePackPayload; backend: "webgpu" | "cpu"; elapsedMs: number }) => void;
      reject: (err: Error) => void;
    }
  >();
  private readonly listeners = new Set<(m: FromSpeakWorker) => void>();
  ready = false;
  noncausal = false;
  cavityLatencySamples = 0;

  constructor(module: WebAssembly.Module, sampleRate = SPEAK_SAMPLE_RATE) {
    this.worker = new SpeakWorkerCtor();
    this.worker.onmessage = (e: MessageEvent<FromSpeakWorker>) => {
      const m = e.data;
      if (m.type === "ready") {
        this.ready = true;
        this.noncausal = m.noncausal;
      } else if (m.type === "cavityLoaded" && m.ok) {
        this.cavityLatencySamples = m.latencySamples;
      } else if (m.type === "voiceCloneEnrolled") {
        const pending = this.enrollPending.get(m.reqId);
        if (pending) {
          this.enrollPending.delete(m.reqId);
          if (m.ok) pending.resolve({ pack: m.pack, backend: m.backend, elapsedMs: m.elapsedMs });
          else pending.reject(new Error(m.error));
        }
      }
      for (const l of this.listeners) l(m);
    };
    this.worker.onerror = (e) => {
      const message = `speak worker crashed: ${e.message || "unknown error"}`;
      for (const l of this.listeners) l({ type: "error", message });
    };
    const initMsg: ToSpeakWorker = { type: "init", module, sampleRate };
    this.worker.postMessage(initMsg);
  }

  onMessage(l: (m: FromSpeakWorker) => void): () => void {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  }

  attachPort(port: MessagePort): void {
    const msg: ToSpeakWorker = { type: "attachPort", port };
    this.worker.postMessage(msg, [port]);
  }

  setCavityWeights(version: number, bytes: Uint8Array | null): void {
    if (version === this.sentCavityVersion) return;
    this.sentCavityVersion = version;
    if (!bytes || bytes.length === 0) {
      this.worker.postMessage({ type: "cavityWeights", version, bytes: null } satisfies ToSpeakWorker);
      return;
    }
    // Copy before transfer so the caller (`g2p.cavityBytes`) keeps its buffer intact.
    const copy = bytes.slice();
    this.worker.postMessage({ type: "cavityWeights", version, bytes: copy } satisfies ToSpeakWorker, [copy.buffer]);
  }

  sendCpuCavityWeights(version: number, bytes: Uint8Array): void {
    const copy = bytes.slice();
    this.worker.postMessage({ type: "cavityWeightsCpu", version, bytes: copy } satisfies ToSpeakWorker, [copy.buffer]);
  }

  setCavityCjkLora(version: number, bytes: Uint8Array | null): void {
    if (version === this.sentCjkLoraVersion) return;
    this.sentCjkLoraVersion = version;
    if (!bytes || bytes.length === 0) {
      this.worker.postMessage({ type: "cavityCjkLora", version, bytes: null } satisfies ToSpeakWorker);
      return;
    }
    const copy = bytes.slice();
    this.worker.postMessage({ type: "cavityCjkLora", version, bytes: copy } satisfies ToSpeakWorker, [copy.buffer]);
  }

  setCavityZh(version: number, bytes: Uint8Array | null): void {
    if (version === this.sentZhCavityVersion) return;
    this.sentZhCavityVersion = version;
    if (!bytes || bytes.length === 0) {
      this.worker.postMessage({ type: "cavityZh", version, bytes: null } satisfies ToSpeakWorker);
      return;
    }
    const copy = bytes.slice();
    this.worker.postMessage({ type: "cavityZh", version, bytes: copy } satisfies ToSpeakWorker, [copy.buffer]);
  }

  setCavityJa(version: number, bytes: Uint8Array | null): void {
    if (version === this.sentJaCavityVersion) return;
    this.sentJaCavityVersion = version;
    if (!bytes || bytes.length === 0) {
      this.worker.postMessage({ type: "cavityJa", version, bytes: null } satisfies ToSpeakWorker);
      return;
    }
    const copy = bytes.slice();
    this.worker.postMessage({ type: "cavityJa", version, bytes: copy } satisfies ToSpeakWorker, [copy.buffer]);
  }

  enrollVoiceClone(params: {
    name: string;
    sexHint?: "male" | "female";
    clips: EnrollPcmClipPayload[];
    modelUrl: string;
  }): Promise<{ pack: VoiceClonePackPayload; backend: "webgpu" | "cpu"; elapsedMs: number }> {
    const reqId = ++this.enrollSeq;
    const copies = params.clips.map((c) => ({ samples: c.samples.slice(), sampleRate: c.sampleRate }));
    const transfers = copies.map((c) => c.samples.buffer as ArrayBuffer);
    return new Promise((resolve, reject) => {
      this.enrollPending.set(reqId, { resolve, reject });
      this.worker.postMessage(
        {
          type: "enrollVoiceClone",
          reqId,
          name: params.name,
          sexHint: params.sexHint,
          clips: copies,
          modelUrl: params.modelUrl,
        } satisfies ToSpeakWorker,
        transfers,
      );
    });
  }

  speak(req: SpeakRequestPayload): void {
    this.worker.postMessage({ type: "speak", ...req } satisfies ToSpeakWorker);
  }

  stop(streamId: number): void {
    this.worker.postMessage({ type: "stop", streamId } satisfies ToSpeakWorker);
  }

  dispose(): void {
    for (const p of this.enrollPending.values()) p.reject(new Error("speak worker disposed"));
    this.enrollPending.clear();
    this.worker.terminate();
  }
}
