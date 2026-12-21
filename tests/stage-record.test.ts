import { afterEach, describe, expect, test } from "bun:test";
import {
  formatFileSize,
  formatRecordDuration,
  pickRecordMimeType,
  recording,
  recordingFileBase,
  stageOutputSize,
  StageRecorder,
} from "../src/song/record.ts";
import { uiText } from "../src/ui/i18n.ts";

describe("record helpers", () => {
  test("stageOutputSize preserves aspect ratio, rounds to even integers, and caps at maxDim", () => {
    expect(stageOutputSize(1001, 799)).toEqual({ width: 1002, height: 800 });
    expect(stageOutputSize(3840, 2160, 1920)).toEqual({ width: 1920, height: 1080 });
    expect(stageOutputSize(1200, 2400, 1920)).toEqual({ width: 960, height: 1920 });
    expect(stageOutputSize(0, 720)).toEqual({ width: 1280, height: 720 });
    expect(stageOutputSize(640, -10)).toEqual({ width: 1280, height: 720 });
  });

  test("formatRecordDuration clamps negatives and formats MM:SS", () => {
    expect(formatRecordDuration(-1000)).toBe("00:00");
    expect(formatRecordDuration(0)).toBe("00:00");
    expect(formatRecordDuration(5400)).toBe("00:05");
    expect(formatRecordDuration(83_900)).toBe("01:23");
    expect(formatRecordDuration(600_000)).toBe("10:00");
  });

  test("formatFileSize formats KB and MB cleanly", () => {
    expect(formatFileSize(0)).toBe("1 KB");
    expect(formatFileSize(2048)).toBe("2 KB");
    expect(formatFileSize(1024 * 1024 * 2.5)).toBe("2.5 MB");
  });

  test("recordingFileBase builds local-time zero-padded name", () => {
    const d = new Date(2026, 0, 5, 9, 4, 7);
    expect(recordingFileBase("universal-throat", d)).toBe("universal-throat-20260105-090407");
    expect(recordingFileBase("clip", d)).toBe("clip-20260105-090407");
  });

  test("pickRecordMimeType prioritizes MP4 over WebM", () => {
    const mp4 = { isTypeSupported: (t: string) => t === "video/mp4" || t === "video/webm" };
    expect(pickRecordMimeType(mp4, true)).toBe("video/mp4");
    const webmOnly = { isTypeSupported: (t: string) => t === "video/webm;codecs=vp9,opus" };
    expect(pickRecordMimeType(webmOnly, true)).toBe("video/webm;codecs=vp9,opus");
    expect(pickRecordMimeType(mp4, false)).toBeNull();
    expect(pickRecordMimeType(undefined, true)).toBeNull();
  });

  test("i18n defines all recording keys across zh, en, and ja", () => {
    for (const lang of ["zh", "en", "ja"] as const) {
      const t = uiText(lang);
      const strings = [
        t.recStart,
        t.recStop,
        t.recStarting,
        t.recSaving,
        t.recStartTitle,
        t.recStopTitle,
        t.recPreview,
        t.recHidePreview,
        t.recSave,
        t.recShare,
        t.recDismiss,
        t.recError("boom"),
        t.recNoAudio,
        t.recNoCanvas,
        t.recRebuiltNotice,
      ];
      for (const s of strings) {
        expect(typeof s).toBe("string");
        expect(s.trim().length).toBeGreaterThan(0);
      }
    }
  });
});

describe("StageRecorder", () => {
  const g = globalThis as Record<string, unknown>;
  const savedKeys = ["document", "HTMLCanvasElement", "MediaRecorder", "MediaStream", "requestAnimationFrame", "cancelAnimationFrame"] as const;
  const saved = new Map<string, PropertyDescriptor | undefined>();

  for (const key of savedKeys) saved.set(key, Object.getOwnPropertyDescriptor(globalThis, key));

  afterEach(() => {
    for (const key of savedKeys) {
      const desc = saved.get(key);
      if (desc) Object.defineProperty(globalThis, key, desc);
      else delete g[key];
    }
  });

  function installDomMocks(opts?: { rejectAudioBps?: boolean }) {
    const drawCalls: Array<{ src: unknown; dx: number; dy: number; dw: number; dh: number }> = [];
    const videoTrack = { kind: "video", stopped: 0, stop() { this.stopped++; } };
    const audioTrack = { kind: "audio", stopped: 0, stop() { this.stopped++; } };
    const recorderInstances: Array<{
      streamTracks: unknown[];
      options: Record<string, unknown>;
      state: "inactive" | "recording";
      ondataavailable: ((e: { data: Blob }) => void) | null;
      onerror: (() => void) | null;
      onstop: (() => void) | null;
      start: () => void;
      stop: () => void;
    }> = [];

    class FakeCanvas {
      width = 0;
      height = 0;
      getContext() {
        return {
          globalCompositeOperation: "source-over",
          globalAlpha: 1,
          fillStyle: "#000",
          fillRect() {},
          drawImage(src: unknown, dx: number, dy: number, dw: number, dh: number) {
            drawCalls.push({ src, dx, dy, dw, dh });
          },
        };
      }
      captureStream() {
        return {
          getVideoTracks: () => [videoTrack],
        };
      }
    }

    class FakeMediaStream {
      tracks: unknown[];
      constructor(tracks: unknown[]) {
        this.tracks = tracks;
      }
      getAudioTracks() {
        return this.tracks.filter((t) => (t as { kind?: string }).kind === "audio");
      }
    }

    class FakeMediaRecorder {
      static isTypeSupported(t: string) {
        return t === "video/mp4;codecs=avc1.42E01E,mp4a.40.2" || t === "video/webm";
      }
      state: "inactive" | "recording" = "inactive";
      ondataavailable: ((e: { data: Blob }) => void) | null = null;
      onerror: (() => void) | null = null;
      onstop: (() => void) | null = null;
      streamTracks: unknown[];
      options: Record<string, unknown>;

      constructor(stream: FakeMediaStream, options: Record<string, unknown>) {
        if (opts?.rejectAudioBps && "audioBitsPerSecond" in options) {
          throw new Error("audioBitsPerSecond not supported");
        }
        this.streamTracks = stream.tracks;
        this.options = options;
        recorderInstances.push(this);
      }

      start() {
        this.state = "recording";
      }

      stop() {
        if (this.state === "inactive") return;
        this.state = "inactive";
        this.ondataavailable?.({ data: new Blob([new Uint8Array([1, 2, 3, 4])], { type: "video/mp4" }) });
        this.onstop?.();
      }
    }

    let nextRaf = 1;
    Object.defineProperty(globalThis, "HTMLCanvasElement", { value: FakeCanvas, configurable: true });
    Object.defineProperty(globalThis, "document", {
      value: { createElement: () => new FakeCanvas() },
      configurable: true,
    });
    Object.defineProperty(globalThis, "MediaStream", { value: FakeMediaStream, configurable: true });
    Object.defineProperty(globalThis, "MediaRecorder", { value: FakeMediaRecorder, configurable: true });
    Object.defineProperty(globalThis, "requestAnimationFrame", { value: () => nextRaf++, configurable: true });
    Object.defineProperty(globalThis, "cancelAnimationFrame", { value: () => {}, configurable: true });

    const audioStream = new FakeMediaStream([audioTrack]) as unknown as MediaStream;
    return { drawCalls, videoTrack, audioTrack, recorderInstances, audioStream };
  }

  test("composites primary + overlay canvases, keeps recording.on false, and stops only video tracks on stop", async () => {
    const { drawCalls, videoTrack, audioTrack, recorderInstances, audioStream } = installDomMocks();
    const primary = { width: 1000, height: 800 } as HTMLCanvasElement;
    const overlay = { width: 1000, height: 800 } as HTMLCanvasElement;

    const rec = new StageRecorder(() => [primary, overlay], audioStream);
    expect(recording.on).toBe(false);
    expect(rec.width).toBe(1000);
    expect(rec.height).toBe(800);
    expect(rec.ext).toBe("mp4");
    expect(rec.mimeType).toBe("video/mp4");
    expect(drawCalls.length).toBe(2);
    expect(drawCalls[0].src).toBe(primary);
    expect(drawCalls[1].src).toBe(overlay);
    expect(recorderInstances[0].streamTracks).toEqual([videoTrack, audioTrack]);

    const file = await rec.stop("stage-test");
    expect(file.name).toBe("stage-test.mp4");
    expect(file.type).toBe("video/mp4");
    expect(file.size).toBe(4);
    expect(videoTrack.stopped).toBe(1);
    expect(audioTrack.stopped).toBe(0);
  });

  test("falls back without audioBitsPerSecond when MediaRecorder rejects it", async () => {
    const { recorderInstances, audioStream } = installDomMocks({ rejectAudioBps: true });
    const primary = { width: 800, height: 600 } as HTMLCanvasElement;
    const rec = new StageRecorder(() => [primary], audioStream);
    expect("audioBitsPerSecond" in recorderInstances[0].options).toBe(false);
    rec.cancel();
  });

  test("cancel releases only video tracks and does not trigger onUnexpectedStop", () => {
    let unexpected = 0;
    const { videoTrack, audioTrack, audioStream } = installDomMocks();
    const primary = { width: 640, height: 480 } as HTMLCanvasElement;
    const rec = new StageRecorder(() => [primary], audioStream, {
      onUnexpectedStop: () => unexpected++,
    });
    rec.cancel();
    expect(videoTrack.stopped).toBe(1);
    expect(audioTrack.stopped).toBe(0);
    expect(unexpected).toBe(0);
  });

  test("invokes onUnexpectedStop when MediaRecorder stops on its own", () => {
    let unexpected = 0;
    const { videoTrack, audioTrack, recorderInstances, audioStream } = installDomMocks();
    const primary = { width: 640, height: 480 } as HTMLCanvasElement;
    new StageRecorder(() => [primary], audioStream, {
      onUnexpectedStop: () => unexpected++,
    });
    recorderInstances[0].stop();
    expect(unexpected).toBe(1);
    expect(videoTrack.stopped).toBe(1);
    expect(audioTrack.stopped).toBe(0);
  });
});
