/**
 * A video of the head singing: the face screen's canvas copied each frame into a 9:16 frame (black
 * above and below, which the vector look already is) with the wordmark at the foot, and the voice
 * from the audio graph, through the browser's MediaRecorder. MP4 where the browser records it
 * (Safari, recent Chrome: what Instagram and TikTok take), else WebM. While a clip records, the
 * face screens leave out their measurements (`recording`), so what you see is what you get.
 */
import { label } from "../ui/render/vector.ts";
import { V } from "../ui/colors.ts";

const W = 720, H = 1280;
/** the band at the foot that holds the wordmark */
const FOOT = 150;
const TYPES = ["video/mp4;codecs=avc1.42E01E,mp4a.40.2", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm"];

function pickType(): string | null {
  return pickRecordMimeType();
}

/** Pick the best supported video+audio MediaRecorder MIME type (MP4 first, then WebM). */
export function pickRecordMimeType(
  mediaRecorder?: Pick<typeof MediaRecorder, "isTypeSupported">,
  hasCaptureStream?: boolean,
): string | null {
  const mr = mediaRecorder === undefined && typeof MediaRecorder !== "undefined" ? MediaRecorder : mediaRecorder;
  const canCapture =
    hasCaptureStream !== undefined
      ? hasCaptureStream
      : typeof HTMLCanvasElement !== "undefined" && "captureStream" in HTMLCanvasElement.prototype;
  if (!mr || !canCapture) return null;
  return TYPES.find((t) => mr.isTypeSupported(t)) ?? null;
}

/** Compute even integer output dimensions preserving aspect ratio, capped at `maxDim`. */
export function stageOutputSize(srcWidth: number, srcHeight: number, maxDim = 1920): { width: number; height: number } {
  if (!Number.isFinite(srcWidth) || !Number.isFinite(srcHeight) || srcWidth <= 0 || srcHeight <= 0) {
    return { width: 1280, height: 720 };
  }
  const cap = Math.max(2, Math.floor(maxDim / 2) * 2);
  const longest = Math.max(srcWidth, srcHeight);
  const scale = longest > cap ? cap / longest : 1;
  const toEven = (v: number) => Math.max(2, Math.min(cap, Math.round(v / 2) * 2));
  return {
    width: toEven(srcWidth * scale),
    height: toEven(srcHeight * scale),
  };
}

/** Format a millisecond duration as `MM:SS` (clamped to >= 0). */
export function formatRecordDuration(ms: number): string {
  const totalSec = Math.max(0, Math.floor((Number.isFinite(ms) ? ms : 0) / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

/** Format a byte count into a compact human-readable size string. */
export function formatFileSize(bytes: number): string {
  const safe = Number.isFinite(bytes) && bytes > 0 ? bytes : 0;
  if (safe < 1024 * 1024) return `${Math.max(1, Math.round(safe / 1024))} KB`;
  return `${(safe / 1048576).toFixed(1)} MB`;
}

/** Build a timestamped base filename (local time, no extension). */
export function recordingFileBase(prefix = "universal-throat", now = new Date()): string {
  const p2 = (n: number) => String(n).padStart(2, "0");
  const date = `${now.getFullYear()}${p2(now.getMonth() + 1)}${p2(now.getDate())}`;
  const time = `${p2(now.getHours())}${p2(now.getMinutes())}${p2(now.getSeconds())}`;
  return `${prefix}-${date}-${time}`;
}

/**
 * A clip is recording: the face screens draw the head without readouts or measurements. Owned by
 * the clip that set it, so an earlier clip finishing late can't clear a newer one's.
 */
export const recording = {
  owner: null as Clip | null,
  get on(): boolean {
    return this.owner !== null;
  },
};

/** whether this browser can record a clip at all */
export const canRecord = (): boolean => pickType() !== null;

export class Clip {
  private frame = document.createElement("canvas");
  private rec!: MediaRecorder;
  private chunks: Blob[] = [];
  private raf = 0;
  private type: string;
  /** the frame's capture track: ours to stop (the audio track is the engine's, shared) */
  private video: MediaStreamTrack[] = [];
  /** settles once the recorder has stopped, however it stopped (stop(), cancel(), or a failure) */
  private ended!: Promise<void>;
  /** the recorder reported an error: what it holds isn't a whole clip */
  private failed = false;

  /**
   * Starts recording `source()`, read every frame (the face's canvas changes when 2D/3D is
   * toggled); throws (having let go of everything it took) if the browser can't.
   */
  constructor(source: () => HTMLCanvasElement | null, audio: MediaStream) {
    this.type = pickType()!;
    recording.owner = this;
    try {
      this.begin(source, audio);
    } catch (e) {
      this.release();
      throw e;
    }
  }

  private begin(source: () => HTMLCanvasElement | null, audio: MediaStream): void {
    this.frame.width = W;
    this.frame.height = H;
    const ctx = this.frame.getContext("2d")!;
    const draw = () => {
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, W, H);
      const src = source();
      const sw = src?.width ?? 0, sh = src?.height ?? 0;
      if (src && sw > 0 && sh > 0) {
        const k = Math.min(W / sw, (H - FOOT) / sh);
        ctx.drawImage(src, (W - sw * k) / 2, (H - FOOT - sh * k) / 2, sw * k, sh * k);
      }
      label(ctx, "UNIVERSAL THROAT", W / 2, H - FOOT / 2, { size: 26, color: V.blue, weight: "m", ls: 0.24, align: "center" });
      this.raf = requestAnimationFrame(draw);
    };
    draw();
    this.video = this.frame.captureStream(30).getVideoTracks();
    this.rec = new MediaRecorder(new MediaStream([...this.video, ...audio.getAudioTracks()]), { mimeType: this.type, videoBitsPerSecond: 5_000_000 });
    this.rec.ondataavailable = (e) => e.data.size && this.chunks.push(e.data);
    // a recorder can also stop by itself (an encoder or resource failure): it lets go of the
    // capture and shows the measurements again then, not when the song ends
    this.rec.onerror = () => (this.failed = true);
    this.ended = new Promise((resolve) => {
      this.rec.onstop = () => {
        this.release();
        resolve();
      };
    });
    this.rec.start(500);
  }

  /** Finish: the clip as a file named `name` (the extension is added); rejects if the recorder failed. */
  async stop(name: string): Promise<File> {
    cancelAnimationFrame(this.raf);
    // the face screens show their measurements again now, not when the browser hands the file over
    if (recording.owner === this) recording.owner = null;
    if (this.rec.state !== "inactive") this.rec.stop();
    await this.ended;
    if (this.failed || !this.chunks.length) throw new Error("the recording failed");
    const type = this.type.split(";")[0];
    return new File(this.chunks, `${name}.${type === "video/mp4" ? "mp4" : "webm"}`, { type });
  }

  /** Throw it away. */
  cancel(): void {
    if (this.rec.state !== "inactive") this.rec.stop();
    this.release();
  }

  private release(): void {
    if (recording.owner === this) recording.owner = null;
    cancelAnimationFrame(this.raf);
    for (const t of this.video) t.stop();
  }
}

export interface StageRecorderOptions {
  fps?: number;
  maxDim?: number;
  videoBitsPerSecond?: number;
  audioBitsPerSecond?: number;
  onUnexpectedStop?: () => void;
}

/**
 * Records SpeakStudio's live stage canvas(es) (primary 3D/2D anatomy canvas plus any overlay
 * canvases such as Christmas snow) together with the synthesized audio stream.
 * Unlike `Clip`, this does NOT set `recording.owner`, so all user-enabled HUD/overlay layers stay visible.
 */
export class StageRecorder {
  private frame = document.createElement("canvas");
  private rec!: MediaRecorder;
  private chunks: Blob[] = [];
  private raf = 0;
  private fullType: string;
  private video: MediaStreamTrack[] = [];
  private ended!: Promise<void>;
  private failed = false;
  private stopping = false;
  private released = false;
  private onUnexpectedStop?: () => void;

  readonly width: number;
  readonly height: number;
  readonly mimeType: string;
  readonly ext: "mp4" | "webm";

  constructor(sources: () => HTMLCanvasElement[], audio: MediaStream, opts?: StageRecorderOptions) {
    const picked = pickRecordMimeType();
    if (!picked) throw new Error("recording is not supported in this browser");
    const audioTracks = audio.getAudioTracks();
    if (!audioTracks.length) throw new Error("no audio track available for recording");

    this.fullType = picked;
    this.mimeType = picked.split(";")[0];
    this.ext = this.mimeType === "video/mp4" ? "mp4" : "webm";
    this.onUnexpectedStop = opts?.onUnexpectedStop;

    const primary = sources()[0];
    const size = stageOutputSize(primary?.width ?? 0, primary?.height ?? 0, opts?.maxDim ?? 1920);
    this.width = size.width;
    this.height = size.height;

    try {
      this.begin(sources, audioTracks, opts);
    } catch (e) {
      this.release();
      throw e;
    }
  }

  private begin(sources: () => HTMLCanvasElement[], audioTracks: MediaStreamTrack[], opts?: StageRecorderOptions): void {
    this.frame.width = this.width;
    this.frame.height = this.height;
    const ctx = this.frame.getContext("2d");
    if (!ctx) throw new Error("could not create recording canvas context");

    const draw = () => {
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, this.width, this.height);
      const canvases = sources();
      const primary = canvases[0];
      const sw = primary?.width ?? 0;
      const sh = primary?.height ?? 0;
      if (primary && sw > 0 && sh > 0) {
        const k = Math.min(this.width / sw, this.height / sh);
        const dw = sw * k;
        const dh = sh * k;
        const dx = (this.width - dw) / 2;
        const dy = (this.height - dh) / 2;
        ctx.drawImage(primary, dx, dy, dw, dh);
        for (let i = 1; i < canvases.length; i++) {
          const ov = canvases[i];
          if (ov && ov.width > 0 && ov.height > 0) {
            ctx.drawImage(ov, dx, dy, dw, dh);
          }
        }
      }
      this.raf = requestAnimationFrame(draw);
    };
    draw();

    const fps = opts?.fps ?? 30;
    this.video = this.frame.captureStream(fps).getVideoTracks();
    const stream = new MediaStream([...this.video, ...audioTracks]);
    const videoBps = opts?.videoBitsPerSecond ?? 6_000_000;
    const audioBps = opts?.audioBitsPerSecond ?? 192_000;
    try {
      this.rec = new MediaRecorder(stream, {
        mimeType: this.fullType,
        videoBitsPerSecond: videoBps,
        audioBitsPerSecond: audioBps,
      });
    } catch {
      this.rec = new MediaRecorder(stream, {
        mimeType: this.fullType,
        videoBitsPerSecond: opts?.videoBitsPerSecond ?? 5_000_000,
      });
    }

    this.rec.ondataavailable = (e) => {
      if (e.data.size) this.chunks.push(e.data);
    };
    this.rec.onerror = () => {
      this.failed = true;
    };
    this.ended = new Promise((resolve) => {
      this.rec.onstop = () => {
        this.release();
        resolve();
        if (!this.stopping) this.onUnexpectedStop?.();
      };
    });
    this.rec.start(500);
  }

  /** Finish recording and return the video file named `name` (extension added automatically). */
  async stop(name: string): Promise<File> {
    this.stopping = true;
    cancelAnimationFrame(this.raf);
    if (this.rec.state !== "inactive") this.rec.stop();
    await this.ended;
    if (this.failed || !this.chunks.length) throw new Error("the recording failed");
    return new File(this.chunks, `${name}.${this.ext}`, { type: this.mimeType });
  }

  /** Discard the recording and release owned video capture tracks. */
  cancel(): void {
    this.stopping = true;
    if (this.rec && this.rec.state !== "inactive") this.rec.stop();
    this.release();
  }

  private release(): void {
    if (this.released) return;
    this.released = true;
    cancelAnimationFrame(this.raf);
    for (const t of this.video) t.stop();
  }
}
