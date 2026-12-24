/**
 * The engine as the UI uses it: constants, planners, G2P, the anatomy model and the creature
 * catalogue, all from the Rust engine (crates/chimera) through its JSON interface. Import only
 * after `initChimera()` has resolved (main.tsx does this before loading any UI module): the
 * constants below are read from the engine when this module loads.
 */
import { call, loadEnProsodyBytes, loadEnSemanticBytes } from "./chimera.ts";
import { CREATURE_VISUALS } from "../ui/creatureVisuals.ts";
import type {
  ArticKey, ArticSpec, BeatPreset, BodyMix, BeatSound, BeatStep, CreatureDef, CreatureTelemetry, DemoSong, Gesture, HumanArtic, HumanBody,
  HumanFrame, Intonation, Lang, Phrase, Plan, Segment, SkippedIpa, SungNote, Syllable, VoiceProfile, VoiceSource, VowelAffine, VowelRef,
} from "./types.ts";

export type * from "./types.ts";

interface Catalog {
  neutral: HumanArtic;
  bodies: { male: HumanBody; female: HumanBody; child: HumanBody };
  articKeys: ArticKey[];
  articSpecs: Record<ArticKey, ArticSpec>;
  defaultSource: VoiceSource;
  exhaleLabel: string;
  bassNote: number;
  beatSounds: BeatSound[];
  beatPresets: BeatPreset[];
  vowelTargets: Record<string, Record<string, { artic: Partial<HumanArtic>; formants: number[] }>>;
  demoSongs: DemoSong[];
  vowels: VowelRef[];
  creatures: Omit<CreatureDef, "visual">[];
}

const CATALOG = call<Catalog>("catalog");

export const NEUTRAL: Readonly<HumanArtic> = CATALOG.neutral;
export const BODY_MALE: HumanBody = CATALOG.bodies.male;
export const BODY_FEMALE: HumanBody = CATALOG.bodies.female;
export const BODY_CHILD: HumanBody = CATALOG.bodies.child;
export const ARTIC_KEYS: readonly ArticKey[] = CATALOG.articKeys;
export const ARTIC_SPECS: Readonly<Record<ArticKey, ArticSpec>> = CATALOG.articSpecs;
export const DEFAULT_SOURCE: Readonly<VoiceSource> = CATALOG.defaultSource;
/** label of the end-of-breath-group abduction (a live note can drop it when the next one starts) */
export const EXHALE_LABEL: string = CATALOG.exhaleLabel;
/** default hum note of the beatbox bass (MIDI) */
export const BASS_NOTE: number = CATALOG.bassNote;
export const BEAT_SOUNDS: readonly BeatSound[] = CATALOG.beatSounds;
export const BEAT_PRESETS: readonly BeatPreset[] = CATALOG.beatPresets;
/** calibrated vowels per body: articulation and the formants it gives */
export const VOWEL_TARGETS = CATALOG.vowelTargets;
export const DEMO_SONGS: readonly DemoSong[] = CATALOG.demoSongs;
/** reference vowels (IPA chart, vowel map) */
export const VOWELS: readonly VowelRef[] = CATALOG.vowels;
/** the creatures, with how each is drawn */
export const CREATURES: readonly CreatureDef[] = CATALOG.creatures.map((c) => ({ ...c, visual: CREATURE_VISUALS[c.id] }));
export const creatureById = (id: string): CreatureDef | undefined => CREATURES.find((c) => c.id === id);

// ------------------------------------------------------------------ text → phonemes

/** IPA text → segments (stress marks, word breaks, multi-character symbols). */
export function tokenizeIpa(text: string): Segment[] {
  return call("tokenizeIpa", { text });
}

/**
 * What `tokenizeIpa` leaves out of IPA text without a word, in input order, each item once: symbols
 * the engine does not know, symbols it knows but has no sound for, and letters whose mark it
 * cannot say (shown with the letter). Stress, length, spaces and the marks it reads are not listed.
 */
export function skippedIpa(text: string): SkippedIpa {
  return call("skippedIpa", { text });
}

/**
 * English text → phonemes: CMUdict once loaded (fetched and gunzipped here, parsed by the
 * engine), letter-to-sound rules until then. One dictionary per page (the engine keeps it).
 */
const _env = (import.meta as { env?: { BASE_URL?: string; VITE_DATA_BASE?: string } }).env;
const LOCAL_DATA_BASE = `${_env?.BASE_URL ?? "/"}data/`;
const _cdnBase = (_env?.VITE_DATA_BASE ?? "").trim();
const DATA_BASE = _cdnBase ? (_cdnBase.endsWith("/") ? _cdnBase : `${_cdnBase}/`) : LOCAL_DATA_BASE;
const DATA_CACHE_NAME = "ut-data-v1";
const FULL_PROSODY_CDN_URL = "https://noiz.ai/public/universal-throat/v2/prosody-en-f16.chcf.gz";
const DATA_VERSIONS: Readonly<Record<string, string>> =
  typeof __UT_DATA_VERSIONS__ !== "undefined" && __UT_DATA_VERSIONS__ ? __UT_DATA_VERSIONS__ : {};

/** Extract the bare filename from a relative or absolute data URL (ignoring query/hash). */
function dataFilenameFromUrl(url: string): string {
  const clean = url.split(/[?#]/, 1)[0] ?? "";
  const slash = clean.lastIndexOf("/");
  return slash >= 0 ? clean.slice(slash + 1) : clean;
}

/** Append a content-hash `?v=<hash>` query param for known `public/data/*` files so updates bust Cache Storage & CDN. */
export function versionedDataUrl(url: string, versions: Readonly<Record<string, string>> = DATA_VERSIONS): string {
  if (/[?&]v=/.test(url)) return url;
  const name = dataFilenameFromUrl(url);
  const ver = name ? versions[name] : undefined;
  if (!ver) return url;
  return `${url}${url.includes("?") ? "&" : "?"}v=${ver}`;
}

/** Remove older cached versions of the same data file so browser Cache Storage doesn't accumulate stale models. */
async function evictStaleCachedVersions(cache: Cache, currentUrl: string): Promise<void> {
  const currentBase = currentUrl.split(/[?#]/, 1)[0];
  const currentFile = dataFilenameFromUrl(currentUrl);
  if (!currentFile) return;
  try {
    const keys = await cache.keys();
    for (const req of keys) {
      const reqUrl = req.url;
      if (reqUrl === currentUrl || reqUrl.endsWith(currentUrl)) continue;
      const reqBase = reqUrl.split(/[?#]/, 1)[0];
      if (reqBase === currentBase || dataFilenameFromUrl(reqUrl) === currentFile) {
        await cache.delete(req);
      }
    }
  } catch {
    // Ignore cache enumeration errors.
  }
}

/** Spoken acoustic-cavity weight precision: `"q8"` (default 44.5 MB INT8) or `"f16"` (80 MB Full FP16). */
export type ModelPrecision = "q8" | "f16";

export function prosodyUrlForPrecision(precision: ModelPrecision): string {
  return precision === "f16" ? `${DATA_BASE}prosody-en-f16.chcf.gz` : `${DATA_BASE}prosody-en.chcf.gz`;
}

/** Resolved URL for the browser-side WebGPU voice-clone bundle (`voice-clone.chvc.gz`), honoring CDN `VITE_DATA_BASE`, `BASE_URL`, and content hash. */
export function voiceCloneModelUrl(): string {
  const versioned = versionedDataUrl(`${DATA_BASE}voice-clone.chvc.gz`);
  if (/^https?:\/\//i.test(versioned)) return versioned;
  return typeof window !== "undefined" ? new URL(versioned, window.location.origin).href : versioned;
}

export interface AssetDownloadState {
  active: boolean;
  phase: "idle" | "downloading" | "initializing";
  loadedBytes: number;
  totalBytes: number;
}

type ActiveDownloadEntry = {
  loaded: number;
  total: number;
  phase: "downloading" | "initializing";
};

const activeDownloads = new Map<string, ActiveDownloadEntry>();
const downloadListeners = new Set<() => void>();
let downloadSnapshot: AssetDownloadState = {
  active: false,
  phase: "idle",
  loadedBytes: 0,
  totalBytes: 0,
};
let lastDownloadEmitMs = 0;

function emitAssetDownload(force = false): void {
  const now = typeof performance !== "undefined" ? performance.now() : Date.now();
  if (!force && activeDownloads.size > 0 && now - lastDownloadEmitMs < 80) return;
  lastDownloadEmitMs = now;
  if (activeDownloads.size === 0) {
    if (!downloadSnapshot.active) return;
    downloadSnapshot = { active: false, phase: "idle", loadedBytes: 0, totalBytes: 0 };
  } else {
    let loadedBytes = 0;
    let totalBytes = 0;
    let hasDownloading = false;
    for (const entry of activeDownloads.values()) {
      loadedBytes += entry.loaded;
      totalBytes += entry.total;
      if (entry.phase === "downloading") hasDownloading = true;
    }
    downloadSnapshot = {
      active: true,
      phase: hasDownloading ? "downloading" : "initializing",
      loadedBytes,
      totalBytes,
    };
  }
  for (const fn of downloadListeners) fn();
}

export function getAssetDownloadState(): AssetDownloadState {
  return downloadSnapshot;
}

export function subscribeAssetDownload(fn: () => void): () => void {
  downloadListeners.add(fn);
  return () => {
    downloadListeners.delete(fn);
  };
}

export class EnglishG2P {
  private loading: Promise<void> | null = null;
  private isLoaded = false;
  private neuralG2pLoading: Promise<void> | null = null;
  private isNeuralG2pLoaded = false;
  private prosodyLoading: Promise<void> | null = null;
  private isProsodyLoaded = false;
  private semanticLoading: Promise<void> | null = null;
  private isSemanticLoaded = false;
  private _prosodyPrecision: ModelPrecision | null = null;
  private _loadingPrecision: ModelPrecision | null = null;
  private _prosodyLoadSeq = 0;
  private _cavityBytes: Uint8Array | null = null;

  get loaded(): boolean {
    return this.isLoaded;
  }

  get prosodyLoaded(): boolean {
    return this.isProsodyLoaded;
  }

  get semanticLoaded(): boolean {
    return this.isSemanticLoaded;
  }

  get prosodyPrecision(): ModelPrecision | null {
    return this._prosodyPrecision;
  }

  get cavityBytes(): Uint8Array | null {
    return this._cavityBytes;
  }

  /** Load the gzipped dictionary ("word\tPHONES" lines) and, if hosted alongside it, the pure-Rust
   *  English neural OOV G2P (`g2p-en.chgp.gz`), prosody controller (`prosody-en.chcf.gz`), and
   *  neural semantic encoder (`sem-en.chsm.gz`).
   *  Missing neural weights fall back quietly to rule-based LTS / planning. */
  load(
    url = `${DATA_BASE}cmudict.txt.gz`,
    prosodyUrl = `${DATA_BASE}prosody-en.chcf.gz`,
    neuralG2pUrl = `${DATA_BASE}g2p-en.chgp.gz`,
    semanticUrl = `${DATA_BASE}sem-en.chsm.gz`,
  ): Promise<void> {
    const dictDone = this.isLoaded
      ? Promise.resolve()
      : (this.loading ??= fetchGzText(url).then(
          (text) => this.setDictionaryText(text),
          (e) => {
            this.loading = null; // allow a retry
            throw e;
          },
        ));
    const neuralDone = this.loadNeuralG2p(neuralG2pUrl).catch(() => {});
    const prosodyDone = this.loadProsody(prosodyUrl).catch(() => {});
    const semanticDone = this.loadSemantic(semanticUrl).catch(() => {});
    return Promise.all([dictDone, neuralDone, prosodyDone, semanticDone]).then(() => undefined);
  }

  /** Load the gzipped pure-Rust CHGP0001 neural OOV G2P weights into WASM. */
  loadNeuralG2p(url = `${DATA_BASE}g2p-en.chgp.gz`): Promise<void> {
    if (this.isNeuralG2pLoaded) return Promise.resolve();
    if (this.neuralG2pLoading) return this.neuralG2pLoading;
    this.neuralG2pLoading = fetchGzBytes(url).then(
      (bytes) => this.setNeuralG2pBytes(bytes),
      (e) => {
        this.neuralG2pLoading = null;
        throw e;
      },
    );
    return this.neuralG2pLoading;
  }

  setNeuralG2pBytes(bytes: Uint8Array): void {
    call("g2pNeuralLoad", { b64: bytesToB64(bytes) });
    this.isNeuralG2pLoaded = true;
  }

  /** Load the gzipped pure-Rust CHCF0001 English prosody & coarticulation weights into WASM. */
  loadProsody(url = `${DATA_BASE}prosody-en.chcf.gz`): Promise<void> {
    const precision: ModelPrecision = url.includes("-f16") ? "f16" : "q8";
    if (this.isProsodyLoaded && this._prosodyPrecision === precision) return Promise.resolve();
    if (this.prosodyLoading && this._loadingPrecision === precision) return this.prosodyLoading;
    const seq = ++this._prosodyLoadSeq;
    this._loadingPrecision = precision;
    this.prosodyLoading = fetchGzBytes(url, true)
      .catch((err) => {
        if (precision === "f16" && DATA_BASE === LOCAL_DATA_BASE && url.startsWith(LOCAL_DATA_BASE)) {
          return fetchGzBytes(FULL_PROSODY_CDN_URL, true);
        }
        throw err;
      })
      .then(
        (bytes) => {
          if (seq === this._prosodyLoadSeq) {
            this.setProsodyBytes(bytes, precision);
            this._loadingPrecision = null;
          }
        },
        (e) => {
          if (seq === this._prosodyLoadSeq) {
            this.prosodyLoading = null;
            this._loadingPrecision = null;
          }
          throw e;
        },
      );
    return this.prosodyLoading;
  }

  /** Load prosody & cavity weights for the requested precision (`"q8"` default or `"f16"` full). */
  loadProsodyFor(precision: ModelPrecision = "q8"): Promise<void> {
    return this.loadProsody(prosodyUrlForPrecision(precision));
  }

  setProsodyBytes(bytes: Uint8Array, precision: ModelPrecision = "q8"): void {
    const { cavityOffset: cavOff, cavityLen: cavLen } = loadEnProsodyBytes(bytes);
    this.isProsodyLoaded = true;
    this._prosodyPrecision = precision;
    this._cavityBytes =
      cavLen > 0 && cavOff >= 0 && cavOff + cavLen <= bytes.length
        ? bytes.slice(cavOff, cavOff + cavLen)
        : null;
  }

  clearProsody(): void {
    call("enProsodyClear");
    this.isProsodyLoaded = false;
    this._prosodyPrecision = null;
    this._loadingPrecision = null;
    this._prosodyLoadSeq++;
    this._cavityBytes = null;
    this.prosodyLoading = null;
  }

  /** Load the gzipped pure-Rust CHSM0001 neural semantic encoder weights into WASM. */
  loadSemantic(url = `${DATA_BASE}sem-en.chsm.gz`): Promise<void> {
    if (this.isSemanticLoaded) return Promise.resolve();
    if (this.semanticLoading) return this.semanticLoading;
    this.semanticLoading = fetchGzBytes(url).then(
      (bytes) => this.setSemanticBytes(bytes),
      (e) => {
        this.semanticLoading = null;
        throw e;
      },
    );
    return this.semanticLoading;
  }

  setSemanticBytes(bytes: Uint8Array): void {
    loadEnSemanticBytes(bytes);
    this.isSemanticLoaded = true;
  }

  clearSemantic(): void {
    call("enSemanticClear");
    this.isSemanticLoaded = false;
    this.semanticLoading = null;
  }

  private _cjkLoraBytes: Uint8Array | null = null;
  private cjkLoraLoading: Promise<Uint8Array | null> | null = null;
  private _zhCavityBytes: Uint8Array | null = null;
  private zhCavityLoading: Promise<Uint8Array | null> | null = null;
  private _jaCavityBytes: Uint8Array | null = null;
  private jaCavityLoading: Promise<Uint8Array | null> | null = null;

  get cjkLoraBytes(): Uint8Array | null {
    return this._cjkLoraBytes;
  }

  get zhCavityBytes(): Uint8Array | null {
    return this._zhCavityBytes;
  }

  get jaCavityBytes(): Uint8Array | null {
    return this._jaCavityBytes;
  }

  /** Lazy-load optional `CHCL0003` CJK LoRA acoustic cavity adapter (`cavity-cjk-lora.chcl.gz`). */
  loadCjkCavityLora(url = `${DATA_BASE}cavity-cjk-lora.chcl.gz`): Promise<Uint8Array | null> {
    if (this._cjkLoraBytes) return Promise.resolve(this._cjkLoraBytes);
    if (this.cjkLoraLoading) return this.cjkLoraLoading;
    this.cjkLoraLoading = fetchGzBytes(url, true).then(
      (bytes) => {
        this._cjkLoraBytes = bytes;
        return bytes;
      },
      () => {
        this.cjkLoraLoading = null;
        return null;
      },
    );
    return this.cjkLoraLoading;
  }

  /** Lazy-load optional dedicated native Mandarin `CHCV0008` cavity (`cavity-zh.chcv.gz`). */
  loadZhCavity(url = `${DATA_BASE}cavity-zh.chcv.gz`): Promise<Uint8Array | null> {
    if (this._zhCavityBytes) return Promise.resolve(this._zhCavityBytes);
    if (this.zhCavityLoading) return this.zhCavityLoading;
    this.zhCavityLoading = fetchGzBytes(url, true).then(
      (bytes) => {
        this._zhCavityBytes = bytes;
        return bytes;
      },
      () => {
        this.zhCavityLoading = null;
        return null;
      },
    );
    return this.zhCavityLoading;
  }

  /** Lazy-load optional dedicated native Japanese `CHCV0008` cavity (`cavity-ja.chcv.gz`). */
  loadJaCavity(url = `${DATA_BASE}cavity-ja.chcv.gz`): Promise<Uint8Array | null> {
    if (this._jaCavityBytes) return Promise.resolve(this._jaCavityBytes);
    if (this.jaCavityLoading) return this.jaCavityLoading;
    this.jaCavityLoading = fetchGzBytes(url, true).then(
      (bytes) => {
        this._jaCavityBytes = bytes;
        return bytes;
      },
      () => {
        this.jaCavityLoading = null;
        return null;
      },
    );
    return this.jaCavityLoading;
  }

  setDictionaryText(text: string): void {
    call("g2pLoad", { text });
    this.isLoaded = true;
  }

  /** Text → phrases of segments (with rule-based automatic cuts for offline fallback). */
  toPhrases(text: string): Phrase[] {
    return call("g2pPhrases", { text });
  }

  /** Text → phrases split only on explicit punctuation (zero hardcoded auto-cuts, for G384 neural phrasing). */
  toPhrasesRaw(text: string): Phrase[] {
    return call("g2pPhrasesRaw", { text });
  }

  /** One word → segments with lexical stress. `reduce`: weak forms of function words (speech). */
  word(w: string, reduce = true): Segment[] {
    return call("g2pWord", { word: w, reduce });
  }
}

/** Fetch a gzipped text file (servers differ: some send Content-Encoding: gzip, already inflated). */
async function fetchGzText(url: string): Promise<string> {
  const bytes = await fetchGzBytes(url);
  return new TextDecoder().decode(bytes);
}

/** Fetch bytes with persistent Cache Storage caching and optional streamed progress tracking. */
async function fetchCachedArrayBuffer(url: string, trackProgress = false): Promise<ArrayBuffer> {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(DATA_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        return await cached.arrayBuffer();
      }
    } catch {
      // Cache API unavailable or blocked; fall through to network fetch.
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);

  if (trackProgress && res.body) {
    const total = Number(res.headers.get("content-length") ?? 0) || 0;
    const entry: ActiveDownloadEntry = { loaded: 0, total, phase: "downloading" };
    activeDownloads.set(url, entry);
    emitAssetDownload(true);
    try {
      const reader = res.body.getReader();
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          chunks.push(value);
          loaded += value.byteLength;
          entry.loaded = loaded;
          emitAssetDownload(false);
        }
      }
      const merged = new Uint8Array(new ArrayBuffer(loaded));
      let offset = 0;
      for (const c of chunks) {
        merged.set(c, offset);
        offset += c.byteLength;
      }
      if (typeof caches !== "undefined") {
        try {
          const cache = await caches.open(DATA_CACHE_NAME);
          cache
            .put(url, new Response(merged, { status: 200, headers: { "Content-Type": "application/octet-stream" } }))
            .then(() => evictStaleCachedVersions(cache, url))
            .catch(() => {});
        } catch {
          // Ignore cache write errors (quota, private browsing, opaque response).
        }
      }
      entry.loaded = loaded;
      entry.total = total || loaded;
      entry.phase = "initializing";
      emitAssetDownload(true);
      return merged.buffer;
    } catch (err) {
      activeDownloads.delete(url);
      emitAssetDownload(true);
      throw err;
    }
  }

  if (trackProgress) {
    const total = Number(res.headers.get("content-length") ?? 0) || 0;
    activeDownloads.set(url, { loaded: 0, total, phase: "downloading" });
    emitAssetDownload(true);
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(DATA_CACHE_NAME);
      cache
        .put(url, res.clone())
        .then(() => evictStaleCachedVersions(cache, url))
        .catch(() => {});
    } catch {
      // Ignore cache write errors (quota, private browsing, opaque response).
    }
  }
  try {
    const buf = await res.arrayBuffer();
    if (trackProgress) {
      activeDownloads.set(url, { loaded: buf.byteLength, total: buf.byteLength, phase: "initializing" });
      emitAssetDownload(true);
    }
    return buf;
  } catch (err) {
    if (trackProgress) {
      activeDownloads.delete(url);
      emitAssetDownload(true);
    }
    throw err;
  }
}

/** Gzipped bytes, inflated when the file still carries a gzip header. */
async function fetchGzBytes(rawUrl: string, trackProgress = false): Promise<Uint8Array> {
  let usedUrl = versionedDataUrl(rawUrl);
  let buf: ArrayBuffer;
  try {
    buf = await fetchCachedArrayBuffer(usedUrl, trackProgress);
  } catch (err) {
    if (DATA_BASE !== LOCAL_DATA_BASE && rawUrl.startsWith(DATA_BASE)) {
      usedUrl = versionedDataUrl(`${LOCAL_DATA_BASE}${rawUrl.slice(DATA_BASE.length)}`);
      buf = await fetchCachedArrayBuffer(usedUrl, trackProgress);
    } else {
      throw err;
    }
  }
  try {
    const bytes = new Uint8Array(buf);
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
      return new Uint8Array(await new Response(stream).arrayBuffer());
    }
    return bytes;
  } finally {
    if (trackProgress && activeDownloads.delete(usedUrl)) {
      emitAssetDownload(true);
    }
  }
}

function bytesToB64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    s += String.fromCharCode(...bytes.subarray(i, Math.min(i + 0x8000, bytes.length)));
  }
  return btoa(s);
}

/** Han characters, which the Mandarin front end reads once its lexicon is loaded. */
export const hasHan = (text: string): boolean => /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/u.test(text);

/** The Mandarin front end's lexicon (character and phrase readings), fetched once when needed. */
export class MandarinLexicon {
  private loading: Promise<void> | null = null;
  private isLoaded = false;
  private segmenterLoading: Promise<void> | null = null;
  private segmenterLoaded = false;
  private prosodyLoading: Promise<void> | null = null;
  private isProsodyLoaded = false;

  get loaded(): boolean {
    return this.isLoaded;
  }

  get prosodyLoaded(): boolean {
    return this.isProsodyLoaded;
  }

  load(url = `${DATA_BASE}mandarin.txt.gz`): Promise<void> {
    if (this.isLoaded) return Promise.resolve();
    if (this.loading) return this.loading;
    this.loading = fetchGzText(url).then(
      (text) => {
        call("zhLoad", { text });
        this.isLoaded = true;
      },
      (e) => {
        this.loading = null;
        throw e;
      },
    );
    return this.loading;
  }

  /** Character segmentation for spoken sandhi and rhythm. Missing file: the lexicon's own sandhi. */
  loadSegmenter(url = `${DATA_BASE}nlp-zh.bin.gz`): Promise<void> {
    if (this.segmenterLoaded) return Promise.resolve();
    if (this.segmenterLoading) return this.segmenterLoading;
    this.segmenterLoading = fetchGzBytes(url).then(
      (bytes) => {
        call("zhSegLoad", { b64: bytesToB64(bytes) });
        this.segmenterLoaded = true;
      },
      (e) => {
        this.segmenterLoading = null;
        throw e;
      },
    );
    return this.segmenterLoading;
  }

  /** Lazy-load pure-Rust CHCZ0001 Mandarin neural prosody weights (`prosody-zh.chcz.gz`). */
  loadProsody(url = `${DATA_BASE}prosody-zh.chcz.gz`): Promise<void> {
    if (this.isProsodyLoaded) return Promise.resolve();
    if (this.prosodyLoading) return this.prosodyLoading;
    this.prosodyLoading = fetchGzBytes(url, true).then(
      (bytes) => {
        call("zhProsodyLoad", { b64: bytesToB64(bytes) });
        this.isProsodyLoaded = true;
      },
      (e) => {
        this.prosodyLoading = null;
        throw e;
      },
    );
    return this.prosodyLoading;
  }
}

/**
 * Lyrics → sung syllables through the built-in front ends: pinyin, the Latin-script language
 * (`lang`: English through the page's dictionary, see EnglishG2P, or Turkish), Korean, Russian,
 * and Mandarin once its lexicon is loaded.
 */
export function lyricsToSyllables(text: string, lang: Lang = "en"): Syllable[] {
  return call("lyricsToSyllables", { text, lang });
}

/**
 * Turkish text → phrases of segments. Its spelling rules are the G2P, so there is no dictionary to
 * load (crates/chimera/src/phonetics/turkish.rs).
 */
export function turkishPhrases(text: string): Phrase[] {
  return call("trPhrases", { text });
}

/**
 * Finnish text → phrases of segments. Its spelling rules are the G2P, so there is no dictionary to
 * load (crates/chimera/src/phonetics/finnish.rs).
 */
export function finnishPhrases(text: string): Phrase[] {
  return call("fiPhrases", { text });
}

/**
 * Han characters and toned pinyin → spoken phrases. Tones are pitch around `f0` (Hz). Needs
 * [`MandarinLexicon.load`] first; a character with no lexicon reading is skipped.
 */
export function mandarinPhrases(text: string, f0: number): Phrase[] {
  return call("zhPhrases", { text, f0 });
}

/** Hiragana or katakana, which spoken Japanese reads once it is not also a Han line. */
export const hasKana = (text: string): boolean => /[\u3040-\u30ff\uff66-\uff9d]/u.test(text);

/** Spoken-Japanese word breaks (`public/data/nlp-ja.bin.gz`), MeCab-lite lexicon (`ja-lexicon.bin.gz`),
 *  and pure-Rust CHCJ0001 neural prosody (`prosody-ja.chcj.gz`). Singing does not use this. */
export class JapaneseSegmenter {
  private loading: Promise<void> | null = null;
  private isLoaded = false;
  private lexLoading: Promise<void> | null = null;
  private isLexLoaded = false;
  private prosodyLoading: Promise<void> | null = null;
  private isProsodyLoaded = false;

  get lexiconLoaded(): boolean {
    return this.isLexLoaded;
  }

  get prosodyLoaded(): boolean {
    return this.isProsodyLoaded;
  }

  load(url = `${DATA_BASE}nlp-ja.bin.gz`): Promise<void> {
    if (this.isLoaded) return Promise.resolve();
    if (this.loading) return this.loading;
    this.loading = fetchGzBytes(url).then(
      (bytes) => {
        call("jaSegLoad", { b64: bytesToB64(bytes) });
        this.isLoaded = true;
      },
      (e) => {
        this.loading = null;
        throw e;
      },
    );
    return this.loading;
  }

  /** Lazy-load pure-Rust JLEX0001 Japanese kanji/reading/accent lexicon (`ja-lexicon.bin.gz`). */
  loadLexicon(url = `${DATA_BASE}ja-lexicon.bin.gz`): Promise<void> {
    if (this.isLexLoaded) return Promise.resolve();
    if (this.lexLoading) return this.lexLoading;
    this.lexLoading = fetchGzBytes(url, true).then(
      (bytes) => {
        call("jaLexiconLoad", { b64: bytesToB64(bytes) });
        this.isLexLoaded = true;
      },
      (e) => {
        this.lexLoading = null;
        throw e;
      },
    );
    return this.lexLoading;
  }

  /** Lazy-load pure-Rust CHCJ0001 Japanese neural prosody weights (`prosody-ja.chcj.gz`). */
  loadProsody(url = `${DATA_BASE}prosody-ja.chcj.gz`): Promise<void> {
    if (this.isProsodyLoaded) return Promise.resolve();
    if (this.prosodyLoading) return this.prosodyLoading;
    this.prosodyLoading = fetchGzBytes(url, true).then(
      (bytes) => {
        call("jaProsodyLoad", { b64: bytesToB64(bytes) });
        this.isProsodyLoaded = true;
      },
      (e) => {
        this.prosodyLoading = null;
        throw e;
      },
    );
    return this.prosodyLoading;
  }
}

export const jaSeg = new JapaneseSegmenter();

/** Pure-Rust/WASM Mandarin neural prosody planning (zero Python server required). */
export function planMandarinNeural(
  text: string,
  options: PlanOptions,
  useDefaultBody = true,
): { phrases: Phrase[]; plan: Plan; model: string; profilePatch?: Partial<VoiceProfile>; bodyMix?: BodyMix } | null {
  return call("planMandarinNeural", { text, options, useDefaultBody });
}

/** Pure-Rust/WASM Japanese neural prosody planning (zero Python server required). */
export function planJapaneseNeural(
  text: string,
  options: PlanOptions,
): { phrases: Phrase[]; plan: Plan; model: string } | null {
  return call("planJapaneseNeural", { text, options });
}

/** Kana → spoken phrases. Pitch is Tokyo heiban around `f0`; a loaded segmenter splits accent phrases. */
export function japanesePhrases(text: string, f0: number): Phrase[] {
  return call("jaPhrases", { text, f0 });
}

// ------------------------------------------------------------------ planning

export interface PlanOptions {
  body: BodyMix;
  /** voice-clock start time (s) */
  t0: number;
  /** speaking-rate multiplier (>1 = faster) */
  rate?: number;
  /** baseline pitch (Hz) */
  f0?: number;
  intonation?: Intonation;
  /** pitch excursion for stressed syllables (fraction) */
  accent?: number;
  /** gesture overlap multiplier (1.25 in spoken English) */
  overlap?: number;
  /** spoken-English phrase-final breathy taper abduction (cm², default 0.025) */
  phraseTaper?: number;
  /** the last segment is held open-ended (a sung note): no end-of-breath release */
  openEnd?: boolean;
  /** a sung phrase (planSong sets it): consonants given a pitch hold it, and pitch ramps shrink
   *  to fit short notes */
  sung?: boolean;
  /** contextual aspiration and weak-vowel timing for English speech or plain IPA Speak input */
  englishSpeech?: boolean;
  /** The performer supplied the phonemes directly in Speak. */
  ipaInput?: boolean;
  /** Speaker-specific 2×2 articulatory vowel-space affine warp (spoken only). */
  vowelAffine?: VowelAffine;
  /** Speaker-specific per-phoneme articulatory offsets (spoken only). */
  phoneShift?: Record<string, Record<string, number>>;
  /** Override declarative phrase F0 declination slope (0.04..0.36; default 0.195). */
  f0Decl?: number;
  /** Speaker vowel-to-consonant duration multiplier (0.75..1.35; default 1.0). */
  vowelDurScale?: number;
  /** Speaker stressed-to-unstressed vowel duration contrast (0.75..1.35; default 1.0). */
  stressedDurScale?: number;
  /** Speaker statement-final carrier breath taper (0.62..1.05; default 0.84, neural prosody). */
  endBreath?: number;
  /** Speaker local F0 excursion gain around phrase declination (0.55..2.20; default 1.0, neural prosody). */
  f0Gain?: number;
  /** Speaker articulator speed multiplier (0.72..1.42; default 1.0). */
  articSpeed?: number;
  /** Speaker velar nasal coarticulation scale (0.0..2.2; default 1.0). */
  velumCoart?: number;
  /** Speaker vowel-space dispersion scale (0.70..1.45; default 1.0). */
  vowelSpace?: number;
  /** Speaker syllable stress-to-unstressed breath contrast (0.0..0.30; default 0.0). */
  breathDyn?: number;
  /** Speaker phrase breath declination span multiplier (0.55..2.2; default 1.0). */
  breathSpan?: number;
}

export function planUtterance(segments: Segment[], options: PlanOptions): Plan {
  return call("planUtterance", { segments, options });
}

/** How many planned segments each segment becomes (a diphthong is planned as its two vowels). */
export function plannedCounts(ipa: string[]): number[] {
  return call("plannedCounts", { ipa });
}

export interface ExternalSegSpline {
  segIdx: number;
  dOn: number[];
  dMid: number[];
  dOff: number[];
  dOnExt?: number[];
  dMidExt?: number[];
  dOffExt?: number[];
  allowConsonant?: boolean;
}

export interface ExternalProsodyOverride {
  segDurMuls?: number[];
  f0Knots?: [number, number][];
  f0Strength?: number;
  segSplines?: ExternalSegSpline[];
  endBr?: number;
  hasQ?: boolean;
  unaspiratedAbdScale?: number;
  fricAbdScale?: number;
  breathSpans?: [number, number, number][];
}

export function planPhrasesBase(
  phrases: { segments: Segment[]; intonation?: Intonation; pause?: number; words?: string[] }[],
  options: PlanOptions,
): { plan: Plan; f0Frames: number[] } {
  return call("planPhrasesBase", {
    phrases: phrases.map((p) => ({ segments: p.segments, intonation: p.intonation, pause: p.pause, words: p.words })),
    options,
  });
}

export function planPhrasesWithOverride(
  phrases: { segments: Segment[]; intonation?: Intonation; pause?: number; words?: string[] }[],
  options: PlanOptions,
  override: ExternalProsodyOverride,
  emotion?: Emotion,
  emotionIntensity?: number,
): Plan {
  return call("planPhrasesWithOverride", {
    phrases: phrases.map((p) => ({ segments: p.segments, intonation: p.intonation, pause: p.pause, words: p.words })),
    options,
    override,
    ...(emotion && emotion !== "neutral"
      ? { emotion, ...(emotionIntensity !== undefined ? { emotionIntensity } : {}) }
      : {}),
  });
}

/** Pure-Rust CHCF0002 zero-auto-cut neural phrasing fallback (returns null if HeadPause isn't loaded). */
export function rephraseEnglishRaw(phrases: Phrase[], female: boolean): Phrase[] | null {
  return call<Phrase[] | null>("enRephraseRaw", { phrases, female });
}

/**
 * Refine syntactic English phrases for connected neural prosody: merges short-clause (`<= 10` words)
 * `Flat` cuts except at `stop/affricate + obstruent/h` boundaries (protecting `/dʒ|t/`, `/d|h/`, `/p|k/`
 * intelligibility while eliminating mid-clause vowel-juncture holes and preserving heavy-subject breaks).
 */
export function refineEnglishPhrases(phrases: Phrase[]): Phrase[] {
  return call<Phrase[]>("enRefinePhrases", { phrases });
}

/**
 * Default English neural controller for GUI: routes punctuation-only phrases through local GPU
 * G384 (12.8M PL-BERT + HeadPause neural phrasing + F0 + 7-ch vowel splines) via `/api/prosody-g384`.
 * Returns `null` immediately if the G384 server is unavailable so the caller seamlessly falls back
 * to Pure-Rust WASM C256 (`prosody-en.chcf.gz`).
 */
export async function planEnglishWithG384(
  text: string,
  phrasesRaw: Phrase[],
  options: PlanOptions & { emotion?: Emotion; emotionIntensity?: number },
  endpoint = "/api/prosody-g384",
): Promise<{ phrases: Phrase[]; plan: Plan; model: string } | null> {
  if (typeof fetch !== "function") return null;
  const female = options.body.female >= 0.5 || (options.f0 !== undefined && options.f0 > 145);
  const f0 = options.f0 ?? (female ? 168.0 : 84.5);
  const post = async <T>(path: string, body: unknown, timeoutMs = 3000): Promise<T | null> => {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const res = await fetch(`${endpoint}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: ctl.signal,
      });
      if (!res.ok) return null;
      return (await res.json()) as T;
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  };

  // Pass 1: neural prosodic phrasing & pause durations (replaces hardcoded auto-cuts!)
  const base0 = planPhrasesBase(phrasesRaw, options);
  const reph = await post<{ phrases: Phrase[]; usedPause?: boolean }>("/rephrase", {
    phrases: phrasesRaw,
    planSegments: base0.plan.segments,
    f0Frames: base0.f0Frames,
    planEnd: base0.plan.end,
    female,
    f0,
  });
  if (!reph || !Array.isArray(reph.phrases) || reph.phrases.length === 0) return null;

  // Pass 2: exact-synced G384 F0 + 7-ch vowel splines + end_br on neural-phrased timeline!
  const phrases = reph.phrases;
  const base1 = planPhrasesBase(phrases, options);
  const pros = await post<{ applied: boolean; model?: string; override?: ExternalProsodyOverride }>("/prosody", {
    text,
    phrases,
    planSegments: base1.plan.segments,
    f0Frames: base1.f0Frames,
    planEnd: base1.plan.end,
    female,
    f0,
  });
  if (!pros) return null;
  let ov = pros.applied && pros.override
    ? (options.endBreath !== undefined ? { ...pros.override, endBr: options.endBreath } : pros.override)
    : null;
  if (ov?.f0Knots && ov.f0Knots.length >= 4 && options.f0Gain !== undefined && Math.abs(options.f0Gain - 1) > 1e-4) {
    const fg = Math.min(2.2, Math.max(0.55, options.f0Gain));
    const ks = ov.f0Knots;
    const m = ks.length;
    let tMu = 0;
    let yMu = 0;
    const ys = ks.map(([t, hz]) => {
      const y = Math.log(Math.max(40, hz));
      tMu += t;
      yMu += y;
      return y;
    });
    tMu /= m;
    yMu /= m;
    let num = 0;
    let den = 1e-6;
    for (let k = 0; k < m; k++) {
      const dt = ks[k][0] - tMu;
      num += dt * (ys[k] - yMu);
      den += dt * dt;
    }
    const b = num / den;
    const loHz = f0 * 0.64;
    const hiHz = f0 * 1.78;
    ov = {
      ...ov,
      f0Knots: ks.map(([t], k) => {
        const trend = yMu + b * (t - tMu);
        const hz = Math.exp(trend + fg * (ys[k] - trend));
        return [t, Math.min(hiHz, Math.max(loHz, hz))] as [number, number];
      }),
    };
  }
  const { emotion, emotionIntensity, ...planOpts } = options;
  const plan = ov
    ? planPhrasesWithOverride(phrases, planOpts, ov, emotion, emotionIntensity)
    : emotion && emotion !== "neutral"
      ? planPhrasesWithOverride(phrases, planOpts, {}, emotion, emotionIntensity)
      : base1.plan;
  return { phrases, plan, model: pros.model ?? "g384" };
}

/**
 * Dedicated Mandarin neural prosody & 8-ch vowel articulation controller (`tools/prosody-server/zh_server.py`)
 * via `/api/prosody-zh`. Completely independent of English G384 (`prosody-g384`) and `prosody-en.chcf.gz`.
 * Returns `null` cleanly when the local ZH prosody server is unavailable so callers fall back to `mandarinPhrases`.
 */
export async function planMandarinWithProsodyZh(
  text: string,
  options: PlanOptions,
  endpoint = "/api/prosody-zh",
  useDefaultBody = true,
): Promise<{ phrases: Phrase[]; plan: Plan; model: string; profilePatch?: Partial<VoiceProfile>; bodyMix?: BodyMix } | null> {
  if (typeof fetch !== "function") return null;
  const female = options.body.female >= 0.5 || (options.f0 !== undefined && options.f0 > 145);
  const f0 = options.f0 ?? (female ? 168.0 : 84.5);
  const post = async <T>(path: string, body: unknown, timeoutMs = 6000): Promise<T | null> => {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const res = await fetch(`${endpoint}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: ctl.signal,
      });
      if (!res.ok) return null;
      return (await res.json()) as T;
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  };

  const reph = await post<{ phrases: Phrase[]; f0Hz?: number; sylMeta?: unknown[]; hasQ?: boolean; bodyMix?: BodyMix }>("/rephrase", {
    text,
    female,
    f0,
  });
  if (!reph || !Array.isArray(reph.phrases) || reph.phrases.length === 0) return null;

  const phrases = reph.phrases;
  const effBody = useDefaultBody && reph.bodyMix && options.body.child === 0 ? reph.bodyMix : options.body;
  const zhOpts: PlanOptions = { ...options, body: effBody, englishSpeech: false, f0: reph.f0Hz ?? f0 };
  const base = planPhrasesBase(phrases, zhOpts);
  const pros = await post<{ applied: boolean; model?: string; override?: ExternalProsodyOverride; profilePatch?: Partial<VoiceProfile> }>("/prosody", {
    text,
    phrases,
    planSegments: base.plan.segments,
    sylMeta: reph.sylMeta,
    f0Hz: reph.f0Hz ?? f0,
    hasQ: reph.hasQ ?? false,
    female,
  });
  if (!pros) return null;
  const ov = pros.applied && pros.override ? pros.override : null;
  const plan = ov ? planPhrasesWithOverride(phrases, zhOpts, ov) : base.plan;
  return { phrases, plan, model: pros.model ?? "prosody-zh", profilePatch: pros.profilePatch, bodyMix: reph.bodyMix };
}

/**
 * Dedicated Japanese neural prosody & 12-ch articulation controller (`tools/prosody-server/ja_server.py`)
 * via `/api/prosody-ja`. Completely independent of English G384 (`prosody-g384`) and Mandarin (`prosody-zh`).
 * Returns `null` cleanly when the local JA prosody server is unavailable so callers fall back to `japanesePhrases`.
 */
export async function planJapaneseWithProsodyJa(
  text: string,
  options: PlanOptions,
  endpoint = "/api/prosody-ja",
): Promise<{ phrases: Phrase[]; plan: Plan; model: string } | null> {
  if (typeof fetch !== "function") return null;
  const female = options.body.female >= 0.5 || (options.f0 !== undefined && options.f0 > 145);
  const f0 = options.f0 ?? (female ? 168.0 : 84.5);
  const post = async <T>(path: string, body: unknown, timeoutMs = 6000): Promise<T | null> => {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const res = await fetch(`${endpoint}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: ctl.signal,
      });
      if (!res.ok) return null;
      return (await res.json()) as T;
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  };

  const reph = await post<{ phrases: Phrase[]; f0Hz?: number; segMeta?: unknown[]; hasQ?: boolean }>("/rephrase", {
    text,
    female,
    f0,
  });
  if (!reph || !Array.isArray(reph.phrases) || reph.phrases.length === 0) return null;

  const phrases = reph.phrases;
  const jaOpts: PlanOptions = { ...options, englishSpeech: false, f0: reph.f0Hz ?? f0 };
  const base = planPhrasesBase(phrases, jaOpts);
  const pros = await post<{ applied: boolean; model?: string; override?: ExternalProsodyOverride }>("/prosody", {
    text,
    phrases,
    planSegments: base.plan.segments,
    segMeta: reph.segMeta,
    f0Hz: reph.f0Hz ?? f0,
    hasQ: reph.hasQ ?? false,
    female,
  });
  if (!pros) return null;
  const ov = pros.applied && pros.override ? pros.override : null;
  const plan = ov ? planPhrasesWithOverride(phrases, jaOpts, ov) : base.plan;
  return { phrases, plan, model: pros.model ?? "prosody-ja" };
}

export type Emotion = "neutral" | "happy" | "angry" | "sad" | "surprise";

export function applyEmotion(
  profile: VoiceProfile | undefined,
  emotion: Emotion,
  isFemale: boolean,
  intensity = 1.0,
): VoiceProfile {
  return call("applyEmotion", { profile, emotion, isFemale, intensity });
}

export function planPhrases(
  phrases: { segments: Segment[]; intonation?: Intonation; pause?: number; words?: string[] }[],
  options: PlanOptions & { emotion?: Emotion; emotionIntensity?: number },
): Plan {
  const { emotion, emotionIntensity, ...planOpts } = options;
  return call("planPhrases", {
    phrases: phrases.map((p) => ({ segments: p.segments, intonation: p.intonation, pause: p.pause, words: p.words })),
    options: planOpts,
    ...(planOpts.endBreath !== undefined ? { endBreath: planOpts.endBreath } : {}),
    ...(planOpts.f0Gain !== undefined ? { f0Gain: planOpts.f0Gain } : {}),
    ...(emotion && emotion !== "neutral"
      ? { emotion, ...(emotionIntensity !== undefined ? { emotionIntensity } : {}) }
      : {}),
  });
}

export function planSong(notes: SungNote[], options: { body: BodyMix; bpm: number; t0: number; vibrato: number }): Plan {
  return call("planSong", { notes, options });
}

export function planNoteOn(syl: Syllable, midi: number, options: { body: BodyMix; vibrato: number; tag: number; legatoFrom?: { syl: Syllable; midi: number } }): Gesture[] {
  return call("planNoteOn", { syl, midi, options });
}

export function planMelisma(midi: number, options: { vibrato: number; tag: number }): Gesture[] {
  return call("planMelisma", { midi, options });
}

export function planNoteOff(syl: Syllable, midi: number, body: BodyMix): Gesture[] {
  return call("planNoteOff", { syl, midi, body });
}

/** Smooth activation 0..1..0 with cosine ramps (for drawing the score; the engine's own blend uses its Rust twin). */
export function activation(g: Gesture, t: number): number {
  if (t <= g.t0 - g.rampIn || t >= g.t1 + g.rampOut) return 0;
  if (t < g.t0) return 0.5 - 0.5 * Math.cos((Math.PI * (t - (g.t0 - g.rampIn))) / Math.max(1e-6, g.rampIn));
  if (t > g.t1) return 0.5 + 0.5 * Math.cos((Math.PI * (t - g.t1)) / Math.max(1e-6, g.rampOut));
  return 1;
}

// ------------------------------------------------------------------ beatbox

export function parseBeat(text: string): (BeatStep | null)[] {
  return call("parseBeat", { text });
}

export function formatBeat(steps: readonly (BeatStep | null)[]): string {
  return call("formatBeat", { steps });
}

/** A beatboxer's ready posture for this body. */
export function beatReady(body: BodyMix): Partial<HumanArtic> {
  return call("beatReady", { body });
}

// ------------------------------------------------------------------ anatomy

/** Resting tongue-tip position (template coordinates) for a jaw and tongue body. */
export function restTip(jaw: number, tbX: number, tbY: number): { x: number; y: number } {
  return call("restTip", { jaw, tbX, tbY });
}

/** Template ↔ body coordinates of one body (mirrors HumanVocalTract::p / un_p, for drawing and dragging). */
export class TractMap {
  readonly scale: number;
  private readonly ph: number;
  constructor(body: HumanBody) {
    this.scale = body.scale;
    this.ph = body.pharynx;
  }
  P(x: number, y: number): { x: number; y: number } {
    const k = this.scale;
    const xx = x > 0.5 ? 0.5 + (x - 0.5) * 0.86 : x;
    const yy = y < 7 ? 7 - (7 - y) * this.ph : y;
    return { x: xx * k, y: yy * k };
  }
  unP(x: number, y: number): { x: number; y: number } {
    const k = this.scale;
    let xx = x / k, yy = y / k;
    if (xx > 0.5) xx = 0.5 + (xx - 0.5) / 0.86;
    if (yy < 7) yy = 7 - (7 - yy) / this.ph;
    return { x: xx, y: yy };
  }
}

/** The main thread's mirror of the worklet's airway for one body and sample rate. */
export interface AirwayModel {
  model: number;
  body: HumanBody;
  nPh: number;
  nOr: number;
  pharynxBranches: { base: number; n: number };
  oralBranches: { base: number; n: number };
  glottisPort: number;
}

export function airwayModel(body: BodyMix, sampleRate: number): AirwayModel {
  return call("model", { body, sampleRate });
}

/** Free a model (its id is invalid afterwards). */
export function dropAirwayModel(m: AirwayModel): void {
  call("dropModel", { model: m.model });
}

export function airwayFrame(m: AirwayModel, artic: HumanArtic): HumanFrame {
  return call("frame", { model: m.model, artic });
}

/** The tract's area function (what the worklet's airway would be given) for an articulation. */
export function airwayAreas(m: AirwayModel, artic: HumanArtic): { phAreas: number[]; orAreas: number[]; phLen: number; orLen: number } {
  return call("apply", { model: m.model, artic });
}

/** Transfer function (dB at 360 log-spaced frequencies 60 Hz–8 kHz) and formants. */
export function airwayTransfer(m: AirwayModel, artic: HumanArtic): { freqs: number[]; db: number[]; formants: number[] } {
  return call("transfer", { model: m.model, artic });
}

// ------------------------------------------------------------------ creatures

/** A creature's telemetry right after construction at these settings (drawn before audio starts). */
export function creaturePreview(id: string, params?: Record<string, number>): CreatureTelemetry {
  return call("creaturePreview", { id, params: params ?? {} });
}
