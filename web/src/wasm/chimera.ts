/**
 * The CHIMERA engine (Rust, compiled to wasm) on the main thread: one compiled module, shared
 * with the AudioWorklet (which instantiates its own copy), and a synchronous JSON call interface
 * for everything that is not real time (planning, G2P, geometry, catalogues).
 * `initChimera()` must resolve before anything calls into the engine (main.tsx awaits it).
 */
type Fn = (...a: number[]) => number;
export interface ChimeraExports {
  memory: WebAssembly.Memory;
  chimera_alloc: Fn;
  chimera_free: Fn;
  chimera_call: Fn;
  chimera_result_ptr: Fn;
  chimera_result_len: Fn;
  [name: string]: Fn | WebAssembly.Memory;
}

export interface BootProgress {
  phase: "download" | "compile" | "ready";
  /** 0..1 progress within initChimera */
  fraction: number;
  loaded?: number;
  total?: number;
}

let module: WebAssembly.Module | null = null;
let exports: ChimeraExports | null = null;
let loading: Promise<void> | null = null;

/** Stream-fetch bytes while reporting real byte progress. */
async function fetchWithProgress(url: string, onProgress?: (p: BootProgress) => void): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`engine: ${url}: HTTP ${res.status}`);
  const headerLen = Number(res.headers.get("content-length") ?? "0");
  // Fallback estimate (~1.75 MB uncompressed wasm) when server omits Content-Length
  const total = headerLen > 0 ? headerLen : 1_750_000;
  if (!res.body || !onProgress) {
    const buf = await res.arrayBuffer();
    onProgress?.({ phase: "download", fraction: 0.72, loaded: buf.byteLength, total: buf.byteLength });
    return buf;
  }
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      const dlFrac = Math.min(0.98, loaded / Math.max(total, loaded));
      onProgress({ phase: "download", fraction: dlFrac * 0.72, loaded, total: headerLen > 0 ? headerLen : undefined });
    }
  }
  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  onProgress({ phase: "download", fraction: 0.72, loaded, total: loaded });
  return merged.buffer;
}

/** Compile and instantiate the engine (once). `source`: the wasm bytes or a URL (default: the bundled build). */
export function initChimera(source?: BufferSource | string, onProgress?: (p: BootProgress) => void): Promise<void> {
  if (loading) return loading;
  loading = (async () => {
    let mod: WebAssembly.Module;
    if (source && typeof source !== "string") {
      onProgress?.({ phase: "compile", fraction: 0.75 });
      mod = await WebAssembly.compile(source);
    } else {
      const url = source ?? (await import("./chimera.wasm?url")).default;
      const bytes = await fetchWithProgress(url, onProgress);
      onProgress?.({ phase: "compile", fraction: 0.78 });
      mod = await WebAssembly.compile(bytes);
    }
    if (WebAssembly.Module.imports(mod).length) throw new Error("engine: the wasm module must not have imports");
    onProgress?.({ phase: "compile", fraction: 0.92 });
    exports = (await WebAssembly.instantiate(mod, {})).exports as unknown as ChimeraExports;
    module = mod;
    onProgress?.({ phase: "ready", fraction: 1 });
  })();
  loading.catch(() => (loading = null)); // a failed load may be retried
  return loading;
}

export function chimeraReady(): boolean {
  return exports !== null;
}

/** The compiled module, for the AudioWorklet's own instance. */
export function chimeraModule(): WebAssembly.Module {
  if (!module) throw new Error("engine not loaded (await initChimera())");
  return module;
}

function x(): ChimeraExports {
  if (!exports) throw new Error("engine not loaded (await initChimera())");
  return exports;
}

const enc = new TextEncoder();
const dec = new TextDecoder();

/** Call the engine's JSON interface (crates/chimera-wasm/src/api.rs); throws on an engine error. */
export function call<T>(fn: string, args: Record<string, unknown> = {}): T {
  const e = x();
  const bytes = enc.encode(JSON.stringify({ fn, ...args }));
  const p = e.chimera_alloc(bytes.length);
  new Uint8Array(e.memory.buffer, p, bytes.length).set(bytes);
  const status = e.chimera_call(p, bytes.length);
  e.chimera_free(p, bytes.length);
  const out = dec.decode(new Uint8Array(e.memory.buffer, e.chimera_result_ptr(), e.chimera_result_len()));
  const v = JSON.parse(out);
  if (status !== 0) throw new Error(`engine ${fn}: ${v.error}`);
  return v as T;
}

function readResultJson<T>(e: ChimeraExports, label: string, status: number): T {
  const out = dec.decode(new Uint8Array(e.memory.buffer, e.chimera_result_ptr(), e.chimera_result_len()));
  const v = JSON.parse(out);
  if (status !== 0) throw new Error(`engine ${label}: ${v.error}`);
  return v as T;
}

/**
 * Load raw `CHCF0001`/`CHCF0002` prosody bytes directly into main-thread WASM without Base64/JSON
 * encoding and without copying or parsing the embedded `CHCV*` cavity block (which lives in the
 * Speak Worker / WebGPU). Returns `{ cavityOffset, cavityLen }`.
 */
export function loadEnProsodyBytes(bytes: Uint8Array): { cavityOffset: number; cavityLen: number } {
  const e = x();
  const probeFn = e.chimera_en_prosody_probe as Fn | undefined;
  const loadSplitFn = e.chimera_en_prosody_load_split as Fn | undefined;
  if (typeof probeFn !== "function" || typeof loadSplitFn !== "function") {
    throw new Error("engine loadEnProsodyBytes: binary prosody exports missing from wasm");
  }

  // Probe the leading bytes (8 MiB covers shipped Conformer on the first try) to locate the
  // embedded cavity span without ever growing main-thread WASM memory by the 80 MB cavity blob.
  let probeLen = Math.min(bytes.length, 8 * 1024 * 1024);
  type ProbeRes =
    | { status: "more" }
    | { status: "none" }
    | { status: "cavity"; offset: number; len: number };
  let probed: ProbeRes = { status: "more" };
  while (true) {
    const p = e.chimera_alloc(probeLen);
    new Uint8Array(e.memory.buffer, p, probeLen).set(bytes.subarray(0, probeLen));
    const status = probeFn(p, probeLen);
    e.chimera_free(p, probeLen);
    probed = readResultJson<ProbeRes>(e, "enProsodyProbe", status);
    if (probed.status !== "more" || probeLen >= bytes.length) break;
    probeLen = Math.min(bytes.length, probeLen * 2);
  }

  if (probed.status === "cavity") {
    const { offset, len } = probed;
    if (offset + len > bytes.length) {
      throw new Error(`engine enProsodyLoad: truncated cavity (${offset} + ${len} > ${bytes.length})`);
    }
    const head = bytes.subarray(0, offset);
    const tail = bytes.subarray(offset + len);
    const pHead = e.chimera_alloc(head.length);
    new Uint8Array(e.memory.buffer, pHead, head.length).set(head);
    const pTail = tail.length > 0 ? e.chimera_alloc(tail.length) : 0;
    if (tail.length > 0) {
      new Uint8Array(e.memory.buffer, pTail, tail.length).set(tail);
    }
    const status = loadSplitFn(pHead, head.length, len, pTail, tail.length);
    if (pTail !== 0) e.chimera_free(pTail, tail.length);
    e.chimera_free(pHead, head.length);
    const res = readResultJson<{ offset: number; len: number }>(e, "enProsodyLoadSplit", status);
    return { cavityOffset: res.offset, cavityLen: res.len };
  }

  // Small CHCF0001 / cavity-less CHCF0002 blob: pass directly as binary.
  const p = e.chimera_alloc(bytes.length);
  new Uint8Array(e.memory.buffer, p, bytes.length).set(bytes);
  const status = loadSplitFn(p, bytes.length, 0, 0, 0);
  e.chimera_free(p, bytes.length);
  const res = readResultJson<{ offset: number; len: number }>(e, "enProsodyLoadSplit", status);
  return { cavityOffset: res.offset, cavityLen: res.len };
}

/**
 * Load raw `CHSM0001` neural semantic encoder bytes directly into main-thread WASM without
 * Base64/JSON encoding.
 */
export function loadEnSemanticBytes(bytes: Uint8Array): void {
  const e = x();
  const loadFn = e.chimera_en_semantic_load as Fn | undefined;
  if (typeof loadFn !== "function") {
    throw new Error("engine loadEnSemanticBytes: binary semantic export missing from wasm");
  }
  const p = e.chimera_alloc(bytes.length);
  new Uint8Array(e.memory.buffer, p, bytes.length).set(bytes);
  const status = loadFn(p, bytes.length);
  e.chimera_free(p, bytes.length);
  readResultJson<{ ok: boolean }>(e, "enSemanticLoad", status);
}
