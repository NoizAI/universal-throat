/**
 * Parser for the unified serverless `CHVC0002` / `CHVC0003` WebGPU Voice Clone binary bundle
 * (`public/data/voice-clone.chvc.gz`), packing:
 *   - `CHVC0002` (legacy Gen 13): ECAPA2 (`q8`) + Perceiver + VocosSTFTClone24k + StudioPolish24k (`w16`)
 *   - `CHVC0003` (Gen 20 ApexV3): ECAPA2 (`q8`) + 1,259-spk Ridge (`ec->sv` + `feat260->R48`) +
 *     VocosSTFTApexV3 (ComplexBandRefiner24k + HNAspirationHead24k + SpkWaveGlottalHead24k, `q8` + `gru.w_hh w16`)
 */

export interface ChvcTensorDesc {
  buf: "w16" | "q8" | "p32";
  off: number;
  shape: number[];
  k2?: number;
  k4?: number;
}

export interface Ecapa2BlockDesc {
  name: string;
  cin: number;
  cout: number;
  sF: number;
  res: boolean;
  ds: string | null;
}

export interface ChvcArchDesc {
  encoderType?: "ecapa2" | "convnext" | "ecapa2_ridge_v20";
  ecapa2Blocks?: Ecapa2BlockDesc[];
  encDim?: number;
  encDils?: number[];
  dRef: number;
  spkD: number;
  mProtos: number;
  nGlobalTok?: number;
  cloneDim: number;
  cloneBlocks: number;
  isCrownGen13: boolean;
  isApexV3Gen20?: boolean;
  ref2dBaseCh?: number;
  waveTdC?: number;
  waveDils?: number[];
  cpolDim: number;
  cpolBlocks: number;
  cpolMaxScale: number;
  hasPolish: boolean;
  polDim: number;
  polBlocks: number;
  polTdC: number;
  polDils: number[];
  bassCap: number;
  sub260RatioCap: number;
}

export interface ParsedChvcGpu {
  version: number;
  arch: ChvcArchDesc;
  tensors: Record<string, ChvcTensorDesc>;
  w16: Uint32Array;
  q8: Uint32Array;
  p32: Float32Array;
}

export function parseChvcForWebGpu(bytes: Uint8Array): ParsedChvcGpu {
  if (bytes.byteLength < 20) {
    throw new Error(`CHVC payload too short (${bytes.byteLength} bytes)`);
  }
  let magic = "";
  for (let i = 0; i < 8; i++) magic += String.fromCharCode(bytes[i]);
  if (magic !== "CHVC0001" && magic !== "CHVC0002" && magic !== "CHVC0003") {
    throw new Error(`Invalid CHVC magic "${magic}" (expected "CHVC0002" or "CHVC0003")`);
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hasQ8 = magic === "CHVC0002" || magic === "CHVC0003";
  const hdrSize = hasQ8 ? 24 : 20;
  const metaLen = dv.getUint32(8, true);
  const w16Bytes = dv.getUint32(12, true);
  const q8Bytes = hasQ8 ? dv.getUint32(16, true) : 0;
  const p32Bytes = dv.getUint32(hasQ8 ? 20 : 16, true);

  const metaEnd = hdrSize + metaLen;
  const w16End = metaEnd + w16Bytes;
  const q8End = w16End + q8Bytes;
  const p32End = q8End + p32Bytes;
  if (p32End > bytes.byteLength) {
    throw new Error(`Truncated CHVC payload: need ${p32End} bytes, got ${bytes.byteLength}`);
  }

  const metaJson = new TextDecoder().decode(bytes.subarray(hdrSize, metaEnd));
  const meta = JSON.parse(metaJson) as {
    version: number;
    arch: ChvcArchDesc;
    tensors: Record<string, ChvcTensorDesc>;
  };

  const w16 = new Uint32Array(w16Bytes >>> 2);
  if (w16Bytes > 0) new Uint8Array(w16.buffer).set(bytes.subarray(metaEnd, w16End));
  const q8 = new Uint32Array(q8Bytes >>> 2);
  if (q8Bytes > 0) new Uint8Array(q8.buffer).set(bytes.subarray(w16End, q8End));
  const p32 = new Float32Array(p32Bytes >>> 2);
  if (p32Bytes > 0) new Uint8Array(p32.buffer).set(bytes.subarray(q8End, p32End));

  return {
    version: meta.version,
    arch: meta.arch,
    tensors: meta.tensors,
    w16,
    q8,
    p32,
  };
}

export function getP32Slice(parsed: ParsedChvcGpu, name: string): Float32Array {
  const desc = parsed.tensors[name];
  if (!desc || desc.buf !== "p32") throw new Error(`Missing p32 tensor "${name}"`);
  let len = 1;
  for (const s of desc.shape) len *= s;
  return parsed.p32.subarray(desc.off, desc.off + len);
}

/** Decompress gzipped bytes (or return raw bytes if already uncompressed `CHVC0001`/`CHVC0002`). */
export async function maybeGunzip(raw: Uint8Array): Promise<Uint8Array> {
  if (raw.byteLength >= 2 && raw[0] === 0x1f && raw[1] === 0x8b) {
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer])
      .stream()
      .pipeThrough(ds);
    const ab = await new Response(stream).arrayBuffer();
    return new Uint8Array(ab);
  }
  return raw;
}
