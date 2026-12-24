/**
 * WebGPU compute engine for `CHCV0008` (`WarmS1MaxW` + `RfmV3MaxW` + `SymVocosW`).
 *
 * Offloads 100% of neural FLOPs (~330.4 GFLOPs per 3 s phrase: S1-V9, Draft Vocos-24k,
 * RFM encode_cond, 12-step CFG-batched Heun RFM, and Final Vocos-24k) to the browser GPU while
 * keeping physical FDTD synthesis and exact DSP (`Kaiser 48<->24`, `mel_24k_vocos`, `fstem`,
 * `viterbi_yin_24k`, `build_multiscale_harm_guide`, `Rng::new(seed)`, `istft_24k_ola`) in Rust/WASM.
 *
 * Automatically enables hardware `shader-f16` GEMM when exposed by the adapter (falling back
 * transparently to core WGSL 1.0 `unpack2x16float` GEMM), caches all `GPUBindGroup`s per scratch
 * allocation, and uses shared-memory tiled Conv2d for `stem2d`.
 */

import {
  type PackedChclGpuLora,
  type ParsedChclGpu,
  foldChclP32Only,
  packChclLoraForGpu,
  parseChclForWebGpu,
} from "./chclParser.ts";
import {
  type BiGru2Desc,
  type Conv1dDesc,
  type Conv2dDesc,
  type ConvNeXtBlkDesc,
  type DenseDesc,
  type GruLayerDesc,
  type LayerNormDesc,
  type ParsedChcv8Gpu,
  type RfmGpuDesc,
  parseChcv8ForWebGpu,
} from "./chcv8Parser.ts";
import {
  WGSL_CONV2D_CFT,
  WGSL_DWCONV1D_LN_ADALN,
  WGSL_FOLD_LORA_W16,
  WGSL_GEMM_F16W,
  WGSL_GEMM_F16_NATIVE,
  WGSL_GRU_SEQ_FUSED,
  WGSL_IM2COL_1D,
  WGSL_LN_ADALN_1D,
  WGSL_RFM_AUX,
} from "./chcv8Shaders.ts";
import {
  GPU_BUFFER_USAGE,
  GPU_MAP_MODE,
  GPU_SHADER_STAGE,
  type GPUAdapterLike,
  type GPUBindGroupLayoutLike,
  type GPUBindGroupLike,
  type GPUBufferLike,
  type GPUCommandEncoderLike,
  type GPUComputePassEncoderLike,
  type GPUComputePipelineLike,
  type GPUDeviceLike,
  getNavigatorGpu,
} from "./webgpuTypes.ts";

const UNIFORM_STRIDE = 256; // Guaranteed WebGPU minUniformBufferOffsetAlignment
const UNIFORM_U32S = UNIFORM_STRIDE / 4; // 64 u32s per slot

/** Bit-exact mirror of Rust `cavity_v8.rs::compute_rfm_transient_blend` (`FLAG_RFM_TRANSIENT_PRESERVE`, bit 8). */
function computeRfmTransientBlend(
  uPadded: Float32Array,
  uDim: number,
  melRaw: Float32Array,
  f0Vec: Float32Array,
  tLen: number,
  jaPhonSpans = false,
): Float32Array {
  if (tLen <= 0) return new Float32Array(0);
  const MEL_MIN = -12.5;
  const B_LO = 0.28;
  const B_HI = 0.60;
  const nCond = uDim - 300;
  const rawLo = new Float32Array(tLen);
  const rawHi = new Float32Array(tLen);
  const flux = new Float32Array(tLen);
  for (let t = 1; t < tLen; t++) {
    let s = 0;
    const cOff = t * 100;
    const pOff = (t - 1) * 100;
    for (let m = 0; m < 100; m++) {
      const a = Math.max(melRaw[cOff + m], MEL_MIN);
      const b = Math.max(melRaw[pOff + m], MEL_MIN);
      s += Math.abs(a - b);
    }
    flux[t] = s / 100;
  }
  if (tLen > 1) flux[0] = flux[1];
  for (let t = 0; t < tLen; t++) {
    const vo = 4 * t + 3 < f0Vec.length ? f0Vec[4 * t + 3] : 0;
    const uv = Math.max(0, Math.min(1, (0.45 - vo) / 0.30));
    const uvStrict = Math.max(0, Math.min(1, (0.30 - vo) / 0.25));
    const fw = Math.max(0, Math.min(1, (flux[t] - 0.55) / 0.45));
    let consSp = 0;
    let vlStopSp = 0;
    const cBase = (t + 2) * uDim + 300;
    if (nCond >= 19 && cBase + 19 <= uPadded.length) {
      if (jaPhonSpans) {
        if (Math.abs(uPadded[cBase + 17]) > 0.5) consSp = 1;
        if (uPadded[cBase + 18] < -0.5) vlStopSp = 1;
      } else {
        for (let ch = 12; ch < 19; ch++) {
          if (uPadded[cBase + ch] > 0.5) {
            consSp = 1;
            break;
          }
        }
        for (let ch = 13; ch < 16; ch++) {
          if (uPadded[cBase + ch] > 0.5) {
            vlStopSp = 1;
            break;
          }
        }
      }
    }
    rawHi[t] = Math.max(0.85 * consSp, uv, 0.85 * fw);
    rawLo[t] = Math.max(uvStrict, vlStopSp);
  }
  const out = new Float32Array(tLen * 2);
  for (let t = 0; t < tLen; t++) {
    const tm = t > 0 ? t - 1 : 0;
    const tp = t + 1 < tLen ? t + 1 : tLen - 1;
    const smLo = (rawLo[tm] + rawLo[t] + rawLo[tp]) / 3;
    const smHi = (rawHi[tm] + rawHi[t] + rawHi[tp]) / 3;
    out[2 * t] = Math.max(0, Math.min(1, B_LO * smLo));
    out[2 * t + 1] = Math.max(0, Math.min(1, B_HI * smHi));
  }
  return out;
}
const UNIFORM_SLOTS = 2048; // 512 KB — comfortably holds an entire S1 + 12-step RFM + Vocos phrase
const FOLD_UNIFORM_BASE = UNIFORM_SLOTS; // Dedicated non-overlapping slots [2048..2303] for GPU LoRA folding
const FOLD_UNIFORM_SLOTS = 256;
const TOTAL_UNIFORM_SLOTS = UNIFORM_SLOTS + FOLD_UNIFORM_SLOTS;
const N_MELS = 100;
const VOCOS_HEAD_DIM = 1026; // 2 * 513
const NO_TMOD = 0xffffffff;

const _f32Tmp = new Float32Array(1);
const _u32Tmp = new Uint32Array(_f32Tmp.buffer);
function f32Bits(v: number): number {
  _f32Tmp[0] = v;
  return _u32Tmp[0];
}

function emoDtSharp(baseDt: number, emoId: number, emoIntensity: number): number {
  if (emoId === 0 || emoIntensity <= 1e-4) return baseDt;
  const k = Math.max(0, Math.min(1.5, emoIntensity));
  if (emoId === 1) return Math.max(0, Math.min(0.22, baseDt + 0.015 * k));
  if (emoId === 2) return Math.max(0, Math.min(0.22, baseDt + 0.025 * k));
  if (emoId === 3) return Math.max(0, baseDt * (1.0 - 0.50 * Math.min(1.2, k)));
  if (emoId === 4) return Math.max(0, Math.min(0.22, baseDt + 0.020 * k));
  return baseDt;
}

const EPS_1E5_BITS = f32Bits(1e-5);

function ceilDiv(a: number, b: number): number {
  return Math.floor((a + b - 1) / b);
}

function isSoftwareAdapter(adapter: GPUAdapterLike): boolean {
  if (adapter.isFallbackAdapter || adapter.info?.isFallbackAdapter) return true;
  const vendor = (adapter.info?.vendor ?? "").toLowerCase();
  const arch = (adapter.info?.architecture ?? "").toLowerCase();
  const desc = (adapter.info?.description ?? "").toLowerCase();
  if (arch.includes("swiftshader") || desc.includes("swiftshader")) return true;
  if (vendor === "microsoft" && (arch.includes("warp") || desc.includes("basic render"))) return true;
  if (arch.includes("llvmpipe") || desc.includes("llvmpipe")) return true;
  return false;
}

export interface WebGpuInitOptions {
  /** Allow software adapters (SwiftShader/WARP) — intended strictly for CI/verification tests. */
  allowFallbackAdapter?: boolean;
  /** Disable `shader-f16` even if supported (useful for A/B testing). */
  disableShaderF16?: boolean;
}

interface ScratchBuffers {
  tCap: number;
  bufA: GPUBufferLike;
  bufB: GPUBufferLike;
  bufC: GPUBufferLike;
  bufD: GPUBufferLike;
  bufE: GPUBufferLike;
  // Persistent phrase-level S1 & RFM buffers
  uPadded: GPUBufferLike;
  melRaw: GPUBufferLike;
  mS1: GPUBufferLike;
  mS1Sh: GPUBufferLike;
  envMel: GPUBufferLike;
  f0Buf: GPUBufferLike;
  condIn: GPUBufferLike;
  harm3: GPUBufferLike;
  hCond: GPUBufferLike;
  rBuf: GPUBufferLike;
  r1Buf: GPUBufferLike;
  v0Buf: GPUBufferLike;
  velOutBuf: GPUBufferLike;
  headOut: GPUBufferLike;
  readback: GPUBufferLike;
}

/**
 * Reusable WebGPU compute engine bound to a loaded `CHCV0008` weight set.
 */
export class Chcv8WebGpuEngine {
  readonly device: GPUDeviceLike;
  readonly adapterName: string;
  readonly hasShaderF16: boolean;
  readonly parsed: ParsedChcv8Gpu;

  private readonly w16Buf: GPUBufferLike;
  private readonly p32Buf: GPUBufferLike;
  private readonly uniformBuf: GPUBufferLike;
  private readonly uniformStage = new Uint32Array(TOTAL_UNIFORM_SLOTS * UNIFORM_U32S);
  private uniformSlot = 0;

  // Bind group layouts & pipelines
  private readonly bglGemm: GPUBindGroupLayoutLike;
  private readonly bglIm2Col: GPUBindGroupLayoutLike;
  private readonly bglP32IO: GPUBindGroupLayoutLike;
  private readonly bglAux: GPUBindGroupLayoutLike;

  private readonly pipeGemm: GPUComputePipelineLike;
  private readonly pipeIm2Col: GPUComputePipelineLike;
  private readonly pipeConv2d: GPUComputePipelineLike;
  private readonly pipeDwLn: GPUComputePipelineLike;
  private readonly pipeLn: GPUComputePipelineLike;
  private readonly pipeGru: GPUComputePipelineLike;
  private readonly pipeFoldLora: GPUComputePipelineLike;

  private readonly pipeS1MelDelta: GPUComputePipelineLike;
  private readonly pipeS1AddBwdGamma: GPUComputePipelineLike;
  private readonly pipeS1ApplyFilm: GPUComputePipelineLike;
  private readonly pipeS1DctEnv: GPUComputePipelineLike;
  private readonly pipeS1DtSharp: GPUComputePipelineLike;
  private readonly pipePackCondMels: GPUComputePipelineLike;
  private readonly emoStage: Float32Array | null;
  private readonly pipePackCondF0: GPUComputePipelineLike;
  private readonly pipePackStem: GPUComputePipelineLike;
  private readonly pipePackVel: GPUComputePipelineLike;
  private readonly pipeCfgHeun: GPUComputePipelineLike;
  private readonly pipeMergeMel: GPUComputePipelineLike;
  private readonly pipeDefogFmax: GPUComputePipelineLike;
  private readonly pipeDefogMean: GPUComputePipelineLike;
  private readonly pipeDefogApply: GPUComputePipelineLike;

  private scratch: ScratchBuffers | null = null;
  private readonly bufIds = new WeakMap<GPUBufferLike, number>();
  private nextBufId = 1;
  private readonly bgCache = new Map<string, GPUBindGroupLike>();
  private disposed = false;
  private readonly baseW16: Uint32Array;
  private readonly baseP32: Float32Array;
  private baseW16Buf: GPUBufferLike | null = null;
  private loraF32Buf: GPUBufferLike | null = null;
  private bgFoldLora: GPUBindGroupLike | null = null;
  private cjkLora: ParsedChclGpu | null = null;
  private cjkPacked: PackedChclGpuLora | null = null;
  private readonly cjkP32Cache = new Map<number, Float32Array>();
  private activeCjkLang = -1; // -1 = English base w16, 0 = zh, 1 = ja
  private activeCjkBank = -1; // -1 = English base p32, 0..3 = folded CJK bank

  get hasS1(): boolean {
    return this.parsed.s1 !== null;
  }

  /** True when the CHCV0008 blob sets header bit `FLAG_USE_X24_F0` (`1 << 5`), skipping draft Vocos. */
  get useX24F0(): boolean {
    return (this.parsed.flags & 32) !== 0;
  }

  get hasCjkLora(): boolean {
    return this.cjkLora !== null && this.cjkPacked !== null;
  }

  /**
   * Load or clear optional `CHCL0003` CJK LoRA weights.
   * Uploads LoRA A/B once (~16 MB) and folds `W_eff = W_base + B @ A` directly on the GPU in < 2 ms
   * whenever language switches, with zero extra GPU FLOPs during inference and bit-exact English restore.
   */
  setCjkLora(bytes: Uint8Array | null): boolean {
    this.cjkP32Cache.clear();
    if (!bytes || bytes.length === 0) {
      this.cjkLora = null;
      this.cjkPacked = null;
      this.bgFoldLora = null;
      if (this.loraF32Buf) {
        this.loraF32Buf.destroy();
        this.loraF32Buf = null;
      }
      this.applyCjkBank(0, false);
      return true;
    }
    const parsed = parseChclForWebGpu(bytes);
    if (!parsed) return false;
    const packed = packChclLoraForGpu(this.parsed, parsed);

    if (!this.baseW16Buf) {
      const w16Bytes = Math.max(16, this.baseW16.byteLength);
      this.baseW16Buf = this.device.createBuffer({
        size: w16Bytes,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC,
        label: "chcv8.baseW16",
      });
      if (this.baseW16.byteLength > 0) {
        this.device.queue.writeBuffer(this.baseW16Buf, 0, this.baseW16);
      }
    }
    if (this.loraF32Buf) this.loraF32Buf.destroy();
    this.loraF32Buf = this.device.createBuffer({
      size: Math.max(16, packed.loraF32.byteLength),
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      label: "chcl.loraF32",
    });
    this.device.queue.writeBuffer(this.loraF32Buf, 0, packed.loraF32);
    this.bgFoldLora = this.device.createBindGroup({
      layout: this.bglP32IO,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 64 } },
        { binding: 1, resource: { buffer: this.baseW16Buf } },
        { binding: 2, resource: { buffer: this.loraF32Buf } },
        { binding: 3, resource: { buffer: this.w16Buf } },
      ],
    });

    this.cjkLora = parsed;
    this.cjkPacked = packed;
    this.activeCjkLang = -2;
    this.activeCjkBank = -2;
    return true;
  }

  private applyCjkBank(cjkLang: number, isFem: boolean): void {
    if (cjkLang === 0 || !this.cjkLora || !this.cjkPacked) {
      if (this.activeCjkLang !== -1) {
        if (this.baseW16Buf && this.baseW16.byteLength > 0) {
          const enc = this.device.createCommandEncoder({ label: "chcl.restoreEnW16" });
          enc.copyBufferToBuffer(this.baseW16Buf, 0, this.w16Buf, 0, this.baseW16.byteLength);
          this.device.queue.submit([enc.finish()]);
        } else if (this.baseW16.byteLength > 0) {
          this.device.queue.writeBuffer(this.w16Buf, 0, this.baseW16);
        }
        this.activeCjkLang = -1;
      }
      if (this.activeCjkBank !== -1) {
        if (this.baseP32.byteLength > 0) this.device.queue.writeBuffer(this.p32Buf, 0, this.baseP32);
        this.activeCjkBank = -1;
      }
      return;
    }
    const lang = cjkLang - 1;
    const bank = lang * 2 + (isFem ? 1 : 0);

    // 1. Fold w16 on GPU only when language changes (M/F share identical LoRA A/B weights!).
    if (this.activeCjkLang !== lang && this.baseW16Buf && this.bgFoldLora) {
      const ops = this.cjkPacked.opsByLang[lang] ?? [];
      const enc = this.device.createCommandEncoder({ label: `chcl.foldLang${lang}` });
      if (this.baseW16.byteLength > 0) {
        enc.copyBufferToBuffer(this.baseW16Buf, 0, this.w16Buf, 0, this.baseW16.byteLength);
      }
      if (ops.length > 0) {
        if (ops.length > FOLD_UNIFORM_SLOTS) {
          throw new Error(`CHCL0003 fold op count ${ops.length} exceeds pool ${FOLD_UNIFORM_SLOTS}`);
        }
        const pass = enc.beginComputePass({ label: "pass.foldLoraW16" });
        pass.setPipeline(this.pipeFoldLora);
        for (let i = 0; i < ops.length; i++) {
          const op = ops[i];
          const slot = FOLD_UNIFORM_BASE + i;
          const base = slot * UNIFORM_U32S;
          this.uniformStage[base + 0] = op.desc.rows >>> 0;
          this.uniformStage[base + 1] = op.desc.cols >>> 0;
          this.uniformStage[base + 2] = op.desc.k2 >>> 0;
          this.uniformStage[base + 3] = op.rank >>> 0;
          this.uniformStage[base + 4] = op.desc.wOff >>> 0;
          this.uniformStage[base + 5] = op.aOff >>> 0;
          this.uniformStage[base + 6] = op.bOff >>> 0;
          this.uniformStage[base + 7] = 0;
          pass.setBindGroup(0, this.bgFoldLora, [slot * UNIFORM_STRIDE]);
          pass.dispatchWorkgroups(ceilDiv(op.desc.k2, 16), ceilDiv(op.desc.rows, 16), 1);
        }
        pass.end();
        this.device.queue.writeBuffer(
          this.uniformBuf,
          FOLD_UNIFORM_BASE * UNIFORM_STRIDE,
          this.uniformStage,
          FOLD_UNIFORM_BASE * UNIFORM_U32S,
          ops.length * UNIFORM_U32S,
        );
      }
      this.device.queue.submit([enc.finish()]);
      this.activeCjkLang = lang;
    }

    // 2. Upload cached small p32 FiLM bank (~0.3 ms) when bank changes.
    if (this.activeCjkBank !== bank) {
      let p32 = this.cjkP32Cache.get(bank);
      if (!p32) {
        p32 = foldChclP32Only(
          this.parsed,
          this.cjkLora,
          this.baseP32,
          bank,
          this.parsed.cjkHFilmOff,
          this.parsed.cjkMelBiasOff,
        );
        this.cjkP32Cache.set(bank, p32);
      }
      if (p32.byteLength > 0) this.device.queue.writeBuffer(this.p32Buf, 0, p32);
      this.activeCjkBank = bank;
    }
  }

  private constructor(
    device: GPUDeviceLike,
    adapterName: string,
    hasShaderF16: boolean,
    parsed: ParsedChcv8Gpu,
  ) {
    this.device = device;
    this.adapterName = adapterName;
    this.hasShaderF16 = hasShaderF16;
    this.parsed = parsed;
    this.baseW16 = parsed.w16;
    this.baseP32 = parsed.p32;

    const w16Bytes = Math.max(16, parsed.w16.byteLength);
    this.w16Buf = device.createBuffer({
      size: w16Bytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      label: "chcv8.w16",
    });
    if (parsed.w16.byteLength > 0) {
      device.queue.writeBuffer(this.w16Buf, 0, parsed.w16);
    }

    const p32Bytes = Math.max(16, parsed.p32.byteLength);
    this.p32Buf = device.createBuffer({
      size: p32Bytes,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      label: "chcv8.p32",
    });
    if (parsed.p32.byteLength > 0) {
      device.queue.writeBuffer(this.p32Buf, 0, parsed.p32);
    }

    this.uniformBuf = device.createBuffer({
      size: TOTAL_UNIFORM_SLOTS * UNIFORM_STRIDE,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
      label: "chcv8.uniformPool",
    });

    const uEntry = {
      binding: 0,
      visibility: GPU_SHADER_STAGE.COMPUTE,
      buffer: { type: "uniform" as const, hasDynamicOffset: true, minBindingSize: 64 },
    };
    const roEntry = (b: number) => ({
      binding: b,
      visibility: GPU_SHADER_STAGE.COMPUTE,
      buffer: { type: "read-only-storage" as const },
    });
    const rwEntry = (b: number) => ({
      binding: b,
      visibility: GPU_SHADER_STAGE.COMPUTE,
      buffer: { type: "storage" as const },
    });

    this.bglGemm = device.createBindGroupLayout({
      label: "bgl.gemm",
      entries: [uEntry, roEntry(1), roEntry(2), roEntry(3), rwEntry(4)],
    });
    this.bglIm2Col = device.createBindGroupLayout({
      label: "bgl.im2col",
      entries: [uEntry, roEntry(1), rwEntry(2)],
    });
    this.bglP32IO = device.createBindGroupLayout({
      label: "bgl.p32io",
      entries: [uEntry, roEntry(1), roEntry(2), rwEntry(3)],
    });
    this.bglAux = device.createBindGroupLayout({
      label: "bgl.aux",
      entries: [uEntry, roEntry(1), roEntry(2), roEntry(3), roEntry(4), rwEntry(5), rwEntry(6)],
    });

    const makePipe = (code: string, bgl: GPUBindGroupLayoutLike, entryPoint: string, label: string) => {
      const mod = device.createShaderModule({ code, label });
      const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
      return device.createComputePipeline({ layout, compute: { module: mod, entryPoint }, label });
    };

    this.pipeGemm = makePipe(
      hasShaderF16 ? WGSL_GEMM_F16_NATIVE : WGSL_GEMM_F16W,
      this.bglGemm,
      "main",
      hasShaderF16 ? "pipe.gemmF16" : "pipe.gemm",
    );
    this.pipeIm2Col = makePipe(WGSL_IM2COL_1D, this.bglIm2Col, "main", "pipe.im2col");
    this.pipeConv2d = makePipe(WGSL_CONV2D_CFT, this.bglP32IO, "main", "pipe.conv2d");
    this.pipeDwLn = makePipe(WGSL_DWCONV1D_LN_ADALN, this.bglP32IO, "main", "pipe.dwln");
    this.pipeLn = makePipe(WGSL_LN_ADALN_1D, this.bglP32IO, "main", "pipe.ln");
    this.pipeGru = makePipe(WGSL_GRU_SEQ_FUSED, this.bglGemm, "main", "pipe.gru");
    this.pipeFoldLora = makePipe(WGSL_FOLD_LORA_W16, this.bglP32IO, "main", "pipe.foldLora");

    const auxMod = device.createShaderModule({ code: WGSL_RFM_AUX, label: "mod.aux" });
    const auxLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bglAux] });
    const mkAux = (entryPoint: string, label: string) =>
      device.createComputePipeline({ layout: auxLayout, compute: { module: auxMod, entryPoint }, label });

    this.pipeS1MelDelta = mkAux("s1_mel_delta", "pipe.s1MelDelta");
    this.pipeS1AddBwdGamma = mkAux("s1_add_bwd_gamma", "pipe.s1AddBwdGamma");
    this.pipeS1ApplyFilm = mkAux("s1_apply_film", "pipe.s1ApplyFilm");
    this.pipeS1DctEnv = mkAux("s1_dct_and_env", "pipe.s1DctEnv");
    this.pipeS1DtSharp = mkAux("s1_dt_sharp", "pipe.s1DtSharp");
    this.pipePackCondMels = mkAux("pack_cond_mels_harm", "pipe.packCondMels");
    this.emoStage = parsed.emoFilm ? new Float32Array(parsed.emoFilm.dynTotalFloats) : null;
    this.pipePackCondF0 = mkAux("pack_cond_f0", "pipe.packCondF0");
    this.pipePackStem = mkAux("pack_stem_in", "pipe.packStem");
    this.pipePackVel = mkAux("pack_vel_in", "pipe.packVel");
    this.pipeCfgHeun = mkAux("cfg_heun_update", "pipe.cfgHeun");
    this.pipeMergeMel = mkAux("merge_final_mel", "pipe.mergeMel");
    this.pipeDefogFmax = mkAux("defog_frame_max", "pipe.defogFmax");
    this.pipeDefogMean = mkAux("defog_bin_mean", "pipe.defogMean");
    this.pipeDefogApply = mkAux("defog_mel_apply", "pipe.defogApply");
  }

  /**
   * Attempt to initialize WebGPU and upload a `CHCV0008` weight blob.
   * Returns `null` cleanly if WebGPU is unavailable, only a software adapter is present
   * (unless `allowFallbackAdapter: true`), the blob is not `CHCV0008`, or GPU limits are insufficient.
   */
  static async create(bytes: Uint8Array, opts: WebGpuInitOptions = {}): Promise<Chcv8WebGpuEngine | null> {
    const gpu = getNavigatorGpu();
    if (!gpu) return null;

    const parsed = parseChcv8ForWebGpu(bytes);
    if (!parsed) return null;

    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return null;
    if (!opts.allowFallbackAdapter && isSoftwareAdapter(adapter)) return null;

    const needWeightBytes = Math.max(16, parsed.w16.byteLength);
    if (
      adapter.limits.maxStorageBufferBindingSize < needWeightBytes ||
      adapter.limits.maxComputeInvocationsPerWorkgroup < 256 ||
      adapter.limits.maxComputeWorkgroupStorageSize < 8192
    ) {
      return null;
    }

    const useF16 = !opts.disableShaderF16 && adapter.features.has("shader-f16");
    const reqFeatures = useF16 ? ["shader-f16"] : [];
    const reqLimits: Record<string, number> = {};
    if (needWeightBytes > 134_217_728) {
      reqLimits.maxStorageBufferBindingSize = Math.min(
        adapter.limits.maxStorageBufferBindingSize,
        Math.ceil(needWeightBytes / 256) * 256,
      );
      reqLimits.maxBufferSize = Math.min(
        adapter.limits.maxBufferSize,
        Math.max(268_435_456, reqLimits.maxStorageBufferBindingSize),
      );
    }

    const desc: { requiredFeatures?: string[]; requiredLimits?: Record<string, number> } = {};
    if (reqFeatures.length > 0) desc.requiredFeatures = reqFeatures;
    if (Object.keys(reqLimits).length > 0) desc.requiredLimits = reqLimits;

    const device = await adapter.requestDevice(Object.keys(desc).length > 0 ? desc : undefined);
    const info = adapter.info;
    const adapterName =
      [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" / ") || "WebGPU";
    return new Chcv8WebGpuEngine(device, adapterName, useF16, parsed);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.destroyScratch();
    this.w16Buf.destroy();
    this.p32Buf.destroy();
    this.uniformBuf.destroy();
    if (this.baseW16Buf) {
      this.baseW16Buf.destroy();
      this.baseW16Buf = null;
    }
    if (this.loraF32Buf) {
      this.loraF32Buf.destroy();
      this.loraF32Buf = null;
    }
    this.device.destroy();
  }

  private destroyScratch(): void {
    this.bgCache.clear();
    if (!this.scratch) return;
    const s = this.scratch;
    this.scratch = null;
    s.bufA.destroy();
    s.bufB.destroy();
    s.bufC.destroy();
    s.bufD.destroy();
    s.bufE.destroy();
    s.uPadded.destroy();
    s.melRaw.destroy();
    s.mS1.destroy();
    s.mS1Sh.destroy();
    s.envMel.destroy();
    s.f0Buf.destroy();
    s.condIn.destroy();
    s.harm3.destroy();
    s.hCond.destroy();
    s.rBuf.destroy();
    s.r1Buf.destroy();
    s.v0Buf.destroy();
    s.velOutBuf.destroy();
    s.headOut.destroy();
    s.readback.destroy();
  }

  private bufId(b: GPUBufferLike): number {
    let id = this.bufIds.get(b);
    if (id === undefined) {
      id = this.nextBufId++;
      this.bufIds.set(b, id);
    }
    return id;
  }

  private ensureScratch(tLen: number): ScratchBuffers {
    if (this.scratch && this.scratch.tCap >= tLen) return this.scratch;
    this.destroyScratch();

    const tCap = Math.max(tLen, 256);
    const tPadCap = tCap + 6;
    const { s1, s2, rfm, nLo } = this.parsed;
    const maxD = Math.max(s2.d, rfm?.dim ?? 0, s1?.d ?? 0);
    const maxH = Math.max(s2.h, rfm?.hidden ?? 0, s1?.h ?? 0, s1?.ext?.hSym ?? 0);
    const maxIm2Col = Math.max(
      7 * N_MELS,
      s1 ? 5 * s1.uDim : 0,
      rfm ? Math.max(5 * rfm.condCin, 3 * rfm.velCin) : 0,
    );
    const maxStem = rfm ? 2 * 32 * nLo * tCap : 64;
    const maxGruGi = Math.max(
      rfm ? 2 * tCap * 3 * rfm.dim : 64,
      s1 ? tPadCap * 3 * s1.d : 64,
    );

    const mk = (floats: number, usage: number, label: string) => {
      const size = Math.max(16, floats * 4);
      if (
        (usage & GPU_BUFFER_USAGE.STORAGE) !== 0 &&
        size > this.device.limits.maxStorageBufferBindingSize
      ) {
        throw new Error(`CHCV0008 WebGPU buffer ${label} (${size} B) exceeds device limit`);
      }
      const b = this.device.createBuffer({ size, usage, label });
      this.bufId(b);
      return b;
    };
    const RW = GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.COPY_SRC;

    const headFloats = tCap * VOCOS_HEAD_DIM;
    const condCin = rfm?.condCin ?? 16;
    const rfmDim = rfm?.dim ?? 16;
    const velCin = rfm?.velCin ?? 16;
    const s1UDim = s1?.uDim ?? 16;

    this.scratch = {
      tCap,
      bufA: mk(Math.max(2 * tPadCap * maxD, maxStem), RW, "s.A"),
      bufB: mk(Math.max(2 * tPadCap * maxIm2Col, maxStem, 2 * tPadCap * maxD), RW, "s.B"),
      bufC: mk(Math.max(2 * tPadCap * maxH, maxGruGi, maxStem), RW, "s.C"),
      bufD: mk(Math.max(2 * tPadCap * maxD, 2 * tCap * velCin, maxStem), RW, "s.D"),
      bufE: mk(Math.max(2 * 4 * nLo * tCap, 2 * tPadCap * maxD), RW, "s.E"),
      uPadded: mk(tPadCap * s1UDim, RW, "s.uPad"),
      melRaw: mk(tCap * N_MELS, RW, "s.melRaw"),
      mS1: mk(tCap * N_MELS, RW, "s.mS1"),
      mS1Sh: mk(tCap * N_MELS, RW, "s.mS1Sh"),
      envMel: mk(tCap * N_MELS, RW, "s.envMel"),
      f0Buf: mk(tCap * 4, RW, "s.f0"),
      condIn: mk(tCap * condCin, RW, "s.condIn"),
      harm3: mk(tCap * 3 * nLo, RW, "s.harm3"),
      hCond: mk(tCap * rfmDim, RW, "s.hCond"),
      rBuf: mk(tCap * nLo, RW, "s.rBuf"),
      r1Buf: mk(tCap * nLo, RW, "s.r1Buf"),
      v0Buf: mk(tCap * nLo, RW, "s.v0Buf"),
      velOutBuf: mk(2 * tCap * nLo, RW, "s.velOut"),
      headOut: mk(headFloats, RW, "s.headOut"),
      readback: mk(headFloats, GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST, "s.readback"),
    };
    return this.scratch;
  }

  // ---------- Uniform & cached BindGroup helpers ----------

  private pushU(values: number[]): number {
    const slot = this.uniformSlot++;
    if (slot >= UNIFORM_SLOTS) {
      throw new Error(`CHCV0008 WebGPU uniform pool exhausted (${slot} >= ${UNIFORM_SLOTS})`);
    }
    const base = slot * UNIFORM_U32S;
    for (let i = 0; i < values.length; i++) {
      this.uniformStage[base + i] = values[i] >>> 0;
    }
    for (let i = values.length; i < 16; i++) {
      this.uniformStage[base + i] = 0;
    }
    return slot * UNIFORM_STRIDE;
  }

  private flushUniforms(startSlot: number): void {
    const count = this.uniformSlot - startSlot;
    if (count <= 0) return;
    this.device.queue.writeBuffer(
      this.uniformBuf,
      startSlot * UNIFORM_STRIDE,
      this.uniformStage,
      startSlot * UNIFORM_U32S,
      count * UNIFORM_U32S,
    );
  }

  private bgGemm(xBuf: GPUBufferLike, outBuf: GPUBufferLike): GPUBindGroupLike {
    const key = `g:${this.bufId(xBuf)}:${this.bufId(outBuf)}`;
    let bg = this.bgCache.get(key);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.bglGemm,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 64 } },
          { binding: 1, resource: { buffer: this.w16Buf } },
          { binding: 2, resource: { buffer: this.p32Buf } },
          { binding: 3, resource: { buffer: xBuf } },
          { binding: 4, resource: { buffer: outBuf } },
        ],
      });
      this.bgCache.set(key, bg);
    }
    return bg;
  }

  private bgIm2Col(xBuf: GPUBufferLike, outBuf: GPUBufferLike): GPUBindGroupLike {
    const key = `i:${this.bufId(xBuf)}:${this.bufId(outBuf)}`;
    let bg = this.bgCache.get(key);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.bglIm2Col,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 64 } },
          { binding: 1, resource: { buffer: xBuf } },
          { binding: 2, resource: { buffer: outBuf } },
        ],
      });
      this.bgCache.set(key, bg);
    }
    return bg;
  }

  private bgP32IO(xBuf: GPUBufferLike, outBuf: GPUBufferLike): GPUBindGroupLike {
    const key = `p:${this.bufId(xBuf)}:${this.bufId(outBuf)}`;
    let bg = this.bgCache.get(key);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.bglP32IO,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 64 } },
          { binding: 1, resource: { buffer: this.p32Buf } },
          { binding: 2, resource: { buffer: xBuf } },
          { binding: 3, resource: { buffer: outBuf } },
        ],
      });
      this.bgCache.set(key, bg);
    }
    return bg;
  }

  private bgAux(
    aBuf: GPUBufferLike,
    bBuf: GPUBufferLike,
    cBuf: GPUBufferLike,
    out0: GPUBufferLike,
    out1: GPUBufferLike,
  ): GPUBindGroupLike {
    const key = `a:${this.bufId(aBuf)}:${this.bufId(bBuf)}:${this.bufId(cBuf)}:${this.bufId(out0)}:${this.bufId(out1)}`;
    let bg = this.bgCache.get(key);
    if (!bg) {
      bg = this.device.createBindGroup({
        layout: this.bglAux,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: 64 } },
          { binding: 1, resource: { buffer: this.p32Buf } },
          { binding: 2, resource: { buffer: aBuf } },
          { binding: 3, resource: { buffer: bBuf } },
          { binding: 4, resource: { buffer: cBuf } },
          { binding: 5, resource: { buffer: out0 } },
          { binding: 6, resource: { buffer: out1 } },
        ],
      });
      this.bgCache.set(key, bg);
    }
    return bg;
  }

  // ---------- Primitive op encoders ----------

  private encGemm(
    pass: GPUComputePassEncoderLike,
    m: DenseDesc,
    M: number,
    xBuf: GPUBufferLike,
    outBuf: GPUBufferLike,
    mode = 0,
    gammaOff = 0,
    xOff = 0,
    outOff = 0,
  ): void {
    const uOff = this.pushU([M, m.rows, m.cols, m.k2, xOff, m.wOff, m.bOff, outOff, mode, gammaOff]);
    pass.setPipeline(this.pipeGemm);
    pass.setBindGroup(0, this.bgGemm(xBuf, outBuf), [uOff]);
    pass.dispatchWorkgroups(ceilDiv(m.rows, 64), ceilDiv(M, 64), 1);
  }

  private encConv1d(
    pass: GPUComputePassEncoderLike,
    conv: Conv1dDesc,
    B: number,
    tIn: number,
    xBuf: GPUBufferLike,
    colScratch: GPUBufferLike,
    outBuf: GPUBufferLike,
    tOut = tIn,
  ): void {
    const total = B * tOut * conv.k * conv.inCh;
    const uCol = this.pushU([B, tIn, conv.inCh, conv.k, conv.padL, 0, 0, tOut]);
    pass.setPipeline(this.pipeIm2Col);
    pass.setBindGroup(0, this.bgIm2Col(xBuf, colScratch), [uCol]);
    pass.dispatchWorkgroups(ceilDiv(total, 256), 1, 1);
    this.encGemm(pass, conv.mat, B * tOut, colScratch, outBuf, 0, 0);
  }

  private encConv2d(
    pass: GPUComputePassEncoderLike,
    conv: Conv2dDesc,
    B: number,
    H: number,
    T: number,
    actSilu: boolean,
    xBuf: GPUBufferLike,
    outBuf: GPUBufferLike,
  ): void {
    const uOff = this.pushU([
      B,
      conv.inCh,
      conv.outCh,
      H,
      T,
      conv.kh,
      conv.kw,
      actSilu ? 1 : 0,
      conv.wOff,
      conv.bOff,
      0,
      0,
    ]);
    pass.setPipeline(this.pipeConv2d);
    pass.setBindGroup(0, this.bgP32IO(xBuf, outBuf), [uOff]);
    pass.dispatchWorkgroups(ceilDiv(T, 16), ceilDiv(conv.outCh, 32), B * H);
  }

  private encLn(
    pass: GPUComputePassEncoderLike,
    ln: LayerNormDesc,
    B: number,
    T: number,
    xBuf: GPUBufferLike,
    outBuf: GPUBufferLike,
    tmodOff = NO_TMOD,
    epsBits = 0,
  ): void {
    const uOff = this.pushU([B, T, ln.dim, ln.wOff, ln.bOff, tmodOff, 0, 0, epsBits]);
    pass.setPipeline(this.pipeLn);
    pass.setBindGroup(0, this.bgP32IO(xBuf, outBuf), [uOff]);
    pass.dispatchWorkgroups(T, B, 1);
  }

  private encConvNeXt(
    pass: GPUComputePassEncoderLike,
    blk: ConvNeXtBlkDesc,
    B: number,
    T: number,
    hBuf: GPUBufferLike,
    normBuf: GPUBufferLike,
    midBuf: GPUBufferLike,
    tmodOff = NO_TMOD,
  ): void {
    const uDw = this.pushU([
      B,
      T,
      blk.dim,
      blk.dw.k,
      blk.dw.dil,
      blk.dw.padL,
      blk.dw.wOff,
      blk.dw.bOff,
      blk.ln.wOff,
      blk.ln.bOff,
      tmodOff,
      0,
      0,
    ]);
    pass.setPipeline(this.pipeDwLn);
    pass.setBindGroup(0, this.bgP32IO(hBuf, normBuf), [uDw]);
    pass.dispatchWorkgroups(T, B, 1);

    this.encGemm(pass, blk.pw1, B * T, normBuf, midBuf, 1, 0);
    this.encGemm(pass, blk.pw2, B * T, midBuf, hBuf, 2, blk.gammaOff);
  }

  private encUniGru(
    pass: GPUComputePassEncoderLike,
    gru: GruLayerDesc,
    T: number,
    xBuf: GPUBufferLike,
    giBuf: GPUBufferLike,
    outBuf: GPUBufferLike,
    addRes: boolean,
    reverse = false,
  ): void {
    const H = gru.hidDim;
    const H2 = (H + 1) >> 1;
    this.encGemm(pass, gru.wIh, T, xBuf, giBuf, 0, 0);
    const u = this.pushU([
      1,
      T,
      H,
      H2,
      0,
      0,
      gru.wHh.wOff,
      gru.wHh.wOff,
      gru.wHh.bOff,
      gru.wHh.bOff,
      0,
      addRes ? 1 : 0,
      1, // uniDir = 1
      reverse ? 1 : 0,
    ]);
    pass.setPipeline(this.pipeGru);
    pass.setBindGroup(0, this.bgGemm(giBuf, outBuf), [u]);
    pass.dispatchWorkgroups(1, 1, 1);
  }

  private encBiGru2(
    pass: GPUComputePassEncoderLike,
    gru: BiGru2Desc,
    B: number,
    T: number,
    hBuf: GPUBufferLike,
    giBuf: GPUBufferLike,
    midBuf: GPUBufferLike,
    addResToH: boolean,
  ): void {
    const H = gru.dim >> 1;
    const H2 = (H + 1) >> 1;
    const giStride = B * T * 3 * H;

    this.encGemm(pass, gru.l0F.wIh, B * T, hBuf, giBuf, 0, 0, 0, 0);
    this.encGemm(pass, gru.l0B.wIh, B * T, hBuf, giBuf, 0, 0, 0, giStride);
    {
      const u0 = this.pushU([
        B,
        T,
        H,
        H2,
        0,
        giStride,
        gru.l0F.wHh.wOff,
        gru.l0B.wHh.wOff,
        gru.l0F.wHh.bOff,
        gru.l0B.wHh.bOff,
        0,
        0,
        0,
      ]);
      pass.setPipeline(this.pipeGru);
      pass.setBindGroup(0, this.bgGemm(giBuf, midBuf), [u0]);
      pass.dispatchWorkgroups(2, B, 1);
    }

    this.encGemm(pass, gru.l1F.wIh, B * T, midBuf, giBuf, 0, 0, 0, 0);
    this.encGemm(pass, gru.l1B.wIh, B * T, midBuf, giBuf, 0, 0, 0, giStride);
    {
      const u1 = this.pushU([
        B,
        T,
        H,
        H2,
        0,
        giStride,
        gru.l1F.wHh.wOff,
        gru.l1B.wHh.wOff,
        gru.l1F.wHh.bOff,
        gru.l1B.wHh.bOff,
        0,
        addResToH ? 1 : 0,
        0,
      ]);
      pass.setPipeline(this.pipeGru);
      pass.setBindGroup(0, this.bgGemm(giBuf, hBuf), [u1]);
      pass.dispatchWorkgroups(2, B, 1);
    }
  }

  private encSymVocos(
    pass: GPUComputePassEncoderLike,
    s: ScratchBuffers,
    melBuf: GPUBufferLike,
    tLen: number,
  ): void {
    const { s2 } = this.parsed;
    this.encConv1d(pass, s2.embed, 1, tLen, melBuf, s.bufB, s.bufD);
    this.encLn(pass, s2.normIn, 1, tLen, s.bufD, s.bufA);
    for (const blk of s2.blocks) {
      this.encConvNeXt(pass, blk, 1, tLen, s.bufA, s.bufB, s.bufC);
    }
    this.encLn(pass, s2.normOut, 1, tLen, s.bufA, s.bufB);
    this.encGemm(pass, s2.head, tLen, s.bufB, s.headOut, 0, 0);
  }

  private encPredVel(
    pass: GPUComputePassEncoderLike,
    rfm: RfmGpuDesc,
    s: ScratchBuffers,
    rSrcBuf: GPUBufferLike,
    evalSlot: number,
    B: number,
    tLen: number,
    tmodVelInOffs: number[] = rfm.tmodVelInOffs,
    tmodBlkOffs: number[][] = rfm.tmodBlkOffs,
  ): void {
    const nLo = rfm.nLo;
    const plane = nLo * tLen;
    {
      const uPack = this.pushU([B, tLen, nLo, 0]);
      pass.setPipeline(this.pipePackStem);
      pass.setBindGroup(0, this.bgAux(rSrcBuf, s.harm3, s.hCond, s.bufA, s.bufE), [uPack]);
      pass.dispatchWorkgroups(ceilDiv(B * 3 * plane, 256), 1, 1);
    }
    this.encConv2d(pass, rfm.stem2dC0, B, nLo, tLen, true, s.bufA, s.bufB);
    this.encConv2d(pass, rfm.stem2dC1, B, nLo, tLen, true, s.bufB, s.bufC);
    this.encConv2d(pass, rfm.stem2dC2, B, nLo, tLen, false, s.bufC, s.bufE);

    {
      const uVel = this.pushU([B, tLen, nLo, rfm.dim, rfm.nullCondOff, 0, 0, 0]);
      pass.setPipeline(this.pipePackVel);
      pass.setBindGroup(0, this.bgAux(s.bufE, rSrcBuf, s.hCond, s.bufD, s.bufA), [uVel]);
      pass.dispatchWorkgroups(ceilDiv(B * tLen * rfm.velCin, 256), 1, 1);
    }

    this.encConv1d(pass, rfm.velIn, B, tLen, s.bufD, s.bufB, s.bufE);
    this.encLn(pass, rfm.velInLn, B, tLen, s.bufE, s.bufA, tmodVelInOffs[evalSlot]);
    this.encBiGru2(pass, rfm.velBiGru, B, tLen, s.bufA, s.bufC, s.bufD, true);

    const blkTmods = tmodBlkOffs[evalSlot];
    for (let i = 0; i < rfm.velBlocks.length; i++) {
      this.encConvNeXt(pass, rfm.velBlocks[i], B, tLen, s.bufA, s.bufB, s.bufC, blkTmods[i]);
    }

    this.encLn(pass, rfm.velOutLn, B, tLen, s.bufA, s.bufB);
    this.encGemm(pass, rfm.velOut, B * tLen, s.bufB, s.velOutBuf, 0, 0);
  }

  private async readbackHead(encoder: GPUCommandEncoderLike, s: ScratchBuffers, tLen: number): Promise<Float32Array> {
    const byteLen = tLen * VOCOS_HEAD_DIM * 4;
    encoder.copyBufferToBuffer(s.headOut, 0, s.readback, 0, byteLen);
    this.device.queue.submit([encoder.finish()]);
    await s.readback.mapAsync(GPU_MAP_MODE.READ, 0, byteLen);
    try {
      const mapped = s.readback.getMappedRange(0, byteLen);
      const copy = new Float32Array(tLen * VOCOS_HEAD_DIM);
      copy.set(new Float32Array(mapped));
      return copy;
    } finally {
      s.readback.unmap();
    }
  }

  /**
   * Run `S1-V9` (`WarmS1MaxW` base) + DCT sharpening + `L_env` + Draft `SymVocosW` in one GPU pass.
   * Keeps `mS1`, `mS1Sh`, and `envMel` resident on GPU for the subsequent RFM stage.
   */
  async runS1AndDraftVocos(
    uPadded: Float32Array,
    melRaw: Float32Array,
    tLen: number,
    emoId = 0,
    emoIntensity = 0,
  ): Promise<Float32Array> {
    this.applyCjkBank(0, false);
    const s1 = this.parsed.s1;
    if (!s1) throw new Error("CHCV0008 GPU S1-V9 not available");
    const s = this.ensureScratch(tLen);
    const tPad = tLen + 6;
    const tH = tLen + 2;
    const emoOn = emoId > 0 && emoIntensity > 1e-4;
    const dtSharpEff = emoDtSharp(s1.dtSharp, emoId, emoIntensity);
    const ef = emoOn ? this.parsed.emoFilm : null;
    let useFilm = false;
    if (ef && this.emoStage && emoId >= 1 && emoId <= 4) {
      // Exact match to Rust `voice_cond[0] > 0.0` (stored at uPadded frame 4, channel 300).
      const isFem = uPadded[4 * s1.uDim + 300] > 0.0;
      const bankIdx = (emoId - 1) * 2 + (isFem ? 1 : 0);
      if (bankIdx < ef.banks.length) {
        const k = Math.max(0.0, Math.min(1.5, emoIntensity));
        const src = ef.banks[bankIdx];
        const dst = this.emoStage;
        for (let i = 0; i < dst.length; i++) dst[i] = src[i] * k;
        this.device.queue.writeBuffer(this.p32Buf, ef.dynBaseOff * 4, dst);
        useFilm = true;
      }
    }

    this.device.queue.writeBuffer(s.uPadded, 0, uPadded, 0, tPad * s1.uDim);
    this.device.queue.writeBuffer(s.melRaw, 0, melRaw, 0, tLen * N_MELS);
    this.uniformSlot = 0;

    const enc = this.device.createCommandEncoder({ label: "chcv8.s1DraftVocos" });
    const pass = enc.beginComputePass({ label: "pass.s1DraftVocos" });

    // 1. S1-V9 / WarmNonCausalS1Max forward
    this.encConv1d(pass, s1.inConv, 1, tPad, s.uPadded, s.bufB, s.bufD, tH);
    this.encLn(pass, s1.inLn, 1, tH, s.bufD, s.bufA, NO_TMOD, EPS_1E5_BITS); // eps = 1e-5!

    if (s1.ext) {
      // Run backward 2-layer GRU on h0[0..tLen] before fwdGru1 mutates bufA (h0) in-place.
      this.encLn(pass, s1.ext.bwdLn, 1, tLen, s.bufA, s.bufB); // eps = 1e-6
      this.encUniGru(pass, s1.ext.bwdGru0, tLen, s.bufB, s.bufC, s.bufD, false, true);
      this.encUniGru(pass, s1.ext.bwdGru1, tLen, s.bufD, s.bufC, s.bufE, false, true); // bufE = gb1
    }

    this.encUniGru(pass, s1.fwdGru0, tH, s.bufA, s.bufC, s.bufD, false, false);
    this.encUniGru(pass, s1.fwdGru1, tH, s.bufD, s.bufC, s.bufA, true, false); // bufA = h0 + gf1

    if (s1.ext) {
      // h[t] += gb1[min(t, tLen-1)] * bwd_gamma
      const uBwd = this.pushU([tH, tLen, s1.d, s1.ext.bwdGammaOff]);
      pass.setPipeline(this.pipeS1AddBwdGamma);
      pass.setBindGroup(0, this.bgAux(s.bufE, s.bufB, s.bufC, s.bufA, s.bufD), [uBwd]);
      pass.dispatchWorkgroups(ceilDiv(tH * s1.d, 256), 1, 1);
    }

    const filmStride = useFilm && ef ? 2 * ef.dS1 : 0;
    for (let bi = 0; bi < s1.baseBlocks.length; bi++) {
      const tmod = useFilm && ef && bi < ef.nS1Base ? ef.dynBaseOff + bi * filmStride : NO_TMOD;
      this.encConvNeXt(pass, s1.baseBlocks[bi], 1, tH, s.bufA, s.bufB, s.bufC, tmod);
    }
    this.encLn(pass, s1.outLn, 1, tLen, s.bufA, s.bufB, useFilm && ef ? ef.dynOutOff : NO_TMOD); // first tLen frames, eps = 1e-6
    this.encGemm(pass, s1.outProj, tLen, s.bufB, s.bufE, 0, 0); // bufE = base_deltas

    // 2. Optional symmetric ConvNeXt refinement + residual mel + DCT sharpening + L_env
    const nMelEl = tLen * N_MELS;
    const biasOff = useFilm && ef ? ef.dynMelBiasOff : NO_TMOD;
    if (s1.ext) {
      for (let bi = 0; bi < s1.ext.symBlocks.length; bi++) {
        const tmod = useFilm && ef && bi < ef.nS1Sym ? ef.dynSymOff + bi * filmStride : NO_TMOD;
        this.encConvNeXt(pass, s1.ext.symBlocks[bi], 1, tH, s.bufA, s.bufB, s.bufC, tmod);
      }
      this.encLn(pass, s1.ext.symOutLn, 1, tLen, s.bufA, s.bufB, useFilm && ef ? ef.dynSymOutOff : NO_TMOD);
      this.encGemm(pass, s1.ext.symOutProj, tLen, s.bufB, s.bufC, 0, 0); // bufC = d_sym
      const uDelta = this.pushU([nMelEl, 1, biasOff, 0]);
      pass.setPipeline(this.pipeS1MelDelta);
      pass.setBindGroup(0, this.bgAux(s.melRaw, s.bufE, s.bufC, s.mS1, s.bufD), [uDelta]);
      pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
    } else {
      const uDelta = this.pushU([nMelEl, 0, biasOff, 0]);
      pass.setPipeline(this.pipeS1MelDelta);
      pass.setBindGroup(0, this.bgAux(s.melRaw, s.bufE, s.bufC, s.mS1, s.bufD), [uDelta]);
      pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
    }
    {
      const uDct = this.pushU([tLen, s1.mDctOff, s1.lEnvOff, 0]);
      pass.setPipeline(this.pipeS1DctEnv);
      pass.setBindGroup(0, this.bgAux(s.mS1, s.bufA, s.bufB, s.bufD, s.envMel), [uDct]);
      pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
    }
    {
      const uDt = this.pushU([tLen, f32Bits(dtSharpEff), 0, 0]);
      pass.setPipeline(this.pipeS1DtSharp);
      pass.setBindGroup(0, this.bgAux(s.bufD, s.bufA, s.bufB, s.mS1Sh, s.bufE), [uDt]);
      pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
    }

    // 3. Draft Vocos-24k decode directly from GPU-resident mS1Sh
    this.encSymVocos(pass, s, s.mS1Sh, tLen);
    pass.end();
    this.flushUniforms(0);
    return this.readbackHead(enc, s, tLen);
  }

  /**
   * Run `SymVocosW` on CPU-computed `m_s1_sh [tLen, 100]` (used when `!hasS1`).
   */
  async decodeVocosHead(mS1Sh: Float32Array, tLen: number): Promise<Float32Array> {
    this.applyCjkBank(0, false);
    const s = this.ensureScratch(tLen);
    this.uniformSlot = 0;
    this.device.queue.writeBuffer(s.mS1Sh, 0, mS1Sh, 0, tLen * N_MELS);

    const enc = this.device.createCommandEncoder({ label: "chcv8.draftVocos" });
    const pass = enc.beginComputePass({ label: "pass.draftVocos" });
    this.encSymVocos(pass, s, s.mS1Sh, tLen);
    pass.end();
    this.flushUniforms(0);
    return this.readbackHead(enc, s, tLen);
  }

  /**
   * Pack `cond_in` on GPU from GPU-resident `envMel` + `mS1` plus WASM `f0Vec` + `harm3`,
   * then run `RFM` + final `SymVocosW`.
   */
  async runRfmAndFinalVocosFromF0(
    f0Vec: Float32Array,
    harm3: Float32Array,
    r0: Float32Array,
    tLen: number,
    emoId = 0,
    emoIntensity = 0,
  ): Promise<Float32Array> {
    const rfm = this.parsed.rfm;
    if (!rfm) throw new Error("CHCV0008 has no RFM module");
    const s = this.ensureScratch(tLen);
    const nLo = rfm.nLo;
    const nEl = tLen * nLo;

    this.device.queue.writeBuffer(s.f0Buf, 0, f0Vec, 0, tLen * 4);
    this.device.queue.writeBuffer(s.harm3, 0, harm3, 0, tLen * 3 * nLo);
    this.device.queue.writeBuffer(s.rBuf, 0, r0, 0, nEl);
    this.uniformSlot = 0;

    return this.executeRfmAndFinalVocos(rfm, s, tLen, true, emoId, emoIntensity);
  }

  /**
   * Run `RFM` + final `SymVocosW` from CPU-packed `condIn` + `envMel` (used when `!hasS1`).
   */
  async runRfmAndFinalVocos(
    condIn: Float32Array,
    harm3: Float32Array,
    envMel: Float32Array,
    r0: Float32Array,
    tLen: number,
    emoId = 0,
    emoIntensity = 0,
  ): Promise<Float32Array> {
    const rfm = this.parsed.rfm;
    if (!rfm) throw new Error("CHCV0008 has no RFM module");
    const s = this.ensureScratch(tLen);
    const nLo = rfm.nLo;
    const nEl = tLen * nLo;

    this.device.queue.writeBuffer(s.condIn, 0, condIn, 0, tLen * rfm.condCin);
    this.device.queue.writeBuffer(s.harm3, 0, harm3, 0, tLen * 3 * nLo);
    this.device.queue.writeBuffer(s.envMel, 0, envMel, 0, tLen * N_MELS);
    this.device.queue.writeBuffer(s.rBuf, 0, r0, 0, nEl);
    this.uniformSlot = 0;

    return this.executeRfmAndFinalVocos(rfm, s, tLen, false, emoId, emoIntensity);
  }

  /**
   * Single-pass CJK WebGPU pipeline (`cavityLang` in `{1=zh, 2=ja}`):
   * folds `CHCL0003` (`S1 + RFM + SymVocos`) into `w16`/`p32` once on bank switch, runs folded
   * `S1` (with `h_film` & `mel_bias`), skips draft Vocos completely (using exact `x24` `f0Vec` +
   * `harm3` from WASM Stage 1), and runs folded `RFM + SymVocos`.
   */
  async runCjkS1RfmVocos(
    uPadded: Float32Array,
    melRaw: Float32Array,
    f0Vec: Float32Array,
    harm3: Float32Array,
    r0: Float32Array,
    tLen: number,
    cjkLang: number,
  ): Promise<Float32Array> {
    const s1 = this.parsed.s1;
    const rfm = this.parsed.rfm;
    const chcl = this.cjkLora;
    if (!s1 || !rfm || !chcl || cjkLang <= 0) {
      throw new Error("CHCL0003 CJK GPU pipeline unavailable");
    }
    const isFem = uPadded[4 * s1.uDim + 300] > 0.0;
    this.applyCjkBank(cjkLang, isFem);

    const s = this.ensureScratch(tLen);
    const tPad = tLen + 6;
    const tH = tLen + 2;
    const nLo = rfm.nLo;
    const nEl = tLen * nLo;

    this.device.queue.writeBuffer(s.uPadded, 0, uPadded, 0, tPad * s1.uDim);
    this.device.queue.writeBuffer(s.melRaw, 0, melRaw, 0, tLen * N_MELS);
    this.device.queue.writeBuffer(s.f0Buf, 0, f0Vec, 0, tLen * 4);
    this.device.queue.writeBuffer(s.harm3, 0, harm3, 0, tLen * 3 * nLo);
    this.device.queue.writeBuffer(s.rBuf, 0, r0, 0, nEl);
    this.uniformSlot = 0;

    // 1. Folded S1 forward (with h_film + mel_bias + DCT/L_env/dtSharp)
    {
      const startSlot = this.uniformSlot;
      const enc = this.device.createCommandEncoder({ label: "chcl.s1" });
      const pass = enc.beginComputePass({ label: "pass.chclS1" });

      this.encConv1d(pass, s1.inConv, 1, tPad, s.uPadded, s.bufB, s.bufD, tH);
      this.encLn(pass, s1.inLn, 1, tH, s.bufD, s.bufA, NO_TMOD, EPS_1E5_BITS);

      if (s1.ext) {
        this.encLn(pass, s1.ext.bwdLn, 1, tLen, s.bufA, s.bufB);
        this.encUniGru(pass, s1.ext.bwdGru0, tLen, s.bufB, s.bufC, s.bufD, false, true);
        this.encUniGru(pass, s1.ext.bwdGru1, tLen, s.bufD, s.bufC, s.bufE, false, true);
      }

      this.encUniGru(pass, s1.fwdGru0, tH, s.bufA, s.bufC, s.bufD, false, false);
      this.encUniGru(pass, s1.fwdGru1, tH, s.bufD, s.bufC, s.bufA, true, false);

      if (s1.ext) {
        const uBwd = this.pushU([tH, tLen, s1.d, s1.ext.bwdGammaOff]);
        pass.setPipeline(this.pipeS1AddBwdGamma);
        pass.setBindGroup(0, this.bgAux(s.bufE, s.bufB, s.bufC, s.bufA, s.bufD), [uBwd]);
        pass.dispatchWorkgroups(ceilDiv(tH * s1.d, 256), 1, 1);
      }

      // Apply S1 h_film in-place on bufA
      if (chcl.s1) {
        const uHf = this.pushU([tH, s1.d, this.parsed.cjkHFilmOff, 0]);
        pass.setPipeline(this.pipeS1ApplyFilm);
        pass.setBindGroup(0, this.bgAux(s.bufB, s.bufC, s.bufD, s.bufA, s.bufE), [uHf]);
        pass.dispatchWorkgroups(ceilDiv(tH * s1.d, 256), 1, 1);
      }

      for (let bi = 0; bi < s1.baseBlocks.length; bi++) {
        this.encConvNeXt(pass, s1.baseBlocks[bi], 1, tH, s.bufA, s.bufB, s.bufC, NO_TMOD);
      }
      this.encLn(pass, s1.outLn, 1, tLen, s.bufA, s.bufB, NO_TMOD);
      this.encGemm(pass, s1.outProj, tLen, s.bufB, s.bufE, 0, 0);

      const nMelEl = tLen * N_MELS;
      const biasOff = chcl.s1 ? this.parsed.cjkMelBiasOff : NO_TMOD;
      if (s1.ext) {
        for (let bi = 0; bi < s1.ext.symBlocks.length; bi++) {
          this.encConvNeXt(pass, s1.ext.symBlocks[bi], 1, tH, s.bufA, s.bufB, s.bufC, NO_TMOD);
        }
        this.encLn(pass, s1.ext.symOutLn, 1, tLen, s.bufA, s.bufB, NO_TMOD);
        this.encGemm(pass, s1.ext.symOutProj, tLen, s.bufB, s.bufC, 0, 0);
        const uDelta = this.pushU([nMelEl, 1, biasOff, 0]);
        pass.setPipeline(this.pipeS1MelDelta);
        pass.setBindGroup(0, this.bgAux(s.melRaw, s.bufE, s.bufC, s.mS1, s.bufD), [uDelta]);
        pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
      } else {
        const uDelta = this.pushU([nMelEl, 0, biasOff, 0]);
        pass.setPipeline(this.pipeS1MelDelta);
        pass.setBindGroup(0, this.bgAux(s.melRaw, s.bufE, s.bufC, s.mS1, s.bufD), [uDelta]);
        pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
      }
      {
        const uDct = this.pushU([tLen, s1.mDctOff, s1.lEnvOff, 0]);
        pass.setPipeline(this.pipeS1DctEnv);
        pass.setBindGroup(0, this.bgAux(s.mS1, s.bufA, s.bufB, s.bufD, s.envMel), [uDct]);
        pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
      }
      {
        const uDt = this.pushU([tLen, f32Bits(chcl.dtSharp), 0, 0]);
        pass.setPipeline(this.pipeS1DtSharp);
        pass.setBindGroup(0, this.bgAux(s.bufD, s.bufA, s.bufB, s.mS1Sh, s.bufE), [uDt]);
        pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
      }
      pass.end();
      this.flushUniforms(startSlot);
      this.device.queue.submit([enc.finish()]);
    }

    // 2. Folded RFM + Final Folded SymVocos (exact CJK nSteps/cfg/dtSharp/applyDefog)
    return this.executeRfmAndFinalVocos(
      rfm,
      s,
      tLen,
      true,
      0,
      0,
      chcl.rfmCfg,
      chcl.dtSharp,
      chcl.applyDefog,
      chcl.rfmSteps,
    );
  }

  /** Single-pass native `S1 + RFM + SymVocos` using precomputed `x24` F0 (`flags & 8`, skips draft Vocos). */
  async runSinglePassS1RfmVocos(
    uPadded: Float32Array,
    melRaw: Float32Array,
    f0Vec: Float32Array,
    harm3: Float32Array,
    r0: Float32Array,
    tLen: number,
  ): Promise<Float32Array> {
    const s1 = this.parsed.s1;
    const rfm = this.parsed.rfm;
    if (!s1 || !rfm) {
      throw new Error("CHCV0008 single-pass S1+RFM unavailable");
    }
    if (this.activeCjkLang !== -1 || this.activeCjkBank !== -1) {
      this.applyCjkBank(0, false);
    }

    const s = this.ensureScratch(tLen);
    const tPad = tLen + 6;
    const tH = tLen + 2;
    const nLo = rfm.nLo;
    const nEl = tLen * nLo;

    this.device.queue.writeBuffer(s.uPadded, 0, uPadded, 0, tPad * s1.uDim);
    this.device.queue.writeBuffer(s.melRaw, 0, melRaw, 0, tLen * N_MELS);
    this.device.queue.writeBuffer(s.f0Buf, 0, f0Vec, 0, tLen * 4);
    this.device.queue.writeBuffer(s.harm3, 0, harm3, 0, tLen * 3 * nLo);
    this.device.queue.writeBuffer(s.rBuf, 0, r0, 0, nEl);
    this.uniformSlot = 0;

    {
      const startSlot = this.uniformSlot;
      const enc = this.device.createCommandEncoder({ label: "chcv8.s1SinglePass" });
      const pass = enc.beginComputePass({ label: "pass.s1SinglePass" });

      this.encConv1d(pass, s1.inConv, 1, tPad, s.uPadded, s.bufB, s.bufD, tH);
      this.encLn(pass, s1.inLn, 1, tH, s.bufD, s.bufA, NO_TMOD, EPS_1E5_BITS);

      if (s1.ext) {
        this.encLn(pass, s1.ext.bwdLn, 1, tLen, s.bufA, s.bufB);
        this.encUniGru(pass, s1.ext.bwdGru0, tLen, s.bufB, s.bufC, s.bufD, false, true);
        this.encUniGru(pass, s1.ext.bwdGru1, tLen, s.bufD, s.bufC, s.bufE, false, true);
      }

      this.encUniGru(pass, s1.fwdGru0, tH, s.bufA, s.bufC, s.bufD, false, false);
      this.encUniGru(pass, s1.fwdGru1, tH, s.bufD, s.bufC, s.bufA, true, false);

      if (s1.ext) {
        const uBwd = this.pushU([tH, tLen, s1.d, s1.ext.bwdGammaOff]);
        pass.setPipeline(this.pipeS1AddBwdGamma);
        pass.setBindGroup(0, this.bgAux(s.bufE, s.bufB, s.bufC, s.bufA, s.bufD), [uBwd]);
        pass.dispatchWorkgroups(ceilDiv(tH * s1.d, 256), 1, 1);
      }

      for (let bi = 0; bi < s1.baseBlocks.length; bi++) {
        this.encConvNeXt(pass, s1.baseBlocks[bi], 1, tH, s.bufA, s.bufB, s.bufC, NO_TMOD);
      }
      this.encLn(pass, s1.outLn, 1, tLen, s.bufA, s.bufB, NO_TMOD);
      this.encGemm(pass, s1.outProj, tLen, s.bufB, s.bufE, 0, 0);

      const nMelEl = tLen * N_MELS;
      if (s1.ext) {
        for (let bi = 0; bi < s1.ext.symBlocks.length; bi++) {
          this.encConvNeXt(pass, s1.ext.symBlocks[bi], 1, tH, s.bufA, s.bufB, s.bufC, NO_TMOD);
        }
        this.encLn(pass, s1.ext.symOutLn, 1, tLen, s.bufA, s.bufB, NO_TMOD);
        this.encGemm(pass, s1.ext.symOutProj, tLen, s.bufB, s.bufC, 0, 0);
        const uDelta = this.pushU([nMelEl, 1, NO_TMOD, 0]);
        pass.setPipeline(this.pipeS1MelDelta);
        pass.setBindGroup(0, this.bgAux(s.melRaw, s.bufE, s.bufC, s.mS1, s.bufD), [uDelta]);
        pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
      } else {
        const uDelta = this.pushU([nMelEl, 0, NO_TMOD, 0]);
        pass.setPipeline(this.pipeS1MelDelta);
        pass.setBindGroup(0, this.bgAux(s.melRaw, s.bufE, s.bufC, s.mS1, s.bufD), [uDelta]);
        pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
      }
      {
        const uDct = this.pushU([tLen, s1.mDctOff, s1.lEnvOff, 0]);
        pass.setPipeline(this.pipeS1DctEnv);
        pass.setBindGroup(0, this.bgAux(s.mS1, s.bufA, s.bufB, s.bufD, s.envMel), [uDct]);
        pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
      }
      {
        const uDt = this.pushU([tLen, f32Bits(this.parsed.dtSharp), 0, 0]);
        pass.setPipeline(this.pipeS1DtSharp);
        pass.setBindGroup(0, this.bgAux(s.bufD, s.bufA, s.bufB, s.mS1Sh, s.bufE), [uDt]);
        pass.dispatchWorkgroups(ceilDiv(nMelEl, 256), 1, 1);
      }
      pass.end();
      this.flushUniforms(startSlot);
      this.device.queue.submit([enc.finish()]);
    }

    const tpWeights = (this.parsed.flags & 256) !== 0
      ? computeRfmTransientBlend(uPadded, s1.uDim, melRaw, f0Vec, tLen, (this.parsed.flags & 128) !== 0)
      : undefined;
    const applyDefog = (this.parsed.flags & 2048) === 0;
    return this.executeRfmAndFinalVocos(rfm, s, tLen, true, 0, 0, undefined, undefined, applyDefog, undefined, tpWeights);
  }

  private executeRfmAndFinalVocos(
    rfm: RfmGpuDesc,
    s: ScratchBuffers,
    tLen: number,
    packCondOnGpu: boolean,
    emoId = 0,
    emoIntensity = 0,
    cfgOverride?: number,
    dtSharpOverride?: number,
    applyDefog = true,
    nStepsOverride?: number,
    tpWeights?: Float32Array,
  ): Promise<Float32Array> {
    const nLo = rfm.nLo;
    const nEl = tLen * nLo;
    const cfgVal = cfgOverride ?? this.parsed.cfgDefault;
    const useCfg = Math.abs(cfgVal - 1.0) >= 1e-3;
    const B = useCfg ? 2 : 1;
    const wantSteps = Math.max(1, nStepsOverride ?? this.parsed.nStepsDefault);
    const use8 = wantSteps === 8 && rfm.tmod8VelInOffs.length >= 16;
    const nSteps = use8 ? 8 : Math.max(1, this.parsed.nStepsDefault);
    const tmodVel = use8 ? rfm.tmod8VelInOffs : rfm.tmodVelInOffs;
    const tmodBlk = use8 ? rfm.tmod8BlkOffs : rfm.tmodBlkOffs;
    const dt = 1.0 / nSteps;
    const dtBits = f32Bits(dt);
    const cfgBits = f32Bits(cfgVal);

    // 1. Optional GPU pack_cond_in + encode_cond
    {
      const startSlot = this.uniformSlot;
      const enc = this.device.createCommandEncoder({ label: "chcv8.encodeCond" });
      const pass = enc.beginComputePass({ label: "pass.encodeCond" });

      if (packCondOnGpu) {
        const uMels = this.pushU([tLen, nLo, rfm.nHi, 0]);
        pass.setPipeline(this.pipePackCondMels);
        pass.setBindGroup(0, this.bgAux(s.envMel, s.mS1, s.harm3, s.condIn, s.bufE), [uMels]);
        pass.dispatchWorkgroups(ceilDiv(tLen * rfm.condCin, 256), 1, 1);

        const uF0 = this.pushU([tLen, nLo, rfm.nHi, 0]);
        pass.setPipeline(this.pipePackCondF0);
        pass.setBindGroup(0, this.bgAux(s.f0Buf, s.bufA, s.bufB, s.condIn, s.bufE), [uF0]);
        pass.dispatchWorkgroups(ceilDiv(tLen * 4, 256), 1, 1);
      }

      this.encConv1d(pass, rfm.condIn, 1, tLen, s.condIn, s.bufB, s.bufD);
      this.encLn(pass, rfm.condLn, 1, tLen, s.bufD, s.bufA);
      this.encBiGru2(pass, rfm.condBiGru, 1, tLen, s.bufA, s.bufC, s.bufD, true);
      for (const blk of rfm.condBlocks) {
        this.encConvNeXt(pass, blk, 1, tLen, s.bufA, s.bufB, s.bufC);
      }
      this.encLn(pass, rfm.condOutLn, 1, tLen, s.bufA, s.hCond);
      pass.end();
      this.flushUniforms(startSlot);
      this.device.queue.submit([enc.finish()]);
    }

    // 2. RFM Heun ODE loop — 1 non-blocking submit per step to prevent GPU watchdog/TDR timeouts.
    for (let step = 0; step < nSteps; step++) {
      const startSlot = this.uniformSlot;
      const enc = this.device.createCommandEncoder({ label: `chcv8.rfmStep${step}` });
      const pass = enc.beginComputePass({ label: `pass.rfmStep${step}` });

      const slot0 = nSteps >= 2 ? step * 2 : step;
      this.encPredVel(pass, rfm, s, s.rBuf, slot0, B, tLen, tmodVel, tmodBlk);

      if (nSteps >= 2) {
        const uPred = this.pushU([nEl, useCfg ? 1 : 0, 0, 0, dtBits, cfgBits, 0, 0]);
        pass.setPipeline(this.pipeCfgHeun);
        pass.setBindGroup(0, this.bgAux(s.velOutBuf, s.rBuf, s.bufA, s.v0Buf, s.r1Buf), [uPred]);
        pass.dispatchWorkgroups(ceilDiv(nEl, 256), 1, 1);

        this.encPredVel(pass, rfm, s, s.r1Buf, slot0 + 1, B, tLen, tmodVel, tmodBlk);

        const uCorr = this.pushU([nEl, useCfg ? 1 : 0, 1, 0, dtBits, cfgBits, 0, 0]);
        pass.setPipeline(this.pipeCfgHeun);
        pass.setBindGroup(0, this.bgAux(s.velOutBuf, s.bufA, s.v0Buf, s.bufB, s.rBuf), [uCorr]);
        pass.dispatchWorkgroups(ceilDiv(nEl, 256), 1, 1);
      } else {
        const uEul = this.pushU([nEl, useCfg ? 1 : 0, 2, 0, dtBits, cfgBits, 0, 0]);
        pass.setPipeline(this.pipeCfgHeun);
        pass.setBindGroup(0, this.bgAux(s.velOutBuf, s.bufA, s.bufC, s.bufB, s.rBuf), [uEul]);
        pass.dispatchWorkgroups(ceilDiv(nEl, 256), 1, 1);
      }

      pass.end();
      this.flushUniforms(startSlot);
      this.device.queue.submit([enc.finish()]);
    }

    // 3. Merge final Mel (with 4-bin crossfade seam) + final SymVocosW decode + readback
    {
      const useTp = tpWeights !== undefined && tpWeights.length >= tLen * 2;
      if (useTp) {
        this.device.queue.writeBuffer(s.bufD, 0, tpWeights, 0, tLen * 2);
      }
      const startSlot = this.uniformSlot;
      const enc = this.device.createCommandEncoder({ label: "chcv8.finalVocos" });
      const pass = enc.beginComputePass({ label: "pass.finalVocos" });
      const dtSharpEff = dtSharpOverride ?? emoDtSharp(this.parsed.dtSharp, emoId, emoIntensity);
      const uMerge = this.pushU([tLen, nLo, f32Bits(dtSharpEff), useTp ? 1 : 0]);
      pass.setPipeline(this.pipeMergeMel);
      pass.setBindGroup(0, this.bgAux(s.rBuf, s.envMel, s.mS1Sh, s.bufE, s.bufD), [uMerge]);
      pass.dispatchWorkgroups(ceilDiv(tLen * N_MELS, 256), 1, 1);

      let vocosIn = s.bufE;
      if (applyDefog) {
        // Acoustic Mel valley de-fogging (anti-plastic Pareto point, matching cavity_v8.rs)
        const uDefog = this.pushU([tLen, 0, 0, 0]);
        pass.setPipeline(this.pipeDefogFmax);
        pass.setBindGroup(0, this.bgAux(s.bufE, s.bufE, s.bufE, s.bufA, s.bufD), [uDefog]);
        pass.dispatchWorkgroups(ceilDiv(tLen, 256), 1, 1);

        pass.setPipeline(this.pipeDefogMean);
        pass.setBindGroup(0, this.bgAux(s.bufE, s.bufA, s.bufE, s.bufB, s.bufD), [uDefog]);
        pass.dispatchWorkgroups(1, 1, 1);

        pass.setPipeline(this.pipeDefogApply);
        pass.setBindGroup(0, this.bgAux(s.bufE, s.bufB, s.bufE, s.bufC, s.bufD), [uDefog]);
        pass.dispatchWorkgroups(ceilDiv(tLen, 64), 1, 1);
        vocosIn = s.bufC;
      }

      this.encSymVocos(pass, s, vocosIn, tLen);
      pass.end();
      this.flushUniforms(startSlot);
      return this.readbackHead(enc, s, tLen);
    }
  }
}
