/**
 * 100% Serverless WebGPU Voice Clone Engine (`CHVC0001`).
 *
 * Runs BOTH:
 *   1. `enrollSpeaker(clips)` -> `BrowserSpeakerPack` (~21 KB, zero raw audio stored)
 *      via distilled `BrowserSpeakerEncoder` (~8.3M params)
 *   2. `applyWav48(wav48, pack)` -> cloned 48 kHz waveform
 *      via `VocosSTFTClone24k` (Gen 13 Crown, ~11.15M) + `StudioPolish24k` (~4.09M)
 *
 * Shares the same `GPUDevice` and core WGSL kernels (`WGSL_GEMM_F16*`, `WGSL_DWCONV1D_LN_ADALN`,
 * `WGSL_LN_ADALN_1D`, `WGSL_GRU_SEQ_FUSED`, `WGSL_IM2COL_1D`) as `Chcv8WebGpuEngine`.
 */

import {
  WGSL_DWCONV1D_LN_ADALN,
  WGSL_GEMM_F16W,
  WGSL_GEMM_F16_NATIVE,
  WGSL_GRU_SEQ_FUSED,
  WGSL_IM2COL_1D,
} from "./chcv8Shaders.ts";
import {
  MAX_REF_TOTAL,
  N_FFT24,
  SR16,
  SR24,
  SR48,
  activeRmsNormalize,
  applyDiffeoFormantWarp24k,
  applyHNAspiration24k,
  applyMonotonicFormantWarp24k,
  applyRefiner2DOut,
  buildEncFeat192,
  buildFeat159FromS24,
  buildPolisherFeat24k,
  buildRefiner2DFeat,
  capSub260Ratio,
  computeLtas64_16k,
  computeMinPhase24k,
  computeSmoothCepstralEnv24k,
  ecapa2Preprocess16k,
  estimateF0Autocorr24k,
  estimateMedianF0Hz,
  extractBrowserSpec64_50hz,
  istft24k,
  resample24To48,
  resample48To24,
  resampleAudio,
  smoothTime3,
  stft24k,
} from "./voiceCloneDsp.ts";
import { type ChvcTensorDesc, type ParsedChvcGpu, getP32Slice, parseChvcForWebGpu } from "./voiceCloneParser.ts";
import {
  WGSL_ECAPA_IM2COL_2D,
  WGSL_ECAPA_SE_MUL,
  WGSL_ECAPA_SE_POOL,
  WGSL_ECAPA_TAIL,
  WGSL_GEMM_Q8W,
  WGSL_VC_DWCONV1D_PLAIN,
  WGSL_VC_ELEM,
  WGSL_VC_GN_APPLY,
  WGSL_VC_GN_STATS,
  WGSL_VC_IM2COL_2D_RECT,
  WGSL_VC_LN_WIDE,
  WGSL_VC_MHA,
  WGSL_VC_REF2D_OPS,
} from "./voiceCloneShaders.ts";
import {
  GPU_BUFFER_USAGE,
  GPU_MAP_MODE,
  GPU_SHADER_STAGE,
  type GPUBindGroupLayoutLike,
  type GPUBufferLike,
  type GPUCommandEncoderLike,
  type GPUComputePipelineLike,
  type GPUDeviceLike,
  getNavigatorGpu,
} from "./webgpuTypes.ts";

export interface BrowserSpeakerPack {
  name: string;
  f0PriorHz: number;
  sex: "male" | "female";
  cSpk: Float32Array; // [192]
  rTot: Float32Array; // [40 * 256]
}

export interface EnrollPcmClip {
  samples: Float32Array;
  sampleRate: number;
}

const UNIFORM_STRIDE = 256;
const UNIFORM_U32S = UNIFORM_STRIDE / 4;
const UNIFORM_SLOTS = 4096;
const NO_TMOD = 0xffffffff;

const _f32Tmp = new Float32Array(1);
const _u32Tmp = new Uint32Array(_f32Tmp.buffer);
function f32Bits(v: number): number {
  _f32Tmp[0] = v;
  return _u32Tmp[0];
}
const EPS_1E5_BITS = f32Bits(1e-5);
const ONE_F32_BITS = f32Bits(1.0);

function ceilDiv(a: number, b: number): number {
  return Math.floor((a + b - 1) / b);
}

function dispatch1D(pass: { dispatchWorkgroups(x: number, y?: number, z?: number): void }, count: number): void {
  const groups = ceilDiv(count, 256);
  if (groups <= 65535) {
    pass.dispatchWorkgroups(groups, 1, 1);
  } else {
    const y = ceilDiv(groups, 65535);
    pass.dispatchWorkgroups(65535, y, 1);
  }
}

export class VoiceCloneWebGpuEngine {
  readonly device: GPUDeviceLike;
  readonly ownsDevice: boolean;
  readonly hasShaderF16: boolean;
  readonly parsed: ParsedChvcGpu;

  private readonly w16Buf: GPUBufferLike;
  private readonly q8Buf: GPUBufferLike | null;
  private readonly p32Buf: GPUBufferLike;
  private readonly uniformBuf: GPUBufferLike;
  private readonly uniformStage = new Uint32Array(UNIFORM_SLOTS * UNIFORM_U32S);
  private uniformSlot = 0;

  // Shared DSP filterbanks (CPU slices into parsed.p32)
  private readonly wAna64_16: Float32Array;
  private readonly wAna64_24: Float32Array;
  private readonly B128: Float32Array;
  private readonly B64: Float32Array;
  private readonly B24: Float32Array | null;
  private readonly B32: Float32Array | null;
  private readonly warpTaper5k: Float32Array | null;
  private readonly warpTaper7k5: Float32Array | null;
  private readonly aspHp: Float32Array | null;
  private readonly studioEq: Float32Array;
  private readonly encLatents: Float32Array | null;
  private readonly freqs24: Float32Array;

  // Bind group layouts & pipelines
  private readonly bglGemm: GPUBindGroupLayoutLike;
  private readonly bglP32IO: GPUBindGroupLayoutLike;
  private readonly bglElem: GPUBindGroupLayoutLike;
  private readonly bglMha: GPUBindGroupLayoutLike;
  private readonly bglIm2Col: GPUBindGroupLayoutLike;
  private readonly bglSeMul: GPUBindGroupLayoutLike;
  private readonly bglGnApply: GPUBindGroupLayoutLike;

  private readonly pipeGemm: GPUComputePipelineLike;
  private readonly pipeGemmQ8: GPUComputePipelineLike;
  private readonly pipeDwLn: GPUComputePipelineLike;
  private readonly pipeLn: GPUComputePipelineLike;
  private readonly pipeGru: GPUComputePipelineLike;
  private readonly pipeElem: GPUComputePipelineLike;
  private readonly pipeMha: GPUComputePipelineLike;
  private readonly pipeDwPlain: GPUComputePipelineLike;
  private readonly pipeIm2Col: GPUComputePipelineLike;
  private readonly pipeIm2Col2D: GPUComputePipelineLike;
  private readonly pipeIm2Col2DRect: GPUComputePipelineLike;
  private readonly pipeSePool: GPUComputePipelineLike;
  private readonly pipeSeMul: GPUComputePipelineLike;
  private readonly pipeEcTail: GPUComputePipelineLike;
  private readonly pipeGnStats: GPUComputePipelineLike;
  private readonly pipeGnApply: GPUComputePipelineLike;
  private readonly pipeRef2dOps: GPUComputePipelineLike;

  private constructor(
    device: GPUDeviceLike,
    ownsDevice: boolean,
    hasShaderF16: boolean,
    parsed: ParsedChvcGpu,
  ) {
    this.device = device;
    this.ownsDevice = ownsDevice;
    this.hasShaderF16 = hasShaderF16;
    this.parsed = parsed;

    this.wAna64_16 = getP32Slice(parsed, "dsp.W_ana64_16");
    this.wAna64_24 = getP32Slice(parsed, "dsp.W_ana64_24");
    this.B128 = getP32Slice(parsed, "dsp.B128");
    this.B64 = getP32Slice(parsed, "dsp.B64");
    this.B24 = parsed.tensors["dsp.B24"] ? getP32Slice(parsed, "dsp.B24") : null;
    this.B32 = parsed.tensors["dsp.B32"] ? getP32Slice(parsed, "dsp.B32") : null;
    this.warpTaper5k = parsed.tensors["dsp.warp_taper_5k"] ? getP32Slice(parsed, "dsp.warp_taper_5k") : null;
    this.warpTaper7k5 = parsed.tensors["dsp.warp_taper_7k5"] ? getP32Slice(parsed, "dsp.warp_taper_7k5") : null;
    this.aspHp = parsed.tensors["dsp.asp_hp"] ? getP32Slice(parsed, "dsp.asp_hp") : null;
    this.studioEq = getP32Slice(parsed, "clone.studio_eq");
    this.encLatents = parsed.tensors["enc.latents"] ? getP32Slice(parsed, "enc.latents") : null;

    this.freqs24 = new Float32Array(513);
    for (let k = 0; k < 513; k++) this.freqs24[k] = (k * SR24) / N_FFT24;

    this.w16Buf = device.createBuffer({
      label: "vc.w16",
      size: Math.max(4, parsed.w16.byteLength),
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    if (parsed.w16.byteLength > 0) device.queue.writeBuffer(this.w16Buf, 0, parsed.w16);

    if (parsed.q8.byteLength > 0) {
      this.q8Buf = device.createBuffer({
        label: "vc.q8",
        size: parsed.q8.byteLength,
        usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
      });
      device.queue.writeBuffer(this.q8Buf, 0, parsed.q8);
    } else {
      this.q8Buf = null;
    }

    this.p32Buf = device.createBuffer({
      label: "vc.p32",
      size: Math.max(4, parsed.p32.byteLength),
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    if (parsed.p32.byteLength > 0) device.queue.writeBuffer(this.p32Buf, 0, parsed.p32);

    this.uniformBuf = device.createBuffer({
      label: "vc.uniformPool",
      size: UNIFORM_SLOTS * UNIFORM_STRIDE,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });

    const uEntry = { binding: 0, visibility: GPU_SHADER_STAGE.COMPUTE, buffer: { type: "uniform" as const, hasDynamicOffset: true } };
    const ro = (binding: number) => ({ binding, visibility: GPU_SHADER_STAGE.COMPUTE, buffer: { type: "read-only-storage" as const } });
    const rw = (binding: number) => ({ binding, visibility: GPU_SHADER_STAGE.COMPUTE, buffer: { type: "storage" as const } });

    this.bglGemm = device.createBindGroupLayout({ entries: [uEntry, ro(1), ro(2), ro(3), rw(4)] });
    this.bglP32IO = device.createBindGroupLayout({ entries: [uEntry, ro(1), ro(2), rw(3)] });
    this.bglElem = device.createBindGroupLayout({ entries: [uEntry, ro(1), ro(2), rw(3)] });
    this.bglMha = device.createBindGroupLayout({ entries: [uEntry, ro(1), ro(2), rw(3)] });
    this.bglIm2Col = device.createBindGroupLayout({ entries: [uEntry, ro(1), rw(2)] });
    this.bglSeMul = device.createBindGroupLayout({ entries: [uEntry, ro(1), ro(2), ro(3), rw(4)] });
    this.bglGnApply = device.createBindGroupLayout({ entries: [uEntry, ro(1), ro(2), ro(3), ro(4), rw(5)] });

    const mkPipe = (code: string, bgl: GPUBindGroupLayoutLike) =>
      device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
      });

    this.pipeGemm = mkPipe(hasShaderF16 ? WGSL_GEMM_F16_NATIVE : WGSL_GEMM_F16W, this.bglGemm);
    this.pipeGemmQ8 = mkPipe(WGSL_GEMM_Q8W, this.bglGemm);
    this.pipeDwLn = mkPipe(WGSL_DWCONV1D_LN_ADALN, this.bglP32IO);
    this.pipeLn = mkPipe(WGSL_VC_LN_WIDE, this.bglP32IO);
    this.pipeGru = mkPipe(WGSL_GRU_SEQ_FUSED, this.bglGemm);
    this.pipeElem = mkPipe(WGSL_VC_ELEM, this.bglElem);
    this.pipeMha = mkPipe(WGSL_VC_MHA, this.bglMha);
    this.pipeDwPlain = mkPipe(WGSL_VC_DWCONV1D_PLAIN, this.bglP32IO);
    this.pipeIm2Col = mkPipe(WGSL_IM2COL_1D, this.bglIm2Col);
    this.pipeIm2Col2D = mkPipe(WGSL_ECAPA_IM2COL_2D, this.bglIm2Col);
    this.pipeIm2Col2DRect = mkPipe(WGSL_VC_IM2COL_2D_RECT, this.bglIm2Col);
    this.pipeSePool = mkPipe(WGSL_ECAPA_SE_POOL, this.bglIm2Col);
    this.pipeSeMul = mkPipe(WGSL_ECAPA_SE_MUL, this.bglSeMul);
    this.pipeEcTail = mkPipe(WGSL_ECAPA_TAIL, this.bglElem);
    this.pipeGnStats = mkPipe(WGSL_VC_GN_STATS, this.bglIm2Col);
    this.pipeGnApply = mkPipe(WGSL_VC_GN_APPLY, this.bglGnApply);
    this.pipeRef2dOps = mkPipe(WGSL_VC_REF2D_OPS, this.bglElem);
  }

  static async create(
    chvcBytes: Uint8Array,
    sharedDevice?: { device: GPUDeviceLike; hasShaderF16: boolean },
  ): Promise<VoiceCloneWebGpuEngine | null> {
    const parsed = parseChvcForWebGpu(chvcBytes);
    if (sharedDevice) {
      return new VoiceCloneWebGpuEngine(sharedDevice.device, false, sharedDevice.hasShaderF16, parsed);
    }
    const gpu = getNavigatorGpu();
    if (!gpu) return null;
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return null;
    const hasF16 = adapter.features ? adapter.features.has("shader-f16") : false;
    const device = await adapter.requestDevice({
      requiredFeatures: hasF16 ? ["shader-f16"] : [],
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(256 * 1024 * 1024, adapter.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024),
        maxBufferSize: Math.min(256 * 1024 * 1024, adapter.limits?.maxBufferSize ?? 256 * 1024 * 1024),
      },
    });
    return new VoiceCloneWebGpuEngine(device, true, hasF16, parsed);
  }

  destroy(): void {
    this.w16Buf.destroy();
    if (this.q8Buf) this.q8Buf.destroy();
    this.p32Buf.destroy();
    this.uniformBuf.destroy();
    if (this.ownsDevice) this.device.destroy();
  }

  // ── Low-level GPU helpers ───────────────────────────────────────────────────
  private t(name: string): ChvcTensorDesc {
    const d = this.parsed.tensors[name];
    if (!d) throw new Error(`CHVC tensor not found: ${name}`);
    return d;
  }

  private allocBuf(floats: number, label: string, usage?: number): GPUBufferLike {
    return this.device.createBuffer({
      label,
      size: Math.max(4, floats * 4),
      usage: usage ?? (GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC | GPU_BUFFER_USAGE.COPY_DST),
    });
  }

  private allocU(
    a0: number, a1: number, a2: number, a3: number,
    b0: number, b1: number, b2: number, b3: number,
    c0 = 0, c1 = 0, c2 = 0, c3 = 0,
    d0 = 0, d1 = 0, d2 = 0, d3 = 0,
  ): number {
    const slot = this.uniformSlot++;
    if (slot >= UNIFORM_SLOTS) throw new Error("VoiceClone uniform pool exhausted");
    const base = slot * UNIFORM_U32S;
    const s = this.uniformStage;
    s[base] = a0 >>> 0; s[base + 1] = a1 >>> 0; s[base + 2] = a2 >>> 0; s[base + 3] = a3 >>> 0;
    s[base + 4] = b0 >>> 0; s[base + 5] = b1 >>> 0; s[base + 6] = b2 >>> 0; s[base + 7] = b3 >>> 0;
    s[base + 8] = c0 >>> 0; s[base + 9] = c1 >>> 0; s[base + 10] = c2 >>> 0; s[base + 11] = c3 >>> 0;
    s[base + 12] = d0 >>> 0; s[base + 13] = d1 >>> 0; s[base + 14] = d2 >>> 0; s[base + 15] = d3 >>> 0;
    return slot * UNIFORM_STRIDE;
  }

  private flushUniforms(): void {
    if (this.uniformSlot > 0) {
      this.device.queue.writeBuffer(this.uniformBuf, 0, this.uniformStage, 0, this.uniformSlot * UNIFORM_U32S);
    }
  }

  private async readBuf(src: GPUBufferLike, floats: number): Promise<Float32Array> {
    const byteLen = floats * 4;
    const rb = this.device.createBuffer({
      size: Math.max(4, byteLen),
      usage: GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.MAP_READ,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, rb, 0, byteLen);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPU_MAP_MODE.READ, 0, byteLen);
    const out = new Float32Array(rb.getMappedRange(0, byteLen)).slice();
    rb.unmap();
    rb.destroy();
    return out;
  }

  private bgGemm(x: GPUBufferLike, out: GPUBufferLike) {
    return this.device.createBindGroup({
      layout: this.bglGemm,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE } },
        { binding: 1, resource: { buffer: this.w16Buf } },
        { binding: 2, resource: { buffer: this.p32Buf } },
        { binding: 3, resource: { buffer: x } },
        { binding: 4, resource: { buffer: out } },
      ],
    });
  }

  private bgGemmQ8(x: GPUBufferLike, out: GPUBufferLike) {
    return this.device.createBindGroup({
      layout: this.bglGemm,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE } },
        { binding: 1, resource: { buffer: this.q8Buf! } },
        { binding: 2, resource: { buffer: this.p32Buf } },
        { binding: 3, resource: { buffer: x } },
        { binding: 4, resource: { buffer: out } },
      ],
    });
  }

  private bgSeMul(x: GPUBufferLike, se: GPUBufferLike, skip: GPUBufferLike, out: GPUBufferLike) {
    return this.device.createBindGroup({
      layout: this.bglSeMul,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE } },
        { binding: 1, resource: { buffer: x } },
        { binding: 2, resource: { buffer: se } },
        { binding: 3, resource: { buffer: skip } },
        { binding: 4, resource: { buffer: out } },
      ],
    });
  }

  private runLinearQ8(
    enc: GPUCommandEncoderLike,
    prefix: string,
    M: number,
    x: GPUBufferLike,
    out: GPUBufferLike,
    mode: 0 | 1 | 2 = 0, // 0=plain, 1=relu+bn, 2=relu
    xOff = 0,
    outOff = 0,
  ): void {
    const w = this.t(`${prefix}.w`);
    const s = this.t(`${prefix}.w.s`);
    const b = this.t(`${prefix}.b`);
    const bsOff = mode === 1 ? this.t(`${prefix}.bs`).off : 0;
    const bshOff = mode === 1 ? this.t(`${prefix}.bsh`).off : 0;
    const N = w.shape[0];
    const K = w.shape[1];
    const K4 = w.k4 ?? ((K + 3) >> 2);
    const uOff = this.allocU(M, N, K, K4, xOff, w.off, s.off, b.off, outOff, mode, bsOff, bshOff);
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeGemmQ8);
    pass.setBindGroup(0, this.bgGemmQ8(x, out), [uOff]);
    pass.dispatchWorkgroups(ceilDiv(N, 64), ceilDiv(M, 64), 1);
    pass.end();
  }

  private runConv2dQ8(
    enc: GPUCommandEncoderLike,
    prefix: string,
    Fin: number,
    T: number,
    Cin: number,
    Cout: number,
    sF: number,
    k: 1 | 3,
    mode: 0 | 1,
    x: GPUBufferLike,
    col: GPUBufferLike,
    out: GPUBufferLike,
  ): void {
    const Fout = sF === 2 ? Math.floor((Fin + (k === 3 ? 2 : 0) - k) / 2) + 1 : Fin;
    const pad = k === 3 ? 1 : 0;
    const stripMax = k === 3 ? 16 : Fout;
    for (let f0 = 0; f0 < Fout; f0 += stripMax) {
      const fStrip = Math.min(stripMax, Fout - f0);
      const colTotal = fStrip * T * k * k * Cin;
      const uI = this.allocU(Fin, T, Cin, f0, fStrip, sF, k, pad, 0, 0, 0, 0);
      const pI = enc.beginComputePass();
      pI.setPipeline(this.pipeIm2Col2D);
      pI.setBindGroup(0, this.bgIm2Col(x, col), [uI]);
      dispatch1D(pI, colTotal);
      pI.end();

      this.runLinearQ8(enc, prefix, fStrip * T, col, out, mode, 0, f0 * T * Cout);
    }
  }

  private runSeBlockQ8(
    enc: GPUCommandEncoderLike,
    prefix: string,
    M: number,
    C: number,
    x: GPUBufferLike,
    skip: GPUBufferLike,
    addSkip: boolean,
    out: GPUBufferLike,
    bPool: GPUBufferLike,
    bFc0: GPUBufferLike,
    bFc3: GPUBufferLike,
  ): void {
    const uP = this.allocU(M, C, 0, 0, 0, 0, 0, 0);
    const pP = enc.beginComputePass();
    pP.setPipeline(this.pipeSePool);
    pP.setBindGroup(0, this.bgIm2Col(x, bPool), [uP]);
    pP.dispatchWorkgroups(C, 1, 1);
    pP.end();

    this.runLinearQ8(enc, `${prefix}.fc0`, 1, bPool, bFc0, 1);
    this.runLinearQ8(enc, `${prefix}.fc3`, 1, bFc0, bFc3, 0);

    const uM = this.allocU(M * C, C, addSkip ? 1 : 0, 0, 0, 0, 0, 0);
    const pM = enc.beginComputePass();
    pM.setPipeline(this.pipeSeMul);
    pM.setBindGroup(0, this.bgSeMul(x, bFc3, skip, out), [uM]);
    dispatch1D(pM, M * C);
    pM.end();
  }

  /** Run pretrained ECAPA2 (INT8) on one 16 kHz active-RMS-normalized clip -> L2-normalized 192D embedding. */
  private async runEcapa2Clip(x16: Float32Array): Promise<Float32Array> {
    const win400 = getP32Slice(this.parsed, "dsp.ecapa2_win400");
    // Cap to 3.5s (56000 samples -> T <= 351) so scratch VRAM stays <= ~200 MB on all browsers
    const { spec, tLen: T } = ecapa2Preprocess16k(x16, win400, 16000 * 3.5);
    const blocks = this.parsed.arch.ecapa2Blocks!;

    // Scratch buffers sized for max activation [256*T*164] and max strip im2col [16*T*9*192]
    const maxAct = 256 * T * 164;
    const maxCol = Math.max(16 * T * 9 * 192, T * 4608);
    const bCur = this.allocBuf(maxAct, "vc.ec2.cur");
    const bA = this.allocBuf(maxAct, "vc.ec2.a");
    const bB = this.allocBuf(maxAct, "vc.ec2.b");
    const bCol = this.allocBuf(maxCol, "vc.ec2.col");
    const bPool = this.allocBuf(1024, "vc.ec2.sepool");
    const bFc0 = this.allocBuf(128, "vc.ec2.sefc0");
    const bFc3 = this.allocBuf(1024, "vc.ec2.sefc3");
    const bResTmp = this.allocBuf(T * 128, "vc.ec2.r2tmp");
    const bResPrev = this.allocBuf(T * 128, "vc.ec2.r2prev");

    this.device.queue.writeBuffer(bCur, 0, spec);

    this.uniformSlot = 0;
    const enc = this.device.createCommandEncoder({ label: "vc.ecapa2" });

    let Fcur = 256;
    for (const blk of blocks) {
      const Fout = blk.sF === 2 ? Fcur >>> 1 : Fcur;
      this.runConv2dQ8(enc, `ec2.${blk.name}.c0`, Fcur, T, blk.cin, blk.cout, blk.sF, 3, 1, bCur, bCol, bA);
      this.runConv2dQ8(enc, `ec2.${blk.name}.c1`, Fout, T, blk.cout, blk.cout, 1, 3, 1, bA, bCol, bB);
      this.runConv2dQ8(enc, `ec2.${blk.name}.c2`, Fout, T, blk.cout, blk.cout, 1, 3, 1, bB, bCol, bA);

      if (blk.ds) {
        this.runConv2dQ8(enc, `ec2.${blk.ds}`, Fcur, T, blk.cin, blk.cout, blk.sF, 1, 0, bCur, bCol, bB);
        this.runSeBlockQ8(enc, `ec2.${blk.name}.se`, Fout * T, blk.cout, bA, bB, true, bCur, bPool, bFc0, bFc3);
      } else {
        this.runSeBlockQ8(enc, `ec2.${blk.name}.se`, Fout * T, blk.cout, bA, bCur, blk.res, bB, bPool, bFc0, bFc3);
        enc.copyBufferToBuffer(bB, 0, bCur, 0, Fout * T * blk.cout * 4);
      }
      Fcur = Fout;
    }

    // Reshape [16, T, 192] -> [T, 3072] (channel-major c*16 + f) into bA
    {
      const uR = this.allocU(0, T, 16, 192, 0, 0, 0, 0);
      const pR = enc.beginComputePass();
      pR.setPipeline(this.pipeEcTail);
      pR.setBindGroup(0, this.bgElem(bCur, bCur, bA), [uR]);
      dispatch1D(pR, T * 3072);
      pR.end();
    }

    // tdnn_1: [T, 3072] -> [T, 1024] + ReLU + BN (stored in bCur)
    this.runLinearQ8(enc, "ec2.tdnn1", T, bA, bCur, 1);

    // tdnn_2.0: [T, 1024] -> [T, 1024] + ReLU + BN (stored in bA)
    this.runLinearQ8(enc, "ec2.tdnn2.c0", T, bCur, bA, 1);

    // tdnn_2.3 Res2NetConv1d -> assembled in bB [T, 1024]
    {
      // Chunk 0 pass-through
      const uC0 = this.allocU(2, T, 128, 0, 0, 0, 0, 1);
      const pC0 = enc.beginComputePass();
      pC0.setPipeline(this.pipeEcTail);
      pC0.setBindGroup(0, this.bgElem(bA, bA, bB), [uC0]);
      dispatch1D(pC0, T * 128);
      pC0.end();

      for (let gi = 0; gi < 7; gi++) {
        const chunkOff = (gi + 1) * 128;
        const uI = this.allocU(1, T, 128, chunkOff, 0, 0, 0, gi > 0 ? 1 : 0);
        const pI = enc.beginComputePass();
        pI.setPipeline(this.pipeEcTail);
        pI.setBindGroup(0, this.bgElem(bA, bResPrev, bCol), [uI]);
        dispatch1D(pI, T * 384);
        pI.end();

        this.runLinearQ8(enc, `ec2.tdnn2.r${gi}`, T, bCol, bResTmp, 1);
        enc.copyBufferToBuffer(bResTmp, 0, bResPrev, 0, T * 128 * 4);

        const uS = this.allocU(2, T, 128, chunkOff, 0, 0, 0, 0);
        const pS = enc.beginComputePass();
        pS.setPipeline(this.pipeEcTail);
        pS.setBindGroup(0, this.bgElem(bResTmp, bResTmp, bB), [uS]);
        dispatch1D(pS, T * 128);
        pS.end();
      }
    }

    // tdnn_2.4: [T, 1024] -> [T, 1024] + ReLU + BN -> SE + residual(bCur) -> bA
    this.runLinearQ8(enc, "ec2.tdnn2.c4", T, bB, bA, 1);
    this.runSeBlockQ8(enc, "ec2.tdnn2.se", T, 1024, bA, bCur, true, bB, bPool, bFc0, bFc3);

    // dense_1: [T, 1024] -> [T, 1536] + ReLU -> bA
    this.runLinearQ8(enc, "ec2.dense1", T, bB, bA, 2);

    this.flushUniforms();
    this.device.queue.submit([enc.finish()]);
    const x27 = await this.readBuf(bA, T * 1536);

    // AttentiveStatPooling input [T, 4608] = [x27[t], mean, std]
    const mean = new Float32Array(1536);
    for (let t = 0; t < T; t++) {
      const off = t * 1536;
      for (let c = 0; c < 1536; c++) mean[c] += x27[off + c];
    }
    for (let c = 0; c < 1536; c++) mean[c] /= T;
    const std = new Float32Array(1536);
    const denom = T > 1 ? T - 1 : 1;
    for (let t = 0; t < T; t++) {
      const off = t * 1536;
      for (let c = 0; c < 1536; c++) {
        const d = x27[off + c] - mean[c];
        std[c] += d * d;
      }
    }
    for (let c = 0; c < 1536; c++) std[c] = Math.sqrt(std[c] / denom + 1e-5);

    const attIn = new Float32Array(T * 4608);
    for (let t = 0; t < T; t++) {
      const o = t * 4608;
      attIn.set(x27.subarray(t * 1536, (t + 1) * 1536), o);
      attIn.set(mean, o + 1536);
      attIn.set(std, o + 3072);
    }
    this.device.queue.writeBuffer(bCol, 0, attIn);

    this.uniformSlot = 0;
    const encP = this.device.createCommandEncoder({ label: "vc.ec2Pool" });
    this.runLinearQ8(encP, "ec2.pool.a0", T, bCol, bA, 1);
    this.runLinearQ8(encP, "ec2.pool.a3", T, bA, bB, 0);
    this.flushUniforms();
    this.device.queue.submit([encP.finish()]);
    const logits = await this.readBuf(bB, T * 1536);

    // Per-channel softmax over T -> weighted mu[1536] & sigma[1536] -> BN -> dense2
    const poolBs = getP32Slice(this.parsed, "ec2.pool.bs");
    const poolBsh = getP32Slice(this.parsed, "ec2.pool.bsh");
    const pool3072 = new Float32Array(3072);
    for (let c = 0; c < 1536; c++) {
      let maxL = -1e30;
      for (let t = 0; t < T; t++) {
        const v = logits[t * 1536 + c];
        if (v > maxL) maxL = v;
      }
      let wSum = 0;
      let mu = 0;
      let m2 = 0;
      for (let t = 0; t < T; t++) {
        const e = Math.exp(logits[t * 1536 + c] - maxL);
        wSum += e;
        const xv = x27[t * 1536 + c];
        mu += e * xv;
        m2 += e * xv * xv;
      }
      const invW = 1.0 / Math.max(wSum, 1e-12);
      mu *= invW;
      m2 *= invW;
      const sig = Math.sqrt(Math.abs(m2 - mu * mu) + 1e-5);
      pool3072[c] = mu * poolBs[c] + poolBsh[c];
      pool3072[1536 + c] = sig * poolBs[1536 + c] + poolBsh[1536 + c];
    }

    this.device.queue.writeBuffer(bA, 0, pool3072);
    this.uniformSlot = 0;
    const encD2 = this.device.createCommandEncoder({ label: "vc.ec2Dense2" });
    this.runLinearQ8(encD2, "ec2.dense2", 1, bA, bB, 0);
    this.flushUniforms();
    this.device.queue.submit([encD2.finish()]);
    const rawEc = await this.readBuf(bB, 192);

    for (const buf of [bCur, bA, bB, bCol, bPool, bFc0, bFc3, bResTmp, bResPrev]) buf.destroy();
    return l2Norm(rawEc);
  }

  private bgP32IO(x: GPUBufferLike, out: GPUBufferLike) {
    return this.device.createBindGroup({
      layout: this.bglP32IO,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE } },
        { binding: 1, resource: { buffer: this.p32Buf } },
        { binding: 2, resource: { buffer: x } },
        { binding: 3, resource: { buffer: out } },
      ],
    });
  }

  private bgElem(a: GPUBufferLike, b: GPUBufferLike, out: GPUBufferLike) {
    return this.device.createBindGroup({
      layout: this.bglElem,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE } },
        { binding: 1, resource: { buffer: a } },
        { binding: 2, resource: { buffer: b } },
        { binding: 3, resource: { buffer: out } },
      ],
    });
  }

  private bgMha(q: GPUBufferLike, kv: GPUBufferLike, out: GPUBufferLike) {
    return this.device.createBindGroup({
      layout: this.bglMha,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE } },
        { binding: 1, resource: { buffer: q } },
        { binding: 2, resource: { buffer: kv } },
        { binding: 3, resource: { buffer: out } },
      ],
    });
  }

  private bgIm2Col(x: GPUBufferLike, out: GPUBufferLike) {
    return this.device.createBindGroup({
      layout: this.bglIm2Col,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE } },
        { binding: 1, resource: { buffer: x } },
        { binding: 2, resource: { buffer: out } },
      ],
    });
  }

  private runLinear(
    enc: GPUCommandEncoderLike,
    prefix: string,
    M: number,
    x: GPUBufferLike,
    out: GPUBufferLike,
    xOff = 0,
    outOff = 0,
  ): void {
    const w = this.t(`${prefix}.w`);
    if (w.buf === "q8") {
      this.runLinearQ8(enc, prefix, M, x, out, 0, xOff, outOff);
      return;
    }
    const b = this.t(`${prefix}.b`);
    const N = w.shape[0];
    const K = w.shape[1];
    const K2 = w.k2 ?? ((K + 1) >> 1);
    const uOff = this.allocU(M, N, K, K2, xOff, w.off, b.off, outOff, 0, 0, 0, 0);
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeGemm);
    pass.setBindGroup(0, this.bgGemm(x, out), [uOff]);
    pass.dispatchWorkgroups(ceilDiv(N, 64), ceilDiv(M, 64), 1);
    pass.end();
  }

  private bgGnApply(x: GPUBufferLike, stats: GPUBufferLike, film: GPUBufferLike, out: GPUBufferLike) {
    return this.device.createBindGroup({
      layout: this.bglGnApply,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf, offset: 0, size: UNIFORM_STRIDE } },
        { binding: 1, resource: { buffer: this.p32Buf } },
        { binding: 2, resource: { buffer: x } },
        { binding: 3, resource: { buffer: stats } },
        { binding: 4, resource: { buffer: film } },
        { binding: 5, resource: { buffer: out } },
      ],
    });
  }

  private runGroupNorm2D(
    enc: GPUCommandEncoderLike,
    prefix: string,
    F: number,
    T: number,
    C: number,
    x: GPUBufferLike,
    stats: GPUBufferLike,
    film: GPUBufferLike,
    hasFilm: boolean,
    actSilu: boolean,
    out: GPUBufferLike,
  ): void {
    const G = Math.min(8, C);
    const FT = F * T;
    const uS = this.allocU(FT, C, G, 0, 0, 0, 0, 0);
    const pS = enc.beginComputePass();
    pS.setPipeline(this.pipeGnStats);
    pS.setBindGroup(0, this.bgIm2Col(x, stats), [uS]);
    pS.dispatchWorkgroups(G, 1, 1);
    pS.end();

    const w = this.t(`${prefix}.w`);
    const b = this.t(`${prefix}.b`);
    const uA = this.allocU(FT, C, G, w.off, b.off, hasFilm ? 1 : 0, actSilu ? 1 : 0, 0, 0, 0, 0, 0);
    const pA = enc.beginComputePass();
    pA.setPipeline(this.pipeGnApply);
    pA.setBindGroup(0, this.bgGnApply(x, stats, film, out), [uA]);
    dispatch1D(pA, FT * C);
    pA.end();
  }

  private runConv2dRectQ8(
    enc: GPUCommandEncoderLike,
    prefix: string,
    Fin: number,
    T: number,
    Cin: number,
    Cout: number,
    sF: number,
    kF: number,
    kT: number,
    pF: number,
    pT: number,
    x: GPUBufferLike,
    col: GPUBufferLike,
    out: GPUBufferLike,
  ): void {
    const Fout = Math.floor((Fin + 2 * pF - kF) / sF) + 1;
    const colPerF = T * kF * kT * Cin;
    const stripMax = Math.max(1, Math.min(16, Math.floor((6 * 1024 * 1024) / Math.max(1, colPerF))));
    for (let f0 = 0; f0 < Fout; f0 += stripMax) {
      const fStrip = Math.min(stripMax, Fout - f0);
      const uI = this.allocU(Fin, T, Cin, f0, fStrip, sF, kF, kT, pF, pT, 0, 0);
      const pI = enc.beginComputePass();
      pI.setPipeline(this.pipeIm2Col2DRect);
      pI.setBindGroup(0, this.bgIm2Col(x, col), [uI]);
      dispatch1D(pI, fStrip * colPerF);
      pI.end();

      this.runLinearQ8(enc, prefix, fStrip * T, col, out, 0, 0, f0 * T * Cout);
    }
  }

  private runRes2dBlock(
    enc: GPUCommandEncoderLike,
    prefix: string,
    F: number,
    T: number,
    C: number,
    x: GPUBufferLike,
    cSpk: GPUBufferLike,
    bH1: GPUBufferLike,
    bH2: GPUBufferLike,
    bCol: GPUBufferLike,
    bStats: GPUBufferLike,
    bFilm: GPUBufferLike,
  ): void {
    this.runGroupNorm2D(enc, `${prefix}.gn1`, F, T, C, x, bStats, bFilm, false, true, bH1);
    this.runConv2dRectQ8(enc, `${prefix}.c1`, F, T, C, C, 1, 3, 3, 1, 1, bH1, bCol, bH2);
    this.runLinear(enc, `${prefix}.film`, 1, cSpk, bFilm);
    this.runGroupNorm2D(enc, `${prefix}.gn2`, F, T, C, bH2, bStats, bFilm, true, true, bH1);
    this.runConv2dRectQ8(enc, `${prefix}.c2`, F, T, C, C, 1, 3, 3, 1, 1, bH1, bCol, bH2);
    this.runElem(enc, 2, F * T * C, 0, 0, x, bH2, bH1, 0, 0, 0, ONE_F32_BITS);
    enc.copyBufferToBuffer(bH1, 0, x, 0, F * T * C * 4);
  }

  private runRef2dOp(
    enc: GPUCommandEncoderLike,
    mode: 0 | 1 | 2,
    Fin: number,
    Fout: number,
    T: number,
    Ca: number,
    Cb: number,
    a: GPUBufferLike,
    b: GPUBufferLike,
    out: GPUBufferLike,
  ): void {
    const uO = this.allocU(mode, Fin, Fout, T, Ca, Cb, 0, 0);
    const pO = enc.beginComputePass();
    pO.setPipeline(this.pipeRef2dOps);
    pO.setBindGroup(0, this.bgElem(a, b, out), [uO]);
    const total = mode === 0 ? Fout * T * (Ca + Cb) : mode === 1 ? T * Ca : Fin * T * Ca;
    dispatch1D(pO, total);
    pO.end();
  }

  private runLn(
    enc: GPUCommandEncoderLike,
    prefix: string,
    T: number,
    D: number,
    x: GPUBufferLike,
    out: GPUBufferLike,
    xOff = 0,
    outOff = 0,
  ): void {
    const w = this.t(`${prefix}.w`);
    const b = this.t(`${prefix}.b`);
    const uOff = this.allocU(1, T, D, w.off, b.off, EPS_1E5_BITS, xOff, outOff);
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeLn);
    pass.setBindGroup(0, this.bgP32IO(x, out), [uOff]);
    pass.dispatchWorkgroups(T, 1, 1);
    pass.end();
  }

  private runDwLn(
    enc: GPUCommandEncoderLike,
    dwPrefix: string,
    lnPrefix: string,
    T: number,
    D: number,
    k: number,
    dil: number,
    x: GPUBufferLike,
    out: GPUBufferLike,
  ): void {
    const dwW = this.t(`${dwPrefix}.w`);
    const dwB = this.t(`${dwPrefix}.b`);
    const lnW = this.t(`${lnPrefix}.w`);
    const lnB = this.t(`${lnPrefix}.b`);
    const padL = ((k - 1) >>> 1) * dil;
    const uOff = this.allocU(1, T, D, k, dil, padL, dwW.off, dwB.off, lnW.off, lnB.off, NO_TMOD, 0, 0, 0, 0, 0);
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeDwLn);
    pass.setBindGroup(0, this.bgP32IO(x, out), [uOff]);
    pass.dispatchWorkgroups(T, 1, 1);
    pass.end();
  }

  private runElem(
    enc: GPUCommandEncoderLike,
    mode: number,
    count: number,
    strideA: number,
    strideB: number,
    a: GPUBufferLike,
    b: GPUBufferLike,
    out: GPUBufferLike,
    offA = 0,
    offB = 0,
    offOut = 0,
    extraBits = 0,
  ): void {
    const uOff = this.allocU(mode, count, strideA, strideB, offA, offB, offOut, extraBits);
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeElem);
    pass.setBindGroup(0, this.bgElem(a, b, out), [uOff]);
    dispatch1D(pass, count);
    pass.end();
  }

  private runConvNeXt1D(
    enc: GPUCommandEncoderLike,
    prefix: string,
    T: number,
    D: number,
    dil: number,
    x: GPUBufferLike,
    tmpH: GPUBufferLike,
    tmpPw1: GPUBufferLike,
    tmpGlu: GPUBufferLike,
    tmpPw2: GPUBufferLike,
    filmBuf?: GPUBufferLike,
    cSpkBuf?: GPUBufferLike,
  ): void {
    const H = D * 2;
    this.runDwLn(enc, `${prefix}.dw`, `${prefix}.ln`, T, D, 7, dil, x, tmpH);
    let hIn = tmpH;
    if (filmBuf && cSpkBuf) {
      this.runLinear(enc, `${prefix}.film`, 1, cSpkBuf, filmBuf);
      // Apply FiLM into tmpGlu (reuse buffer temporarily; tmpGlu >= T*H >= T*D)
      this.runElem(enc, 5, T * D, D, 0, tmpH, filmBuf, tmpGlu);
      hIn = tmpGlu;
    }
    this.runLinear(enc, `${prefix}.pw1`, T, hIn, tmpPw1);
    this.runElem(enc, 0, T * H, H, 0, tmpPw1, tmpPw1, tmpGlu);
    this.runLinear(enc, `${prefix}.pw2`, T, tmpGlu, tmpPw2);
    this.runElem(enc, 2, T * D, 0, 0, x, tmpPw2, tmpH, 0, 0, 0, ONE_F32_BITS);
    enc.copyBufferToBuffer(tmpH, 0, x, 0, T * D * 4);
  }

  private runMhaBlock(
    enc: GPUCommandEncoderLike,
    prefix: string,
    Lq: number,
    Lkv: number,
    qDim: number,
    kvDim: number,
    dModel: number,
    hasFfn: boolean,
    qIn: GPUBufferLike,
    kvIn: GPUBufferLike,
    outBuf: GPUBufferLike,
    tmpQn: GPUBufferLike,
    tmpKvn: GPUBufferLike,
    tmpQ: GPUBufferLike,
    tmpKv: GPUBufferLike, // holds K[0..Lkv*dModel] and V[Lkv*dModel..2*Lkv*dModel]
    tmpCtx: GPUBufferLike,
    tmpProj: GPUBufferLike,
  ): void {
    this.runLn(enc, `${prefix}.q_ln`, Lq, qDim, qIn, tmpQn);
    this.runLn(enc, `${prefix}.kv_ln`, Lkv, kvDim, kvIn, tmpKvn);
    this.runLinear(enc, `${prefix}.q_proj`, Lq, tmpQn, tmpQ);
    this.runLinear(enc, `${prefix}.k_proj`, Lkv, tmpKvn, tmpKv, 0, 0);
    this.runLinear(enc, `${prefix}.v_proj`, Lkv, tmpKvn, tmpKv, 0, Lkv * dModel);

    const nHeads = 8;
    const headDim = dModel / nHeads;
    const uOff = this.allocU(Lq, Lkv, nHeads, headDim, 0, 0, Lkv * dModel, 0);
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeMha);
    pass.setBindGroup(0, this.bgMha(tmpQ, tmpKv, tmpCtx), [uOff]);
    pass.dispatchWorkgroups(Lq, nHeads, 1);
    pass.end();

    this.runLinear(enc, `${prefix}.out_proj`, Lq, tmpCtx, tmpProj);
    const outDim = this.t(`${prefix}.out_proj.w`).shape[0];
    if (!hasFfn) {
      // CausalCrossAttnResidual: caller adds residual (or outBuf receives delta)
      enc.copyBufferToBuffer(tmpProj, 0, outBuf, 0, Lq * outDim * 4);
      return;
    }
    // MultiHeadAttentionBlock: x = q_in + out_proj(ctx); out = x + ffn2(silu(ffn1(ffn_ln(x))))
    this.runElem(enc, 2, Lq * qDim, 0, 0, qIn, tmpProj, outBuf, 0, 0, 0, ONE_F32_BITS);
    this.runLn(enc, `${prefix}.ffn_ln`, Lq, qDim, outBuf, tmpQn);
    this.runLinear(enc, `${prefix}.ffn1`, Lq, tmpQn, tmpKv); // reuse tmpKv for ffn1 hidden [Lq, 2*qDim]
    this.runElem(enc, 1, Lq * qDim * 2, 0, 0, tmpKv, tmpKv, tmpCtx);
    this.runLinear(enc, `${prefix}.ffn2`, Lq, tmpCtx, tmpProj);
    this.runElem(enc, 2, Lq * qDim, 0, 0, outBuf, tmpProj, tmpQn, 0, 0, 0, ONE_F32_BITS);
    enc.copyBufferToBuffer(tmpQn, 0, outBuf, 0, Lq * qDim * 4);
  }

  // ── 1. Browser Enrollment (`enrollSpeaker`) ─────────────────────────────────
  async enrollSpeaker(
    clips: readonly EnrollPcmClip[],
    opts: { name?: string; sexHint?: "male" | "female" } = {},
  ): Promise<BrowserSpeakerPack> {
    if (!clips.length) throw new Error("No audio clips provided for voice cloning");
    if (this.parsed.arch.encoderType === "ecapa2_ridge_v20") {
      return this.enrollSpeakerApexV3(clips, opts);
    }
    if (this.parsed.arch.encoderType === "ecapa2") {
      return this.enrollSpeakerEcapa2(clips, opts);
    }
    const dim = this.parsed.arch.encDim!;
    const dRef = this.parsed.arch.dRef;
    const dils = this.parsed.arch.encDils!;

    const svs: Float32Array[] = [];
    const ecs: Float32Array[] = [];
    const hRefs: Float32Array[] = [];
    const sRefs: Float32Array[] = [];
    const f0s: number[] = [];

    for (const clip of clips.slice(0, 6)) {
      const x16Raw = resampleAudio(clip.samples, clip.sampleRate, SR16);
      const x16 = activeRmsNormalize(x16Raw, SR16);
      f0s.push(estimateMedianF0Hz(x16));
      const { spec64, tLen, actIdx } = extractBrowserSpec64_50hz(x16, this.wAna64_16);
      const feat192 = buildEncFeat192(spec64, tLen);

      // Run BrowserSpeakerEncoder acoustic trunk + attentive pooling on GPU
      const bIn = this.allocBuf(tLen * 192, "vc.enc.in");
      const bX = this.allocBuf(tLen * dim, "vc.enc.x");
      const bH = this.allocBuf(tLen * dim, "vc.enc.h");
      const bPw1 = this.allocBuf(tLen * dim * 4, "vc.enc.pw1");
      const bGlu = this.allocBuf(tLen * dim * 2, "vc.enc.glu");
      const bPw2 = this.allocBuf(tLen * dim, "vc.enc.pw2");
      const bPool1 = this.allocBuf(tLen * 128, "vc.enc.pool1");
      const bPool2 = this.allocBuf(tLen, "vc.enc.pool2");
      this.device.queue.writeBuffer(bIn, 0, feat192);

      this.uniformSlot = 0;
      const enc = this.device.createCommandEncoder({ label: "vc.enrollClip" });
      this.runLinear(enc, "enc.in_proj", tLen, bIn, bH);
      this.runLn(enc, "enc.in_ln", tLen, dim, bH, bPw2);
      this.runElem(enc, 1, tLen * dim, 0, 0, bPw2, bPw2, bX);
      for (let i = 0; i < dils.length; i++) {
        this.runConvNeXt1D(enc, `enc.blk.${i}`, tLen, dim, dils[i], bX, bH, bPw1, bGlu, bPw2);
      }
      this.runLn(enc, "enc.trunk_ln", tLen, dim, bX, bH);
      // Attention logits: pool_l2(tanh(pool_l1(H)))
      this.runLinear(enc, "enc.pool_l1", tLen, bH, bPool1);
      this.runElem(enc, 9, tLen * 128, 0, 0, bPool1, bPool1, bGlu);
      this.runLinear(enc, "enc.pool_l2", tLen, bGlu, bPool2);
      this.flushUniforms();
      this.device.queue.submit([enc.finish()]);

      const hCpu = await this.readBuf(bH, tLen * dim);
      const logits = await this.readBuf(bPool2, tLen);
      for (const buf of [bIn, bX, bH, bPw1, bGlu, bPw2, bPool1, bPool2]) buf.destroy();

      // Attentive stats pooling on CPU (tiny: T <= 300, dim = 320)
      let maxL = -1e30;
      for (let t = 0; t < tLen; t++) if (logits[t] > maxL) maxL = logits[t];
      const w = new Float32Array(tLen);
      let wSum = 0;
      for (let t = 0; t < tLen; t++) {
        w[t] = Math.exp(logits[t] - maxL);
        wSum += w[t];
      }
      for (let t = 0; t < tLen; t++) w[t] /= Math.max(wSum, 1e-12);

      const stats = new Float32Array(dim * 2);
      for (let t = 0; t < tLen; t++) {
        const wt = w[t];
        const off = t * dim;
        for (let c = 0; c < dim; c++) stats[c] += wt * hCpu[off + c];
      }
      for (let t = 0; t < tLen; t++) {
        const wt = w[t];
        const off = t * dim;
        for (let c = 0; c < dim; c++) {
          const d = hCpu[off + c] - stats[c];
          stats[dim + c] += wt * d * d;
        }
      }
      for (let c = 0; c < dim; c++) stats[dim + c] = Math.sqrt(Math.max(stats[dim + c], 1e-6));

      // emb_mlp -> (sv[256], ec[192]) on GPU
      const bSt = this.allocBuf(dim * 2, "vc.emb.in");
      const bE1 = this.allocBuf(512, "vc.emb.e1");
      const bE1n = this.allocBuf(512, "vc.emb.e1n");
      const bE1s = this.allocBuf(512, "vc.emb.e1s");
      const bE2 = this.allocBuf(448, "vc.emb.out");
      this.device.queue.writeBuffer(bSt, 0, stats);
      this.uniformSlot = 0;
      const encE = this.device.createCommandEncoder();
      this.runLinear(encE, "enc.emb_l1", 1, bSt, bE1);
      this.runLn(encE, "enc.emb_ln", 1, 512, bE1, bE1n);
      this.runElem(encE, 1, 512, 0, 0, bE1n, bE1n, bE1s);
      this.runLinear(encE, "enc.emb_l2", 1, bE1s, bE2);
      this.flushUniforms();
      this.device.queue.submit([encE.finish()]);
      const emb = await this.readBuf(bE2, 448);
      for (const buf of [bSt, bE1, bE1n, bE1s, bE2]) buf.destroy();

      const sv = l2Norm(emb.subarray(0, 256));
      const ec = l2Norm(emb.subarray(256, 448));
      svs.push(sv);
      ecs.push(ec);

      // Gather selected active frames for Perceiver
      const hSel = new Float32Array(actIdx.length * dim);
      const sSel = new Float32Array(actIdx.length * 64);
      for (let i = 0; i < actIdx.length; i++) {
        const ti = actIdx[i];
        hSel.set(hCpu.subarray(ti * dim, (ti + 1) * dim), i * dim);
        sSel.set(spec64.subarray(ti * 64, (ti + 1) * 64), i * 64);
      }
      hRefs.push(hSel);
      sRefs.push(sSel);
    }

    // Aggregate across clips
    f0s.sort((a, b) => a - b);
    const f0Med = f0s[f0s.length >>> 1];
    const svAvg = new Float32Array(256);
    const ecAvg = new Float32Array(192);
    for (let i = 0; i < svs.length; i++) {
      for (let c = 0; c < 256; c++) svAvg[c] += svs[i][c];
      for (let c = 0; c < 192; c++) ecAvg[c] += ecs[i][c];
    }
    const svP = l2Norm(svAvg);
    const ecP = l2Norm(ecAvg);

    let totalRef = 0;
    for (const h of hRefs) totalRef += h.length / dim;
    let hCat = new Float32Array(totalRef * dim);
    let sCat = new Float32Array(totalRef * 64);
    let offF = 0;
    for (let i = 0; i < hRefs.length; i++) {
      const n = hRefs[i].length / dim;
      hCat.set(hRefs[i], offF * dim);
      sCat.set(sRefs[i], offF * 64);
      offF += n;
    }
    if (totalRef > MAX_REF_TOTAL) {
      const hSub = new Float32Array(MAX_REF_TOTAL * dim);
      const sSub = new Float32Array(MAX_REF_TOTAL * 64);
      for (let i = 0; i < MAX_REF_TOTAL; i++) {
        const src = Math.round((i * (totalRef - 1)) / (MAX_REF_TOTAL - 1));
        hSub.set(hCat.subarray(src * dim, (src + 1) * dim), i * dim);
        sSub.set(sCat.subarray(src * 64, (src + 1) * 64), i * 64);
      }
      hCat = hSub;
      sCat = sSub;
      totalRef = MAX_REF_TOTAL;
    }

    // Build spec128 = [spec64, rel64] for spec_stem
    const s128 = new Float32Array(totalRef * 128);
    for (let i = 0; i < totalRef; i++) {
      let m = 0;
      for (let b = 0; b < 64; b++) m += sCat[i * 64 + b];
      m /= 64;
      for (let b = 0; b < 64; b++) {
        const v = sCat[i * 64 + b];
        s128[i * 128 + b] = v;
        s128[i * 128 + 64 + b] = v - m;
      }
    }

    // Build spk_raw[515] and gt_in[515]
    const p0 = Math.log2(Math.max(f0Med, 50.0) / 150.0);
    const spkRaw = new Float32Array(515);
    const gtIn = new Float32Array(515);
    for (let c = 0; c < 256; c++) { spkRaw[c] = svP[c] * 16.0; gtIn[c] = svP[c]; }
    for (let c = 0; c < 192; c++) { spkRaw[256 + c] = ecP[c] * 14.0; gtIn[256 + c] = ecP[c]; }
    spkRaw[512] = p0; spkRaw[513] = 0.16; spkRaw[514] = 0.0;
    gtIn[512] = p0; gtIn[513] = 0.16; gtIn[514] = 0.0;

    // Run Perceiver + spk_net + global_tok on GPU
    const L = totalRef;
    const M = this.parsed.arch.mProtos; // 32
    const bHref = this.allocBuf(L * dim, "vc.perc.href");
    const bS128 = this.allocBuf(L * 128, "vc.perc.s128");
    const bXr1 = this.allocBuf(L * 96, "vc.perc.xr1");
    const bXr2 = this.allocBuf(L * 96, "vc.perc.xr2");
    const bXr = this.allocBuf(L * 96, "vc.perc.xr");
    const bSp1 = this.allocBuf(L * 128, "vc.perc.sp1");
    const bSp2 = this.allocBuf(L * 128, "vc.perc.sp2");
    const bSp = this.allocBuf(L * 128, "vc.perc.sp");
    const bFuseIn = this.allocBuf(L * 224, "vc.perc.fin");
    const bFr1 = this.allocBuf(L * dRef, "vc.perc.fr1");
    const bFr2 = this.allocBuf(L * dRef, "vc.perc.fr2");
    const bFr = this.allocBuf(L * dRef, "vc.perc.fr");
    const bLat = this.allocBuf(M * dRef, "vc.perc.lat");
    const bR32 = this.allocBuf(M * dRef, "vc.perc.r32");

    const maxL = Math.max(L, M);
    const bTmpQn = this.allocBuf(maxL * dRef, "vc.perc.qn");
    const bTmpKvn = this.allocBuf(maxL * dRef, "vc.perc.kvn");
    const bTmpQ = this.allocBuf(maxL * dRef, "vc.perc.q");
    const bTmpKv = this.allocBuf(maxL * dRef * 2, "vc.perc.kv");
    const bTmpCtx = this.allocBuf(maxL * dRef * 2, "vc.perc.ctx");
    const bTmpProj = this.allocBuf(maxL * dRef, "vc.perc.proj");

    const bSpkRaw = this.allocBuf(515, "vc.spk.raw");
    const bSpk1 = this.allocBuf(384, "vc.spk.1");
    const bSpk1n = this.allocBuf(384, "vc.spk.1n");
    const bSpk1s = this.allocBuf(384, "vc.spk.1s");
    const bSpk2 = this.allocBuf(192, "vc.spk.2");
    const bCSpk = this.allocBuf(192, "vc.spk.out");

    const bGtIn = this.allocBuf(515, "vc.gt.in");
    const bGt1 = this.allocBuf(256, "vc.gt.1");
    const bGt1n = this.allocBuf(256, "vc.gt.1n");
    const bGt1s = this.allocBuf(256, "vc.gt.1s");
    const bR8 = this.allocBuf(8 * dRef, "vc.gt.out");

    this.device.queue.writeBuffer(bHref, 0, hCat);
    this.device.queue.writeBuffer(bS128, 0, s128);
    this.device.queue.writeBuffer(bLat, 0, this.encLatents!);
    this.device.queue.writeBuffer(bSpkRaw, 0, spkRaw);
    this.device.queue.writeBuffer(bGtIn, 0, gtIn);

    this.uniformSlot = 0;
    const encP = this.device.createCommandEncoder({ label: "vc.enrollPerceiver" });
    this.runLinear(encP, "enc.h_to_xr_l", L, bHref, bXr1);
    this.runLn(encP, "enc.h_to_xr_ln", L, 96, bXr1, bXr2);
    this.runElem(encP, 1, L * 96, 0, 0, bXr2, bXr2, bXr);

    this.runLinear(encP, "enc.spec_stem.l", L, bS128, bSp1);
    this.runLn(encP, "enc.spec_stem.ln", L, 128, bSp1, bSp2);
    this.runElem(encP, 1, L * 128, 0, 0, bSp2, bSp2, bSp);

    this.runElem(encP, 4, L * 224, 96, 128, bXr, bSp, bFuseIn);
    this.runLinear(encP, "enc.fuse_stem.l", L, bFuseIn, bFr1);
    this.runLn(encP, "enc.fuse_stem.ln", L, dRef, bFr1, bFr2);
    this.runElem(encP, 1, L * dRef, 0, 0, bFr2, bFr2, bFr);

    for (let li = 0; li < 2; li++) {
      this.runMhaBlock(encP, `enc.cross.${li}`, M, L, dRef, dRef, dRef, true, bLat, bFr, bR32, bTmpQn, bTmpKvn, bTmpQ, bTmpKv, bTmpCtx, bTmpProj);
      this.runMhaBlock(encP, `enc.self.${li}`, M, M, dRef, dRef, dRef, true, bR32, bR32, bLat, bTmpQn, bTmpKvn, bTmpQ, bTmpKv, bTmpCtx, bTmpProj);
    }
    this.runLn(encP, "enc.out_ln", M, dRef, bLat, bR32);

    // spk_net
    this.runLinear(encP, "enc.spk_net.l0", 1, bSpkRaw, bSpk1);
    this.runLn(encP, "enc.spk_net.ln0", 1, 384, bSpk1, bSpk1n);
    this.runElem(encP, 1, 384, 0, 0, bSpk1n, bSpk1n, bSpk1s);
    this.runLinear(encP, "enc.spk_net.l1", 1, bSpk1s, bSpk2);
    this.runLn(encP, "enc.spk_net.ln1", 1, 192, bSpk2, bCSpk);

    // global_tok
    this.runLinear(encP, "enc.global_trunk.l", 1, bGtIn, bGt1);
    this.runLn(encP, "enc.global_trunk.ln", 1, 256, bGt1, bGt1n);
    this.runElem(encP, 1, 256, 0, 0, bGt1n, bGt1n, bGt1s);
    this.runLinear(encP, "enc.global_out", 1, bGt1s, bR8);

    this.flushUniforms();
    this.device.queue.submit([encP.finish()]);

    const r32 = await this.readBuf(bR32, M * dRef);
    const r8 = await this.readBuf(bR8, 8 * dRef);
    const cSpk = await this.readBuf(bCSpk, 192);

    for (const buf of [
      bHref, bS128, bXr1, bXr2, bXr, bSp1, bSp2, bSp, bFuseIn, bFr1, bFr2, bFr,
      bLat, bR32, bTmpQn, bTmpKvn, bTmpQ, bTmpKv, bTmpCtx, bTmpProj,
      bSpkRaw, bSpk1, bSpk1n, bSpk1s, bSpk2, bCSpk, bGtIn, bGt1, bGt1n, bGt1s, bR8,
    ]) buf.destroy();

    const rTot = new Float32Array((M + 8) * dRef);
    rTot.set(r32, 0);
    rTot.set(r8, M * dRef);

    return {
      name: opts.name || "Custom",
      f0PriorHz: f0Med,
      sex: opts.sexHint ?? (f0Med < 155.0 ? "male" : "female"),
      cSpk,
      rTot,
    };
  }

  private async enrollSpeakerEcapa2(
    clips: readonly EnrollPcmClip[],
    opts: { name?: string; sexHint?: "male" | "female" } = {},
  ): Promise<BrowserSpeakerPack> {
    const dRef = this.parsed.arch.dRef;
    const ecs: Float32Array[] = [];
    const sRefs: Float32Array[] = [];
    const f0s: number[] = [];

    for (const clip of clips.slice(0, 6)) {
      const x16 = activeRmsNormalize(resampleAudio(clip.samples, clip.sampleRate, SR16), SR16);
      f0s.push(estimateMedianF0Hz(x16));
      ecs.push(await this.runEcapa2Clip(x16));
      const { spec64, actIdx } = extractBrowserSpec64_50hz(x16, this.wAna64_16);
      const sSel = new Float32Array(actIdx.length * 64);
      for (let i = 0; i < actIdx.length; i++) {
        const ti = actIdx[i];
        sSel.set(spec64.subarray(ti * 64, (ti + 1) * 64), i * 64);
      }
      sRefs.push(sSel);
    }

    f0s.sort((a, b) => a - b);
    const f0Med = f0s[f0s.length >>> 1];

    const ecAvg = new Float32Array(192);
    for (const e of ecs) for (let c = 0; c < 192; c++) ecAvg[c] += e[c];
    const ecP = l2Norm(ecAvg);

    // Ridge bridge: sv = L2Norm(W_ec2sv[256, 192] @ ecP)
    const wBridge = getP32Slice(this.parsed, "ec2.w_ec2sv");
    const svRaw = new Float32Array(256);
    for (let r = 0; r < 256; r++) {
      let acc = 0;
      const off = r * 192;
      for (let c = 0; c < 192; c++) acc += wBridge[off + c] * ecP[c];
      svRaw[r] = acc;
    }
    const svP = l2Norm(svRaw);

    // Assemble reference frames spec64 [L, 64] <= MAX_REF_TOTAL
    let totalRef = 0;
    for (const s of sRefs) totalRef += s.length / 64;
    let sCat = new Float32Array(totalRef * 64);
    let offF = 0;
    for (const s of sRefs) {
      sCat.set(s, offF * 64);
      offF += s.length / 64;
    }
    if (totalRef > MAX_REF_TOTAL) {
      const sSub = new Float32Array(MAX_REF_TOTAL * 64);
      for (let i = 0; i < MAX_REF_TOTAL; i++) {
        const src = Math.round((i * (totalRef - 1)) / (MAX_REF_TOTAL - 1));
        sSub.set(sCat.subarray(src * 64, (src + 1) * 64), i * 64);
      }
      sCat = sSub;
      totalRef = MAX_REF_TOTAL;
    }

    const L = totalRef;
    const M = this.parsed.arch.mProtos; // 32
    const s128 = new Float32Array(L * 128);
    for (let i = 0; i < L; i++) {
      let m = 0;
      for (let b = 0; b < 64; b++) m += sCat[i * 64 + b];
      m /= 64;
      for (let b = 0; b < 64; b++) {
        const v = sCat[i * 64 + b];
        s128[i * 128 + b] = v;
        s128[i * 128 + 64 + b] = v - m;
      }
    }
    const xrZero96 = getP32Slice(this.parsed, "enc.xr_zero_96");
    const xrTiled = new Float32Array(L * 96);
    for (let i = 0; i < L; i++) xrTiled.set(xrZero96, i * 96);

    const p0 = Math.log2(Math.max(f0Med, 50.0) / 150.0);
    const spkRaw = new Float32Array(515);
    const gtIn = new Float32Array(515);
    for (let c = 0; c < 256; c++) { spkRaw[c] = svP[c] * 16.0; gtIn[c] = svP[c]; }
    for (let c = 0; c < 192; c++) { spkRaw[256 + c] = ecP[c] * 14.0; gtIn[256 + c] = ecP[c]; }
    spkRaw[512] = p0; spkRaw[513] = 0.16;
    gtIn[512] = p0; gtIn[513] = 0.16;

    const bXr = this.allocBuf(L * 96, "vc.perc.xr");
    const bS128 = this.allocBuf(L * 128, "vc.perc.s128");
    const bSp1 = this.allocBuf(L * 128, "vc.perc.sp1");
    const bSp2 = this.allocBuf(L * 128, "vc.perc.sp2");
    const bSp = this.allocBuf(L * 128, "vc.perc.sp");
    const bFuseIn = this.allocBuf(L * 224, "vc.perc.fin");
    const bFr1 = this.allocBuf(L * dRef, "vc.perc.fr1");
    const bFr2 = this.allocBuf(L * dRef, "vc.perc.fr2");
    const bFr = this.allocBuf(L * dRef, "vc.perc.fr");
    const bLat = this.allocBuf(M * dRef, "vc.perc.lat");
    const bR32 = this.allocBuf(M * dRef, "vc.perc.r32");

    const maxL = Math.max(L, M);
    const bTmpQn = this.allocBuf(maxL * dRef, "vc.perc.qn");
    const bTmpKvn = this.allocBuf(maxL * dRef, "vc.perc.kvn");
    const bTmpQ = this.allocBuf(maxL * dRef, "vc.perc.q");
    const bTmpKv = this.allocBuf(maxL * dRef * 2, "vc.perc.kv");
    const bTmpCtx = this.allocBuf(maxL * dRef * 2, "vc.perc.ctx");
    const bTmpProj = this.allocBuf(maxL * dRef, "vc.perc.proj");

    const bSpkRaw = this.allocBuf(515, "vc.spk.raw");
    const bSpk1 = this.allocBuf(384, "vc.spk.1");
    const bSpk1n = this.allocBuf(384, "vc.spk.1n");
    const bSpk1s = this.allocBuf(384, "vc.spk.1s");
    const bSpk2 = this.allocBuf(192, "vc.spk.2");
    const bCSpk = this.allocBuf(192, "vc.spk.out");

    const bGtIn = this.allocBuf(515, "vc.gt.in");
    const bGt1 = this.allocBuf(256, "vc.gt.1");
    const bGt1n = this.allocBuf(256, "vc.gt.1n");
    const bGt1s = this.allocBuf(256, "vc.gt.1s");
    const bR8 = this.allocBuf(8 * dRef, "vc.gt.out");

    this.device.queue.writeBuffer(bXr, 0, xrTiled);
    this.device.queue.writeBuffer(bS128, 0, s128);
    this.device.queue.writeBuffer(bLat, 0, this.encLatents!);
    this.device.queue.writeBuffer(bSpkRaw, 0, spkRaw);
    this.device.queue.writeBuffer(bGtIn, 0, gtIn);

    this.uniformSlot = 0;
    const encP = this.device.createCommandEncoder({ label: "vc.enrollPerceiverEc2" });
    this.runLinear(encP, "enc.spec_stem.l", L, bS128, bSp1);
    this.runLn(encP, "enc.spec_stem.ln", L, 128, bSp1, bSp2);
    this.runElem(encP, 1, L * 128, 0, 0, bSp2, bSp2, bSp);

    this.runElem(encP, 4, L * 224, 96, 128, bXr, bSp, bFuseIn);
    this.runLinear(encP, "enc.fuse_stem.l", L, bFuseIn, bFr1);
    this.runLn(encP, "enc.fuse_stem.ln", L, dRef, bFr1, bFr2);
    this.runElem(encP, 1, L * dRef, 0, 0, bFr2, bFr2, bFr);

    for (let li = 0; li < 2; li++) {
      this.runMhaBlock(encP, `enc.cross.${li}`, M, L, dRef, dRef, dRef, true, bLat, bFr, bR32, bTmpQn, bTmpKvn, bTmpQ, bTmpKv, bTmpCtx, bTmpProj);
      this.runMhaBlock(encP, `enc.self.${li}`, M, M, dRef, dRef, dRef, true, bR32, bR32, bLat, bTmpQn, bTmpKvn, bTmpQ, bTmpKv, bTmpCtx, bTmpProj);
    }
    this.runLn(encP, "enc.out_ln", M, dRef, bLat, bR32);

    this.runLinear(encP, "enc.spk_net.l0", 1, bSpkRaw, bSpk1);
    this.runLn(encP, "enc.spk_net.ln0", 1, 384, bSpk1, bSpk1n);
    this.runElem(encP, 1, 384, 0, 0, bSpk1n, bSpk1n, bSpk1s);
    this.runLinear(encP, "enc.spk_net.l1", 1, bSpk1s, bSpk2);
    this.runLn(encP, "enc.spk_net.ln1", 1, 192, bSpk2, bCSpk);

    this.runLinear(encP, "enc.global_trunk.l", 1, bGtIn, bGt1);
    this.runLn(encP, "enc.global_trunk.ln", 1, 256, bGt1, bGt1n);
    this.runElem(encP, 1, 256, 0, 0, bGt1n, bGt1n, bGt1s);
    this.runLinear(encP, "enc.global_out", 1, bGt1s, bR8);

    this.flushUniforms();
    this.device.queue.submit([encP.finish()]);

    const r32 = await this.readBuf(bR32, M * dRef);
    const r8 = await this.readBuf(bR8, 8 * dRef);
    const cSpk = await this.readBuf(bCSpk, 192);

    for (const buf of [
      bXr, bS128, bSp1, bSp2, bSp, bFuseIn, bFr1, bFr2, bFr,
      bLat, bR32, bTmpQn, bTmpKvn, bTmpQ, bTmpKv, bTmpCtx, bTmpProj,
      bSpkRaw, bSpk1, bSpk1n, bSpk1s, bSpk2, bCSpk, bGtIn, bGt1, bGt1n, bGt1s, bR8,
    ]) buf.destroy();

    const rTot = new Float32Array((M + 8) * dRef);
    rTot.set(r32, 0);
    rTot.set(r8, M * dRef);

    return {
      name: opts.name || "Custom",
      f0PriorHz: f0Med,
      sex: opts.sexHint ?? (f0Med < 155.0 ? "male" : "female"),
      cSpk,
      rTot,
    };
  }

  /** Gen 20 (`CHVC0003`) 100% browser-side enrollment: INT8 ECAPA2 + LTAS64 + Ridge W_ec2sv & W_feat2r48. */
  private async enrollSpeakerApexV3(
    clips: readonly EnrollPcmClip[],
    opts: { name?: string; sexHint?: "male" | "female" } = {},
  ): Promise<BrowserSpeakerPack> {
    const arch = this.parsed.arch;
    const dRef = arch.dRef; // 320
    const spkD = arch.spkD; // 256
    const mProtos = arch.mProtos; // 48
    const nGlob = arch.nGlobalTok ?? 12;

    const ecs: Float32Array[] = [];
    const ltasList: Float32Array[] = [];
    const r260s: number[] = [];
    const tilts: number[] = [];
    const f0s: number[] = [];

    for (const clip of clips.slice(0, 6)) {
      const x16 = activeRmsNormalize(resampleAudio(clip.samples, clip.sampleRate, SR16), SR16);
      f0s.push(estimateMedianF0Hz(x16));
      ecs.push(await this.runEcapa2Clip(x16));
      const { ltas64, r260, tilt } = computeLtas64_16k(x16, this.wAna64_16);
      ltasList.push(ltas64);
      r260s.push(r260);
      tilts.push(tilt);
    }

    f0s.sort((a, b) => a - b);
    const f0Med = f0s[f0s.length >>> 1];
    const ecAvg = new Float32Array(192);
    for (const e of ecs) for (let c = 0; c < 192; c++) ecAvg[c] += e[c];
    const ecP = l2Norm(ecAvg);

    const ltasP = new Float32Array(64);
    for (const l of ltasList) for (let c = 0; c < 64; c++) ltasP[c] += l[c];
    for (let c = 0; c < 64; c++) ltasP[c] /= ltasList.length;

    let r260Mean = 0;
    let tiltMean = 0;
    for (let i = 0; i < r260s.length; i++) {
      r260Mean += r260s[i];
      tiltMean += tilts[i];
    }
    r260Mean /= r260s.length;
    tiltMean /= tilts.length;

    const p0 = Math.log2(Math.max(f0Med, 50.0) / 150.0);
    const p1 = (r260Mean - 0.25) * 2.0;
    const p2 = tiltMean;

    const wBridge = getP32Slice(this.parsed, "ec2.w_ec2sv");
    const svRaw = new Float32Array(256);
    for (let r = 0; r < 256; r++) {
      let acc = 0;
      const off = r * 192;
      for (let c = 0; c < 192; c++) acc += wBridge[off + c] * ecP[c];
      svRaw[r] = acc;
    }
    const svP = l2Norm(svRaw);

    const x260 = new Float32Array(260);
    x260.set(ecP, 0);
    x260.set(ltasP, 192);
    x260[256] = p0;
    x260[257] = p1;
    x260[258] = p2;
    x260[259] = 1.0;

    const spkRaw = new Float32Array(515);
    const gtIn = new Float32Array(515);
    for (let c = 0; c < 256; c++) { spkRaw[c] = svP[c] * 16.0; gtIn[c] = svP[c]; }
    for (let c = 0; c < 192; c++) { spkRaw[256 + c] = ecP[c] * 14.0; gtIn[256 + c] = ecP[c]; }
    for (let c = 0; c < 64; c++) { spkRaw[448 + c] = ltasP[c] * 2.5; gtIn[448 + c] = ltasP[c]; }
    spkRaw[512] = p0; spkRaw[513] = p1; spkRaw[514] = p2;
    gtIn[512] = p0; gtIn[513] = p1; gtIn[514] = p2;

    const bX260 = this.allocBuf(260, "vc.v20.x260");
    const bR48 = this.allocBuf(mProtos * dRef, "vc.v20.r48");
    const bSpkRaw = this.allocBuf(515, "vc.v20.spkraw");
    const bS1 = this.allocBuf(512, "vc.v20.s1");
    const bS1n = this.allocBuf(512, "vc.v20.s1n");
    const bS1s = this.allocBuf(512, "vc.v20.s1s");
    const bS2 = this.allocBuf(spkD, "vc.v20.s2");
    const bCSpk = this.allocBuf(spkD, "vc.v20.cspk");
    const bGtIn = this.allocBuf(515, "vc.v20.gtin");
    const bG1 = this.allocBuf(dRef, "vc.v20.g1");
    const bG1n = this.allocBuf(dRef, "vc.v20.g1n");
    const bG1s = this.allocBuf(dRef, "vc.v20.g1s");
    const bR12 = this.allocBuf(nGlob * dRef, "vc.v20.r12");

    this.device.queue.writeBuffer(bX260, 0, x260);
    this.device.queue.writeBuffer(bSpkRaw, 0, spkRaw);
    this.device.queue.writeBuffer(bGtIn, 0, gtIn);

    this.uniformSlot = 0;
    const enc = this.device.createCommandEncoder({ label: "vc.enrollApexV3" });
    this.runLinear(enc, "enc.feat2r48", 1, bX260, bR48);

    this.runLinear(enc, "enc.spk_net.l0", 1, bSpkRaw, bS1);
    this.runLn(enc, "enc.spk_net.ln0", 1, 512, bS1, bS1n);
    this.runElem(enc, 1, 512, 0, 0, bS1n, bS1n, bS1s);
    this.runLinear(enc, "enc.spk_net.l1", 1, bS1s, bS2);
    this.runLn(enc, "enc.spk_net.ln1", 1, spkD, bS2, bCSpk);

    this.runLinear(enc, "enc.global_trunk.l", 1, bGtIn, bG1);
    this.runLn(enc, "enc.global_trunk.ln", 1, dRef, bG1, bG1n);
    this.runElem(enc, 1, dRef, 0, 0, bG1n, bG1n, bG1s);
    this.runLinear(enc, "enc.global_out", 1, bG1s, bR12);

    this.flushUniforms();
    this.device.queue.submit([enc.finish()]);

    const r48 = await this.readBuf(bR48, mProtos * dRef);
    const r12 = await this.readBuf(bR12, nGlob * dRef);
    const cSpk = await this.readBuf(bCSpk, spkD);

    for (const buf of [bX260, bR48, bSpkRaw, bS1, bS1n, bS1s, bS2, bCSpk, bGtIn, bG1, bG1n, bG1s, bR12]) buf.destroy();

    const rTot = new Float32Array((mProtos + nGlob) * dRef);
    rTot.set(r48, 0);
    rTot.set(r12, mProtos * dRef);

    return {
      name: opts.name || "Custom",
      f0PriorHz: f0Med,
      sex: opts.sexHint ?? (f0Med < 155.0 ? "male" : "female"),
      cSpk,
      rTot,
    };
  }

  // ── 2. Browser Voice Conversion (`applyWav48`) ──────────────────────────────
  async applyWav48(wav48: Float32Array, pack: BrowserSpeakerPack | null | undefined): Promise<Float32Array> {
    if (!pack) return wav48;
    const L48 = wav48.length;
    if (L48 < 1024) return wav48;
    if (this.parsed.arch.isApexV3Gen20) {
      return this.applyWav48ApexV3(wav48, pack);
    }

    const yB24 = resample48To24(wav48);
    const L24 = yB24.length;
    const yB48Lo = resample24To48(yB24, L48);
    const yBHi = new Float32Array(L48);
    for (let i = 0; i < L48; i++) yBHi[i] = wav48[i] - yB48Lo[i];

    // 1. 24 kHz STFT + features + cepstral env + F0
    const { re: sRe, im: sIm, tLen: T } = stft24k(yB24);
    const { feat159, voicAc } = buildFeat159FromS24(sRe, sIm, T, this.wAna64_24);
    const logEnv = computeSmoothCepstralEnv24k(sRe, sIm, T);
    const f0Hz = estimateF0Autocorr24k(yB24, T, pack.f0PriorHz);

    // 2. Run VocosSTFTClone24k main network on WebGPU
    const arch = this.parsed.arch;
    const hDim = arch.cloneDim; // 416
    const dRef = arch.dRef;     // 256
    const Mref = 40;

    const bCSpk = this.allocBuf(192, "vc.cl.cspk");
    const bRTot = this.allocBuf(Mref * dRef, "vc.cl.rtot");
    const bFeat = this.allocBuf(T * 159, "vc.cl.feat");
    const bCIn = this.allocBuf(64, "vc.cl.cin");
    const bInCat = this.allocBuf(T * 223, "vc.cl.incat");
    const bX = this.allocBuf(T * hDim, "vc.cl.x");
    const bH = this.allocBuf(T * hDim, "vc.cl.h");
    const bPw1 = this.allocBuf(T * hDim * 4, "vc.cl.pw1");
    const bGlu = this.allocBuf(T * hDim * 2, "vc.cl.glu");
    const bPw2 = this.allocBuf(T * hDim, "vc.cl.pw2");
    const bFilm = this.allocBuf(hDim * 2, "vc.cl.film");

    // Attention scratch (handles both mid_xattn qDim=416 and hc_xattn qDim=832)
    const bQn = this.allocBuf(T * hDim * 2, "vc.cl.qn");
    const bKvn = this.allocBuf(Mref * dRef, "vc.cl.kvn");
    const bQ = this.allocBuf(T * dRef, "vc.cl.q");
    const bKv = this.allocBuf(Mref * dRef * 2, "vc.cl.kv");
    const bCtx = this.allocBuf(T * dRef, "vc.cl.ctx");
    const bProj = this.allocBuf(T * hDim, "vc.cl.proj");

    // GRU input projections [T, 3*208] * 2 directions
    const Hgru = hDim >>> 1; // 208
    const bGi = this.allocBuf(T * 3 * Hgru * 2, "vc.cl.gi");
    const bHc = this.allocBuf(T * hDim, "vc.cl.hc");
    const bHcat = this.allocBuf(T * hDim * 2, "vc.cl.hcat");

    const bRaw = this.allocBuf(T * 216, "vc.cl.raw");
    const bLti = this.allocBuf(216, "vc.cl.lti");
    const bHg = this.allocBuf(T * 32, "vc.cl.hg");
    const bHgLti = this.allocBuf(32, "vc.cl.hglti");
    const bHp = arch.isCrownGen13 ? this.allocBuf(T * 16, "vc.cl.hp") : null;
    const bHpLti = arch.isCrownGen13 ? this.allocBuf(16, "vc.cl.hplti") : null;

    this.device.queue.writeBuffer(bCSpk, 0, pack.cSpk);
    this.device.queue.writeBuffer(bRTot, 0, pack.rTot);
    this.device.queue.writeBuffer(bFeat, 0, feat159);

    this.uniformSlot = 0;
    const enc = this.device.createCommandEncoder({ label: "vc.cloneMain" });

    // c_in = silu(spk_in(c_spk)); x = silu(inp(cat([feat, c_in])))
    this.runLinear(enc, "clone.spk_in", 1, bCSpk, bCIn);
    this.runElem(enc, 8, T * 223, 159, 64, bFeat, bCIn, bInCat);
    this.runLinear(enc, "clone.inp", T, bInCat, bH);
    this.runElem(enc, 1, T * hDim, 0, 0, bH, bH, bX);

    // 6x ConvNeXtBlockFiLM with mid_xattn after block 2
    for (let bi = 0; bi < arch.cloneBlocks; bi++) {
      this.runConvNeXt1D(enc, `clone.blk.${bi}`, T, hDim, 1, bX, bH, bPw1, bGlu, bPw2, bFilm, bCSpk);
      if (bi === 2) {
        this.runMhaBlock(enc, "clone.mid_xattn", T, Mref, hDim, dRef, dRef, false, bX, bRTot, bProj, bQn, bKvn, bQ, bKv, bCtx, bPw2);
        this.runElem(enc, 2, T * hDim, 0, 0, bX, bProj, bH, 0, 0, 0, ONE_F32_BITS);
        enc.copyBufferToBuffer(bH, 0, bX, 0, T * hDim * 4);
      }
    }

    // BiGRU(416, 208) + residual: x = x + g_out; h = silu(out_ln(x))
    const wIhF = this.t("clone.gru.w_ih_f");
    const bIhF = this.t("clone.gru.b_ih_f");
    const wHhF = this.t("clone.gru.w_hh_f");
    const bHhF = this.t("clone.gru.b_hh_f");
    const wIhB = this.t("clone.gru.w_ih_b");
    const bIhB = this.t("clone.gru.b_ih_b");
    const wHhB = this.t("clone.gru.w_hh_b");
    const bHhB = this.t("clone.gru.b_hh_b");

    // GI_F at offset 0, GI_B at offset T * 3 * Hgru
    const giStride = T * 3 * Hgru;
    {
      const uF = this.allocU(T, 3 * Hgru, hDim, wIhF.k2!, 0, wIhF.off, bIhF.off, 0, 0, 0, 0, 0);
      const pF = enc.beginComputePass();
      pF.setPipeline(this.pipeGemm);
      pF.setBindGroup(0, this.bgGemm(bX, bGi), [uF]);
      pF.dispatchWorkgroups(ceilDiv(3 * Hgru, 64), ceilDiv(T, 64), 1);
      pF.end();

      const uB = this.allocU(T, 3 * Hgru, hDim, wIhB.k2!, 0, wIhB.off, bIhB.off, giStride, 0, 0, 0, 0);
      const pB = enc.beginComputePass();
      pB.setPipeline(this.pipeGemm);
      pB.setBindGroup(0, this.bgGemm(bX, bGi), [uB]);
      pB.dispatchWorkgroups(ceilDiv(3 * Hgru, 64), ceilDiv(T, 64), 1);
      pB.end();

      // WGSL_GRU_SEQ_FUSED adds directly into bX (addRes = 1)
      const uG = this.allocU(1, T, Hgru, wHhF.k2!, 0, giStride, wHhF.off, wHhB.off, bHhF.off, bHhB.off, 0, 1, 0, 0, 0, 0);
      const pG = enc.beginComputePass();
      pG.setPipeline(this.pipeGru);
      pG.setBindGroup(0, this.bgGemm(bGi, bX), [uG]);
      pG.dispatchWorkgroups(2, 1, 1);
      pG.end();
    }

    // h = silu(out_ln(x)) -> stored in bH
    this.runLn(enc, "clone.out_ln", T, hDim, bX, bPw2);
    this.runElem(enc, 1, T * hDim, 0, 0, bPw2, bPw2, bH);

    // hc = silu(phon_proj(h) * (1 + tanh(spk_gate)) + 0.5 * spk_shift)
    this.runLinear(enc, "clone.spk_gate", 1, bCSpk, bFilm, 0, 0);
    this.runLinear(enc, "clone.spk_shift", 1, bCSpk, bFilm, 0, hDim);
    this.runLinear(enc, "clone.phon_proj", T, bH, bPw2);
    this.runElem(enc, 6, T * hDim, hDim, 0, bPw2, bFilm, bHc);

    // hc = hc + hc_xattn(cat([h, hc]), R_tot)
    this.runElem(enc, 4, T * hDim * 2, hDim, hDim, bH, bHc, bHcat);
    this.runMhaBlock(enc, "clone.hc_xattn", T, Mref, hDim * 2, dRef, dRef, false, bHcat, bRTot, bProj, bQn, bKvn, bQ, bKv, bCtx, bPw2);
    this.runElem(enc, 2, T * hDim, 0, 0, bHc, bProj, bPw2, 0, 0, 0, ONE_F32_BITS);
    enc.copyBufferToBuffer(bPw2, 0, bHc, 0, T * hDim * 4);

    // Heads: raw[T, 216], hg32[T, 32], optional hp16[T, 16]
    this.runLinear(enc, "clone.head_smooth", T, bHc, bPw1);
    this.runLinear(enc, "clone.spk_lti", 1, bCSpk, bLti);
    this.runElem(enc, 7, T * 216, 216, 0, bPw1, bLti, bRaw);

    this.runLinear(enc, "clone.hg32_head", T, bHc, bPw1);
    this.runLinear(enc, "clone.hg32_lti", 1, bCSpk, bHgLti);
    this.runElem(enc, 7, T * 32, 32, 0, bPw1, bHgLti, bHg);

    if (arch.isCrownGen13 && bHp && bHpLti) {
      this.runLinear(enc, "clone.hp16_head", T, bHc, bPw1);
      this.runLinear(enc, "clone.hp16_lti", 1, bCSpk, bHpLti);
      this.runElem(enc, 7, T * 16, 16, 0, bPw1, bHpLti, bHp);
    }

    this.flushUniforms();
    this.device.queue.submit([enc.finish()]);

    const rawCpu = await this.readBuf(bRaw, T * 216);
    const hgCpu = await this.readBuf(bHg, T * 32);
    const hpCpu = arch.isCrownGen13 && bHp ? await this.readBuf(bHp, T * 16) : null;

    for (const buf of [
      bRTot, bFeat, bCIn, bInCat, bX, bH, bPw1, bGlu, bPw2, bFilm,
      bQn, bKvn, bQ, bKv, bCtx, bProj, bGi, bHc, bHcat, bRaw, bLti, bHg, bHgLti,
    ]) buf.destroy();
    if (bHp) bHp.destroy();
    if (bHpLti) bHpLti.destroy();

    // 3. Spectral transfer + min-phase + harmonic slope/phase synthesis on CPU
    const voicW = new Float32Array(T);
    for (let t = 0; t < T; t++) {
      const vf = f0Hz[t] > 55.0 ? 1.0 : 0.0;
      const v = 0.6 * vf + 0.4 * voicAc[t];
      voicW[t] = v < 0 ? 0 : v > 1 ? 1 : v;
    }

    const lgCap = arch.isCrownGen13 ? 1.55 : 1.50;
    const wpCap = arch.isCrownGen13 ? 0.32 : 0.24;
    const hgCap = arch.isCrownGen13 ? 0.88 : 0.85;
    const stCap = arch.isCrownGen13 ? 0.28 : 0.25;

    const lgVRaw = new Float32Array(T * 128);
    const lgURaw = new Float32Array(T * 64);
    const wpRaw = new Float32Array(T * 24);
    for (let t = 0; t < T; t++) {
      const rOff = t * 216;
      for (let b = 0; b < 128; b++) lgVRaw[t * 128 + b] = lgCap * Math.tanh(rawCpu[rOff + b] / lgCap);
      for (let b = 0; b < 64; b++) lgURaw[t * 64 + b] = 0.2 * Math.tanh(rawCpu[rOff + 128 + b] / 0.2);
      for (let b = 0; b < 24; b++) wpRaw[t * 24 + b] = wpCap * Math.tanh(rawCpu[rOff + 192 + b] / wpCap);
    }
    const lgV = smoothTime3(lgVRaw, T, 128);
    const lgU = smoothTime3(lgURaw, T, 64);
    const wp24 = smoothTime3(wpRaw, T, 24);

    const hgRaw = new Float32Array(T * 32);
    for (let i = 0; i < T * 32; i++) hgRaw[i] = hgCap * Math.tanh(hgCpu[i] / hgCap);
    const hg32 = smoothTime3(hgRaw, T, 32);

    const stEq = new Float32Array(128);
    for (let b = 0; b < 128; b++) stEq[b] = stCap * Math.tanh(this.studioEq[b] / stCap);
    const stEq513 = new Float32Array(513);
    for (let f = 0; f < 513; f++) {
      let acc = 0;
      for (let b = 0; b < 128; b++) acc += stEq[b] * this.B128[b * 513 + f];
      stEq513[f] = acc;
    }

    const warpLm = applyMonotonicFormantWarp24k(logEnv, wp24, this.B24!, this.warpTaper5k!, T);

    const lmTot = new Float32Array(T * 513);
    const bassCap = arch.bassCap;
    for (let t = 0; t < T; t++) {
      const vw = voicW[t];
      const f0Safe = Math.max(55.0, Math.min(460.0, f0Hz[t]));
      const invF0 = 1.0 / f0Safe;
      const lvOff = t * 128;
      const luOff = t * 64;
      const hgOff = t * 32;
      const outOff = t * 513;

      for (let f = 0; f < 513; f++) {
        // lgV @ B128 + stEq513
        let lvF = stEq513[f];
        for (let b = 0; b < 128; b++) lvF += lgV[lvOff + b] * this.B128[b * 513 + f];
        let luF = stEq513[f];
        for (let b = 0; b < 64; b++) luF += lgU[luOff + b] * this.B64[b * 513 + f];

        // Harmonic slope ho_lm
        const hPos = this.freqs24[f] * invF0 - 1.0;
        let hTaper = (32.5 - (hPos + 1.0)) * 0.25;
        if (hTaper < 0) hTaper = 0;
        else if (hTaper > 1) hTaper = 1;
        if (hPos < -0.5) hTaper = 0;
        let hoLm = 0;
        if (hTaper > 0) {
          const hIdx = hPos < 0 ? 0 : hPos > 30.999 ? 30.999 : hPos;
          const hi0 = Math.floor(hIdx);
          const hf = hIdx - hi0;
          hoLm = (hg32[hgOff + hi0] + hf * (hg32[hgOff + hi0 + 1] - hg32[hgOff + hi0])) * hTaper * vw;
        }

        const lmV = lvF + warpLm[outOff + f] * vw + hoLm;
        let tot = vw * lmV + (1.0 - vw) * luF;
        if (tot < -1.75) tot = -1.75;
        else if (tot > 1.75) tot = 1.75;

        // Sub-280 Hz bass cap
        let bw = (280.0 - this.freqs24[f]) * 0.01;
        if (bw < 0) bw = 0;
        else if (bw > 1) bw = 1;
        if (bw > 0 && tot > bassCap) {
          tot = tot * (1.0 - bw) + bassCap * bw;
        }
        lmTot[outOff + f] = tot;
      }
    }

    const mp = computeMinPhase24k(lmTot, T);

    // Multiply S_btf * min_phase * optional H_rot(hp16)
    const sMidRe = new Float32Array(T * 513);
    const sMidIm = new Float32Array(T * 513);
    let hp16: Float32Array | null = null;
    if (arch.isCrownGen13 && hpCpu) {
      const hpRaw = new Float32Array(T * 16);
      for (let i = 0; i < T * 16; i++) hpRaw[i] = 0.35 * Math.tanh(hpCpu[i] / 0.35);
      hp16 = smoothTime3(hpRaw, T, 16);
      for (let t = 0; t < T; t++) hp16[t * 16] = 0; // H1 phase locked to 0
    }

    for (let t = 0; t < T; t++) {
      const vw = voicW[t];
      const f0Safe = Math.max(55.0, Math.min(460.0, f0Hz[t]));
      const invF0 = 1.0 / f0Safe;
      const off = t * 513;
      const hpOff = t * 16;
      for (let f = 0; f < 513; f++) {
        const sr = sRe[off + f];
        const si = sIm[off + f];
        const mr = mp.re[off + f];
        const mi = mp.im[off + f];
        let ar = sr * mr - si * mi;
        let ai = sr * mi + si * mr;
        if (hp16) {
          const hPos = this.freqs24[f] * invF0 - 1.0;
          if (hPos >= 0) {
            let pTaper = (16.5 - (hPos + 1.0)) / 3.0;
            if (pTaper > 1) pTaper = 1;
            if (pTaper > 0) {
              const pIdx = hPos > 14.999 ? 14.999 : hPos;
              const pi0 = Math.floor(pIdx);
              const pf = pIdx - pi0;
              const rad = (hp16[hpOff + pi0] + pf * (hp16[hpOff + pi0 + 1] - hp16[hpOff + pi0])) * pTaper * vw;
              const cr = Math.cos(rad);
              const ci = Math.sin(rad);
              const nr = ar * cr - ai * ci;
              const ni = ar * ci + ai * cr;
              ar = nr;
              ai = ni;
            }
          }
        }
        sMidRe[off + f] = ar;
        sMidIm[off + f] = ai;
      }
    }

    // 4. Optional Gen 13 ComplexSTFTPolisher24k on WebGPU
    let sOutRe = sMidRe;
    let sOutIm = sMidIm;
    if (arch.isCrownGen13 && arch.cpolBlocks > 0) {
      const { feat: cpolFeat } = buildPolisherFeat24k(sMidRe, sMidIm, T, this.wAna64_24, voicW);
      const cpDim = arch.cpolDim; // 256
      const bCpIn = this.allocBuf(T * 129, "vc.cpol.in");
      const bCpX = this.allocBuf(T * cpDim, "vc.cpol.x");
      const bCpH = this.allocBuf(T * cpDim, "vc.cpol.h");
      const bCpPw1 = this.allocBuf(T * cpDim * 4, "vc.cpol.pw1");
      const bCpGlu = this.allocBuf(T * cpDim * 2, "vc.cpol.glu");
      const bCpPw2 = this.allocBuf(T * cpDim, "vc.cpol.pw2");
      const bCpFilm = this.allocBuf(cpDim * 2, "vc.cpol.film");
      const bCpOut = this.allocBuf(T * 128, "vc.cpol.out");
      this.device.queue.writeBuffer(bCpIn, 0, cpolFeat);

      this.uniformSlot = 0;
      const encC = this.device.createCommandEncoder({ label: "vc.cpol" });
      this.runLinear(encC, "clone.cpol.inp", T, bCpIn, bCpH);
      this.runElem(encC, 1, T * cpDim, 0, 0, bCpH, bCpH, bCpX);
      for (let bi = 0; bi < arch.cpolBlocks; bi++) {
        this.runConvNeXt1D(encC, `clone.cpol.blk.${bi}`, T, cpDim, 1, bCpX, bCpH, bCpPw1, bCpGlu, bCpPw2, bCpFilm, bCSpk);
      }
      this.runLn(encC, "clone.cpol.ln", T, cpDim, bCpX, bCpH);
      this.runLinear(encC, "clone.cpol.out", T, bCpH, bCpOut);
      this.flushUniforms();
      this.device.queue.submit([encC.finish()]);

      const cpOut = await this.readBuf(bCpOut, T * 128);
      for (const buf of [bCpIn, bCpX, bCpH, bCpPw1, bCpGlu, bCpPw2, bCpFilm, bCpOut]) buf.destroy();

      const maxScale = arch.cpolMaxScale;
      const invMax = 1.0 / maxScale;
      sOutRe = new Float32Array(T * 513);
      sOutIm = new Float32Array(T * 513);
      for (let t = 0; t < T; t++) {
        const cOff = t * 128;
        const sOff = t * 513;
        for (let f = 0; f < 513; f++) {
          let dr = 0;
          let di = 0;
          for (let b = 0; b < 64; b++) {
            const bw = this.B64[b * 513 + f];
            dr += cpOut[cOff + b] * bw;
            di += cpOut[cOff + 64 + b] * bw;
          }
          dr = maxScale * Math.tanh(dr * invMax);
          di = maxScale * Math.tanh(di * invMax);
          const mr = sMidRe[sOff + f];
          const mi = sMidIm[sOff + f];
          sOutRe[sOff + f] = mr * (1.0 + dr) - mi * di;
          sOutIm[sOff + f] = mr * di + mi * (1.0 + dr);
        }
      }
    }
    bCSpk.destroy();

    let y24Out = istft24k(sOutRe, sOutIm, T, L24);

    // 5. Optional Gen 14 StudioPolish24k on WebGPU
    if (arch.hasPolish) {
      y24Out = await this.runStudioPolish24k(y24Out);
    }

    // 6. Reconstruct 48 kHz + add 12-24 kHz untouched air + sub-260 Hz cap
    const yC48 = resample24To48(y24Out, L48);
    let out48: Float32Array = new Float32Array(L48);
    for (let i = 0; i < L48; i++) {
      const v = yC48[i] + yBHi[i];
      out48[i] = v > 0.99 ? 0.99 : v < -0.99 ? -0.99 : v;
    }
    if (arch.sub260RatioCap > 0) {
      out48 = capSub260Ratio(out48, wav48, SR48, arch.sub260RatioCap);
    }
    return out48;
  }

  private async runStudioPolish24k(y24: Float32Array): Promise<Float32Array> {
    const L = y24.length;
    let s2 = 0;
    for (let i = 0; i < L; i++) s2 += y24[i] * y24[i];
    const rms = Math.sqrt(Math.max(s2 / L, 1e-8));
    const g = rms / 0.0708;
    const invG = 1.0 / g;
    const yn = new Float32Array(L);
    for (let i = 0; i < L; i++) yn[i] = y24[i] * invG;

    // Part A: Complex-STFT spectral de-vocoder on GPU
    const { re: sRe, im: sIm, tLen: T } = stft24k(yn);
    const { feat, actFr } = buildPolisherFeat24k(sRe, sIm, T, this.wAna64_24);
    const pDim = this.parsed.arch.polDim; // 320

    const bIn = this.allocBuf(T * 130, "vc.pol.in");
    const bX = this.allocBuf(T * pDim, "vc.pol.x");
    const bH = this.allocBuf(T * pDim, "vc.pol.h");
    const bPw1 = this.allocBuf(T * pDim * 4, "vc.pol.pw1");
    const bGlu = this.allocBuf(T * pDim * 2, "vc.pol.glu");
    const bPw2 = this.allocBuf(T * pDim, "vc.pol.pw2");
    const bLm = this.allocBuf(T * 128, "vc.pol.lm");
    const bCplx = this.allocBuf(T * 256, "vc.pol.cplx");
    this.device.queue.writeBuffer(bIn, 0, feat);

    this.uniformSlot = 0;
    const enc = this.device.createCommandEncoder({ label: "vc.polStft" });
    this.runLinear(enc, "pol.inp", T, bIn, bH);
    this.runElem(enc, 1, T * pDim, 0, 0, bH, bH, bX);
    for (let bi = 0; bi < this.parsed.arch.polBlocks; bi++) {
      this.runConvNeXt1D(enc, `pol.blk.${bi}`, T, pDim, 1, bX, bH, bPw1, bGlu, bPw2);
    }
    this.runLn(enc, "pol.ln", T, pDim, bX, bH);
    this.runLinear(enc, "pol.head_lm", T, bH, bLm);
    this.runLinear(enc, "pol.head_cplx", T, bH, bCplx);
    this.flushUniforms();
    this.device.queue.submit([enc.finish()]);

    const lmB = await this.readBuf(bLm, T * 128);
    const cplxB = await this.readBuf(bCplx, T * 256);
    for (const buf of [bIn, bX, bH, bPw1, bGlu, bPw2, bLm, bCplx]) buf.destroy();

    const lm513 = new Float32Array(T * 513);
    const cr513 = new Float32Array(T * 513);
    const ci513 = new Float32Array(T * 513);
    for (let t = 0; t < T; t++) {
      const af = actFr![t];
      const lOff = t * 128;
      const cOff = t * 256;
      const outOff = t * 513;
      const lbScaled = new Float32Array(128);
      for (let b = 0; b < 128; b++) lbScaled[b] = 0.55 * Math.tanh(lmB[lOff + b] / 0.55) * af;
      for (let f = 0; f < 513; f++) {
        let lv = 0, cr = 0, ci = 0;
        for (let b = 0; b < 128; b++) {
          const bw = this.B128[b * 513 + f];
          lv += lbScaled[b] * bw;
          cr += cplxB[cOff + b] * bw;
          ci += cplxB[cOff + 128 + b] * bw;
        }
        let bwLow = (280.0 - this.freqs24[f]) * 0.01;
        if (bwLow < 0) bwLow = 0;
        else if (bwLow > 1) bwLow = 1;
        if (bwLow > 0 && lv > 0) lv = lv * (1.0 - bwLow);
        lm513[outOff + f] = lv;
        cr513[outOff + f] = 0.22 * Math.tanh(cr / 0.22) * af;
        ci513[outOff + f] = 0.22 * Math.tanh(ci / 0.22) * af;
      }
    }

    const mp = computeMinPhase24k(lm513, T);
    const soRe = new Float32Array(T * 513);
    const soIm = new Float32Array(T * 513);
    for (let i = 0; i < T * 513; i++) {
      const aRe = sRe[i] * mp.re[i] - sIm[i] * mp.im[i];
      const aIm = sRe[i] * mp.im[i] + sIm[i] * mp.re[i];
      const gr = 1.0 + cr513[i];
      const gi = ci513[i];
      soRe[i] = aRe * gr - aIm * gi;
      soIm[i] = aRe * gi + aIm * gr;
    }
    const yStft = istft24k(soRe, soIm, T, L);

    // Part B: Energy-gated 6-layer dilated WaveNet transient polisher on GPU
    const tdC = this.parsed.arch.polTdC; // 64
    const dils = this.parsed.arch.polDils;
    const tdIn = new Float32Array(L * 2);
    for (let i = 0; i < L; i++) {
      const w = yStft[i];
      const prev = i > 0 ? yStft[i - 1] : 0;
      tdIn[i * 2] = w;
      tdIn[i * 2 + 1] = w - 0.95 * prev;
    }

    // Local RMS gate (reflect-padded window 385)
    const envGate = new Float32Array(L);
    const prefixSq = new Float64Array(L + 385);
    for (let i = 0; i < L + 384; i++) {
      let src = i - 192;
      if (src < 0) src = -src;
      else if (src >= L) src = 2 * L - 2 - src;
      if (src < 0) src = 0;
      else if (src >= L) src = L - 1;
      const v = yStft[src];
      prefixSq[i + 1] = prefixSq[i] + v * v;
    }
    for (let i = 0; i < L; i++) {
      const meanSq = (prefixSq[i + 385] - prefixSq[i]) / 385.0;
      const gVal = Math.sqrt(meanSq + 1e-10) / 0.008;
      envGate[i] = gVal > 1.0 ? 1.0 : gVal;
    }

    // Process WaveNet in chunks <= 32768 samples (with 256-sample overlap margin) to keep VRAM tiny (< 16 MB)
    const CHUNK = 32768;
    const MARGIN = 256; // receptive field of 6 layers k=5 dil 1..32 is 126 < 256
    const tdRawOut = new Float32Array(L);
    const halfBits = f32Bits(0.5);
    const invSqrtDilsBits = f32Bits(1.0 / Math.sqrt(dils.length));

    for (let c0 = 0; c0 < L; c0 += CHUNK) {
      const s0 = Math.max(0, c0 - MARGIN);
      const s1 = Math.min(L, c0 + CHUNK + MARGIN);
      const cLen = s1 - s0;

      const bTd2 = this.allocBuf(cLen * 2, "vc.td.in2");
      const bCol = this.allocBuf(cLen * 14, "vc.td.col");
      const bHt = this.allocBuf(cLen * tdC, "vc.td.ht");
      const bSk = this.allocBuf(cLen * tdC, "vc.td.sk");
      const bU = this.allocBuf(cLen * tdC, "vc.td.u");
      const bFg = this.allocBuf(cLen * tdC * 2, "vc.td.fg");
      const bZ = this.allocBuf(cLen * tdC, "vc.td.z");
      const bTmp = this.allocBuf(cLen * tdC, "vc.td.tmp");
      const bOut1 = this.allocBuf(cLen, "vc.td.out1");

      this.device.queue.writeBuffer(bTd2, 0, tdIn.subarray(s0 * 2, s1 * 2));
      this.device.queue.writeBuffer(bSk, 0, new Float32Array(cLen * tdC)); // zero init skip accumulator

      this.uniformSlot = 0;
      const encT = this.device.createCommandEncoder({ label: "vc.polTd" });
      // im2col(k=7, padL=3, inCh=2) -> GEMM(td_in) -> SiLU
      {
        const uI = this.allocU(1, cLen, 2, 7, 3, 0, 0, cLen);
        const pI = encT.beginComputePass();
        pI.setPipeline(this.pipeIm2Col);
        pI.setBindGroup(0, this.bgIm2Col(bTd2, bCol), [uI]);
        dispatch1D(pI, cLen * 14);
        pI.end();
      }
      this.runLinear(encT, "pol.td_in", cLen, bCol, bTmp);
      this.runElem(encT, 1, cLen * tdC, 0, 0, bTmp, bTmp, bHt);

      for (let li = 0; li < dils.length; li++) {
        const dil = dils[li];
        const dwW = this.t(`pol.td_dw.${li}.w`);
        const dwB = this.t(`pol.td_dw.${li}.b`);
        const uD = this.allocU(cLen, tdC, 5, dil, 2 * dil, dwW.off, dwB.off, 0, 0, 0, 0, 0);
        const pD = encT.beginComputePass();
        pD.setPipeline(this.pipeDwPlain);
        pD.setBindGroup(0, this.bgP32IO(bHt, bU), [uD]);
        dispatch1D(pD, cLen * tdC);
        pD.end();

        this.runLinear(encT, `pol.td_fg.${li}`, cLen, bU, bFg);
        this.runElem(encT, 3, cLen * tdC, tdC, 0, bFg, bFg, bZ);
        this.runLinear(encT, `pol.td_res.${li}`, cLen, bZ, bTmp);
        this.runElem(encT, 2, cLen * tdC, 0, 0, bHt, bTmp, bU, 0, 0, 0, halfBits);
        encT.copyBufferToBuffer(bU, 0, bHt, 0, cLen * tdC * 4);

        this.runLinear(encT, `pol.td_sk.${li}`, cLen, bZ, bTmp);
        this.runElem(encT, 2, cLen * tdC, 0, 0, bSk, bTmp, bU, 0, 0, 0, ONE_F32_BITS);
        encT.copyBufferToBuffer(bU, 0, bSk, 0, cLen * tdC * 4);
      }

      // td_o2(silu(td_o1(silu(sk / sqrt(n_dils)))))
      this.runElem(encT, 10, cLen * tdC, 0, 0, bSk, bSk, bU, 0, 0, 0, invSqrtDilsBits);
      this.runLinear(encT, "pol.td_o1", cLen, bU, bTmp);
      this.runElem(encT, 1, cLen * tdC, 0, 0, bTmp, bTmp, bU);
      this.runLinear(encT, "pol.td_o2", cLen, bU, bOut1);

      this.flushUniforms();
      this.device.queue.submit([encT.finish()]);
      const chunkOut = await this.readBuf(bOut1, cLen);
      for (const buf of [bTd2, bCol, bHt, bSk, bU, bFg, bZ, bTmp, bOut1]) buf.destroy();

      const validStart = c0 - s0;
      const validLen = Math.min(CHUNK, L - c0);
      tdRawOut.set(chunkOut.subarray(validStart, validStart + validLen), c0);
    }

    const out = new Float32Array(L);
    for (let i = 0; i < L; i++) {
      out[i] = (yStft[i] + envGate[i] * (0.16 * Math.tanh(tdRawOut[i]))) * g;
    }
    return out;
  }

  /** Gen 20 (`CHVC0003`) 100% browser-side WebGPU `VocosSTFTApexV3` voice conversion. */
  private async applyWav48ApexV3(wav48: Float32Array, pack: BrowserSpeakerPack): Promise<Float32Array> {
    const arch = this.parsed.arch;
    const hDim = arch.cloneDim; // 512
    const dRef = arch.dRef;     // 320
    const spkD = arch.spkD;     // 256
    const Mref = arch.mProtos + (arch.nGlobalTok ?? 12); // 60
    if (pack.cSpk.length !== spkD || pack.rTot.length !== Mref * dRef) {
      console.warn(
        `[CHVC0003] Incompatible legacy speaker pack (cSpk=${pack.cSpk.length}, rTot=${pack.rTot.length}; expected ${spkD}/${Mref * dRef}) — please re-enroll voice.`,
      );
      return wav48;
    }

    const L48 = wav48.length;
    const yB24 = resample48To24(wav48);
    const L24 = yB24.length;
    const yB48Lo = resample24To48(yB24, L48);
    const yBHi = new Float32Array(L48);
    for (let i = 0; i < L48; i++) yBHi[i] = wav48[i] - yB48Lo[i];

    // 1. 24 kHz STFT + 132D features + cepstral env + F0
    const { re: sRe, im: sIm, tLen: T } = stft24k(yB24);
    const { feat159, voicAc } = buildFeat159FromS24(sRe, sIm, T, this.wAna64_24);
    const logEnv = computeSmoothCepstralEnv24k(sRe, sIm, T);
    const f0Hz = estimateF0Autocorr24k(yB24, T, pack.f0PriorHz);

    const feat132 = new Float32Array(T * 132);
    const f0Vw = new Float32Array(T * 2);
    const voicW = new Float32Array(T);
    for (let t = 0; t < T; t++) {
      feat132.set(feat159.subarray(t * 159, t * 159 + 132), t * 132);
      const vf = f0Hz[t] > 55.0 ? 1.0 : 0.0;
      const vw = Math.max(0.0, Math.min(1.0, 0.6 * vf + 0.4 * voicAc[t]));
      voicW[t] = vw;
      f0Vw[t * 2] = f0Hz[t] > 55.0 ? Math.log2(f0Hz[t] / 150.0) : 0.0;
      f0Vw[t * 2 + 1] = vw;
    }

    // 2. Main VocosSTFTApexV3 trunk on WebGPU
    const bCSpk = this.allocBuf(spkD, "vc.v20.cspk");
    const bRTot = this.allocBuf(Mref * dRef, "vc.v20.rtot");
    const bFeat = this.allocBuf(T * 132, "vc.v20.feat");
    const bF0Vw = this.allocBuf(T * 2, "vc.v20.f0vw");
    const bCIn = this.allocBuf(64, "vc.v20.cin");
    const bTmp196 = this.allocBuf(T * 196, "vc.v20.in196");
    const bInCat = this.allocBuf(T * 198, "vc.v20.incat");
    const bX = this.allocBuf(T * hDim, "vc.v20.x");
    const bH = this.allocBuf(T * hDim, "vc.v20.h");
    const bPw1 = this.allocBuf(T * hDim * 4, "vc.v20.pw1");
    const bGlu = this.allocBuf(T * hDim * 2, "vc.v20.glu");
    const bPw2 = this.allocBuf(T * hDim, "vc.v20.pw2");
    const bFilm = this.allocBuf(hDim * 2, "vc.v20.film");

    const bQn = this.allocBuf(T * hDim * 2, "vc.v20.qn");
    const bKvn = this.allocBuf(Mref * dRef, "vc.v20.kvn");
    const bQ = this.allocBuf(T * dRef, "vc.v20.q");
    const bKv = this.allocBuf(Mref * dRef * 2, "vc.v20.kv");
    const bCtx = this.allocBuf(T * dRef, "vc.v20.ctx");
    const bProj = this.allocBuf(T * hDim, "vc.v20.proj");

    const Hgru = hDim >>> 1; // 256
    const bGi = this.allocBuf(T * 3 * Hgru * 2, "vc.v20.gi");
    const bHc = this.allocBuf(T * hDim, "vc.v20.hc");
    const bHcat = this.allocBuf(T * hDim * 2, "vc.v20.hcat");

    const bRaw = this.allocBuf(T * 224, "vc.v20.raw");
    const bLti = this.allocBuf(224, "vc.v20.lti");
    const bHg = this.allocBuf(T * 48, "vc.v20.hg");
    const bHgLti = this.allocBuf(48, "vc.v20.hglti");
    const bHp = this.allocBuf(T * 24, "vc.v20.hp");
    const bHpLti = this.allocBuf(24, "vc.v20.hplti");
    const bHn = this.allocBuf(T * 128, "vc.v20.hn");
    const bHnLti = this.allocBuf(128, "vc.v20.hnlti");

    this.device.queue.writeBuffer(bCSpk, 0, pack.cSpk);
    this.device.queue.writeBuffer(bRTot, 0, pack.rTot);
    this.device.queue.writeBuffer(bFeat, 0, feat132);
    this.device.queue.writeBuffer(bF0Vw, 0, f0Vw);

    this.uniformSlot = 0;
    const enc = this.device.createCommandEncoder({ label: "vc.v20Main" });

    // inCat = [feat132, silu(spk_in(cSpk)), log_f0, voic_w]
    this.runLinear(enc, "clone.spk_in", 1, bCSpk, bCIn);
    this.runElem(enc, 8, T * 196, 132, 64, bFeat, bCIn, bTmp196);
    this.runElem(enc, 4, T * 198, 196, 2, bTmp196, bF0Vw, bInCat);
    this.runLinear(enc, "clone.inp", T, bInCat, bH);
    this.runElem(enc, 1, T * hDim, 0, 0, bH, bH, bX);

    // 8x ConvNeXtBlockFiLM with xattn_b2 after block 2 and xattn_b5 after block 5
    for (let bi = 0; bi < arch.cloneBlocks; bi++) {
      this.runConvNeXt1D(enc, `clone.blk.${bi}`, T, hDim, 1, bX, bH, bPw1, bGlu, bPw2, bFilm, bCSpk);
      if (bi === 2) {
        this.runMhaBlock(enc, "clone.xattn_b2", T, Mref, hDim, dRef, dRef, false, bX, bRTot, bProj, bQn, bKvn, bQ, bKv, bCtx, bPw2);
        this.runElem(enc, 2, T * hDim, 0, 0, bX, bProj, bH, 0, 0, 0, ONE_F32_BITS);
        enc.copyBufferToBuffer(bH, 0, bX, 0, T * hDim * 4);
      } else if (bi === 5) {
        this.runMhaBlock(enc, "clone.xattn_b5", T, Mref, hDim, dRef, dRef, false, bX, bRTot, bProj, bQn, bKvn, bQ, bKv, bCtx, bPw2);
        this.runElem(enc, 2, T * hDim, 0, 0, bX, bProj, bH, 0, 0, 0, ONE_F32_BITS);
        enc.copyBufferToBuffer(bH, 0, bX, 0, T * hDim * 4);
      }
    }

    // BiGRU(512, 256): w_ih in q8, w_hh in w16
    const wIhF = this.t("clone.gru.w_ih_f");
    const sIhF = this.t("clone.gru.w_ih_f.s");
    const bIhF = this.t("clone.gru.b_ih_f");
    const wHhF = this.t("clone.gru.w_hh_f");
    const bHhF = this.t("clone.gru.b_hh_f");
    const wIhB = this.t("clone.gru.w_ih_b");
    const sIhB = this.t("clone.gru.w_ih_b.s");
    const bIhB = this.t("clone.gru.b_ih_b");
    const wHhB = this.t("clone.gru.w_hh_b");
    const bHhB = this.t("clone.gru.b_hh_b");
    const giStride = T * 3 * Hgru;
    {
      const uF = this.allocU(T, 3 * Hgru, hDim, wIhF.k4!, 0, wIhF.off, sIhF.off, bIhF.off, 0, 0, 0, 0);
      const pF = enc.beginComputePass();
      pF.setPipeline(this.pipeGemmQ8);
      pF.setBindGroup(0, this.bgGemmQ8(bX, bGi), [uF]);
      pF.dispatchWorkgroups(ceilDiv(3 * Hgru, 64), ceilDiv(T, 64), 1);
      pF.end();

      const uB = this.allocU(T, 3 * Hgru, hDim, wIhB.k4!, 0, wIhB.off, sIhB.off, bIhB.off, giStride, 0, 0, 0);
      const pB = enc.beginComputePass();
      pB.setPipeline(this.pipeGemmQ8);
      pB.setBindGroup(0, this.bgGemmQ8(bX, bGi), [uB]);
      pB.dispatchWorkgroups(ceilDiv(3 * Hgru, 64), ceilDiv(T, 64), 1);
      pB.end();

      const uG = this.allocU(1, T, Hgru, wHhF.k2!, 0, giStride, wHhF.off, wHhB.off, bHhF.off, bHhB.off, 0, 1, 0, 0, 0, 0);
      const pG = enc.beginComputePass();
      pG.setPipeline(this.pipeGru);
      pG.setBindGroup(0, this.bgGemm(bGi, bX), [uG]);
      pG.dispatchWorkgroups(2, 1, 1);
      pG.end();
    }

    this.runLn(enc, "clone.out_ln", T, hDim, bX, bPw2);
    this.runElem(enc, 1, T * hDim, 0, 0, bPw2, bPw2, bH);

    this.runLinear(enc, "clone.spk_gate", 1, bCSpk, bFilm, 0, 0);
    this.runLinear(enc, "clone.spk_shift", 1, bCSpk, bFilm, 0, hDim);
    this.runLinear(enc, "clone.phon_proj", T, bH, bPw2);
    this.runElem(enc, 6, T * hDim, hDim, 0, bPw2, bFilm, bHc);

    this.runElem(enc, 4, T * hDim * 2, hDim, hDim, bH, bHc, bHcat);
    this.runMhaBlock(enc, "clone.hc_xattn", T, Mref, hDim * 2, dRef, dRef, false, bHcat, bRTot, bProj, bQn, bKvn, bQ, bKv, bCtx, bPw2);
    this.runElem(enc, 2, T * hDim, 0, 0, bHc, bProj, bPw2, 0, 0, 0, ONE_F32_BITS);
    enc.copyBufferToBuffer(bPw2, 0, bHc, 0, T * hDim * 4);

    // Heads: raw[224], hg48[48], hp24[24], hn[128]
    this.runLinear(enc, "clone.head_smooth", T, bHc, bPw1);
    this.runLinear(enc, "clone.spk_lti", 1, bCSpk, bLti);
    this.runElem(enc, 7, T * 224, 224, 0, bPw1, bLti, bRaw);

    this.runLinear(enc, "clone.hg48_head", T, bHc, bPw1);
    this.runLinear(enc, "clone.hg48_lti", 1, bCSpk, bHgLti);
    this.runElem(enc, 7, T * 48, 48, 0, bPw1, bHgLti, bHg);

    this.runLinear(enc, "clone.hp24_head", T, bHc, bPw1);
    this.runLinear(enc, "clone.hp24_lti", 1, bCSpk, bHpLti);
    this.runElem(enc, 7, T * 24, 24, 0, bPw1, bHpLti, bHp);

    this.runLinear(enc, "clone.hn.fc_h", T, bHc, bPw1);
    this.runLinear(enc, "clone.hn.fc_s", 1, bCSpk, bHnLti);
    this.runElem(enc, 7, T * 128, 128, 0, bPw1, bHnLti, bHn);

    this.flushUniforms();
    this.device.queue.submit([enc.finish()]);

    const rawCpu = await this.readBuf(bRaw, T * 224);
    const hgCpu = await this.readBuf(bHg, T * 48);
    const hpCpu = await this.readBuf(bHp, T * 24);
    const hnCpu = await this.readBuf(bHn, T * 128);

    for (const buf of [
      bFeat, bF0Vw, bCIn, bTmp196, bInCat, bX, bH, bPw1, bGlu, bPw2, bFilm,
      bQn, bKvn, bQ, bKv, bCtx, bProj, bGi, bHc, bHcat, bRaw, bLti, bHg, bHgLti, bHp, bHpLti, bHn, bHnLti,
    ]) buf.destroy();

    // 3. Stage-1 spectral transfer + diffeo warp + H1..H48 slope + H1..H24 phase -> S_mid
    const lgvCap = 2.20;
    const lguCap = 0.70;
    const hgCap = 1.25;
    const hpCap = 0.75;
    const lmLim = 2.40;
    const stCap = 0.35;

    const lgVRaw = new Float32Array(T * 128);
    const lgURaw = new Float32Array(T * 64);
    const wpRaw = new Float32Array(T * 32);
    for (let t = 0; t < T; t++) {
      const rOff = t * 224;
      for (let b = 0; b < 128; b++) lgVRaw[t * 128 + b] = lgvCap * Math.tanh(rawCpu[rOff + b] / lgvCap);
      for (let b = 0; b < 64; b++) lgURaw[t * 64 + b] = lguCap * Math.tanh(rawCpu[rOff + 128 + b] / lguCap);
      for (let b = 0; b < 32; b++) wpRaw[t * 32 + b] = rawCpu[rOff + 192 + b];
    }
    const lgV = smoothTime3(lgVRaw, T, 128);
    const lgU = smoothTime3(lgURaw, T, 64);
    const wp32 = smoothTime3(wpRaw, T, 32);

    const hgRaw = new Float32Array(T * 48);
    for (let i = 0; i < T * 48; i++) hgRaw[i] = hgCap * Math.tanh(hgCpu[i] / hgCap);
    const hg48 = smoothTime3(hgRaw, T, 48);

    const hpRaw = new Float32Array(T * 24);
    for (let i = 0; i < T * 24; i++) hpRaw[i] = hpCap * Math.tanh(hpCpu[i] / hpCap);
    const hp24 = smoothTime3(hpRaw, T, 24);
    for (let t = 0; t < T; t++) hp24[t * 24] = 0; // H1 phase locked to 0

    const stEq513 = new Float32Array(513);
    for (let b = 0; b < 128; b++) {
      const v = stCap * Math.tanh(this.studioEq[b] / stCap);
      for (let f = 0; f < 513; f++) stEq513[f] += v * this.B128[b * 513 + f];
    }
    const warpLm = applyDiffeoFormantWarp24k(logEnv, wp32, this.B32!, this.warpTaper7k5!, T, 0.62);

    const lmTot = new Float32Array(T * 513);
    const bassCap = arch.bassCap;
    for (let t = 0; t < T; t++) {
      const vw = voicW[t];
      const invF0 = 1.0 / Math.max(55.0, Math.min(460.0, f0Hz[t]));
      const lvOff = t * 128;
      const luOff = t * 64;
      const hgOff = t * 48;
      const outOff = t * 513;

      for (let f = 0; f < 513; f++) {
        let lvF = stEq513[f];
        for (let b = 0; b < 128; b++) lvF += lgV[lvOff + b] * this.B128[b * 513 + f];
        let luF = stEq513[f];
        for (let b = 0; b < 64; b++) luF += lgU[luOff + b] * this.B64[b * 513 + f];

        const hPos = this.freqs24[f] * invF0 - 1.0;
        let hTaper = (48.5 - (hPos + 1.0)) * 0.2;
        if (hTaper < 0) hTaper = 0;
        else if (hTaper > 1) hTaper = 1;
        if (hPos < -0.5) hTaper = 0;
        let hoLm = 0;
        if (hTaper > 0) {
          const hIdx = hPos < 0 ? 0 : hPos > 46.999 ? 46.999 : hPos;
          const hi0 = Math.floor(hIdx);
          hoLm = (hg48[hgOff + hi0] + (hIdx - hi0) * (hg48[hgOff + hi0 + 1] - hg48[hgOff + hi0])) * hTaper * vw;
        }

        let tot = vw * (lvF + warpLm[outOff + f] * vw + hoLm) + (1.0 - vw) * luF;
        if (tot < -lmLim) tot = -lmLim;
        else if (tot > lmLim) tot = lmLim;
        let bw = (280.0 - this.freqs24[f]) * 0.01;
        if (bw < 0) bw = 0;
        else if (bw > 1) bw = 1;
        if (bw > 0 && tot > bassCap) tot = tot * (1.0 - bw) + bassCap * bw;
        lmTot[outOff + f] = tot;
      }
    }

    const mp = computeMinPhase24k(lmTot, T);
    const sMidRe = new Float32Array(T * 513);
    const sMidIm = new Float32Array(T * 513);
    for (let t = 0; t < T; t++) {
      const vw = voicW[t];
      const invF0 = 1.0 / Math.max(55.0, Math.min(460.0, f0Hz[t]));
      const off = t * 513;
      const hpOff = t * 24;
      for (let f = 0; f < 513; f++) {
        let ar = sRe[off + f] * mp.re[off + f] - sIm[off + f] * mp.im[off + f];
        let ai = sRe[off + f] * mp.im[off + f] + sIm[off + f] * mp.re[off + f];
        const hPos = this.freqs24[f] * invF0 - 1.0;
        if (hPos >= 0) {
          let pTaper = (24.5 - (hPos + 1.0)) * 0.25;
          if (pTaper > 1) pTaper = 1;
          if (pTaper > 0) {
            const pIdx = hPos > 22.999 ? 22.999 : hPos;
            const pi0 = Math.floor(pIdx);
            const rad = (hp24[hpOff + pi0] + (pIdx - pi0) * (hp24[hpOff + pi0 + 1] - hp24[hpOff + pi0])) * pTaper * vw;
            const cr = Math.cos(rad);
            const ci = Math.sin(rad);
            const nr = ar * cr - ai * ci;
            const ni = ar * ci + ai * cr;
            ar = nr;
            ai = ni;
          }
        }
        sMidRe[off + f] = ar;
        sMidIm[off + f] = ai;
      }
    }

    // 4. ComplexBandRefiner24k (2D UNet in [F, T, C] layout) on WebGPU
    const { featFT7, envGate: refEnvGate, frRms } = buildRefiner2DFeat(sMidRe, sMidIm, f0Hz, voicW, this.freqs24, T);
    const rawFT5 = await this.runRefiner2DGpu(featFT7, T, bCSpk, bRTot, Mref);
    bRTot.destroy();

    const phaseGateVal = getP32Slice(this.parsed, "clone.phase_gate")[0];
    const sRef = applyRefiner2DOut(
      sMidRe, sMidIm, rawFT5, refEnvGate, frRms, voicW, lmTot, this.freqs24, T, bassCap, phaseGateVal,
    );

    // 5. HNAspirationHead24k + 24 kHz iSTFT
    const sOut = applyHNAspiration24k(
      sRef.re, sRef.im, hnCpu, f0Hz, voicW, this.B64, this.aspHp!, this.freqs24, T,
    );
    const y24Stft = istft24k(sOut.re, sOut.im, T, L24);

    // 6. SpkWaveGlottalHead24k on WebGPU
    const y24Out = await this.runWaveGlottalHead24k(y24Stft, bCSpk);
    bCSpk.destroy();

    // 7. Reconstruct 48 kHz + add 12-24 kHz untouched studio air + sub-260 Hz cap
    const yC48 = resample24To48(y24Out, L48);
    let out48: Float32Array = new Float32Array(L48);
    for (let i = 0; i < L48; i++) {
      const v = yC48[i] + yBHi[i];
      out48[i] = v > 0.99 ? 0.99 : v < -0.99 ? -0.99 : v;
    }
    if (arch.sub260RatioCap > 0) {
      out48 = capSub260Ratio(out48, wav48, SR48, arch.sub260RatioCap);
    }
    return out48;
  }

  private async runRefiner2DGpu(
    featFT7: Float32Array,
    T: number,
    bCSpk: GPUBufferLike,
    bRTot: GPUBufferLike,
    Mref: number,
  ): Promise<Float32Array> {
    const c1 = this.parsed.arch.ref2dBaseCh ?? 24;
    const c2 = c1 * 2; // 48
    const c3 = c1 * 3; // 72
    const c4 = c1 * 4; // 96
    const dRef = this.parsed.arch.dRef; // 320
    const F1 = 513, F2 = 256, F3 = 128, F4 = 64;

    const maxAct = Math.max(F1 * T * (c2 + c1), F2 * T * (c3 + c2), F3 * T * (c4 + c3)); // F1*T*72
    const bIn7 = this.allocBuf(F1 * T * 7, "vc.r2.in7");
    const bE1 = this.allocBuf(F1 * T * c1, "vc.r2.e1");
    const bE2 = this.allocBuf(F2 * T * c2, "vc.r2.e2");
    const bE3 = this.allocBuf(F3 * T * c3, "vc.r2.e3");
    const bM = this.allocBuf(F4 * T * c4, "vc.r2.m");
    const bCat = this.allocBuf(maxAct, "vc.r2.cat");
    const bH1 = this.allocBuf(Math.max(F1 * T * c1, F2 * T * c2, F3 * T * c3, F4 * T * c4), "vc.r2.h1");
    const bH2 = this.allocBuf(Math.max(F1 * T * c1, F2 * T * c2, F3 * T * c3, F4 * T * c4), "vc.r2.h2");
    const bOut5 = this.allocBuf(F1 * T * 5, "vc.r2.out5");
    const bCol = this.allocBuf(6 * 1024 * 1024 + T * 9 * (c2 + c1), "vc.r2.col");
    const bStats = this.allocBuf(16, "vc.r2.stats");
    const bFilm = this.allocBuf(c4 * 2, "vc.r2.film");

    // mid_xattn scratch (qDim=96, kvDim=320, attnDim=256)
    const bMq = this.allocBuf(T * c4, "vc.r2.mq");
    const bMctx = this.allocBuf(T * c4, "vc.r2.mctx");
    const bQn = this.allocBuf(T * c4, "vc.r2.qn");
    const bKvn = this.allocBuf(Mref * dRef, "vc.r2.kvn");
    const bQ = this.allocBuf(T * 256, "vc.r2.q");
    const bKv = this.allocBuf(Mref * 512, "vc.r2.kv");
    const bCtx = this.allocBuf(T * 256, "vc.r2.ctx");
    const bProj = this.allocBuf(T * c4, "vc.r2.proj");

    this.device.queue.writeBuffer(bIn7, 0, featFT7);

    this.uniformSlot = 0;
    const enc = this.device.createCommandEncoder({ label: "vc.refiner2d" });

    // Encoder
    this.runConv2dRectQ8(enc, "clone.ref2d.stem", F1, T, 7, c1, 1, 3, 3, 1, 1, bIn7, bCol, bH1);
    this.runElem(enc, 1, F1 * T * c1, 0, 0, bH1, bH1, bE1);
    this.runRes2dBlock(enc, "clone.ref2d.enc1", F1, T, c1, bE1, bCSpk, bH1, bH2, bCol, bStats, bFilm);

    this.runConv2dRectQ8(enc, "clone.ref2d.down1", F1, T, c1, c2, 2, 4, 3, 1, 1, bE1, bCol, bH1);
    this.runElem(enc, 1, F2 * T * c2, 0, 0, bH1, bH1, bE2);
    this.runRes2dBlock(enc, "clone.ref2d.enc2", F2, T, c2, bE2, bCSpk, bH1, bH2, bCol, bStats, bFilm);

    this.runConv2dRectQ8(enc, "clone.ref2d.down2", F2, T, c2, c3, 2, 4, 3, 1, 1, bE2, bCol, bH1);
    this.runElem(enc, 1, F3 * T * c3, 0, 0, bH1, bH1, bE3);
    this.runRes2dBlock(enc, "clone.ref2d.enc3", F3, T, c3, bE3, bCSpk, bH1, bH2, bCol, bStats, bFilm);

    this.runConv2dRectQ8(enc, "clone.ref2d.down3", F3, T, c3, c4, 2, 4, 3, 1, 1, bE3, bCol, bH1);
    this.runElem(enc, 1, F4 * T * c4, 0, 0, bH1, bH1, bM);
    this.runRes2dBlock(enc, "clone.ref2d.mid1", F4, T, c4, bM, bCSpk, bH1, bH2, bCol, bStats, bFilm);

    // mid_xattn: mean over F -> [T, 96] -> CrossAttnRes -> broadcast add back onto [64, T, 96]
    this.runRef2dOp(enc, 1, F4, F4, T, c4, 0, bM, bM, bMq);
    this.runMhaBlock(enc, "clone.ref2d.mid_xattn", T, Mref, c4, dRef, 256, false, bMq, bRTot, bMctx, bQn, bKvn, bQ, bKv, bCtx, bProj);
    this.runRef2dOp(enc, 2, F4, F4, T, c4, 0, bM, bMctx, bH1);
    enc.copyBufferToBuffer(bH1, 0, bM, 0, F4 * T * c4 * 4);

    this.runRes2dBlock(enc, "clone.ref2d.mid2", F4, T, c4, bM, bCSpk, bH1, bH2, bCol, bStats, bFilm);

    // Decoder (reuses bE3/bE2/bE1 as d3/d2/d1 once skip concat is consumed)
    this.runRef2dOp(enc, 0, F4, F3, T, c4, c3, bM, bE3, bCat);
    this.runConv2dRectQ8(enc, "clone.ref2d.dec3", F3, T, c4 + c3, c3, 1, 3, 3, 1, 1, bCat, bCol, bH1);
    this.runElem(enc, 1, F3 * T * c3, 0, 0, bH1, bH1, bE3);
    this.runRes2dBlock(enc, "clone.ref2d.dblk3", F3, T, c3, bE3, bCSpk, bH1, bH2, bCol, bStats, bFilm);

    this.runRef2dOp(enc, 0, F3, F2, T, c3, c2, bE3, bE2, bCat);
    this.runConv2dRectQ8(enc, "clone.ref2d.dec2", F2, T, c3 + c2, c2, 1, 3, 3, 1, 1, bCat, bCol, bH1);
    this.runElem(enc, 1, F2 * T * c2, 0, 0, bH1, bH1, bE2);
    this.runRes2dBlock(enc, "clone.ref2d.dblk2", F2, T, c2, bE2, bCSpk, bH1, bH2, bCol, bStats, bFilm);

    this.runRef2dOp(enc, 0, F2, F1, T, c2, c1, bE2, bE1, bCat);
    this.runConv2dRectQ8(enc, "clone.ref2d.dec1", F1, T, c2 + c1, c1, 1, 3, 3, 1, 1, bCat, bCol, bH1);
    this.runElem(enc, 1, F1 * T * c1, 0, 0, bH1, bH1, bE1);
    this.runRes2dBlock(enc, "clone.ref2d.dblk1", F1, T, c1, bE1, bCSpk, bH1, bH2, bCol, bStats, bFilm);

    this.runGroupNorm2D(enc, "clone.ref2d.out_gn", F1, T, c1, bE1, bStats, bFilm, false, true, bH1);
    this.runConv2dRectQ8(enc, "clone.ref2d.out_conv", F1, T, c1, 5, 1, 3, 3, 1, 1, bH1, bCol, bOut5);

    this.flushUniforms();
    this.device.queue.submit([enc.finish()]);
    const rawFT5 = await this.readBuf(bOut5, F1 * T * 5);

    for (const buf of [
      bIn7, bE1, bE2, bE3, bM, bCat, bH1, bH2, bOut5, bCol, bStats, bFilm,
      bMq, bMctx, bQn, bKvn, bQ, bKv, bCtx, bProj,
    ]) buf.destroy();
    return rawFT5;
  }

  private async runWaveGlottalHead24k(yStft: Float32Array, bCSpk: GPUBufferLike): Promise<Float32Array> {
    const L = yStft.length;
    const tdC = this.parsed.arch.waveTdC ?? 80;
    const dils = this.parsed.arch.waveDils ?? [1, 2, 4, 8, 16, 32];

    const tdIn = new Float32Array(L * 2);
    for (let i = 0; i < L; i++) {
      const w = yStft[i];
      const prev = i > 0 ? yStft[i - 1] : 0;
      tdIn[i * 2] = w;
      tdIn[i * 2 + 1] = w - 0.95 * prev;
    }

    const envGate = new Float32Array(L);
    const prefixSq = new Float64Array(L + 385);
    for (let i = 0; i < L + 384; i++) {
      let src = i - 192;
      if (src < 0) src = -src;
      else if (src >= L) src = 2 * L - 2 - src;
      if (src < 0) src = 0;
      else if (src >= L) src = L - 1;
      const v = yStft[src];
      prefixSq[i + 1] = prefixSq[i] + v * v;
    }
    for (let i = 0; i < L; i++) {
      const gVal = Math.sqrt((prefixSq[i + 385] - prefixSq[i]) / 385.0 + 1e-10) / 0.008;
      envGate[i] = gVal > 1.0 ? 1.0 : gVal;
    }

    // Precompute the 6 layer speaker FiLM vectors once on GPU
    const bFilms: GPUBufferLike[] = dils.map((_, li) => this.allocBuf(tdC * 2, `vc.wfilm.${li}`));
    {
      this.uniformSlot = 0;
      const encF = this.device.createCommandEncoder({ label: "vc.waveFilms" });
      for (let li = 0; li < dils.length; li++) {
        this.runLinear(encF, `clone.wave.td_film.${li}`, 1, bCSpk, bFilms[li]);
      }
      this.flushUniforms();
      this.device.queue.submit([encF.finish()]);
    }

    const CHUNK = 32768;
    const MARGIN = 256;
    const tdRawOut = new Float32Array(L);
    const halfBits = f32Bits(0.5);
    const invSqrtDilsBits = f32Bits(1.0 / Math.sqrt(dils.length));

    for (let c0 = 0; c0 < L; c0 += CHUNK) {
      const s0 = Math.max(0, c0 - MARGIN);
      const s1 = Math.min(L, c0 + CHUNK + MARGIN);
      const cLen = s1 - s0;

      const bTd2 = this.allocBuf(cLen * 2, "vc.wv.in2");
      const bCol = this.allocBuf(cLen * 14, "vc.wv.col");
      const bHt = this.allocBuf(cLen * tdC, "vc.wv.ht");
      const bSk = this.allocBuf(cLen * tdC, "vc.wv.sk");
      const bU = this.allocBuf(cLen * tdC, "vc.wv.u");
      const bFg = this.allocBuf(cLen * tdC * 2, "vc.wv.fg");
      const bZ = this.allocBuf(cLen * tdC, "vc.wv.z");
      const bTmp = this.allocBuf(cLen * tdC, "vc.wv.tmp");
      const bOut1 = this.allocBuf(cLen, "vc.wv.out1");

      this.device.queue.writeBuffer(bTd2, 0, tdIn.subarray(s0 * 2, s1 * 2));
      this.device.queue.writeBuffer(bSk, 0, new Float32Array(cLen * tdC));

      this.uniformSlot = 0;
      const encT = this.device.createCommandEncoder({ label: "vc.waveHead" });
      {
        const uI = this.allocU(1, cLen, 2, 7, 3, 0, 0, cLen);
        const pI = encT.beginComputePass();
        pI.setPipeline(this.pipeIm2Col);
        pI.setBindGroup(0, this.bgIm2Col(bTd2, bCol), [uI]);
        dispatch1D(pI, cLen * 14);
        pI.end();
      }
      this.runLinear(encT, "clone.wave.td_in", cLen, bCol, bTmp);
      this.runElem(encT, 1, cLen * tdC, 0, 0, bTmp, bTmp, bHt);

      for (let li = 0; li < dils.length; li++) {
        const dil = dils[li];
        const dwW = this.t(`clone.wave.td_dw.${li}.w`);
        const dwB = this.t(`clone.wave.td_dw.${li}.b`);
        const uD = this.allocU(cLen, tdC, 5, dil, 2 * dil, dwW.off, dwB.off, 0, 0, 0, 0, 0);
        const pD = encT.beginComputePass();
        pD.setPipeline(this.pipeDwPlain);
        pD.setBindGroup(0, this.bgP32IO(bHt, bU), [uD]);
        dispatch1D(pD, cLen * tdC);
        pD.end();

        // Speaker FiLM modulation: u = u * (1 + 0.5*tanh(gam)) + 0.5*bet
        this.runElem(encT, 5, cLen * tdC, tdC, 0, bU, bFilms[li], bTmp);
        this.runLinear(encT, `clone.wave.td_fg.${li}`, cLen, bTmp, bFg);
        this.runElem(encT, 3, cLen * tdC, tdC, 0, bFg, bFg, bZ);
        this.runLinear(encT, `clone.wave.td_res.${li}`, cLen, bZ, bTmp);
        this.runElem(encT, 2, cLen * tdC, 0, 0, bHt, bTmp, bU, 0, 0, 0, halfBits);
        encT.copyBufferToBuffer(bU, 0, bHt, 0, cLen * tdC * 4);

        this.runLinear(encT, `clone.wave.td_sk.${li}`, cLen, bZ, bTmp);
        this.runElem(encT, 2, cLen * tdC, 0, 0, bSk, bTmp, bU, 0, 0, 0, ONE_F32_BITS);
        encT.copyBufferToBuffer(bU, 0, bSk, 0, cLen * tdC * 4);
      }

      this.runElem(encT, 10, cLen * tdC, 0, 0, bSk, bSk, bU, 0, 0, 0, invSqrtDilsBits);
      this.runLinear(encT, "clone.wave.td_o1", cLen, bU, bTmp);
      this.runElem(encT, 1, cLen * tdC, 0, 0, bTmp, bTmp, bU);
      this.runLinear(encT, "clone.wave.td_o2", cLen, bU, bOut1);

      this.flushUniforms();
      this.device.queue.submit([encT.finish()]);
      const chunkOut = await this.readBuf(bOut1, cLen);
      for (const buf of [bTd2, bCol, bHt, bSk, bU, bFg, bZ, bTmp, bOut1]) buf.destroy();

      const validStart = c0 - s0;
      const validLen = Math.min(CHUNK, L - c0);
      tdRawOut.set(chunkOut.subarray(validStart, validStart + validLen), c0);
    }

    for (const bf of bFilms) bf.destroy();

    const out = new Float32Array(L);
    const inv022 = 1.0 / 0.22;
    for (let i = 0; i < L; i++) {
      out[i] = yStft[i] + envGate[i] * (0.22 * Math.tanh(tdRawOut[i] * inv022));
    }
    return out;
  }
}

function l2Norm(v: Float32Array): Float32Array {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const inv = 1.0 / Math.max(Math.sqrt(s), 1e-12);
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] * inv;
  return out;
}
