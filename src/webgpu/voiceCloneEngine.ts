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
  applyMonotonicFormantWarp24k,
  buildEncFeat192,
  buildFeat159FromS24,
  buildPolisherFeat24k,
  capSub260Ratio,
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
  WGSL_VC_LN_WIDE,
  WGSL_VC_MHA,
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
const UNIFORM_SLOTS = 2048;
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
  private readonly B24: Float32Array;
  private readonly warpTaper5k: Float32Array;
  private readonly studioEq: Float32Array;
  private readonly encLatents: Float32Array;
  private readonly freqs24: Float32Array;

  // Bind group layouts & pipelines
  private readonly bglGemm: GPUBindGroupLayoutLike;
  private readonly bglP32IO: GPUBindGroupLayoutLike;
  private readonly bglElem: GPUBindGroupLayoutLike;
  private readonly bglMha: GPUBindGroupLayoutLike;
  private readonly bglIm2Col: GPUBindGroupLayoutLike;
  private readonly bglSeMul: GPUBindGroupLayoutLike;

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
  private readonly pipeSePool: GPUComputePipelineLike;
  private readonly pipeSeMul: GPUComputePipelineLike;
  private readonly pipeEcTail: GPUComputePipelineLike;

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
    this.B24 = getP32Slice(parsed, "dsp.B24");
    this.warpTaper5k = getP32Slice(parsed, "dsp.warp_taper_5k");
    this.studioEq = getP32Slice(parsed, "clone.studio_eq");
    this.encLatents = getP32Slice(parsed, "enc.latents");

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
    this.pipeSePool = mkPipe(WGSL_ECAPA_SE_POOL, this.bglIm2Col);
    this.pipeSeMul = mkPipe(WGSL_ECAPA_SE_MUL, this.bglSeMul);
    this.pipeEcTail = mkPipe(WGSL_ECAPA_TAIL, this.bglElem);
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
    this.device.queue.writeBuffer(bLat, 0, this.encLatents);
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
    this.device.queue.writeBuffer(bLat, 0, this.encLatents);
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

  // ── 2. Browser Voice Conversion (`applyWav48`) ──────────────────────────────
  async applyWav48(wav48: Float32Array, pack: BrowserSpeakerPack | null | undefined): Promise<Float32Array> {
    if (!pack) return wav48;
    const L48 = wav48.length;
    if (L48 < 1024) return wav48;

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

    const warpLm = applyMonotonicFormantWarp24k(logEnv, wp24, this.B24, this.warpTaper5k, T);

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
}

function l2Norm(v: Float32Array): Float32Array {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const inv = 1.0 / Math.max(Math.sqrt(s), 1e-12);
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] * inv;
  return out;
}
