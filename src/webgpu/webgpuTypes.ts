/**
 * Minimal strict-TypeScript declarations for the WebGPU API used by `src/webgpu/`.
 * Keeps `tsconfig.json` free of external `@webgpu/types` dependencies while remaining
 * 100% compatible with the W3C WebGPU specification.
 */

export interface GPUAdapterInfoLike {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
  readonly isFallbackAdapter?: boolean;
}

export interface GPUDeviceLimitsLike {
  readonly maxStorageBufferBindingSize: number;
  readonly maxBufferSize: number;
  readonly maxComputeInvocationsPerWorkgroup: number;
  readonly maxComputeWorkgroupStorageSize: number;
  readonly maxComputeWorkgroupSizeX: number;
  readonly minUniformBufferOffsetAlignment: number;
}

export interface GPUAdapterLike {
  readonly features: ReadonlySet<string>;
  readonly limits: GPUDeviceLimitsLike;
  readonly info?: GPUAdapterInfoLike;
  readonly isFallbackAdapter?: boolean;
  requestDevice(desc?: {
    requiredFeatures?: string[];
    requiredLimits?: Record<string, number>;
  }): Promise<GPUDeviceLike>;
}

export interface GPUDeviceLike {
  readonly limits: GPUDeviceLimitsLike;
  readonly queue: GPUQueueLike;
  readonly lost: Promise<{ reason: string; message: string }>;
  createBuffer(desc: {
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
    label?: string;
  }): GPUBufferLike;
  createShaderModule(desc: { code: string; label?: string }): GPUShaderModuleLike;
  createBindGroupLayout(desc: {
    entries: Array<{
      binding: number;
      visibility: number;
      buffer?: {
        type?: "uniform" | "storage" | "read-only-storage";
        hasDynamicOffset?: boolean;
        minBindingSize?: number;
      };
    }>;
    label?: string;
  }): GPUBindGroupLayoutLike;
  createPipelineLayout(desc: {
    bindGroupLayouts: GPUBindGroupLayoutLike[];
    label?: string;
  }): GPUPipelineLayoutLike;
  createComputePipeline(desc: {
    layout: GPUPipelineLayoutLike | "auto";
    compute: { module: GPUShaderModuleLike; entryPoint: string };
    label?: string;
  }): GPUComputePipelineLike;
  createBindGroup(desc: {
    layout: GPUBindGroupLayoutLike;
    entries: Array<{
      binding: number;
      resource: { buffer: GPUBufferLike; offset?: number; size?: number };
    }>;
    label?: string;
  }): GPUBindGroupLike;
  createCommandEncoder(desc?: { label?: string }): GPUCommandEncoderLike;
  destroy(): void;
}

export interface GPUQueueLike {
  writeBuffer(
    buffer: GPUBufferLike,
    bufferOffset: number,
    data: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
  submit(commandBuffers: GPUCommandBufferLike[]): void;
  onSubmittedWorkDone(): Promise<void>;
}

export interface GPUBufferLike {
  readonly size: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface GPUShaderModuleLike {
  getCompilationInfo?(): Promise<{
    messages: Array<{ type: string; lineNum: number; linePos: number; message: string }>;
  }>;
}

export interface GPUBindGroupLayoutLike {}
export interface GPUPipelineLayoutLike {}
export interface GPUComputePipelineLike {
  getBindGroupLayout(index: number): GPUBindGroupLayoutLike;
}
export interface GPUBindGroupLike {}
export interface GPUCommandBufferLike {}

export interface GPUComputePassEncoderLike {
  setPipeline(pipeline: GPUComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: GPUBindGroupLike, dynamicOffsets?: number[]): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface GPUCommandEncoderLike {
  beginComputePass(desc?: { label?: string }): GPUComputePassEncoderLike;
  copyBufferToBuffer(
    source: GPUBufferLike,
    sourceOffset: number,
    destination: GPUBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): GPUCommandBufferLike;
}

export interface NavigatorGPULike {
  requestAdapter(opts?: {
    powerPreference?: "low-power" | "high-performance";
    forceFallbackAdapter?: boolean;
  }): Promise<GPUAdapterLike | null>;
}

export const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

export const GPU_SHADER_STAGE = {
  COMPUTE: 0x0004,
} as const;

export const GPU_MAP_MODE = {
  READ: 0x0001,
} as const;

export function getNavigatorGpu(): NavigatorGPULike | null {
  const g = (globalThis as { navigator?: { gpu?: NavigatorGPULike } }).navigator?.gpu;
  return g ?? null;
}
