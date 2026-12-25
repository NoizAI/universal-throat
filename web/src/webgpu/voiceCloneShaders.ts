/**
 * Compact WGSL compute shaders for 100% browser-side `CHVC0001` Voice Cloning
 * (`BrowserSpeakerEncoder` + `VocosSTFTClone24k` + `StudioPolish24k`).
 *
 * Reuses `WGSL_GEMM_F16W`, `WGSL_GEMM_F16_NATIVE`, `WGSL_DWCONV1D_LN_ADALN`,
 * `WGSL_LN_ADALN_1D`, and `WGSL_GRU_SEQ_FUSED` from `./chcv8Shaders.ts`.
 */

/** Elementwise / GLU / residual / WaveNet-gate / concat utility kernel. */
export const WGSL_VC_ELEM = /* wgsl */ `
struct U {
  p0: vec4<u32>, // mode, count, strideA, strideB
  p1: vec4<u32>, // offA, offB, offOut, extraBits
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-clamp(x, -60.0, 60.0)));
}

fn silu(x: f32) -> f32 {
  return x * sigmoid(x);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let mode = u.p0.x;
  let count = u.p0.y;
  let strideA = u.p0.z;
  let strideB = u.p0.w;
  let offA = u.p1.x;
  let offB = u.p1.y;
  let offOut = u.p1.z;
  let extraBits = u.p1.w;

  let idx = gid.x + gid.y * 65535u * 256u;
  if (idx >= count) { return; }

  if (mode == 0u) {
    // GLU split: A[t, 2*H] -> OUT[t, H] = A[t, c] * sigmoid(A[t, c + H])
    let H = strideA;
    let t = idx / H;
    let c = idx - t * H;
    let base = offA + t * (2u * H);
    OUT[offOut + idx] = A[base + c] * sigmoid(A[base + H + c]);
  } else if (mode == 1u) {
    // SiLU: OUT[i] = silu(A[i])
    OUT[offOut + idx] = silu(A[offA + idx]);
  } else if (mode == 2u) {
    // Residual add: OUT[i] = A[i] + scale * B[i]
    let scale = bitcast<f32>(extraBits);
    OUT[offOut + idx] = A[offA + idx] + scale * B[offB + idx];
  } else if (mode == 3u) {
    // WaveNet gated tanh*sigmoid: A[t, 2*C] -> OUT[t, C] = tanh(fa) * sigmoid(ga)
    let C = strideA;
    let t = idx / C;
    let c = idx - t * C;
    let base = offA + t * (2u * C);
    OUT[offOut + idx] = tanh(clamp(A[base + c], -20.0, 20.0)) * sigmoid(A[base + C + c]);
  } else if (mode == 4u) {
    // Concat along last dim: A[T, Da] + B[T, Db] -> OUT[T, Da + Db]
    let Da = strideA;
    let Db = strideB;
    let D = Da + Db;
    let t = idx / D;
    let c = idx - t * D;
    if (c < Da) {
      OUT[offOut + idx] = A[offA + t * Da + c];
    } else {
      OUT[offOut + idx] = B[offB + t * Db + (c - Da)];
    }
  } else if (mode == 5u) {
    // FiLM ConvNeXt: OUT[t, D] = A[t, D] * (1 + 0.5*tanh(B[c])) + 0.5*B[D + c]
    let D = strideA;
    let c = idx % D;
    let gam = B[offB + c];
    let bet = B[offB + D + c];
    OUT[offOut + idx] = A[offA + idx] * (1.0 + 0.5 * tanh(clamp(gam, -20.0, 20.0))) + 0.5 * bet;
  } else if (mode == 6u) {
    // Clone hc FiLM + SiLU: OUT[t, D] = silu(A[t, D] * (1 + tanh(B[c])) + 0.5*B[D + c])
    // B holds gate[0..D] and shift[D..2D]
    let D = strideA;
    let c = idx % D;
    let gate = B[offB + c];
    let shift = B[offB + D + c];
    OUT[offOut + idx] = silu(A[offA + idx] * (1.0 + tanh(clamp(gate, -20.0, 20.0))) + 0.5 * shift);
  } else if (mode == 7u) {
    // Broadcast add: OUT[t, D] = A[t, D] + B[c]
    let D = strideA;
    let c = idx % D;
    OUT[offOut + idx] = A[offA + idx] + B[offB + c];
  } else if (mode == 8u) {
    // Broadcast concat: A[T, Da] + silu(B[Db]) -> OUT[T, Da + Db]
    let Da = strideA;
    let Db = strideB;
    let D = Da + Db;
    let t = idx / D;
    let c = idx - t * D;
    if (c < Da) {
      OUT[offOut + idx] = A[offA + t * Da + c];
    } else {
      OUT[offOut + idx] = silu(B[offB + (c - Da)]);
    }
  } else if (mode == 9u) {
    // Tanh: OUT[i] = tanh(A[i])
    OUT[offOut + idx] = tanh(clamp(A[offA + idx], -20.0, 20.0));
  } else if (mode == 10u) {
    // Scale + SiLU: OUT[i] = silu(scale * A[i])
    let scale = bitcast<f32>(extraBits);
    OUT[offOut + idx] = silu(scale * A[offA + idx]);
  }
}
`;

/** Multi-head attention (nHeads=8, headDim <= 64, supports dModel=256/320, Lkv <= 256). */
export const WGSL_VC_MHA = /* wgsl */ `
struct U {
  p0: vec4<u32>, // Lq, Lkv, nHeads, headDim (<= 64)
  p1: vec4<u32>, // qOff, kOff, vOff, outOff
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> KV: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

var<workgroup> scores: array<f32, 256>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let Lq = u.p0.x;
  let Lkv = u.p0.y;
  let nHeads = u.p0.z;
  let headDim = u.p0.w; // 32 or 40 (<= 64)
  let qOff = u.p1.x;
  let kOff = u.p1.y;
  let vOff = u.p1.z;
  let outOff = u.p1.w;

  let qi = wg.x;
  let h = wg.y;
  let d = lid.x;
  if (qi >= Lq || h >= nHeads) { return; }

  let dModel = nHeads * headDim;
  let inHead = d < headDim;
  let qVal = select(0.0, Q[qOff + qi * dModel + h * headDim + d], inHead);
  let scale = inverseSqrt(f32(headDim));

  for (var ki = 0u; ki < Lkv; ki = ki + 1u) {
    let kVal = select(0.0, KV[kOff + ki * dModel + h * headDim + d], inHead);
    red[d] = qVal * kVal;
    workgroupBarrier();
    if (d < 32u) { red[d] = red[d] + red[d + 32u]; }
    workgroupBarrier();
    if (d < 16u) { red[d] = red[d] + red[d + 16u]; }
    workgroupBarrier();
    if (d < 8u) { red[d] = red[d] + red[d + 8u]; }
    workgroupBarrier();
    if (d < 4u) { red[d] = red[d] + red[d + 4u]; }
    workgroupBarrier();
    if (d < 2u) { red[d] = red[d] + red[d + 2u]; }
    workgroupBarrier();
    if (d == 0u) {
      scores[ki] = (red[0] + red[1]) * scale;
    }
    workgroupBarrier();
  }

  // Softmax over scores[0..Lkv]
  var maxS = -1e30;
  for (var ki = d; ki < Lkv; ki = ki + 64u) {
    maxS = max(maxS, scores[ki]);
  }
  red[d] = maxS;
  workgroupBarrier();
  if (d < 32u) { red[d] = max(red[d], red[d + 32u]); }
  workgroupBarrier();
  if (d < 16u) { red[d] = max(red[d], red[d + 16u]); }
  workgroupBarrier();
  if (d < 8u) { red[d] = max(red[d], red[d + 8u]); }
  workgroupBarrier();
  if (d < 4u) { red[d] = max(red[d], red[d + 4u]); }
  workgroupBarrier();
  if (d < 2u) { red[d] = max(red[d], red[d + 2u]); }
  workgroupBarrier();
  let mVal = max(red[0], red[1]);
  workgroupBarrier();

  var sumE = 0.0;
  for (var ki = d; ki < Lkv; ki = ki + 64u) {
    let e = exp(scores[ki] - mVal);
    scores[ki] = e;
    sumE = sumE + e;
  }
  red[d] = sumE;
  workgroupBarrier();
  if (d < 32u) { red[d] = red[d] + red[d + 32u]; }
  workgroupBarrier();
  if (d < 16u) { red[d] = red[d] + red[d + 16u]; }
  workgroupBarrier();
  if (d < 8u) { red[d] = red[d] + red[d + 8u]; }
  workgroupBarrier();
  if (d < 4u) { red[d] = red[d] + red[d + 4u]; }
  workgroupBarrier();
  if (d < 2u) { red[d] = red[d] + red[d + 2u]; }
  workgroupBarrier();
  let invSum = 1.0 / max(red[0] + red[1], 1e-12);
  workgroupBarrier();

  if (inHead) {
    var acc = 0.0;
    for (var ki = 0u; ki < Lkv; ki = ki + 1u) {
      let w = scores[ki] * invSum;
      acc = fma(w, KV[vOff + ki * dModel + h * headDim + d], acc);
    }
    OUT[outOff + qi * dModel + h * headDim + d] = acc;
  }
}
`;

/** Plain dilated Depthwise Conv1d (no LayerNorm, supports large L > 65535) for StudioPolish24k WaveNet. */
export const WGSL_VC_DWCONV1D_PLAIN = /* wgsl */ `
struct U {
  p0: vec4<u32>, // L, C, k, dil
  p1: vec4<u32>, // padL, dwWOff, dwBOff, xOff
  p2: vec4<u32>, // outOff, 0, 0, 0
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P32: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let L = u.p0.x;
  let C = u.p0.y;
  let k = u.p0.z;
  let dil = i32(u.p0.w);
  let padL = i32(u.p1.x);
  let dwWOff = u.p1.y;
  let dwBOff = u.p1.z;
  let xOff = u.p1.w;
  let outOff = u.p2.x;

  let idx = gid.x + gid.y * 65535u * 256u;
  let total = L * C;
  if (idx >= total) { return; }

  let t = idx / C;
  let c = idx - t * C;
  var acc = P32[dwBOff + c];
  for (var ki = 0u; ki < k; ki = ki + 1u) {
    let st = i32(t) + i32(ki) * dil - padL;
    if (st >= 0 && u32(st) < L) {
      acc = fma(P32[dwWOff + ki * C + c], X[xOff + u32(st) * C + c], acc);
    }
  }
  OUT[outOff + idx] = acc;
}
`;

/** LayerNorm supporting D <= 1024 (needed for hc_xattn.q_ln where q_dim = 832). */
export const WGSL_VC_LN_WIDE = /* wgsl */ `
struct U {
  p0: vec4<u32>, // B, T, D, lnWOff
  p1: vec4<u32>, // lnBOff, epsBits, xOff, outOff
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P32: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

var<workgroup> buf: array<f32, 1024>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let T = u.p0.y;
  let D = u.p0.z;
  let lnWOff = u.p0.w;
  let lnBOff = u.p1.x;
  let epsBits = u.p1.y;
  let xOff = u.p1.z;
  let outOff = u.p1.w;

  let t = wg.x;
  let b = wg.y;
  let tx = lid.x;
  let base = (b * T + t) * D;

  var localSum = 0.0;
  for (var c = tx; c < D; c = c + 128u) {
    let v = X[xOff + base + c];
    buf[c] = v;
    localSum = localSum + v;
  }
  red[tx] = localSum;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride = stride >> 1u) {
    if (tx < stride) { red[tx] = red[tx] + red[tx + stride]; }
    workgroupBarrier();
  }
  let mean = red[0] / f32(D);
  workgroupBarrier();

  var localVar = 0.0;
  for (var c = tx; c < D; c = c + 128u) {
    let d = buf[c] - mean;
    localVar = fma(d, d, localVar);
  }
  red[tx] = localVar;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride = stride >> 1u) {
    if (tx < stride) { red[tx] = red[tx] + red[tx + stride]; }
    workgroupBarrier();
  }
  let eps = select(1e-5, bitcast<f32>(epsBits), epsBits != 0u);
  let invStd = inverseSqrt(red[0] / f32(D) + eps);
  for (var c = tx; c < D; c = c + 128u) {
    OUT[outOff + base + c] = (buf[c] - mean) * invStd * P32[lnWOff + c] + P32[lnBOff + c];
  }
}
`;

/**
 * Row-wise symmetric INT8 GEMM (`Q8` packed 4xi8/u32 + per-row f32 scale) with optional
 * fused ReLU + BatchNorm epilogue (`mode=0: plain`, `mode=1: relu+bn`, `mode=2: relu`).
 */
export const WGSL_GEMM_Q8W = /* wgsl */ `
struct U {
  p0: vec4<u32>, // M, N, K, K4
  p1: vec4<u32>, // xOff, wOff, sOff, bOff
  p2: vec4<u32>, // outOff, mode (0=plain, 1=relu+bn, 2=relu), bsOff, bshOff
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> Q8: array<u32>;
@group(0) @binding(2) var<storage, read> P32: array<f32>;
@group(0) @binding(3) var<storage, read> X: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;

var<workgroup> As: array<f32, 1024>; // 64 x 16
var<workgroup> Bs: array<f32, 1024>; // 64 x 16

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let M = u.p0.x;
  let N = u.p0.y;
  let K = u.p0.z;
  let K4 = u.p0.w;
  let xOff = u.p1.x;
  let wOff = u.p1.y;
  let sOff = u.p1.z;
  let bOff = u.p1.w;
  let outOff = u.p2.x;
  let mode = u.p2.y;
  let bsOff = u.p2.z;
  let bshOff = u.p2.w;

  let m0 = wg.y * 64u;
  let n0 = wg.x * 64u;
  let lx = lid.x;
  let ly = lid.y;
  let tid = ly * 16u + lx;

  var c0 = vec4<f32>(0.0);
  var c1 = vec4<f32>(0.0);
  var c2 = vec4<f32>(0.0);
  var c3 = vec4<f32>(0.0);

  for (var k0 = 0u; k0 < K; k0 = k0 + 16u) {
    for (var i = 0u; i < 4u; i = i + 1u) {
      let idx = tid * 4u + i;
      let r = idx >> 4u;
      let col = idx & 15u;
      let gm = m0 + r;
      let gk = k0 + col;
      var v = 0.0;
      if (gm < M && gk < K) {
        v = X[xOff + gm * K + gk];
      }
      As[idx] = v;
    }

    // Load 64 x 16 INT8 weights: exactly 1 u32 (4 weights) per thread across 256 threads
    let rB = tid >> 2u;
    let col4 = tid & 3u;
    let gnB = n0 + rB;
    let gk0 = k0 + col4 * 4u;
    let dst = rB * 16u + col4 * 4u;
    if (gnB < N && gk0 < K) {
      let wI32 = bitcast<i32>(Q8[wOff + gnB * K4 + (gk0 >> 2u)]);
      Bs[dst] = f32(extractBits(wI32, 0u, 8u));
      Bs[dst + 1u] = select(0.0, f32(extractBits(wI32, 8u, 8u)), gk0 + 1u < K);
      Bs[dst + 2u] = select(0.0, f32(extractBits(wI32, 16u, 8u)), gk0 + 2u < K);
      Bs[dst + 3u] = select(0.0, f32(extractBits(wI32, 24u, 8u)), gk0 + 3u < K);
    } else {
      Bs[dst] = 0.0;
      Bs[dst + 1u] = 0.0;
      Bs[dst + 2u] = 0.0;
      Bs[dst + 3u] = 0.0;
    }

    workgroupBarrier();

    let aBase = (ly * 4u) * 16u;
    let bBase = (lx * 4u) * 16u;
    for (var kk = 0u; kk < 16u; kk = kk + 1u) {
      let bVec = vec4<f32>(
        Bs[bBase + kk],
        Bs[bBase + 16u + kk],
        Bs[bBase + 32u + kk],
        Bs[bBase + 48u + kk],
      );
      c0 = fma(vec4<f32>(As[aBase + kk]), bVec, c0);
      c1 = fma(vec4<f32>(As[aBase + 16u + kk]), bVec, c1);
      c2 = fma(vec4<f32>(As[aBase + 32u + kk]), bVec, c2);
      c3 = fma(vec4<f32>(As[aBase + 48u + kk]), bVec, c3);
    }

    workgroupBarrier();
  }

  var rows = array<vec4<f32>, 4>(c0, c1, c2, c3);
  for (var im = 0u; im < 4u; im = im + 1u) {
    let gm = m0 + ly * 4u + im;
    if (gm >= M) { continue; }
    var accRow = rows[im];
    for (var in_ = 0u; in_ < 4u; in_ = in_ + 1u) {
      let gn = n0 + lx * 4u + in_;
      if (gn >= N) { continue; }
      var val = accRow[in_] * P32[sOff + gn] + P32[bOff + gn];
      if (mode == 1u) {
        val = max(val, 0.0) * P32[bsOff + gn] + P32[bshOff + gn];
      } else if (mode == 2u) {
        val = max(val, 0.0);
      }
      OUT[outOff + gm * N + gn] = val;
    }
  }
}
`;

/** 2D im2col over a frequency strip [f0 .. f0 + fStrip) on channels-last [Fin, T, Cin]. */
export const WGSL_ECAPA_IM2COL_2D = /* wgsl */ `
struct U {
  p0: vec4<u32>, // Fin, T, Cin, f0
  p1: vec4<u32>, // fStrip, sF, k (1 or 3), pad (0 or 1)
  p2: vec4<u32>, // xOff, outOff, 0, 0
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let Fin = u.p0.x;
  let T = u.p0.y;
  let Cin = u.p0.z;
  let f0 = u.p0.w;
  let fStrip = u.p1.x;
  let sF = u.p1.y;
  let k = u.p1.z;
  let pad = i32(u.p1.w);
  let xOff = u.p2.x;
  let outOff = u.p2.y;

  let k2 = k * k;
  let colDim = k2 * Cin;
  let total = fStrip * T * colDim;
  let idx = gid.x + gid.y * 65535u * 256u;
  if (idx >= total) { return; }

  let ft = idx / colDim;
  let rem = idx - ft * colDim;
  let df = ft / T;
  let t = ft - df * T;
  let ki = rem / Cin;
  let c = rem - ki * Cin;
  let kh = ki / k;
  let kw = ki - kh * k;

  let fOut = f0 + df;
  let sf = i32(fOut * sF) + i32(kh) - pad;
  let st = i32(t) + i32(kw) - pad;
  var v = 0.0;
  if (sf >= 0 && u32(sf) < Fin && st >= 0 && u32(st) < T) {
    v = X[xOff + (u32(sf) * T + u32(st)) * Cin + c];
  }
  OUT[outOff + idx] = v;
}
`;

/** Global spatial/temporal mean pooling over [M, C] -> OUT[C] for ECAPA2 SE blocks. */
export const WGSL_ECAPA_SE_POOL = /* wgsl */ `
struct U {
  p0: vec4<u32>, // M, C, xOff, outOff
  p1: vec4<u32>,
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let M = u.p0.x;
  let C = u.p0.y;
  let xOff = u.p0.z;
  let outOff = u.p0.w;
  let c = wg.x;
  let tx = lid.x;
  if (c >= C) { return; }

  var acc = 0.0;
  for (var m = tx; m < M; m = m + 256u) {
    acc = acc + X[xOff + m * C + c];
  }
  red[tx] = acc;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tx < stride) { red[tx] = red[tx] + red[tx + stride]; }
    workgroupBarrier();
  }
  if (tx == 0u) {
    OUT[outOff + c] = red[0] / f32(M);
  }
}
`;

/** SE channel gate + optional residual add: OUT[i] = X[i] * sigmoid(SE[c]) (+ SKIP[i]). */
export const WGSL_ECAPA_SE_MUL = /* wgsl */ `
struct U {
  p0: vec4<u32>, // total, C, addSkip (0/1), xOff
  p1: vec4<u32>, // seOff, skipOff, outOff, 0
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> SE: array<f32>;
@group(0) @binding(3) var<storage, read> SKIP: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-clamp(x, -60.0, 60.0)));
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = u.p0.x;
  let C = u.p0.y;
  let addSkip = u.p0.z;
  let xOff = u.p0.w;
  let seOff = u.p1.x;
  let skipOff = u.p1.y;
  let outOff = u.p1.z;

  let idx = gid.x + gid.y * 65535u * 256u;
  if (idx >= total) { return; }
  let c = idx % C;
  var v = X[xOff + idx] * sigmoid(SE[seOff + c]);
  if (addSkip != 0u) {
    v = v + SKIP[skipOff + idx];
  }
  OUT[outOff + idx] = v;
}
`;

/** ECAPA2 tail helper: mode 0=reshape [16,T,192]->[T,3072]; mode 1=Res2Net dilated k=3 im2col; mode 2=scatter chunk. */
export const WGSL_ECAPA_TAIL = /* wgsl */ `
struct U {
  p0: vec4<u32>, // mode, T, argA, argB
  p1: vec4<u32>, // offA, offB, offOut, argC
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let mode = u.p0.x;
  let T = u.p0.y;
  let argA = u.p0.z;
  let argB = u.p0.w;
  let offA = u.p1.x;
  let offB = u.p1.y;
  let offOut = u.p1.z;
  let argC = u.p1.w;

  let idx = gid.x + gid.y * 65535u * 256u;
  if (mode == 0u) {
    // Reshape [F=16, T, C=192] -> [T, 3072] with PyTorch channel-major [C, F] order: col = c*16 + f
    let F = argA;
    let C = argB;
    let D = F * C;
    if (idx >= T * D) { return; }
    let t = idx / D;
    let col = idx - t * D;
    let c = col / F;
    let f = col - c * F;
    OUT[offOut + idx] = A[offA + (f * T + t) * C + c];
  } else if (mode == 1u) {
    // Res2Net chunk slice + optional add B (prev chunk) + k=3, dil=2, pad=2 im2col -> [T, 3*W]
    // A = full [T, 1024], B = prev [T, 128], argA = W (128), argB = chunkOff (g*128), argC = addB (0/1)
    let W = argA;
    let chunkOff = argB;
    let addB = argC;
    let colDim = 3u * W;
    if (idx >= T * colDim) { return; }
    let t = idx / colDim;
    let rem = idx - t * colDim;
    let ki = rem / W;
    let c = rem - ki * W;
    let st = i32(t) + i32(ki) * 2 - 2;
    var v = 0.0;
    if (st >= 0 && u32(st) < T) {
      let ut = u32(st);
      v = A[offA + ut * 1024u + chunkOff + c];
      if (addB != 0u) {
        v = v + B[offB + ut * W + c];
      }
    }
    OUT[offOut + idx] = v;
  } else if (mode == 2u) {
    // Scatter chunk A[T, W] into OUT[T, 1024] at channel offset argB (or copy chunk 0 from A[T,1024] when argC==1)
    let W = argA;
    let chunkOff = argB;
    let fromFull = argC;
    if (idx >= T * W) { return; }
    let t = idx / W;
    let c = idx - t * W;
    if (fromFull != 0u) {
      OUT[offOut + t * 1024u + chunkOff + c] = A[offA + t * 1024u + chunkOff + c];
    } else {
      OUT[offOut + t * 1024u + chunkOff + c] = A[offA + t * W + c];
    }
  }
}
`;

/** Rectangular 2D im2col over a frequency strip [f0 .. f0 + fStrip) on `[Fin, T, Cin]` for ComplexBandRefiner24k. */
export const WGSL_VC_IM2COL_2D_RECT = /* wgsl */ `
struct U {
  p0: vec4<u32>, // Fin, T, Cin, f0
  p1: vec4<u32>, // fStrip, sF, kF, kT
  p2: vec4<u32>, // pF, pT, xOff, outOff
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let Fin = u.p0.x;
  let T = u.p0.y;
  let Cin = u.p0.z;
  let f0 = u.p0.w;
  let fStrip = u.p1.x;
  let sF = u.p1.y;
  let kF = u.p1.z;
  let kT = u.p1.w;
  let pF = i32(u.p2.x);
  let pT = i32(u.p2.y);
  let xOff = u.p2.z;
  let outOff = u.p2.w;

  let colDim = kF * kT * Cin;
  let total = fStrip * T * colDim;
  let idx = gid.x + gid.y * 65535u * 256u;
  if (idx >= total) { return; }

  let ft = idx / colDim;
  let rem = idx - ft * colDim;
  let df = ft / T;
  let t = ft - df * T;
  let ki = rem / Cin;
  let c = rem - ki * Cin;
  let kf = ki / kT;
  let kt = ki - kf * kT;

  let fOut = f0 + df;
  let sf = i32(fOut * sF) + i32(kf) - pF;
  let st = i32(t) + i32(kt) - pT;
  var v = 0.0;
  if (sf >= 0 && u32(sf) < Fin && st >= 0 && u32(st) < T) {
    v = X[xOff + (u32(sf) * T + u32(st)) * Cin + c];
  }
  OUT[outOff + idx] = v;
}
`;

/** Exact 2-pass per-group mean & invStd for GroupNorm on `[F, T, C]` (1 workgroup per group g). */
export const WGSL_VC_GN_STATS = /* wgsl */ `
struct U {
  p0: vec4<u32>, // FT (=F*T), C, G, xOff
  p1: vec4<u32>,
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> STATS: array<f32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let FT = u.p0.x;
  let C = u.p0.y;
  let G = u.p0.z;
  let xOff = u.p0.w;
  let g = wg.x;
  let tx = lid.x;
  if (g >= G) { return; }

  let Cg = C / G;
  let cStart = g * Cg;
  let total = FT * Cg;

  var s = 0.0;
  for (var i = tx; i < total; i = i + 256u) {
    let ft = i / Cg;
    let c = cStart + (i - ft * Cg);
    s = s + X[xOff + ft * C + c];
  }
  red[tx] = s;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tx < stride) { red[tx] = red[tx] + red[tx + stride]; }
    workgroupBarrier();
  }
  let mean = red[0] / f32(total);
  workgroupBarrier();

  var v2 = 0.0;
  for (var i = tx; i < total; i = i + 256u) {
    let ft = i / Cg;
    let c = cStart + (i - ft * Cg);
    let d = X[xOff + ft * C + c] - mean;
    v2 = fma(d, d, v2);
  }
  red[tx] = v2;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (tx < stride) { red[tx] = red[tx] + red[tx + stride]; }
    workgroupBarrier();
  }
  if (tx == 0u) {
    STATS[g * 2u] = mean;
    STATS[g * 2u + 1u] = inverseSqrt(red[0] / f32(total) + 1e-5);
  }
}
`;

/** Apply GroupNorm + optional FiLM + optional SiLU on `[F, T, C]` (binds P32, X, STATS, FILM, OUT). */
export const WGSL_VC_GN_APPLY = /* wgsl */ `
struct U {
  p0: vec4<u32>, // FT, C, G, gnWOff
  p1: vec4<u32>, // gnBOff, hasFilm (0/1), actSilu (0/1), xOff
  p2: vec4<u32>, // outOff, 0, 0, 0
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P32: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read> STATS: array<f32>;
@group(0) @binding(4) var<storage, read> FILM: array<f32>;
@group(0) @binding(5) var<storage, read_write> OUT: array<f32>;

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -60.0, 60.0)));
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let FT = u.p0.x;
  let C = u.p0.y;
  let G = u.p0.z;
  let gnWOff = u.p0.w;
  let gnBOff = u.p1.x;
  let hasFilm = u.p1.y;
  let actSilu = u.p1.z;
  let xOff = u.p1.w;
  let outOff = u.p2.x;

  let total = FT * C;
  let idx = gid.x + gid.y * 65535u * 256u;
  if (idx >= total) { return; }

  let c = idx % C;
  let Cg = C / G;
  let g = c / Cg;
  let mean = STATS[g * 2u];
  let invStd = STATS[g * 2u + 1u];

  var v = (X[xOff + idx] - mean) * invStd * P32[gnWOff + c] + P32[gnBOff + c];
  if (hasFilm != 0u) {
    let gam = FILM[c];
    let bet = FILM[C + c];
    v = v * (1.0 + 0.5 * tanh(clamp(gam, -20.0, 20.0))) + 0.5 * bet;
  }
  if (actSilu != 0u) {
    v = silu(v);
  }
  OUT[outOff + idx] = v;
}
`;

/** ComplexBandRefiner24k layout helpers on `[F, T, C]`: 0=F-bilinear upsample+concat, 1=F-mean-pool, 2=F-bcast-add. */
export const WGSL_VC_REF2D_OPS = /* wgsl */ `
struct U {
  p0: vec4<u32>, // mode, Fin, Fout, T
  p1: vec4<u32>, // Ca, Cb, 0, 0
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let mode = u.p0.x;
  let Fin = u.p0.y;
  let Fout = u.p0.z;
  let T = u.p0.w;
  let Ca = u.p1.x;
  let Cb = u.p1.y;
  let idx = gid.x + gid.y * 65535u * 256u;

  if (mode == 0u) {
    // Bilinear upsample A[Fin, T, Ca] -> [Fout, T, Ca] (align_corners=False) + concat B[Fout, T, Cb]
    let Ctot = Ca + Cb;
    let total = Fout * T * Ctot;
    if (idx >= total) { return; }
    let ft = idx / Ctot;
    let c = idx - ft * Ctot;
    let fOut = ft / T;
    let t = ft - fOut * T;
    if (c < Ca) {
      let src = max(0.0, (f32(fOut) + 0.5) * f32(Fin) / f32(Fout) - 0.5);
      let f0 = min(u32(floor(src)), Fin - 1u);
      let f1 = min(f0 + 1u, Fin - 1u);
      let frac = clamp(src - f32(f0), 0.0, 1.0);
      let v0 = A[(f0 * T + t) * Ca + c];
      let v1 = A[(f1 * T + t) * Ca + c];
      OUT[idx] = mix(v0, v1, frac);
    } else {
      OUT[idx] = B[(fOut * T + t) * Cb + (c - Ca)];
    }
  } else if (mode == 1u) {
    // Mean pool over F: A[Fin, T, Ca] -> OUT[T, Ca]
    let total = T * Ca;
    if (idx >= total) { return; }
    let t = idx / Ca;
    let c = idx - t * Ca;
    var acc = 0.0;
    for (var f = 0u; f < Fin; f = f + 1u) {
      acc = acc + A[(f * T + t) * Ca + c];
    }
    OUT[idx] = acc / f32(Fin);
  } else if (mode == 2u) {
    // Broadcast add B[T, Ca] onto A[Fin, T, Ca] -> OUT[Fin, T, Ca]
    let total = Fin * T * Ca;
    if (idx >= total) { return; }
    let ft = idx / Ca;
    let c = idx - ft * Ca;
    let t = ft % T;
    OUT[idx] = A[idx] + B[t * Ca + c];
  }
}
`;


