/**
 * WGSL compute shaders for `CHCV0008` (`WarmS1MaxW` + `RfmV3MaxW` + `SymVocosW`).
 *
 * Baseline path uses 100% core WGSL 1.0 (`unpack2x16float`, `<= 8 KB` workgroup storage,
 * `<= 256` threads/workgroup). When the hardware GPU exposes `shader-f16`, `WGSL_GEMM_F16_NATIVE`
 * activates automatically (halving shared-memory usage to 4 KB for higher SM occupancy with
 * native `bitcast<vec2<f16>>` loads and full `f32` accumulation).
 */

export const WGSL_GEMM_F16W = /* wgsl */ `
struct U {
  p0: vec4<u32>, // M, N, K, K2
  p1: vec4<u32>, // xOff, wOff, bOff, outOff
  p2: vec4<u32>, // mode (0=plain, 1=gelu, 2=res+gamma), gammaOff, 0, 0
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> W16: array<u32>;
@group(0) @binding(2) var<storage, read> P32: array<f32>;
@group(0) @binding(3) var<storage, read> X: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;

var<workgroup> As: array<f32, 1024>; // 64 x 16
var<workgroup> Bs: array<f32, 1024>; // 64 x 16

fn gelu_tanh(x: f32) -> f32 {
  let inner = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -20.0, 20.0);
  return 0.5 * x * (1.0 + tanh(inner));
}

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let M = u.p0.x;
  let N = u.p0.y;
  let K = u.p0.z;
  let K2 = u.p0.w;
  let xOff = u.p1.x;
  let wOff = u.p1.y;
  let bOff = u.p1.z;
  let outOff = u.p1.w;
  let mode = u.p2.x;
  let gammaOff = u.p2.y;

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

    for (var i = 0u; i < 2u; i = i + 1u) {
      let idx2 = tid * 2u + i;
      let r = idx2 >> 3u;
      let col2 = idx2 & 7u;
      let gn = n0 + r;
      let gk0 = k0 + col2 * 2u;
      let dst = r * 16u + col2 * 2u;
      if (gn < N && gk0 < K) {
        let pair = unpack2x16float(W16[wOff + gn * K2 + (gk0 >> 1u)]);
        Bs[dst] = pair.x;
        Bs[dst + 1u] = select(0.0, pair.y, gk0 + 1u < K);
      } else {
        Bs[dst] = 0.0;
        Bs[dst + 1u] = 0.0;
      }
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
      let val = accRow[in_] + P32[bOff + gn];
      let oIdx = outOff + gm * N + gn;
      if (mode == 1u) {
        OUT[oIdx] = gelu_tanh(val);
      } else if (mode == 2u) {
        OUT[oIdx] = OUT[oIdx] + val * P32[gammaOff + gn];
      } else {
        OUT[oIdx] = val;
      }
    }
  }
}
`;

export const WGSL_GEMM_F16_NATIVE = /* wgsl */ `
enable f16;

struct U {
  p0: vec4<u32>, // M, N, K, K2
  p1: vec4<u32>, // xOff, wOff, bOff, outOff
  p2: vec4<u32>, // mode (0=plain, 1=gelu, 2=res+gamma), gammaOff, 0, 0
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> W16: array<u32>;
@group(0) @binding(2) var<storage, read> P32: array<f32>;
@group(0) @binding(3) var<storage, read> X: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;

// Native f16 tiles halve shared memory (4 KB total -> higher GPU occupancy) with f32 accumulation.
var<workgroup> As: array<f16, 1024>; // 64 x 16
var<workgroup> Bs: array<f16, 1024>; // 64 x 16

fn gelu_tanh(x: f32) -> f32 {
  let inner = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -20.0, 20.0);
  return 0.5 * x * (1.0 + tanh(inner));
}

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let M = u.p0.x;
  let N = u.p0.y;
  let K = u.p0.z;
  let K2 = u.p0.w;
  let xOff = u.p1.x;
  let wOff = u.p1.y;
  let bOff = u.p1.z;
  let outOff = u.p1.w;
  let mode = u.p2.x;
  let gammaOff = u.p2.y;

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
      var v: f16 = 0.0h;
      if (gm < M && gk < K) {
        v = f16(X[xOff + gm * K + gk]);
      }
      As[idx] = v;
    }

    for (var i = 0u; i < 2u; i = i + 1u) {
      let idx2 = tid * 2u + i;
      let r = idx2 >> 3u;
      let col2 = idx2 & 7u;
      let gn = n0 + r;
      let gk0 = k0 + col2 * 2u;
      let dst = r * 16u + col2 * 2u;
      if (gn < N && gk0 < K) {
        let pair = bitcast<vec2<f16>>(W16[wOff + gn * K2 + (gk0 >> 1u)]);
        Bs[dst] = pair.x;
        Bs[dst + 1u] = select(0.0h, pair.y, gk0 + 1u < K);
      } else {
        Bs[dst] = 0.0h;
        Bs[dst + 1u] = 0.0h;
      }
    }

    workgroupBarrier();

    let aBase = (ly * 4u) * 16u;
    let bBase = (lx * 4u) * 16u;
    for (var kk = 0u; kk < 16u; kk = kk + 1u) {
      let bVec = vec4<f32>(
        f32(Bs[bBase + kk]),
        f32(Bs[bBase + 16u + kk]),
        f32(Bs[bBase + 32u + kk]),
        f32(Bs[bBase + 48u + kk]),
      );
      c0 = fma(vec4<f32>(f32(As[aBase + kk])), bVec, c0);
      c1 = fma(vec4<f32>(f32(As[aBase + 16u + kk])), bVec, c1);
      c2 = fma(vec4<f32>(f32(As[aBase + 32u + kk])), bVec, c2);
      c3 = fma(vec4<f32>(f32(As[aBase + 48u + kk])), bVec, c3);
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
      let val = accRow[in_] + P32[bOff + gn];
      let oIdx = outOff + gm * N + gn;
      if (mode == 1u) {
        OUT[oIdx] = gelu_tanh(val);
      } else if (mode == 2u) {
        OUT[oIdx] = OUT[oIdx] + val * P32[gammaOff + gn];
      } else {
        OUT[oIdx] = val;
      }
    }
  }
}
`;

export const WGSL_IM2COL_1D = /* wgsl */ `
struct U {
  p0: vec4<u32>, // B, tIn, inCh, k
  p1: vec4<u32>, // padL, xOff, outOff, tOut (0 -> tIn)
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let B = u.p0.x;
  let tIn = u.p0.y;
  let inCh = u.p0.z;
  let k = u.p0.w;
  let padL = i32(u.p1.x);
  let xOff = u.p1.y;
  let outOff = u.p1.z;
  let tOut = select(u.p1.w, tIn, u.p1.w == 0u);

  let colDim = k * inCh;
  let total = B * tOut * colDim;
  let idx = gid.x;
  if (idx >= total) { return; }

  let bt = idx / colDim;
  let rem = idx - bt * colDim;
  let b = bt / tOut;
  let t = bt - b * tOut;
  let ki = rem / inCh;
  let c = rem - ki * inCh;

  let srcT = i32(t) + i32(ki) - padL;
  var v = 0.0;
  if (srcT >= 0 && u32(srcT) < tIn) {
    v = X[xOff + (b * tIn + u32(srcT)) * inCh + c];
  }
  OUT[outOff + idx] = v;
}
`;

// Shared-memory tiled Conv2d for stem2d (kh, kw <= 5): caches input tile [kh, 16 + kw - 1]
// once per input channel across all 128 threads (up to 25x global memory reduction).
export const WGSL_CONV2D_CFT = /* wgsl */ `
struct U {
  p0: vec4<u32>, // B, Cin, Cout, H
  p1: vec4<u32>, // T, kh, kw, actSilu
  p2: vec4<u32>, // wOff, bOff, xOff, outOff
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P32: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

var<workgroup> xTile: array<f32, 128>; // max 5 x 20 = 100 <= 128

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -60.0, 60.0)));
}

@compute @workgroup_size(16, 8, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let B = u.p0.x;
  let Cin = u.p0.y;
  let Cout = u.p0.z;
  let H = u.p0.w;
  let T = u.p1.x;
  let kh = u.p1.y;
  let kw = u.p1.z;
  let actSilu = u.p1.w;
  let wOff = u.p2.x;
  let bOff = u.p2.y;
  let xOff = u.p2.z;
  let outOff = u.p2.w;

  let lx = lid.x;
  let ly = lid.y;
  let tid = ly * 16u + lx;
  let t = wg.x * 16u + lx;
  let oc0 = (wg.y * 8u + ly) * 4u;
  let b = wg.z / H;
  let f = wg.z - b * H;
  let isValid = (t < T && oc0 < Cout && b < B);

  let ph = i32(kh >> 1u);
  let pw = i32(kw >> 1u);
  let tw = 16u + kw - 1u;
  let tileLen = kh * tw;
  let t0 = i32(wg.x * 16u) - pw;
  let plane = H * T;
  let kSize = kh * kw;
  let ocStride = Cin * kSize;

  let oc1 = oc0 + 1u;
  let oc2 = oc0 + 2u;
  let oc3 = oc0 + 3u;
  var a0 = select(0.0, P32[bOff + oc0], isValid);
  var a1 = select(0.0, P32[bOff + oc1], isValid && oc1 < Cout);
  var a2 = select(0.0, P32[bOff + oc2], isValid && oc2 < Cout);
  var a3 = select(0.0, P32[bOff + oc3], isValid && oc3 < Cout);

  let xBatchOff = xOff + b * Cin * plane;
  for (var ic = 0u; ic < Cin; ic = ic + 1u) {
    let xIcOff = xBatchOff + ic * plane;
    if (tid < tileLen) {
      let dh = tid / tw;
      let dw = tid - dh * tw;
      let sf = i32(f) + i32(dh) - ph;
      let st = t0 + i32(dw);
      var xv = 0.0;
      if (b < B && sf >= 0 && u32(sf) < H && st >= 0 && u32(st) < T) {
        xv = X[xIcOff + u32(sf) * T + u32(st)];
      }
      xTile[tid] = xv;
    }
    workgroupBarrier();

    if (isValid) {
      let wIc = ic * kSize;
      for (var dh = 0u; dh < kh; dh = dh + 1u) {
        let tileRow = dh * tw + lx;
        let wRow = wIc + dh * kw;
        for (var dw = 0u; dw < kw; dw = dw + 1u) {
          let xv = xTile[tileRow + dw];
          let wIdx = wRow + dw;
          a0 = fma(P32[wOff + oc0 * ocStride + wIdx], xv, a0);
          if (oc1 < Cout) { a1 = fma(P32[wOff + oc1 * ocStride + wIdx], xv, a1); }
          if (oc2 < Cout) { a2 = fma(P32[wOff + oc2 * ocStride + wIdx], xv, a2); }
          if (oc3 < Cout) { a3 = fma(P32[wOff + oc3 * ocStride + wIdx], xv, a3); }
        }
      }
    }
    workgroupBarrier();
  }

  if (isValid) {
    let oBase = outOff + b * Cout * plane + f * T + t;
    if (actSilu != 0u) {
      a0 = silu(a0);
      a1 = silu(a1);
      a2 = silu(a2);
      a3 = silu(a3);
    }
    OUT[oBase + oc0 * plane] = a0;
    if (oc1 < Cout) { OUT[oBase + oc1 * plane] = a1; }
    if (oc2 < Cout) { OUT[oBase + oc2 * plane] = a2; }
    if (oc3 < Cout) { OUT[oBase + oc3 * plane] = a3; }
  }
}
`;

export const WGSL_DWCONV1D_LN_ADALN = /* wgsl */ `
struct U {
  p0: vec4<u32>, // B, T, D, k
  p1: vec4<u32>, // dil, padL, dwWOff, dwBOff
  p2: vec4<u32>, // lnWOff, lnBOff, tmodOff (0xFFFFFFFF=none), xOff
  p3: vec4<u32>, // outOff, 0, 0, 0
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P32: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

var<workgroup> buf: array<f32, 512>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let T = u.p0.y;
  let D = u.p0.z;
  let k = u.p0.w;
  let dil = i32(u.p1.x);
  let padL = i32(u.p1.y);
  let dwWOff = u.p1.z;
  let dwBOff = u.p1.w;
  let lnWOff = u.p2.x;
  let lnBOff = u.p2.y;
  let tmodOff = u.p2.z;
  let xOff = u.p2.w;
  let outOff = u.p3.x;

  let t = wg.x;
  let b = wg.y;
  let tx = lid.x;

  var localSum = 0.0;
  for (var c = tx; c < D; c = c + 128u) {
    var acc = P32[dwBOff + c];
    for (var ki = 0u; ki < k; ki = ki + 1u) {
      let st = i32(t) + i32(ki) * dil - padL;
      if (st >= 0 && u32(st) < T) {
        acc = fma(P32[dwWOff + ki * D + c], X[xOff + (b * T + u32(st)) * D + c], acc);
      }
    }
    buf[c] = acc;
    localSum = localSum + acc;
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
  let invStd = inverseSqrt(red[0] / f32(D) + 1e-6);

  let oBase = outOff + (b * T + t) * D;
  let hasTmod = (tmodOff != 0xFFFFFFFFu);
  for (var c = tx; c < D; c = c + 128u) {
    var v = (buf[c] - mean) * invStd * P32[lnWOff + c] + P32[lnBOff + c];
    if (hasTmod) {
      v = v * (1.0 + P32[tmodOff + c]) + P32[tmodOff + D + c];
    }
    OUT[oBase + c] = v;
  }
}
`;

export const WGSL_LN_ADALN_1D = /* wgsl */ `
struct U {
  p0: vec4<u32>, // B, T, D, lnWOff
  p1: vec4<u32>, // lnBOff, tmodOff (0xFFFFFFFF=none), xOff, outOff
  p2: vec4<u32>, // epsBits (0 -> 1e-6), 0, 0, 0
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P32: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

var<workgroup> buf: array<f32, 512>;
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
  let tmodOff = u.p1.y;
  let xOff = u.p1.z;
  let outOff = u.p1.w;
  let eps = select(bitcast<f32>(u.p2.x), 1e-6, u.p2.x == 0u);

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
  let invStd = inverseSqrt(red[0] / f32(D) + eps);

  let hasTmod = (tmodOff != 0xFFFFFFFFu);
  for (var c = tx; c < D; c = c + 128u) {
    var v = (buf[c] - mean) * invStd * P32[lnWOff + c] + P32[lnBOff + c];
    if (hasTmod) {
      v = v * (1.0 + P32[tmodOff + c]) + P32[tmodOff + D + c];
    }
    OUT[outOff + base + c] = v;
  }
}
`;

export const WGSL_GRU_SEQ_FUSED = /* wgsl */ `
struct U {
  p0: vec4<u32>, // B, T, H, H2
  p1: vec4<u32>, // giFOff, giBOff, whhFOff, whhBOff
  p2: vec4<u32>, // bhhFOff, bhhBOff, outOff, addRes
  p3: vec4<u32>, // uniDir (0=bidirectional 2*H, 1=unidirectional H), 0, 0, 0
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> W16: array<u32>;
@group(0) @binding(2) var<storage, read> P32: array<f32>;
@group(0) @binding(3) var<storage, read> GI: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;

var<workgroup> st: array<f32, 256>;

fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-clamp(x, -60.0, 60.0)));
}

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lidVec: vec3<u32>,
) {
  let T = u.p0.y;
  let H = u.p0.z;
  let H2 = u.p0.w;
  let dir = wg.x; // 0 = forward, 1 = backward
  let b = wg.y;
  let lid = lidVec.x;

  let giOff = select(u.p1.x, u.p1.y, dir == 1u);
  let whhOff = select(u.p1.z, u.p1.w, dir == 1u);
  let bhhOff = select(u.p2.x, u.p2.y, dir == 1u);
  let outOff = u.p2.z;
  let addRes = u.p2.w;
  let uniDir = u.p3.x;
  let uniRev = u.p3.y;

  st[lid] = 0.0;
  workgroupBarrier();

  let rowR = whhOff + lid * H2;
  let rowZ = whhOff + (H + lid) * H2;
  let rowN = whhOff + (2u * H + lid) * H2;
  var br = 0.0;
  var bz = 0.0;
  var bn = 0.0;
  if (lid < H) {
    br = P32[bhhOff + lid];
    bz = P32[bhhOff + H + lid];
    bn = P32[bhhOff + 2u * H + lid];
  }
  let dim = select(2u * H, H, uniDir != 0u);
  let dirOff = select(dir * H, 0u, uniDir != 0u);
  let isRev = (dir == 1u) || (uniDir != 0u && uniRev != 0u);
  let H2Pair = H2 & ~1u;

  for (var step = 0u; step < T; step = step + 1u) {
    let t = select(step, T - 1u - step, isRev);
    var newSt = 0.0;
    if (lid < H) {
      var ghR = br;
      var ghZ = bz;
      var ghN = bn;
      var c2 = 0u;
      for (; c2 < H2Pair; c2 = c2 + 2u) {
        let c = c2 * 2u;
        let s0 = st[c];
        let s1 = st[c + 1u];
        let s2 = st[c + 2u];
        let s3 = select(0.0, st[c + 3u], c + 3u < H);
        let pr0 = unpack2x16float(W16[rowR + c2]);
        let pr1 = unpack2x16float(W16[rowR + c2 + 1u]);
        let pz0 = unpack2x16float(W16[rowZ + c2]);
        let pz1 = unpack2x16float(W16[rowZ + c2 + 1u]);
        let pn0 = unpack2x16float(W16[rowN + c2]);
        let pn1 = unpack2x16float(W16[rowN + c2 + 1u]);
        ghR = fma(pr0.x, s0, fma(pr0.y, s1, fma(pr1.x, s2, fma(pr1.y, s3, ghR))));
        ghZ = fma(pz0.x, s0, fma(pz0.y, s1, fma(pz1.x, s2, fma(pz1.y, s3, ghZ))));
        ghN = fma(pn0.x, s0, fma(pn0.y, s1, fma(pn1.x, s2, fma(pn1.y, s3, ghN))));
      }
      if (c2 < H2) {
        let c = c2 * 2u;
        let s0 = st[c];
        let s1 = select(0.0, st[c + 1u], c + 1u < H);
        let pr = unpack2x16float(W16[rowR + c2]);
        let pz = unpack2x16float(W16[rowZ + c2]);
        let pn = unpack2x16float(W16[rowN + c2]);
        ghR = fma(pr.x, s0, fma(pr.y, s1, ghR));
        ghZ = fma(pz.x, s0, fma(pz.y, s1, ghZ));
        ghN = fma(pn.x, s0, fma(pn.y, s1, ghN));
      }
      let giBase = giOff + (b * T + t) * (3u * H);
      let rr = sigmoid(GI[giBase + lid] + ghR);
      let zz = sigmoid(GI[giBase + H + lid] + ghZ);
      let nn = tanh(clamp(GI[giBase + 2u * H + lid] + rr * ghN, -20.0, 20.0));
      newSt = (1.0 - zz) * nn + zz * st[lid];
    }
    workgroupBarrier();
    if (lid < H) {
      st[lid] = newSt;
      let dst = outOff + (b * T + t) * dim + dirOff + lid;
      if (addRes != 0u) {
        OUT[dst] = OUT[dst] + newSt;
      } else {
        OUT[dst] = newSt;
      }
    }
    workgroupBarrier();
  }
}
`;

export const WGSL_RFM_AUX = /* wgsl */ `
struct U {
  p0: vec4<u32>,
  p1: vec4<u32>,
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> P32: array<f32>;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> C: array<f32>;
@group(0) @binding(5) var<storage, read_write> OUT0: array<f32>;
@group(0) @binding(6) var<storage, read_write> OUT1: array<f32>;

// S1-V9 / WarmNonCausalS1Max residual mel output:
// OUT0 = clamp(max(melRaw, -12.5) + 4.0 * baseDelta (+ 4.0 * symDelta) (+ emoMelBias), -12.5, 5.0)
@compute @workgroup_size(256, 1, 1)
fn s1_mel_delta(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = u.p0.x;
  let hasSym = u.p0.y;
  let biasOff = u.p0.z;
  let idx = gid.x;
  if (idx >= total) { return; }
  var d = 4.0 * B[idx];
  if (hasSym != 0u) {
    d = d + 4.0 * C[idx];
  }
  if (biasOff != 0xffffffffu) {
    d = d + P32[biasOff + (idx % 100u)];
  }
  OUT0[idx] = clamp(max(A[idx], -12.5) + d, -12.5, 5.0);
}

// Add replicate-padded backward GRU output scaled by bwd_gamma onto h [tH, d] in-place.
// A = gb1 [tLen, d], P32[gammaOff..], OUT0 = h [tH, d].
@compute @workgroup_size(256, 1, 1)
fn s1_add_bwd_gamma(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tH = u.p0.x;
  let tLen = u.p0.y;
  let d = u.p0.z;
  let gammaOff = u.p0.w;
  let total = tH * d;
  let idx = gid.x;
  if (idx >= total) { return; }
  let t = idx / d;
  let c = idx - t * d;
  let tSrc = min(t, tLen - 1u);
  OUT0[idx] = OUT0[idx] + A[tSrc * d + c] * P32[gammaOff + c];
}

// Apply per-channel affine FiLM in-place: OUT0[t, c] = OUT0[t, c] * (1 + P32[off + c]) + P32[off + d + c].
@compute @workgroup_size(256, 1, 1)
fn s1_apply_film(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tH = u.p0.x;
  let d = u.p0.y;
  let filmOff = u.p0.z;
  let total = tH * d;
  let idx = gid.x;
  if (idx >= total) { return; }
  let c = idx % d;
  OUT0[idx] = OUT0[idx] * (1.0 + P32[filmOff + c]) + P32[filmOff + d + c];
}

// Apply 100x100 M_dct -> OUT0 (yDct) and L_env -> OUT1 (envMel, clamped [-12.5, 5.0]).
@compute @workgroup_size(256, 1, 1)
fn s1_dct_and_env(@builtin(global_invocation_id) gid: vec3<u32>) {
  let T = u.p0.x;
  let mDctOff = u.p0.y;
  let lEnvOff = u.p0.z;
  let total = T * 100u;
  let idx = gid.x;
  if (idx >= total) { return; }
  let t = idx / 100u;
  let i = idx - t * 100u;
  let xBase = t * 100u;
  let mRow = mDctOff + i * 100u;
  let eRow = lEnvOff + i * 100u;
  var accD = 0.0;
  var accE = 0.0;
  for (var j = 0u; j < 100u; j = j + 1u) {
    let xv = A[xBase + j];
    accD = fma(P32[mRow + j], xv, accD);
    accE = fma(P32[eRow + j], xv, accE);
  }
  OUT0[idx] = accD;
  OUT1[idx] = clamp(accE, -12.5, 5.0);
}

// Apply temporal dt_sharp to yDct (A) -> m_s1_sh (OUT0).
@compute @workgroup_size(256, 1, 1)
fn s1_dt_sharp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let T = u.p0.x;
  let dtSharp = bitcast<f32>(u.p0.y);
  let total = T * 100u;
  let idx = gid.x;
  if (idx >= total) { return; }
  let t = idx / 100u;
  let m = idx - t * 100u;
  let v = A[idx];
  if (dtSharp > 0.0) {
    let pt = select(t - 1u, 0u, t == 0u);
    OUT0[idx] = clamp(v + dtSharp * (v - A[pt * 100u + m]), -12.5, 5.0);
  } else {
    OUT0[idx] = clamp(v, -12.5, 5.0);
  }
}

// Pack RFM cond_in [T, 100 + nHi + 4 + 3*nLo] from GPU-resident envMel (A), mS1 (B), harm3 (C).
// Writes env_n, hi_n, and harm3 slices; f0 slice is filled by pack_cond_f0.
@compute @workgroup_size(256, 1, 1)
fn pack_cond_mels_harm(@builtin(global_invocation_id) gid: vec3<u32>) {
  let T = u.p0.x;
  let nLo = u.p0.y;
  let nHi = u.p0.z;
  let cIn = 100u + nHi + 4u + 3u * nLo;
  let total = T * cIn;
  let idx = gid.x;
  if (idx >= total) { return; }
  let t = idx / cIn;
  let col = idx - t * cIn;
  if (col < 100u) {
    OUT0[idx] = (A[t * 100u + col] + 4.5) * 0.25;
  } else if (col < 100u + nHi) {
    let h = col - 100u;
    OUT0[idx] = (B[t * 100u + nLo + h] + 4.5) * 0.25;
  } else if (col >= 100u + nHi + 4u) {
    let k = col - (100u + nHi + 4u);
    OUT0[idx] = C[t * 3u * nLo + k];
  }
}

// Fill the 4 f0_vec columns of cond_in (OUT0) from A = f0Vec [T, 4].
@compute @workgroup_size(256, 1, 1)
fn pack_cond_f0(@builtin(global_invocation_id) gid: vec3<u32>) {
  let T = u.p0.x;
  let nLo = u.p0.y;
  let nHi = u.p0.z;
  let cIn = 100u + nHi + 4u + 3u * nLo;
  let total = T * 4u;
  let idx = gid.x;
  if (idx >= total) { return; }
  let t = idx >> 2u;
  let k = idx & 3u;
  OUT0[t * cIn + 100u + nHi + k] = A[idx];
}

// Build stem2d input [Batch, 3, nLo, T] from A=r [T, nLo] and B=harm3 [T, 3*nLo].
@compute @workgroup_size(256, 1, 1)
fn pack_stem_in(@builtin(global_invocation_id) gid: vec3<u32>) {
  let Batch = u.p0.x;
  let T = u.p0.y;
  let nLo = u.p0.z;
  let plane = nLo * T;
  let total = Batch * 3u * plane;
  let idx = gid.x;
  if (idx >= total) { return; }

  let b = idx / (3u * plane);
  let rem = idx - b * 3u * plane;
  let ch = rem / plane;
  let rem2 = rem - ch * plane;
  let f = rem2 / T;
  let t = rem2 - f * T;

  var v = 0.0;
  if (ch == 0u) {
    v = A[t * nLo + f];
  } else if (b == 0u) {
    v = B[t * 3u * nLo + (ch - 1u) * nLo + f];
  }
  OUT0[idx] = v;
}

// Build vel_in input [Batch, T, 5*nLo + dim] from A=s2 [Batch, 4, nLo, T], B=r [T, nLo], C=hCond [T, dim], P32[nullCondOff].
@compute @workgroup_size(256, 1, 1)
fn pack_vel_in(@builtin(global_invocation_id) gid: vec3<u32>) {
  let Batch = u.p0.x;
  let T = u.p0.y;
  let nLo = u.p0.z;
  let dim = u.p0.w;
  let nullCondOff = u.p1.x;
  let vCin = 5u * nLo + dim;
  let total = Batch * T * vCin;
  let idx = gid.x;
  if (idx >= total) { return; }

  let bt = idx / vCin;
  let col = idx - bt * vCin;
  let b = bt / T;
  let t = bt - b * T;
  let plane = nLo * T;

  var v = 0.0;
  if (col < 4u * nLo) {
    let ch = col / nLo;
    let f = col - ch * nLo;
    v = A[(b * 4u + ch) * plane + f * T + t];
  } else if (col < 5u * nLo) {
    let f = col - 4u * nLo;
    v = B[t * nLo + f];
  } else {
    let c = col - 5u * nLo;
    if (b == 0u) {
      v = C[t * dim + c];
    } else {
      v = P32[nullCondOff + c];
    }
  }
  OUT0[idx] = v;
}

// CFG velocity combine + Heun/Euler ODE update.
@compute @workgroup_size(256, 1, 1)
fn cfg_heun_update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nEl = u.p0.x;
  let useCfg = u.p0.y;
  let mode = u.p0.z;
  let dt = bitcast<f32>(u.p1.x);
  let cfg = bitcast<f32>(u.p1.y);
  let k = gid.x;
  if (k >= nEl) { return; }

  let vc = A[k];
  var v = vc;
  if (useCfg != 0u) {
    let vu = A[nEl + k];
    v = vu + cfg * (vc - vu);
  }
  if (mode == 0u) {
    OUT0[k] = v;
    OUT1[k] = B[k] + dt * v;
  } else if (mode == 1u) {
    OUT1[k] = OUT1[k] + 0.5 * dt * (C[k] + v);
  } else {
    OUT1[k] = OUT1[k] + dt * v;
  }
}

// Compute final low-band Mel clamp(max(env, -12.5) + r, -12.5, 5.0) and merge with m_s1_sh
// including the 4-bin linear crossfade seam (0.75 -> 0.25) matching cavity_v8.rs.
@compute @workgroup_size(256, 1, 1)
fn merge_final_mel(@builtin(global_invocation_id) gid: vec3<u32>) {
  let T = u.p0.x;
  let nLo = u.p0.y;
  let dtSharp = bitcast<f32>(u.p0.z);
  let nMels = 100u;
  let total = T * nMels;
  let idx = gid.x;
  if (idx >= total) { return; }

  let t = idx / nMels;
  let f = idx - t * nMels;
  let hiVal = C[idx];
  if (f >= nLo) {
    OUT0[idx] = hiVal;
    return;
  }
  let curLo = clamp(max(B[idx], -12.5) + A[t * nLo + f], -12.5, 5.0);
  var loVal = curLo;
  if (t > 0u && dtSharp > 0.0) {
    let prevLo = clamp(max(B[(t - 1u) * nMels + f], -12.5) + A[(t - 1u) * nLo + f], -12.5, 5.0);
    loVal = clamp(curLo + dtSharp * (curLo - prevLo), -12.5, 5.0);
  }
  if (u.p0.w != 0u) {
    let wLo = OUT1[2u * t];
    let wHi = OUT1[2u * t + 1u];
    let rf = clamp((f32(f) - 16.0) / 12.0, 0.0, 1.0);
    let a = clamp((1.0 - rf) * wLo + rf * wHi, 0.0, 1.0);
    loVal = loVal + a * (hiVal - loVal);
  }
  if (f + 4u >= nLo) {
    let k = f - (nLo - 4u);
    let alpha = 0.75 - 0.5 * f32(k) / 3.0;
    OUT0[idx] = alpha * loVal + (1.0 - alpha) * hiVal;
  } else {
    OUT0[idx] = loVal;
  }
}

// Pass 1 of acoustic Mel de-fogging (matching cavity_v8.rs::apply_mel_defog):
// compute per-frame max over 100 Mel bins from A [T, 100] -> OUT0 [T].
@compute @workgroup_size(256, 1, 1)
fn defog_frame_max(@builtin(global_invocation_id) gid: vec3<u32>) {
  let T = u.p0.x;
  let t = gid.x;
  if (t >= T) { return; }
  let base = t * 100u;
  var fm = A[base];
  for (var f = 1u; f < 100u; f = f + 1u) {
    fm = max(fm, A[base + f]);
  }
  OUT0[t] = fm;
}

// Pass 2 of acoustic Mel de-fogging: per-bin active mean over frames where B[t] > -6.5 -> OUT0 [100].
@compute @workgroup_size(128, 1, 1)
fn defog_bin_mean(@builtin(global_invocation_id) gid: vec3<u32>) {
  let T = u.p0.x;
  let f = gid.x;
  if (f >= 100u) { return; }
  var sumAct = 0.0;
  var cntAct = 0u;
  var sumAll = 0.0;
  for (var t = 0u; t < T; t = t + 1u) {
    let v = A[t * 100u + f];
    sumAll = sumAll + v;
    if (B[t] > -6.5) {
      sumAct = sumAct + v;
      cntAct = cntAct + 1u;
    }
  }
  if (cntAct > 0u) {
    OUT0[f] = sumAct / f32(cntAct);
  } else {
    OUT0[f] = sumAll / f32(max(T, 1u));
  }
}

// Pass 3 of acoustic Mel de-fogging (anti-plastic Pareto point: zero frequency smoothing,
// temporal contrast 1.03x, mild valley clearing 1.10x below fmax-0.95, soft silence gate,
// and light deep-valley fog subtraction -> OUT0 [T, 100]).
@compute @workgroup_size(64, 1, 1)
fn defog_mel_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
  let T = u.p0.x;
  let t = gid.x;
  if (t >= T) { return; }
  let base = t * 100u;
  var tmp: array<f32, 100>;
  var fmax0 = -1.0e30;
  for (var f = 0u; f < 100u; f = f + 1u) {
    let m = B[f];
    let v = m + 1.03 * (A[base + f] - m);
    tmp[f] = v;
    fmax0 = max(fmax0, v);
  }
  let refV = fmax0 - 0.95;
  var fmax1 = -1.0e30;
  for (var f = 0u; f < 100u; f = f + 1u) {
    let x = tmp[f];
    let v = select(x, refV + 1.10 * (x - refV), x < refV);
    tmp[f] = v;
    fmax1 = max(fmax1, v);
  }
  let silArg = clamp((-2.6 - fmax1) * 1.5, -30.0, 30.0);
  let sil = 2.8 / (1.0 + exp(-silArg));
  for (var f = 0u; f < 100u; f = f + 1u) {
    let x = tmp[f];
    let flArg = clamp((-3.5 - x) * 1.2, -30.0, 30.0);
    let fl = 0.9 / (1.0 + exp(-flArg));
    OUT0[base + f] = clamp(x - sil - fl, -12.5, 5.0);
  }
}
`;

/**
 * GPU-side LoRA weight folding for `CHCL0003`:
 * `OUT_W16[wOff + r * k2 + j] = pack2x16float(unpack2x16float(BASE_W16[...]) + B[r, :] @ A[:, 2j..2j+1])`.
 * Runs in < 2 ms on GPU instead of ~1.5 s on JS CPU + 74 MB PCIe re-upload.
 */
export const WGSL_FOLD_LORA_W16 = /* wgsl */ `
struct U {
  p0: vec4<u32>, // rows, cols, k2, rank
  p1: vec4<u32>, // wOff, aOff, bOff, 0
  p2: vec4<u32>,
  p3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> BASE_W16: array<u32>;
@group(0) @binding(2) var<storage, read> LORA: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT_W16: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let rows = u.p0.x;
  let cols = u.p0.y;
  let k2 = u.p0.z;
  let rank = u.p0.w;
  let j = gid.x;
  let r = gid.y;
  if (j >= k2 || r >= rows) { return; }

  let wOff = u.p1.x;
  let aOff = u.p1.y;
  let bOff = u.p1.z;
  let idx = wOff + r * k2 + j;
  let base = unpack2x16float(BASE_W16[idx]);

  let c0 = j * 2u;
  let hasC1 = (c0 + 1u) < cols;
  let bRow = bOff + r * rank;
  var d0 = 0.0;
  var d1 = 0.0;
  for (var k = 0u; k < rank; k = k + 1u) {
    let bv = LORA[bRow + k];
    let aRow = aOff + k * cols;
    d0 = fma(bv, LORA[aRow + c0], d0);
    if (hasC1) {
      d1 = fma(bv, LORA[aRow + c0 + 1u], d1);
    }
  }
  let v0 = base.x + d0;
  let v1 = select(base.y, base.y + d1, hasC1);
  OUT_W16[idx] = pack2x16float(vec2<f32>(v0, v1));
}
`;
