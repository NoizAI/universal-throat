/**
 * Geometry processing utilities for real medical CT meshes (BodyParts3D GLB):
 * - Vertex-welded Loop Subdivision (smoothly refines coarse 276-vert CT tongue / hyoid / glands
 *   into silky 8k+ triangle organic surfaces without faceting)
 * - Automatic cylindrical / anatomical UV generation for UV-less CT meshes
 * - Local Laplacian concavity & bottom-shadow Vertex Ambient Occlusion baking
 */
import * as THREE from "three";

/** Weld coincident vertices within quantization grid so Loop subdivision keeps water-tight seams. */
function weldGeometry(geom: THREE.BufferGeometry, eps = 1e-4): { verts: Float32Array; indices: Uint32Array } {
  const pos = geom.getAttribute("position") as THREE.BufferAttribute;
  const srcIdx = geom.getIndex();
  const inv = 1 / eps;
  const map = new Map<string, number>();
  const verts: number[] = [];
  const remap = new Uint32Array(pos.count);

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const key = `${Math.round(x * inv)},${Math.round(y * inv)},${Math.round(z * inv)}`;
    let ni = map.get(key);
    if (ni === undefined) {
      ni = verts.length / 3;
      map.set(key, ni);
      verts.push(x, y, z);
    }
    remap[i] = ni;
  }

  const outIdx: number[] = [];
  const triCount = srcIdx ? srcIdx.count / 3 : pos.count / 3;
  for (let t = 0; t < triCount; t++) {
    const a = remap[srcIdx ? srcIdx.getX(t * 3) : t * 3];
    const b = remap[srcIdx ? srcIdx.getX(t * 3 + 1) : t * 3 + 1];
    const c = remap[srcIdx ? srcIdx.getX(t * 3 + 2) : t * 3 + 2];
    if (a !== b && b !== c && c !== a) outIdx.push(a, b, c);
  }
  return { verts: new Float32Array(verts), indices: new Uint32Array(outIdx) };
}

/** One pass of Loop Subdivision on an indexed triangle mesh. */
function loopStep(verts: Float32Array, indices: Uint32Array): { verts: Float32Array; indices: Uint32Array } {
  const nVerts = verts.length / 3;
  const nTris = indices.length / 3;

  // Edge -> opposite vertices & midpoint vertex index
  interface EdgeInfo {
    a: number;
    b: number;
    opp1: number;
    opp2: number;
    mid: number;
  }
  const edges = new Map<string, EdgeInfo>();
  const neighbors: Set<number>[] = Array.from({ length: nVerts }, () => new Set<number>());
  const boundaryNeighbors: Set<number>[] = Array.from({ length: nVerts }, () => new Set<number>());

  const edgeKey = (a: number, b: number) => (a < b ? `${a}_${b}` : `${b}_${a}`);
  let nextMid = nVerts;

  for (let t = 0; t < nTris; t++) {
    const i0 = indices[t * 3], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
    const tri: [number, number, number][] = [[i0, i1, i2], [i1, i2, i0], [i2, i0, i1]];
    for (const [a, b, opp] of tri) {
      neighbors[a].add(b);
      neighbors[b].add(a);
      const k = edgeKey(a, b);
      const e = edges.get(k);
      if (!e) edges.set(k, { a: Math.min(a, b), b: Math.max(a, b), opp1: opp, opp2: -1, mid: nextMid++ });
      else if (e.opp2 === -1) e.opp2 = opp;
    }
  }

  for (const e of edges.values()) {
    if (e.opp2 === -1) {
      boundaryNeighbors[e.a].add(e.b);
      boundaryNeighbors[e.b].add(e.a);
    }
  }

  const outVerts = new Float32Array(nextMid * 3);

  // 1. Reposition original (even) vertices via Loop weights
  for (let i = 0; i < nVerts; i++) {
    const x = verts[i * 3], y = verts[i * 3 + 1], z = verts[i * 3 + 2];
    const bn = boundaryNeighbors[i];
    if (bn.size === 2) {
      let sx = 0, sy = 0, sz = 0;
      for (const j of bn) {
        sx += verts[j * 3];
        sy += verts[j * 3 + 1];
        sz += verts[j * 3 + 2];
      }
      outVerts[i * 3] = 0.75 * x + 0.125 * sx;
      outVerts[i * 3 + 1] = 0.75 * y + 0.125 * sy;
      outVerts[i * 3 + 2] = 0.75 * z + 0.125 * sz;
    } else {
      const nb = neighbors[i];
      const n = nb.size;
      if (n === 0) {
        outVerts[i * 3] = x;
        outVerts[i * 3 + 1] = y;
        outVerts[i * 3 + 2] = z;
      } else {
        const beta = n === 3 ? 3 / 16 : 3 / (8 * n);
        const wSelf = 1 - n * beta;
        let sx = 0, sy = 0, sz = 0;
        for (const j of nb) {
          sx += verts[j * 3];
          sy += verts[j * 3 + 1];
          sz += verts[j * 3 + 2];
        }
        outVerts[i * 3] = wSelf * x + beta * sx;
        outVerts[i * 3 + 1] = wSelf * y + beta * sy;
        outVerts[i * 3 + 2] = wSelf * z + beta * sz;
      }
    }
  }

  // 2. Compute new edge (odd) vertices
  for (const e of edges.values()) {
    const m = e.mid * 3;
    const a = e.a * 3, b = e.b * 3;
    if (e.opp2 !== -1) {
      const c = e.opp1 * 3, d = e.opp2 * 3;
      outVerts[m] = 0.375 * (verts[a] + verts[b]) + 0.125 * (verts[c] + verts[d]);
      outVerts[m + 1] = 0.375 * (verts[a + 1] + verts[b + 1]) + 0.125 * (verts[c + 1] + verts[d + 1]);
      outVerts[m + 2] = 0.375 * (verts[a + 2] + verts[b + 2]) + 0.125 * (verts[c + 2] + verts[d + 2]);
    } else {
      outVerts[m] = 0.5 * (verts[a] + verts[b]);
      outVerts[m + 1] = 0.5 * (verts[a + 1] + verts[b + 1]);
      outVerts[m + 2] = 0.5 * (verts[a + 2] + verts[b + 2]);
    }
  }

  // 3. Emit 4 refined triangles per original triangle
  const outIdx = new Uint32Array(nTris * 12);
  let p = 0;
  for (let t = 0; t < nTris; t++) {
    const i0 = indices[t * 3], i1 = indices[t * 3 + 1], i2 = indices[t * 3 + 2];
    const m01 = edges.get(edgeKey(i0, i1))!.mid;
    const m12 = edges.get(edgeKey(i1, i2))!.mid;
    const m20 = edges.get(edgeKey(i2, i0))!.mid;
    outIdx[p++] = i0; outIdx[p++] = m01; outIdx[p++] = m20;
    outIdx[p++] = i1; outIdx[p++] = m12; outIdx[p++] = m01;
    outIdx[p++] = i2; outIdx[p++] = m20; outIdx[p++] = m12;
    outIdx[p++] = m01; outIdx[p++] = m12; outIdx[p++] = m20;
  }

  return { verts: outVerts, indices: outIdx };
}

/** Smoothly subdivide a coarse CT mesh with `iterations` passes of Loop Subdivision. */
export function subdivideLoop(geom: THREE.BufferGeometry, iterations: number): THREE.BufferGeometry {
  let { verts, indices } = weldGeometry(geom);
  for (let i = 0; i < iterations; i++) {
    ({ verts, indices } = loopStep(verts, indices));
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  out.setIndex(new THREE.BufferAttribute(indices, 1));
  out.computeVertexNormals();
  return out;
}

/**
 * Generate clean cylindrical/anatomical UVs (`TEXCOORD_0`) for UV-less BodyParts3D CT meshes.
 * In GLB local space: X = lateral, Y = superior, Z = anterior (posterior→anterior).
 * `mode`: "tongue" aligns U along Z (root→tip) and V around (X, Y) with V=0.25 at dorsal top;
 * "muscle" aligns U along primary longest axis so muscle fiber striations follow the belly.
 */
export function generateBioUVs(geom: THREE.BufferGeometry, mode: "tongue" | "muscle" | "box" = "box"): void {
  const pos = geom.getAttribute("position") as THREE.BufferAttribute;
  geom.computeBoundingBox();
  const bb = geom.boundingBox!;
  const cx = (bb.min.x + bb.max.x) * 0.5;
  const cy = (bb.min.y + bb.max.y) * 0.5;
  const cz = (bb.min.z + bb.max.z) * 0.5;
  const sx = Math.max(1e-4, bb.max.x - bb.min.x);
  const sy = Math.max(1e-4, bb.max.y - bb.min.y);
  const sz = Math.max(1e-4, bb.max.z - bb.min.z);

  const uv = new Float32Array(pos.count * 2);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    if (mode === "tongue") {
      // U = 0 (posterior root) .. 1 (anterior tip); V = 0.25 at top midline (matches makeTongueMaps!)
      const u = (z - bb.min.z) / sz;
      const ang = Math.atan2(y - cy, x - cx); // PI/2 at dorsal top -> v = 0.25
      const v = ((ang / (Math.PI * 2)) + 1) % 1;
      uv[i * 2] = u;
      uv[i * 2 + 1] = v;
    } else if (mode === "muscle") {
      // U runs along anterior-superior diagonal (matching genioglossus/hyoglossus/geniohyoid fiber flow)
      const u = ((z - bb.min.z) / sz) * 0.7 + ((y - bb.min.y) / sy) * 0.3;
      const v = ((x - bb.min.x) / sx) * 1.4 + ((y - bb.min.y) / sy) * 0.6;
      uv[i * 2] = u;
      uv[i * 2 + 1] = v;
    } else {
      const u = (z - bb.min.z) / sz + (x - bb.min.x) / sx * 0.35;
      const v = (y - bb.min.y) / sy + (x - bb.min.x) / sx * 0.35;
      uv[i * 2] = u;
      uv[i * 2 + 1] = v;
    }
  }
  geom.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
}

/**
 * Bake local concavity & anatomical crevice Ambient Occlusion into vertex colors (`color` attribute).
 * Concave crevices and inferior undersides darken smoothly into warm deep crimson/sepia shadows.
 */
export function bakeBioVertexAO(
  geom: THREE.BufferGeometry,
  tint: [number, number, number] = [0.28, 0.14, 0.16],
  strength = 0.72,
): void {
  const pos = geom.getAttribute("position") as THREE.BufferAttribute;
  geom.computeVertexNormals();
  const norm = geom.getAttribute("normal") as THREE.BufferAttribute;
  const idx = geom.getIndex();
  const n = pos.count;

  // Compute average neighbor position (discrete Laplacian) to detect local concavities
  const sum = new Float32Array(n * 3);
  const deg = new Uint16Array(n);
  const addEdge = (a: number, b: number) => {
    sum[a * 3] += pos.getX(b);
    sum[a * 3 + 1] += pos.getY(b);
    sum[a * 3 + 2] += pos.getZ(b);
    deg[a]++;
  };

  const triCount = idx ? idx.count / 3 : n / 3;
  for (let t = 0; t < triCount; t++) {
    const a = idx ? idx.getX(t * 3) : t * 3;
    const b = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
    const c = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
    addEdge(a, b); addEdge(b, a);
    addEdge(b, c); addEdge(c, b);
    addEdge(c, a); addEdge(a, c);
  }

  geom.computeBoundingBox();
  const bb = geom.boundingBox!;
  const sy = Math.max(1e-4, bb.max.y - bb.min.y);
  const col = new Float32Array(n * 3);

  for (let i = 0; i < n; i++) {
    let concavity = 0;
    if (deg[i] > 0) {
      const lx = sum[i * 3] / deg[i] - pos.getX(i);
      const ly = sum[i * 3 + 1] / deg[i] - pos.getY(i);
      const lz = sum[i * 3 + 2] / deg[i] - pos.getZ(i);
      // Positive dot with outward normal => neighbors sit ABOVE the surface => concave crevice!
      const d = lx * norm.getX(i) + ly * norm.getY(i) + lz * norm.getZ(i);
      concavity = Math.max(0, Math.min(1, d * 18.0));
    }
    // Gentle underside / deep-posterior occlusion
    const ny = norm.getY(i);
    const under = ny < 0 ? (-ny) * 0.32 : 0;
    const heightRel = (pos.getY(i) - bb.min.y) / sy;
    const occ = Math.max(0, Math.min(1, (concavity * 0.72 + under + (1 - heightRel) * 0.18) * strength));
    const ao = 1 - occ;
    col[i * 3] = tint[0] + (1 - tint[0]) * ao;
    col[i * 3 + 1] = tint[1] + (1 - tint[1]) * ao;
    col[i * 3 + 2] = tint[2] + (1 - tint[2]) * ao;
  }
  geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
}
