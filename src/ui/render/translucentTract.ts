/**
 * Live translucent glass-mucosa Throat, Pharynx, Larynx, Nasal Cavity, Hard & Soft Palate,
 * Dental Arches, Lips & Cutaway Face Shell.
 * Driven 100% in real time from CHIMERA's HumanFrame & HumanArtic so the translucent throat,
 * mouth, and nasal chamber wrap anatomically around the real BodyParts3D CT tongue, extrinsic
 * muscles, hyoid bone, and epiglottis.
 *
 * Uses a near-side cutaway window + Fresnel glass transparency so internal wet CT organs stay
 * razor-sharp while curved throat walls, palate, nasal vault, teeth, and moving lips glow with
 * crisp translucent edge highlights.
 */
import * as THREE from "three";
import type { HumanArtic, HumanFrame } from "../../wasm/types.ts";
import type { TelemetryMessage } from "../../worklet/protocol.ts";
import type { VoiceModel } from "../analysis.ts";
import { applyFresnelGlass } from "./bioMaterials.ts";
import { buildProfile } from "./profile.ts";
import type { Vec } from "./geom.ts";

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/** Resample 2D polyline uniformly by arc length into `n` points. */
function sample2D(pts: Vec[], n: number, out: Vec[]): void {
  const m = pts.length;
  if (m === 0) return;
  if (m === 1) {
    for (let i = 0; i < n; i++) out[i] = { x: pts[0].x, y: pts[0].y };
    return;
  }
  const cum = new Float64Array(m);
  for (let i = 1; i < m; i++) cum[i] = cum[i - 1] + Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
  const tot = Math.max(1e-6, cum[m - 1]);
  let j = 0;
  for (let i = 0; i < n; i++) {
    const d = (i / (n - 1)) * tot;
    while (j < m - 2 && cum[j + 1] < d) j++;
    const seg = Math.max(1e-6, cum[j + 1] - cum[j]);
    const t = clamp((d - cum[j]) / seg, 0, 1);
    out[i] = { x: pts[j].x + (pts[j + 1].x - pts[j].x) * t, y: pts[j].y + (pts[j + 1].y - pts[j].y) * t };
  }
}

/** Catmull-Rom interpolation over a small array of 3D tuples [x, y, z]. */
function sampleSpline3(pts: readonly [number, number, number][], u: number): [number, number, number] {
  const n = pts.length - 1;
  const f = clamp(u, 0, 1) * n;
  const i = Math.min(n - 1, Math.floor(f));
  const t = f - i;
  const p0 = pts[Math.max(0, i - 1)];
  const p1 = pts[i];
  const p2 = pts[Math.min(n, i + 1)];
  const p3 = pts[Math.min(n, i + 2)];
  const t2 = t * t;
  const t3 = t2 * t;
  const cr = (a: number, b: number, c: number, d: number) =>
    0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3);
  return [cr(p0[0], p1[0], p2[0], p3[0]), cr(p0[1], p1[1], p2[1], p3[1]), cr(p0[2], p1[2], p2[2], p3[2])];
}

const AIRWAY_SEGS = 54;
const AIRWAY_ARC = 24;
const NASAL_SEGS = 28;
const NASAL_ARC = 22;
const PALATE_SEGS = 16;
const PALATE_ARC = 14;
const LIP_SEGS = 28;
const LIP_RAD = 14;
const VELUM_SEGS = 16;
const VELUM_RAD = 14;
const LOWER_FACE_SEGS = 26;
const UPPER_FACE_SEGS = 24;
const FACE_ARC = 16;
const ARCH_SEGS = 24;
const ARCH_RAD = 10;

export class BioTranslucentTract {
  readonly group = new THREE.Group();

  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];

  private readonly throatGlassMat: THREE.MeshPhysicalMaterial;
  private readonly nasalGlassMat: THREE.MeshPhysicalMaterial;
  private readonly palateGlassMat: THREE.MeshPhysicalMaterial;
  private readonly lipGlassMat: THREE.MeshPhysicalMaterial;
  private readonly velumGlassMat: THREE.MeshPhysicalMaterial;
  private readonly toothGlassMat: THREE.MeshPhysicalMaterial;
  private readonly skinGlassMat: THREE.MeshPhysicalMaterial;
  private readonly foldMat: THREE.MeshPhysicalMaterial;

  // 1. Dynamic cutaway oral + pharyngeal airway shell
  private readonly airwayGeom: THREE.BufferGeometry;
  private readonly airwayPos: Float32Array;

  // 2. Translucent trachea cylinder + rings below glottis
  private readonly tracheaMesh: THREE.Mesh;
  private readonly tracheaRings: THREE.Mesh[] = [];

  // 3. Translucent cutaway nasal cavity + nasopharynx + 3 nasal turbinates (conchae)
  private readonly nasalGeom: THREE.BufferGeometry;
  private readonly nasalPos: Float32Array;
  private readonly turbinateMeshes: THREE.Mesh[] = [];

  // 4. Translucent hard palate shelf separating oral & nasal cavities
  private readonly palateGeom: THREE.BufferGeometry;
  private readonly palatePos: Float32Array;
  private readonly palOralSample: Vec[] = new Array(PALATE_SEGS + 1);
  private readonly palNasalSample: Vec[] = new Array(PALATE_SEGS + 1);

  // 5. Dynamic translucent upper & lower lips
  private readonly upLipGeom: THREE.BufferGeometry;
  private readonly upLipPos: Float32Array;
  private readonly loLipGeom: THREE.BufferGeometry;
  private readonly loLipPos: Float32Array;

  // 6. Dynamic translucent soft palate & uvula (paired nasal/oral outline)
  private readonly velumGeom: THREE.BufferGeometry;
  private readonly velumPos: Float32Array;

  // 7. Translucent upper & lower dental arches
  private readonly upTeethGeom: THREE.BufferGeometry;
  private readonly upTeethPos: Float32Array;
  private readonly loTeethGeom: THREE.BufferGeometry;
  private readonly loTeethPos: Float32Array;

  // 8. Split anterior cutaway face shells (neck/chin/lower-lip + philtrum/nose-bridge — mouth stays open!)
  private readonly lowerFaceGeom: THREE.BufferGeometry;
  private readonly lowerFacePos: Float32Array;
  private readonly lowerFaceSample: Vec[] = new Array(LOWER_FACE_SEGS + 1);
  private readonly upperFaceGeom: THREE.BufferGeometry;
  private readonly upperFacePos: Float32Array;
  private readonly upperFaceSample: Vec[] = new Array(UPPER_FACE_SEGS + 1);

  // 9. Live vibrating vocal folds inside translucent larynx
  private readonly foldL: THREE.Mesh;
  private readonly foldR: THREE.Mesh;

  constructor() {
    // ---- Translucent Fresnel Glass-Mucosa Materials
    this.throatGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xe88ca0),
      roughness: 0.16,
      metalness: 0.0,
      clearcoat: 0.9,
      clearcoatRoughness: 0.1,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.throatGlassMat, 0xff8ea6, 0.06, 0.44, 1.9);

    this.nasalGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xdc88a8),
      roughness: 0.18,
      metalness: 0.0,
      clearcoat: 0.88,
      clearcoatRoughness: 0.12,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.nasalGlassMat, 0xd89cff, 0.06, 0.42, 1.85);

    this.palateGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xefe0d6),
      roughness: 0.22,
      metalness: 0.0,
      clearcoat: 0.78,
      clearcoatRoughness: 0.16,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.palateGlassMat, 0xffe8dc, 0.10, 0.44, 1.8);

    this.lipGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xf07892),
      roughness: 0.18,
      metalness: 0.0,
      clearcoat: 0.95,
      clearcoatRoughness: 0.1,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.lipGlassMat, 0xff9cb2, 0.12, 0.56, 1.8);

    this.velumGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xf0a2b0),
      roughness: 0.2,
      clearcoat: 0.9,
      clearcoatRoughness: 0.12,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.velumGlassMat, 0xffb8c6, 0.14, 0.54, 1.8);

    this.toothGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xf5efe6),
      roughness: 0.18,
      clearcoat: 0.85,
      clearcoatRoughness: 0.12,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.toothGlassMat, 0xfff8f0, 0.12, 0.50, 1.7);

    this.skinGlassMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xc89aa8),
      roughness: 0.22,
      clearcoat: 0.7,
      clearcoatRoughness: 0.18,
      side: THREE.DoubleSide,
    });
    applyFresnelGlass(this.skinGlassMat, 0xd8b8ff, 0.025, 0.28, 2.3);

    this.foldMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xfff0ec),
      roughness: 0.2,
      clearcoat: 0.9,
      emissive: new THREE.Color(0xff5272),
      emissiveIntensity: 0.22,
    });

    this.materials.push(
      this.throatGlassMat,
      this.nasalGlassMat,
      this.palateGlassMat,
      this.lipGlassMat,
      this.velumGlassMat,
      this.toothGlassMat,
      this.skinGlassMat,
      this.foldMat,
    );

    const makeGrid = (rows: number, cols: number, flip = false): { geom: THREE.BufferGeometry; pos: Float32Array } => {
      const pos = new Float32Array((rows + 1) * (cols + 1) * 3);
      const idx: number[] = [];
      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          const a = i * (cols + 1) + j;
          const b = (i + 1) * (cols + 1) + j;
          const c = (i + 1) * (cols + 1) + j + 1;
          const d = i * (cols + 1) + j + 1;
          if (flip) idx.push(a, d, b, b, d, c);
          else idx.push(a, b, d, b, c, d);
        }
      }
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      geom.setIndex(idx);
      this.geometries.push(geom);
      return { geom, pos };
    };

    // 1. Cutaway Airway / Throat Shell
    {
      const g = makeGrid(AIRWAY_SEGS, AIRWAY_ARC);
      this.airwayGeom = g.geom;
      this.airwayPos = g.pos;
      const mesh = new THREE.Mesh(this.airwayGeom, this.throatGlassMat);
      mesh.frustumCulled = false;
      mesh.renderOrder = 4;
      this.group.add(mesh);
    }

    // 2. Translucent Trachea Tube & Cartilage Rings below glottis
    {
      const trGeo = new THREE.CylinderGeometry(0.92, 0.88, 4.2, 24, 1, true, Math.PI * 0.28, Math.PI * 1.44);
      const rGeo = new THREE.TorusGeometry(0.94, 0.1, 8, 22, Math.PI * 1.44);
      this.geometries.push(trGeo, rGeo);
      this.tracheaMesh = new THREE.Mesh(trGeo, this.throatGlassMat);
      this.tracheaMesh.renderOrder = 3;
      this.group.add(this.tracheaMesh);
      for (let i = 0; i < 5; i++) {
        const ring = new THREE.Mesh(rGeo, this.toothGlassMat);
        ring.rotation.x = Math.PI / 2;
        ring.rotation.z = Math.PI * 0.78;
        ring.renderOrder = 3;
        this.tracheaRings.push(ring);
        this.group.add(ring);
      }
    }

    // 3. Translucent Cutaway Nasal Cavity + Nasopharynx + 3 Turbinates (Conchae)
    {
      const ng = makeGrid(NASAL_SEGS, NASAL_ARC);
      this.nasalGeom = ng.geom;
      this.nasalPos = ng.pos;
      const nm = new THREE.Mesh(this.nasalGeom, this.nasalGlassMat);
      nm.name = "nasal-cavity";
      nm.frustumCulled = false;
      nm.renderOrder = 4;
      this.group.add(nm);

      const turbGeo = new THREE.SphereGeometry(1, 16, 10);
      this.geometries.push(turbGeo);
      for (let i = 0; i < 3; i++) {
        const tm = new THREE.Mesh(turbGeo, this.velumGlassMat);
        tm.renderOrder = 3;
        this.turbinateMeshes.push(tm);
        this.group.add(tm);
      }
    }

    // 4. Translucent Hard Palate Arch separating Oral & Nasal Cavities
    {
      const pg = makeGrid(PALATE_SEGS, PALATE_ARC, true);
      this.palateGeom = pg.geom;
      this.palatePos = pg.pos;
      const pm = new THREE.Mesh(this.palateGeom, this.palateGlassMat);
      pm.name = "hard-palate";
      pm.frustumCulled = false;
      pm.renderOrder = 3;
      this.group.add(pm);
    }

    // 5. Translucent Sculpted Upper & Lower Lips
    {
      const up = makeGrid(LIP_SEGS, LIP_RAD, true);
      this.upLipGeom = up.geom;
      this.upLipPos = up.pos;
      const upM = new THREE.Mesh(this.upLipGeom, this.lipGlassMat);
      upM.frustumCulled = false;
      upM.renderOrder = 5;
      this.group.add(upM);

      const lo = makeGrid(LIP_SEGS, LIP_RAD, true);
      this.loLipGeom = lo.geom;
      this.loLipPos = lo.pos;
      const loM = new THREE.Mesh(this.loLipGeom, this.lipGlassMat);
      loM.frustumCulled = false;
      loM.renderOrder = 5;
      this.group.add(loM);
    }

    // 6. Translucent Soft Palate & Uvula
    {
      const v = makeGrid(VELUM_SEGS, VELUM_RAD, true);
      this.velumGeom = v.geom;
      this.velumPos = v.pos;
      const vm = new THREE.Mesh(this.velumGeom, this.velumGlassMat);
      vm.name = "soft-palate";
      vm.frustumCulled = false;
      vm.renderOrder = 4;
      this.group.add(vm);
    }

    // 7. Translucent Upper & Lower Dental Arches
    {
      const ut = makeGrid(ARCH_SEGS, ARCH_RAD, true);
      this.upTeethGeom = ut.geom;
      this.upTeethPos = ut.pos;
      const um = new THREE.Mesh(this.upTeethGeom, this.toothGlassMat);
      um.frustumCulled = false;
      um.renderOrder = 3;
      this.group.add(um);

      const lt = makeGrid(ARCH_SEGS, ARCH_RAD, true);
      this.loTeethGeom = lt.geom;
      this.loTeethPos = lt.pos;
      const lm = new THREE.Mesh(this.loTeethGeom, this.toothGlassMat);
      lm.frustumCulled = false;
      lm.renderOrder = 3;
      this.group.add(lm);
    }

    // 8. Split Anterior Cutaway Face Shells (lower neck/chin/lip + upper lip/nose bridge)
    {
      const lf = makeGrid(LOWER_FACE_SEGS, FACE_ARC);
      this.lowerFaceGeom = lf.geom;
      this.lowerFacePos = lf.pos;
      const lfm = new THREE.Mesh(this.lowerFaceGeom, this.skinGlassMat);
      lfm.name = "face-lower";
      lfm.frustumCulled = false;
      lfm.renderOrder = 6;
      this.group.add(lfm);

      const uf = makeGrid(UPPER_FACE_SEGS, FACE_ARC);
      this.upperFaceGeom = uf.geom;
      this.upperFacePos = uf.pos;
      const ufm = new THREE.Mesh(this.upperFaceGeom, this.skinGlassMat);
      ufm.name = "face-upper";
      ufm.frustumCulled = false;
      ufm.renderOrder = 6;
      this.group.add(ufm);
    }

    // 9. Vibrating Vocal Folds inside translucent larynx
    const foldGeo = new THREE.CapsuleGeometry(0.14, 0.95, 6, 12);
    this.geometries.push(foldGeo);
    this.foldL = new THREE.Mesh(foldGeo, this.foldMat);
    this.foldR = new THREE.Mesh(foldGeo, this.foldMat);
    this.foldL.rotation.z = Math.PI / 2;
    this.foldR.rotation.z = Math.PI / 2;
    this.group.add(this.foldL, this.foldR);
  }

  /** Update a translucent horseshoe lip or dental arch buffer. */
  private updateArch(
    geom: THREE.BufferGeometry,
    pos: Float32Array,
    segs: number,
    rad: number,
    frontX: number,
    frontY: number,
    backX: number,
    backY: number,
    halfW: number,
    rxBase: number,
    ryBase: number,
    cutNear: boolean,
    facing: 1 | -1,
  ): void {
    const cols = rad + 1;
    // Keep far side (-z*facing) intact and clip viewer side slightly past midline when cutNear
    const tStart = cutNear ? (facing > 0 ? -1.0 : -0.55) : -1.0;
    const tEnd = cutNear ? (facing > 0 ? 0.55 : 1.0) : 1.0;
    for (let i = 0; i <= segs; i++) {
      const u = i / segs;
      const s = tStart + (tEnd - tStart) * u;
      const absS = Math.abs(s);
      const arch = 1 - absS * absS;
      const cx = backX + (frontX - backX) * arch;
      const cy = backY + (frontY - backY) * arch;
      const cz = s * halfW;

      const dx = -2 * s * (frontX - backX);
      const dy = -2 * s * (frontY - backY);
      const dz = halfW;
      const tl = Math.max(1e-6, Math.hypot(dx, dy, dz));
      const tx = dx / tl, tz = dz / tl;

      const nx = tz, nz = -tx;
      const nl = Math.max(1e-6, Math.hypot(nx, nz));
      const b1x = nx / nl, b1z = nz / nl;

      const cap = i === 0 || i === segs ? 0.0 : 1.0;
      const taper = 0.55 + 0.45 * Math.cos(absS * Math.PI * 0.48);
      const rx = cap * rxBase * taper;
      const ry = cap * ryBase * taper;

      for (let j = 0; j <= rad; j++) {
        const phi = (j / rad) * Math.PI * 2;
        const cs = Math.cos(phi), sn = Math.sin(phi);
        const k = (i * cols + j) * 3;
        pos[k] = cx + b1x * rx * cs;
        pos[k + 1] = cy + ry * sn;
        pos[k + 2] = cz + b1z * rx * cs;
      }
    }
    geom.attributes.position.needsUpdate = true;
    geom.computeVertexNormals();
  }

  update(
    model: VoiceModel,
    f: HumanFrame,
    a: HumanArtic,
    tele: TelemetryMessage | null,
    facing: 1 | -1,
    nasalEnabled = true,
  ): void {
    const k = model.tract.scale;
    const grid = f.grid;
    if (grid.length < 4) return;
    const G = buildProfile(model, f, a);

    // 1. ---- Translucent Cutaway Throat & Oral Cavity Airway Shell (from f.grid)
    {
      const cols = AIRWAY_ARC + 1;
      const phiStart = -Math.PI * 0.30;
      const phiEnd = Math.PI * 0.95;

      for (let i = 0; i <= AIRWAY_SEGS; i++) {
        const u = i / AIRWAY_SEGS;
        const gf = u * (grid.length - 1);
        const gi = Math.min(grid.length - 2, Math.floor(gf));
        const frac = gf - gi;
        const g0 = grid[gi], g1 = grid[gi + 1];

        const ix = g0.inner.x + (g1.inner.x - g0.inner.x) * frac;
        const iy = g0.inner.y + (g1.inner.y - g0.inner.y) * frac;
        const ox = g0.outer.x + (g1.outer.x - g0.outer.x) * frac;
        const oy = g0.outer.y + (g1.outer.y - g0.outer.y) * frac;
        const mx = (ix + ox) * 0.5;
        const my = (iy + oy) * 0.5;
        const dx = ox - mx;
        const dy = oy - my;
        const dHalf = Math.max(0.28 * k, Math.hypot(dx, dy));
        const area = Math.max(0.25 * k * k, g0.area + (g1.area - g0.area) * frac);
        const zRad = clamp((area / (Math.PI * dHalf)) * 1.15, 0.95 * k, 2.85 * k);
        const nx = dx / Math.max(1e-5, Math.hypot(dx, dy));
        const ny = dy / Math.max(1e-5, Math.hypot(dx, dy));

        for (let j = 0; j <= AIRWAY_ARC; j++) {
          const phi = phiStart + ((phiEnd - phiStart) * j) / AIRWAY_ARC;
          const cs = Math.cos(phi);
          const sn = Math.sin(phi);
          const idx = (i * cols + j) * 3;
          this.airwayPos[idx] = mx + nx * dHalf * 1.12 * cs;
          this.airwayPos[idx + 1] = my + ny * dHalf * 1.12 * cs;
          this.airwayPos[idx + 2] = -facing * sn * zRad;
        }
      }
      this.airwayGeom.attributes.position.needsUpdate = true;
      this.airwayGeom.computeVertexNormals();
    }

    // 2. ---- Translucent Trachea & Vocal Folds at Glottis
    const gl = f.glottis;
    this.tracheaMesh.position.set(gl.x - 0.1 * k, gl.y - 1.9 * k, 0);
    this.tracheaMesh.scale.setScalar(k);
    this.tracheaMesh.rotation.y = facing > 0 ? Math.PI * 0.55 : -Math.PI * 0.55;
    for (let i = 0; i < this.tracheaRings.length; i++) {
      this.tracheaRings[i].position.set(gl.x - 0.1 * k, gl.y - (0.55 + i * 0.65) * k, 0);
      this.tracheaRings[i].scale.setScalar(k);
    }

    let open = 0.14 * k;
    let voicing = 0;
    if (tele) {
      voicing = clamp(tele.t.voicing, 0, 1);
      const area = tele.t.glottalArea.length ? tele.t.glottalArea[tele.t.glottalArea.length - 1] : 0;
      open = clamp(0.08 + area * 0.9, 0.05, 0.45) * k;
    }
    this.foldL.position.set(gl.x + 0.05 * k, gl.y + 0.1 * k, -open);
    this.foldR.position.set(gl.x + 0.05 * k, gl.y + 0.1 * k, open);
    this.foldL.scale.setScalar(k);
    this.foldR.scale.setScalar(k);
    this.foldMat.emissiveIntensity = 0.16 + voicing * 0.85;

    // 3. ---- Translucent Cutaway Nasal Cavity + Nasopharynx + 3 Turbinates
    // Anatomically connects behind the soft palate (velopharyngeal port) -> nasopharynx ->
    // main nasal vault directly above the hard palate (G.palNasal, y=10.25..13.9*k) ->
    // anterior nasal vestibule / nostrils under the nose tip (x≈8.1*k, y≈11.1*k).
    {
      const vLen = f.velum.length;
      const vHalf = Math.max(1, Math.floor(vLen / 2) - 1);
      const vNasalMid = f.velum[Math.min(vHalf, Math.floor(vHalf * 0.55))] ?? { x: -0.6 * k, y: 9.9 * k };
      const vNasalTip = f.velum[vHalf] ?? { x: -1.7 * k, y: 9.3 * k };

      // Paired floor (inner) & roof (outer) control points matching profile.ts G.nasal + nasopharynx
      // Format: [x, y, halfWidthZ]
      const floorPts: [number, number, number][] = [
        [vNasalTip.x + 0.35 * k, vNasalTip.y + 0.05 * k, 1.05 * k],
        [vNasalMid.x + 0.10 * k, vNasalMid.y + 0.18 * k, 1.15 * k],
        [0.95 * k, 10.30 * k, 1.22 * k],
        [2.75 * k, 10.76 * k, 1.28 * k],
        [4.65 * k, 10.84 * k, 1.24 * k],
        [6.40 * k, 10.68 * k, 1.05 * k],
        [7.55 * k, 10.82 * k, 0.82 * k],
        [8.20 * k, 11.02 * k, 0.56 * k],
      ];
      const roofPts: [number, number, number][] = [
        [-1.48 * k, 9.75 * k, 1.12 * k],
        [-1.35 * k, 11.55 * k, 1.20 * k],
        [0.25 * k, 12.75 * k, 1.26 * k],
        [1.95 * k, 13.62 * k, 1.30 * k],
        [4.35 * k, 13.88 * k, 1.24 * k],
        [6.55 * k, 13.32 * k, 1.02 * k],
        [7.85 * k, 12.28 * k, 0.78 * k],
        [8.45 * k, 11.38 * k, 0.54 * k],
      ];

      const cols = NASAL_ARC + 1;
      const phiStart = -Math.PI * 0.28;
      const phiEnd = Math.PI * 0.92;
      for (let i = 0; i <= NASAL_SEGS; i++) {
        const u = i / NASAL_SEGS;
        const fl = sampleSpline3(floorPts, u);
        const rf = sampleSpline3(roofPts, u);
        const mx = (fl[0] + rf[0]) * 0.5;
        const my = (fl[1] + rf[1]) * 0.5;
        const dx = rf[0] - mx;
        const dy = rf[1] - my;
        const dHalf = Math.max(0.22 * k, Math.hypot(dx, dy));
        const nx = dx / Math.max(1e-5, Math.hypot(dx, dy));
        const ny = dy / Math.max(1e-5, Math.hypot(dx, dy));
        const zRad = (fl[2] + rf[2]) * 0.5;

        for (let j = 0; j <= NASAL_ARC; j++) {
          const phi = phiStart + ((phiEnd - phiStart) * j) / NASAL_ARC;
          const cs = Math.cos(phi);
          const sn = Math.sin(phi);
          const idx = (i * cols + j) * 3;
          this.nasalPos[idx] = mx + nx * dHalf * cs;
          this.nasalPos[idx + 1] = my + ny * dHalf * cs;
          this.nasalPos[idx + 2] = -facing * sn * zRad;
        }
      }
      this.nasalGeom.attributes.position.needsUpdate = true;
      this.nasalGeom.computeVertexNormals();

      // Subtle luminescence only when nasal coupling is enabled and velopharyngeal port opens (/m n ŋ/)
      const nasalOpen = nasalEnabled ? clamp(f.velumPort / 0.35, 0, 1) : 0;
      this.nasalGlassMat.emissive.setHex(0x8a38d6);
      this.nasalGlassMat.emissiveIntensity = nasalEnabled ? 0.04 + nasalOpen * 0.24 : 0.0;

      // 3 translucent nasal conchae (inferior, middle, superior turbinates) on far lateral nasal wall
      const turbSpecs: readonly [number, number, number, number, number][] = [
        [3.15, 11.48, 1.95, 0.28, 0.24],
        [3.65, 12.42, 1.72, 0.26, 0.22],
        [4.10, 13.22, 1.25, 0.20, 0.18],
      ];
      for (let i = 0; i < this.turbinateMeshes.length; i++) {
        const [cx, cy, rx, ry, rz] = turbSpecs[i];
        const m = this.turbinateMeshes[i];
        m.position.set(cx * k, cy * k, -facing * 0.88 * k);
        m.scale.set(rx * k, ry * k, rz * k);
        m.rotation.z = -0.05;
      }
    }

    // 4. ---- Translucent Hard Palate Plate separating Oral Cavity below & Nasal Cavity above
    {
      sample2D(G.palOral, PALATE_SEGS + 1, this.palOralSample);
      sample2D(G.palNasal, PALATE_SEGS + 1, this.palNasalSample);
      const cols = PALATE_ARC + 1;
      const zStart = facing > 0 ? -1.0 : -0.45;
      const zEnd = facing > 0 ? 0.45 : 1.0;
      for (let i = 0; i <= PALATE_SEGS; i++) {
        const u = i / PALATE_SEGS;
        const po = this.palOralSample[i];
        const pn = this.palNasalSample[i];
        const cx = (po.x + pn.x) * 0.5;
        const cy = (po.y + pn.y) * 0.5;
        const thick = Math.max(0.18 * k, Math.hypot(pn.x - po.x, pn.y - po.y) * 0.5);
        const halfW = (1.95 - 0.35 * Math.pow(u, 1.4)) * k;
        for (let j = 0; j <= PALATE_ARC; j++) {
          const v = j / PALATE_ARC;
          const s = zStart + (zEnd - zStart) * v;
          const vaultDrop = s * s * 0.58 * k;
          const idx = (i * cols + j) * 3;
          this.palatePos[idx] = cx;
          this.palatePos[idx + 1] = cy - vaultDrop + thick * (1 - 0.4 * Math.abs(s));
          this.palatePos[idx + 2] = s * halfW;
        }
      }
      this.palateGeom.attributes.position.needsUpdate = true;
      this.palateGeom.computeVertexNormals();
    }

    // 5. ---- Translucent Sculpted Upper & Lower Lips (live lipAp, lipProt, lipWidth)
    const upLipTip = f.upperLip[Math.min(f.upperLip.length - 1, 6)];
    const loLipTip = f.lowerLip[Math.min(f.lowerLip.length - 1, 6)];
    const lipHalfW = (1.65 + 1.15 * a.lipWidth) * k;
    const cornerX = (upLipTip.x + loLipTip.x) * 0.5 - (1.45 + 0.35 * a.lipProt) * k;
    const cornerY = (upLipTip.y + loLipTip.y) * 0.5;
    this.updateArch(
      this.upLipGeom, this.upLipPos, LIP_SEGS, LIP_RAD,
      upLipTip.x + 0.15 * k, upLipTip.y + 0.22 * k,
      cornerX, cornerY + 0.08 * k,
      lipHalfW, 0.48 * k, 0.42 * k, false, facing,
    );
    this.updateArch(
      this.loLipGeom, this.loLipPos, LIP_SEGS, LIP_RAD,
      loLipTip.x + 0.12 * k, loLipTip.y - 0.24 * k,
      cornerX, cornerY - 0.08 * k,
      lipHalfW, 0.52 * k, 0.46 * k, false, facing,
    );

    // 6. ---- Translucent Soft Palate & Uvula (properly paired nasal top [0..n] & oral bottom [len-1..n+1])
    {
      const v = f.velum;
      const n = Math.max(1, Math.floor(v.length / 2) - 1);
      const cols = VELUM_RAD + 1;
      for (let i = 0; i <= VELUM_SEGS; i++) {
        const u = i / VELUM_SEGS;
        const fi = u * n;
        const i0 = Math.min(n - 1, Math.floor(fi));
        const frac = fi - i0;
        const a0 = v[i0], a1 = v[i0 + 1];
        const b0 = v[v.length - 1 - i0], b1 = v[v.length - 1 - (i0 + 1)];
        const ax = a0.x + (a1.x - a0.x) * frac;
        const ay = a0.y + (a1.y - a0.y) * frac;
        const bx = b0.x + (b1.x - b0.x) * frac;
        const by = b0.y + (b1.y - b0.y) * frac;

        const cx = (ax + bx) * 0.5;
        const cy = (ay + by) * 0.5;
        let nx = ax - bx, ny = ay - by;
        const thick = Math.max(0.24 * k, Math.hypot(nx, ny));
        nx /= Math.max(1e-5, Math.hypot(nx, ny));
        ny /= Math.max(1e-5, Math.hypot(nx, ny));

        const cap = i === VELUM_SEGS ? 0.0 : 1.0;
        const wRad = cap * (1.88 - 1.46 * Math.pow(u, 1.45)) * k;
        const hRad = cap * thick * 0.5;
        for (let j = 0; j <= VELUM_RAD; j++) {
          const phi = (j / VELUM_RAD) * Math.PI * 2;
          const cs = Math.cos(phi), sn = Math.sin(phi);
          const idx = (i * cols + j) * 3;
          this.velumPos[idx] = cx + nx * sn * hRad;
          this.velumPos[idx + 1] = cy + ny * sn * hRad;
          this.velumPos[idx + 2] = cs * wRad;
        }
      }
      this.velumGeom.attributes.position.needsUpdate = true;
      this.velumGeom.computeVertexNormals();
    }

    // 7. ---- Translucent Upper & Lower Dental Arches (lower rotates with jaw)
    const utFront = f.upperTeeth[0] ?? { x: 6.1 * k, y: 8.1 * k };
    const ltFront = G.lowerTeeth[0] ?? { x: 5.9 * k, y: 7.0 * k };
    this.updateArch(
      this.upTeethGeom, this.upTeethPos, ARCH_SEGS, ARCH_RAD,
      utFront.x, utFront.y - 0.15 * k,
      utFront.x - 3.6 * k, utFront.y + 0.1 * k,
      2.35 * k, 0.30 * k, 0.44 * k, true, facing,
    );
    this.updateArch(
      this.loTeethGeom, this.loTeethPos, ARCH_SEGS, ARCH_RAD,
      ltFront.x, ltFront.y + 0.15 * k,
      ltFront.x - 3.4 * k, ltFront.y + 0.25 * k,
      2.18 * k, 0.28 * k, 0.40 * k, true, facing,
    );

    // 8. ---- Split Translucent Anterior Cutaway Face Shells (far hemisphere only)
    // Lower shell: anterior neck -> chin -> lower lip (stops at mouth opening!)
    {
      const lowerPts = G.skinLower.filter((p) => p.y >= -2.2 * k && p.x > 0);
      if (lowerPts.length >= 3) {
        sample2D(lowerPts, LOWER_FACE_SEGS + 1, this.lowerFaceSample);
        const cols = FACE_ARC + 1;
        for (let i = 0; i <= LOWER_FACE_SEGS; i++) {
          const p = this.lowerFaceSample[i];
          const u = i / LOWER_FACE_SEGS;
          const wRad = (3.6 + 1.4 * Math.sin(u * Math.PI * 0.85)) * k;
          const backSweep = (3.4 + 1.2 * Math.sin(u * Math.PI * 0.85)) * k;
          for (let j = 0; j <= FACE_ARC; j++) {
            const v = j / FACE_ARC;
            const th = v * Math.PI * 0.56;
            const idx = (i * cols + j) * 3;
            this.lowerFacePos[idx] = p.x - (1 - Math.cos(th)) * backSweep;
            this.lowerFacePos[idx + 1] = p.y;
            this.lowerFacePos[idx + 2] = -facing * Math.sin(th) * wRad;
          }
        }
        this.lowerFaceGeom.attributes.position.needsUpdate = true;
        this.lowerFaceGeom.computeVertexNormals();
      }
    }

    // Upper shell: upper lip -> philtrum -> nose underside -> nose tip -> nose bridge (strictly anterior x > 4*k, y <= 14.9*k!)
    {
      const upperPts: Vec[] = [];
      for (const p of G.skinUpper) {
        // Stop cleanly once we pass the nose bridge / glabella into the forehead/cranium
        if (p.y > 14.9 * k || p.x < 4.0 * k) break;
        upperPts.push(p);
      }
      if (upperPts.length >= 3) {
        sample2D(upperPts, UPPER_FACE_SEGS + 1, this.upperFaceSample);
        const cols = FACE_ARC + 1;
        for (let i = 0; i <= UPPER_FACE_SEGS; i++) {
          const p = this.upperFaceSample[i];
          // Above y = 10.6*k the midline projects forward as the narrow nasal bridge/tip;
          // curve sharply back from the nose ridge into the far cheek so the nose stays sculpted.
          const noseFactor = clamp((p.y - 10.4 * k) / (2.0 * k), 0, 1);
          const cheekX = (6.65 - 0.12 * Math.max(0, p.y / k - 10.5)) * k;
          const noseProj = Math.max(0, p.x - cheekX) * noseFactor;
          const wRad = (4.5 - 0.35 * noseFactor) * k;
          const backSweep = 3.8 * k;
          for (let j = 0; j <= FACE_ARC; j++) {
            const v = j / FACE_ARC;
            const th = v * Math.PI * 0.55;
            // Nose ridge narrows rapidly within the first 28% of the lateral arc, then flows into cheek
            const ridgeFalloff = Math.exp(-Math.pow(v / 0.22, 2));
            const baseX = p.x - noseProj * (1 - ridgeFalloff);
            const idx = (i * cols + j) * 3;
            this.upperFacePos[idx] = baseX - (1 - Math.cos(th)) * backSweep;
            this.upperFacePos[idx + 1] = p.y;
            this.upperFacePos[idx + 2] = -facing * Math.sin(th) * wRad;
          }
        }
        this.upperFaceGeom.attributes.position.needsUpdate = true;
        this.upperFaceGeom.computeVertexNormals();
      }
    }
  }

  dispose(): void {
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
  }
}
