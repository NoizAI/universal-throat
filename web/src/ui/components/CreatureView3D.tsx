/**
 * Interactive 3D physical creature renderer inside the main SpeakStudio stage.
 * Uses the same dual-canvas (`glCanvas` -> visible 2D `<canvas>`) and `.anatomy.three` wrapper
 * as `AnatomyView3D` so OrbitControls, overlays, and stage video recording work identically.
 * Falls back cleanly to the 2D `<CreatureView />` if WebGL is unavailable.
 */
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { creatureById } from "../../wasm/engine.ts";
import type { CreatureDef } from "../../wasm/types.ts";
import { articulateVisual } from "../creatureVisuals.ts";
import { liveTelemetry, previewTelemetry } from "../creatureLive.ts";
import { useStore } from "../store.ts";
import { heat, pressureLevel, SLOTS, TEXT } from "../colors.ts";
import { createBioEnvMap } from "../render/bioMaterials.ts";
import { label, LABEL_MIN } from "../render/vector.ts";
import { recording } from "../../song/record.ts";
import { CreatureView } from "./CreatureView.tsx";

type P = [number, number];

const FLOW_COUNT = 72;
const RADIAL_SEGS = 14;
const HOME_POS = new THREE.Vector3(9.5, 3.6, 25.5);
const HOME_TARGET = new THREE.Vector3(0, 0, 0);

function smoothClosed(pts: P[], per = 6): P[] {
  const n = pts.length;
  if (n < 3) return pts.slice();
  const at = (i: number) => pts[(i + n) % n];
  const out: P[] = [];
  for (let i = 0; i < n; i++) {
    const p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
    for (let k = 0; k < per; k++) {
      const t = k / per, t2 = t * t, t3 = t2 * t;
      const f = (a: number, b: number, c: number, d: number) =>
        0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3);
      out.push([f(p0[0], p1[0], p2[0], p3[0]), f(p0[1], p1[1], p2[1], p3[1])]);
    }
  }
  return out;
}

function ease(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
}

interface TubeRig {
  tube: string;
  label?: string;
  inView: boolean;
  curve: THREE.CatmullRomCurve3;
  nRings: number;
  centers: THREE.Vector3[];
  normals: THREE.Vector3[];
  binormals: THREE.Vector3[];
  geom: THREE.BufferGeometry;
  mesh: THREE.Mesh;
  mid: THREE.Vector3;
}

interface SourceRig {
  key: string;
  label: string;
  pos: THREE.Vector3;
  core: THREE.Mesh;
  rings: THREE.Mesh[];
  phase: number;
  peak: number;
}

interface PartMeshRig {
  partIdx: number;
  mesh: THREE.Mesh;
}

interface BuiltCreature {
  def: CreatureDef;
  realistic: boolean;
  scale: number;
  cx: number;
  cy: number;
  exaggerate: number;
  group: THREE.Group;
  bodyMesh: THREE.Mesh;
  outlineLine: THREE.Line | null;
  edgesSegs: THREE.LineSegments | null;
  partRigs: PartMeshRig[];
  tubes: TubeRig[];
  sources: SourceRig[];
  flow: THREE.Points;
  flowSeeds: { tubeIdx: number; u: number; speed: number; radial: number; angle: number }[];
  articParams: string[];
  smoothArtic: Record<string, number>;
  lastArtic: Record<string, number>;
  updateArticulation: (rawParam: (key: string) => number, dt: number) => void;
  dispose: () => void;
}

function makeBodyGeoms(
  ptsWorld: THREE.Vector3[],
  realistic: boolean,
): { bodyGeom: THREE.ExtrudeGeometry; outlineGeom: THREE.BufferGeometry | null; edgesGeom: THREE.EdgesGeometry | null } {
  const bodyShape = new THREE.Shape();
  ptsWorld.forEach((p, idx) => {
    if (idx === 0) bodyShape.moveTo(p.x, p.y);
    else bodyShape.lineTo(p.x, p.y);
  });
  bodyShape.closePath();

  const bodyGeom = new THREE.ExtrudeGeometry(bodyShape, {
    depth: 2.0,
    bevelEnabled: true,
    bevelThickness: 1.35,
    bevelSize: 0.52,
    bevelSegments: 5,
    curveSegments: 16,
  });
  bodyGeom.translate(0, 0, -1.0);
  bodyGeom.computeVertexNormals();

  if (realistic) {
    const linePts = ptsWorld.map((p) => new THREE.Vector3(p.x, p.y, 0));
    if (linePts.length > 0) linePts.push(linePts[0].clone());
    const outlineGeom = new THREE.BufferGeometry().setFromPoints(linePts);
    return { bodyGeom, outlineGeom, edgesGeom: null };
  }
  const edgesGeom = new THREE.EdgesGeometry(bodyGeom, 24);
  return { bodyGeom, outlineGeom: null, edgesGeom };
}

function makePartGeom(ptsWorld: THREE.Vector3[]): THREE.ExtrudeGeometry {
  const pShape = new THREE.Shape();
  ptsWorld.forEach((p, idx) => {
    if (idx === 0) pShape.moveTo(p.x, p.y);
    else pShape.lineTo(p.x, p.y);
  });
  pShape.closePath();
  const pGeom = new THREE.ExtrudeGeometry(pShape, {
    depth: 1.15,
    bevelEnabled: true,
    bevelThickness: 0.45,
    bevelSize: 0.16,
    bevelSegments: 3,
    curveSegments: 12,
  });
  pGeom.translate(0, 0, -0.575);
  pGeom.computeVertexNormals();
  return pGeom;
}

function buildCreatureRig(def: CreatureDef, realistic: boolean): BuiltCreature {
  const vis = def.visual;
  const vw = Math.max(1e-3, vis.view.x1 - vis.view.x0);
  const vh = Math.max(1e-3, vis.view.y1 - vis.view.y0);
  const cx = (vis.view.x0 + vis.view.x1) * 0.5;
  const cy = (vis.view.y0 + vis.view.y1) * 0.5;
  const scale = 15.5 / Math.max(vw, vh);
  const toWorld = ([x, y]: P, z = 0): THREE.Vector3 => new THREE.Vector3((x - cx) * scale, (y - cy) * scale, z);

  const articParams: string[] = [];
  if (vis.mouth) articParams.push(vis.mouth.param);
  if (vis.inflate && !articParams.includes(vis.inflate.param)) articParams.push(vis.inflate.param);
  if (vis.trunkLift && !articParams.includes(vis.trunkLift.param)) articParams.push(vis.trunkLift.param);
  if (vis.stretch && !articParams.includes(vis.stretch.param)) articParams.push(vis.stretch.param);

  const smoothArtic: Record<string, number> = {};
  const lastArtic: Record<string, number> = {};
  for (const key of articParams) {
    const pd = def.params.find((p) => p.key === key);
    const norm = pd && pd.max > pd.min ? (pd.default - pd.min) / (pd.max - pd.min) : 0;
    smoothArtic[key] = norm;
    lastArtic[key] = norm;
  }

  const initArt = articulateVisual(vis, (k) => smoothArtic[k] ?? 0);

  const group = new THREE.Group();
  const staticGeoms: THREE.BufferGeometry[] = [];
  const mats: THREE.Material[] = [];

  // 1. Sculpted 3D translucent body shell (dynamically articulated when jaw/sac/trunk moves)
  const smoothPts = smoothClosed(initArt.silhouette, 6).map((p) => toWorld(p));
  const initBody = makeBodyGeoms(smoothPts, realistic);

  const bodyMat = realistic
    ? new THREE.MeshPhysicalMaterial({
        color: 0x3a2634,
        emissive: 0x160a12,
        roughness: 0.24,
        metalness: 0.02,
        transmission: 0.65,
        thickness: 2.0,
        ior: 1.36,
        transparent: true,
        opacity: 0.34,
        depthWrite: false,
      })
    : new THREE.MeshBasicMaterial({
        color: 0x071a2b,
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
      });
  mats.push(bodyMat);
  const bodyMesh = new THREE.Mesh(initBody.bodyGeom, bodyMat);
  group.add(bodyMesh);

  let outlineLine: THREE.Line | null = null;
  let edgesSegs: THREE.LineSegments | null = null;
  if (realistic && initBody.outlineGeom) {
    const outlineMat = new THREE.LineBasicMaterial({
      color: 0xff8ea0,
      transparent: true,
      opacity: 0.28,
    });
    mats.push(outlineMat);
    outlineLine = new THREE.Line(initBody.outlineGeom, outlineMat);
    group.add(outlineLine);
  } else if (initBody.edgesGeom) {
    const edgesMat = new THREE.LineBasicMaterial({
      color: 0x4fb6f2,
      transparent: true,
      opacity: 0.62,
    });
    mats.push(edgesMat);
    edgesSegs = new THREE.LineSegments(initBody.edgesGeom, edgesMat);
    group.add(edgesSegs);
  }

  // 2. 3D anatomical detail parts (eyes as bilateral glossy spheres, tissues/antlers/sacs as soft extrusions)
  const eyeGeom = new THREE.SphereGeometry(0.28, 18, 14);
  const eyeMat = new THREE.MeshPhysicalMaterial({
    color: realistic ? 0x101116 : 0x62d0ff,
    emissive: realistic ? 0x050508 : 0x185075,
    roughness: realistic ? 0.08 : 0.35,
    metalness: 0.1,
    clearcoat: 1.0,
    clearcoatRoughness: 0.08,
  });
  staticGeoms.push(eyeGeom);
  mats.push(eyeMat);

  const partRigs: PartMeshRig[] = [];
  initArt.parts.forEach((part, partIdx) => {
    if (part.pts.length < 3) return;
    if (part.shade <= 0.25) {
      let sx = 0, sy = 0;
      for (const p of part.pts) {
        const w = toWorld(p);
        sx += w.x;
        sy += w.y;
      }
      const ex = sx / part.pts.length;
      const ey = sy / part.pts.length;
      const eyeR = new THREE.Mesh(eyeGeom, eyeMat);
      eyeR.position.set(ex, ey, 1.72);
      const eyeL = new THREE.Mesh(eyeGeom, eyeMat);
      eyeL.position.set(ex, ey, -1.72);
      group.add(eyeR, eyeL);
    } else {
      const pSmooth = smoothClosed(part.pts, 4).map((p) => toWorld(p));
      const pGeom = makePartGeom(pSmooth);
      const pMat = new THREE.MeshPhysicalMaterial({
        color: realistic ? 0xd9927a : 0x3b82b8,
        emissive: realistic ? 0x2a1410 : 0x0b2238,
        roughness: 0.35,
        metalness: 0.05,
        transparent: true,
        opacity: realistic ? 0.38 : 0.42,
        depthWrite: false,
      });
      mats.push(pMat);
      const pMesh = new THREE.Mesh(pGeom, pMat);
      group.add(pMesh);
      partRigs.push({ partIdx, mesh: pMesh });
    }
  });

  // 3. Dynamic 3D FDTD airway tubes
  const basePreview = previewTelemetry(def);
  const tubes: TubeRig[] = [];
  const tubeMat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.3,
    metalness: 0.06,
    transparent: true,
    opacity: 0.88,
    side: THREE.DoubleSide,
  });
  mats.push(tubeMat);

  for (const tg of initArt.tubes) {
    const zOff = tg.tube === "bronchusL" ? -0.58 : tg.tube === "bronchusR" ? 0.58 : 0;
    const ctrl = tg.path.map((p) => toWorld(p, zOff));
    const curve = new THREE.CatmullRomCurve3(ctrl.length >= 2 ? ctrl : [ctrl[0], ctrl[0].clone().add(new THREE.Vector3(0.5, 0, 0))]);
    const refAreas = basePreview.tubes[tg.tube]?.areas;
    const nRings = Math.max(16, (refAreas?.length ?? 8) * 2);
    const frames = curve.computeFrenetFrames(nRings - 1, false);
    const centers: THREE.Vector3[] = [];
    for (let i = 0; i < nRings; i++) centers.push(curve.getPointAt(i / (nRings - 1)));

    const vertCount = nRings * RADIAL_SEGS;
    const positions = new Float32Array(vertCount * 3);
    const normals = new Float32Array(vertCount * 3);
    const colors = new Float32Array(vertCount * 3);
    const indices: number[] = [];
    for (let r = 0; r < nRings - 1; r++) {
      for (let s = 0; s < RADIAL_SEGS; s++) {
        const sNext = (s + 1) % RADIAL_SEGS;
        const a = r * RADIAL_SEGS + s;
        const b = r * RADIAL_SEGS + sNext;
        const c = (r + 1) * RADIAL_SEGS + s;
        const d = (r + 1) * RADIAL_SEGS + sNext;
        indices.push(a, c, b, b, c, d);
      }
    }
    const tGeom = new THREE.BufferGeometry();
    tGeom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    tGeom.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
    tGeom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    tGeom.setIndex(indices);
    staticGeoms.push(tGeom);
    const tMesh = new THREE.Mesh(tGeom, tubeMat);
    group.add(tMesh);

    tubes.push({
      tube: tg.tube,
      label: tg.label,
      inView: tg.inView !== false,
      curve,
      nRings,
      centers,
      normals: frames.normals,
      binormals: frames.binormals,
      geom: tGeom,
      mesh: tMesh,
      mid: curve.getPointAt(0.5),
    });
  }

  // 4. Live 3D sound sources (syrinx, larynx, trunk valve, whistle)
  const coreGeom = new THREE.SphereGeometry(0.32, 18, 14);
  const pulseGeom = new THREE.TorusGeometry(0.55, 0.045, 10, 32);
  staticGeoms.push(coreGeom, pulseGeom);

  const sources: SourceRig[] = [];
  initArt.sources.forEach((s, i) => {
    const colHex = SLOTS[i % SLOTS.length];
    const zOff = s.key === "left" ? -0.58 : s.key === "right" ? 0.58 : 0;
    const pos = toWorld(s.at, zOff);
    const coreMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(colHex) });
    mats.push(coreMat);
    const core = new THREE.Mesh(coreGeom, coreMat);
    core.position.copy(pos);
    group.add(core);

    const rings: THREE.Mesh[] = [];
    for (let j = 0; j < 2; j++) {
      const rMat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(colHex),
        transparent: true,
        opacity: 0.55,
        depthWrite: false,
      });
      mats.push(rMat);
      const rMesh = new THREE.Mesh(pulseGeom, rMat);
      rMesh.position.copy(pos);
      group.add(rMesh);
      rings.push(rMesh);
    }

    sources.push({ key: s.key, label: s.label, pos, core, rings, phase: i * 0.35, peak: 0 });
  });

  // 5. Airflow particle stream along airways
  const flowPos = new Float32Array(FLOW_COUNT * 3);
  const flowGeom = new THREE.BufferGeometry();
  flowGeom.setAttribute("position", new THREE.BufferAttribute(flowPos, 3));
  const flowMat = new THREE.PointsMaterial({
    color: realistic ? 0xffc6d1 : 0x8fd3ff,
    size: 0.19,
    transparent: true,
    opacity: 0.55,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  staticGeoms.push(flowGeom);
  mats.push(flowMat);
  const flow = new THREE.Points(flowGeom, flowMat);
  group.add(flow);

  const flowSeeds = Array.from({ length: FLOW_COUNT }, (_, i) => ({
    tubeIdx: tubes.length > 0 ? i % tubes.length : 0,
    u: (i * 0.371) % 1,
    speed: 0.25 + ((i * 0.193) % 0.35),
    radial: 0.08 + ((i * 0.117) % 0.18),
    angle: i * 2.39996,
  }));

  const updateArticulation = (rawParam: (key: string) => number, dt: number) => {
    if (articParams.length === 0) return;
    const alpha = 1 - Math.exp(-Math.max(0.001, dt) / 0.032);
    let dirty = false;
    for (const key of articParams) {
      const pd = def.params.find((p) => p.key === key);
      const raw = rawParam(key);
      const norm = pd && pd.max > pd.min ? (raw - pd.min) / (pd.max - pd.min) : raw;
      const next = smoothArtic[key] + alpha * (norm - smoothArtic[key]);
      smoothArtic[key] = next;
      if (Math.abs(next - lastArtic[key]) > 0.012) dirty = true;
    }
    if (!dirty) return;
    for (const key of articParams) lastArtic[key] = smoothArtic[key];

    const art = articulateVisual(vis, (k) => smoothArtic[k] ?? 0);

    // Rebuild sculpted 3D body shell & contour with live jaw/beak/sac/trunk pose (dispose previous synchronously!)
    const nextPts = smoothClosed(art.silhouette, 6).map((p) => toWorld(p));
    const nextBody = makeBodyGeoms(nextPts, realistic);
    bodyMesh.geometry.dispose();
    bodyMesh.geometry = nextBody.bodyGeom;
    if (outlineLine && nextBody.outlineGeom) {
      outlineLine.geometry.dispose();
      outlineLine.geometry = nextBody.outlineGeom;
    }
    if (edgesSegs && nextBody.edgesGeom) {
      edgesSegs.geometry.dispose();
      edgesSegs.geometry = nextBody.edgesGeom;
    }

    // Update articulated anatomical part meshes (e.g. bullfrog gular sac, elk stretched pharynx)
    const dynPartIdx = vis.inflate?.partIdx ?? vis.stretch?.partIdx;
    if (dynPartIdx !== undefined) {
      const pr = partRigs.find((r) => r.partIdx === dynPartIdx);
      const ap = art.parts[dynPartIdx];
      if (pr && ap && ap.pts.length >= 3) {
        const nextP = makePartGeom(smoothClosed(ap.pts, 4).map((p) => toWorld(p)));
        pr.mesh.geometry.dispose();
        pr.mesh.geometry = nextP;
      }
    }

    // Update articulated 3D airway tube curves & Frenet frames
    for (const at of art.tubes) {
      const tr = tubes.find((t) => t.tube === at.tube);
      if (!tr) continue;
      const zOff = at.tube === "bronchusL" ? -0.58 : at.tube === "bronchusR" ? 0.58 : 0;
      const ctrl = at.path.map((p) => toWorld(p, zOff));
      tr.curve = new THREE.CatmullRomCurve3(ctrl.length >= 2 ? ctrl : [ctrl[0], ctrl[0].clone().add(new THREE.Vector3(0.5, 0, 0))]);
      const frames = tr.curve.computeFrenetFrames(tr.nRings - 1, false);
      for (let i = 0; i < tr.nRings; i++) tr.centers[i].copy(tr.curve.getPointAt(i / (tr.nRings - 1)));
      tr.normals = frames.normals;
      tr.binormals = frames.binormals;
      tr.mid.copy(tr.curve.getPointAt(0.5));
    }

    // Update articulated 3D sound sources (e.g. elk descending larynx)
    for (const asrc of art.sources) {
      const sr = sources.find((s) => s.key === asrc.key);
      if (!sr) continue;
      const zOff = asrc.key === "left" ? -0.58 : asrc.key === "right" ? 0.58 : 0;
      sr.pos.copy(toWorld(asrc.at, zOff));
      sr.core.position.copy(sr.pos);
      for (const rm of sr.rings) rm.position.copy(sr.pos);
    }
  };

  return {
    def,
    realistic,
    scale,
    cx,
    cy,
    exaggerate: vis.tubeScale ?? 1.6,
    group,
    bodyMesh,
    outlineLine,
    edgesSegs,
    partRigs,
    tubes,
    sources,
    flow,
    flowSeeds,
    articParams,
    smoothArtic,
    lastArtic,
    updateArticulation,
    dispose: () => {
      bodyMesh.geometry.dispose();
      outlineLine?.geometry.dispose();
      edgesSegs?.geometry.dispose();
      for (const pr of partRigs) pr.mesh.geometry.dispose();
      for (const g of staticGeoms) g.dispose();
      for (const m of mats) m.dispose();
    },
  };
}

export function CreatureView3D() {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const creatureId = useStore((s) => s.creature);
  const realistic = useStore((s) => s.view.style === "realistic");
  const [failed, setFailed] = useState(false);

  const rigRef = useRef<BuiltCreature | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const wrap = wrapRef.current!;
    const glCanvas = document.createElement("canvas");
    let gl: THREE.WebGLRenderer;
    try {
      gl = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: true, alpha: false, powerPreference: "high-performance" });
    } catch {
      setFailed(true);
      return;
    }

    if (realistic) {
      gl.outputColorSpace = THREE.SRGBColorSpace;
      gl.toneMapping = THREE.ACESFilmicToneMapping;
      gl.toneMappingExposure = 1.18;
    } else {
      gl.outputColorSpace = THREE.LinearSRGBColorSpace;
    }
    gl.setClearColor(0x000000, 1);

    const scene = new THREE.Scene();
    sceneRef.current = scene;
    const envMap = realistic ? createBioEnvMap(gl) : null;
    if (envMap) scene.environment = envMap;

    const hemi = new THREE.HemisphereLight(realistic ? 0xffeef4 : 0x6ec3ff, realistic ? 0x160f1c : 0x05101d, realistic ? 0.9 : 0.75);
    const key = new THREE.DirectionalLight(realistic ? 0xfff3eb : 0xc6e9ff, realistic ? 2.1 : 1.5);
    key.position.set(16, 18, 22);
    const rim = new THREE.DirectionalLight(realistic ? 0x89d6ff : 0x4fb6f2, realistic ? 1.15 : 1.1);
    rim.position.set(-18, 8, -14);
    scene.add(hemi, key, rim);

    const camera = new THREE.PerspectiveCamera(32, 1, 0.5, 250);
    camera.position.copy(HOME_POS);
    const controls = new OrbitControls(camera, canvas);
    controls.target.copy(HOME_TARGET);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.7;
    controls.zoomSpeed = 0.8;
    controls.screenSpacePanning = true;
    controls.minDistance = 12;
    controls.maxDistance = 75;
    controls.update();

    const tween = {
      on: true,
      t: 0,
      dur: 0.7,
      p0: new THREE.Vector3(0.5, 0.8, 27.5),
      q0: new THREE.Vector3(0, 0, 0),
      p1: HOME_POS.clone(),
      q1: HOME_TARGET.clone(),
    };
    const cancelTween = () => {
      tween.on = false;
    };
    controls.addEventListener("start", cancelTween);
    const onDblClick = () => {
      tween.on = true;
      tween.t = 0;
      tween.p0.copy(camera.position);
      tween.q0.copy(controls.target);
      tween.p1.copy(HOME_POS);
      tween.q1.copy(HOME_TARGET);
    };
    canvas.addEventListener("dblclick", onDblClick);

    const tmpCol = new THREE.Color();
    const idleCol = new THREE.Color(realistic ? 0xc97d8e : 0x2674a6);
    const tmpP = new THREE.Vector3();
    const tmpProj = new THREE.Vector3();

    const buildForCurrent = () => {
      const def = creatureById(useStore.getState().creature);
      if (!def) return;
      if (rigRef.current) {
        scene.remove(rigRef.current.group);
        rigRef.current.dispose();
        rigRef.current = null;
      }
      const next = buildCreatureRig(def, realistic);
      rigRef.current = next;
      scene.add(next.group);
    };
    buildForCurrent();

    let w = 1, h = 1;
    const resize = () => {
      const rect = wrap.getBoundingClientRect();
      w = Math.max(1, Math.round(rect.width));
      h = Math.max(1, Math.round(rect.height));
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      gl.setPixelRatio(dpr);
      gl.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(wrap);

    let raf = 0;
    let last = performance.now();
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const dt = Math.min(0.05, Math.max(0.001, (now - last) / 1000));
      last = now;

      const st = useStore.getState();
      if (!rigRef.current || rigRef.current.def.id !== st.creature) {
        buildForCurrent();
      }
      const rig = rigRef.current;

      if (tween.on) {
        tween.t += dt;
        const u = Math.min(1, tween.t / tween.dur);
        const k = ease(u);
        camera.position.lerpVectors(tween.p0, tween.p1, k);
        controls.target.lerpVectors(tween.q0, tween.q1, k);
        if (u >= 1) tween.on = false;
      }
      controls.update();

      if (rig) {
        const live = liveTelemetry(rig.def.id);
        const tele = live ?? previewTelemetry(rig.def, st.cparams[rig.def.id]);
        const active = Boolean(live && (live.call || live.gate > 0.05 || live.outRms > 0.005));

        // Real-time 3D jaw/beak opening, vocal-sac inflation, trunk lift, and larynx descent
        rig.updateArticulation((key) => {
          const pd = rig.def.params.find((p) => p.key === key);
          return live ? (live.params[key] ?? pd?.default ?? 0) : (st.cparams[rig.def.id]?.[key] ?? pd?.default ?? 0);
        }, dt);

        // Update 3D airway tube radii & acoustic pressure heatmap colors
        for (const tr of rig.tubes) {
          const data = tele.tubes[tr.tube];
          if (!data) continue;
          const nData = data.areas.length;
          if (nData === 0) continue;
          const posAttr = tr.geom.getAttribute("position") as THREE.BufferAttribute;
          const normAttr = tr.geom.getAttribute("normal") as THREE.BufferAttribute;
          const colAttr = tr.geom.getAttribute("color") as THREE.BufferAttribute;
          const pArr = posAttr.array as Float32Array;
          const nArr = normAttr.array as Float32Array;
          const cArr = colAttr.array as Float32Array;

          for (let i = 0; i < tr.nRings; i++) {
            const u = i / Math.max(1, tr.nRings - 1);
            const fIdx = u * (nData - 1);
            const i0 = Math.floor(fIdx);
            const i1 = Math.min(nData - 1, i0 + 1);
            const frac = fIdx - i0;
            const area = data.areas[i0] * (1 - frac) + data.areas[i1] * frac;
            const rms = data.rms[i0] * (1 - frac) + data.rms[i1] * frac;
            const rad = Math.max(0.16, Math.min(1.85, Math.sqrt(Math.max(0.01, area) / Math.PI) * rig.scale * rig.exaggerate));
            const lvl = live && st.view.pressure ? Math.pow(pressureLevel(rms * 0.6), 0.85) : 0;
            if (live && st.view.pressure && lvl > 0.02) {
              tmpCol.set(heat(lvl));
            } else {
              tmpCol.copy(idleCol);
            }

            const c = tr.centers[i];
            const nn = tr.normals[i];
            const bn = tr.binormals[i];
            for (let s = 0; s < RADIAL_SEGS; s++) {
              const ang = (s / RADIAL_SEGS) * Math.PI * 2;
              const ca = Math.cos(ang);
              const sa = Math.sin(ang);
              const nx = nn.x * ca + bn.x * sa;
              const ny = nn.y * ca + bn.y * sa;
              const nz = nn.z * ca + bn.z * sa;
              const idx = (i * RADIAL_SEGS + s) * 3;
              pArr[idx] = c.x + nx * rad;
              pArr[idx + 1] = c.y + ny * rad;
              pArr[idx + 2] = c.z + nz * rad;
              nArr[idx] = nx;
              nArr[idx + 1] = ny;
              nArr[idx + 2] = nz;
              cArr[idx] = tmpCol.r;
              cArr[idx + 1] = tmpCol.g;
              cArr[idx + 2] = tmpCol.b;
            }
          }
          posAttr.needsUpdate = true;
          normAttr.needsUpdate = true;
          colAttr.needsUpdate = true;
        }

        // Update glowing sound sources
        const pp = rig.def.params.find((p) => p.role === "pitch");
        const pitch = pp ? (live ? (live.params[pp.key] ?? pp.default) : (st.cparams[rig.def.id]?.[pp.key] ?? pp.default)) : 200;
        const rate = 1.2 + 4.8 * Math.max(0, Math.min(1, Math.log(Math.max(10, pitch) / 10) / Math.log(900)));
        for (const sr of rig.sources) {
          const raw = Math.max(0, Math.min(1, live?.source[sr.key] ?? 0));
          sr.peak = Math.max(raw, sr.peak * Math.exp(-dt / 0.18));
          sr.phase = (sr.phase + dt * rate) % 1;
          sr.core.scale.setScalar(0.85 + 0.9 * sr.peak);
          sr.rings.forEach((rm, j) => {
            const u = (sr.phase + j / sr.rings.length) % 1;
            const mat = rm.material as THREE.MeshBasicMaterial;
            rm.visible = sr.peak > 0.04;
            if (rm.visible) {
              rm.lookAt(camera.position);
              rm.scale.setScalar(0.55 + u * (1.8 + 1.4 * sr.peak));
              mat.opacity = (1 - u) * Math.min(1, sr.peak * 1.4) * 0.72;
            }
          });
        }

        // Update airflow particles
        rig.flow.visible = st.view.particles && rig.tubes.length > 0;
        if (rig.flow.visible) {
          const fAttr = rig.flow.geometry.getAttribute("position") as THREE.BufferAttribute;
          const fArr = fAttr.array as Float32Array;
          const speedBoost = active ? 2.4 + Math.min(3.5, (live?.outRms ?? 0) * 14) : 0.35;
          const fMat = rig.flow.material as THREE.PointsMaterial;
          fMat.opacity = active ? 0.8 : 0.25;
          rig.flowSeeds.forEach((seed, i) => {
            seed.u = (seed.u + dt * seed.speed * speedBoost) % 1;
            const tr = rig.tubes[seed.tubeIdx % rig.tubes.length];
            tr.curve.getPointAt(seed.u, tmpP);
            const rOff = seed.radial * (0.6 + 0.8 * Math.sin(seed.u * Math.PI));
            fArr[i * 3] = tmpP.x + Math.cos(seed.angle + seed.u * 6) * rOff;
            fArr[i * 3 + 1] = tmpP.y + Math.sin(seed.angle + seed.u * 6) * rOff;
            fArr[i * 3 + 2] = tmpP.z + Math.sin(seed.angle * 1.7 + seed.u * 5) * rOff;
          });
          fAttr.needsUpdate = true;
        }
      }

      gl.render(scene, camera);
      const scaleX = canvas.width / w;
      const scaleY = canvas.height / h;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(glCanvas, 0, 0, canvas.width, canvas.height);

      // Clean projected anatomical labels when Labels/HUD overlay is toggled on
      if (rig && st.view.calipers && !recording.on) {
        ctx.setTransform(scaleX, 0, 0, scaleY, 0, 0);
        const drawTag = (text: string, worldPos: THREE.Vector3, color: string) => {
          tmpProj.copy(worldPos).project(camera);
          if (tmpProj.z > 1 || tmpProj.z < -1) return;
          const sx = (tmpProj.x * 0.5 + 0.5) * w;
          const sy = (-tmpProj.y * 0.5 + 0.5) * h;
          if (sx < 10 || sx > w - 40 || sy < 14 || sy > h - 14) return;
          label(ctx, text.toUpperCase(), sx + 10, sy - 6, { size: LABEL_MIN, color, ls: 0.14 });
        };
        for (const tr of rig.tubes) {
          if (tr.label && tr.inView) drawTag(tr.label, tr.mid, TEXT.secondary);
        }
        rig.sources.forEach((sr, i) => drawTag(sr.label, sr.pos, SLOTS[i % SLOTS.length]));
      }
    };
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.removeEventListener("start", cancelTween);
      canvas.removeEventListener("dblclick", onDblClick);
      controls.dispose();
      if (rigRef.current) {
        scene.remove(rigRef.current.group);
        rigRef.current.dispose();
        rigRef.current = null;
      }
      if (envMap) envMap.dispose();
      sceneRef.current = null;
      gl.dispose();
      gl.forceContextLoss();
    };
  }, [realistic]);

  // Rebuild immediately when creatureId changes
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    const def = creatureById(creatureId);
    if (!def) return;
    if (rigRef.current) {
      scene.remove(rigRef.current.group);
      rigRef.current.dispose();
    }
    const next = buildCreatureRig(def, realistic);
    rigRef.current = next;
    scene.add(next.group);
  }, [creatureId, realistic]);

  if (failed) return <CreatureView />;
  return (
    <div ref={wrapRef} className="anatomy three">
      <canvas
        ref={canvasRef}
        aria-label="Creature vocal tract in 3D. Drag to turn, scroll or pinch to zoom, double-click to reset view."
        role="img"
      />
    </div>
  );
}
