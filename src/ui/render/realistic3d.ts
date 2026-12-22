/**
 * Realistic (@crzytooth-inspired) 3D anatomical renderer powered by real medical CT meshes:
 * - Loads `/models/tongue-bp3d.glb` (BodyParts3D / Anatomography 4.3, CC BY-SA 2.1 Japan,
 *   adapted by OrganUI — 13 real CT structures: tongue, genioglossus, hyoglossus, geniohyoid,
 *   mylohyoid, hyoid bone, epiglottis, submandibular & sublingual glands, hypoglossal & lingual
 *   nerves, lingual artery & veins)
 * - Loop-subdivides coarse CT shells (tongue 524 -> 8,384 tris, hyoid & glands) + generates UVs
 *   + bakes local concavity Vertex AO + applies 512px Sobel normal maps, PMREM studio softbox HDRI,
 *   and view-dependent hemoglobin Subsurface Scattering (SSS)
 * - Deforms the real CT tongue, extrinsic muscles, floor of mouth, hyoid, epiglottis, and nerves
 *   in real time from CHIMERA's HumanArtic & HumanFrame
 * - Wraps the CT core inside `BioTranslucentTract`: a live translucent glass-mucosa throat, larynx,
 *   pharynx, palate/uvula, dental arches, moving lips, and vibrating vocal folds
 */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { HumanArtic, HumanFrame } from "../../wasm/types.ts";
import { NEUTRAL, restTip } from "../../wasm/engine.ts";
import type { TelemetryMessage } from "../../worklet/protocol.ts";
import type { VoiceModel } from "../analysis.ts";
import { pressureLevel } from "../colors.ts";
import { faceHandles, type FaceView, type ViewFlags } from "./anatomy.ts";
import type { BiomechTelemetry, CalloutItem } from "./realisticHud.ts";
import { applyBioSSS, createBioEnvMap, makeBoneMaps, makeGlandMaps, makeMuscleMaps, makeTongueMaps } from "./bioMaterials.ts";
import { bakeBioVertexAO, generateBioUVs, subdivideLoop } from "./meshTools.ts";
import { BioTranslucentTract } from "./translucentTract.ts";
import { AnatomyPartsOverlay3D, type PartAnchor3D } from "./partsOverlay3d.ts";
import { VoiceAccessories3D } from "./voiceAccessories.ts";

const REST_TIP = restTip(NEUTRAL.jaw, NEUTRAL.tbX, NEUTRAL.tbY);

/** GLB unit -> CHIMERA body cm alignment (BodyParts3D 4.3 scale=0.034 mm^-1 -> ~2.82 cm/unit). */
const BP3D_SCALE = 2.82;
const BP3D_OX = 0.95;
const BP3D_OY = 7.42;
const FLOW_COUNT = 72;

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

function clamp01(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

interface DeformablePart {
  id: string;
  mesh: THREE.Mesh;
  geom: THREE.BufferGeometry;
  rest: Float32Array;
  pos: Float32Array;
  /** Whether normals should be recomputed when deformed (expensive on 9k-vert meshes; throttled cleanly) */
  recomputeNormals: boolean;
}

export class RealisticAnatomy3D {
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(30, 1, 0.5, 400);
  private readonly root = new THREE.Group();
  /** Aligned container for the 13 BodyParts3D CT meshes (rotation.y = +PI/2 maps GLB +Z -> CHIMERA +X). */
  private readonly bp3dGroup = new THREE.Group();
  private readonly tract = new BioTranslucentTract();
  private readonly partsOverlay = new AnatomyPartsOverlay3D();
  private readonly accessories = new VoiceAccessories3D("realistic");

  facing: 1 | -1 = 1;
  centred = false;
  compact = false;
  private width = 1;
  private height = 1;
  private disposed = false;
  private loaded = false;

  // Materials, textures & env map
  private envMap: THREE.Texture | null = null;
  private readonly textures: THREE.Texture[] = [];
  private readonly materials: THREE.Material[] = [];
  private readonly geometries: THREE.BufferGeometry[] = [];

  private readonly tongueMat: THREE.MeshPhysicalMaterial;
  private readonly muscleMat: THREE.MeshPhysicalMaterial;
  private readonly deepMuscleMat: THREE.MeshPhysicalMaterial;
  private readonly boneMat: THREE.MeshPhysicalMaterial;
  private readonly epiglottisMat: THREE.MeshPhysicalMaterial;
  private readonly glandMat: THREE.MeshPhysicalMaterial;
  private readonly nerveXiiMat: THREE.MeshPhysicalMaterial;
  private readonly nerveV3Mat: THREE.MeshPhysicalMaterial;
  private readonly arteryMat: THREE.MeshPhysicalMaterial;
  private readonly veinMat: THREE.MeshPhysicalMaterial;
  private readonly pressureMat: THREE.MeshBasicMaterial;
  private readonly flowMat: THREE.PointsMaterial;

  // Deformable CT parts & rigid CT parts
  private readonly deformables: DeformablePart[] = [];
  private hyoidMesh: THREE.Mesh | null = null;
  private submandMesh: THREE.Mesh | null = null;
  private sublingMesh: THREE.Mesh | null = null;
  private lastArticSig = "";

  // Acoustic pressure glow & airflow particles
  private readonly pressureOrbs: THREE.Mesh[] = [];
  private readonly flowGeom: THREE.BufferGeometry;
  private readonly flowPos: Float32Array;
  private readonly flowPhase = new Float32Array(FLOW_COUNT);
  private readonly flowLat = new Float32Array(FLOW_COUNT);
  private readonly flowPoints: THREE.Points;

  // Live 3D anchors for HUD callouts
  private tipWorld = new THREE.Vector3();
  private velumWorld = new THREE.Vector3();
  private glottisWorld = new THREE.Vector3();
  private readonly tmp = new THREE.Vector3();

  constructor(autoLoadUrl: string | null = `${import.meta.env.BASE_URL}models/tongue-bp3d.glb`) {
    this.scene.add(this.root);

    // GLB +Z (anterior) -> CHIMERA +X (forward), GLB +Y -> +Y, GLB +X -> -Z
    this.bp3dGroup.rotation.y = Math.PI / 2;
    this.root.add(this.bp3dGroup);
    this.root.add(this.tract.group);
    this.root.add(this.partsOverlay.group);
    this.root.add(this.accessories.group);

    // ---- Studio Biological Lighting (crzytooth / Octane medical aesthetic)
    const hemi = new THREE.HemisphereLight(0xffe9ee, 0x26080d, 0.45);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfff5ed, 2.75);
    key.position.set(18, 28, 24);
    this.scene.add(key);

    const fill = new THREE.DirectionalLight(0xffdae2, 0.95);
    fill.position.set(-16, 12, 22);
    this.scene.add(fill);

    const rim = new THREE.DirectionalLight(0xbcd8ff, 1.5);
    rim.position.set(-22, 16, -24);
    this.scene.add(rim);

    const sssBounce = new THREE.PointLight(0xd92e44, 3.6, 55, 1.35);
    sssBounce.position.set(2, -3, -4);
    this.scene.add(sssBounce);

    // ---- 512px Procedural Biological Maps + PBR Materials + SSS
    const tMaps = makeTongueMaps();
    const mMaps = makeMuscleMaps();
    const bMaps = makeBoneMaps();
    const gMaps = makeGlandMaps();
    this.textures.push(
      tMaps.map, tMaps.normalMap, tMaps.roughnessMap,
      mMaps.map, mMaps.normalMap, mMaps.roughnessMap,
      bMaps.map, bMaps.normalMap, bMaps.roughnessMap,
      gMaps.map, gMaps.normalMap, gMaps.roughnessMap,
    );

    this.tongueMat = new THREE.MeshPhysicalMaterial({
      map: tMaps.map,
      normalMap: tMaps.normalMap,
      normalScale: new THREE.Vector2(1.3, 1.3),
      roughnessMap: tMaps.roughnessMap,
      roughness: 0.9,
      metalness: 0.0,
      clearcoat: 0.98,
      clearcoatRoughness: 0.1,
      ior: 1.4,
      sheen: 0.48,
      sheenRoughness: 0.36,
      sheenColor: new THREE.Color(0xffb8c2),
      envMapIntensity: 1.35,
      vertexColors: true,
    });
    applyBioSSS(this.tongueMat, 0xff2b40, 0.56);

    this.muscleMat = new THREE.MeshPhysicalMaterial({
      map: mMaps.map,
      normalMap: mMaps.normalMap,
      normalScale: new THREE.Vector2(1.65, 1.65),
      roughnessMap: mMaps.roughnessMap,
      roughness: 0.92,
      metalness: 0.0,
      clearcoat: 0.92,
      clearcoatRoughness: 0.16,
      ior: 1.4,
      sheen: 0.36,
      sheenColor: new THREE.Color(0xffa4b0),
      envMapIntensity: 1.25,
      vertexColors: true,
    });
    applyBioSSS(this.muscleMat, 0xe82438, 0.48);

    // Slightly deeper crimson-rose tone for floor-of-mouth muscles (mylohyoid / geniohyoid) for visual separation
    this.deepMuscleMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xe6c8cc),
      map: mMaps.map,
      normalMap: mMaps.normalMap,
      normalScale: new THREE.Vector2(1.45, 1.45),
      roughnessMap: mMaps.roughnessMap,
      roughness: 0.94,
      metalness: 0.0,
      clearcoat: 0.85,
      clearcoatRoughness: 0.2,
      envMapIntensity: 1.15,
      vertexColors: true,
    });
    applyBioSSS(this.deepMuscleMat, 0xd42236, 0.42);

    this.boneMat = new THREE.MeshPhysicalMaterial({
      map: bMaps.map,
      normalMap: bMaps.normalMap,
      normalScale: new THREE.Vector2(1.15, 1.15),
      roughnessMap: bMaps.roughnessMap,
      roughness: 0.9,
      metalness: 0.0,
      clearcoat: 0.38,
      clearcoatRoughness: 0.26,
      envMapIntensity: 1.1,
      vertexColors: true,
    });

    this.epiglottisMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xf2d2c8),
      map: gMaps.map,
      normalMap: gMaps.normalMap,
      normalScale: new THREE.Vector2(0.95, 0.95),
      roughnessMap: gMaps.roughnessMap,
      roughness: 0.86,
      clearcoat: 0.92,
      clearcoatRoughness: 0.14,
      envMapIntensity: 1.25,
      vertexColors: true,
    });
    applyBioSSS(this.epiglottisMat, 0xff5a6e, 0.48);

    this.glandMat = new THREE.MeshPhysicalMaterial({
      map: gMaps.map,
      normalMap: gMaps.normalMap,
      normalScale: new THREE.Vector2(1.25, 1.25),
      roughnessMap: gMaps.roughnessMap,
      roughness: 0.88,
      clearcoat: 0.95,
      clearcoatRoughness: 0.11,
      envMapIntensity: 1.28,
      vertexColors: true,
    });
    applyBioSSS(this.glandMat, 0xff3b52, 0.46);

    // Cranial nerves CN XII (Hypoglossal) & CN V3 (Lingual): luminous violet-lavender pulsing live with speech!
    this.nerveXiiMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xc4b0ff),
      roughness: 0.26,
      clearcoat: 0.85,
      emissive: new THREE.Color(0x8b5cf6),
      emissiveIntensity: 0.45,
      envMapIntensity: 1.1,
    });
    this.nerveV3Mat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xe5b8ff),
      roughness: 0.26,
      clearcoat: 0.85,
      emissive: new THREE.Color(0xc084fc),
      emissiveIntensity: 0.35,
      envMapIntensity: 1.1,
    });

    this.arteryMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xc92234),
      roughness: 0.22,
      clearcoat: 0.92,
      clearcoatRoughness: 0.1,
      emissive: new THREE.Color(0x45050d),
      emissiveIntensity: 0.35,
    });

    this.veinMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0x3a4d8f),
      roughness: 0.24,
      clearcoat: 0.88,
      clearcoatRoughness: 0.12,
      emissive: new THREE.Color(0x10183a),
      emissiveIntensity: 0.32,
    });

    this.pressureMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0xff728a),
      transparent: true,
      opacity: 0.26,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    this.flowMat = new THREE.PointsMaterial({
      color: new THREE.Color(0xffc8d4),
      size: 0.25,
      transparent: true,
      opacity: 0.85,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    this.materials.push(
      this.tongueMat, this.muscleMat, this.deepMuscleMat, this.boneMat, this.epiglottisMat,
      this.glandMat, this.nerveXiiMat, this.nerveV3Mat, this.arteryMat, this.veinMat,
      this.pressureMat, this.flowMat,
    );

    // ---- Acoustic Pressure Orbs & Airflow Particles
    const orbGeo = new THREE.SphereGeometry(0.58, 10, 8);
    this.geometries.push(orbGeo);
    for (let i = 0; i < 16; i++) {
      const orb = new THREE.Mesh(orbGeo, this.pressureMat.clone());
      this.materials.push(orb.material as THREE.Material);
      orb.visible = false;
      orb.renderOrder = 2;
      this.pressureOrbs.push(orb);
      this.root.add(orb);
    }

    this.flowPos = new Float32Array(FLOW_COUNT * 3);
    for (let i = 0; i < FLOW_COUNT; i++) {
      this.flowPhase[i] = i / FLOW_COUNT;
      this.flowLat[i] = ((i * 73) % 100) / 50 - 1;
    }
    this.flowGeom = new THREE.BufferGeometry();
    this.flowGeom.setAttribute("position", new THREE.BufferAttribute(this.flowPos, 3));
    this.geometries.push(this.flowGeom);
    this.flowPoints = new THREE.Points(this.flowGeom, this.flowMat);
    this.flowPoints.frustumCulled = false;
    this.flowPoints.renderOrder = 7;
    this.root.add(this.flowPoints);

    if (autoLoadUrl) void this.loadGlbUrl(autoLoadUrl);
  }

  /** Attach procedural studio softbox PMREM env map for wet clearcoat saliva & glass highlights. */
  initEnv(renderer: THREE.WebGLRenderer): void {
    if (this.envMap) return;
    this.envMap = createBioEnvMap(renderer);
    this.scene.environment = this.envMap;
  }

  /** Fetch and bind `/models/tongue-bp3d.glb` asynchronously. */
  async loadGlbUrl(url: string): Promise<void> {
    try {
      const res = await fetch(url);
      if (!res.ok) return;
      const buf = await res.arrayBuffer();
      if (this.disposed) return;
      await this.loadGlbBuffer(buf);
    } catch {
      // keep translucent tract active if model fetch fails
    }
  }

  /** Parse a GLB ArrayBuffer directly (also usable in unit tests without fetch). */
  async loadGlbBuffer(buf: ArrayBuffer): Promise<void> {
    const loader = new GLTFLoader();
    const gltf = await loader.parseAsync(buf, "");
    if (this.disposed) return;
    this.installMedicalScene(gltf.scene);
    this.loaded = true;
  }

  get modelLoaded(): boolean {
    return this.loaded;
  }

  private installMedicalScene(scene: THREE.Group): void {
    const meshes: THREE.Mesh[] = [];
    scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) meshes.push(obj);
    });

    for (const src of meshes) {
      const id = (src.name || src.parent?.name || "").toLowerCase();
      let geom = src.geometry.clone();

      // Smoothly Loop-subdivide coarse BodyParts3D shells (276-vert tongue -> 8,384 tris; hyoid & glands -> silky smooth)
      if (id === "tongue") {
        const sub = subdivideLoop(geom, 2);
        geom.dispose();
        geom = sub;
        // Subtle organic dorsal median sulcus indentation along GLB midline (lx ≈ 0, ly > -0.1)
        const p = geom.getAttribute("position") as THREE.BufferAttribute;
        for (let i = 0; i < p.count; i++) {
          const lx = p.getX(i), ly = p.getY(i), lz = p.getZ(i);
          if (ly > -0.05 && lz > -0.1 && lz < 1.55) {
            const sulcus = Math.exp(-Math.pow(lx / 0.11, 2)) * Math.sin(clamp01((lz + 0.1) / 1.65) * Math.PI);
            p.setY(i, ly - sulcus * 0.065);
          }
        }
        p.needsUpdate = true;
      } else if (id === "hyoid-bone" || id === "submandibular-glands" || id === "sublingual-glands") {
        const sub = subdivideLoop(geom, 1);
        geom.dispose();
        geom = sub;
      }

      // Assign biological material, UVs & baked concavity Vertex AO per anatomical structure
      let mat: THREE.Material = this.muscleMat;
      let uvMode: "tongue" | "muscle" | "box" = "box";
      let aoTint: [number, number, number] = [0.28, 0.13, 0.15];
      let aoStrength = 0.72;

      if (id === "tongue") {
        mat = this.tongueMat;
        uvMode = "tongue";
        aoTint = [0.25, 0.10, 0.13];
        aoStrength = 0.78;
      } else if (id === "genioglossus" || id === "hyoglossus") {
        mat = this.muscleMat;
        uvMode = "muscle";
        aoTint = [0.26, 0.11, 0.14];
        aoStrength = 0.76;
      } else if (id === "geniohyoid" || id === "mylohyoid") {
        mat = this.deepMuscleMat;
        uvMode = "muscle";
        aoTint = [0.24, 0.11, 0.14];
        aoStrength = 0.74;
      } else if (id === "hyoid-bone") {
        mat = this.boneMat;
        uvMode = "box";
        aoTint = [0.46, 0.38, 0.30];
        aoStrength = 0.58;
      } else if (id === "epiglottis") {
        mat = this.epiglottisMat;
        uvMode = "box";
        aoTint = [0.34, 0.17, 0.18];
        aoStrength = 0.68;
      } else if (id === "submandibular-glands" || id === "sublingual-glands") {
        mat = this.glandMat;
        uvMode = "box";
        aoTint = [0.32, 0.15, 0.17];
        aoStrength = 0.72;
      } else if (id === "hypoglossal-nerves") {
        mat = this.nerveXiiMat;
        aoStrength = 0;
      } else if (id === "lingual-nerves") {
        mat = this.nerveV3Mat;
        aoStrength = 0;
      } else if (id === "lingual-artery") {
        mat = this.arteryMat;
        aoStrength = 0;
      } else if (id === "lingual-veins") {
        mat = this.veinMat;
        aoStrength = 0;
      }

      generateBioUVs(geom, uvMode);
      if (aoStrength > 0) bakeBioVertexAO(geom, aoTint, aoStrength);
      else geom.computeVertexNormals();

      this.geometries.push(geom);
      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = id;
      mesh.frustumCulled = false;
      this.bp3dGroup.add(mesh);

      // Register deformable vs rigid animated CT parts
      const posAttr = geom.getAttribute("position") as THREE.BufferAttribute;
      const posArr = posAttr.array as Float32Array;
      if (
        id === "tongue" ||
        id === "genioglossus" ||
        id === "hyoglossus" ||
        id === "geniohyoid" ||
        id === "mylohyoid" ||
        id === "epiglottis" ||
        id === "hypoglossal-nerves" ||
        id === "lingual-nerves" ||
        id === "lingual-artery" ||
        id === "lingual-veins"
      ) {
        this.deformables.push({
          id,
          mesh,
          geom,
          rest: new Float32Array(posArr),
          pos: posArr,
          recomputeNormals: true,
        });
      } else if (id === "hyoid-bone") {
        this.hyoidMesh = mesh;
      } else if (id === "submandibular-glands") {
        this.submandMesh = mesh;
      } else if (id === "sublingual-glands") {
        this.sublingMesh = mesh;
      }
    }
    this.lastArticSig = "";
  }

  /** Real-time soft-tissue deformation of all 13 BodyParts3D CT meshes driven by CHIMERA's articulators. */
  private deformMedicalMeshes(a: HumanArtic): void {
    if (!this.deformables.length) return;
    const sig = `${a.tbX.toFixed(5)},${a.tbY.toFixed(5)},${a.ttX.toFixed(5)},${a.ttY.toFixed(5)},${a.ttCurl.toFixed(5)},${a.lateral.toFixed(5)},${a.jaw.toFixed(5)},${a.larynx.toFixed(5)},${a.root.toFixed(5)}`;
    if (sig === this.lastArticSig) return;
    this.lastArticSig = sig;

    const inv = 1 / BP3D_SCALE;
    const dTbX = (a.tbX - NEUTRAL.tbX) * inv;
    const dTbY = (a.tbY - NEUTRAL.tbY) * inv;
    const dTtX = (a.ttX - REST_TIP.x) * inv;
    const dTtY = (a.ttY - REST_TIP.y) * inv;
    const dJaw = (a.jaw - NEUTRAL.jaw) * inv;
    const dLarynx = 0.65 * a.larynx * inv;
    const dRoot = a.root * inv;
    const curl = a.ttCurl;
    const lat = a.lateral;

    // Rigid CT parts (zero vertex loop)
    if (this.hyoidMesh) {
      this.hyoidMesh.position.set(0, dLarynx, dRoot * 0.22 - dJaw * 0.08);
    }
    if (this.submandMesh) {
      this.submandMesh.position.set(0, dLarynx * 0.45 - dJaw * 0.35, -dJaw * 0.15);
    }
    if (this.sublingMesh) {
      this.sublingMesh.position.set(0, -dJaw * 0.55 + dTbY * 0.2, dTbX * 0.15 - dJaw * 0.12);
    }

    // Soft-tissue vertex-deformed CT parts
    for (const part of this.deformables) {
      const { id, rest, pos, geom } = part;
      const n = rest.length / 3;

      if (id === "tongue") {
        for (let i = 0; i < n; i++) {
          const k3 = i * 3;
          const lx = rest[k3], ly = rest[k3 + 1], lz = rest[k3 + 2];
          const u = clamp01((lz + 0.35) / 2.02);
          const wTip = smoothstep(0.45, 0.96, u);
          const wBody = 1 - wTip * 0.7;
          const wRoot = 1 - smoothstep(0.0, 0.38, u);
          pos[k3] = lx * (1 - 0.16 * lat * Math.sin(Math.PI * u));
          pos[k3 + 1] = ly + dTbY * wBody * 0.82 + dTtY * wTip * 0.85 + curl * wTip * wTip * 0.34 - dJaw * 0.22 * u;
          pos[k3 + 2] = lz + dTbX * wBody * 0.82 + dTtX * wTip * 0.85 + dRoot * wRoot * 0.58 - curl * wTip * wTip * 0.16 - dJaw * 0.12;
        }
      } else if (id === "genioglossus") {
        for (let i = 0; i < n; i++) {
          const k3 = i * 3;
          const lx = rest[k3], ly = rest[k3 + 1], lz = rest[k3 + 2];
          const wTop = smoothstep(-0.86, -0.02, ly);
          const u = clamp01((lz + 0.12) / 1.61);
          const wTip = smoothstep(0.55, 0.98, u) * wTop;
          pos[k3] = lx;
          pos[k3 + 1] = ly + (dTbY * 0.72 + dTtY * 0.3 * wTip) * wTop - dJaw * 0.28 * (1 - wTop * 0.4);
          pos[k3 + 2] = lz + (dTbX * 0.72 + dRoot * 0.35 * (1 - u)) * wTop - dJaw * 0.12;
        }
      } else if (id === "hyoglossus") {
        for (let i = 0; i < n; i++) {
          const k3 = i * 3;
          const lx = rest[k3], ly = rest[k3 + 1], lz = rest[k3 + 2];
          const wTop = smoothstep(-0.94, -0.20, ly);
          pos[k3] = lx;
          pos[k3 + 1] = ly + dLarynx * (1 - wTop) + dTbY * 0.68 * wTop;
          pos[k3 + 2] = lz + dTbX * 0.65 * wTop + dRoot * 0.25 * (1 - wTop);
        }
      } else if (id === "geniohyoid" || id === "mylohyoid") {
        for (let i = 0; i < n; i++) {
          const k3 = i * 3;
          const lx = rest[k3], ly = rest[k3 + 1], lz = rest[k3 + 2];
          const wFront = smoothstep(0.05, 1.25, lz);
          pos[k3] = lx;
          pos[k3 + 1] = ly + dLarynx * (1 - wFront) - dJaw * 0.55 * wFront;
          pos[k3 + 2] = lz - dJaw * 0.18 * wFront;
        }
      } else if (id === "epiglottis") {
        for (let i = 0; i < n; i++) {
          const k3 = i * 3;
          const lx = rest[k3], ly = rest[k3 + 1], lz = rest[k3 + 2];
          const wLeaf = smoothstep(-1.45, -0.60, ly);
          pos[k3] = lx;
          pos[k3 + 1] = ly + dLarynx;
          pos[k3 + 2] = lz + dRoot * 0.52 * wLeaf;
        }
      } else {
        // Nerves & vessels: anterior lingual branches gently follow tongue & jaw motion
        for (let i = 0; i < n; i++) {
          const k3 = i * 3;
          const lx = rest[k3], ly = rest[k3 + 1], lz = rest[k3 + 2];
          const wAnt = smoothstep(-0.25, 1.25, lz);
          pos[k3] = lx;
          pos[k3 + 1] = ly + (dTbY * 0.52 - dJaw * 0.22) * wAnt + dLarynx * 0.35 * (1 - wAnt);
          pos[k3 + 2] = lz + dTbX * 0.52 * wAnt;
        }
      }

      geom.attributes.position.needsUpdate = true;
      if (part.recomputeNormals) {
        geom.computeVertexNormals();
      }
    }
  }

  resize(w: number, h: number): void {
    this.width = Math.max(1, w);
    this.height = Math.max(1, h);
    this.compact = w < 440;
    this.camera.aspect = this.width / this.height;
    this.camera.updateProjectionMatrix();
  }

  /** Sculptural 3/4 oblique camera framing centered on the CT tongue + translucent throat, mouth & nasal cavity. */
  poses(model: VoiceModel): { target: THREE.Vector3; side: THREE.Vector3; home: THREE.Vector3 } {
    const k = model.tract.scale;
    const center = new THREE.Vector3(2.9 * k, 6.45 * k, 0);
    const dist = 27.2 * k;
    const target = center.clone();
    const side = new THREE.Vector3(center.x, center.y + 0.6 * k, dist);
    const home = new THREE.Vector3(
      center.x + dist * 0.44,
      center.y + 1.6 * k,
      dist * 0.84 * this.facing,
    );
    return { target, side, home };
  }

  resetMotion(): void {
    for (let i = 0; i < FLOW_COUNT; i++) this.flowPhase[i] = i / FLOW_COUNT;
  }

  project(x: number, y: number, z: number): [number, number] {
    const p = this.tmp.set(x, y, z).project(this.camera);
    return [(p.x * 0.5 + 0.5) * this.width, (0.5 - p.y * 0.5) * this.height];
  }

  faceView(model: VoiceModel, f: HumanFrame, a: HumanArtic): FaceView {
    const lips = faceHandles(model, f, a).find((h) => h.id === "lips")!.pos;
    const [lx, ly] = this.project(lips.x, lips.y, 0);
    const [lx2, ly2] = this.project(lips.x + 1, lips.y, 0);
    return {
      handles: (m, fr, ar) => faceHandles(m, fr, ar),
      X: (pt) => this.project(pt.x, pt.y, 0)[0],
      Y: (pt) => this.project(pt.x, pt.y, 0)[1],
      pxPerCm: Math.max(4, Math.hypot(lx2 - lx, ly2 - ly)),
    };
  }

  callouts(a: HumanArtic, f: HumanFrame, tele: TelemetryMessage | null, tipSpeed: number, nasalEnabled = true): CalloutItem[] {
    const [tx, ty] = this.project(this.tipWorld.x, this.tipWorld.y, this.tipWorld.z);
    const [vx, vy] = this.project(this.velumWorld.x, this.velumWorld.y, this.velumWorld.z);
    const [gx, gy] = this.project(this.glottisWorld.x, this.glottisWorld.y, this.glottisWorld.z);
    const out: CalloutItem[] = [
      {
        x: tx,
        y: ty,
        text: tipSpeed > 1.5 ? `TIP · ${tipSpeed.toFixed(1)} CM/S` : `TIP · JAW ${a.jaw.toFixed(1)} CM`,
        align: tx > this.width * 0.55 ? "right" : "left",
      },
      {
        x: vx,
        y: vy,
        text: !nasalEnabled ? "VELUM · LOCKED OFF" : f.velumPort > 0.02 ? "VELUM · OPEN" : "VELUM · SHUT",
        align: "right",
      },
    ];
    if (tele && tele.t.voicing > 0.25) {
      out.push({
        x: gx,
        y: gy,
        text: `GLOTTIS · ${tele.t.f0.toFixed(0)} HZ`,
        align: "left",
      });
    }
    return out;
  }

  partsAnchors(): PartAnchor3D[] {
    return this.partsOverlay.visibleAnchors();
  }

  update(
    model: VoiceModel,
    f: HumanFrame,
    a: HumanArtic,
    tele: TelemetryMessage | null,
    view: ViewFlags & { throat?: boolean; nasalOpen?: boolean; partsMap?: boolean; hoveredPartId?: string | null },
    dt: number,
    bio?: BiomechTelemetry | null,
  ): void {
    const k = model.tract.scale;
    const nasalEnabled = view.nasalOpen !== false;

    // 1. Align & scale BodyParts3D CT assembly to current body (male/female/child)
    this.bp3dGroup.position.set(BP3D_OX * k, BP3D_OY * k, 0);
    this.bp3dGroup.scale.setScalar(BP3D_SCALE * k);
    this.deformMedicalMeshes(a);

    // Pulse CN XII (hypoglossal) & CN V3 (lingual) cranial nerve meshes live with speech activation!
    if (bio) {
      const xii = bio.nerves.find((n) => n.code === "XII")?.load ?? 0.2;
      const v3 = bio.nerves.find((n) => n.code === "V3")?.load ?? 0.15;
      this.nerveXiiMat.emissiveIntensity = 0.25 + xii * 1.45;
      this.nerveV3Mat.emissiveIntensity = 0.2 + v3 * 1.35;
    }

    // 2. Live Translucent Throat & Mouth Shell (toggleable via `view.throat`)
    const showThroat = view.throat !== false;
    this.tract.group.visible = showThroat;
    if (showThroat) {
      this.tract.update(model, f, a, tele, this.facing, nasalEnabled);
    }

    // 2b. 3D Anatomical Parts Overlay (side cavities, wavefronts & glowing beacons)
    this.partsOverlay.update(
      model,
      f,
      a,
      this.facing,
      Boolean(view.partsMap),
      view.hoveredPartId ?? null,
      this.camera,
      dt,
    );

    // 2c. Per-preset character accessories (hidden for default & cloned voices)
    this.accessories.update(view.voicePresetId, model, f, a, this.facing);

    // 3. Callout anchor updates (velumWorld at true uvula / velopharyngeal port tip, not hard-palate root)
    this.tipWorld.set(f.tip.x, f.tip.y, 0);
    const vHalf = Math.floor(f.velum.length / 2);
    const vTop = f.velum[Math.max(0, vHalf - 1)];
    const vBot = f.velum[Math.min(f.velum.length - 1, vHalf)];
    if (vTop && vBot) {
      this.velumWorld.set((vTop.x + vBot.x) * 0.5, (vTop.y + vBot.y) * 0.5, 0);
    }
    this.glottisWorld.set(f.glottis.x, f.glottis.y + 0.5 * k, 0);

    // 4. Acoustic Pressure Glow along the vocal tract lumen
    const grid = f.grid;
    const pArr = tele?.t.pressureRms;
    const showP = view.pressure && !!pArr && pArr.length > 0 && grid.length > 1;
    for (let i = 0; i < this.pressureOrbs.length; i++) {
      const orb = this.pressureOrbs[i];
      if (!showP) {
        orb.visible = false;
        continue;
      }
      const u = i / (this.pressureOrbs.length - 1);
      const gi = Math.min(grid.length - 1, Math.floor(u * (grid.length - 1)));
      const pi = Math.min(pArr!.length - 1, Math.floor(u * (pArr!.length - 1)));
      const lvl = pressureLevel(pArr![pi]);
      if (lvl < 0.08) {
        orb.visible = false;
        continue;
      }
      const g = grid[gi];
      orb.visible = true;
      orb.position.set(g.mid.x, g.mid.y, 0);
      const sc = (0.34 + lvl * 0.78) * k;
      orb.scale.set(sc, sc, sc * 1.3);
      (orb.material as THREE.MeshBasicMaterial).opacity = lvl * 0.30;
    }

    // 5. Airflow Particles streaming up the translucent throat and out through lips (and nasal cavity when velum opens!)
    const flowArr = tele?.t.flow;
    const activeFlow = view.particles && !!tele && tele.t.gate > 0.02 && grid.length > 2;
    this.flowPoints.visible = activeFlow;
    if (activeFlow) {
      const speedMul = Math.max(0.25, Math.min(2.8, tele!.t.pLung / 7));
      const effPort = nasalEnabled ? (tele ? tele.t.velumPort : f.velumPort) : 0;
      const nasalShare = effPort > 0.02 ? Math.min(0.65, effPort / (effPort + 0.28)) : 0;
      const nasalPath: readonly [number, number][] = [
        [-1.15 * k, 9.55 * k],
        [-0.75 * k, 11.15 * k],
        [1.15 * k, 12.10 * k],
        [3.60 * k, 12.25 * k],
        [6.15 * k, 11.90 * k],
        [8.20 * k, 11.18 * k],
      ];
      for (let i = 0; i < FLOW_COUNT; i++) {
        let ph = this.flowPhase[i] + dt * 0.95 * speedMul;
        if (ph >= 1) ph -= 1;
        this.flowPhase[i] = ph;
        const lat = this.flowLat[i];
        const useNasal = nasalShare > 0 && ((i * 37) % 100) / 100 < nasalShare && ph > 0.44;
        if (useNasal) {
          const nu = Math.min(1, (ph - 0.44) / 0.56);
          const nf = nu * (nasalPath.length - 1);
          const ni = Math.min(nasalPath.length - 2, Math.floor(nf));
          const fr = nf - ni;
          const x = nasalPath[ni][0] + (nasalPath[ni + 1][0] - nasalPath[ni][0]) * fr;
          const y = nasalPath[ni][1] + (nasalPath[ni + 1][1] - nasalPath[ni][1]) * fr;
          this.flowPos[i * 3] = x + Math.sin(ph * 24 + i) * 0.14 * k;
          this.flowPos[i * 3 + 1] = y + Math.cos(ph * 18 + i) * 0.18 * k;
          this.flowPos[i * 3 + 2] = lat * 0.62 * k;
        } else {
          const gi = Math.min(grid.length - 1, Math.floor(ph * (grid.length - 1)));
          const g = grid[gi];
          const spread = Math.min(1.2, Math.sqrt(Math.max(0.05, g.area) / Math.PI)) * k * 0.65;
          const jitter = flowArr && flowArr.length ? Math.min(0.24, Math.abs(flowArr[Math.min(flowArr.length - 1, Math.floor(ph * flowArr.length))]) / 1200) : 0;
          this.flowPos[i * 3] = g.mid.x + Math.sin(ph * 28 + i) * jitter * k;
          this.flowPos[i * 3 + 1] = g.mid.y + Math.cos(ph * 22 + i) * jitter * k;
          this.flowPos[i * 3 + 2] = lat * spread;
        }
      }
      this.flowGeom.attributes.position.needsUpdate = true;
    }
  }

  dispose(): void {
    this.disposed = true;
    this.tract.dispose();
    this.partsOverlay.dispose();
    this.accessories.dispose();
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    for (const t of this.textures) t.dispose();
    this.envMap?.dispose();
  }
}
