/**
 * Per-preset character accessories / wardrobe for Universal Throat's 15 built-in voices.
 * Custom / cloned voices and "default" return `null` so cloned speakers keep the clean default look.
 *
 * Renders lightweight procedural 3D accessories in both:
 *  - RealisticAnatomy3D (studio PBR materials anchored to the cutaway throat / neck / nose / cheek)
 *  - Anatomy3D (luminous vector-themed wireframe/translucent accents anchored to the full 3D head)
 *
 * Also exposes a lightweight 2D side-profile overlay helper for AnatomyRenderer.
 */
import * as THREE from "three";
import type { HumanArtic, HumanFrame } from "../../wasm/types.ts";
import type { VoiceModel } from "../analysis.ts";
import { bodyPoint } from "./profile.ts";

export type AccessoryKind =
  | "pearl_set"        // zh_qinghe: 清禾 · 珍珠项链 + 珍珠耳坠
  | "gold_glasses"     // zh_suyin: 素音 · 金丝细框眼镜
  | "star_ribbon"      // zh_xinglan: 星岚 · 星芒丝带颈链 + 星光发卡
  | "broadcast_mic"    // zh_chenye: 沉野 · 复古播音麦 + 丝绒领结
  | "cloud_scarf"      // zh_yunzhou: 云舟 · 浅蓝云纹围巾
  | "monocle_stache"   // ml: ML · 绅士小胡子 + 单片眼镜
  | "round_glasses"    // mf: MF · 圆框眼镜 + 暖棕高领
  | "neck_headphones"  // mh: MH · 颈挂监听耳机
  | "cateye_choker"    // fi: FI · 猫眼眼镜 + 丝绒颈链
  | "silver_hoop"      // fa: FA · 银色极简耳环 + 吊坠项链
  | "pink_bow"         // fc: FC · 柔粉蝴蝶结丝带
  | "sakura_clip"      // ja_haruka: 春香 · 樱花发饰 + 细丝带
  | "sailor_tie"       // ja_aoi: 葵 · 靛蓝水手领结
  | "rect_glasses_tie" // ja_kenji: 健司 · 黑框方镜 + 领带
  | "earcuff_chain";   // ja_ren: 莲 · 银色耳骨夹 + 细链吊坠

export interface VoiceAccessorySpec {
  id: string;
  kind: AccessoryKind;
  accent: string;
  accentHex: number;
  secondaryHex: number;
  labelZh: string;
  labelEn: string;
  labelJa: string;
}

export const VOICE_ACCESSORIES: Readonly<Record<string, VoiceAccessorySpec>> = {
  // ---- Mandarin (5)
  zh_qinghe: {
    id: "zh_qinghe",
    kind: "pearl_set",
    accent: "#f4d8b8",
    accentHex: 0xf7efe4,
    secondaryHex: 0xe6bf7a,
    labelZh: "珍珠耳饰",
    labelEn: "Pearl Set",
    labelJa: "パール",
  },
  zh_suyin: {
    id: "zh_suyin",
    kind: "gold_glasses",
    accent: "#e6b978",
    accentHex: 0xe6b978,
    secondaryHex: 0x8fb8ff,
    labelZh: "金丝眼镜",
    labelEn: "Gold Glasses",
    labelJa: "金縁メガネ",
  },
  zh_xinglan: {
    id: "zh_xinglan",
    kind: "star_ribbon",
    accent: "#93c5fd",
    accentHex: 0x93c5fd,
    secondaryHex: 0xfef08a,
    labelZh: "星芒颈链",
    labelEn: "Star Ribbon",
    labelJa: "星リボン",
  },
  zh_chenye: {
    id: "zh_chenye",
    kind: "broadcast_mic",
    accent: "#d95363",
    accentHex: 0xb93848,
    secondaryHex: 0xd4af68,
    labelZh: "播音麦与领结",
    labelEn: "Studio Mic & Bowtie",
    labelJa: "マイク＆蝶ネクタイ",
  },
  zh_yunzhou: {
    id: "zh_yunzhou",
    kind: "cloud_scarf",
    accent: "#7dd3fc",
    accentHex: 0x5ab8e8,
    secondaryHex: 0xe0f2fe,
    labelZh: "云纹围巾",
    labelEn: "Cloud Scarf",
    labelJa: "マフラー",
  },

  // ---- English (6)
  ml: {
    id: "ml",
    kind: "monocle_stache",
    accent: "#d4a359",
    accentHex: 0xd4a359,
    secondaryHex: 0x3b2c26,
    labelZh: "单片镜与胡须",
    labelEn: "Monocle & Mustache",
    labelJa: "モノクル＆口ひげ",
  },
  mf: {
    id: "mf",
    kind: "round_glasses",
    accent: "#d98a54",
    accentHex: 0xc87a44,
    secondaryHex: 0x6b4228,
    labelZh: "圆框镜与高领",
    labelEn: "Round Glasses",
    labelJa: "丸メガネ",
  },
  mh: {
    id: "mh",
    kind: "neck_headphones",
    accent: "#60a5fa",
    accentHex: 0x3b82f6,
    secondaryHex: 0x1e293b,
    labelZh: "监听耳机",
    labelEn: "Studio Headphones",
    labelJa: "ヘッドホン",
  },
  fi: {
    id: "fi",
    kind: "cateye_choker",
    accent: "#e879a8",
    accentHex: 0x9d2b57,
    secondaryHex: 0xf4a8c8,
    labelZh: "猫眼镜与颈链",
    labelEn: "Cat-Eye & Choker",
    labelJa: "キャットアイ＆チョーカー",
  },
  fa: {
    id: "fa",
    kind: "silver_hoop",
    accent: "#e2e8f0",
    accentHex: 0xe2e8f0,
    secondaryHex: 0x93c5fd,
    labelZh: "银色吊坠",
    labelEn: "Silver Pendant",
    labelJa: "シルバーペンダント",
  },
  fc: {
    id: "fc",
    kind: "pink_bow",
    accent: "#f9a8d4",
    accentHex: 0xf48fb1,
    secondaryHex: 0xfce7f3,
    labelZh: "蝴蝶结丝带",
    labelEn: "Silk Bow",
    labelJa: "シルクリボン",
  },

  // ---- Japanese (4)
  ja_haruka: {
    id: "ja_haruka",
    kind: "sakura_clip",
    accent: "#fda4af",
    accentHex: 0xfda4af,
    secondaryHex: 0xfef08a,
    labelZh: "樱花发饰",
    labelEn: "Sakura Blossom",
    labelJa: "桜ヘアピン",
  },
  ja_aoi: {
    id: "ja_aoi",
    kind: "sailor_tie",
    accent: "#818cf8",
    accentHex: 0x4f46e5,
    secondaryHex: 0xf8fafc,
    labelZh: "水手领结",
    labelEn: "Sailor Ribbon",
    labelJa: "セーラーリボン",
  },
  ja_kenji: {
    id: "ja_kenji",
    kind: "rect_glasses_tie",
    accent: "#94a3b8",
    accentHex: 0x334155,
    secondaryHex: 0x64748b,
    labelZh: "方框镜与领带",
    labelEn: "Glasses & Tie",
    labelJa: "メガネ＆ネクタイ",
  },
  ja_ren: {
    id: "ja_ren",
    kind: "earcuff_chain",
    accent: "#5eead4",
    accentHex: 0xcbd5e1,
    secondaryHex: 0x2dd4bf,
    labelZh: "银链耳骨夹",
    labelEn: "Silver Chain & Cuff",
    labelJa: "チェーン＆イヤーカフ",
  },
};

/** Returns the preset accessory spec for built-in presets, or null for default / cloned custom voices. */
export function getVoiceAccessory(presetId: string | null | undefined): VoiceAccessorySpec | null {
  if (!presetId || presetId === "default") return null;
  return VOICE_ACCESSORIES[presetId] ?? null;
}

// ------------------------------------------------------------------ 3D Procedural Accessory Builder

type StyleMode = "realistic" | "vector";

interface BuiltRig {
  group: THREE.Group;
  geometries: THREE.BufferGeometry[];
  materials: THREE.Material[];
}

function makeMat(
  hex: number,
  style: StyleMode,
  opts: {
    metalness?: number;
    roughness?: number;
    opacity?: number;
    emissive?: number;
    emissiveIntensity?: number;
    clearcoat?: number;
    wireframe?: boolean;
  } = {},
): THREE.Material {
  if (style === "vector") {
    return new THREE.MeshBasicMaterial({
      color: hex,
      transparent: true,
      opacity: opts.opacity ?? 0.85,
      wireframe: opts.wireframe ?? false,
      side: THREE.DoubleSide,
    });
  }
  const transparent = (opts.opacity ?? 1) < 0.99;
  return new THREE.MeshPhysicalMaterial({
    color: hex,
    metalness: opts.metalness ?? 0.2,
    roughness: opts.roughness ?? 0.35,
    clearcoat: opts.clearcoat ?? 0.45,
    clearcoatRoughness: 0.2,
    transparent,
    opacity: opts.opacity ?? 1,
    emissive: new THREE.Color(opts.emissive ?? 0x000000),
    emissiveIntensity: opts.emissiveIntensity ?? 0,
    side: THREE.DoubleSide,
  });
}

function buildAccessoryMesh(spec: VoiceAccessorySpec, style: StyleMode, facing: 1 | -1): BuiltRig {
  const group = new THREE.Group();
  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  const trackG = <T extends THREE.BufferGeometry>(g: T): T => {
    geometries.push(g);
    return g;
  };
  const trackM = <T extends THREE.Material>(m: T): T => {
    materials.push(m);
    return m;
  };
  const addMesh = (g: THREE.BufferGeometry, m: THREE.Material, pos?: [number, number, number], rot?: [number, number, number], scale?: [number, number, number]) => {
    const mesh = new THREE.Mesh(g, m);
    if (pos) mesh.position.set(pos[0], pos[1], pos[2]);
    if (rot) mesh.rotation.set(rot[0], rot[1], rot[2]);
    if (scale) mesh.scale.set(scale[0], scale[1], scale[2]);
    mesh.renderOrder = 8;
    group.add(mesh);
    return mesh;
  };

  // Coordinate anchor helpers (in template cm; scaled by `k` at update time):
  // Realistic mode frames y in [-0.6 .. 14.5], Vector mode frames full head y in [-4.5 .. 23].
  const farSign = -facing; // far side of cutaway face (-1 when facing=+1)
  const isReal = style === "realistic";
  const neckY = isReal ? 0.65 : 0.35;
  const neckFrontX = 3.05;
  const neckCenterX = -0.5;
  const neckRx = 3.65;
  const neckRz = 3.85;

  // Eyewear anchor: sits right on the nose bridge
  const glassY = isReal ? 13.05 : 15.15;
  const glassX = isReal ? 7.65 : 7.35;
  const lensZ = isReal ? 2.15 : 2.65;

  // Temple / ear anchor
  const earX = isReal ? 1.8 : -3.8;
  const earY = isReal ? 10.6 : 10.6;
  const earZ = farSign * (isReal ? 4.35 : 5.65);

  const templeX = isReal ? 3.5 : 1.5;
  const templeY = isReal ? 12.6 : 17.6;
  const templeZ = farSign * (isReal ? 4.15 : 6.1);

  // Helper: elliptical collar/necklace ring around the neck
  const addNeckRing = (
    y: number,
    tubeR: number,
    mat: THREE.Material,
    rxScale = 1,
    rzScale = 1,
    arcStart = -Math.PI * 0.72,
    arcEnd = Math.PI * 0.72,
  ) => {
    const pts: THREE.Vector3[] = [];
    const steps = 28;
    for (let i = 0; i <= steps; i++) {
      const th = arcStart + ((arcEnd - arcStart) * i) / steps;
      const x = neckCenterX + Math.cos(th) * neckRx * rxScale;
      const z = Math.sin(th) * neckRz * rzScale * (isReal ? -facing : 1);
      // Slight dip at the front throat
      const dip = -0.35 * Math.pow(Math.max(0, Math.cos(th)), 2);
      pts.push(new THREE.Vector3(x, y + dip, z));
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    const geom = trackG(new THREE.TubeGeometry(curve, 32, tubeR, 10, false));
    addMesh(geom, mat);
  };

  // Helper: 3D bowtie / ribbon bow at front of neck
  const addBow = (x: number, y: number, bowMat: THREE.Material, knotMat: THREE.Material, size = 1.0) => {
    const wingG = trackG(new THREE.ConeGeometry(0.55 * size, 1.25 * size, 12));
    // Left & right wings oriented along +/-Z
    addMesh(wingG, bowMat, [x + 0.15, y, 0.72 * size], [Math.PI / 2, 0, 0], [0.55, 1, 1]);
    addMesh(wingG, bowMat, [x + 0.15, y, -0.72 * size], [-Math.PI / 2, 0, 0], [0.55, 1, 1]);
    const knotG = trackG(new THREE.SphereGeometry(0.32 * size, 12, 10));
    addMesh(knotG, knotMat, [x + 0.22, y, 0], undefined, [0.75, 1.0, 1.1]);
  };

  // Helper: eyeglasses (round, gold half-rim, cat-eye, or rectangular)
  const addGlasses = (
    variant: "gold" | "round" | "cateye" | "rect",
    frameMat: THREE.Material,
    lensMat: THREE.Material,
  ) => {
    const r = variant === "round" ? 1.28 : variant === "gold" ? 1.22 : 1.18;
    const bridgeCurve = new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(glassX + 0.35, glassY + 0.15, -lensZ + r * 0.85),
      new THREE.Vector3(glassX + 0.95, glassY + 0.38, 0),
      new THREE.Vector3(glassX + 0.35, glassY + 0.15, lensZ - r * 0.85),
    );
    addMesh(trackG(new THREE.TubeGeometry(bridgeCurve, 14, 0.08, 8, false)), frameMat);

    for (const s of [1, -1]) {
      const zc = s * lensZ;
      if (variant === "rect") {
        // Sleek rectangular frame
        const w = 1.35, h = 0.92;
        const pts = [
          new THREE.Vector3(glassX + 0.12, glassY + h * 0.5, zc - w * 0.5),
          new THREE.Vector3(glassX + 0.12, glassY + h * 0.5, zc + w * 0.5),
          new THREE.Vector3(glassX + 0.12, glassY - h * 0.5, zc + w * 0.5),
          new THREE.Vector3(glassX + 0.12, glassY - h * 0.5, zc - w * 0.5),
        ];
        const curve = new THREE.CatmullRomCurve3(pts, true, "catmullrom", 0.2);
        addMesh(trackG(new THREE.TubeGeometry(curve, 28, 0.095, 8, true)), frameMat);
        const lensG = trackG(new THREE.PlaneGeometry(w * 0.94, h * 0.9));
        addMesh(lensG, lensMat, [glassX + 0.12, glassY, zc], [0, Math.PI / 2, 0]);
      } else {
        const rimG = trackG(
          new THREE.TorusGeometry(
            r,
            variant === "gold" ? 0.065 : variant === "cateye" ? 0.095 : 0.09,
            10,
            28,
            variant === "gold" ? Math.PI * 1.45 : Math.PI * 2,
          ),
        );
        const rim = addMesh(rimG, frameMat, [glassX + 0.12, glassY, zc], [0, Math.PI / 2, variant === "gold" ? -0.4 : 0]);
        if (variant === "cateye") {
          rim.scale.set(1.12, 0.82, 1);
          // Upswept outer corner accent
          const wingG = trackG(new THREE.ConeGeometry(0.18, 0.65, 8));
          addMesh(wingG, frameMat, [glassX + 0.1, glassY + 0.55, zc + s * 1.15], [s * -0.95, 0, 0]);
        }
        const lensG = trackG(new THREE.CircleGeometry(r * 0.94, 24));
        addMesh(
          lensG,
          lensMat,
          [glassX + 0.12, glassY, zc],
          [0, Math.PI / 2, 0],
          variant === "cateye" ? [1.1, 0.8, 1] : undefined,
        );
      }
      // Temple arm sweeping back toward the ear (full on far side, shortened on near cutaway in realistic mode)
      const armEndX = isReal && s === facing ? glassX - 3.6 : glassX - 7.8;
      const armCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(glassX + 0.08, glassY + 0.18, zc + s * r * 0.95),
        new THREE.Vector3((glassX + armEndX) * 0.5, glassY + 0.12, s * (lensZ + r * 1.08)),
        new THREE.Vector3(armEndX, glassY - 0.35, s * (lensZ + r * 0.95)),
      ]);
      addMesh(trackG(new THREE.TubeGeometry(armCurve, 14, 0.065, 8, false)), frameMat);
    }
  };

  // Helper: 4-point star gem
  const addStar = (pos: [number, number, number], size: number, mat: THREE.Material) => {
    const g = trackG(new THREE.OctahedronGeometry(size, 0));
    addMesh(g, mat, pos, [0, 0, 0], [0.5, 1.35, 0.5]);
    addMesh(g, mat, pos, [Math.PI / 2, 0, 0], [0.5, 1.35, 0.5]);
  };

  switch (spec.kind) {
    case "pearl_set": {
      const pearlMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.15, roughness: 0.15, clearcoat: 1.0 }));
      const goldMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.85, roughness: 0.22 }));
      // String of glowing pearls around the neck
      const pearlG = trackG(new THREE.SphereGeometry(0.24, 14, 12));
      const count = 19;
      for (let i = 0; i < count; i++) {
        const u = i / (count - 1);
        const th = -Math.PI * 0.68 + u * Math.PI * 1.36;
        const x = neckCenterX + Math.cos(th) * neckRx * 1.02;
        const z = Math.sin(th) * neckRz * 1.02 * (isReal ? -facing : 1);
        const dip = -0.55 * Math.pow(Math.max(0, Math.cos(th)), 2);
        addMesh(pearlG, pearlMat, [x, neckY + 0.2 + dip, z]);
      }
      // Delicate pearl drop earring on the far side (and both sides in vector mode)
      const sides = isReal ? [farSign] : [1, -1];
      for (const s of sides) {
        const ez = s * Math.abs(earZ);
        addMesh(trackG(new THREE.TorusGeometry(0.22, 0.045, 8, 16)), goldMat, [earX, earY, ez], [0, Math.PI / 2, 0]);
        addMesh(trackG(new THREE.SphereGeometry(0.32, 14, 12)), pearlMat, [earX, earY - 0.52, ez]);
      }
      break;
    }

    case "gold_glasses": {
      const goldMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.88, roughness: 0.18 }));
      const lensMat = trackM(makeMat(spec.secondaryHex, style, { opacity: 0.16, roughness: 0.05, metalness: 0.1 }));
      addGlasses("gold", goldMat, lensMat);
      break;
    }

    case "star_ribbon": {
      const ribMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.15, roughness: 0.45, emissive: 0x3b82f6, emissiveIntensity: 0.15 }));
      const starMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.7, roughness: 0.15, emissive: 0xfef08a, emissiveIntensity: 0.55 }));
      addNeckRing(neckY + 0.35, 0.18, ribMat, 1.0, 1.0);
      addStar([neckFrontX + 0.32, neckY - 0.05, 0], 0.42, starMat);
      // Star clip near temple
      addStar([templeX, templeY, templeZ], 0.52, starMat);
      addStar([templeX - 0.65, templeY + 0.38, templeZ * 0.98], 0.32, ribMat);
      break;
    }

    case "broadcast_mic": {
      const bowMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.1, roughness: 0.65 }));
      const goldMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.85, roughness: 0.22 }));
      const bodyMat = trackM(makeMat(0x272a34, style, { metalness: 0.65, roughness: 0.32 }));
      const grillMat = trackM(makeMat(0x94a3b8, style, { metalness: 0.8, roughness: 0.25, wireframe: style === "vector" }));
      // Velvet bowtie at collar
      addNeckRing(neckY + 0.15, 0.14, bowMat, 0.98, 0.98);
      addBow(neckFrontX + 0.15, neckY - 0.12, bowMat, goldMat, 1.05);
      // Vintage condenser broadcast microphone poised cleanly in front of mouth (offset to far side so lips stay unobstructed)
      const mx = 10.35, my = 6.95, mz = farSign * 1.45;
      addMesh(trackG(new THREE.CylinderGeometry(0.46, 0.42, 1.25, 16)), bodyMat, [mx, my - 0.55, mz], [0, 0, 0.18]);
      addMesh(trackG(new THREE.SphereGeometry(0.5, 16, 12)), grillMat, [mx - 0.12, my + 0.18, mz], undefined, [0.95, 1.25, 0.95]);
      addMesh(trackG(new THREE.TorusGeometry(0.48, 0.06, 8, 20)), goldMat, [mx - 0.06, my - 0.02, mz], [Math.PI / 2, 0.18, 0]);
      // Slender boom arm curving downward out of the way
      const boomCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(mx + 0.12, my - 1.15, mz),
        new THREE.Vector3(mx - 0.6, my - 3.6, mz * 1.15),
        new THREE.Vector3(mx - 3.2, my - 6.2, mz * 1.3),
      ]);
      addMesh(trackG(new THREE.TubeGeometry(boomCurve, 18, 0.085, 8, false)), bodyMat);
      break;
    }

    case "cloud_scarf": {
      const scarfMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.05, roughness: 0.72 }));
      const trimMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.05, roughness: 0.6 }));
      // Soft layered scarf loops around neck
      addNeckRing(neckY + 0.25, 0.44, scarfMat, 1.08, 1.06, -Math.PI * 0.78, Math.PI * 0.78);
      addNeckRing(neckY - 0.35, 0.36, trimMat, 1.12, 1.1, -Math.PI * 0.68, Math.PI * 0.68);
      // Trailing scarf tail draping down the front-side
      const tailCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(neckFrontX + 0.25, neckY - 0.15, farSign * 1.1),
        new THREE.Vector3(neckFrontX + 0.7, neckY - 1.4, farSign * 1.45),
        new THREE.Vector3(neckFrontX + 0.45, neckY - 2.9, farSign * 1.65),
      ]);
      addMesh(trackG(new THREE.TubeGeometry(tailCurve, 16, 0.34, 10, false)), scarfMat, undefined, undefined, [0.55, 1, 1.25]);
      break;
    }

    case "monocle_stache": {
      const brassMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.88, roughness: 0.2 }));
      const lensMat = trackM(makeMat(0xfef3c7, style, { opacity: 0.16, roughness: 0.06 }));
      const hairMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.08, roughness: 0.75 }));
      // Classic handlebar mustache resting neatly on the upper lip / philtrum
      for (const s of [1, -1]) {
        const mCurve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(7.45, 9.95, 0),
          new THREE.Vector3(7.25, 9.85, s * 0.85),
          new THREE.Vector3(6.8, 9.65, s * 1.65),
          new THREE.Vector3(6.65, 9.95, s * 2.15),
        ]);
        addMesh(trackG(new THREE.TubeGeometry(mCurve, 16, 0.22, 8, false)), hairMat, undefined, undefined, [0.85, 1.05, 1]);
      }
      // Gold monocle on the far eye (or right eye in vector mode) with a delicate chain
      const mz = farSign * lensZ;
      addMesh(trackG(new THREE.TorusGeometry(1.18, 0.085, 10, 28)), brassMat, [glassX + 0.15, glassY, mz], [0, Math.PI / 2, 0]);
      addMesh(trackG(new THREE.CircleGeometry(1.12, 24)), lensMat, [glassX + 0.15, glassY, mz], [0, Math.PI / 2, 0]);
      const chainCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(glassX + 0.05, glassY - 0.55, mz + farSign * 1.05),
        new THREE.Vector3(glassX - 1.5, glassY - 3.8, mz + farSign * 1.5),
        new THREE.Vector3(glassX - 3.6, neckY + 0.4, mz + farSign * 1.2),
      ]);
      addMesh(trackG(new THREE.TubeGeometry(chainCurve, 18, 0.04, 6, false)), brassMat);
      break;
    }

    case "round_glasses": {
      const frameMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.35, roughness: 0.35 }));
      const lensMat = trackM(makeMat(0xfff7ed, style, { opacity: 0.14, roughness: 0.06 }));
      const knitMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.05, roughness: 0.82 }));
      addGlasses("round", frameMat, lensMat);
      // Warm ribbed turtleneck collar ring
      addNeckRing(neckY + 0.15, 0.42, knitMat, 1.04, 1.04, -Math.PI * 0.78, Math.PI * 0.78);
      addNeckRing(neckY - 0.55, 0.4, knitMat, 1.08, 1.08, -Math.PI * 0.75, Math.PI * 0.75);
      break;
    }

    case "neck_headphones": {
      const bandMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.5, roughness: 0.35 }));
      const accentMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.7, roughness: 0.2, emissive: spec.accentHex, emissiveIntensity: 0.25 }));
      const padMat = trackM(makeMat(0x111827, style, { metalness: 0.1, roughness: 0.8 }));
      // Headband resting around the back & sides of the neck
      addNeckRing(neckY + 0.1, 0.28, bandMat, 1.18, 1.15, Math.PI * 0.22, Math.PI * 1.78);
      // Earcups resting casually on either side of the front-lower neck
      for (const s of [1, -1]) {
        const cx = neckFrontX - 0.35;
        const cy = neckY - 0.25;
        const cz = s * 3.1;
        addMesh(trackG(new THREE.CylinderGeometry(1.1, 1.1, 0.55, 22)), padMat, [cx, cy, cz], [Math.PI / 2, 0, s * 0.35]);
        addMesh(trackG(new THREE.CylinderGeometry(0.88, 0.96, 0.38, 22)), bandMat, [cx, cy, cz + s * 0.28], [Math.PI / 2, 0, s * 0.35]);
        addMesh(trackG(new THREE.TorusGeometry(0.76, 0.07, 8, 22)), accentMat, [cx, cy, cz + s * 0.46], [0, s * 0.35, 0]);
      }
      break;
    }

    case "cateye_choker": {
      const frameMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.35, roughness: 0.25 }));
      const lensMat = trackM(makeMat(spec.secondaryHex, style, { opacity: 0.14, roughness: 0.06 }));
      const velvetMat = trackM(makeMat(0x6b1b3a, style, { metalness: 0.08, roughness: 0.82 }));
      const gemMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.3, roughness: 0.1, emissive: 0xe879a8, emissiveIntensity: 0.4 }));
      addGlasses("cateye", frameMat, lensMat);
      addNeckRing(neckY + 0.45, 0.24, velvetMat, 1.0, 1.0);
      addMesh(trackG(new THREE.OctahedronGeometry(0.32, 0)), gemMat, [neckFrontX + 0.32, neckY + 0.1, 0], undefined, [0.55, 1.1, 0.85]);
      break;
    }

    case "silver_hoop": {
      const silverMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.92, roughness: 0.14 }));
      const dropMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.35, roughness: 0.12, emissive: 0x60a5fa, emissiveIntensity: 0.3 }));
      // Minimalist silver chain & teardrop pendant
      addNeckRing(neckY + 0.25, 0.08, silverMat, 1.01, 1.01);
      addMesh(trackG(new THREE.OctahedronGeometry(0.34, 1)), dropMat, [neckFrontX + 0.26, neckY - 0.32, 0], undefined, [0.55, 1.35, 0.65]);
      // Sleek silver hoop earring
      const sides = isReal ? [farSign] : [1, -1];
      for (const s of sides) {
        addMesh(trackG(new THREE.TorusGeometry(0.62, 0.065, 10, 24)), silverMat, [earX, earY - 0.45, s * Math.abs(earZ)], [0, Math.PI / 2, 0]);
      }
      break;
    }

    case "pink_bow": {
      const ribMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.12, roughness: 0.45 }));
      const lightMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.1, roughness: 0.35 }));
      addNeckRing(neckY + 0.3, 0.18, ribMat, 1.0, 1.0);
      addBow(neckFrontX + 0.18, neckY - 0.05, ribMat, lightMat, 1.15);
      // Two delicate ribbon tails
      for (const s of [1, -1]) {
        const tail = new THREE.CatmullRomCurve3([
          new THREE.Vector3(neckFrontX + 0.32, neckY - 0.12, s * 0.18),
          new THREE.Vector3(neckFrontX + 0.52, neckY - 1.15, s * 0.48),
          new THREE.Vector3(neckFrontX + 0.38, neckY - 2.15, s * 0.68),
        ]);
        addMesh(trackG(new THREE.TubeGeometry(tail, 12, 0.12, 8, false)), ribMat, undefined, undefined, [0.45, 1, 1.2]);
      }
      break;
    }

    case "sakura_clip": {
      const petalMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.08, roughness: 0.38, emissive: 0xfb7185, emissiveIntensity: 0.18 }));
      const centerMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.4, roughness: 0.25, emissive: 0xfef08a, emissiveIntensity: 0.35 }));
      // 5-petal sakura blossom near temple
      const petalG = trackG(new THREE.SphereGeometry(0.42, 12, 10));
      for (let i = 0; i < 5; i++) {
        const ang = (i * Math.PI * 2) / 5;
        const px = templeX + Math.cos(ang) * 0.56;
        const py = templeY + Math.sin(ang) * 0.56;
        addMesh(petalG, petalMat, [px, py, templeZ], [0, 0, ang], [1.15, 0.72, 0.32]);
      }
      addMesh(trackG(new THREE.SphereGeometry(0.24, 10, 10)), centerMat, [templeX, templeY, templeZ + farSign * 0.12]);
      // Thin blush neck ribbon
      addNeckRing(neckY + 0.3, 0.13, petalMat, 1.0, 1.0);
      break;
    }

    case "sailor_tie": {
      const indigoMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.12, roughness: 0.5 }));
      const trimMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.1, roughness: 0.4 }));
      // Crisp sailor collar band with white stripe + front ribbon tie
      addNeckRing(neckY + 0.3, 0.28, indigoMat, 1.04, 1.04);
      addNeckRing(neckY + 0.48, 0.08, trimMat, 1.07, 1.07);
      addBow(neckFrontX + 0.22, neckY - 0.1, indigoMat, trimMat, 1.05);
      for (const s of [1, -1]) {
        const tail = new THREE.CatmullRomCurve3([
          new THREE.Vector3(neckFrontX + 0.35, neckY - 0.15, s * 0.22),
          new THREE.Vector3(neckFrontX + 0.58, neckY - 1.35, s * 0.55),
          new THREE.Vector3(neckFrontX + 0.45, neckY - 2.45, s * 0.78),
        ]);
        addMesh(trackG(new THREE.TubeGeometry(tail, 12, 0.16, 8, false)), indigoMat, undefined, undefined, [0.45, 1, 1.2]);
      }
      break;
    }

    case "rect_glasses_tie": {
      const frameMat = trackM(makeMat(0x1e293b, style, { metalness: 0.45, roughness: 0.3 }));
      const lensMat = trackM(makeMat(0xe2e8f0, style, { opacity: 0.14, roughness: 0.05 }));
      const tieMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.15, roughness: 0.5 }));
      const clipMat = trackM(makeMat(0xdbeafe, style, { metalness: 0.85, roughness: 0.18 }));
      addGlasses("rect", frameMat, lensMat);
      // Collar band + neat necktie knot & blade
      addNeckRing(neckY + 0.25, 0.18, tieMat, 1.0, 1.0);
      addMesh(trackG(new THREE.CylinderGeometry(0.32, 0.22, 0.58, 6)), tieMat, [neckFrontX + 0.26, neckY - 0.15, 0], [0, 0, -0.15], [0.7, 1, 1.1]);
      addMesh(trackG(new THREE.BoxGeometry(0.18, 2.3, 0.62)), tieMat, [neckFrontX + 0.42, neckY - 1.48, 0], [0, 0, 0.08]);
      // Tiny silver tie bar
      addMesh(trackG(new THREE.BoxGeometry(0.24, 0.12, 0.74)), clipMat, [neckFrontX + 0.45, neckY - 1.35, 0]);
      break;
    }

    case "earcuff_chain": {
      const silverMat = trackM(makeMat(spec.accentHex, style, { metalness: 0.9, roughness: 0.16 }));
      const jadeMat = trackM(makeMat(spec.secondaryHex, style, { metalness: 0.3, roughness: 0.18, emissive: 0x14b8a6, emissiveIntensity: 0.35 }));
      // Minimalist silver chain + vertical bar pendant
      addNeckRing(neckY + 0.2, 0.095, silverMat, 1.02, 1.02);
      addMesh(trackG(new THREE.BoxGeometry(0.14, 1.15, 0.34)), silverMat, [neckFrontX + 0.28, neckY - 0.72, 0]);
      addMesh(trackG(new THREE.BoxGeometry(0.18, 0.38, 0.16)), jadeMat, [neckFrontX + 0.32, neckY - 0.72, 0]);
      // Twin silver ear cuffs
      const sides = isReal ? [farSign] : [1, -1];
      for (const s of sides) {
        const ez = s * Math.abs(earZ);
        addMesh(trackG(new THREE.TorusGeometry(0.38, 0.075, 8, 18, Math.PI * 1.35)), silverMat, [earX, earY + 0.35, ez], [0, Math.PI / 2, 0.4]);
        addMesh(trackG(new THREE.TorusGeometry(0.32, 0.065, 8, 18, Math.PI * 1.35)), jadeMat, [earX, earY - 0.12, ez], [0, Math.PI / 2, 0.4]);
      }
      break;
    }
  }

  return { group, geometries, materials };
}

/**
 * Manages the active 3D preset accessory group inside RealisticAnatomy3D or Anatomy3D.
 * Lazily rebuilds only when presetId or facing changes, and stays invisible when presetId
 * is null, "default", or a custom/cloned voice.
 */
export class VoiceAccessories3D {
  readonly group = new THREE.Group();
  private activeKey = "";
  private rig: BuiltRig | null = null;
  private readonly style: StyleMode;

  constructor(style: StyleMode) {
    this.style = style;
  }

  update(presetId: string | null | undefined, model: VoiceModel, _f: HumanFrame, _a: HumanArtic, facing: 1 | -1): void {
    const spec = getVoiceAccessory(presetId);
    if (!spec) {
      this.group.visible = false;
      return;
    }
    const key = `${spec.id}:${facing}`;
    if (key !== this.activeKey) {
      this.clearRig();
      this.rig = buildAccessoryMesh(spec, this.style, facing);
      this.group.add(this.rig.group);
      this.activeKey = key;
    }
    this.group.visible = true;
    const k = model.tract.scale;
    const ph = model.bodyParams.pharynx;
    this.group.scale.set(k, k, k);
    // Align vertically with body's pharynx proportion if female/child
    this.group.position.set(0, (1 - ph) * 0.45 * k, 0);
  }

  private clearRig(): void {
    if (!this.rig) return;
    this.group.remove(this.rig.group);
    for (const g of this.rig.geometries) g.dispose();
    for (const m of this.rig.materials) m.dispose();
    this.rig = null;
    this.activeKey = "";
  }

  dispose(): void {
    this.clearRig();
  }
}

// ------------------------------------------------------------------ 2D Midsagittal Overlay Helper

/** Draws a crisp, subtle 2D side-profile accessory on the 2D AnatomyRenderer canvas. */
export function drawVoiceAccessory2D(
  ctx: CanvasRenderingContext2D,
  presetId: string | null | undefined,
  model: VoiceModel,
  X: (p: { x: number; y: number }) => number,
  Y: (p: { x: number; y: number }) => number,
  scale: number,
): void {
  const spec = getVoiceAccessory(presetId);
  if (!spec) return;
  const B = bodyPoint(model);
  const k = model.tract.scale;
  const px = (x: number, y: number): [number, number] => {
    const p = B(x, y);
    return [X(p), Y(p)];
  };

  ctx.save();
  ctx.strokeStyle = spec.accent;
  ctx.fillStyle = spec.accent;
  ctx.lineWidth = Math.max(1.5, 0.12 * k * scale);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const drawGlasses2D = (shape: "round" | "rect" | "gold" | "cateye") => {
    const [gx, gy] = px(7.6, 15.1);
    const [tx, ty] = px(-2.6, 14.3);
    const r = 1.05 * k * scale;
    ctx.beginPath();
    if (shape === "rect") {
      ctx.roundRect(gx - r * 0.85, gy - r * 0.65, r * 1.7, r * 1.3, r * 0.22);
    } else if (shape === "cateye") {
      ctx.ellipse(gx, gy, r * 0.95, r * 0.72, -0.18, 0, Math.PI * 2);
    } else {
      ctx.arc(gx, gy, r, 0, Math.PI * 2);
    }
    ctx.globalAlpha = 0.16;
    ctx.fill();
    ctx.globalAlpha = 0.9;
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(gx - r * 0.9, gy - r * 0.15);
    ctx.lineTo(tx, ty);
    ctx.stroke();
  };

  const drawBow2D = (nx: number, ny: number) => {
    const [x, y] = px(nx, ny);
    const s = 0.75 * k * scale;
    ctx.globalAlpha = 0.9;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + s * 1.1, y - s * 0.65);
    ctx.lineTo(x + s * 1.1, y + s * 0.65);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, s * 0.28, 0, Math.PI * 2);
    ctx.fill();
  };

  const drawCollar2D = (ny: number, thick = 0.24) => {
    const [x0, y0] = px(-5.8, ny + 0.5);
    const [x1, y1] = px(2.9, ny);
    ctx.globalAlpha = 0.85;
    ctx.lineWidth = Math.max(2, thick * k * scale);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.quadraticCurveTo((x0 + x1) * 0.5, y1 + 0.35 * k * scale, x1, y1);
    ctx.stroke();
  };

  switch (spec.kind) {
    case "pearl_set": {
      ctx.globalAlpha = 0.9;
      for (let i = 0; i < 7; i++) {
        const u = i / 6;
        const [x, y] = px(-5.0 + u * 8.0, 0.8 - Math.sin(u * Math.PI) * 0.45);
        ctx.beginPath();
        ctx.arc(x, y, 0.24 * k * scale, 0, Math.PI * 2);
        ctx.fill();
      }
      break;
    }
    case "gold_glasses":
      drawGlasses2D("gold");
      break;
    case "star_ribbon": {
      drawCollar2D(0.8, 0.18);
      const [sx, sy] = px(3.4, 0.6);
      const r = 0.45 * k * scale;
      ctx.beginPath();
      ctx.moveTo(sx, sy - r);
      ctx.lineTo(sx + r * 0.35, sy - r * 0.35);
      ctx.lineTo(sx + r, sy);
      ctx.lineTo(sx + r * 0.35, sy + r * 0.35);
      ctx.lineTo(sx, sy + r);
      ctx.lineTo(sx - r * 0.35, sy + r * 0.35);
      ctx.lineTo(sx - r, sy);
      ctx.lineTo(sx - r * 0.35, sy - r * 0.35);
      ctx.closePath();
      ctx.fill();
      break;
    }
    case "broadcast_mic": {
      drawBow2D(3.1, 0.6);
      const [mx, my] = px(10.0, 7.2);
      const r = 0.55 * k * scale;
      ctx.globalAlpha = 0.9;
      ctx.beginPath();
      ctx.roundRect(mx - r * 0.65, my - r * 1.1, r * 1.3, r * 2.1, r * 0.65);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(mx, my + r);
      ctx.lineTo(mx - r * 1.4, my + r * 4.5);
      ctx.stroke();
      break;
    }
    case "cloud_scarf":
      drawCollar2D(0.5, 0.48);
      break;
    case "monocle_stache": {
      drawGlasses2D("round");
      const [mx, my] = px(7.6, 10.1);
      ctx.lineWidth = Math.max(2, 0.28 * k * scale);
      ctx.beginPath();
      ctx.moveTo(mx, my);
      ctx.quadraticCurveTo(mx - 0.8 * k * scale, my + 0.35 * k * scale, mx - 1.4 * k * scale, my - 0.15 * k * scale);
      ctx.stroke();
      break;
    }
    case "round_glasses":
      drawGlasses2D("round");
      drawCollar2D(0.3, 0.42);
      break;
    case "neck_headphones": {
      drawCollar2D(0.4, 0.28);
      const [cx, cy] = px(2.2, 0.2);
      ctx.beginPath();
      ctx.arc(cx, cy, 0.95 * k * scale, 0, Math.PI * 2);
      ctx.globalAlpha = 0.25;
      ctx.fill();
      ctx.globalAlpha = 0.9;
      ctx.stroke();
      break;
    }
    case "cateye_choker":
      drawGlasses2D("cateye");
      drawCollar2D(0.9, 0.22);
      break;
    case "silver_hoop": {
      drawCollar2D(0.7, 0.12);
      const [ex, ey] = px(-3.6, 10.2);
      ctx.beginPath();
      ctx.arc(ex, ey, 0.58 * k * scale, 0, Math.PI * 2);
      ctx.stroke();
      break;
    }
    case "pink_bow":
      drawCollar2D(0.8, 0.18);
      drawBow2D(3.1, 0.7);
      break;
    case "sakura_clip": {
      drawCollar2D(0.8, 0.14);
      const [fx, fy] = px(1.5, 17.2);
      const r = 0.42 * k * scale;
      ctx.globalAlpha = 0.9;
      for (let i = 0; i < 5; i++) {
        const a = (i * Math.PI * 2) / 5;
        ctx.beginPath();
        ctx.arc(fx + Math.cos(a) * r, fy + Math.sin(a) * r, r * 0.58, 0, Math.PI * 2);
        ctx.fill();
      }
      break;
    }
    case "sailor_tie":
      drawCollar2D(0.8, 0.28);
      drawBow2D(3.1, 0.65);
      break;
    case "rect_glasses_tie":
      drawGlasses2D("rect");
      drawCollar2D(0.7, 0.2);
      break;
    case "earcuff_chain": {
      drawCollar2D(0.6, 0.12);
      const [ex, ey] = px(-3.6, 10.8);
      ctx.beginPath();
      ctx.arc(ex, ey, 0.42 * k * scale, -0.7, Math.PI * 0.9);
      ctx.stroke();
      break;
    }
  }

  ctx.restore();
}
