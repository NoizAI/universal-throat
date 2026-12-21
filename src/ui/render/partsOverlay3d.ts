/**
 * 3D Anatomical Parts Overlay for CHIMERA's physical vocal tract.
 *
 * Highlights and labels the 13 physical vocal-tract structures simulated in the engine
 * (side cavities, mucosal/viscothermal walls, glottal source, acoustic radiation fields,
 * and articulatory chambers) with translucent 3D cavity/wavefront meshes, glowing beacons,
 * non-overlapping leader-line callouts, and an interactive hover/click physics detail card.
 *
 * Works in both Realistic (BodyParts3D CT + BioTranslucentTract) and Vector 3D modes.
 */
import * as THREE from "three";
import type { HumanArtic, HumanFrame } from "../../wasm/types.ts";
import type { VoiceModel } from "../analysis.ts";
import type { UiLang } from "../i18n.ts";

export interface PartSpec {
  id: string;
  /** Short anatomical role badge (zh: 腔/壁/源/辐/阀, en: C/W/S/R/V, ja: 腔/壁/源/輻/弁) */
  badge: "腔" | "壁" | "源" | "辐" | "阀";
  badgeEn: "C" | "W" | "S" | "R" | "V";
  badgeJa: "腔" | "壁" | "源" | "輻" | "弁";
  zh: string;
  en: string;
  ja: string;
  shortLabel: string;
  shortLabelEn: string;
  shortLabelJa: string;
  /** Preferred label column so posterior structures stay left and anterior stay right */
  side: "left" | "right";
  /** Concise physical / acoustic mechanism shown on hover or click */
  detail: string;
  detailEn: string;
  detailJa: string;
  /** Optional female/child anatomical note shown when bodyParams.openPhase >= 0.02 */
  femaleDetail?: string;
  femaleDetailEn?: string;
  femaleDetailJa?: string;
}

export const ANATOMY_PARTS: readonly PartSpec[] = [
  {
    id: "sphenoid",
    badge: "腔",
    badgeEn: "C",
    badgeJa: "腔",
    zh: "蝶窦",
    en: "Sphenoid Sinus",
    ja: "蝶形骨洞",
    shortLabel: "蝶窦 Sphenoid",
    shortLabelEn: "Sphenoid Sinus",
    shortLabelJa: "蝶形骨洞",
    side: "left",
    detail: "7.0 cm³ 鼻顶后侧赫姆霍兹腔 · ~0.9–1.1 kHz 鼻腔反共振",
    detailEn: "7.0 cm³ posterior nasal-roof Helmholtz cavity · ~0.9–1.1 kHz nasal antiresonance",
    detailJa: "7.0 cm³ 鼻腔後上部ヘルムホルツ共鳴腔 · ~0.9–1.1 kHz 鼻腔反共鳴",
  },
  {
    id: "mucosa",
    badge: "壁",
    badgeEn: "W",
    badgeJa: "壁",
    zh: "咽壁黏膜 & 热黏损",
    en: "Pharynx Mucosa + RC Loss",
    ja: "咽頭粘膜・熱粘性損失",
    shortLabel: "咽壁黏膜/热损",
    shortLabelEn: "Pharynx Mucosa/RC",
    shortLabelJa: "咽頭粘膜/熱損",
    side: "left",
    detail: "650 Hz 非辐射咽壁黏膜谐振器 (R=18000, Q=0.9) · >2.8 kHz 被动热黏壁损 · 3.20 软组织壁",
    detailEn: "650 Hz pharyngeal mucosal resonator (R=18000, Q=0.9) · >2.8 kHz RC viscothermal loss · soft wall",
    detailJa: "650 Hz 非放射咽頭粘膜共鳴器 (R=18000, Q=0.9) · >2.8 kHz 受動熱粘性壁損",
  },
  {
    id: "vallecula",
    badge: "腔",
    badgeEn: "C",
    badgeJa: "腔",
    zh: "会厌谷",
    en: "Epiglottic Vallecula",
    ja: "喉頭蓋谷",
    shortLabel: "会厌谷 Vallecula",
    shortLabelEn: "Vallecula",
    shortLabelJa: "喉頭蓋谷",
    side: "left",
    detail: "0.50 cm³ 舌根-会厌侧腔 · ~5.0–5.5 kHz 反共振",
    detailEn: "0.50 cm³ tongue-root / epiglottis pocket · ~5.0–5.5 kHz antiresonance",
    detailJa: "0.50 cm³ 舌根-喉頭蓋側腔 · ~5.0–5.5 kHz 反共鳴",
  },
  {
    id: "piriform",
    badge: "腔",
    badgeEn: "C",
    badgeJa: "腔",
    zh: "梨状窝 (双侧)",
    en: "Piriform Fossa L/R",
    ja: "梨状陥凹 (左右)",
    shortLabel: "梨状窝 Fossa",
    shortLabelEn: "Piriform Fossa",
    shortLabelJa: "梨状陥凹",
    side: "left",
    detail: "喉上 ~2.6 cm 双侧旁支腔与左右非对称双反共振分支",
    detailEn: "Bilateral side cavities ~2.6 cm above glottis with L/R asymmetric antiresonance branch",
    detailJa: "声門上 ~2.6 cm の左右側腔と左右非対称の二重反共鳴ブランチ",
    femaleDetail: "女声解剖浅腔 0.80×（~1.45 cm，反共振移至 ~4.8 kHz 避开女声 F4）",
    femaleDetailEn: "Female 0.80x shallow fossa (~1.45 cm, ~4.8 kHz antiresonance above F4)",
    femaleDetailJa: "女性 0.80× 浅腔（~1.45 cm、反共鳴 ~4.8 kHz で女性 F4 を回避）",
  },
  {
    id: "zipper-glottis",
    badge: "源",
    badgeEn: "S",
    badgeJa: "源",
    zh: "拉链声门 & 声带腔",
    en: "Zipper Glottis + Duct",
    ja: "ジッパー声門・声帯管",
    shortLabel: "拉链声门 Glottis",
    shortLabelEn: "Zipper Glottis",
    shortLabelJa: "ジッパー声門",
    side: "left",
    detail: "Birkholz-Titze ΔP 拉链声门 · 1.58× LF 加速闭合 · Holmberg OQ · 周期同步 Re² 喷流气声",
    detailEn: "Birkholz-Titze ΔP zipper glottis · 1.58x LF closure · Holmberg OQ · pitch-sync Re² jet aspiration",
    detailJa: "Birkholz-Titze ΔP ジッパー声門 · 1.58× LF 加速閉鎖 · Holmberg OQ · 周期同期 Re² 気息",
    femaleDetail: "女声短声带腔 0.20k/0.80× 狭缝 · CT 肌 >180 Hz 高音 OQ 变薄 (0.36)",
    femaleDetailEn: "Female short glottal duct (0.20k / 0.80x slit) · CT-muscle high-F0 OQ thinning (>180 Hz)",
    femaleDetailJa: "女性短声帯管 (0.20k / 0.80× スリット) · 輪状甲状筋 >180 Hz 高域 OQ 薄化",
  },
  {
    id: "trachea-rad",
    badge: "辐",
    badgeEn: "R",
    badgeJa: "輻",
    zh: "气管胸壁辐射",
    en: "Trachea / Chest Rad",
    ja: "気管・胸壁放射",
    shortLabel: "气管胸壁辐射",
    shortLabelEn: "Trachea/Chest Rad",
    shortLabelJa: "気管・胸壁放射",
    side: "left",
    detail: "气管与胸壁低频声辐射耦合 (trachea_rad = 0.18)，增强胸腔声学体量感",
    detailEn: "Low-frequency trachea & chest-wall radiation coupling (trachea_rad = 0.18)",
    detailJa: "気管・胸壁の低域音響放射結合により胸部共鳴の厚みを再現",
  },
  {
    id: "nasal-cavity",
    badge: "腔",
    badgeEn: "C",
    badgeJa: "腔",
    zh: "鼻腔与鼻甲",
    en: "Nasal Cavity",
    ja: "鼻腔・鼻甲介",
    shortLabel: "鼻腔 Nasal",
    shortLabelEn: "Nasal Cavity",
    shortLabelJa: "鼻腔",
    side: "right",
    detail: "11.4 cm 鼻腔多段声管与三组鼻甲 · 3.8 kHz 开放鼻腔低通",
    detailEn: "11.4 cm multi-section nasal tract with 3 conchae · 3.8 kHz open nasal lowpass",
    detailJa: "11.4 cm 多段鼻腔声道と 3 鼻甲介 · 3.8 kHz 開放鼻腔ローパス",
  },
  {
    id: "maxillary",
    badge: "腔",
    badgeEn: "C",
    badgeJa: "腔",
    zh: "上颌窦",
    en: "Maxillary Sinus",
    ja: "上顎洞",
    shortLabel: "上颌窦 Maxillary",
    shortLabelEn: "Maxillary Sinus",
    shortLabelJa: "上顎洞",
    side: "right",
    detail: "14.0 cm³ 鼻旁赫姆霍兹共振腔（接入鼻腔中段 45% 处）",
    detailEn: "14.0 cm³ paranasal Helmholtz cavity coupled at 45% nasal tract length",
    detailJa: "14.0 cm³ 副鼻腔ヘルムホルツ共鳴腔（鼻腔中央 45% 位置に結合）",
  },
  {
    id: "velum-palate",
    badge: "阀",
    badgeEn: "V",
    badgeJa: "弁",
    zh: "硬腭与软腭",
    en: "Palate & Velum",
    ja: "硬口蓋・軟口蓋",
    shortLabel: "软腭 Velum",
    shortLabelEn: "Palate & Velum",
    shortLabelJa: "軟口蓋",
    side: "right",
    detail: "硬腭隔板与腭咽耦合阀 (velum_port)，控制鼻音 /m n ŋ/ 开放与口音闭合",
    detailEn: "Hard palate divider & velopharyngeal port controlling nasal /m n ŋ/ vs oral seal",
    detailJa: "硬口蓋隔壁と口蓋帆咽頭弁 (velum_port) で鼻音 /m n ŋ/ の開閉を制御",
  },
  {
    id: "oral-tongue",
    badge: "腔",
    badgeEn: "C",
    badgeJa: "腔",
    zh: "口腔与舌体",
    en: "Oral Cavity & Tongue",
    ja: "口腔・舌体",
    shortLabel: "口腔/舌 Oral",
    shortLabelEn: "Oral & Tongue",
    shortLabelJa: "口腔・舌",
    side: "right",
    detail: "8.3 cm 口腔声管与舌体/舌尖构音几何（BodyParts3D CT 实模 + 实时面积函数）",
    detailEn: "8.3 cm oral tract & tongue articulatory geometry (BodyParts3D CT + live area function)",
    detailJa: "8.3 cm 口腔声道と舌体・舌尖調音ジオメトリ（CT モデル + 実時間断面積関数）",
  },
  {
    id: "teeth-jet",
    badge: "源",
    badgeEn: "S",
    badgeJa: "源",
    zh: "切牙擦音区",
    en: "Incisors / Teeth Jet",
    ja: "切歯摩擦音源",
    shortLabel: "切牙擦音 Teeth",
    shortLabelEn: "Incisors / Jet",
    shortLabelJa: "切歯摩擦源",
    side: "right",
    detail: "切牙射流湍流源 (/s ʃ f θ/) · 4 阶 Kolmogorov 耗散与 10.8 kHz 切牙上限",
    detailEn: "Incisor jet turbulence source (/s ʃ f θ/) · 4th-order Kolmogorov rolloff & 10.8 kHz cap",
    detailJa: "切歯ジェット乱流源 (/s ʃ f θ/) · 4 次コルモゴロフ減衰と 10.8 kHz 上限",
  },
  {
    id: "lip-baffle",
    badge: "辐",
    badgeEn: "R",
    badgeJa: "輻",
    zh: "3D头障唇辐射",
    en: "3D Lip Baffle + Torso",
    ja: "3D 頭部バッフル口唇放射",
    shortLabel: "3D头障唇辐射",
    shortLabelEn: "3D Lip Baffle",
    shortLabelJa: "3D 口唇放射",
    side: "right",
    detail: "Flanagan 远场 dU/dt=p/L_r 辐射 · 0.62 有限球头障板 · 3D 躯干衍射与 13.5 kHz 空气吸收",
    detailEn: "Flanagan far-field dU/dt=p/L_r · 0.62 finite-head baffle · 3D torso/booth & 13.5 kHz air LP",
    detailJa: "Flanagan 遠方場 dU/dt=p/L_r · 0.62 頭部バッフル · 3D 胴体回折と 13.5 kHz 空気吸収",
  },
  {
    id: "trachea-lungs",
    badge: "腔",
    badgeEn: "C",
    badgeJa: "腔",
    zh: "气管与肺腔",
    en: "Trachea & Lungs",
    ja: "気管・肺腔",
    shortLabel: "气管/肺 Trachea",
    shortLabelEn: "Trachea & Lungs",
    shortLabelJa: "気管・肺",
    side: "right",
    detail: "17 cm 声门下气管-主支气管声管与肺部气压源 (lungs / lung_port)",
    detailEn: "17 cm subglottal trachea + main bronchi acoustic tube & lung pressure source",
    detailJa: "17 cm 声門下気管・主気管支声道と肺圧音源 (lungs / lung_port)",
  },
];

export interface PartAnchor3D {
  spec: PartSpec;
  pos: THREE.Vector3;
}

export interface ProjectedPartHit {
  spec: PartSpec;
  ax: number;
  ay: number;
  pillX: number;
  pillY: number;
  pillW: number;
  pillH: number;
}

const COL_PART_HEX = 0x2ee8a5;
export const COL_PART_CSS = "#2ee8a5";

interface BeaconEntry {
  spec: PartSpec;
  group: THREE.Group;
  dot: THREE.Mesh;
  ring: THREE.Mesh;
  dotMat: THREE.MeshBasicMaterial;
  ringMat: THREE.MeshBasicMaterial;
  pos: THREE.Vector3;
}

/**
 * 3D geometry & glowing beacons representing CHIMERA's physical vocal tract structures.
 * Attach `overlay.group` to the head/root group in either RealisticAnatomy3D or Anatomy3D.
 */
export class AnatomyPartsOverlay3D {
  readonly group = new THREE.Group();

  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];
  private readonly beacons: BeaconEntry[] = [];

  // Dedicated translucent 3D cavity / acoustic field meshes
  private readonly cavityMat: THREE.MeshPhysicalMaterial;
  private readonly waveMat: THREE.MeshBasicMaterial;
  private readonly mucosaMat: THREE.MeshBasicMaterial;

  private readonly sphenoidMesh: THREE.Mesh;
  private readonly valleculaMesh: THREE.Mesh;
  private readonly piriformL: THREE.Mesh;
  private readonly piriformR: THREE.Mesh;
  private readonly mucosaMesh: THREE.Mesh;
  private readonly glottisCollar: THREE.Mesh;
  private readonly lipWaveInner: THREE.Mesh;
  private readonly lipWaveOuter: THREE.Mesh;
  private readonly tracheaRadRings: THREE.Mesh[] = [];
  private readonly maxillaryMesh: THREE.Mesh;

  private pulsePhase = 0;

  constructor() {
    this.group.name = "anatomy-parts-overlay-3d";
    this.group.visible = false;

    this.cavityMat = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(COL_PART_HEX),
      emissive: new THREE.Color(0x0fa968),
      emissiveIntensity: 0.44,
      roughness: 0.25,
      metalness: 0.0,
      transparent: true,
      opacity: 0.32,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.waveMat = new THREE.MeshBasicMaterial({
      color: COL_PART_HEX,
      transparent: true,
      opacity: 0.22,
      wireframe: true,
      depthWrite: false,
    });
    this.mucosaMat = new THREE.MeshBasicMaterial({
      color: COL_PART_HEX,
      transparent: true,
      opacity: 0.28,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.materials.push(this.cavityMat, this.waveMat, this.mucosaMat);

    // 1. Sphenoid sinus (7 cm³ ellipsoid at posterior nasal roof)
    const sphGeo = new THREE.SphereGeometry(1, 18, 14);
    this.geometries.push(sphGeo);
    this.sphenoidMesh = new THREE.Mesh(sphGeo, this.cavityMat);
    this.sphenoidMesh.name = "part-sphenoid";
    this.sphenoidMesh.renderOrder = 8;
    this.group.add(this.sphenoidMesh);

    // 2. Epiglottic vallecula pocket (0.5 cm³ pocket between tongue root & epiglottis)
    const valGeo = new THREE.SphereGeometry(1, 16, 12);
    this.geometries.push(valGeo);
    this.valleculaMesh = new THREE.Mesh(valGeo, this.cavityMat);
    this.valleculaMesh.name = "part-vallecula";
    this.valleculaMesh.renderOrder = 8;
    this.group.add(this.valleculaMesh);

    // 3. Bilateral Piriform Fossae L/R (teardrop capsules flanking epilarynx)
    const pirGeo = new THREE.CapsuleGeometry(0.36, 1.15, 8, 14);
    this.geometries.push(pirGeo);
    this.piriformL = new THREE.Mesh(pirGeo, this.cavityMat);
    this.piriformR = new THREE.Mesh(pirGeo, this.cavityMat);
    this.piriformL.name = "part-piriform-l";
    this.piriformR.name = "part-piriform-r";
    this.piriformL.renderOrder = 8;
    this.piriformR.renderOrder = 8;
    this.group.add(this.piriformL, this.piriformR);

    // 4. Posterior pharyngeal mucosal damping sleeve
    const mucGeo = new THREE.CylinderGeometry(1.15, 1.05, 4.4, 18, 1, true, Math.PI * 0.72, Math.PI * 0.56);
    this.geometries.push(mucGeo);
    this.mucosaMesh = new THREE.Mesh(mucGeo, this.mucosaMat);
    this.mucosaMesh.name = "part-mucosa";
    this.mucosaMesh.renderOrder = 7;
    this.group.add(this.mucosaMesh);

    // 5. Zipper Glottis & vocal-fold duct collar ring
    const glGeo = new THREE.TorusGeometry(0.95, 0.085, 10, 28);
    this.geometries.push(glGeo);
    this.glottisCollar = new THREE.Mesh(glGeo, this.mucosaMat);
    this.glottisCollar.rotation.x = Math.PI / 2;
    this.glottisCollar.name = "part-zipper-glottis";
    this.glottisCollar.renderOrder = 9;
    this.group.add(this.glottisCollar);

    // 6. 3D Finite-Head Lip Baffle hemispherical acoustic radiation wavefronts
    const waveInnerGeo = new THREE.SphereGeometry(1.05, 16, 10, -Math.PI * 0.42, Math.PI * 0.84, Math.PI * 0.18, Math.PI * 0.64);
    const waveOuterGeo = new THREE.SphereGeometry(1.85, 16, 10, -Math.PI * 0.42, Math.PI * 0.84, Math.PI * 0.18, Math.PI * 0.64);
    this.geometries.push(waveInnerGeo, waveOuterGeo);
    this.lipWaveInner = new THREE.Mesh(waveInnerGeo, this.waveMat);
    this.lipWaveOuter = new THREE.Mesh(waveOuterGeo, this.waveMat);
    this.lipWaveInner.name = "part-lip-baffle-inner";
    this.lipWaveOuter.name = "part-lip-baffle-outer";
    this.lipWaveInner.renderOrder = 8;
    this.lipWaveOuter.renderOrder = 8;
    this.group.add(this.lipWaveInner, this.lipWaveOuter);

    // 7. Trachea / chest-wall outer acoustic radiation rings
    const trRadGeo = new THREE.TorusGeometry(1.32, 0.055, 8, 28);
    this.geometries.push(trRadGeo);
    for (let i = 0; i < 2; i++) {
      const m = new THREE.Mesh(trRadGeo, this.mucosaMat);
      m.rotation.x = Math.PI / 2;
      m.name = `part-trachea-rad-${i}`;
      m.renderOrder = 8;
      this.tracheaRadRings.push(m);
      this.group.add(m);
    }

    // 8. Maxillary sinus (14 cm³ lateral nasal Helmholtz cavity)
    const maxGeo = new THREE.SphereGeometry(1, 16, 12);
    this.geometries.push(maxGeo);
    this.maxillaryMesh = new THREE.Mesh(maxGeo, this.cavityMat);
    this.maxillaryMesh.name = "part-maxillary";
    this.maxillaryMesh.renderOrder = 7;
    this.group.add(this.maxillaryMesh);

    // 9. Per-part glowing 3D anchor beacons (dot + thin camera-facing halo ring)
    const dotGeo = new THREE.SphereGeometry(0.18, 12, 10);
    const haloGeo = new THREE.RingGeometry(0.28, 0.37, 24);
    this.geometries.push(dotGeo, haloGeo);

    for (const spec of ANATOMY_PARTS) {
      const dotMat = new THREE.MeshBasicMaterial({
        color: COL_PART_HEX,
        transparent: true,
        opacity: 0.95,
        depthTest: false,
      });
      const ringMat = new THREE.MeshBasicMaterial({
        color: COL_PART_HEX,
        transparent: true,
        opacity: 0.62,
        side: THREE.DoubleSide,
        depthTest: false,
      });
      this.materials.push(dotMat, ringMat);

      const g = new THREE.Group();
      g.name = `beacon-${spec.id}`;
      const dot = new THREE.Mesh(dotGeo, dotMat);
      const ring = new THREE.Mesh(haloGeo, ringMat);
      dot.renderOrder = 12;
      ring.renderOrder = 11;
      g.add(dot, ring);
      this.group.add(g);

      this.beacons.push({
        spec,
        group: g,
        dot,
        ring,
        dotMat,
        ringMat,
        pos: new THREE.Vector3(),
      });
    }
  }

  update(
    model: VoiceModel,
    f: HumanFrame,
    _a: HumanArtic,
    facing: 1 | -1,
    visible: boolean,
    hoveredId: string | null,
    camera: THREE.Camera | null,
    dt: number,
  ): void {
    this.group.visible = visible;
    if (!visible) return;

    this.pulsePhase += Math.max(0.001, Math.min(0.05, dt)) * 3.0;
    const pulse = 0.5 + 0.5 * Math.sin(this.pulsePhase);
    const k = model.tract.scale;
    const isFemaleOrChild = model.bodyParams.openPhase >= 0.02;

    // Live coordinates derived directly from HumanFrame geometry
    const gl = f.glottis;
    const vHalf = Math.floor(f.velum.length / 2);
    const vTop = f.velum[Math.max(0, vHalf - 1)] ?? { x: -0.6 * k, y: 9.7 * k };
    const vBot = f.velum[Math.min(f.velum.length - 1, vHalf)] ?? { x: -0.6 * k, y: 9.3 * k };
    const velumX = (vTop.x + vBot.x) * 0.5;
    const velumY = (vTop.y + vBot.y) * 0.5;

    const upLip = f.upperLip[Math.min(f.upperLip.length - 1, 6)] ?? { x: 7.5 * k, y: 8.6 * k };
    const loLip = f.lowerLip[Math.min(f.lowerLip.length - 1, 6)] ?? { x: 7.4 * k, y: 7.4 * k };
    const lipX = (upLip.x + loLip.x) * 0.5;
    const lipY = (upLip.y + loLip.y) * 0.5;

    const utFront = f.upperTeeth[0] ?? { x: 6.1 * k, y: 8.1 * k };

    const phIdx = Math.min(f.grid.length - 1, Math.max(2, Math.floor(f.grid.length * 0.26)));
    const phGrid = f.grid[phIdx];
    const phBackX = phGrid ? phGrid.outer.x - 0.15 * k : -1.45 * k;
    const phBackY = phGrid ? phGrid.outer.y : 5.4 * k;

    // ---- Position dedicated 3D meshes ----
    const sphX = -0.55 * k;
    const sphY = 12.65 * k;
    const sphZ = -facing * 0.55 * k;
    this.sphenoidMesh.position.set(sphX, sphY, sphZ);
    this.sphenoidMesh.scale.set(0.95 * k, 0.78 * k, 0.85 * k);

    const valX = gl.x + 0.55 * k;
    const valY = gl.y + 4.15 * k;
    this.valleculaMesh.position.set(valX, valY, 0);
    this.valleculaMesh.scale.set(0.42 * k, 0.50 * k, 0.78 * k);

    const fossaScaleY = isFemaleOrChild ? 0.80 : 1.0;
    const pirX = gl.x - 0.55 * k;
    const pirY = gl.y + 2.55 * k;
    const pirZ = 1.18 * k;
    this.piriformL.position.set(pirX, pirY, -pirZ);
    this.piriformR.position.set(pirX, pirY, pirZ);
    this.piriformL.scale.set(k, k * fossaScaleY, k);
    this.piriformR.scale.set(k, k * fossaScaleY, k);

    this.mucosaMesh.position.set(phBackX + 0.95 * k, phBackY, 0);
    this.mucosaMesh.scale.setScalar(k);

    const glY = gl.y + 0.12 * k;
    const glScaleZ = isFemaleOrChild ? 0.82 : 1.0;
    this.glottisCollar.position.set(gl.x + 0.05 * k, glY, 0);
    this.glottisCollar.scale.set(k, k * glScaleZ, k);

    const waveDrift = 1.0 + 0.08 * pulse;
    this.lipWaveInner.position.set(lipX + 0.25 * k, lipY, 0);
    this.lipWaveOuter.position.set(lipX + 0.35 * k, lipY, 0);
    this.lipWaveInner.scale.setScalar(k * waveDrift);
    this.lipWaveOuter.scale.setScalar(k * (1.0 + 0.05 * (1 - pulse)));

    for (let i = 0; i < this.tracheaRadRings.length; i++) {
      const m = this.tracheaRadRings[i];
      m.position.set(gl.x - 0.1 * k, gl.y - (1.85 + i * 0.95) * k, 0);
      m.scale.setScalar(k * (1.0 + 0.05 * pulse));
    }

    const maxX = 3.35 * k;
    const maxY = 11.75 * k;
    const maxZ = -facing * 1.65 * k;
    this.maxillaryMesh.position.set(maxX, maxY, maxZ);
    this.maxillaryMesh.scale.set(1.22 * k, 1.05 * k, 0.95 * k);

    // Subtle breathing glow on cavity & acoustic wavefront meshes
    this.cavityMat.opacity = 0.28 + 0.07 * pulse;
    this.cavityMat.emissiveIntensity = 0.36 + 0.16 * pulse;
    this.waveMat.opacity = 0.20 + 0.08 * pulse;
    this.mucosaMat.opacity = 0.24 + 0.08 * pulse;

    // ---- Position all 13 anchor beacons ----
    const posMap: Record<string, [number, number, number]> = {
      sphenoid: [sphX, sphY, sphZ],
      mucosa: [phBackX, phBackY + 0.6 * k, 0],
      vallecula: [valX, valY, 0],
      piriform: [pirX, pirY, facing * pirZ * 0.72],
      "zipper-glottis": [gl.x + 0.05 * k, glY, 0],
      "trachea-rad": [gl.x - 0.1 * k, gl.y - 2.35 * k, 0],
      "lip-baffle": [lipX + 1.55 * k, lipY, 0],

      "nasal-cavity": [3.9 * k, 13.05 * k, 0],
      maxillary: [maxX, maxY, maxZ],
      "velum-palate": [velumX, velumY, 0],
      "oral-tongue": [f.tongueCenter.x + 0.35 * k, f.tongueCenter.y + 0.95 * k, 0],
      "teeth-jet": [utFront.x, utFront.y - 0.1 * k, 0],
      "trachea-lungs": [gl.x - 0.1 * k, gl.y - 3.65 * k, 0],
    };

    for (const b of this.beacons) {
      b.group.visible = true;
      const p = posMap[b.spec.id];
      if (p) b.pos.set(p[0], p[1], p[2]);
      b.group.position.copy(b.pos);
      const isHover = hoveredId === b.spec.id;
      b.group.scale.setScalar(k * (isHover ? 1.55 : 1.0));
      if (camera) {
        b.ring.quaternion.copy(camera.quaternion);
      }
      b.dotMat.opacity = isHover ? 1.0 : 0.92;
      b.ringMat.opacity = isHover ? 0.98 : 0.45 + 0.25 * pulse;
    }
  }

  /** Returns the currently visible 3D part anchors for 2D projection & leader-line callouts. */
  visibleAnchors(): PartAnchor3D[] {
    if (!this.group.visible) return [];
    return this.beacons.map((b) => ({ spec: b.spec, pos: b.pos }));
  }

  dispose(): void {
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
  }
}

/**
 * Draw non-overlapping anatomical callouts, leader lines, header badge,
 * and hover/click physics detail card on the 2D canvas overlay.
 * Returns the projected hitboxes for pointer hover/click picking.
 */
export function drawPartsOverlay(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  anchors: readonly PartAnchor3D[],
  project: (x: number, y: number, z: number) => [number, number],
  opts: {
    visible: boolean;
    lang?: UiLang;
    isFemaleOrChild: boolean;
    hudVisible: boolean;
    hoveredId: string | null;
    pinnedId: string | null;
  },
): ProjectedPartHit[] {
  if (!opts.visible || anchors.length === 0 || w < 220 || h < 200) return [];

  ctx.save();
  ctx.textBaseline = "middle";

  const lang: UiLang = opts.lang ?? "en";
  const isEn = lang === "en";
  const isJa = lang === "ja";
  const pad = 12;
  const compact = w < 520;
  const topSafe = opts.hudVisible ? (compact ? 116 : 138) : 44;
  const bottomSafe = h - (opts.hudVisible ? 58 : 22);
  const pillH = 20;
  const minGap = 23;

  // ---- Top-center compact anatomical map title badge ----
  {
    const titleText = isEn
      ? `3D VOCAL TRACT PARTS (${ANATOMY_PARTS.length})`
      : isJa
        ? `3D 声道解剖パーツ (${ANATOMY_PARTS.length})`
        : `3D 声道解剖部位 (${ANATOMY_PARTS.length})`;
    ctx.font = '600 11px "Archivo", system-ui, sans-serif';
    const legW = Math.ceil(ctx.measureText(titleText).width) + 28;
    const legH = 22;
    // Match realisticHud.ts top-left MUSCLE LOAD and top-right NERVES panel widths so the badge never collides
    const hudPad = 14;
    const hudCompact = w < 440;
    const leftEnd = opts.hudVisible ? hudPad + (hudCompact ? Math.min(188, w * 0.52) : Math.min(254, w * 0.44)) : hudPad;
    const nerveW = opts.hudVisible
      ? (hudCompact ? Math.min(132, w - (leftEnd - hudPad) - hudPad * 3) : Math.min(176, w - (leftEnd - hudPad) - hudPad * 3))
      : 0;
    const rightStart = opts.hudVisible && nerveW >= 116 ? w - hudPad - nerveW : w - hudPad;
    const gap = rightStart - leftEnd;
    const fitsTopGap = !opts.hudVisible || gap >= legW + 16;
    const lx = !opts.hudVisible
      ? Math.round((w - legW) * 0.5)
      : fitsTopGap
        ? Math.round(leftEnd + (gap - legW) * 0.5)
        : pad;
    const ly = fitsTopGap ? 14 : Math.max(14, topSafe - 26);

    if (lx >= 4 && lx + legW <= w - 4) {
      ctx.fillStyle = "rgba(6, 10, 13, 0.84)";
      ctx.strokeStyle = "rgba(46, 232, 165, 0.34)";
      ctx.lineWidth = 1;
      ctx.fillRect(lx, ly, legW, legH);
      ctx.strokeRect(lx + 0.5, ly + 0.5, legW - 1, legH - 1);

      const cy = ly + legH * 0.5;
      ctx.fillStyle = COL_PART_CSS;
      ctx.beginPath();
      ctx.arc(lx + 11, cy, 3.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#e6fff5";
      ctx.textAlign = "left";
      ctx.fillText(titleText, lx + 20, cy + 0.5);
    }
  }

  // ---- Project every visible anchor and split into left / right columns ----
  interface RawRow {
    anchor: PartAnchor3D;
    ax: number;
    ay: number;
    side: "left" | "right";
    labelText: string;
    pillW: number;
    y: number;
  }

  ctx.font = '600 11px "Archivo", system-ui, sans-serif';
  const leftRows: RawRow[] = [];
  const rightRows: RawRow[] = [];

  for (const anchor of anchors) {
    const [ax, ay] = project(anchor.pos.x, anchor.pos.y, anchor.pos.z);
    if (!Number.isFinite(ax) || !Number.isFinite(ay)) continue;
    if (ax < -40 || ax > w + 40 || ay < -40 || ay > h + 40) continue;
    const labelText = isEn
      ? anchor.spec.shortLabelEn
      : isJa
        ? anchor.spec.shortLabelJa
        : compact
          ? anchor.spec.zh
          : anchor.spec.shortLabel;
    const tw = ctx.measureText(labelText).width;
    const pillW = Math.ceil(tw + 32);
    const row: RawRow = {
      anchor,
      ax,
      ay,
      side: anchor.spec.side,
      labelText,
      pillW,
      y: Math.max(topSafe + pillH * 0.5, Math.min(bottomSafe - pillH * 0.5, ay)),
    };
    if (row.side === "left") leftRows.push(row);
    else rightRows.push(row);
  }

  const relaxColumn = (rows: RawRow[]) => {
    if (rows.length === 0) return;
    rows.sort((a, b) => a.ay - b.ay);
    const lo = topSafe + pillH * 0.5;
    const hi = Math.max(lo, bottomSafe - pillH * 0.5);
    const step = rows.length > 1 ? Math.min(minGap, Math.max(19, (hi - lo) / (rows.length - 1))) : minGap;
    for (let pass = 0; pass < 4; pass++) {
      for (let i = 1; i < rows.length; i++) {
        if (rows[i].y - rows[i - 1].y < step) {
          rows[i].y = rows[i - 1].y + step;
        }
      }
      if (rows[rows.length - 1].y > hi) rows[rows.length - 1].y = hi;
      for (let i = rows.length - 2; i >= 0; i--) {
        if (rows[i + 1].y - rows[i].y < step) {
          rows[i].y = rows[i + 1].y - step;
        }
      }
      if (rows[0].y < lo) rows[0].y = lo;
    }
  };

  relaxColumn(leftRows);
  relaxColumn(rightRows);

  const activeInspectId = opts.hoveredId ?? opts.pinnedId;
  const hits: ProjectedPartHit[] = [];

  const drawCol = (rows: RawRow[], side: "left" | "right") => {
    for (const r of rows) {
      const isFocus = activeInspectId === r.anchor.spec.id;
      const dimmed = activeInspectId !== null && !isFocus;
      const alpha = dimmed ? 0.45 : 1.0;

      const pillX = side === "left" ? pad : w - pad - r.pillW;
      const pillY = Math.round(r.y - pillH * 0.5);
      const edgeX = side === "left" ? pillX + r.pillW : pillX;
      const elbowX = side === "left" ? Math.min(r.ax - 8, edgeX + 14) : Math.max(r.ax + 8, edgeX - 14);

      ctx.save();
      ctx.globalAlpha = alpha;

      // Leader line
      ctx.strokeStyle = isFocus ? COL_PART_CSS : "rgba(46, 232, 165, 0.62)";
      ctx.lineWidth = isFocus ? 1.6 : 1.0;
      ctx.beginPath();
      ctx.moveTo(r.ax, r.ay);
      ctx.lineTo(elbowX, r.y);
      ctx.lineTo(edgeX, r.y);
      ctx.stroke();

      // Anchor dot + focus halo
      ctx.fillStyle = COL_PART_CSS;
      ctx.beginPath();
      ctx.arc(r.ax, r.ay, isFocus ? 4.2 : 2.8, 0, Math.PI * 2);
      ctx.fill();
      if (isFocus) {
        ctx.strokeStyle = COL_PART_CSS;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(r.ax, r.ay, 8, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Pill body
      ctx.fillStyle = isFocus ? "rgba(8, 16, 18, 0.94)" : "rgba(6, 9, 13, 0.84)";
      ctx.strokeStyle = isFocus ? COL_PART_CSS : "rgba(46, 232, 165, 0.48)";
      ctx.lineWidth = isFocus ? 1.4 : 1.0;
      ctx.fillRect(pillX, pillY, r.pillW, pillH);
      ctx.strokeRect(pillX + 0.5, pillY + 0.5, r.pillW - 1, pillH - 1);

      // Role chip
      ctx.fillStyle = "rgba(46, 232, 165, 0.22)";
      ctx.fillRect(pillX + 1, pillY + 1, 18, pillH - 2);
      ctx.font = '700 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = COL_PART_CSS;
      ctx.textAlign = "center";
      ctx.fillText(
        isEn ? r.anchor.spec.badgeEn : isJa ? r.anchor.spec.badgeJa : r.anchor.spec.badge,
        pillX + 10,
        pillY + pillH * 0.5 + 0.5,
      );

      // Label text (>= 11px, high-contrast off-white)
      ctx.font = '600 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = "#f5f7fa";
      ctx.textAlign = "left";
      ctx.fillText(r.labelText, pillX + 24, pillY + pillH * 0.5 + 0.5);

      ctx.restore();

      hits.push({
        spec: r.anchor.spec,
        ax: r.ax,
        ay: r.ay,
        pillX,
        pillY,
        pillW: r.pillW,
        pillH,
      });
    }
  };

  drawCol(leftRows, "left");
  drawCol(rightRows, "right");

  // ---- Hover / Click Inspector Card ----
  if (activeInspectId) {
    const hit = hits.find((item) => item.spec.id === activeInspectId);
    if (hit) {
      const sp = hit.spec;
      const badge = isEn ? sp.badgeEn : isJa ? sp.badgeJa : sp.badge;
      const titleLine = isEn
        ? `[${badge}] ${sp.en}`
        : isJa
          ? `[${badge}] ${sp.ja} · ${sp.en}`
          : `[${badge}] ${sp.zh} · ${sp.en}`;
      const baseDetail = isEn ? sp.detailEn : isJa ? sp.detailJa : sp.detail;
      const femDetail = isEn ? sp.femaleDetailEn : isJa ? sp.femaleDetailJa : sp.femaleDetail;
      const detailLine = opts.isFemaleOrChild && femDetail ? `${baseDetail} ${isEn ? "|" : "｜"} ${femDetail}` : baseDetail;

      const cardW = Math.min(w - pad * 2, 540);
      const cardH = 44;
      const cx = Math.round((w - cardW) * 0.5);
      const cy = Math.max(topSafe, bottomSafe - cardH - 4);

      ctx.fillStyle = "rgba(6, 10, 14, 0.94)";
      ctx.strokeStyle = COL_PART_CSS;
      ctx.lineWidth = 1.2;
      ctx.fillRect(cx, cy, cardW, cardH);
      ctx.strokeRect(cx + 0.5, cy + 0.5, cardW - 1, cardH - 1);

      ctx.fillStyle = COL_PART_CSS;
      ctx.fillRect(cx + 1, cy + 1, 3, cardH - 2);

      ctx.font = '700 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = COL_PART_CSS;
      ctx.textAlign = "left";
      ctx.fillText(titleLine, cx + 12, cy + 14, cardW - 22);

      ctx.font = '500 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = "#eef2f7";
      ctx.fillText(detailLine, cx + 12, cy + 31, cardW - 22);
    }
  }

  ctx.restore();
  return hits;
}

/** Hit-test pointer coordinates against projected 3D part pills and anchor dots. */
export function hitTestPartsOverlay(hits: readonly ProjectedPartHit[], sx: number, sy: number): string | null {
  for (const h of hits) {
    if (sx >= h.pillX && sx <= h.pillX + h.pillW && sy >= h.pillY && sy <= h.pillY + h.pillH) {
      return h.spec.id;
    }
  }
  let best: string | null = null;
  let bestD = 14;
  for (const h of hits) {
    const d = Math.hypot(h.ax - sx, h.ay - sy);
    if (d < bestD) {
      bestD = d;
      best = h.spec.id;
    }
  }
  return best;
}
