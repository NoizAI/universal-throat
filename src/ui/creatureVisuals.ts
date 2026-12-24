/**
 * How each creature is drawn (UI-only data, keyed by creature id; the engine defines the creature
 * itself): body outline, anatomical tissue landmarks/cavities, airway centrelines per tube,
 * source glyphs, and real-time jaw/mouth/sac/trunk articulation specs.
 */
export interface MouthArtic {
  /** param key driving mouth/beak opening (0..1), e.g. "mouth" or "gape" */
  param: string;
  /** optional invert (1 - param), e.g. elephant opens mouth when trunk -> 0 */
  invert?: boolean;
  /** silhouette index where the closed-mouth slit opens to insert the mouth corner */
  splitAt: number;
  /** inner mouth corner (commissure) revealed as the jaw drops */
  corner: [number, number];
  /** jaw hinge pivot [x, y] */
  pivot: [number, number];
  /** silhouette vertex indices on the lower jaw / chin (rotated downward) */
  lowerIdx: number[];
  /** optional throat/neck vertices that follow at 45% weight for smooth contour */
  lowerHalfIdx?: number[];
  /** optional upper-lip / upper-beak indices (lifted slightly upward as mouth opens wide) */
  upperIdx?: number[];
  /** max downward lower-jaw rotation in degrees */
  maxDeg: number;
  /** optional upward lift of upper lip/beak in degrees */
  upperDeg?: number;
  /** optional airway tube name whose mouth exit tilts & flares with the open jaw */
  tube?: string;
}

export interface SacInflateArtic {
  /** param key driving inflation (0..1), e.g. "sac" */
  param: string;
  /** inflation centre [x, y] */
  center: [number, number];
  /** silhouette vertex indices that expand radially as the sac inflates */
  silhouetteIdx: number[];
  /** optional parts[] index to expand in sync */
  partIdx?: number;
  /** horizontal expansion factor at param = 1 */
  scaleX: number;
  /** vertical expansion factor at param = 1 */
  scaleY: number;
}

export interface TrunkLiftArtic {
  /** param key driving trunk lift (0..1), e.g. "mode" */
  param: string;
  /** pivot at trunk base [x, y] */
  pivot: [number, number];
  /** silhouette vertex indices belonging to the trunk */
  silhouetteIdx: number[];
  /** tube name of the trunk */
  tube: string;
  /** max outward/upward lift in degrees */
  maxDeg: number;
}

export interface LarynxStretchArtic {
  /** param key driving larynx descent (0..1), e.g. "stretch" */
  param: string;
  /** displacement vector [dx, dy] at stretch = 1 */
  delta: [number, number];
  /** source key to slide downward */
  sourceKey: string;
  /** tube names whose endpoints follow the descended larynx */
  tracheaTube: string;
  pharynxTube: string;
  /** optional throat part index to shift slightly */
  partIdx?: number;
}

export interface CreatureVisual {
  /** recognizable species emoji for card thumbnails */
  emoji: string;
  /** body outline in drawing units (≈ cm; y up) */
  silhouette: [number, number][];
  /** extra shapes drawn in tissue tones (shade 0 black … 1 white) */
  parts?: { shade: number; pts: [number, number][]; stroke?: boolean }[];
  /** airway centrelines per tube name (tube nodes are distributed along the path); inView: false
   *  keeps the label out of the cross-section (it still names the tube's lane) */
  tubes: { tube: string; path: [number, number][]; label?: string; inView?: boolean }[];
  /** how much wider than life to draw the airway (narrow tubes stay legible) */
  tubeScale?: number;
  /** drawing extents */
  view: { x0: number; x1: number; y0: number; y1: number };
  /** sound sources to draw, keyed into the creature's source state */
  sources?: { key: string; at: [number, number]; label: string }[];
  /** optional live jaw / beak opening driven by simulation parameters */
  mouth?: MouthArtic;
  /** optional elastic gular vocal-sac inflation (bullfrog) */
  inflate?: SacInflateArtic;
  /** optional trunk raise during trumpeting (elephant) */
  trunkLift?: TrunkLiftArtic;
  /** optional descending larynx / pharynx stretch (elk) */
  stretch?: LarynxStretchArtic;
}

export interface ArticulatedVisual {
  silhouette: [number, number][];
  parts: { shade: number; pts: [number, number][] }[];
  tubes: { tube: string; path: [number, number][]; label?: string; inView?: boolean }[];
  sources: { key: string; at: [number, number]; label: string }[];
}

function rotPt2(p: [number, number], pivot: [number, number], deg: number): [number, number] {
  const rad = (deg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const dx = p[0] - pivot[0];
  const dy = p[1] - pivot[1];
  return [pivot[0] + dx * c - dy * s, pivot[1] + dx * s + dy * c];
}

/**
 * Shared real-time anatomical articulation for both 2D `CreatureView` and 3D `CreatureView3D`:
 * wide jaw/beak opening (with clean V-shaped mouth commissure), elastic gular vocal-sac
 * inflation, elephant trunk lift, and elk descending larynx stretch.
 */
export function articulateVisual(vis: CreatureVisual, paramVal: (key: string) => number): ArticulatedVisual {
  const sil: [number, number][] = vis.silhouette.map(([x, y]) => [x, y]);
  const parts: { shade: number; pts: [number, number][] }[] = (vis.parts ?? []).map((p) => ({
    shade: p.shade,
    pts: p.pts.map(([x, y]) => [x, y] as [number, number]),
  }));
  const tubes: { tube: string; path: [number, number][]; label?: string; inView?: boolean }[] = vis.tubes.map((t) => ({
    tube: t.tube,
    path: t.path.map(([x, y]) => [x, y] as [number, number]),
    label: t.label,
    inView: t.inView,
  }));
  const sources = (vis.sources ?? []).map((s) => ({
    key: s.key,
    at: [s.at[0], s.at[1]] as [number, number],
    label: s.label,
  }));

  // 1. Elastic gular vocal-sac balloon inflation (bullfrog)
  if (vis.inflate) {
    const inf = vis.inflate;
    const raw = Math.max(0, Math.min(1, paramVal(inf.param)));
    const k = raw - 0.35;
    const sx = 1 + k * inf.scaleX;
    const sy = 1 + k * inf.scaleY;
    const [cx, cy] = inf.center;
    const scalePt = (p: [number, number]): [number, number] => [cx + (p[0] - cx) * sx, cy + (p[1] - cy) * sy];
    for (const idx of inf.silhouetteIdx) {
      if (sil[idx]) sil[idx] = scalePt(sil[idx]);
    }
    if (inf.partIdx !== undefined && parts[inf.partIdx]) {
      parts[inf.partIdx].pts = parts[inf.partIdx].pts.map(scalePt);
    }
    const sacTube = tubes.find((t) => t.tube === "sac");
    if (sacTube && sacTube.path.length > 1) {
      for (let i = 1; i < sacTube.path.length; i++) {
        sacTube.path[i] = scalePt(sacTube.path[i]);
      }
    }
  }

  // 2. Descending larynx / pharyngeal stretch (elk)
  if (vis.stretch) {
    const st = vis.stretch;
    const amt = Math.max(0, Math.min(1, paramVal(st.param)));
    const dx = st.delta[0] * amt;
    const dy = st.delta[1] * amt;
    const src = sources.find((s) => s.key === st.sourceKey);
    if (src) src.at = [src.at[0] + dx, src.at[1] + dy];
    const tr = tubes.find((t) => t.tube === st.tracheaTube);
    if (tr && tr.path.length > 0) {
      const last = tr.path.length - 1;
      tr.path[last] = [tr.path[last][0] + dx, tr.path[last][1] + dy];
    }
    const ph = tubes.find((t) => t.tube === st.pharynxTube);
    if (ph && ph.path.length > 0) {
      ph.path[0] = [ph.path[0][0] + dx, ph.path[0][1] + dy];
      if (ph.path.length > 2) {
        ph.path[1] = [ph.path[1][0] + dx * 0.5, ph.path[1][1] + dy * 0.5];
      }
    }
    if (st.partIdx !== undefined && parts[st.partIdx]) {
      parts[st.partIdx].pts = parts[st.partIdx].pts.map(([x, y]) => [x + dx * 0.45, y + dy * 0.45]);
    }
  }

  // 3. Trunk raise during trumpeting (elephant)
  if (vis.trunkLift) {
    const tl = vis.trunkLift;
    const amt = Math.max(0, Math.min(1, paramVal(tl.param)));
    const deg = amt * tl.maxDeg;
    if (Math.abs(deg) > 0.1) {
      for (const idx of tl.silhouetteIdx) {
        if (sil[idx]) sil[idx] = rotPt2(sil[idx], tl.pivot, deg);
      }
      const tr = tubes.find((t) => t.tube === tl.tube);
      if (tr) {
        for (let i = 1; i < tr.path.length; i++) {
          const w = i / (tr.path.length - 1);
          tr.path[i] = rotPt2(tr.path[i], tl.pivot, deg * (0.25 + 0.75 * w));
        }
      }
    }
  }

  // 4. Wide jaw / beak opening: swing lower jaw downward & insert a clean V-shaped inner mouth corner
  let finalSil = sil;
  if (vis.mouth) {
    const m = vis.mouth;
    const raw = Math.max(0, Math.min(1, paramVal(m.param)));
    const open = m.invert ? 1 - raw : raw;
    const gape = Math.pow(open, 0.85);
    if (gape > 0.015) {
      const downDeg = -gape * m.maxDeg;
      const upDeg = gape * (m.upperDeg ?? 0);
      for (const idx of m.lowerIdx) {
        if (sil[idx]) sil[idx] = rotPt2(sil[idx], m.pivot, downDeg);
      }
      for (const idx of m.lowerHalfIdx ?? []) {
        if (sil[idx]) sil[idx] = rotPt2(sil[idx], m.pivot, downDeg * 0.42);
      }
      for (const idx of m.upperIdx ?? []) {
        if (sil[idx]) sil[idx] = rotPt2(sil[idx], m.pivot, upDeg);
      }
      const s = m.splitAt;
      const lowTip = sil[(s - 1 + sil.length) % sil.length];
      const upTip = sil[s % sil.length];
      const midX = 0.5 * (lowTip[0] + upTip[0]);
      const midY = 0.5 * (lowTip[1] + upTip[1]);
      const pull = Math.min(1, gape * 1.35);
      const cx = midX + (m.corner[0] - midX) * pull;
      const cy = midY + (m.corner[1] - midY) * pull;
      const inLow: [number, number] = [cx + (lowTip[0] - cx) * 0.22, cy + (lowTip[1] - cy) * 0.22];
      const inUp: [number, number] = [cx + (upTip[0] - cx) * 0.22, cy + (upTip[1] - cy) * 0.22];
      finalSil = [...sil.slice(0, s), inLow, [cx, cy], inUp, ...sil.slice(s)];

      if (m.tube) {
        const ot = tubes.find((t) => t.tube === m.tube);
        if (ot && ot.path.length >= 2) {
          const tiltDeg = (downDeg + upDeg) * 0.42;
          for (let i = 1; i < ot.path.length; i++) {
            const w = i / (ot.path.length - 1);
            ot.path[i] = rotPt2(ot.path[i], m.pivot, tiltDeg * w);
          }
        }
      }
    }
  }

  return { silhouette: finalSil, parts, tubes, sources };
}

/** Display order for creature cards: familiar everyday animals first. */
export const CREATURE_ORDER: readonly string[] = [
  "cat",
  "wolf",
  "songbird",
  "frog",
  "elephant",
  "elk",
  "alligator",
  "seal",
];

/** Return creatures ordered for display (familiar species first; unknown ids preserve relative order). */
export function orderedCreatures<T extends { id: string }>(list: readonly T[]): T[] {
  const rank = (id: string) => {
    const i = CREATURE_ORDER.indexOf(id);
    return i === -1 ? CREATURE_ORDER.length : i;
  };
  return [...list].sort((a, b) => rank(a.id) - rank(b.id));
}

export const CREATURE_VISUALS: Record<string, CreatureVisual> = {
  "songbird": {
    emoji: "🐦",
    view: { x0: -4, x1: 14, y0: -6, y1: 8 },
    silhouette: [
      [-3.2, -1.2], [-1.6, -3.4], [1.6, -4.6], [5.2, -4.4], [7.8, -2.6], [9.0, -0.4], [9.6, 1.8],
      [10.4, 2.4], [12.75, 2.52], [12.85, 2.74], [10.6, 3.0], [9.8, 3.6], [9.2, 4.6], [7.6, 5.2],
      [6.0, 4.6], [4.2, 2.8], [2.0, 2.0], [-0.2, 1.6], [-3.6, 1.4], [-3.4, 0.2],
    ],
    parts: [
      // Eye
      { shade: 0.2, pts: [[8.6, 4.0], [8.95, 4.3], [9.2, 4.0], [8.95, 3.7]] },
      // Oropharyngeal-oesophageal cavity (OEC) Helmholtz throat resonator
      { shade: 0.65, pts: [[8.2, 2.2], [9.0, 1.8], [9.6, 2.4], [9.1, 3.3], [8.3, 3.0]] },
      // Wing contour & air sac landmark
      { shade: 0.45, pts: [[-1.4, 0.4], [1.6, -1.8], [4.2, -1.2], [2.6, 1.0], [0.0, 1.1]] },
    ],
    tubes: [
      { tube: "bronchusL", path: [[3.4, -1.9], [4.4, -1.4]], label: "Left bronchus", inView: false },
      { tube: "bronchusR", path: [[3.4, -0.9], [4.4, -1.2]], label: "Right bronchus", inView: false },
      { tube: "trachea", path: [[4.4, -1.3], [5.6, -0.4], [6.8, 0.8], [7.8, 1.9], [8.6, 2.5]], label: "Trachea" },
      { tube: "beak", path: [[9.4, 2.75], [10.6, 2.72], [12.4, 2.66]], label: "Beak" },
    ],
    tubeScale: 1.6,
    sources: [{ key: "left", at: [4.2, -1.6], label: "Left syrinx" }, { key: "right", at: [4.2, -1.0], label: "Right syrinx" }],
    mouth: {
      param: "gape",
      splitAt: 9,
      corner: [9.8, 2.68],
      pivot: [9.6, 2.62],
      lowerIdx: [7, 8],
      lowerHalfIdx: [6],
      upperIdx: [9, 10],
      maxDeg: 32,
      upperDeg: 14,
      tube: "beak",
    },
  },
  "seal": {
    emoji: "🦭",
    view: { x0: -60, x1: 60, y0: -30, y1: 30 },
    silhouette: [
      [-58, -2], [-50, -8], [-30, -14], [-5, -16], [20, -14], [38, -10], [48, -6], [55, -3],
      [58, 1], [56, 5], [50, 8], [42, 10], [30, 11], [10, 13], [-15, 13], [-35, 10], [-50, 6],
      [-56, 3], [-62, 8], [-64, 4], [-60, 0], [-64, -4], [-62, -8],
    ],
    parts: [
      // Eye
      { shade: 0.15, pts: [[47, 4], [48.5, 5], [50, 4], [48.5, 3]] },
      // Fore-flipper contour
      { shade: 0.55, pts: [[16, -9], [8, -17], [1, -18], [4, -11], [12, -7]] },
      // Blubber throat/chest resonance layer
      { shade: 0.40, pts: [[10, -8], [26, -7], [38, -4], [28, -1], [12, -2]] },
    ],
    tubes: [
      { tube: "trachea", path: [[8, -4], [20, -3], [30, -2]], label: "Trachea" },
      { tube: "pharynx", path: [[30, -2], [38, 0], [44, 1.5]], label: "Pharynx" },
      { tube: "oral", path: [[44, 1.5], [50, 0.5], [57, -0.5]], label: "Mouth" },
    ],
    tubeScale: 1.3,
    sources: [{ key: "glottis", at: [30, -2], label: "Bilateral larynx" }],
    mouth: {
      param: "mouth",
      splitAt: 8,
      corner: [45, 0.2],
      pivot: [42, -1],
      lowerIdx: [6, 7],
      lowerHalfIdx: [5],
      maxDeg: 42,
      tube: "oral",
    },
  },
  "alligator": {
    emoji: "🐊",
    view: { x0: -120, x1: 120, y0: -44, y1: 42 },
    silhouette: [
      [-118, 2], [-90, -4], [-60, -8], [-30, -14], [0, -16], [30, -14], [50, -10], [70, -8],
      [95, -5], [114, -3], [118, 0], [115, 3], [98, 5], [75, 7], [52, 9], [40, 12], [20, 14],
      [-10, 14], [-40, 11], [-70, 7], [-100, 4],
    ],
    parts: [
      // Eye ridge
      { shade: 0.15, pts: [[54, 9], [56, 11], [58, 9], [56, 8]] },
      // Dorsal osteoderm scute ridge along back & neck
      { shade: 0.60, pts: [[-55, 10], [-35, 13], [-12, 16], [14, 16], [34, 13], [24, 11], [-8, 12], [-42, 8]] },
      // Palatal valve / heavy throat-radiating flank
      { shade: 0.42, pts: [[8, -13], [36, -11], [54, -7], [42, -3], [14, -6]] },
    ],
    tubes: [
      { tube: "trachea", path: [[0, -6], [18, -5], [36, -4]], label: "Trachea" },
      { tube: "pharynx", path: [[36, -4], [46, -2], [54, 0]], label: "Pharynx" },
      { tube: "oral", path: [[54, 0], [80, -1], [112, -1]], label: "Mouth" },
      { tube: "nasal", path: [[54, 2], [80, 4], [113, 2]], label: "Nostrils" },
    ],
    tubeScale: 1.05,
    sources: [{ key: "glottis", at: [36, -4], label: "Bilateral larynx" }],
    mouth: {
      param: "mouth",
      splitAt: 10,
      corner: [60, 0.0],
      pivot: [56, -1.5],
      lowerIdx: [7, 8, 9],
      lowerHalfIdx: [6],
      upperIdx: [10, 11, 12, 13],
      maxDeg: 32,
      upperDeg: 10,
      tube: "oral",
    },
  },
  "elephant": {
    emoji: "🐘",
    view: { x0: -170, x1: 220, y0: -170, y1: 130 },
    silhouette: [
      [-160, 20], [-150, 70], [-110, 105], [-40, 118], [30, 115], [70, 100], [95, 112], [120, 108],
      [140, 85], [148, 55], [146, 25], [140, 5], [132, -20], [128, -60], [122, -110], [120, -150],
      [106, -153], [112, -100], [110, -50], [104, -20], [96, -5], [80, 0], [70, -10], [66, -90],
      [40, -95], [44, -30], [-90, -30], [-95, -95], [-125, -95], [-122, -10], [-150, -5],
    ],
    parts: [
      // Eye
      { shade: 0.15, pts: [[118, 62], [122, 66], [126, 62], [122, 58]] },
      // Ear
      { shade: 0.62, pts: [[70, 100], [40, 60], [55, 25], [85, 40], [95, 80]] },
      // Ivory tusk
      { shade: 0.78, pts: [[126, 28], [148, 12], [164, 18], [146, 24], [128, 36]] },
      // Pharyngeal pouch side-cavity (unique elephant infrasonic resonator)
      { shade: 0.58, pts: [[94, 48], [108, 42], [116, 26], [100, 22], [88, 36]] },
    ],
    tubes: [
      { tube: "trachea", path: [[40, 20], [70, 30], [95, 38]], label: "Trachea" },
      { tube: "pharynx", path: [[95, 38], [112, 50], [124, 58]], label: "Pharynx + pouch" },
      { tube: "oral", path: [[124, 58], [130, 42], [134, 30]], label: "Mouth" },
      { tube: "trunk", path: [[136, 70], [142, 40], [136, 0], [128, -50], [120, -100], [113, -148]], label: "Trunk" },
    ],
    tubeScale: 3,
    sources: [{ key: "glottis", at: [95, 38], label: "Bilateral folds" }, { key: "lips", at: [136, 70], label: "Trunk valve" }],
    trunkLift: {
      param: "mode",
      pivot: [132, 42],
      silhouetteIdx: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
      tube: "trunk",
      maxDeg: 28,
    },
  },
  "wolf": {
    emoji: "🐺",
    view: { x0: -52, x1: 54, y0: -28, y1: 30 },
    silhouette: [
      [-48, -14], [-34, -18], [-12, -16], [8, -12], [20, -6], [34, -3], [46, -2], [49, 1], [46, 5],
      [34, 7], [22, 11], [15, 22], [11, 25], [8, 17], [3, 23], [-1, 15], [-12, 14], [-30, 10], [-46, 2],
    ],
    parts: [
      // Eye & nose
      { shade: 0.15, pts: [[24, 8], [26, 9.5], [28, 8], [26, 6.8]] },
      { shade: 0.2, pts: [[45.5, 4.2], [48.5, 3.8], [48, 1.5], [45.5, 2.2]] },
      // Inner ear & neck ruff contour
      { shade: 0.55, pts: [[10.5, 17.5], [12.5, 22.5], [14.5, 18.5], [12.2, 16.2]] },
      { shade: 0.42, pts: [[-18, -13], [-2, -11], [12, -6], [2, -1], [-16, -6]] },
    ],
    tubes: [
      { tube: "trachea", path: [[-8, -7], [4, -4], [14, -1]], label: "Trachea" },
      { tube: "pharynx", path: [[14, -1], [21, 1.5], [26, 2.5]], label: "Pharynx" },
      { tube: "oral", path: [[26, 2.5], [36, 1.2], [46, 0.5]], label: "Muzzle" },
      { tube: "nasal", path: [[26, 3.5], [37, 4.5], [47, 3.5]], label: "Nostrils" },
    ],
    tubeScale: 1.5,
    sources: [{ key: "glottis", at: [14, -1], label: "Bilateral larynx" }],
    mouth: {
      param: "mouth",
      splitAt: 7,
      corner: [28.5, 0.6],
      pivot: [25, -1],
      lowerIdx: [5, 6],
      lowerHalfIdx: [4],
      maxDeg: 46,
      tube: "oral",
    },
  },
  "cat": {
    emoji: "🐱",
    view: { x0: -22, x1: 22, y0: -14, y1: 16 },
    silhouette: [
      [-20, -8], [-12, -10], [-2, -9], [5, -6], [12, -3.5], [17.5, -2.5], [19, -0.2], [17.5, 2.2],
      [13, 4], [10.5, 6.5], [8.5, 13.5], [4.5, 9.2], [1.5, 13], [-1, 8.2], [-8, 7], [-16, 4], [-20, -1],
    ],
    parts: [
      // Eye & nose
      { shade: 0.15, pts: [[10.5, 4], [11.8, 5], [13, 4], [11.8, 3]] },
      { shade: 0.2, pts: [[17.5, 1.6], [18.8, 1.2], [18.4, 0.1], [17.4, 0.6]] },
      // Inner triangular pinna (ear)
      { shade: 0.55, pts: [[6.0, 9.2], [8.1, 12.1], [9.5, 8.2], [7.5, 7.6]] },
      // Soft chest purr-radiation region
      { shade: 0.42, pts: [[-8, -8], [1, -6.5], [6, -3.5], [-1, -2.5], [-9, -4.5]] },
    ],
    tubes: [
      { tube: "trachea", path: [[-4, -4], [1, -2.5], [5.5, -1]], label: "Trachea" },
      { tube: "pharynx", path: [[5.5, -1], [8.2, 0.2], [10.4, 0.8]], label: "Pharynx" },
      { tube: "oral", path: [[10.4, 0.8], [14, -0.2], [17.6, -0.8]], label: "Mouth" },
      { tube: "nasal", path: [[10.4, 1.4], [14.2, 1.8], [18, 1.1]], label: "Nostrils" },
    ],
    tubeScale: 1.8,
    sources: [{ key: "glottis", at: [5.5, -1], label: "Feline larynx" }],
    mouth: {
      param: "mouth",
      splitAt: 6,
      corner: [12.0, -0.4],
      pivot: [10.4, -1.2],
      lowerIdx: [4, 5],
      lowerHalfIdx: [3],
      maxDeg: 48,
      tube: "oral",
    },
  },
  "elk": {
    emoji: "🦌",
    view: { x0: -82, x1: 86, y0: -56, y1: 68 },
    silhouette: [
      [-76, -34], [-52, -36], [-24, -26], [-2, -14], [14, 2], [28, 12], [46, 12], [68, 8], [76, 12],
      [74, 19], [60, 23], [44, 26], [30, 32], [24, 42], [18, 36], [10, 28], [-6, 14], [-26, 2], [-56, -8], [-74, -18],
    ],
    parts: [
      // Eye
      { shade: 0.15, pts: [[40, 22], [43, 24], [46, 22], [43, 20]] },
      // Antler rack
      { shade: 0.60, pts: [[26, 33], [16, 48], [6, 56], [10, 58], [18, 50], [20, 62], [24, 62], [24, 48], [32, 56], [35, 53], [28, 42], [30, 33]] },
      // Descended pharynx / neck stretch zone
      { shade: 0.42, pts: [[-10, -14], [10, -4], [26, 8], [16, 14], [-14, -4]] },
    ],
    tubes: [
      { tube: "trachea", path: [[-16, -14], [-2, -4], [10, 6]], label: "Trachea" },
      { tube: "pharynx", path: [[10, 6], [22, 13], [36, 17]], label: "Pharynx (stretches)" },
      { tube: "oral", path: [[36, 17], [54, 14], [72, 12]], label: "Mouth" },
      { tube: "nasal", path: [[36, 19], [55, 20], [74, 17]], label: "Nostrils" },
    ],
    tubeScale: 1.5,
    sources: [
      { key: "glottis", at: [10, 6], label: "Bilateral larynx" },
      { key: "whistle", at: [36, 17], label: "Coupled whistle" },
    ],
    mouth: {
      param: "mouth",
      splitAt: 8,
      corner: [49, 14.5],
      pivot: [44, 13.5],
      lowerIdx: [6, 7],
      lowerHalfIdx: [5],
      maxDeg: 40,
      tube: "oral",
    },
    stretch: {
      param: "stretch",
      delta: [-10, -7],
      sourceKey: "glottis",
      tracheaTube: "trachea",
      pharynxTube: "pharynx",
      partIdx: 2,
    },
  },
  "frog": {
    emoji: "🐸",
    view: { x0: -20, x1: 20, y0: -16, y1: 14 },
    silhouette: [
      [-17, -6], [-12, -8], [-4, -8.5], [2, -11.5], [8, -11.5], [12.5, -8.5], [14.5, -4], [17.5, -1.5],
      [18, 1], [15.5, 3.5], [11.5, 5], [9.5, 8.2], [6.5, 8.5], [4.5, 6], [-2, 6.2], [-10, 4.5], [-16, 0.5],
    ],
    parts: [
      // Eye
      { shade: 0.15, pts: [[6.8, 6.5], [8, 7.6], [9.3, 6.5], [8, 5.4]] },
      // Tympanum (bullfrog eardrum disc behind the eye)
      { shade: 0.35, pts: [[2.4, 3.2], [3.6, 4.4], [4.8, 3.2], [3.6, 2.0]] },
      // Elastic gular vocal sac balloon membrane
      { shade: 0.65, pts: [[1.8, -3.2], [3.5, -10.5], [9.4, -10.5], [12.2, -4.6], [7.2, -2.2]] },
    ],
    tubes: [
      { tube: "trachea", path: [[-6, -2.5], [-1.5, -1.2], [2.5, -0.2]], label: "Trachea" },
      { tube: "buccal", path: [[2.5, -0.2], [9.5, 0.4], [17, 0.2]], label: "Buccal" },
      { tube: "sac", path: [[6.5, -0.8], [6.5, -5.5], [7.2, -9.2]], label: "Gular sac" },
    ],
    tubeScale: 1.5,
    sources: [{ key: "glottis", at: [2.5, -0.2], label: "Bilateral larynx" }],
    mouth: {
      param: "mouth",
      splitAt: 8,
      corner: [11.2, 0.2],
      pivot: [9.5, 0.0],
      lowerIdx: [6, 7],
      lowerHalfIdx: [5],
      maxDeg: 48,
      tube: "buccal",
    },
    inflate: {
      param: "sac",
      center: [6.8, -4.5],
      silhouetteIdx: [3, 4, 5],
      partIdx: 2,
      scaleX: 0.26,
      scaleY: 0.40,
    },
  },
};
