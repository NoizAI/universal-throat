/**
 * Biomechanical HUD for Realistic (@crzytooth-inspired) mode:
 * derives live extrinsic/intrinsic muscle loads and cranial nerve activations from CHIMERA's
 * live articulators and telemetry, and draws crisp non-overlapping coral/violet telemetry overlays.
 */
import type { HumanArtic, HumanFrame } from "../../wasm/types.ts";
import { NEUTRAL } from "../../wasm/engine.ts";
import type { TelemetryMessage } from "../../worklet/protocol.ts";
import { uiText, type UiLang } from "../i18n.ts";

export interface MuscleLoad {
  code: string;
  name: string;
  /** 0..1 normalized activation */
  load: number;
}

export interface NerveState {
  code: string;
  name: string;
  /** 0..1 activation */
  load: number;
}

export interface BiomechTelemetry {
  muscles: MuscleLoad[];
  nerves: NerveState[];
  tipSpeed: number;
}

const clamp01 = (x: number) => Math.max(0, Math.min(1, x));

export class BiomechTracker {
  private prevTipX = 0;
  private prevTipY = 0;
  private hasPrev = false;
  private smoothSpeed = 0;
  private smoothLoads = new Float32Array(8);

  reset(): void {
    this.hasPrev = false;
    this.smoothSpeed = 0;
    this.smoothLoads.fill(0);
  }

  update(a: HumanArtic, f: HumanFrame, tele: TelemetryMessage | null, dt: number): BiomechTelemetry {
    const safeDt = Math.max(0.004, Math.min(0.1, dt));
    if (this.hasPrev) {
      const dist = Math.hypot(f.tip.x - this.prevTipX, f.tip.y - this.prevTipY);
      const speed = dist / safeDt; // cm/s
      this.smoothSpeed += (speed - this.smoothSpeed) * (1 - Math.exp(-safeDt / 0.09));
    }
    this.prevTipX = f.tip.x;
    this.prevTipY = f.tip.y;
    this.hasPrev = true;

    const voicing = tele ? clamp01(tele.t.voicing) : 0;
    const pLung = tele ? clamp01(tele.t.pLung / 12) : 0;

    // Anatomical muscle activation estimates from live articulator deflections around rest
    const dTbX = a.tbX - NEUTRAL.tbX;
    const dTbY = a.tbY - NEUTRAL.tbY;
    const dTtY = a.ttY - NEUTRAL.ttY;
    const dJaw = Math.max(0, a.jaw - NEUTRAL.jaw);
    const dLip = Math.abs(a.lipAp - NEUTRAL.lipAp) + Math.abs(1 - a.lipWidth) * 0.8 + Math.max(0, a.lipProt) * 0.6;
    const velumShut = clamp01(1 - (f.velumPort / 0.35));

    const raw = [
      // SL: Superior longitudinal — curls & lifts tongue tip
      clamp01(0.12 + a.ttCurl * 0.75 + Math.max(0, dTtY) * 0.35 + Math.min(0.4, this.smoothSpeed / 45)),
      // IL: Inferior longitudinal — depresses / retracts tip
      clamp01(0.10 + Math.max(0, -dTtY) * 0.42 + a.lateral * 0.35),
      // GG: Genioglossus — advances & raises tongue body forward
      clamp01(0.18 + Math.max(0, dTbX) * 0.48 + Math.max(0, dTbY) * 0.25 + pLung * 0.12),
      // SG: Styloglossus — pulls tongue body up & back
      clamp01(0.14 + Math.max(0, -dTbX) * 0.45 + Math.max(0, dTbY) * 0.38),
      // HG: Hyoglossus — lowers / flattens tongue body toward hyoid
      clamp01(0.12 + Math.max(0, -dTbY) * 0.50 + dJaw * 0.18),
      // PG: Palatoglossus — posterior tongue / velar elevation
      clamp01(0.14 + Math.max(0, -dTbX) * 0.30 + (1 - velumShut) * 0.55 + a.epilarynx * 0.20),
      // VP: Levator veli palatini — seals velopharyngeal port
      clamp01(0.15 + velumShut * 0.70 * (0.35 + 0.65 * pLung)),
      // LX: Intrinsic laryngeal / hyoid strap muscles
      clamp01(0.10 + voicing * 0.65 + Math.abs(a.larynx) * 0.30 + a.epilarynx * 0.25),
    ];

    const alpha = 1 - Math.exp(-safeDt / 0.065);
    for (let i = 0; i < 8; i++) {
      this.smoothLoads[i] += (raw[i] - this.smoothLoads[i]) * alpha;
    }

    const muscles: MuscleLoad[] = [
      { code: "SL", name: "sup. long.", load: this.smoothLoads[0] },
      { code: "IL", name: "inf. long.", load: this.smoothLoads[1] },
      { code: "GG", name: "genioglossus", load: this.smoothLoads[2] },
      { code: "SG", name: "styloglossus", load: this.smoothLoads[3] },
      { code: "HG", name: "hyoglossus", load: this.smoothLoads[4] },
      { code: "PG", name: "palatoglossus", load: this.smoothLoads[5] },
      { code: "VP", name: "lev. veli", load: this.smoothLoads[6] },
      { code: "LX", name: "laryngeal", load: this.smoothLoads[7] },
    ];

    const nerves: NerveState[] = [
      { code: "XII", name: "hypoglossal", load: clamp01((this.smoothLoads[0] + this.smoothLoads[2] + this.smoothLoads[3] + this.smoothLoads[4]) / 3.2) },
      { code: "V3", name: "mandibular", load: clamp01(0.12 + dJaw * 0.52) },
      { code: "VII", name: "facial", load: clamp01(0.10 + dLip * 0.42) },
      { code: "IX", name: "glossophar.", load: clamp01(0.10 + this.smoothLoads[5] * 0.72 + Math.abs(a.root) * 0.35) },
      { code: "X", name: "vagus", load: clamp01((this.smoothLoads[6] + this.smoothLoads[7]) * 0.55) },
    ];

    return { muscles, nerves, tipSpeed: this.smoothSpeed };
  }
}

export interface CalloutItem {
  x: number;
  y: number;
  text: string;
  align: "left" | "right";
}

export interface RealisticFooterInfo {
  sound: string | null;
  formants: number[];
  f0: number | null;
  voicing: number;
  pLung: number;
  jaw: number;
  velumOpen: boolean;
}

/**
 * Draw the crzytooth-inspired dark coral/violet telemetry HUD on the 2D overlay canvas.
 * Keeps all text >= 11px and strictly inside canvas bounds without overlapping the 3D anatomy.
 */
export function drawRealisticHud(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  bio: BiomechTelemetry,
  tele: TelemetryMessage | null,
  callouts: CalloutItem[],
  footer?: RealisticFooterInfo,
  lang: UiLang = "en",
): void {
  if (w < 240 || h < 220) return;
  const t = uiText(lang);

  ctx.save();
  ctx.textBaseline = "middle";

  const pad = 14;
  const compact = w < 440;

  // Helper: draw subtle scientific L-corner brackets on HUD panels
  const drawBrackets = (x: number, y: number, bw: number, bh: number, color: string, len = 6) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    // top-left
    ctx.moveTo(x, y + len); ctx.lineTo(x, y); ctx.lineTo(x + len, y);
    // top-right
    ctx.moveTo(x + bw - len, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + len);
    // bottom-left
    ctx.moveTo(x, y + bh - len); ctx.lineTo(x, y + bh); ctx.lineTo(x + len, y + bh);
    // bottom-right
    ctx.moveTo(x + bw - len, y + bh); ctx.lineTo(x + bw, y + bh); ctx.lineTo(x + bw, y + bh - len);
    ctx.stroke();
  };

  // ---- Top-left: MUSCLE LOAD panel
  const panelW = compact ? Math.min(188, w * 0.52) : Math.min(254, w * 0.44);
  const cols = compact ? 1 : 2;
  const shown = compact ? bio.muscles.slice(0, 4) : bio.muscles;
  const rows = Math.ceil(shown.length / cols);
  const rowH = 18;
  const headerH = 22;
  const panelH = headerH + rows * rowH + 8;

  ctx.fillStyle = "rgba(6, 4, 9, 0.78)";
  ctx.strokeStyle = "rgba(255, 107, 129, 0.18)";
  ctx.lineWidth = 1;
  ctx.fillRect(pad, pad, panelW, panelH);
  ctx.strokeRect(pad + 0.5, pad + 0.5, panelW - 1, panelH - 1);
  drawBrackets(pad + 0.5, pad + 0.5, panelW - 1, panelH - 1, "rgba(255, 107, 129, 0.78)");

  ctx.fillStyle = "#ff6b81";
  ctx.fillRect(pad + 1, pad + 1, 2.5, headerH - 2);

  ctx.font = '600 11px "Archivo", system-ui, sans-serif';
  ctx.fillStyle = "#f2b8c2";
  ctx.textAlign = "left";
  ctx.fillText(t.hudMuscle, pad + 10, pad + headerH * 0.5 + 1);
  if (!compact) {
    ctx.fillStyle = "#8c6d77";
    ctx.textAlign = "right";
    ctx.fillText(t.hudEmg, pad + panelW - 8, pad + headerH * 0.5 + 1);
  }

  const colW = (panelW - 16) / cols;
  for (let i = 0; i < shown.length; i++) {
    const m = shown[i];
    const col = Math.floor(i / rows);
    const row = i % rows;
    const x0 = pad + 8 + col * colW;
    const y0 = pad + headerH + 4 + row * rowH;
    const pct = Math.round(m.load * 100);

    ctx.font = '600 11px "Archivo", system-ui, sans-serif';
    ctx.fillStyle = "#f5efe9";
    ctx.textAlign = "left";
    ctx.fillText(m.code, x0, y0 + 7);

    const barX = x0 + 26;
    const barW = Math.max(24, colW - 64);
    ctx.fillStyle = "rgba(255, 107, 129, 0.14)";
    ctx.fillRect(barX, y0 + 4, barW, 5);
    ctx.fillStyle = m.load > 0.65 ? "#ff8599" : "#e65b73";
    ctx.fillRect(barX, y0 + 4, barW * m.load, 5);

    ctx.font = '500 11px "Archivo", system-ui, sans-serif';
    ctx.fillStyle = "#d9c2c7";
    ctx.textAlign = "right";
    ctx.fillText(String(pct), x0 + colW - 6, y0 + 7);
  }

  // ---- Top-right: NERVES panel
  const nerveW = compact ? Math.min(132, w - panelW - pad * 3) : Math.min(176, w - panelW - pad * 3);
  if (nerveW >= 116) {
    const nx = w - pad - nerveW;
    const nRows = bio.nerves.length;
    const nRowH = 18;
    const nH = headerH + nRows * nRowH + 6;
    ctx.fillStyle = "rgba(6, 4, 11, 0.78)";
    ctx.strokeStyle = "rgba(139, 92, 246, 0.22)";
    ctx.lineWidth = 1;
    ctx.fillRect(nx, pad, nerveW, nH);
    ctx.strokeRect(nx + 0.5, pad + 0.5, nerveW - 1, nH - 1);
    drawBrackets(nx + 0.5, pad + 0.5, nerveW - 1, nH - 1, "rgba(139, 92, 246, 0.82)");

    ctx.fillStyle = "#8b5cf6";
    ctx.fillRect(nx + 1, pad + 1, 2.5, headerH - 2);

    ctx.font = '600 11px "Archivo", system-ui, sans-serif';
    ctx.fillStyle = "#cbb8ff";
    ctx.textAlign = "left";
    ctx.fillText(t.hudNerves, nx + 10, pad + headerH * 0.5 + 1);

    if (tele && tele.t.outRms > 0.008) {
      const liveW = ctx.measureText(t.hudLive).width;
      const dotX = Math.max(nx + 64, nx + nerveW - 8 - liveW - 7);
      ctx.fillStyle = "#ff5e78";
      ctx.beginPath();
      ctx.arc(dotX, pad + headerH * 0.5, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#f5efe9";
      ctx.textAlign = "right";
      ctx.fillText(t.hudLive, nx + nerveW - 8, pad + headerH * 0.5 + 1);
    }

    for (let i = 0; i < bio.nerves.length; i++) {
      const nv = bio.nerves[i];
      const y = pad + headerH + 3 + i * nRowH + 8;
      const active = nv.load > 0.32;
      ctx.fillStyle = active ? "rgba(139, 92, 246, 0.36)" : "rgba(139, 92, 246, 0.12)";
      ctx.fillRect(nx + 8, y - 7, 28, 14);
      ctx.font = '700 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = active ? "#e9ddff" : "#b8a6db";
      ctx.textAlign = "center";
      ctx.fillText(nv.code, nx + 22, y + 0.5);

      const bx = nx + 42;
      const bw = Math.max(20, nerveW - 52);
      ctx.fillStyle = "rgba(139, 92, 246, 0.14)";
      ctx.fillRect(bx, y - 2, bw, 4);
      ctx.fillStyle = active ? "#a78bfa" : "#6d4fc2";
      ctx.fillRect(bx, y - 2, bw * nv.load, 4);
    }
  }

  // ---- Anatomical Callout Pills (mid-canvas safe zone)
  const footerH = footer ? 34 : 0;
  const safeTop = pad + panelH + 22;
  const safeBottom = h - pad - footerH - 22;
  if (safeBottom > safeTop + 30 && !compact) {
    const placed: { x0: number; y0: number; x1: number; y1: number }[] = [];
    ctx.font = '600 11px "Archivo", system-ui, sans-serif';
    for (const c of callouts) {
      if (c.y < safeTop || c.y > safeBottom || c.x < 30 || c.x > w - 30) continue;
      const tw = ctx.measureText(c.text).width;
      const pillW = tw + 16;
      const pillH = 20;
      const lead = 24;
      const px = c.align === "left" ? Math.max(pad, c.x - lead - pillW) : Math.min(w - pad - pillW, c.x + lead);
      const py = c.y - pillH / 2;
      const box = { x0: px - 4, y0: py - 4, x1: px + pillW + 4, y1: py + pillH + 4 };
      if (placed.some((p) => box.x0 < p.x1 && box.x1 > p.x0 && box.y0 < p.y1 && box.y1 > p.y0)) continue;
      placed.push(box);

      ctx.strokeStyle = "rgba(255, 130, 148, 0.68)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(c.x, c.y, 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(c.align === "left" ? c.x - 4 : c.x + 4, c.y);
      ctx.lineTo(c.align === "left" ? px + pillW : px, c.y);
      ctx.stroke();

      ctx.fillStyle = "rgba(10, 6, 10, 0.84)";
      ctx.strokeStyle = "rgba(255, 107, 129, 0.48)";
      ctx.fillRect(px, py, pillW, pillH);
      ctx.strokeRect(px + 0.5, py + 0.5, pillW - 1, pillH - 1);

      ctx.fillStyle = "#f5efe9";
      ctx.textAlign = "left";
      ctx.fillText(c.text, px + 8, py + pillH * 0.5 + 0.5);
    }
  }

  // ---- Sleek bottom telemetry strip (replaces legacy WarGames drawReadouts in Realistic mode)
  if (footer) {
    const fy = h - pad - footerH;
    const fw = w - pad * 2;
    ctx.fillStyle = "rgba(6, 4, 9, 0.84)";
    ctx.strokeStyle = "rgba(255, 107, 129, 0.18)";
    ctx.lineWidth = 1;
    ctx.fillRect(pad, fy, fw, footerH);
    ctx.strokeRect(pad + 0.5, fy + 0.5, fw - 1, footerH - 1);
    drawBrackets(pad + 0.5, fy + 0.5, fw - 1, footerH - 1, "rgba(255, 107, 129, 0.65)", 5);

    const items: { k: string; v: string; accent: string }[] = [
      { k: t.hudPhone, v: footer.sound ?? "—", accent: "#ff7a90" },
      { k: t.hudF0, v: footer.f0 && footer.voicing > 0.25 ? `${footer.f0.toFixed(0)} Hz` : "—", accent: "#c084fc" },
      { k: t.hudLungs, v: `${footer.pLung.toFixed(1)} cmH₂O`, accent: "#ff9a76" },
      { k: t.hudJaw, v: `${footer.jaw.toFixed(1)} cm`, accent: "#f5efe9" },
      { k: t.hudVelum, v: footer.velumOpen ? t.hudOpen : t.hudShut, accent: "#f5efe9" },
    ];
    if (!compact && footer.formants.length >= 2) {
      items.splice(2, 0, {
        k: t.hudFormants,
        v: `${Math.round(footer.formants[0])}/${Math.round(footer.formants[1])} Hz`,
        accent: "#e0bfc6",
      });
    }
    const cellW = fw / items.length;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const cx = pad + i * cellW + 10;
      if (i > 0) {
        ctx.strokeStyle = "rgba(255, 107, 129, 0.16)";
        ctx.beginPath();
        ctx.moveTo(pad + i * cellW + 0.5, fy + 6);
        ctx.lineTo(pad + i * cellW + 0.5, fy + footerH - 6);
        ctx.stroke();
      }
      ctx.font = '600 11px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = "#b89ca4";
      ctx.textAlign = "left";
      ctx.fillText(it.k, cx, fy + 10);
      ctx.font = '600 12px "Archivo", system-ui, sans-serif';
      ctx.fillStyle = it.accent;
      ctx.fillText(it.v, cx, fy + 24);
    }
  }

  ctx.restore();
}
