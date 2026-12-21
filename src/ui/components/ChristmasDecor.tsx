/**
 * Pure-UI Christmas holiday decorations for SpeakStudio:
 * - SnowflakeIcon: crisp 6-point snowflake SVG for pills and festive example chips
 * - SantaHatIcon: minimal Santa hat perched on the UNIVERSAL THROAT wordmark
 * - ChristmasGarland: slim decorative SVG string-light garland along the top bar
 * - ChristmasSnowCanvas: HiDPI 3-layer drifting snowfall over the 3D vocal stage
 *   with a gentle lateral breeze while speaking and prefers-reduced-motion support.
 */
import { useEffect, useRef } from "react";

export function SnowflakeIcon({ className }: { className?: string }) {
  return (
    <svg
      className={className}
      viewBox="0 0 16 16"
      width="14"
      height="14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.35"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <path d="M8 1.5v13M2.37 4.75l11.26 6.5M13.63 4.75l-11.26 6.5" />
      <path d="M6.4 3.1L8 4.4l1.6-1.3M6.4 12.9L8 11.6l1.6 1.3M2.95 6.85l1.95.2-.45 1.9M13.05 9.15l-1.95-.2.45-1.9M4.45 9.95l.45-1.9-1.95.2M11.55 6.05l-.45 1.9 1.95-.2" />
    </svg>
  );
}

export function SantaHatIcon({ className }: { className?: string }) {
  return (
    <svg
      className={className}
      viewBox="0 0 28 24"
      width="18"
      height="15"
      fill="none"
      aria-hidden="true"
    >
      {/* Main crimson crown */}
      <path
        d="M5 17C5.4 9.6 10.6 3.5 17.8 3.2c3.2-.1 5.7 2.2 6.8 6.4l-2.6 1.2c-.8-2.6-2.4-4-4.6-3.7-2.6.4-4.3 4.3-4.6 9.9H5Z"
        fill="#e63946"
      />
      {/* Subtle fold shadow */}
      <path
        d="M12.8 17c.2-4.8 1.5-8.4 3.8-9.5 1.7-.8 3.5.3 4.6 2.8l-1.9.8c-.7-1.6-1.9-2.2-3.1-1.5-1.5.9-2.1 3.7-2.1 7.4h-1.3Z"
        fill="#b5222f"
      />
      {/* Pom-pom */}
      <circle cx="24.3" cy="10.8" r="2.7" fill="#f8f4f0" />
      <circle cx="23.6" cy="10.1" r="0.9" fill="#ffffff" opacity="0.65" />
      {/* Plush ivory brim */}
      <rect x="2.2" y="15.2" width="17.8" height="4.8" rx="2.4" fill="#f8f4f0" />
      <rect x="3.4" y="16.1" width="15.4" height="1.4" rx="0.7" fill="#ffffff" opacity="0.55" />
    </svg>
  );
}

const GARLAND_BULBS: { x: number; y: number; color: string; cls: string }[] = Array.from({ length: 16 }, (_, i) => {
  const step = 1200 / 16;
  const x = Math.round(step * i + step * 0.5);
  const seg = (i % 4) / 3;
  const y = +(8.5 + Math.sin(Math.PI * ((i % 4) + 0.5) / 4) * 5.2).toFixed(1);
  const palette = ["#f6c967", "#ff5a67", "#34d399", "#93e5ff"];
  const classes = ["st-bulb-a", "st-bulb-b", "st-bulb-c"];
  return {
    x,
    y: seg >= 0 ? y : 10,
    color: palette[i % palette.length],
    cls: classes[i % classes.length],
  };
});

export function ChristmasGarland() {
  return (
    <svg
      className="st-xmas-garland"
      viewBox="0 0 1200 18"
      preserveAspectRatio="none"
      aria-hidden="true"
      data-layout="overlay"
    >
      {/* Subtle scalloped dark-pine wire */}
      <path
        d="M0 4 Q150 15 300 4 T600 4 T900 4 T1200 4"
        fill="none"
        stroke="rgba(34, 72, 56, 0.9)"
        strokeWidth="1.6"
        vectorEffect="non-scaling-stroke"
      />
      <path
        d="M0 4 Q150 15 300 4 T600 4 T900 4 T1200 4"
        fill="none"
        stroke="rgba(246, 201, 103, 0.22)"
        strokeWidth="0.8"
        vectorEffect="non-scaling-stroke"
      />
      {GARLAND_BULBS.map((b, i) => (
        <g key={i} className={b.cls}>
          <rect x={b.x - 1.4} y={b.y - 3.6} width="2.8" height="2.4" rx="0.6" fill="#233b30" />
          <circle cx={b.x} cy={b.y} r="3.4" fill={b.color} opacity="0.26" />
          <circle cx={b.x} cy={b.y} r="2" fill={b.color} />
          <circle cx={b.x - 0.5} cy={b.y - 0.5} r="0.65" fill="#fffaf0" opacity="0.85" />
        </g>
      ))}
    </svg>
  );
}

interface Snowflake {
  x: number;
  y: number;
  r: number;
  layer: 0 | 1 | 2;
  speed: number;
  swayAmp: number;
  swayFreq: number;
  phase: number;
  rot: number;
  rotSpeed: number;
  alpha: number;
}

const FLAKE_COUNT = 46;

function createFlake(w: number, h: number, randomY: boolean): Snowflake {
  const roll = Math.random();
  const layer: 0 | 1 | 2 = roll < 0.48 ? 0 : roll < 0.82 ? 1 : 2;
  const r =
    layer === 0
      ? 0.9 + Math.random() * 0.9
      : layer === 1
        ? 1.7 + Math.random() * 1.4
        : 3.1 + Math.random() * 1.9;
  const speed =
    layer === 0
      ? 10 + Math.random() * 10
      : layer === 1
        ? 18 + Math.random() * 15
        : 26 + Math.random() * 18;
  return {
    x: Math.random() * w,
    y: randomY ? Math.random() * h : -r * 2 - Math.random() * 24,
    r,
    layer,
    speed,
    swayAmp: layer === 0 ? 6 + Math.random() * 8 : layer === 1 ? 10 + Math.random() * 12 : 14 + Math.random() * 16,
    swayFreq: 0.45 + Math.random() * 0.65,
    phase: Math.random() * Math.PI * 2,
    rot: Math.random() * Math.PI * 2,
    rotSpeed: (Math.random() - 0.5) * 0.55,
    alpha:
      layer === 0
        ? 0.22 + Math.random() * 0.2
        : layer === 1
          ? 0.34 + Math.random() * 0.24
          : 0.42 + Math.random() * 0.26,
  };
}

function drawCrystal(ctx: CanvasRenderingContext2D, r: number): void {
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const a = (i * Math.PI) / 3;
    const cx = Math.cos(a);
    const sy = Math.sin(a);
    ctx.moveTo(0, 0);
    ctx.lineTo(cx * r, sy * r);
    const bx = cx * r * 0.58;
    const by = sy * r * 0.58;
    const bl = r * 0.32;
    const a1 = a + 0.62;
    const a2 = a - 0.62;
    ctx.moveTo(bx, by);
    ctx.lineTo(bx + Math.cos(a1) * bl, by + Math.sin(a1) * bl);
    ctx.moveTo(bx, by);
    ctx.lineTo(bx + Math.cos(a2) * bl, by + Math.sin(a2) * bl);
  }
  ctx.stroke();
}

export function ChristmasSnowCanvas({ speaking }: { speaking: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const speakingRef = useRef(speaking);
  speakingRef.current = speaking;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion = Boolean(
      typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches,
    );

    let width = 0;
    let height = 0;
    let dpr = 1;
    let flakes: Snowflake[] = [];
    let rafId = 0;
    let lastTime = performance.now();
    let elapsed = 0;
    let breeze = 0;

    const renderFrame = (dt: number) => {
      if (width <= 0 || height <= 0) return;
      elapsed += dt;
      const targetBreeze = speakingRef.current ? 1 : 0;
      breeze += (targetBreeze - breeze) * Math.min(1, dt * 3.2);

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      for (let i = 0; i < flakes.length; i++) {
        const f = flakes[i];
        if (dt > 0) {
          const flutter = breeze * (18 + f.layer * 14) * (0.65 + 0.35 * Math.sin(elapsed * 2.4 + f.phase));
          f.y += f.speed * (1 + breeze * 0.25) * dt;
          f.x += (Math.sin(elapsed * f.swayFreq + f.phase) * f.swayAmp * 0.45 + flutter) * dt;
          f.rot += f.rotSpeed * (1 + breeze * 0.6) * dt;

          if (f.y > height + f.r * 3) {
            flakes[i] = createFlake(width, height, false);
            continue;
          }
          if (f.x > width + f.r * 4) f.x = -f.r * 3;
          else if (f.x < -f.r * 4) f.x = width + f.r * 3;
        }

        if (f.layer === 2) {
          ctx.save();
          ctx.translate(f.x, f.y);
          ctx.rotate(f.rot);
          ctx.strokeStyle = `rgba(244, 248, 255, ${f.alpha.toFixed(3)})`;
          ctx.lineWidth = 0.9;
          ctx.lineCap = "round";
          drawCrystal(ctx, f.r);
          ctx.restore();
        } else if (f.layer === 1) {
          const grad = ctx.createRadialGradient(f.x, f.y, 0, f.x, f.y, f.r * 1.45);
          grad.addColorStop(0, `rgba(255, 252, 248, ${f.alpha.toFixed(3)})`);
          grad.addColorStop(1, "rgba(255, 252, 248, 0)");
          ctx.fillStyle = grad;
          ctx.beginPath();
          ctx.arc(f.x, f.y, f.r * 1.45, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.fillStyle = `rgba(232, 244, 255, ${f.alpha.toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    };

    const resize = () => {
      const rect = parent.getBoundingClientRect();
      const nextW = Math.max(1, Math.round(rect.width));
      const nextH = Math.max(1, Math.round(rect.height));
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      const needsSeed = flakes.length === 0 || width === 0;
      const sx = width > 0 ? nextW / width : 1;
      const sy = height > 0 ? nextH / height : 1;
      width = nextW;
      height = nextH;
      canvas.width = Math.max(1, Math.round(width * dpr));
      canvas.height = Math.max(1, Math.round(height * dpr));
      if (needsSeed) {
        flakes = Array.from({ length: FLAKE_COUNT }, () => createFlake(width, height, true));
      } else {
        for (const f of flakes) {
          f.x *= sx;
          f.y *= sy;
        }
      }
      if (reducedMotion) renderFrame(0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(parent);

    if (reducedMotion) {
      return () => {
        ro.disconnect();
      };
    }

    const tick = (now: number) => {
      const dt = Math.min(0.05, Math.max(0, (now - lastTime) / 1000));
      lastTime = now;
      renderFrame(dt);
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  return <canvas ref={canvasRef} className="st-xmas-snow" aria-hidden="true" data-layout="overlay" />;
}
