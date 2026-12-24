/**
 * The face screen in 3D: the head, turned with the pointer (drag to turn, wheel or pinch to zoom,
 * right-drag to pan, double-click to go back). The articulators can't be dragged here; the 2D
 * view keeps the handles. three.js draws into its own canvas, which is copied into the screen's
 * 2D canvas each frame so the readouts, the words at the mouth and the glow pass are the 2D
 * view's own.
 */
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Anatomy3D } from "../render/anatomy3d.ts";
import { RealisticAnatomy3D } from "../render/realistic3d.ts";
import { BiomechTracker, drawRealisticHud } from "../render/realisticHud.ts";
import { drawPartsOverlay, hitTestPartsOverlay, type ProjectedPartHit } from "../render/partsOverlay3d.ts";
import { getUiLang } from "../i18n.ts";
import { Petting } from "../render/petting.ts";
import { drawReadouts } from "../render/readouts.ts";
import { recording } from "../../song/record.ts";
import { Glow, handle, label, ring } from "../render/vector.ts";
import { engine } from "../../audio/AudioEngine.ts";
import { sameBody } from "../body.ts";
import { useStore } from "../store.ts";
import { useSpeech } from "../speech.ts";
import { VoiceModel } from "../analysis.ts";
import { useModel } from "../useModel.ts";
import { cssScale } from "../useCanvas.ts";
import { V } from "../colors.ts";
import { articulatorSlots, tractInfo, type InfoFn, type OverlayFn, type SlotsFn } from "./AnatomyView.tsx";
import { faceHandles, type HandleId, type ViewFlags } from "../render/anatomy.ts";
import { ARTIC_KEYS, type HumanArtic } from "../../wasm/engine.ts";
import type { TelemetryMessage } from "../../worklet/protocol.ts";

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));

/**
 * A head driven by something other than the live engine (the duet page's recordings): its own
 * body's model and view flags, and each frame's telemetry. `tele` null holds the head in `artic`
 * with the voice at rest; a new `epoch` (a seek) drops the face's and the airflow's history.
 */
export interface HeadFeed {
  model: VoiceModel;
  view: ViewFlags;
  frame(): { tele: TelemetryMessage | null; artic: HumanArtic; epoch: number };
  /** cap on the device pixel ratio (two heads on a phone draw half the pixels at 1.5) */
  maxDpr?: number;
  /** which way the head turns to show its face (see Anatomy3D.facing) */
  facing?: 1 | -1;
}

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

export function AnatomyView3D(props: { slots?: SlotsFn; info?: InfoFn; showFormants?: boolean; overlay?: OverlayFn; feed?: HeadFeed; readouts?: boolean; view?: ViewFlags }) {
  const feedRef = useRef<HeadFeed | undefined>(props.feed);
  feedRef.current = props.feed;
  // the live head's view flags, when not the face screen's toggles (the Song page's fixed look)
  const viewRef = useRef<ViewFlags | undefined>(props.view);
  viewRef.current = props.view;
  const readoutsRef = useRef(props.readouts ?? true);
  readoutsRef.current = props.readouts ?? true;
  const overlayRef = useRef<OverlayFn | undefined>(props.overlay);
  overlayRef.current = props.overlay;
  const formantsRef = useRef(props.showFormants ?? true);
  formantsRef.current = props.showFormants ?? true;
  const slotsRef = useRef<SlotsFn>(props.slots ?? articulatorSlots);
  slotsRef.current = props.slots ?? articulatorSlots;
  const infoRef = useRef<InfoFn>(props.info ?? tractInfo);
  infoRef.current = props.info ?? tractInfo;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const model = useModel();
  const realistic = useStore((s) => !props.feed && s.view.style === "realistic");
  const [failed, setFailed] = useState(false);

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
      // the palette's sRGB values go straight through, as on the 2D screens
      gl.outputColorSpace = THREE.LinearSRGBColorSpace;
    }
    gl.setClearColor(0x000000, 1);
    const vecRenderer = realistic ? null : new Anatomy3D();
    const realRenderer = realistic ? new RealisticAnatomy3D() : null;
    const biomech = realistic ? new BiomechTracker() : null;
    if (vecRenderer) {
      vecRenderer.centred = !readoutsRef.current;
      vecRenderer.facing = feedRef.current?.facing ?? 1;
    }
    if (realRenderer) {
      realRenderer.initEnv(gl);
      realRenderer.centred = !readoutsRef.current;
      realRenderer.facing = feedRef.current?.facing ?? 1;
    }
    const active = realRenderer ?? vecRenderer!;
    const glow = realistic ? null : new Glow();
    const camera = active.camera;
    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.7;
    controls.zoomSpeed = 0.8;
    controls.screenSpacePanning = true;
    controls.minDistance = realistic ? 12 : 20;
    controls.maxDistance = realistic ? 90 : 220;

    // camera moves (the opening turn from the side view, double-click home): orbit round the target
    const tween = { on: false, t: 0, dur: 1, p0: new THREE.Vector3(), q0: new THREE.Vector3(), p1: new THREE.Vector3(), q1: new THREE.Vector3() };
    const s0 = new THREE.Spherical(), s1 = new THREE.Spherical(), off = new THREE.Vector3();
    const moveTo = (pos: THREE.Vector3, target: THREE.Vector3, dur: number) => {
      tween.p0.copy(camera.position);
      tween.q0.copy(controls.target);
      tween.p1.copy(pos);
      tween.q1.copy(target);
      tween.t = 0;
      tween.dur = dur;
      tween.on = true;
    };
    const stepTween = (dt: number) => {
      if (!tween.on) return;
      tween.t = Math.min(1, tween.t + dt / tween.dur);
      const e = ease(tween.t);
      s0.setFromVector3(off.copy(tween.p0).sub(tween.q0));
      s1.setFromVector3(off.copy(tween.p1).sub(tween.q1));
      let dth = s1.theta - s0.theta;
      dth -= Math.round(dth / (2 * Math.PI)) * 2 * Math.PI;
      s0.set(s0.radius + (s1.radius - s0.radius) * e, s0.phi + (s1.phi - s0.phi) * e, s0.theta + dth * e);
      controls.target.lerpVectors(tween.q0, tween.q1, e);
      camera.position.copy(controls.target).add(off.setFromSpherical(s0));
      if (tween.t >= 1) tween.on = false;
    };
    controls.addEventListener("start", () => (tween.on = false));
    let posed: VoiceModel | null = null;
    /** the head centre the camera was placed for (a new body moves the view with it) */
    const posedTarget = new THREE.Vector3();
    const home = () => {
      const m = feedRef.current?.model ?? model.current;
      if (m) {
        const p = active.poses(m);
        moveTo(p.home, p.target, 0.9);
      }
    };

    // ---- Interactive 3D control handles (Tongue body, Tongue tip, Jaw, Lips, Soft palate, Larynx)
    // Projected onto the 2D overlay canvas; grabbing a handle temporarily pauses OrbitControls and
    // raycasts smoothly onto the z = 0 midsagittal plane so dragging works from any 3D camera angle.
    const raycaster = new THREE.Raycaster();
    const ndc = new THREE.Vector2();
    const midPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
    const camPlane = new THREE.Plane();
    const hitPt = new THREE.Vector3();
    const camDir = new THREE.Vector3();
    let projHandles: { id: HandleId; label: string; x: number; y: number; bx: number; by: number }[] = [];
    let hoverHandle: HandleId | null = null;
    let dragHandle: { id: HandleId; start: { x: number; y: number }; artic: HumanArtic; pointerId: number } | null = null;
    let projParts: ProjectedPartHit[] = [];
    let hoverPart: string | null = null;
    let pinnedPart: string | null = null;

    const screenToBody = (clientX: number, clientY: number, fallbackPos?: { x: number; y: number }): { x: number; y: number } | null => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      ndc.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
      raycaster.setFromCamera(ndc, camera);
      // If camera is nearly parallel to z=0 (straight front/back), intersect camera-facing plane through handle
      camera.getWorldDirection(camDir);
      const plane = Math.abs(camDir.z) > 0.18
        ? midPlane
        : camPlane.setFromNormalAndCoplanarPoint(camDir.clone().negate(), hitPt.set(fallbackPos?.x ?? 3, fallbackPos?.y ?? 6, 0));
      if (!raycaster.ray.intersectPlane(plane, hitPt)) return null;
      return { x: hitPt.x, y: hitPt.y };
    };

    const pickHandle = (clientX: number, clientY: number): HandleId | null => {
      if (feedRef.current) return null;
      const rect = canvas.getBoundingClientRect();
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      let best: HandleId | null = null;
      let bd = 24; // 24 px hit radius
      for (const h of projHandles) {
        const d = Math.hypot(h.x - sx, h.y - sy);
        if (d < bd) {
          bd = d;
          best = h.id;
        }
      }
      return best;
    };

    const pickPart = (clientX: number, clientY: number): string | null => {
      if (feedRef.current || projParts.length === 0) return null;
      const rect = canvas.getBoundingClientRect();
      return hitTestPartsOverlay(projParts, clientX - rect.left, clientY - rect.top);
    };

    const onHandleDown = (e: PointerEvent) => {
      if (e.button !== 0 || feedRef.current) return;
      const id = pickHandle(e.clientX, e.clientY);
      if (!id) {
        const pid = pickPart(e.clientX, e.clientY);
        if (pid) {
          pinnedPart = pinnedPart === pid ? null : pid;
          e.stopImmediatePropagation();
          e.preventDefault();
        } else if (pinnedPart) {
          pinnedPart = null;
        }
        return;
      }
      const hObj = projHandles.find((h) => h.id === id);
      const p = screenToBody(e.clientX, e.clientY, hObj ? { x: hObj.bx, y: hObj.by } : undefined);
      if (!p) return;
      // Take ownership away from OrbitControls while dragging an articulator handle
      controls.enabled = false;
      e.stopImmediatePropagation();
      e.preventDefault();
      canvas.setPointerCapture?.(e.pointerId);
      const st = useStore.getState();
      dragHandle = { id, start: p, artic: { ...st.artic }, pointerId: e.pointerId };
      hoverHandle = id;
      canvas.style.cursor = "grabbing";
      if (!st.started) void (st.mode === "play" && !st.hold ? st.toggleBreath() : st.start());
    };

    const onHandleMove = (e: PointerEvent) => {
      if (feedRef.current) return;
      if (!dragHandle) {
        const id = pickHandle(e.clientX, e.clientY);
        const pid = id ? null : pickPart(e.clientX, e.clientY);
        if (id !== hoverHandle || pid !== hoverPart) {
          hoverHandle = id;
          hoverPart = pid;
          canvas.style.cursor = id ? "grab" : pid ? "pointer" : "";
        }
        return;
      }
      e.stopImmediatePropagation();
      const m = model.current;
      if (!m) return;
      const p = screenToBody(e.clientX, e.clientY, dragHandle.start);
      if (!p) return;
      const t = m.tract;
      const k = t.scale;
      const dx = (p.x - dragHandle.start.x) / k;
      const dy = (p.y - dragHandle.start.y) / k;
      const set = useStore.getState().setArtic;
      const a0 = dragHandle.artic;
      switch (dragHandle.id) {
        case "tongue": {
          const q = t.unP(p.x, p.y);
          set({ tbX: clamp(q.x, -3.5, 4.5), tbY: clamp(q.y, 2.5, 10.2) });
          break;
        }
        case "tip": {
          const q = t.unP(p.x, p.y);
          set({ ttX: clamp(q.x, 1.5, 7.6), ttY: clamp(q.y, 4.0, 10.6) }, false);
          break;
        }
        case "jaw":
          set({ jaw: clamp(a0.jaw - dy, -0.1, 2.6) });
          break;
        case "lips":
          if (e.shiftKey) set({ lipWidth: clamp(a0.lipWidth + dx * 0.6, 0, 1) });
          else set({ lipAp: clamp(a0.lipAp - dy * 1.2, -0.4, 2.4), lipProt: clamp(a0.lipProt + dx, -0.2, 1.5) });
          break;
        case "velum":
          set({ velum: clamp(a0.velum - dy * 0.9, 0, 1.4) });
          break;
        case "larynx":
          set({ larynx: clamp(a0.larynx + dy, -1.6, 1.6) });
          break;
      }
    };

    const onHandleUp = (e: PointerEvent) => {
      if (!dragHandle) return;
      canvas.releasePointerCapture?.(dragHandle.pointerId);
      dragHandle = null;
      controls.enabled = true;
      hoverHandle = pickHandle(e.clientX, e.clientY);
      canvas.style.cursor = hoverHandle ? "grab" : "";
    };

    const onDblClick = (e: MouseEvent) => {
      const id = pickHandle(e.clientX, e.clientY);
      if (id === "tip") {
        useStore.getState().setArtic({}, true);
        return;
      }
      home();
    };

    // Capture phase ensures handle grabs intercept before OrbitControls begins rotating
    canvas.addEventListener("pointerdown", onHandleDown, { capture: true });
    window.addEventListener("pointermove", onHandleMove);
    window.addEventListener("pointerup", onHandleUp);
    window.addEventListener("pointercancel", onHandleUp);
    canvas.addEventListener("dblclick", onDblClick);

    // petting: a mouse wiggled over the top of the head (no button down: that turns the head)
    const pet = new Petting();
    let crown: { x: number; y: number; cmPx: number } | null = null;
    let lastPt: [number, number] | null = null;
    const onHover = (e: PointerEvent) => {
      if (e.buttons !== 0 || e.pointerType === "touch" || !crown) {
        lastPt = null;
        return;
      }
      const p: [number, number] = [e.offsetX, e.offsetY];
      // over the crown: within 6 cm of its top, and not below the brow
      const near = Math.hypot(p[0] - crown.x, p[1] - crown.y) < 6 * crown.cmPx && p[1] < crown.y + 4.5 * crown.cmPx;
      if (near && lastPt) pet.stroke(Math.hypot(p[0] - lastPt[0], p[1] - lastPt[1]) / crown.cmPx);
      lastPt = near ? p : null;
    };
    const offHead = () => {
      lastPt = null;
      hoverPart = null;
    };
    canvas.addEventListener("pointermove", onHover);
    canvas.addEventListener("pointerleave", offHead);

    let w = 0, h = 0, dpr = 1;
    const maxDpr = () => Math.min(feedRef.current?.maxDpr ?? 2, window.devicePixelRatio || 1);
    /** a fed head (no settings of its own to keep) goes back to its framing when its pane changes shape */
    let refit = false;
    const fit = () => {
      const b = wrap.getBoundingClientRect();
      dpr = maxDpr();
      refit = !!feedRef.current && (b.width !== w || b.height !== h);
      w = b.width;
      h = b.height;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
      gl.setPixelRatio(dpr);
      gl.setSize(Math.max(1, w), Math.max(1, h), false);
      active.resize(Math.max(1, w), Math.max(1, h));
    };
    const ro = new ResizeObserver(fit);
    ro.observe(wrap);
    let raf = 0;
    let last = performance.now();
    let fTick = 0;
    let formants: number[] = [];
    let epoch = -1;
    // Continuous biological motion smoothing (eliminates telemetry step jumps & abrupt rest snaps)
    let smoothA: HumanArtic | null = null;
    const loop = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      // the face's expression keeps real time (a held note lasts as long at a low frame rate)
      const elapsed = Math.min(0.5, (now - last) / 1000);
      last = now;
      if (maxDpr() !== dpr) fit();
      const st = useStore.getState();
      const feed = feedRef.current;
      let tele: TelemetryMessage | null, rawA: HumanArtic;
      if (feed) {
        const fr = feed.frame();
        if (fr.epoch !== epoch) {
          epoch = fr.epoch;
          smoothA = null;
          active.resetMotion();
          biomech?.reset();
        }
        tele = fr.tele;
        rawA = tele ? VoiceModel.articFromArray(tele.t.artic) : fr.artic;
      } else {
        tele = engine.latest && sameBody(engine.latest.body, st.body) ? engine.latest : null;
        // While dragging a handle before audio starts, follow st.artic directly so drags feel instant
        rawA = dragHandle && !st.started ? st.artic : tele ? VoiceModel.articFromArray(tele.t.artic) : st.artic;
      }
      if (!smoothA) {
        smoothA = { ...rawA };
      } else {
        // Silky soft-tissue inertia: ultra-tight 18 ms while dragging, 42 ms organic glide during speech
        const tau = dragHandle ? 0.018 : 0.042;
        const alpha = 1 - Math.exp(-Math.max(0.001, dt) / tau);
        for (const key of ARTIC_KEYS) {
          smoothA[key] += (rawA[key] - smoothA[key]) * alpha;
        }
      }
      const speechSt = useSpeech.getState();
      const nasalOn = (speechSt.tuning.nasalOpen ?? 1) >= 0.5;
      const a = nasalOn ? smoothA : { ...smoothA, velum: 0 };
      // recording a clip: the head without the measurements
      const clean = !feed && recording.on;
      const view = feed ? feed.view : clean ? { ...st.view, calipers: false, grid: false } : (viewRef.current ?? st.view);
      const partsMap = !feed && !clean && Boolean(st.view.partsMap);
      const activePartId = hoverPart ?? pinnedPart;
      if (vecRenderer) {
        vecRenderer.face.content = pet.content;
        vecRenderer.face.update(tele, elapsed);
      }
      const m = feed ? feed.model : model.current;
      if (m && w > 0 && h > 0) {
        if (posed !== m) {
          const p = active.poses(m);
          if (!posed) {
            // open on the 2D view's side view, then turn to show the face / tongue sculpture
            camera.position.copy(p.side);
            controls.target.copy(p.target);
            moveTo(p.home, p.target, realistic ? 1.1 : 1.6);
          } else {
            // another body: keep the view, centred on the new head
            off.copy(p.target).sub(posedTarget);
            camera.position.add(off);
            controls.target.add(off);
          }
          posedTarget.copy(p.target);
          posed = m;
        } else if (refit) {
          const p = active.poses(m);
          moveTo(p.home, p.target, 0.4);
        }
        refit = false;
        stepTween(dt);
        controls.update(dt);
        const f = m.frame(a);
        const readouts = readoutsRef.current && !clean;
        if (readouts && (++fTick % 4 === 0 || formants.length === 0)) formants = m.transfer(a).formants;
        const bio = realRenderer && biomech ? biomech.update(a, f, tele, dt) : null;
        const activePresetId = !feed && st.mode === "speak" ? speechSt.voicePresetId : null;
        if (realRenderer) {
          realRenderer.update(m, f, a, tele, { ...view, nasalOpen: nasalOn, partsMap, hoveredPartId: activePartId, voicePresetId: activePresetId }, dt, bio);
        } else {
          vecRenderer!.update(m, f, a, tele, { ...view, partsMap, hoveredPartId: activePartId, voicePresetId: activePresetId }, dt);
        }
        gl.render(active.scene, camera);
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.globalCompositeOperation = "source-over";
        ctx.fillStyle = "#000";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(glCanvas, 0, 0, canvas.width, canvas.height);
        cssScale(ctx, w, h);
        if (vecRenderer?.caliper && !partsMap) {
          const [cx, cy] = vecRenderer.project(vecRenderer.caliper.x, vecRenderer.caliper.y, vecRenderer.caliper.z);
          label(ctx, vecRenderer.caliper.area <= 0.0005 ? "CLOSED" : `${vecRenderer.caliper.area.toFixed(2)} CM²`, cx + 10, cy - 6, { size: 11, color: V.white, ls: 0.12 });
        }
        const uiLang = getUiLang();
        const hudVisible = Boolean(realRenderer && bio && readouts && view.calipers);
        if (hudVisible && realRenderer && bio) {
          const calls = !partsMap ? realRenderer.callouts(a, f, tele, bio.tipSpeed, nasalOn) : [];
          const slots = slotsRef.current(m, a, f, formants, tele);
          const soundVal = slots[0]?.label === "Sound" && slots[0].value !== "-" ? slots[0].value : null;
          drawRealisticHud(ctx, w, h, bio, tele, calls, {
            sound: soundVal,
            formants: formantsRef.current ? formants : [],
            f0: tele ? tele.t.f0 : null,
            voicing: tele ? tele.t.voicing : 0,
            pLung: tele ? tele.t.pLung : 0,
            jaw: a.jaw,
            velumOpen: nasalOn && f.velumPort > 0.02,
          }, uiLang);
        }
        // 3D anatomical parts leader-line annotations + interactive detail card
        if (partsMap) {
          const anchors = active.partsAnchors();
          projParts = drawPartsOverlay(ctx, w, h, anchors, (x, y, z) => active.project(x, y, z), {
            visible: true,
            lang: uiLang,
            isFemaleOrChild: m.bodyParams.openPhase >= 0.02,
            hudVisible,
            hoveredId: hoverPart,
            pinnedId: pinnedPart,
          });
        } else {
          projParts = [];
        }
        // Project & draw interactive 3D articulator control handles (hidden during duet replay, clip recording, or when toggled off)
        const showHandles = !feed && !clean && (st.view.handles !== false);
        if (showHandles) {
          const hs = faceHandles(m, f, a);
          const colMap: Record<HandleId, string> = realistic
            ? { tongue: "#ff7a90", jaw: "#f26464", lips: "#ff9ab2", velum: "#f5efe9", tip: "#c084fc", larynx: "#a78bfa" }
            : { tongue: V.green, jaw: V.red, lips: V.pink, velum: V.white, tip: V.blueMid, larynx: V.blueMid };
          const sizeMap: Record<HandleId, number> = { tongue: 8, jaw: 7, lips: 7, velum: 6, tip: 5, larynx: 5 };
          projHandles = [];
          for (const hdl of hs) {
            const [hx, hy] = active.project(hdl.pos.x, hdl.pos.y, 0);
            projHandles.push({ id: hdl.id, label: hdl.label, x: hx, y: hy, bx: hdl.pos.x, by: hdl.pos.y });
            if (hx < 8 || hx > w - 8 || hy < 8 || hy > h - 8) continue;
            const isAct = hdl.id === dragHandle?.id || hdl.id === hoverHandle;
            handle(ctx, hx, hy, colMap[hdl.id], sizeMap[hdl.id] + (isAct ? 2 : 0), isAct ? 1 : 0.85);
            if (isAct) {
              ring(ctx, hx, hy, 24, colMap[hdl.id], 1, { alpha: 0.78 });
              const lx = hx + 28 > w - 90 ? hx - 28 : hx + 28;
              const align = hx + 28 > w - 90 ? "right" : "left";
              label(ctx, hdl.label.toUpperCase(), lx, Math.max(16, hy - 14), { size: 12, color: colMap[hdl.id], ls: 0.14, align });
            }
          }
        } else {
          projHandles = [];
        }
        // Classic WarGames readouts only in Vector style (Realistic uses its own clean bottom telemetry strip)
        if (readouts && !realistic) {
          const info = infoRef.current(m, f, tele).map((s) => s.toUpperCase());
          const slots = slotsRef.current(m, a, f, formants, tele);
          drawReadouts(ctx, { w, h, compact: active.compact, slotX: w - Math.min(340, w * 0.42), slotY: h - Math.min(236, h * 0.3) }, formantsRef.current ? formants : [], info, slots);
        }
        overlayRef.current?.(ctx, active.faceView(m, f, a), m, f, a, { w, h, dt });
        if (vecRenderer) {
          // the hearts start beside the crown on the side the face looks to, and drift that way
          crown = vecRenderer.crown(m);
          pet.update(elapsed, [crown.x + vecRenderer.facing * 7 * crown.cmPx, crown.y + 0.5 * crown.cmPx], crown.cmPx);
          pet.draw(ctx, vecRenderer.facing, crown.cmPx);
        }
        glow?.apply(canvas, ctx, dpr);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener("pointerdown", onHandleDown, { capture: true });
      window.removeEventListener("pointermove", onHandleMove);
      window.removeEventListener("pointerup", onHandleUp);
      window.removeEventListener("pointercancel", onHandleUp);
      canvas.removeEventListener("dblclick", onDblClick);
      canvas.removeEventListener("pointermove", onHover);
      canvas.removeEventListener("pointerleave", offHead);
      canvas.style.cursor = "";
      controls.dispose();
      active.dispose();
      gl.dispose();
      // browsers allow few live WebGL contexts: give this one back now, not at garbage collection
      gl.forceContextLoss();
    };
  }, [model, realistic]);

  if (failed)
    return (
      <div className="anatomy three">
        <p className="no-webgl">3D needs WebGL, which this browser has turned off. Untick 3D for the flat view.</p>
      </div>
    );
  return (
    <div ref={wrapRef} className="anatomy three">
      <canvas ref={canvasRef} aria-label="Vocal tract in 3D. Drag to turn the head, scroll or pinch to zoom, double-click to go back to the starting view." role="img" />
    </div>
  );
}
