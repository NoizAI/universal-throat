import { lazy, Suspense, useEffect, useState } from "react";
import { useStore } from "./store.ts";
import { engine } from "../audio/AudioEngine.ts";
import { inPlugin } from "../audio/pluginBridge.ts";
import { SpeakStudio } from "./SpeakStudio.tsx";
import { AnatomyView } from "./components/AnatomyView.tsx";
import { Segmented, Toggle } from "./components/Controls.tsx";
import { Screen } from "./components/Screen.tsx";
import { SpeakRight, speechInfo, speechSlots, speechWords } from "./components/SpeakPanel.tsx";
import type { Mode } from "./store.ts";
import type { BodyName } from "../worklet/protocol.ts";
import { BodyPad } from "./components/BodyPad.tsx";
import { ResizeGrip } from "./components/ResizeGrip.tsx";
import { presetOf, PRESETS } from "./body.ts";
import { setUiLang, uiText, useUiLang, type UiLang } from "./i18n.ts";

// Secondary modes and 3D renderer load lazily so Speak boots fast
const AnatomyView3D = lazy(() => import("./components/AnatomyView3D.tsx").then((m) => ({ default: m.AnatomyView3D })));
const DuetPage = lazy(() => import("./components/DuetPage.tsx").then((m) => ({ default: m.DuetPage })));
const PlayRight = lazy(() => import("./components/PlayPanel.tsx").then((m) => ({ default: m.PlayRight })));
const SingRight = lazy(() => import("./components/SingPanel.tsx").then((m) => ({ default: m.SingRight })));
const BestiaryRight = lazy(() => import("./components/BestiaryPanel.tsx").then((m) => ({ default: m.BestiaryRight })));
const CreatureView = lazy(() => import("./components/CreatureView.tsx").then((m) => ({ default: m.CreatureView })));
const BeatboxRight = lazy(() => import("./components/BeatboxPanel.tsx").then((m) => ({ default: m.BeatboxRight })));
const BeatOverlay = lazy(() => import("./components/BeatboxPanel.tsx").then((m) => ({ default: m.BeatOverlay })));

// Lazily resolve face overlay callbacks for Sing and Beatbox once their chunks load
let singFace: { info: typeof speechInfo; words: typeof speechWords } | null = null;
let beatFace: { info: typeof speechInfo; slots: typeof speechSlots } | null = null;

/** the show to play, from `?show=<id>` (a plain folder name under public/shows) */
function showId(): string | null {
  const id = new URLSearchParams(window.location.search).get("show");
  return id && /^[\w-]+$/.test(id) ? id : null;
}

function TopBar() {
  const started = useStore((s) => s.started);
  const volume = useStore((s) => s.volume);
  const setVolume = useStore((s) => s.setVolume);
  const mode = useStore((s) => s.mode);
  const setMode = useStore((s) => s.setMode);
  const light = useStore((s) => s.lightAudio);
  const uiLang = useUiLang();
  const t = uiText(uiLang);
  const [load, setLoad] = useState(0);
  const [stopped, setStopped] = useState<string | null>(null);
  useEffect(() => {
    const id = setInterval(() => {
      setLoad(engine.load);
      if (inPlugin) setStopped(engine.error);
    }, 500);
    return () => clearInterval(id);
  }, []);
  return (
    <header className="topbar">
      <div className="brand">
        <span className="wordmark">Universal Throat</span>
        <span className="tagline">{t.tagline}</span>
      </div>
      <Segmented<Mode>
        label="Mode"
        value={mode}
        onChange={setMode}
        options={
          inPlugin
            ? [
                { value: "sing", label: t.modes.sing },
                { value: "play", label: t.modes.play },
                { value: "speak", label: t.modes.speak },
                { value: "beatbox", label: t.modes.beatbox },
              ]
            : [
                { value: "speak", label: t.modes.speak },
                { value: "play", label: t.modes.play },
                { value: "sing", label: t.modes.sing },
                { value: "beatbox", label: t.modes.beatbox },
                { value: "bestiary", label: t.modes.bestiary },
              ]
        }
      />
      <div className="topbar-right">
        <label className="volume">
          <span>{t.volumeFull}</span>
          <input type="range" min={0} max={1} step={0.01} value={volume} onChange={(e) => setVolume(Number(e.target.value))} style={{ "--pos": `${volume * 100}%` } as React.CSSProperties} />
        </label>
        <Segmented<UiLang>
          label="Language"
          value={uiLang}
          onChange={setUiLang}
          options={[
            { value: "zh", label: "中" },
            { value: "en", label: "EN" },
            { value: "ja", label: "日" },
          ]}
        />
        {stopped ? (
          <span className="load error">{stopped}</span>
        ) : started ? (
          <span className="load" title={"Share of the audio thread's time budget used by the simulation" + (light ? ". This device couldn't keep up at 48 kHz, so the voice runs at 32 kHz: lighter, a little duller. Reload to try 48 kHz again." : "")}>
            {t.engineLoad} {Math.round(load * 100)} %{light && " · 32 kHz"}
          </span>
        ) : null}
        {!inPlugin && (
          <a className="plugin-link" href={`${import.meta.env.BASE_URL}plugin/`} title="Universal Throat as a CLAP, VST3 and AU plugin for your DAW">
            {t.pluginLink}
          </a>
        )}
        {!inPlugin && (
          <a className="repo-link" href="https://github.com/NoizAI/universal-throat" target="_blank" rel="noreferrer" aria-label="Source code on GitHub" title="Source code on GitHub">
            <svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true">
              <path
                fill="currentColor"
                d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"
              />
            </svg>
          </a>
        )}
      </div>
    </header>
  );
}

function ViewToggles() {
  const view = useStore((s) => s.view);
  const setView = useStore((s) => s.setView);
  const bestiary = useStore((s) => s.mode === "bestiary");
  const realistic = view.style === "realistic";
  const t = uiText(useUiLang()).viewToggles;
  return (
    <div className="view-toggles">
      {!bestiary && (
        <Toggle
          label={t.realistic}
          checked={realistic}
          onChange={(v) => setView(v ? { style: "realistic", threeD: true } : { style: "vector" })}
        />
      )}
      {!bestiary && realistic && view.threeD && (
        <Toggle label={t.throat} checked={view.throat} onChange={(v) => setView({ throat: v })} />
      )}
      {!bestiary && view.threeD && (
        <Toggle
          label={t.parts}
          checked={view.partsMap}
          onChange={(v) => setView({ partsMap: v })}
        />
      )}
      {!bestiary && <Toggle label="3D" checked={view.threeD} onChange={(v) => setView({ threeD: v })} />}
      <Toggle label={t.pressure} checked={view.pressure} onChange={(v) => setView({ pressure: v })} />
      {!bestiary && <Toggle label={t.airflow} checked={view.particles} onChange={(v) => setView({ particles: v })} />}
      <Toggle label={bestiary ? t.labels : t.measurements} checked={view.calipers} onChange={(v) => setView({ calipers: v })} />
      {!bestiary && <Toggle label={t.grid} checked={view.grid} onChange={(v) => setView({ grid: v })} />}
    </div>
  );
}

/** The body, in the head's header: three presets and the triangle between them. */
function BodyControl() {
  const body = useStore((s) => s.body);
  const setBody = useStore((s) => s.setBody);
  const tb = uiText(useUiLang()).body;
  return (
    <div className="body-control">
      <Segmented<BodyName>
        label="Body"
        value={presetOf(body)}
        onChange={(b) => setBody(PRESETS[b])}
        options={[
          { value: "male", label: tb.male },
          { value: "female", label: tb.female },
          { value: "child", label: tb.child },
        ]}
      />
      <BodyPad />
    </div>
  );
}

/** The tall left screen: the face (or the creature) with its overlays. No title: it shows itself. */
function LeftScreen() {
  const mode = useStore((s) => s.mode);
  const threeD = useStore((s) => s.view.threeD);
  const [, bump] = useState(0);
  useEffect(() => {
    if (mode === "sing" && !singFace) {
      void import("./components/SingPanel.tsx").then((m) => {
        singFace = { info: m.singInfo, words: m.singWords };
        bump((n) => n + 1);
      });
    } else if (mode === "beatbox" && !beatFace) {
      void import("./components/BeatboxPanel.tsx").then((m) => {
        beatFace = { info: m.beatInfo, slots: m.beatSlots };
        bump((n) => n + 1);
      });
    }
  }, [mode]);
  const bestiary = mode === "bestiary";
  const Face = threeD ? AnatomyView3D : AnatomyView;
  return (
    <Screen className="left" focus lead={bestiary ? undefined : <BodyControl />} label={bestiary ? "Live creature airway" : "Live vocal tract"} tools={<ViewToggles />}>
      <Suspense fallback={null}>
        {bestiary ? (
          <CreatureView />
        ) : mode === "speak" ? (
          <Face slots={speechSlots} info={speechInfo} overlay={speechWords} />
        ) : mode === "sing" ? (
          <Face info={singFace?.info} overlay={singFace?.words} />
        ) : mode === "beatbox" ? (
          <Face slots={beatFace?.slots} info={beatFace?.info} showFormants={false} />
        ) : (
          <Face />
        )}
      </Suspense>
      {mode === "beatbox" && (
        <Suspense fallback={null}>
          <BeatOverlay />
        </Suspense>
      )}
    </Screen>
  );
}

/** optional initial mode from `?mode=speak|beatbox|bestiary` deep-links */
function urlMode(): Mode | null {
  const m = new URLSearchParams(window.location.search).get("mode");
  if (m === "speak" || m === "beatbox" || m === "bestiary" || m === "play" || m === "sing") return m;
  return null;
}

export function App() {
  const mode = useStore((s) => s.mode);
  const setMode = useStore((s) => s.setMode);
  useEffect(() => {
    const initial = urlMode();
    if (initial && !inPlugin) setMode(initial);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const show = showId();
  if (show)
    return (
      <Suspense fallback={null}>
        <DuetPage id={show} />
      </Suspense>
    );
  // Standalone web app keeps the dedicated SpeakStudio UI (with in-place 3D creature & FDTD beatbox)
  // for Speak, Bestiary & Beatbox; DAW plugin and other modes use Wall.
  if (!inPlugin && (mode === "speak" || mode === "bestiary" || mode === "beatbox")) return <SpeakStudio />;
  return <Wall />;
}

function Wall() {
  const mode = useStore((s) => s.mode);
  const style = useStore((s) => s.view.style);
  return (
    <div className={`app text-colors mode-${mode} style-${style}${inPlugin ? " in-plugin" : ""}`}>
      <TopBar />
      <main className={`wall wall-${mode}`}>
        <LeftScreen />
        <Suspense fallback={<div className={`right right-${mode} mode-loading`} />}>
          {mode === "speak" ? <SpeakRight /> : mode === "play" ? <PlayRight /> : mode === "sing" ? <SingRight /> : mode === "beatbox" ? <BeatboxRight /> : <BestiaryRight />}
        </Suspense>
      </main>
      {inPlugin && <ResizeGrip />}
    </div>
  );
}
