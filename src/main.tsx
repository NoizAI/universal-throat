/**
 * Entry: load the engine (wasm) first — UI modules call into it as they load — while driving the
 * first-paint boot progress bar in index.html, then import and mount the app.
 */
import "./ui/styles.css";
import { initChimera, type BootProgress } from "./wasm/chimera.ts";

const root = document.getElementById("root")!;

function setBoot(pct: number, stage: string): void {
  const fill = document.getElementById("boot-fill");
  const label = document.getElementById("boot-pct");
  const text = document.getElementById("boot-stage");
  const clamped = Math.max(4, Math.min(100, Math.round(pct)));
  if (fill) fill.style.width = `${clamped}%`;
  if (label) label.textContent = `${clamped}%`;
  if (text) text.textContent = stage;
}

function fmtBytes(n: number): string {
  return n >= 1_000_000 ? `${(n / 1_000_000).toFixed(2)} MB` : `${Math.round(n / 1024)} KB`;
}

function onWasmProgress(p: BootProgress): void {
  if (p.phase === "download") {
    const detail = p.loaded
      ? p.total
        ? `Downloading voice engine (${fmtBytes(p.loaded)} / ${fmtBytes(p.total)})…`
        : `Downloading voice engine (${fmtBytes(p.loaded)})…`
      : "Downloading voice engine…";
    setBoot(6 + p.fraction * 74, detail);
  } else if (p.phase === "compile") {
    setBoot(6 + p.fraction * 74, "Compiling WebAssembly airway engine…");
  } else {
    setBoot(82, "Loading Speak interface…");
  }
}

async function boot(): Promise<void> {
  try {
    setBoot(6, "Downloading voice engine…");
    await initChimera(undefined, onWasmProgress);
    setBoot(86, "Initializing vocal tract & Speak UI…");
    const { mount } = await import("./ui/mount.tsx");
    setBoot(96, "Mounting interface…");
    await mount(root);
  } catch (err) {
    root.replaceChildren();
    const box = document.createElement("div");
    box.className = "boot-error";
    const msg = document.createElement("p");
    msg.textContent = `The voice engine could not load: ${err instanceof Error ? err.message : String(err)}`;
    const retry = document.createElement("button");
    retry.className = "primary";
    retry.textContent = "Try again";
    retry.onclick = () => void boot();
    box.append(msg, retry);
    root.append(box);
  }
}

void boot();
