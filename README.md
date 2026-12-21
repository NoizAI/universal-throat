<div align="center">

# Universal Throat

### *Where other models have tokens, it has a tongue.*

A first-principles physical vocal tract in **Rust, WASM SIMD128 & WebGPU** — speaks English, Mandarin, Japanese & IPA, sings any melody, beatboxes, clones voices into **700 bytes**, and morphs across ages, emotions, and species.  
**Zero audio samples. 100% offline in your browser.**

<br />

[![Try Live 3D Studio](https://img.shields.io/badge/Try%20Live%203D%20Studio-No%20Install-10b981?style=for-the-badge&logo=googlechrome&logoColor=white)](https://noizai.github.io/universal-throat/)
&nbsp;
[![Christmas Film](https://img.shields.io/badge/Christmas%20Film-Silent%20Night-dc2626?style=for-the-badge&logo=youtube&logoColor=white)](#christmas-film)
&nbsp;
[![Quick Start](https://img.shields.io/badge/Quick%20Start-CLI%20%26%20Web-1f2937?style=for-the-badge&logo=rust&logoColor=white)](#quick-start)
&nbsp;
[![REST API](https://img.shields.io/badge/REST%20API-OpenAI--Compatible-3b82f6?style=for-the-badge&logo=fastapi&logoColor=white)](#rest-api)

<br />

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![UTMOST qMOS](https://img.shields.io/badge/UTMOST%20qMOS-4.202-10b981.svg)](#benchmarks)
[![EN WER](https://img.shields.io/badge/EN%20WER-1.50%25-10b981.svg)](#benchmarks)
[![Audio Thread](https://img.shields.io/badge/Audio%20Thread-0%20Alloc%20%7C%2016--96%20kHz-3b82f6.svg)](#benchmarks)

</div>

---

<a id="christmas-film"></a>
## 🎄 Christmas Film: *Silent Night*

*One throat. An entire choir.* Every sound in our Christmas film — songbird, Weddell seal, alligator, elephant, a 700-byte cloned voice, ages 6 to 85, four emotions, and a **16-part pure-FDTD a cappella choir singing *Silent Night*** — comes from simulated air and geometry. Zero recorded vocals.

<!--
  Drop in your video by replacing the blockquote below:
  1. GitHub native video (recommended, <10 MB Free / <100 MB Paid):
     Drag MP4 into an Issue or README web editor and paste the returned
     https://github.com/user-attachments/assets/<id> URL on its own line.
  2. External link (YouTube / X / Bilibili):
     Copy promo/draft-v9/launch-christmas-speak-v3/Christmas-Cover.jpg to
     docs/christmas-cover.jpg and use [![Watch Film](docs/christmas-cover.jpg)](URL).
-->

<div align="center">

> ### 🎬 Christmas Demo Video — Coming Soon
> ***Silent Night · Christmas Edition*** (`1:33` · `1080×1080` · `48 kHz Stereo`) · **[Try the Live 3D Studio →](https://noizai.github.io/universal-throat/)**

</div>

`0:00` Species & Syrinx · `0:14` 3D Tongue & 48 kHz Speech · `0:24` 700 B Clone (EN/ZH/JA) · `0:34` Age 6→85 & Emotions · `0:54` 16-Part *"Silent Night"* Choir

<sub>Anatomical visuals: BodyParts3D / Anatomography, © DBCLS ([CC BY-SA 2.1 Japan](https://creativecommons.org/licenses/by-sa/2.1/jp/deed.en)) · [ATTRIBUTION.md](public/models/ATTRIBUTION.md)</sub>

---

## Why Simulate the Organ?

Modern TTS treats voice as a statistical distribution over waveforms or discrete tokens, requiring massive servers and breaking on out-of-distribution phonemes, pitch glides, or non-human tracts. **Universal Throat** simulates the **organ itself** — lungs, dynamic glottis or dual-voice avian syrinx, soft-tissue walls, side cavities, tongue, jaw, and lips — solved deterministically in real time by a zero-allocation **96–192 kHz branched staggered-grid FDTD airway**.

| Modality | What It Does |
| :--- | :--- |
| **Speech** | EN, ZH, JA, TR, FI & IPA · 5 emotions (`0–150%`) · 48 kHz WebGPU/WASM offline |
| **Voice Cloning** | 2–15 s audio → **87-param `.voice.json` (~700 B)** physical anatomy (+ optional 24 kHz `CHCV8`) |
| **Singing** | Lyrics + MIDI across EN, TR, FI, KO, JA, RU · 100% pure-FDTD (cavity bypassed) |
| **Beatbox** | Kick, snare, hi-hat, lip bass & inward snare from pure closures and lip reeds |
| **3D Studio & DAW** | Dark `中文 / EN / 日本語` 3D CT Studio, Vocal Age slider, Web MIDI, CLAP / VST3 / AU plugin |
| **Cross-Species** | Continuous `BodyMix` + dual-voice songbird syrinx, Weddell seal, alligator & elephant |

---

<a id="quick-start"></a>
## Quick Start

**Browser (Zero Install):** Launch the interactive 3D studio at **[noizai.github.io/universal-throat](https://noizai.github.io/universal-throat/)**

**Local 3D Studio** (requires Rust `wasm32-unknown-unknown` + [Bun](https://bun.sh)):

```bash
bun install && bun run dev   # http://127.0.0.1:5317
bun run test                 # 68 Rust suites + 142 WASM/UI tests
```

**Native Rust CLI:**

```bash
cargo run --release -p chimera-cli -- render text "Every sound comes from air and geometry." --conformer --out speech.wav
cargo run --release -p chimera-cli -- render text "No samples. Just physics." --conformer --profile speaker.voice.json --out cloned.wav
cargo run --release -p chimera-cli -- render text "Pure physics." --out speech_raw.wav
```

<a id="rest-api"></a>
**OpenAI-Compatible REST API** (Swagger UI at `/docs`):

```bash
cargo build --release -p chimera-cli
python3 tools/api-server/server.py --host 0.0.0.0 --port 8780
```

```bash
curl -X POST http://127.0.0.1:8780/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Every sound comes from air and geometry.","voice":"fa","emotion":"happy","emotion_intensity":1.0}' \
  --output speech.wav
```

<details>
<summary><strong>All API Endpoints, Voice Cloning &amp; Optional GPU Services</strong></summary>

<br />

The FastAPI server (`tools/api-server/server.py`) automatically spawns a persistent `chimera render daemon` with `public/data/prosody-en.chcf.gz` (`CHCV0008` + `EMOF0001-Gold`) and auto-discovers `public/data/cavity-cjk-lora.chcl.gz` (`CHCL0003` CJK LoRA).

| Endpoint | Description |
| :--- | :--- |
| `GET /health` | Engine, Conformer (`CHCF0010` / `CHCV0008`), and voice-clone backend status |
| `GET /v1/voices` | List base bodies (`male`/`female`/`child`), 5 sculpted presets, 6 English studio clones (`ml`/`mf`/`mh`/`fi`/`fa`/`fc`), 5 Mandarin presets (`zh_*`), 4 Japanese presets (`ja_*`), and custom clones |
| `POST /v1/audio/speech` | OpenAI-compatible TTS (`EN`/`ZH`/`JA`/`TR`/`FI`/`IPA`, 5 emotions with `emotion_intensity`, custom `.voice.json`, `wav`/`mp3`/`ogg`/`flac`) |
| `POST /v1/voices/clone` | Invert 2–15 s audio into an 87-dim `.voice.json` profile (+ optional native 24 kHz `CHCV8` adaptation) and register a reusable `voice_id` |
| `POST /v1/audio/sing` | Physical singing synthesis from lyrics + MIDI `[note, beats]` pairs |
| `POST /v1/audio/beatbox` | Articulatory beatbox synthesis from presets or custom beat notation |
| `POST /v1/audio/creature` | Cross-species synthesis (`songbird`, `seal`, `alligator`, `elephant`) |

```bash
# Pure-physical voice cloning (2–15 s reference audio -> 700 B anatomy profile + voice_id)
curl -X POST http://127.0.0.1:8780/v1/voices/clone \
  -F "file=@reference.wav" -F "mode=fast" -F "name=my_voice"

# Diagnose vocal-tract formants, bandwidths, nasal leakage, and pitch
cargo run --release -p chimera-cli -- diagnose

# Benchmark real-time CPU load
cargo run --release -p chimera --example bench
```

- **Voice Cloning Server (`tools/voice-clone/server.py`)**: powers the `+ Clone` drawer in Speak Studio (`/api/voice-clone` on `127.0.0.1:8767`) for inverting reference WAV/MP3/mic recordings into portable `.voice.json` profiles and optional 24 kHz `CHCV8` speaker packs.
- **Live GPU Prosody Servers (`tools/prosody-server/`)**: optional Mandarin (`zh_server.py` :8768), Japanese (`ja_server.py` :8769), and English G384 (`server.py` :8766) prosody servers; connected English, Mandarin, and Japanese reading run 100% offline in the browser by default using `public/data/prosody-en.chcf.gz` + `public/data/cavity-cjk-lora.chcl.gz`.

</details>

---

<a id="benchmarks"></a>
## Benchmarks

Measured end-to-end at 48 kHz on production Rust (`CHCF0010` + `ProsodyBrainV5` + `CHCV0008` + `EMOF0001-Gold` + `CHCL0003`) with **0.00 MOS/UTMOS loss in training** and zero eval leakage.

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **EN 80-Clip Official UTMOST `qMOS` / WER** | **4.202** *(Fem 4.313)* / **1.50%** | `whisper-small.en` (1.00% excl. `50/fifty`, `smokey/smoky`) |
| **ZH / JA `CHCL0003` Blind A/B vs Plan A** | **16–0–0 Sweep** · **1.30% ZH CER** | EN bit-identical SHA-256 with/without LoRA |
| **Voice Cloning (6 Studio Speakers, Unseen)** | **97.2% Top-1 ID** · `~700 B` | vs `30.6%` default · `0.8103` WavLM-SV · `100%` Sex Acc |
| **CSD 50-Song Singing (Pure FDTD)** | **0.557** *(0 missed notes)* | Real Singer: `0.00` (cavity bypassed) |
| **Real-Time Engine Contract** | **0 B alloc** · **~16.8–36%** 1-core | `16–96 kHz` stable · 159 Bun tests (267,376 assertions) |

<details>
<summary><strong>Full Benchmark Tables &amp; Engineering Guarantees</strong></summary>

<br />

### 1. English Spoken Quality, Expressive Emotions & CJK LoRA

| Suite | Metric | Previous (`CHCV0002`) | **Current (`CHCV0008` + `EMOF0001` + `CHCL0003`)** | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **80-Clip Official UTMOST (`sentences.tsv`)** | `qMOS` (ALL80 / Fem40 / Mal40 / Held) | `3.822` *(TSP-36)* | **4.202 / 4.313 / 4.092 / 4.250** | Exact-Rust 3-band E2E RFM soup + Mel de-fog |
| **16-Clip Official UTMOST** | `qMOS` (ALL16 / Fem8 / MNat / Pre6 / MinP) | — | **4.199 / 4.296 / 4.110 / 4.100 / 3.973** | Neural phrasing + Phase 5B articulation |
| **80-Clip EN Intelligibility** | `whisper-small.en` WER | `2.657%` *(Seed)* | **1.50%** *(F 1.33%, M 1.66%)* | 1.00% excl. `50/fifty` & `smokey/smoky` |
| **5-Emotion `EMOF0001-Gold`** | Mean / Neutral / Angry / Happy / Sad / Surprise `qMOS` | — | **3.985** (`4.265 / 3.993 / 3.949 / 3.858 / 3.859`) | 137.6 KB FP16 FiLM, 0–150% intensity, bit-exact Neutral |
| **Mandarin (`CHCL0003` CJK LoRA)** | Blind A/B vs Plan A (`Nat / Fid / Pron`) · CER · SHEET | Plan A `3.95 / 4.33 / 6.26` | **8–0–0 Sweep** (`4.45 / 5.15 / 6.45`) · **1.30% CER** · **4.0607** | +0.50 Nat / +0.82 Fid; EN bit-identical |
| **Japanese (`CHCL0003` CJK LoRA)** | Blind A/B vs Plan A (`Nat / Fid / Pron`) · SHEET | Plan A `4.64 / 4.77 / 6.92` | **8–0–0 Sweep** (`5.79 / 6.25 / 7.30`) · **4.1090** | +1.15 Nat / +1.48 Fid; 4 curated JA presets |
| **CSD 50-Song Singing (Pure FDTD)** | Composite Distance (↓) | `0.557` | **0.557** *(0 missed notes)* | Real Singer: `0.00` (cavity bypassed) |

> **Key Engineering Guarantees**:
> - **100% Offline Browser Default (WebGPU + WASM SIMD128)**: Speak synthesis runs in a dedicated 48 kHz Web Worker (`src/worker/`) backed by WebGPU compute shaders (`src/webgpu/`) with automatic SIMD128 WASM fallback—keeping the AudioWorklet strictly zero-allocation and glitch-free across 16–96 kHz device rates.
> - **English Bit-Exactness Under `CHCL0003`**: `cavity_lang == 0` never enters any CJK LoRA branch; SHA-256 outputs across Neutral, Happy, Angry, Sad, and Surprise are 100% bit-identical with or without `cavity-cjk-lora.chcl.gz`.
> - **Zero-Smear 48 kHz Studio Air**: All spoken cavity paths use a lossless 49-tap Kaiser 48↔24 kHz split/merge so calibrated 12–24 kHz FDTD sibilant/aspiration air passes through untouched.

### 2. Voice Cloning (87-Dim Physical Anatomy + Optional Native 24 kHz `CHCV8`)

Voices can be cloned purely as **87-parameter physical vocal-tract anatomy (~700 B `.voice.json`)** via Schroeder–Fant Chebyshev area geometry, wall impedance, side cavities, and glottal dynamics—plus an optional single-stage native 24 kHz `CHCV8` speaker-adaptation runtime (`tools/voice-clone/chcv8_clone_runtime.py`) that preserves zero regression on built-in voices.

| Evaluation Suite (Strictly Unseen Sentences) | Top-1 Speaker ID | `WavLM-SV` | `ECAPA2` | Sex Acc | UTMOS | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **6 Studio Speakers (TSP 48 kHz, Chassis v8 `bal`)** | **97.2%** *(vs 30.6% default)* | **0.8103** | **0.3230** | **100%** | **3.571** | ~700 B portable `.voice.json` |
| **12 Unseen Clean Speakers (`wild_fast` v9)** | **50.0% / 41.7%** *(vs 16.7%)* | **0.7670** | **0.2845** | **100%** | **3.530** | 100% synthetic encoder (0 real human training audio) |
| **5 Wild Distorted Conditions (Mic EQ / Reverb / Noise)** | **40.0%** *(vs 20.0%)* | **0.7238** | **0.1895** | **100%** | — | Cross-lingual EN → ZH cloning verified in WASM |

### 3. Engine Contract & Real-Time Footprint

| Property | Measured Value | Enforced By |
| :--- | :--- | :--- |
| **WASM Engine Binary** | **SIMD128 Release** (`chimera.wasm`, `RUSTFLAGS="-C target-feature=+simd128"`) | `bun run wasm` |
| **Offline Pure-Rust Assets** | `prosody-en.chcf.gz` (**76.3 MiB**, `CHCF0010` + `ProsodyBrainV5` + `CHCV0008` + `EMOF0001-Gold` + `CHCV0004`) + `cavity-cjk-lora.chcl.gz` (**7.15 MiB**, `CHCL0003`) + `g2p-en.chgp.gz` (**1.00 MB**) + 90 KB POS | Pure-Rust / WebGPU in Web Worker; 0-alloc AudioWorklet |
| **Real-Time FDTD CPU Load** *(1 core, 128-sample block)* | **~34–36%** (`os=2`, 96 kHz FDTD) / **~16.8%** (`os=1`) | `cargo run --release --example bench` |
| **Audio-Thread Heap Allocations** | **0 bytes** | `cargo test --test core_alloc` & `realtime` |
| **Sample-Rate Stability** | **16 kHz – 96 kHz** (zero NaN, even Bluetooth headsets) | `cargo test --test engine the_voice_holds` |
| **Determinism & Block Invariance** | **Bit-identical** across block sizes & native/WASM | Full Cargo workspace + 159 Bun tests (267,376 assertions) |

</details>

---

<a id="architecture"></a>
## Architecture

```mermaid
flowchart LR
    subgraph Frontends["Control & Articulatory Front-Ends (Off Audio Thread)"]
        Text["Text / IPA / Lyrics\nEN · ZH · JA · TR · FI · KO · RU"]
        Prosody["Pure-Rust CHCF0010 + ProsodyBrainV5 + CHCV0008 + EMOF0001-Gold\n+ CHCL0003 CJK LoRA + CHGP0001 G2P (1.00 MB) + 90 KB POS"]
        Clone["Voice Cloner\n10 s Audio → 87-dim .voice.json (~700 B) + optional 24 kHz CHCV8"]
        Live["3D CT Cutaway / MIDI / Beatbox"]
    end

    subgraph Engine["Universal Throat Core · Rust / WASM SIMD128 / WebGPU"]
        Plan["Gestural Score & Articulator Dynamics"]
        Anat["2D/3D Anatomical Geometry → Area Function"]
        Src["Sources\nPlan-A Velvet / Birkholz–Titze Dynamic Zipper Glottis\nGardner–Mindlin Syrinx · Flow-Induced Valves"]
        FDTD["Branched Staggered-Grid FDTD Airway\n96–192 kHz · Borda–Carnot · Kolmogorov Jet\nSoft Walls · 650 Hz Mucosa · Side Cavities"]
        Prop["Flanagan Lip Radiation + 3D Head Baffle + Trachea/Torso\nSpoken Mode: CHCV0008 (S1-V9 + RFM + Vocos-24k) + EMOF0001 + CHCL0003"]
    end

    subgraph Surfaces["Surfaces & Telemetry (~60 Hz)"]
        Web["Browser Speak Studio (中文 / EN / 日本語)\n48 kHz Web Worker + WebGPU · 3D CT Translucent Throat"]
        DAW["CLAP · VST3 · AU Plugin"]
        CLI["Native CLI, Batch Daemon & FastAPI Server"]
    end

    Text --> Prosody --> Plan
    Clone --> Anat
    Clone --> Src
    Live --> Plan
    Plan --> Anat --> FDTD
    Src --> FDTD --> Prop
    Prop --> Web
    Prop --> DAW
    Prop --> CLI
```

<details>
<summary><strong>Deep Dive: 13-Structure CGS Physics Stack &amp; Repository Map</strong></summary>

<br />

### The 13-Structure Physical Stack & Spoken Cavity Pipeline

Solved directly in CGS fluid mechanics ($\rho = 1.14\times 10^{-3}\,\text{g/cm}^3$, $c = 35\,000\,\text{cm/s}$, $\mu = 1.86\times 10^{-4}\,\text{P}$) with **no sample playback**, running 100% pure-FDTD for singing, beatbox, creatures, and live organ play:

1. **Plan-A Velvet & Dynamic Zipper Glottis**: Voicing-gated pitch-synchronous Birkholz–Titze longitudinal zipper closure (`dp_couple = 0.80`, `onset_couple = 0.75`, `oq_dyn = 1.42`, `zipper_wedge = 0.265 M / 0.26 F`, `fold_open_phase_bias = 0.035`), 48 ms AR(1) physiologically correlated cycle-to-cycle perturbation, 1.58× LF-like accelerating mucosal closure, concave opening (`open_skew = 1.50 M / 1.34 F`), Holmberg conversational modal OQ (`-0.10 M / -0.12 F`), CT-muscle vocal-fold thinning above 180 Hz, and gentle tail dephonation.
2. **Pitch-Synchronous Glottal Jet Aspiration**: Reynolds-squared ($Re^2 - Re_c^2$) aerodynamic dipole aspiration modulated by real-time glottal flow from the same solver step.
3. **Branched Staggered-Grid FDTD Airway**: Implicit quadratic Borda–Carnot nonlinear kinetic loss per branch, bit-exact FDTD caching, unconditionally stable across arbitrary constriction area ratios and **16–96 kHz** device sample rates.
4. **Ishizaka–Flanagan Soft-Tissue + Rigid-Palate Walls**: Anatomically zoned yielding mass–spring–damper walls (`3.20 / 2200` pharynx, `2.10 / 1300` oral), passive RLC B2/B3 wall admittance, and **passive RC viscothermal boundary-layer wall loss** (`>2.8 kHz`, zero DC leak).
5. **650 Hz Non-Radiated Pharyngeal Mucosal Resonator**: Second-order tissue absorber ($Q = 0.9$, $R = 18\,000\,\text{dyn}\cdot\text{s/cm}^3$) breaking past the inertial wall-admittance ceiling $1/(2\omega m)$ to eliminate synthetic 500–1000 Hz cavity boom.
6. **4th-Order Kolmogorov Turbulent Dissipation + Incisor Obstacle Source**: Smooth aerodynamic cascade + 11.4 kHz female alveolar `/s/` / 10.8 kHz lower-incisor sibilant cap for realistic `/s z ʃ ʒ/` and stop bursts.
7. **Anatomical Side Cavities & Phase 4–5B Articulation**: Open 3.8 kHz nasal tract, bilateral **piriform fossae** (0.80× female anatomical scaling), **epiglottic vallecula** (5.0–5.5 kHz antiresonance), **sphenoid sinus** (~1.0 kHz nasal resonance), shorter female vocal-fold duct, post-rhotic uncurled `/ɫ/` & grounded `/ɝ/` F3, contextual front-velar sealing, and VISC.
8. **3D Finite-Head Baffle & Far-Field Radiation**: Physical Flanagan radiation ($\mathrm{d}U_L/\mathrm{d}t = p_{\text{lip}}/L_r$) with Levine–Schwinger 3D finite-head baffle (`lipBaffle = 0.50 M / 0.95 F`), trachea/chest wall radiation, 13.5 kHz air absorption, and 12-image-source torso/booth early reflections.
9. **Spoken-Mode `CHCV0008` Acoustic Cavity, `EMOF0001-Gold` & `CHCL0003` CJK LoRA**: At 48 kHz spoken mode, raw FDTD feeds a lossless 49-tap Kaiser 48↔24 kHz split/merge (preserving calibrated 12–24 kHz studio air) around a whole-phrase non-causal `S1-V9` + zero-smear Rectified Flow Matching (`RFM`) + post-RFM Mel de-fogging & de-jagged smoothing + `Vocos-24k` pipeline, with embedded `CHCV0004` fallback at non-48 kHz rates. Offloaded to **WebGPU compute shaders** (`shader-f16`, tiled `stem2d`, BindGroup cache) with **WASM SIMD128** fallback inside a dedicated 48 kHz Speak Web Worker ring stream so the AudioWorklet remains zero-allocation. Compact `EMOF0001-Gold` FiLM adds 5-emotion expressivity (`0–150%` intensity, bit-identical Neutral), and optional `CHCL0003` (`public/data/cavity-cjk-lora.chcl.gz`, 7.15 MiB gz) adapts the frozen backbone for Mandarin and Japanese without changing English output by a single bit. `set_spoken_english(false)` bypasses the cavity completely (singing, beatbox, creatures remain 100% pure-FDTD).

### Repository Map

- `crates/chimera/` — Core zero-allocation Rust FDTD vocal-tract engine, sources, anatomy, phonetics, pure-Rust `CHCF0010`/`ProsodyBrainV5`/`CHGP0001`, `CHCV0008` RFM/Vocos-24k, `EMOF0001-Gold`, and `CHCL0003` CJK LoRA
- `crates/chimera-wasm/` — WebAssembly SIMD128 C-ABI bridge for the Speak Web Worker and AudioWorklet
- `crates/chimera-cli/` — Native offline renderer, batch render daemon, diagnostics, and vowel/consonant calibration
- `crates/chimera-plugin/` — Cross-platform CLAP, VST3, and AU DAW instrument plugin
- `src/` — Trilingual (`中文 / EN / 日本語`) React studio UI, 48 kHz Speak Web Worker (`src/worker/`), WebGPU `CHCV0008`/`EMOF0001`/`CHCL0003` compute shaders (`src/webgpu/`), AudioWorklet processor, 3D BodyParts3D CT translucent anatomy, full-body nerve x-ray rig, and song engine
- `public/` — Runtime dictionaries, bundled pure-Rust `.chcf.gz` / `.chcl.gz` / `.chgp.gz` / `.bin.gz` models, fonts, and BodyParts3D CT mesh
- `tools/api-server/` — FastAPI HTTP REST server (OpenAI-compatible `/v1/audio/speech`, `/v1/voices/clone`, `/v1/audio/sing`, `/v1/audio/beatbox`, `/v1/audio/creature`, Swagger `/docs`)
- `tools/voice-clone/` — Pure-physical 87-dim voice cloning pipeline, native 24 kHz `CHCV8` runtime, zero-shot synthetic encoder, and local HTTP server
- `tools/prosody-server/` — Optional local GPU neural prosody servers (`EN`, `ZH`, `JA`)
- `tests/` — Bun, WASM, WebGPU parser, Speak Worker ring, ABI, rig, prosody, and UI test suites

</details>

---

## License

Source code is licensed under the **[MIT License](LICENSE)**. Zero copyrighted audio is stored or distributed.  
Third-party assets: [CMUdict](public/data/CMUDICT-LICENSE.txt) · [Mandarin Pinyin](public/data/MANDARIN-PINYIN-LICENSE.txt) · [UD NLP](public/data/NLP-UD-LICENSE.txt) · [BodyParts3D CT](public/models/ATTRIBUTION.md) · `public/fonts/` · CC0 body rig mesh.
