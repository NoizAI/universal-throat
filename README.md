<div align="center">

# Universal Throat

**A single first-principles physical vocal tract that speaks any language, sings any melody, beatboxes, clones voices in 87 anatomical parameters, and morphs across human bodies and animal species.**

*Zero audio samples. Zero neural vocoders. Real-time FDTD acoustics in Rust & WebAssembly.*

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Engine: Rust + WASM](https://img.shields.io/badge/Engine-Rust%20%2B%20WASM%20(2.05%20MB)-000000.svg)](#architecture)
[![Seed-TTS-Eval EN](https://img.shields.io/badge/Seed--TTS--Eval%20EN-2.66%25%20WER-10b981.svg)](#benchmarks)
[![Studio UTMOS](https://img.shields.io/badge/Studio%2048kHz%20UTMOS-4.03%20M%20%2F%203.97%20F-10b981.svg)](#benchmarks)
[![Deepfake V2](https://img.shields.io/badge/Deepfake%20Detector-0%25%20AI%20(100%25%20Real)-10b981.svg)](#benchmarks)
[![Audio Thread](https://img.shields.io/badge/Audio%20Thread-0%20Alloc%20%7C%2016--96%20kHz-3b82f6.svg)](#3-engine-contract--real-time-footprint)

</div>

---

## Thesis

Every spoken language on Earth—and every human whisper, opera aria, beatbox snare, infant cry, and songbird trill—emerges from the same physical medium: **air driven through a yielding, branched acoustic cavity.**

Modern speech synthesis treats voice as a statistical distribution over waveforms. It requires thousands of hours of recorded audio, millions to billions of neural vocoder parameters, and breaks the moment you ask it for an out-of-distribution phoneme, an impossible pitch glide, or the vocal tract of an alligator.

**Universal Throat** takes the opposite stance. Instead of approximating sound, we simulate the **organ itself**: lungs, a dynamic glottis or dual-voice avian syrinx, soft-tissue pharyngeal and oral walls, piriform fossae, epiglottic vallecula, nasal and sphenoid sinuses, tongue, jaw, incisors, lips, and 3D torso-to-listener propagation—solved in real time by a deterministic, zero-allocation **branched staggered-grid FDTD transmission line** at 96–192 kHz internal rate.

One physical substrate. Every vocal modality.

---

## One Substrate, Every Modality

| Modality | Control Front-End | Physical Emergence |
| :--- | :--- | :--- |
| **Speech** | English (CMUdict + 90 KB 7.4 µs POS tagger + 1.00 MB `CHGP0001` Neural G2P + 3.56 MB `CHCF0002` Conformer prosody), Turkish, Finnish, arbitrary IPA | Coarticulation, VOT, stop bursts, nasal assimilation, VISC, phrase-final creak |
| **Singing** | Lyrics fitted to melody or live MIDI across EN, TR, FI, KO (Hangul), JA (kana), RU | Legato glides, epilaryngeal ring/twang, pitch-coupled vocal-fold thinning, vibrato |
| **Pure-Physical Voice Cloning** | **87-parameter anatomical `VoiceProfile` (~700 bytes JSON)** inverted from ~10 s of speech | Speaker identity encoded purely as vocal-tract geometry, wall impedance & glottal dynamics—zero stored audio |
| **Beatbox** | Articulatory drum gestures & step sequencer | Kick, snare, hi-hat, lip bass, and ingressive sounds generated solely by closures & lip reeds |
| **Live Organ Play** | Direct tongue/lip/jaw manipulation in 3D CT anatomy, vowel pad, Web MIDI | Continuous real-time fluid-structure acoustic feedback (~60 Hz telemetry) |
| **Cross-Species Bestiary** | Continuous `BodyMix` (male ↔ female ↔ child) + parametric species topologies | Songbird (two-voice Gardner–Mindlin syrinx), seal, alligator, elephant (trunk as nasal reed) |

---

## Architecture

```mermaid
flowchart LR
    subgraph Frontends["Control & Articulatory Front-Ends (Off Audio Thread)"]
        Text["Text / IPA / Lyrics\nEN · TR · FI · KO · JA · RU"]
        Prosody["Pure-Rust CHCF0002 Conformer (3.56 MB)\n+ CHGP0001 G2P (1.00 MB) + 90 KB POS"]
        Clone["Physical Voice Cloner\n10 s Audio → 87-dim .voice.json (~700 B)"]
        Live["3D CT Cutaway / MIDI / Beatbox"]
    end

    subgraph Engine["Universal Throat Core · Rust / WASM (Zero-Alloc Audio Thread)"]
        Plan["Gestural Score & Articulator Dynamics"]
        Anat["2D/3D Anatomical Geometry → Area Function"]
        Src["Sources\nBirkholz–Titze Dynamic Zipper Glottis\nGardner–Mindlin Syrinx · Flow-Induced Valves"]
        FDTD["Branched Staggered-Grid FDTD Airway\n96–192 kHz · Borda–Carnot · Kolmogorov Jet\nSoft Walls · 650 Hz Mucosa · Side Cavities"]
        Prop["Flanagan Lip Radiation + 3D Head Baffle\nTrachea Radiation · 3D Torso/Booth Propagation"]
    end

    subgraph Surfaces["Surfaces & Telemetry (~60 Hz)"]
        Web["Browser Speak Studio\n3D CT Translucent Throat & 13-Part Overlay"]
        DAW["CLAP · VST3 · AU Plugin"]
        CLI["Native CLI & Batch Daemon"]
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

### The 13-Structure Physical Stack (Spoken Mode)

Solved directly in CGS fluid mechanics ($\rho = 1.14\times 10^{-3}\,\text{g/cm}^3$, $c = 35\,000\,\text{cm/s}$, $\mu = 1.86\times 10^{-4}\,\text{P}$) with **no waveform concatenation, no sample playback, and no neural vocoder**:

1. **Dynamic Zipper Glottis**: Voicing-gated pitch-synchronous Birkholz–Titze longitudinal zipper closure, 1.58× LF-like accelerating mucosal closure, concave opening (`open_skew = 1.50`), Holmberg conversational modal OQ (`-0.10 M / -0.08 F`), CT-muscle vocal-fold thinning above 180 Hz, and low-OQ phrase-final creak.
2. **Pitch-Synchronous Glottal Jet Aspiration**: Reynolds-squared ($Re^2 - Re_c^2$) aerodynamic dipole aspiration modulated by real-time glottal flow rather than static additive noise.
3. **Branched Staggered-Grid FDTD Airway**: Implicit quadratic Borda–Carnot nonlinear kinetic loss per branch, unconditionally stable across arbitrary constriction area ratios and **16–96 kHz** device sample rates.
4. **Ishizaka–Flanagan Soft-Tissue + Rigid-Palate Walls**: Anatomically zoned yielding mass–spring–damper walls (`3.20 / 2200` pharynx, `2.10 / 1300` oral) plus **passive RC viscothermal boundary-layer wall loss** (`>2.8 kHz`, zero DC leak).
5. **650 Hz Non-Radiated Pharyngeal Mucosal Resonator**: Second-order tissue absorber ($Q = 0.9$, $R = 18\,000\,\text{dyn}\cdot\text{s/cm}^3$) breaking past the inertial wall-admittance ceiling $1/(2\omega m)$ to eliminate synthetic 500–1000 Hz cavity boom.
6. **4th-Order Kolmogorov Turbulent Dissipation + Incisor Obstacle Source**: Smooth aerodynamic cascade + 10.8 kHz lower-incisor sibilant cap for realistic `/s z ʃ ʒ/` and stop bursts.
7. **Anatomical Side Cavities**: Open 3.8 kHz nasal tract, bilateral **piriform fossae** (0.80× female anatomical scaling), **epiglottic vallecula** (5.0–5.5 kHz antiresonance), **sphenoid sinus** (~1.0 kHz nasal resonance), and shorter female vocal-fold duct.
8. **3D Finite-Head Baffle & Far-Field Radiation**: Physical Flanagan radiation ($\mathrm{d}U_L/\mathrm{d}t = p_{\text{lip}}/L_r$) with Levine–Schwinger 3D finite-head baffle (`0.62`), trachea/chest wall radiation, 13.5 kHz air absorption, and 12-image-source torso/booth early reflections.

---

## Benchmarks

All numbers below are measured on unseen held-out test sets with **100% pure-physical FDTD audio synthesis** (zero neural vocoders, zero waveform post-EQ).

### 1. Speech Intelligibility, Noise Robustness & Realism

| Benchmark | Metric | Day-1 Baseline | **Universal Throat (Current)** | Reference |
| :--- | :--- | :---: | :---: | :---: |
| **Seed-TTS-Eval EN** *(1,088 unseen utts, `whisper-large-v3`)* | Mean / Corpus WER | — | **2.657% / 2.575%** *(80.0% perfect)* | Pure-Rust `CHCF0002` + `CHGP0001` |
| **Studio 48 kHz TSP** *(18 Male unseen utts)* | UTMOS22 | 3.827 *(Wave 1)* | **4.033** *(Δ 0.066 from human)* | Studio Human: `4.099` |
| **Studio 48 kHz TSP** *(18 Female unseen utts)* | UTMOS22 | 3.691 *(v8)* | **3.966** *(peak utt `4.21`)* | Studio Human: `~4.23` |
| **Early Harvard / Nonsense Speech** | Whisper WER | 38.7% | **3.47% – 5.04%** *(Rep30 / D60 Clean)* | Human: `3.88%` |
| **+5 dB 8-Speaker Babble Stress Test** *(LibriTTS-R)* | Whisper WER | 75.83% | **31.21% – 34.10%** | Human: `24.75%` |
| **+5 dB Speech-Shaped Noise (SSN+5)** *(Rep30)* | WER / HuBERT ΔGOP | 39.60% / −0.65 | **14.16% / +0.295** *(beats human)* | Human: `11.56% / 0.00` |
| **CSD 50-Song Singing Benchmark** | Composite Distance (↓) | 1.433 *(held 1.590)* | **0.557** *(0 missed notes)* | Real Singer: `0.00` |
| **Deepfake Detection Paradox** | `MelodyMachine/Deepfake-V2` | — | **0% flagged as AI (100% Real)** | No neural vocoder artifacts |

### 2. Pure-Physical Voice Cloning (87 Anatomical Parameters, ~700 Bytes)

A voice is cloned by solving the inverse acoustic problem—fitting **8-mode Schroeder–Fant Chebyshev vocal-tract area geometry, wall impedance, side cavities, and glottal dynamics** to ~10 seconds of target audio. Static 40-order residual EQ post-filters were explicitly tested and yielded **+0.000** speaker similarity; every bit of identity comes from the physical tract.

| Evaluation Suite (Strictly Unseen Sentences) | Top-1 Speaker ID | `WavLM-SV` | `ECAPA2` | Sex Acc | UTMOS | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **6 Studio Speakers (TSP 48 kHz, Chassis v8 `bal`)** | **97.2%** *(vs 30.6% default)* | **0.8103** | **0.3230** | **100%** | **3.571** | ~700 B portable `.voice.json` |
| **12 Unseen Clean Speakers (`wild_fast` v9)** | **50.0% / 41.7%** *(vs 16.7%)* | **0.7670** | **0.2845** | **100%** | **3.530** | 100% synthetic encoder (0 real human training audio) |
| **5 Wild Distorted Conditions (Mic EQ / Reverb / Noise)** | **40.0%** *(vs 20.0%)* | **0.7238** | **0.1895** | **100%** | — | Cross-lingual EN → ZH cloning verified in WASM |

### 3. Engine Contract & Real-Time Footprint

| Property | Measured Value | Enforced By |
| :--- | :--- | :--- |
| **WASM Engine Binary** | **2.05 MB** (`chimera.wasm`) | `bun run wasm` |
| **Offline Pure-Rust Frontends (Optional)** | **3.56 MB** (`CHCF0002`) + **1.00 MB** (`CHGP0001`) + **90 KB** POS (`7.4 µs/sent`) | Pure-Rust int8, off audio thread |
| **Real-Time CPU Load** *(1 core, 128-sample block)* | **41.2%** (`os=2`, 96 kHz FDTD) / **18.2%** (`os=1`) | `cargo run --release --example bench` |
| **Audio-Thread Heap Allocations** | **0 bytes** | `cargo test --test core_alloc` |
| **Sample-Rate Stability** | **16 kHz – 96 kHz** (zero NaN, even Bluetooth headsets) | `cargo test --test engine the_voice_holds` |
| **Determinism & Block Invariance** | **Bit-identical** across block sizes & native/WASM | 68 Cargo suites (541 tests) + 142 Bun tests (219,271 assertions) |

---

## Quick Start

Requires Rust (`wasm32-unknown-unknown`) and [Bun](https://bun.sh).

### Run the Interactive 3D Web Studio

```bash
bun install
bun run dev        # builds WASM engine, launches 3D CT Vocal Physics Studio on http://127.0.0.1:5317
```

### Run the Full Verification Suite

```bash
bun run test       # rebuilds WASM, runs 68 Rust suites + 142 WASM/UI tests
bun run typecheck
```

### Render Offline from the Native CLI

```bash
# Render pure-physical English speech
cargo run --release -p chimera-cli -- render text "Every sound comes from air and geometry." --out speech.wav

# Render with a 700-byte cloned physical anatomy profile
cargo run --release -p chimera-cli -- render text "No samples. Just physics." --profile speaker.voice.json --out cloned.wav

# Diagnose vocal-tract formants, bandwidths, nasal leakage, and pitch
cargo run --release -p chimera-cli -- diagnose

# Benchmark real-time CPU load
cargo run --release -p chimera --example bench
```

### HTTP REST API Server (OpenAI-Compatible TTS, Voice Cloning, Singing, Beatbox & Bestiary)

Build the native release binary once and launch the FastAPI server (`tools/api-server/server.py`, interactive Swagger UI at `/docs`):

```bash
cargo build --release -p chimera-cli
python3 tools/api-server/server.py --host 0.0.0.0 --port 8780
```

| Endpoint | Description |
| :--- | :--- |
| `GET /health` | Engine, Conformer (`CHCF0002`), and voice-clone backend status |
| `GET /v1/voices` | List base bodies (`male`/`female`/`child`), 5 sculpted presets, 6 studio clones (`ml`/`mf`/`mh`/`fi`/`fa`/`fc`), and custom clones |
| `POST /v1/audio/speech` | OpenAI-compatible TTS (`EN`/`ZH`/`JA`/`TR`/`FI`/`IPA`, custom `.voice.json`, `wav`/`mp3`/`ogg`/`flac`) |
| `POST /v1/voices/clone` | Invert 2–15 s audio into an 87-dim `.voice.json` profile and register a reusable `voice_id` |
| `POST /v1/audio/sing` | Physical singing synthesis from lyrics + MIDI `[note, beats]` pairs |
| `POST /v1/audio/beatbox` | Articulatory beatbox synthesis from presets or custom beat notation |
| `POST /v1/audio/creature` | Cross-species synthesis (`songbird`, `seal`, `alligator`, `elephant`) |

```bash
# Text-to-speech (OpenAI-compatible format)
curl -X POST http://127.0.0.1:8780/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Every sound comes from air and geometry.","voice":"fa"}' \
  --output speech.wav

# Pure-physical voice cloning (2–15 s reference audio -> 700 B anatomy profile + voice_id)
curl -X POST http://127.0.0.1:8780/v1/voices/clone \
  -F "file=@reference.wav" -F "mode=fast" -F "name=my_voice"
```

### Optional Local GPU Services (Voice Cloning & Live Prosody)

- **Pure-Physical Voice Cloning Server (`tools/voice-clone/server.py`)**: powers the `+ Clone` drawer in Speak Studio (`/api/voice-clone` on `127.0.0.1:8767`) for inverting reference WAV/MP3/mic recordings into portable `.voice.json` profiles.
- **Live GPU Prosody Server (`tools/prosody-server/server.py`)**: optional higher-capacity prosody server (`/api/prosody-g384` on `127.0.0.1:8766`); the browser falls back seamlessly to the bundled 3.56 MB pure-Rust offline `CHCF0002` Conformer when unavailable.

---

## Repository Map

- `crates/chimera/` — Core zero-allocation Rust FDTD vocal-tract engine, sources, anatomy, phonetics, and pure-Rust Conformer/G2P
- `crates/chimera-wasm/` — WebAssembly C-ABI bridge for the browser AudioWorklet
- `crates/chimera-cli/` — Native offline renderer, batch render daemon, diagnostics, and vowel/consonant calibration
- `crates/chimera-plugin/` — Cross-platform CLAP, VST3, and AU DAW instrument plugin
- `src/` — React studio UI, AudioWorklet processor, 3D BodyParts3D CT translucent anatomy, full-body nerve x-ray rig, and song engine
- `public/` — Runtime dictionaries, bundled pure-Rust `.chcf.gz` / `.chgp.gz` / `.bin.gz` models, fonts, and BodyParts3D CT mesh
- `tools/api-server/` — FastAPI HTTP REST server (OpenAI-compatible `/v1/audio/speech`, `/v1/voices/clone`, `/v1/audio/sing`, `/v1/audio/beatbox`, `/v1/audio/creature`, Swagger `/docs`)
- `tools/voice-clone/` — Pure-physical 87-dim voice cloning pipeline, zero-shot synthetic encoder, and local HTTP server
- `tools/prosody-server/` — Optional local GPU neural prosody server
- `tests/` — Bun & WASM integration, ABI, rig, prosody, and UI test suites

---

## License

Source code is licensed under the **[MIT License](LICENSE)**.  
Zero copyrighted audio is stored or distributed in this repository. Bundled third-party assets retain their respective licenses: CMU Pronouncing Dictionary ([public/data/CMUDICT-LICENSE.txt](public/data/CMUDICT-LICENSE.txt)), Mandarin Pinyin ([public/data/MANDARIN-PINYIN-LICENSE.txt](public/data/MANDARIN-PINYIN-LICENSE.txt)), UD NLP notices ([public/data/NLP-UD-LICENSE.txt](public/data/NLP-UD-LICENSE.txt)), BodyParts3D CT mesh ([public/models/ATTRIBUTION.md](public/models/ATTRIBUTION.md)), fonts (`public/fonts/`), and CC0 body rig mesh.
