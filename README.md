<div align="center">

# Universal Throat

**A single first-principles physical vocal tract that speaks any language, sings any melody, beatboxes, clones voices in 87 anatomical parameters, and morphs across human bodies and animal species.**

*Zero audio samples. Zero neural vocoders. Real-time FDTD acoustics in Rust & WebAssembly.*

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Engine: Rust + WASM](https://img.shields.io/badge/Engine-Rust%20%2B%20WASM%20(2.32%20MB)-000000.svg)](#architecture)
[![Blind UTMOST qMOS](https://img.shields.io/badge/Blind%20UTMOST%20qMOS-3.822%20(Human%203.773)-10b981.svg)](#benchmarks)
[![Babble+5 WER](https://img.shields.io/badge/Babble%2B5%20WER-16.67%25--17.00%25-10b981.svg)](#benchmarks)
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
| **Speech** | English (CMUdict + 90 KB 7.4 µs POS tagger + 1.00 MB `CHGP0001` Neural G2P + 4.25 MB `CHCF0002` 6-head Conformer + `CHCV0002` 32-band hybrid causal WOLA + 5-Emotion overlays), Mandarin, Japanese, Turkish, Finnish, arbitrary IPA | Coarticulation, VOT, stop bursts, nasal assimilation, VISC, phrase-final creak, expressive prosody |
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
        Prosody["Pure-Rust CHCF0002 6-Head Conformer + CHCV0002 (4.25 MB)\n+ CHGP0001 G2P (1.00 MB) + 90 KB POS"]
        Clone["Physical Voice Cloner\n10 s Audio → 87-dim .voice.json (~700 B)"]
        Live["3D CT Cutaway / MIDI / Beatbox"]
    end

    subgraph Engine["Universal Throat Core · Rust / WASM (Zero-Alloc Audio Thread)"]
        Plan["Gestural Score & Articulator Dynamics"]
        Anat["2D/3D Anatomical Geometry → Area Function"]
        Src["Sources\nBirkholz–Titze Dynamic Zipper Glottis\nGardner–Mindlin Syrinx · Flow-Induced Valves"]
        FDTD["Branched Staggered-Grid FDTD Airway\n96–192 kHz · Borda–Carnot · Kolmogorov Jet\nSoft Walls · 650 Hz Mucosa · Side Cavities"]
        Prop["Flanagan Lip Radiation + 3D Head Baffle\nTrachea Radiation · 3D Torso/Booth + CHCV0002 Causal WOLA"]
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

1. **Dynamic Zipper Glottis**: Voicing-gated pitch-synchronous Birkholz–Titze longitudinal zipper closure (`dp_couple = 0.80`, `onset_couple = 0.75`, `oq_dyn = 1.42`, `zipper_wedge = 0.265 M / 0.278 F`, `fold_open_phase_bias = 0.035`), 1.58× LF-like accelerating mucosal closure, concave opening (`open_skew = 1.50`), Holmberg conversational modal OQ (`-0.10 M / -0.08 F`), CT-muscle vocal-fold thinning above 180 Hz, and low-OQ phrase-final creak.
2. **Pitch-Synchronous Glottal Jet Aspiration**: Reynolds-squared ($Re^2 - Re_c^2$) aerodynamic dipole aspiration modulated by real-time glottal flow rather than static additive noise.
3. **Branched Staggered-Grid FDTD Airway**: Implicit quadratic Borda–Carnot nonlinear kinetic loss per branch, unconditionally stable across arbitrary constriction area ratios and **16–96 kHz** device sample rates.
4. **Ishizaka–Flanagan Soft-Tissue + Rigid-Palate Walls**: Anatomically zoned yielding mass–spring–damper walls (`3.20 / 2200` pharynx, `2.10 / 1300` oral) plus **passive RC viscothermal boundary-layer wall loss** (`>2.8 kHz`, zero DC leak).
5. **650 Hz Non-Radiated Pharyngeal Mucosal Resonator**: Second-order tissue absorber ($Q = 0.9$, $R = 18\,000\,\text{dyn}\cdot\text{s/cm}^3$) breaking past the inertial wall-admittance ceiling $1/(2\omega m)$ to eliminate synthetic 500–1000 Hz cavity boom.
6. **4th-Order Kolmogorov Turbulent Dissipation + Incisor Obstacle Source**: Smooth aerodynamic cascade + 10.8 kHz lower-incisor sibilant cap for realistic `/s z ʃ ʒ/` and stop bursts.
7. **Anatomical Side Cavities**: Open 3.8 kHz nasal tract, bilateral **piriform fossae** (0.80× female anatomical scaling), **epiglottic vallecula** (5.0–5.5 kHz antiresonance), **sphenoid sinus** (~1.0 kHz nasal resonance), and shorter female vocal-fold duct.
8. **3D Finite-Head Baffle & Far-Field Radiation**: Physical Flanagan radiation ($\mathrm{d}U_L/\mathrm{d}t = p_{\text{lip}}/L_r$) with Levine–Schwinger 3D finite-head baffle (`lipBaffle = 0.50`, range `0.20..2.20`), trachea/chest wall radiation, 13.5 kHz air absorption, and 12-image-source torso/booth early reflections.
9. **Strictly-Causal 32-Band Hybrid WOLA Dynamic Acoustic Cavity (`CHCV0002`)**: Optional zero-phase linear frequency-domain cavity filter (`65–7600 Hz`, `hop = 8 ms`, `win = 32 ms`, 8 kHz-matched causal frame-RMS preservation, `d = 160` int8, voice-clock aligned `step_at`) conditioned on 68 causal audio features + 6 zero-overhead voice-profile channels (`sex, log2(f0/120), pharynxScale, oralScale, epilarynx, breathiness`) + 5 emotion one-hot channels + 16 causal text/phonetic/stress/position spans (`Plan.cavitySpans`). Active only in spoken English (`set_spoken_english(false)` remains bit-identical for singing, beatbox, and creatures); legacy `CHCV0001` has been retired.

---

## Benchmarks

All numbers below are measured on strictly unseen held-out test sets with **zero neural vocoders** (FDTD waveguide synthesis, plus the optional strictly-causal linear zero-phase `CHCV0002` dynamic cavity in spoken English).

### 1. Strict Unseen Blind UTMOST, Long-Form, Noise Robustness & Expressive Speech (`CHCF0002` GRPO + `CHCV0002`)

Evaluated end-to-end at 48 kHz via native Rust CLI (`step3_blind_eval.py`, zero overlap with training sets):

| Unseen Blind Suite | Metric | Previous (`CHCV0001`) | **Current (`CHCV0002` + GRPO)** | Human Reference |
| :--- | :--- | :---: | :---: | :---: |
| **TSP-36 Default (M + F)** | UTMOST `qMOS` / `eMOS` / `UTMOS22` | `3.436 / 4.387 / 4.089` | **3.822 / 4.467 / 4.162** | Human: `3.773` *(+0.049 over human)* |
| **TSP-36 Cloned Voices** | UTMOST `qMOS` / `eMOS` / `UTMOS22` | `3.371 / — / —` | **3.774 / 4.370 / 4.103** | Human: `3.773` *(clones match human)* |
| **Subset-A Held-Out** | `qMOS` / `UTMOS22` / `SSN+5` / `Babble+5` | `3.537 / — / — / 20.33%` | **3.856 / 4.156 / 10.00% / 17.00%** | Babble+5 **−3.33 pp** |
| **Seed-TTS Residual Prose** | `qMOS` / `UTMOS22` / `SSN+5` / `Babble+5` | `3.316 / — / — / 22.08%` | **3.734 / 4.164 / 13.75% / 16.67%** | Babble+5 **−5.41 pp** |
| **LibriTTS-8 Long Prose (~3.9 s)** | UTMOST `qMOS` / `eMOS` / `UTMOS22` | `3.234 / — / —` | **3.629 / 4.352 / 4.040** | Human: `3.717` *(+0.395)* |
| **Expr-66: Neutral / Angry** | `qMOS / eMOS` | `3.572/4.478` · `—/2.570` | **4.087/4.538** · **3.563/4.325** | Angry `eMOS` **+1.755** |
| **Expr-66: Sad / Happy / Surprise** | `qMOS / eMOS` | `—` · `—` · `2.469/2.919` | **3.675/4.351** · **3.547/4.116** · **2.912/3.192** | Surprise `+0.443 q / +0.273 e` |
| **Expr-66: Question / Exclamation** | `qMOS / eMOS` | `2.982/—` · `2.750/3.086` | **3.377/4.052** · **3.037/3.747** | `+0.395 q` / `+0.661 e` |
| **Glottal Source Acoustics** | `HNR` / `crest` / `H1−H2 std` | `11.4 / 17.5 / 3.89 dB` | **10.60 / 18.08 / 4.53–5.38 dB** | Human: `10.6 / 19.5 / 4.7–5.5 dB` |
| **Seed-TTS-Eval EN** *(1,088 utts)* | `whisper-large-v3` Mean / Corpus WER | — | **2.657% / 2.575%** *(80.0% perfect)* | Pure-Rust `CHCF0002` + `CHGP0001` |
| **CSD 50-Song Singing** | Composite Distance (↓) | `1.433` *(held `1.590`)* | **0.557** *(0 missed notes)* | Real Singer: `0.00` |
| **Deepfake Detection Paradox** | `MelodyMachine/Deepfake-V2` | — | **0% flagged as AI (100% Real)** | No neural vocoder artifacts |

> **Key Physical & Engineering Findings**:
> - **Pure-Rust offline `CHCF0002 + CHCV0002` is now the default browser English path** (with `Plan.srcSpans`, `Plan.cavitySpans`, and `cavityEmotion` forwarded directly to the WASM AudioWorklet), outperforming the local GPU G384 prosody server on both `qMOS` and `Babble+5` while running 100% offline.
> - **Ruled-out lower `lipBaffle < 0.45`**: unlocking the baffle clamp down to `0.20` raises waveform crest factor (`17.83 → 20.15 dB`) but monotonically degrades `qMOS`, `UTMOS22`, `SSN`, and `Babble`; `0.50` is the verified Pareto optimum.
> - **48 kHz Rust↔PyTorch `CHCV0002` parity**: int8 Rust `CausalWolaCavity` matches float32 PyTorch to `pearsonr = 0.999989` (male), `0.999934` (female 66-span long prose), and `0.999992` (235 Hz high-F0 female) with exact `1535`-sample (`win - 1`) causal latency.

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
| **WASM Engine Binary** | **2.32 MB** (`chimera.wasm`, `822 KB` gz) | `bun run wasm` |
| **Offline Pure-Rust Frontends (Optional)** | **4.25 MB** (`CHCF0002` + `CHCV0002`) + **1.00 MB** (`CHGP0001`) + **90 KB** POS (`7.4 µs/sent`) | Pure-Rust int8, off audio thread (`CHCV0002` 0-alloc in worklet) |
| **Real-Time CPU Load** *(1 core, 128-sample block)* | **41.1%** (`os=2`, 96 kHz FDTD) / **18.2%** (`os=1`) | `cargo run --release --example bench` |
| **Audio-Thread Heap Allocations** | **0 bytes** | `cargo test --test core_alloc` & `realtime` |
| **Sample-Rate Stability** | **16 kHz – 96 kHz** (zero NaN, even Bluetooth headsets) | `cargo test --test engine the_voice_holds` |
| **Determinism & Block Invariance** | **Bit-identical** across block sizes & native/WASM | Full Cargo workspace + 147 Bun tests (231,424 assertions) |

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
- **Live GPU Prosody Server (`tools/prosody-server/server.py`)**: optional fallback prosody server (`/api/prosody-g384` on `127.0.0.1:8766`); connected English reading uses the bundled 4.25 MB pure-Rust offline `CHCF0002` + `CHCV0002` pipeline by default.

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
