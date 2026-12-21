<div align="center">

# Universal Throat

**A single first-principles physical vocal tract that speaks English, Mandarin, Japanese, Turkish, Finnish & IPA, sings any melody, beatboxes, clones voices, and morphs across human bodies and animal species.**

*Real-time FDTD vocal-tract acoustics in Rust & WebAssembly, paired in spoken mode with WebGPU-accelerated `CHCV0008` RFM/Vocos-24k cavity refinement, `EMOF0001-Gold` emotion FiLM, and `CHCL0003` CJK LoRA.*

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Live Browser Demo](https://img.shields.io/badge/Demo-GitHub%20Pages-coral.svg)](https://noizai.github.io/universal-throat/)
[![Engine: Rust + WASM](https://img.shields.io/badge/Engine-Rust%20%2B%20WASM%20SIMD128%20%2B%20WebGPU-000000.svg)](#architecture)
[![Official UTMOST qMOS](https://img.shields.io/badge/80--Clip%20UTMOST%20qMOS-4.207%20(Fem%204.316)-10b981.svg)](#benchmarks)
[![Whisper WER](https://img.shields.io/badge/80--Clip%20EN%20WER-1.50%25-10b981.svg)](#benchmarks)
[![CJK LoRA Blind A/B](https://img.shields.io/badge/CHCL0003%20ZH%2FJA%20Blind-16--0--0%20Sweep-10b981.svg)](#benchmarks)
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
| **Speech** | English (CMUdict + 90 KB POS tagger + 1.00 MB `CHGP0001` Neural G2P + `CHCF0010` / `ProsodyBrainV5` + `CHCV0008` RFM/Vocos-24k + `EMOF0001-Gold` 5-emotion FiLM with continuous `0–150%` intensity), Mandarin & Japanese (`CHCL0003` CJK LoRA + curated ZH/JA presets), Turkish, Finnish, arbitrary IPA | Coarticulation, VOT, stop bursts, nasal assimilation, VISC, Velvet Glottis, expressive prosody |
| **Singing** | Lyrics fitted to melody or live MIDI across EN, TR, FI, KO (Hangul), JA (kana), RU | Legato glides, epilaryngeal ring/twang, pitch-coupled vocal-fold thinning, vibrato (100% pure-FDTD) |
| **Voice Cloning** | **87-parameter anatomical `VoiceProfile` (~700 B JSON)** + optional native 24 kHz `CHCV8` single-stage cloning runtime | Speaker identity encoded in vocal-tract geometry, wall impedance & glottal dynamics, with optional 24 kHz timbre adaptation |
| **Beatbox** | Articulatory drum gestures & step sequencer | Kick, snare, hi-hat, lip bass, and ingressive sounds generated solely by closures & lip reeds |
| **Live Organ Play** | Clean dark Voice Studio (`SpeakStudio`): uncluttered 3D translucent CT anatomy hero (hover **View** & **Advanced/Lab** panels), visual language-grouped voice cards, **Vocal Age** (`6–30 yrs`), unified `中 / EN / 日本語` UI, vowel pad, Web MIDI | Continuous real-time fluid-structure acoustic feedback (~60 Hz telemetry) |
| **Cross-Species Bestiary** | Continuous `BodyMix` (male ↔ female ↔ child) + parametric species topologies | Songbird (two-voice Gardner–Mindlin syrinx), seal, alligator, elephant (trunk as nasal reed) |

---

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
        Web["Browser Speak Studio (中 / EN / 日)\n48 kHz Web Worker + WebGPU · 3D CT Translucent Throat"]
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
9. **Spoken-Mode `CHCV0008` Acoustic Cavity, `EMOF0001-Gold` & `CHCL0003` CJK LoRA**: At 48 kHz spoken mode, raw FDTD feeds a lossless 49-tap Kaiser 48↔24 kHz split/merge (preserving calibrated 12–24 kHz studio air) around a whole-phrase non-causal `S1-V9` + physics-anchored low-band (`0–3.2 kHz`, `DCT[0..12]` vocal-tract envelope anchor) zero-smear Rectified Flow Matching (`RFM`) + anti-plastic `apply_mel_defog` + `Vocos-24k` pipeline, with embedded `CHCV0004` fallback at non-48 kHz rates. Offloaded to **WebGPU compute shaders** (`shader-f16`, tiled `stem2d`, BindGroup cache, GPU-side `< 2 ms` `CHCL0003` LoRA weight folding `WGSL_FOLD_LORA_W16`, and 8-step CJK Heun `tmod` tables) with **WASM SIMD128** fallback inside a dedicated 48 kHz Speak Web Worker ring stream so the AudioWorklet remains zero-allocation. Compact `EMOF0001-Gold` FiLM adds 5-emotion expressivity (`0–150%` intensity, bit-identical Neutral), and optional `CHCL0003` (`public/data/cavity-cjk-lora.chcl.gz`, 7.15 MiB gz) adapts the frozen backbone for Mandarin and Japanese without changing English output by a single bit. `set_spoken_english(false)` bypasses the cavity completely (singing, beatbox, creatures remain 100% pure-FDTD).

---

## Research Highlights: Physics-Anchored Split-Band Flow Matching

Bridging a 1D physical vocal-tract PDE simulator to studio-grade speech exposes a core generative-modeling tension: unconstrained neural rendering overwrites physical articulation, while pure 1D FDTD retains low-frequency glottal-tract artifacts. Key findings validated across our controlled ablation studies:

- **Frequency–Quefrency Orthogonal Subspace Anchoring**: Rather than letting stochastic flow overwrite physics, the spoken acoustic cavity preserves calibrated `12–24 kHz` physical FDTD air (via lossless `-86.6 dB` Kaiser split/merge), locks `3.2–12 kHz` consonants to deterministic `S1`, hard-anchors `0–3.2 kHz` vocal-tract formants via a low-order `DCT[0..12]` raised-cosine envelope projection ($M_{\text{lo}} = L_{\text{env}} M_{S_1} + r_{\text{RFM}}$), and restricts Rectified Flow Matching strictly to the orthogonal high-quefrency glottal excitation residual.
- **Controlled "Anchor-Breaking" Ablations**:
  - *Removing band anchoring* — full-band `0..100` DiT-Flow (`CHCV0009`) collapses soprano harmonic stability (`3.543` qMOS, `p_fc 2.865` vs `4.213`).
  - *Removing cepstral anchoring* — unlocking `DCT[0..12]` (`RFM-P5-Apex`) causes monotonic articulatory drift (`4.145 -> 4.004`).
  - *Removing Nyquist-gated harmonic anchoring* — naive `sin/cos(2π f_mel / f0)` aliases on deep male `85–110 Hz`; Viterbi-DP FFT-YIN (`0.0%` octave errors) + resolution-gated 3-scale Gaussian harmonic guidance cuts deep-male low-band L1 by **57%**.
  - *Removing temporal anchoring* — DTW-warped supervision introduces `14.6%` repeated frames and stutter collapse; `MMS_FA`-aligned zero-smear Copy-Synth exposure + 4-step unrolled-ODE 3-band MPD/MRD GAN + 50/50 FM/E2E weight souping reaches `4.207` qMOS with **0.00 MOS/UTMOS loss**.
- **Anti-Plastic Pareto Calibration vs. Proxy-Metric Hacking**: Heavy 3-bin frequency smoothing (`FS_ALPHA=0.20`) lifts Official UTMOST (`+0.154`) while severely degrading blind anti-plasticity (`-0.56`); zero-smoothing `apply_mel_defog` recovers the perceptual Pareto frontier.
- **Physics–Generator Ceiling Coupling & Zero-Degradation Control**: Upstream physical articulation upgrades (Phase 4 → 5B) directly raise the downstream RFM quality ceiling; freezing RFM and injecting a `137.6 KB` zero-initialized Stage-1 FiLM (`EMOF0001-Gold`) plus soft-knee physical F0 fusion (`fuse_emo_f0`) enables monotonic 5-emotion control (`82.5%` blind ID) with **bit-exact Neutral invariance** (whereas fine-tuning RFM FiLM blurs harmonics `-0.130 qMOS`).

---

## Benchmarks

All numbers below are measured end-to-end at 48 kHz on exact production Rust (`CHCF0010` + `ProsodyBrainV5` + `CHCV0008` + `EMOF0001-Gold` + `CHCL0003`) with **strict 0.00 MOS/UTMOS loss in training** and zero eval leakage.

### 1. English Spoken Quality, Expressive Emotions & CJK LoRA

| Suite | Metric | Previous (`CHCV0002`) | **Current (Phase 5B + `CHCV0008` + `EMOF0001` + `CHCL0003`)** | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **80-Clip Official UTMOST (`sentences.tsv`)** | `qMOS` (ALL80 / Fem40 / Mal40 / Held) | `3.822` *(TSP-36)* | **4.207 / 4.316 / 4.099 / 4.245** | Exact-Rust 3-band E2E RFM soup + Phase 5B articulation + anti-plastic Mel de-fog |
| **16-Clip Official UTMOST** | `qMOS` (ALL16 / Fem8 / MNat / Pre6 / MinP) | — | **4.213 / 4.308 / 4.136 / 4.111 / 3.994** | Neural phrasing + Phase 5B (`+0.014`); MaleLow blind `8.80` vs Kokoro `8.30` |
| **Browser Female Presets (`FI / FA / FC`)** | 15-Clip Official UTMOST `qMOS` | `3.9355` *(Chassis v9)* | **3.9676** (`FI 3.983 / FA 4.036 / FC 3.883`) | Phase-4 spoken-female glottis/mucosa alignment (`+0.0321`, `min +0.093`) |
| **80-Clip EN Intelligibility** | `whisper-small.en` WER | `2.657%` *(Seed)* | **1.50%** *(F 1.33%, M 1.66%)* | 1.00% excl. `50/fifty` & `smokey/smoky` |
| **5-Emotion `EMOF0001-Gold`** | Mean / Neutral / Angry / Happy / Sad / Surprise `qMOS` | — | **3.984** (`4.263 / 4.002 / 3.962 / 3.863 / 3.831`) | 137.6 KB FP16 FiLM, 0–150% intensity, bit-exact Neutral |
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

---

## Quick Start

Try the live interactive browser demo directly on **[GitHub Pages](https://noizai.github.io/universal-throat/)** (automated via `.github/workflows/pages.yml`), or run locally with Rust (`wasm32-unknown-unknown`) and [Bun](https://bun.sh):

### Run the Interactive 3D Dark Voice Studio

```bash
bun install
bun run dev        # builds WASM engine, launches SpeakStudio (中 / EN / 日本語) on http://127.0.0.1:5317
```

### Run the Full Verification Suite

```bash
bun run test       # rebuilds WASM, runs 68 Rust suites + 142 WASM/UI tests
bun run typecheck
```

### Render Offline from the Native CLI

```bash
# Render full-quality spoken English (CHCF0010 + ProsodyBrainV5 + CHCV0008 + EMOF0001-Gold)
cargo run --release -p chimera-cli -- render text "Every sound comes from air and geometry." --conformer --out speech.wav

# Render pure-FDTD English speech (cavity bypassed)
cargo run --release -p chimera-cli -- render text "Every sound comes from air and geometry." --out speech_raw.wav

# Render with a 700-byte cloned physical anatomy profile
cargo run --release -p chimera-cli -- render text "No samples. Just physics." --conformer --profile speaker.voice.json --out cloned.wav

# Diagnose vocal-tract formants, bandwidths, nasal leakage, and pitch
cargo run --release -p chimera-cli -- diagnose

# Benchmark real-time CPU load
cargo run --release -p chimera --example bench
```

### HTTP REST API Server (OpenAI-Compatible TTS, Voice Cloning, Singing, Beatbox & Bestiary)

Build the native release binary once and launch the FastAPI server (`tools/api-server/server.py`, interactive Swagger UI at `/docs`). The server automatically spawns a persistent `chimera render daemon` with `public/data/prosody-en.chcf.gz` (`CHCV0008` + `EMOF0001-Gold`) and auto-discovers `public/data/cavity-cjk-lora.chcl.gz` (`CHCL0003` CJK LoRA):

```bash
cargo build --release -p chimera-cli
python3 tools/api-server/server.py --host 0.0.0.0 --port 8780
```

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
# Text-to-speech (OpenAI-compatible format)
curl -X POST http://127.0.0.1:8780/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Every sound comes from air and geometry.","voice":"fa","emotion":"happy","emotion_intensity":1.0}' \
  --output speech.wav

# Pure-physical voice cloning (2–15 s reference audio -> 700 B anatomy profile + voice_id)
curl -X POST http://127.0.0.1:8780/v1/voices/clone \
  -F "file=@reference.wav" -F "mode=fast" -F "name=my_voice"
```

### Optional Local GPU Services (Voice Cloning & Live Prosody)

- **Voice Cloning Server (`tools/voice-clone/server.py`)**: powers the `+ Clone` drawer in Speak Studio (`/api/voice-clone` on `127.0.0.1:8767`) for inverting reference WAV/MP3/mic recordings into portable `.voice.json` profiles and optional 24 kHz `CHCV8` speaker packs.
- **Live GPU Prosody Servers (`tools/prosody-server/`)**: optional Mandarin (`zh_server.py` :8768), Japanese (`ja_server.py` :8769), and English G384 (`server.py` :8766) prosody servers; connected English, Mandarin, and Japanese reading run 100% offline in the browser by default using `public/data/prosody-en.chcf.gz` + `public/data/cavity-cjk-lora.chcl.gz`.

---

## Repository Map

- `crates/chimera/` — Core zero-allocation Rust FDTD vocal-tract engine, sources, anatomy, phonetics, pure-Rust `CHCF0010`/`ProsodyBrainV5`/`CHGP0001`, `CHCV0008` RFM/Vocos-24k, `EMOF0001-Gold`, and `CHCL0003` CJK LoRA
- `crates/chimera-wasm/` — WebAssembly SIMD128 C-ABI bridge for the Speak Web Worker and AudioWorklet
- `crates/chimera-cli/` — Native offline renderer, batch render daemon, diagnostics, and vowel/consonant calibration
- `crates/chimera-plugin/` — Cross-platform CLAP, VST3, and AU DAW instrument plugin
- `src/` — Redesigned dark Voice Studio (`SpeakStudio`) with unified `中 / EN / 日本語` UI, hover View & Advanced/Lab panels, Vocal Age (`6–30 yrs`), 48 kHz Speak Web Worker (`src/worker/`), WebGPU `CHCV0008`/`EMOF0001`/`CHCL0003` compute shaders (`src/webgpu/`), AudioWorklet processor, 3D BodyParts3D CT translucent anatomy, full-body nerve x-ray rig, and song engine
- `public/` — Runtime dictionaries, bundled pure-Rust `.chcf.gz` / `.chcl.gz` / `.chgp.gz` / `.bin.gz` models, fonts, and BodyParts3D CT mesh
- `tools/api-server/` — FastAPI HTTP REST server (OpenAI-compatible `/v1/audio/speech`, `/v1/voices/clone`, `/v1/audio/sing`, `/v1/audio/beatbox`, `/v1/audio/creature`, Swagger `/docs`)
- `tools/voice-clone/` — Pure-physical 87-dim voice cloning pipeline, native 24 kHz `CHCV8` runtime, zero-shot synthetic encoder, and local HTTP server
- `tools/prosody-server/` — Optional local GPU neural prosody servers (`EN`, `ZH`, `JA`)
- `tests/` — Bun, WASM, WebGPU parser, Speak Worker ring, ABI, rig, prosody, and UI test suites

---

## License

Source code is licensed under the **[MIT License](LICENSE)**.  
Zero copyrighted audio is stored or distributed in this repository. Bundled third-party assets retain their respective licenses: CMU Pronouncing Dictionary ([public/data/CMUDICT-LICENSE.txt](public/data/CMUDICT-LICENSE.txt)), Mandarin Pinyin ([public/data/MANDARIN-PINYIN-LICENSE.txt](public/data/MANDARIN-PINYIN-LICENSE.txt)), UD NLP notices ([public/data/NLP-UD-LICENSE.txt](public/data/NLP-UD-LICENSE.txt)), BodyParts3D CT mesh ([public/models/ATTRIBUTION.md](public/models/ATTRIBUTION.md)), fonts (`public/fonts/`), and CC0 body rig mesh.
