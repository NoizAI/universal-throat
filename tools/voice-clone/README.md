# CHIMERA Physical Voice Cloning & Sculpting (`tools/voice-clone/`)

Pure-physical speaker identity cloning and sculpting for CHIMERA: every cloned voice is stored as a
tiny JSON [`VoiceProfile`](../../crates/chimera/src/voice/profile.rs) (~700 bytes, ~30 anatomical,
wall-damping, articulatory-setting, and Birkholz–Titze zipper glottis parameters) and synthesized
100% by CHIMERA's deterministic FDTD airway engine (zero samples, zero neural audio).

## Quick Start

### 1. Render with a built-in sculpted preset or cloned `.voice.json`
```sh
# Built-in hand-sculpted physical presets:
# baritone | crisp_tenor | warm_alto | breathy_soprano | nasal_narrator
chimera render text out.wav "The birch canoe slid on the smooth planks." male --profile preset:baritone

# Render any unseen sentence with a cloned speaker profile:
chimera render text out.wav "Any new English sentence you want." --profile out/hill/voice-clone/profiles/ML.voice.json
```

### 2. Precision Analysis-by-Synthesis Cloning (~45–75 s on multi-core CPU + GPU)
Optimizes `VoiceProfile` directly against real speaker clips (5–20 s total) using Modern TTS
composite losses (`WavLM-SV` channel-matched + raw, DTW/frame-aligned `80-bin Log-Mel`,
`Multi-Resolution STFT`, `LTAS`, and 6 physical frequency bands):
```sh
python3 tools/voice-clone/clone_voice.py \
  --ref speaker_1.wav speaker_2.wav speaker_3.wav \
  --text "First sentence." "Second sentence." "Third sentence." \
  --encoder out/hill/voice-clone/encoder.pt \
  --out speaker.voice.json
```
*(Omit `--text` to auto-transcribe with cached `faster-whisper medium.en`.)*

### 3. Instant Zero-Shot Physical Voice Cloning (<0.3 s)
Predicts a full `VoiceProfile` directly from reference WAV(s) using the self-supervised
`PhysicalVoiceEncoder` trained strictly on synthetic CHIMERA physical voice diversity:
```sh
python3 tools/voice-clone/predict_profile.py \
  --ckpt out/hill/voice-clone/encoder.pt \
  --ref speaker_1.wav speaker_2.wav \
  --out speaker_instant.voice.json
```

### 4. Re-train the Instant Physical Encoder
```sh
python3 tools/voice-clone/train_encoder.py \
  --n-speakers 1600 --utts-per-spk 2 --jobs 40 \
  --out out/hill/voice-clone/encoder.pt
```

### 5. Run the 6-Speaker Unseen Cloning & Irreducible Residual Benchmark
```sh
python3 tools/voice-clone/benchmark_clone.py --out-dir out/hill/voice-clone
```
Produces `benchmark_report.json` (same-speaker `WavLM-SV`, 6-speaker ID Top-1, `Log-Mel L1`,
`MR-STFT`, `WavLM L1–3`, 6-band signed irreducible residuals, `UTMOS`, `Whisper WER`) and an
interactive A/B studio at `out/hill/voice-clone/listen.html`.
