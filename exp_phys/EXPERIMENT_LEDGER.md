# Universal Throat — Route A Pure-Physics Experiment Ledger

Hard Red Lines: `disable_cavity: true`, ZERO neural networks at or after phonation/waveform generation, ZERO text/phoneme leakage into audio post-processing. Upstream "neural brain" motor control (before phonation) and offline training/eval judges (GAN discriminators, WavLM, Whisper, UTMOSv2 monitoring) are permitted.

## Locked Untouched `held16` Scoreboard (all pure FDTD except `B_ref_chcv0008`)

| Date (UTC) | Arm | Engine | `loss_perc` ↓ | `WER` ↓ (E/W) | `UTMOSv2` ↑ (M / F) | `disc_v2` ↑ | `disc_v3 z_gan` ↑ (`z_mpd / z_mrd / z_ssl`) | `disc_v3 M / F` |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: | :---: |
| 2026-12-25 | `B0_pure_fdtd` | stock | `4.8648` | `5.83%` (14/240) | `2.7932` (`3.052 / 2.534`) | `-0.932` | `-0.794` (`-0.290 / -1.134 / -0.956`) | `-0.899 / -0.688` |
| 2026-12-25 | `RouteA_Iter1` | stock (UV2-only) | `4.7989` | `5.42%` (13/240) | `3.0197` (`3.302 / 2.737`) | `-1.251` | `-1.067` (`-1.161 / -1.047 / -0.995`) | `-1.091 / -1.044` |
| 2026-12-25 | `RouteA_Iter2_perc` | 48D perc | `4.6176` | `5.00%` (12/240) | `2.8827` (`3.079 / 2.686`) | `-1.073` | `-0.936` (`-1.160 / -0.804 / -0.846`) | `-0.686 / -1.187` |
| 2026-12-25 | `RouteA_Iter2_v2gan` | 56D `chimera_v2` + `disc_v2` | `4.6615` | **`3.33%`** (8/240) | `2.7103` (`2.937 / 2.484`) | `-0.375` | `-0.116` (`+0.839 / -0.414 / -0.774`) | `-0.198 / -0.035` |
| 2026-12-25 | **`RouteA_Iter3_v3ssl`** | 56D `chimera_v3` (`srcDriftFix`) + `disc_v3` | `4.6499` | `5.42%` (13/240) | `2.5948` (`2.946 / 2.244`) | **`-0.195`** | **`+0.118`** (`+1.387 / -0.221 / -0.810`) | `-0.150 / +0.388` |
| 2026-12-25 | *`B_ref_chcv0008`* | *offline neural ref* | *`0.0000`* | *`0.42%` (1/240)* | *`3.4947` (`3.394 / 3.596`)* | *`-0.094`* | *`+0.439` (`+0.527 / -0.077 / +0.867`)* | *`+0.255 / +0.623`* |

## Key Milestones & Decisions

### 2026-12-25 14:24 UTC — `RouteA_Iter3_v3ssl` (Track 7a Male + Track 8a Female)
- **Changes**: `chimera_v3` (`srcDriftFix=1.0`, fixing 15× slow `fs/32` drift clock in `glottis.rs`), 3-head `disc_v3.pt` (`MPD + Complex-MRD + WavLM[:7] SSL-Disc`, F0-matched gender, symmetric `DiffAugment`, z-score calibration), online Phase-2 adversarial refresh (`disc_adv.pt`), `mpd_floor` guardrail.
- **Shootout selection (`dev16`)**:
  - Male `track7a_male_v3/best_config.json` (`cma_g25`, `w=0.16`): `UV2=2.9304` (+0.211 vs Iter2), `loss=4.5036` (best), `z_gan=-0.040`, `WER=4.96%`.
  - Female `track8a_female_v3/best_config.json` (`cma_g20`, `w=0.16`): `UV2=2.2415` (+0.322 vs Iter2, +0.139 vs B0), `loss=4.7035`, `z_gan=+0.512`, `WER=8.87%`.
- **Untouched `held16` Takeaways**:
  - `disc_v3 z_gan` crossed positive for the first time (`-0.116 → +0.118`), `z_mrd` closed 81% of the gap to `B_ref` (`-1.134 → -0.221` vs `-0.077`), and `disc_v2` halved the remaining gap (`-0.375 → -0.195` vs `-0.094`).
  - Female `held16 WER` stayed ultra-low at **`1.72%` (2/116)** while male `held16 WER` rose (`4.84% → 8.87%`), and female `held16 UV2` dropped (`2.484 → 2.244`) despite improving on `dev16` (`1.919 → 2.241`).
  - **Root-cause caught**: Unbounded `z_mpd` grew to `+2.03` on female (`+1.387` avg), letting MPD reward overpower `z_ssl` (`-0.810` vs `B_ref +0.867`). **Fix applied**: Bounded per-head `tanh` z-score in `opt_cmaes_surrogate.py` (`±1.5` MPD/MRD, `±2.5` SSL) + mandatory `UTMOSv2` monitoring & non-regression guardrail.

### 2026-12-25 14:29 UTC — `chimera_v4` P1 Pure-Physics 9-Arm Ablation (`dev16`, base=`RouteA_Iter3_v3ssl`)
- **Build & Tests**: Standard `--release` build; `denormals` 18/18, `engine` 7/7, `golden_creatures` 5/5, `golden_voice` 1/1, `core_alloc` 1/1 (0B audio-thread alloc). Off-path `base_v4bin` bit-identical (`loss=4.6033, z_gan=+0.236, UV2=2.5861, r_s=5.17s`).
- **Causal Single-Factor Findings** (all opt-in, default `0.0`):
  - `p1_visc_08 / 16` (`viscHiScale`): zero latency overhead (`5.20s`), monotonically improves all 3 GAN heads (`z_gan +0.236 → +0.243 → +0.252`, `z_mrd -0.016 → +0.013`, `z_ssl -0.814 → -0.811`), mild `UV2 -0.009 ~ -0.026` when applied un-tuned.
  - `p1_rebound_05` (`closureRebound=0.5`): lifts `z_gan` (`+0.236 → +0.282`, M `0.000`, F `+0.564`), `z_mrd` (`+0.031`), AND `UV2` on both genders (`2.5861 → 2.5962`, M `2.9453`, F `2.2471`); steepens `P2V` (`32.5 → 33.3 dB`) slightly raising `loss_perc` when un-tuned.
  - `p1_vortex_10` (`jetVortex=1.0`): lifts male `UV2` (`2.9304 → 2.9612`), slightly lowers female `UV2` (`2.2417 → 2.2140`).
- **Decision**: Expose `viscHiScale/Hz`, `closureRebound`, `jetVortex` as searchable opt-in knobs in the next optimizer round rather than hardcoding global defaults.

### 2026-12-25 14:25 UTC — Female Gap Source-Code Root-Cause Audit
1. `1–3.5 kHz` (`F2/F3` clarity) hole of **`-3.89 dB`** vs `B_ref` (`Iter3 held16 F: -13.65 dB` vs `B_ref: -9.76 dB`): `human_voice.rs:1710-1727` enables **`mod0_mode = 1`** (passive RLC notch dampers fixed at **`1760 Hz` & `2950 Hz`**) AND **`sonorant_shade_scale = 1.35`** exclusively on female.
2. `8–16 kHz` air/sibilance drop of **`-6.38 dB`** vs `B_ref` (`-22.40 dB` vs `-16.02 dB`): `directivityDb` default `-0.60` capped at `+3.8` (engine supports `±6.0`) and `sheenBandScale` unsearched (locked at `4.5 kHz`).
3. High-F0 glottal softening (`OQ_base 0.678` vs male `0.552`, `high_f0_oq=0.36`, `posterior_gap=0.05`, no `MALE_SHARP_ADD`, `corr_perturb=1.0`), reducing `sfm_0k5_4k` (`0.0756` vs `B_ref 0.1109`).
4. 105-slot `VoiceProfile` already exposes `sonorantShadeScale`, `foldOpenPhaseBias`, `brightness`, `skew2`, `tension`, `sheenBandScale`, `directivityDb ±6`, `tbXOffset/jawOffset`; adding `mod0Scale` lets the optimizer directly tune or disable the 1760/2950 Hz RLC hole.

### Active Background Pipeline
- **Completed**: Multi-domain `gan_data_v4 → disc_v4.pt` (`4,500` clips, `245` train / `77` val speakers, `overlap=0`, `val_auroc=0.9990`) and `VCTK 48 kHz` (`1,600` studio clips, `98/10` speakers, `overlap=0`).

### 2026-12-25 17:59 UTC — `RouteA_Iter4_v5` (Track 9b Male + Track 10a Female)
- **Changes**: `chimera_v5` / `chimera_v5_fast` (69D Male / 73D Female, `0.000e+00` bit-identical hot-path optimizations: `wall_surface` cache, precomputed `rlc_g`/`rlc_cv`, monotone `resample()` cursor, `TwoMass` constants, `HumanAirway::base` pre-alloc, `cached_plan_info`), 5 bugfixes fixed ON (`srcDriftFix`, `epilarynxFix`, `articStable`, `closedPortFix`, `finalBurstFix`), Female Liberation (`mod0B2Scale/B3Scale`, `hfAirHz`, `sonorantShadeScale`, `femaleContactWiden`), `disc_v4.pt` with bounded `tanh` z-score, 48 kHz `hf48` supervision (`w=0.15`), `UTMOSv2` soft floor (`2.95/2.75`), tight `WER` cap.
- **Shootout selection (`dev16`)**:
  - Male `track9b_male_v5/cma_g29`: `UV2=3.1511`, `WER=3.31%`, `hf48=1.53 dB`, `z_gan=-0.360`.
  - Female `track10a_female_v5/cma_g28`: `UV2=2.8958`, `WER=4.84%`, `loss=4.7098`, `mpd=+0.057`, `mod0B2=0.00/B3=0.12`, `hfAir=21551 Hz`, `son=0.38`, `dir=+1.83 dB`, `femaleContactWiden=0.00`.
- **Untouched `held16` Verified Metrics (100% Pure FDTD, `disable_cavity=true`)**:
  - **`UTMOSv2`**: **`2.9248`** (M=`2.8479`, **F=`3.0017` [+0.758 vs Iter3 `2.244`! First time Female > 3.00!]**) vs `Iter3 2.595`.
  - **`WER`**: **`5.42%`** (13/240; M=`8.06%` [10/124], **F=`2.59%` [3/116]**).
  - **Female bands**: `1–3.5 kHz` **`-13.65 → -11.67 dB` (`+1.98 dB`)**, `8–16 kHz` **`-22.40 → -19.13 dB` (`+3.27 dB`)** (vs `B_ref -16.02 dB`).
  - **`disc_v4 z_gan`**: **`-0.324`** (M=`-0.282`, F=`-0.366`) vs `Iter3 -0.904`, `Iter2_v2gan -0.822`, `Iter1 -0.487`, `B0 -0.632` (**best pure-physics EVER**).
  - **New `EnCodec-48kHz` + `CTC` diagnostic discovery**: Female `loss_ctc` dropped **`1.297 → 1.137`** (best Female ever!), while **`hf_mrd48` (8–22 kHz)** jumped from `0.90` (`Iter1`) / `1.37` (`Iter3`) → **`2.10`** (`M=2.01, F=2.19`) and `loss_abs` rose `0.314 → 0.434`, pinpointing high-band overshoot when `hfAirHz` is pushed to 20–21.5 kHz without shape-aware 48 kHz supervision.
- **Gallery**: Live 7-column comparison gallery updated at `https://protest-nuclear-empirical-june.trycloudflare.com` (HTTP 200 & HTTP 206 FLAC verified).

### 2026-12-25 18:00 UTC — Acceleration Suite + 4 New Optimization Upgrades (Verified)
- **GPU-Batched In-Memory `UTMOSv2`** (`exp_phys/fast_gpu_scorer.py`): `32 clips: 165.93s → 0.79–1.15s` (**145–210×** faster), Spearman `1.000000`, diff `-0.00195` on identical input length.
- **`chimera_v5_fast`**: clean idle median `5.618s → 5.465s` (`-2.7%`), `max_abs_diff = 0.000e+00`, 100% Rust tests + `core_alloc 0B` passed.
- **4 Upgrades**: `physical_observables.py` (AbS: 4-band SFM, F1–F4, CPP/HNR, tilt), `codec_scorer.py` (`facebook/encodec_48khz` + 8–22 kHz MR-STFT), `phoneme_scorer.py` (exact `cached_plan_info` 4-class conditional scoring + `wav2vec2-base-960h` continuous CTC), `opt_turbo_blocks.py` (GPU Exact ARD-GP TuRBO + 4 disjoint physical blocks, 69D/73D verified). Full-stack smoke test `task-1877` passed (`score_s: ~5.2 → 1.46–1.91 s/cand` even with all 4 new judges enabled!).
- **Next Action**: Launch Wave-2 (`Track 11a/11b` Male + `Track 12a/12b` Female) on 4× RTX 3090 using `chimera_v5_fast` + all 4 upgrades + `TuRBO-Blocks`, seeded from `RouteA_Iter4_v5`, specifically targeting `hf_mrd48` overshoot (`codec48_weight=0.35/0.50`) and Male `held16 WER` (`wer_cap_max=0.038`).
