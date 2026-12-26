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

### 2026-12-25 18:54 UTC — Phase 0 Closure: `RouteA_Iter5_turbo`, Astra Position-Bias Catch, Low-Mid Ablation & `dev48` Baselines
- **4-Way `held16` Astra Audit & Slot-Bias Catch** (`exp_phys/astra/held16_4way_b0_i1_i2_i4.json`, `n=8`):
  - Reported ranks favored `Iter4_v5` (`rank=1.75`, `7/8` vs `B0`, `M 4/4, F 3/4`, `ov=3.38` vs `B0 2.81`), with `Iter4` winning 4/4 `sib/stop` vs `Iter2_v2gan` but 0/4 `conv/prose` #1.
  - **CRITICAL AUDIT FINDING**: `Slot A` finished **#4 (last) `7/8` times** (`mean_rank=3.88, 0/8 #1`), `Slot D` `mean_rank=1.62 (4/8 #1)`, **`Later > Earlier = 36/48 (75.0%)`**. Random draw gave `B0` 3× `Slot A` vs `Iter4` 1× `Slot A` (`Iter4 vs B0`: `6/6` when later, `1/2` when earlier). By contrast, huge gap `B_ref vs B0` (`~1.8` MOS) had `Slot A` winning `5/6`.
- **`panel_v2.json` & Codex (`max`) Co-Design** (`exp_phys/codex_route_a_redesign_20261225.md`):
  - Created disjoint `dev48` (`24M+24F`, incl. 16 old dev + 32 fresh incl. 1–3 word short phrases) and **sealed `held64`** (`32M+32F`, incl. 16 old held + 48 fresh). **Global static 69D/73D optimization retired after `Track 11/12`**, pivoting to `chimera_v6` physics redesign (`Phase 1: GlottisV6` → `Phase 2: dual-area A_V/A_L + jet + rad` → `Phase 3: event planner` → `Phase 4: P2 100 Hz pre-phonation controller`).
- **`RouteA_Iter5_turbo` (Track 11b Male + Track 12b Female, `dev16`-selected, 5 fixes ON)**:
  - Untouched **`held16`**: `UV2=2.8469` (M=`2.922`, F=`2.772`), **`WER=5.00%` (12/240; M=`8.06%`, F=`1.72%`)**, `sfm=0.0732` (M=`0.0846` vs ref `0.0835`, F=`0.0618`), `loss_perc=4.6223` (best pure-physics), `disc_v2=-0.976`, `disc_v4 z_gan=-0.508` (M=`-0.569`, F=`-0.447` vs Iter4 `-0.394`), **`hf_mrd48=1.325` (-37% vs Iter4 `2.100`!)**, `hf48_l1_db=1.80` (vs Iter4 `2.40`), `loss_abs=0.399` (vs Iter4 `0.434`), `loss_ctc=1.184`.
  - **Full-16 Unprimed Counterbalanced Astra Blind Test** (`exp_phys/astra/held16_full_i5_vs_i4.json`, exact 8 AB + 8 BA): **`16/16 (100%)` ranked `Slot B` #1 (`B - A = +0.375`)**, yielding exact `8/16 vs 8/16` tie on rank. Within the exact same slot, `Iter5_turbo` edged `Iter4_v5` by **`+0.125` in BOTH `Slot A` (`2.812 → 2.938`) and `Slot B` (`3.188 → 3.312`)** (M `+0.125`, F `+0.125`).
  - **Protocol Upgrade**: Upgraded `exp_phys/astra_blind_eval.py` to remove prompt defect/frequency priming, enforce **AB+BA dual-order consistency** by default for 2-way comparisons, and added `--audit-slot-bias`. Synced rule to all 4 peer experimental conversations and globally to `~/.gemini/config/GEMINI.md`, `~/.codex/AGENTS.md`, and `/mnt/noiz-code/pengjun/AGENTS.md`.
  - **Gallery**: Live 8-column HTML gallery updated at `https://protest-nuclear-empirical-june.trycloudflare.com` (HTTP/2 200 & HTTP/2 206 FLAC verified).
- **Phase 0 Low-Mid (`400–800 Hz`) Surgical Ablation** (`exp_phys/runs/phase0_lowmid_ablation/report.json`, `dev16`):
  - `Iter4_v5` Female `500–800 Hz = +4.56 dB` vs `B_ref` (`M = +0.76 dB`). Zeroing `propMid` (`+2.53 → 0.00 dB`) reduced Female `500–800 Hz` by only **`-0.80 dB` (`+4.56 → +3.76 dB`)** while improving `sfm` (`0.0707 → 0.0760`). `Iter5_turbo`: Female `+4.58 → +4.20 dB` (`-0.38 dB`). `zero_prop_wet` and `low_mucosa` slightly *increased* `500–800 Hz` (`+4.75/+4.86 dB`). **Conclusion: `82–92%` of the Female `500–800 Hz` excess originates in glottal/vocal-tract physics (`OQ0=0.865–0.915` + single-harmonic-mean FDTD), NOT propagation EQ or mucosa.**
- **`dev48` Baselines Established (`held64` SEALED & untouched)**:
  - `B_ref_chcv0008`: `UV2=3.524` (`M=3.601, F=3.448`), `WER=3.56%` (`21/589`), `sfm=0.0982`.
  - `B0_pure_fdtd`: `UV2=2.761` (`M=3.086, F=2.435`), `WER=10.02%` (`M=8.85%, F=11.27%`), `sfm=0.0707`, `z_gan=-0.614`, `abs=0.384`, `hf_mrd48=1.19`, `ctc=1.276`.
  - `RouteA_Iter4_v5`: `UV2=2.940` (`M=3.035, F=2.845`), `WER=5.94%` (`-4.08 pp` vs B0; `M=6.56%, F=5.28%`), `sfm=0.0694`, `z_gan=-0.317`, `abs=0.430`, `hf_mrd48=2.10`, `ctc=1.276`.
  - `RouteA_Iter5_turbo`: `UV2=2.917` (`M=3.092, F=2.742`), `WER=5.94%` (`-4.08 pp` vs B0; `M=6.23%, F=5.63%`), `sfm=0.0755`, `z_gan=-0.429`, `abs=0.397`, `hf_mrd48=1.32`, `ctc=1.270`.
- **Next Action**: Commit Phase 0 cleanly and launch **Phase 1 `GlottisV6`** implementation via Codex (`max`).

### 2026-12-25 19:37 UTC — Phase 1 `GlottisV6` Built, Verified & 10D-Calibrated on `dev48` (`RouteA_v6_p1`)
- **Engine (`chimera_v6_p1`)**: 4 files (`glottis.rs`, `network.rs`, `human_voice.rs`, `render.rs`), 5 new JSON knobs (`glottisV6`, `v6Perturb`, `v6SliceAsym`, `v6OqCap`, `v6AspDiss`). Separated area decomposition ($A_{\text{gap}}$ independent of `cycle_amp` shimmer, zero cycle-boundary step), exact $C^1$ wrap taper, realized-period ms-to-phase conversion, pressure/$d\Delta P/dt$-conditioned 4-state motor process, smooth asymptotic OQ ceiling (`v6OqCap`), and dissipation-coupled dual-band aspiration (`v6AspDiss`).
- **Verification**: Full workspace tests PASSED (`chimera --lib 55/55` incl. 9 new V6 tests, `denormals 18/18`, `engine 7/7`, `golden_creatures 5/5`, `golden_voice 1/1`, `chimera-plugin --test core_alloc` 0B heap alloc, `chimera-cli 19/19 + 14/14`). Bit-identical parity vs `chimera_v5_fast` (`glottisV6=0`, `dev16`): **`max_abs_diff = 0.000e+00`**.
- **Leave-One-Out Ablation (`dev48`, overlaid on `RouteA_Iter5_turbo`)**:
  - `iter5_legacy`: `UV2=2.916 (M=3.091, F=2.740)`, `WER=5.94%`, `z_gan=-0.429 (M=-0.524, F=-0.334)`
  - `v6_clean_only` (area decoupling + $C^1$ + realized period): **`UV2=3.030 (M=3.067, F=2.993)`**, `WER=6.45% (F=5.63%)`, `z_gan=-0.392`
  - `v6_no_perturb` (+ `v6AspDiss=1.0`, `v6OqCap=0.80`): **`UV2=3.055 (M=3.117, F=2.992)`**, `WER=6.96%`, **`z_gan=-0.342 (M=-0.490, F=-0.194!)`**
  - `v6_no_aspdiss`: `WER` worsened `7.64% → 8.32%` (`M=9.18%`), confirming `v6AspDiss` strictly helps.
- **10D Targeted Calibration (`exp_phys/calibrate_glottis_v6.py`, 76 evals/body, 2×3090, `exp_phys/configs/route_a_v6_p1.json`)**:
  - **Male**: `UV2=3.083`, **`WER=6.23%`**, `sfm=0.0915`, **`z_gan=-0.504`** (`+0.020` vs `Iter5`), `hf_mrd48=1.34`.
  - **Female**: **`UV2=2.985` (`+0.243` vs `Iter5`!)**, **`WER=5.28%` (`-0.35 pp` vs `Iter5`, `-5.99 pp` vs `B0`!)**, `sfm=0.0558`, **`z_gan=-0.222` (`+0.112` vs `Iter5`!)**, `hf_mrd48=1.28`.
  - **Pooled `dev48`**: **`UV2=3.034` (`+0.117` vs `Iter5`, `+0.273` vs `B0`)**, **`WER=5.77%` (34/589, best pure-physics `dev48` WER!)**, **`z_gan=-0.363`**, **`hf_mrd48=1.31`**.
  - **Diagnostic note**: Both bodies pushed `v6Perturb → 0.0` & `v6SliceAsym → 0.0` under `WER/UV2/disc_v4`, and Female `500–800 Hz` excess remains `+4.6 dB` (phase 2 vocal-tract physics).
- **Next Action**: Commit Phase 1, run **AB+BA dual-order 16-clip `dev48` blind screen** (`RouteA_v6_p1 vs RouteA_Iter5_turbo`), and in parallel launch Codex `max` for **Phase 2 (`v6DualArea`, `v6JetContinuous`, `v6RadAlign`)**.

### 2026-12-25 20:41 UTC — Phase 2 `chimera_v6_p2` + 10D LTAS Balance + Native-48kHz `disc_v5.pt` Cross-Judge Audit
- **AB+BA `dev48` Blind Screen (`exp_phys/astra/dev48_s15_v6p1_vs_i5.json`, `v6_p1 vs Iter5_turbo`, unprimed)**: Consistent wins `Iter5=1, v6_p1=1, position_ties=13/15`, debiased `ov=3.200 vs 3.200` (`Slot B=26/30, B-A=+0.300`). Static glottal tweak alone cannot break the rigid-phrasing perceptual ceiling.
- **Engine (`chimera_v6_p2`)**: 5 Rust files (`anatomy/human.rs`, `voice/human_airway.rs`, `airway/network.rs`, `voice/human_voice.rs`, `chimera-cli/src/render.rs`), 3 switches (`v6DualArea`, `v6JetContinuous`, `v6RadAlign`, default `0.0`), 14 new unit tests. Full Vast test suite PASSED (`chimera --lib 68/68`, `denormals 18/18`, `engine 7/7`, `golden_creatures 5/5`, `golden_voice 1/1`, `chimera-plugin --test core_alloc` 0B alloc, `chimera-cli 20/20 + 14/14`). Bit-identical parity vs `chimera_v6_p1` (`P2=0`): **`max_abs_diff = 0.000e+00`**.
- **2×2×2 `dev48` Ablation**: `v6DualArea=1` lifted Female `dev48` `UV2 > 3.00` for the first time (`3.022`, pooled `3.055`, `ph=0.820`). `DualArea+RadAlign` scored `UV2=3.054 (M=3.095, F=3.013)`. `v6JetContinuous=1` hurt un-recalibrated Female `WER` (`5.28→7.39%`), so kept `0.0`.
- **10D Un-Muddying & LTAS Calibration (`exp_phys/calibrate_v6_p2_balance.py` → `exp_phys/configs/route_a_v6_p2.json`)**:
  - **Male** (`idx=52` `best.json`): restored natural `B0` vocal tract (`pharynxScale=1.034, oralScale=0.981`) + crisp dry settings (`propWet=0.065, viscHiScale=0.044, openAspLow=0.189, zipperWedgeMs=0.289, chestTilt=0.326`). `dev48`: **`UV2=3.1815` (all-time best Male!)**, `WER=6.56%`, `z4=-0.4361` (`+0.068` vs `v6_p1`), `650–1100 Hz` aligned to `B_ref` (`-9.17` vs `-9.27 dB`), `350–650 Hz` mud `-2.73 → -3.13 dB`.
  - **Female** (Pareto winner `idx=47`): `propHpHz=73.5, openSkew=1.229, chestTilt=0.181, propWet=0.132`. Restored `0–350 Hz` fundamental by **`+1.85 dB`** (`-7.71 → -5.86`, within `0.76 dB` of real VCTK-48k `-5.10 dB`), cut `650–1100 Hz` hollow excess `-0.79 dB` (`-5.43 → -6.22`), aligned `4k–8k` to `B_ref` (`-16.44` vs `-16.20 dB`). `dev48`: `UV2=2.9136`, `WER=5.63%`, `z4=-0.4174`, `hf_mrd48=1.29`.
- **Formal `RouteA_v6_p2` Scores (`held64` SEALED)**:
  - **Untouched `held16`**: **`UV2=2.9584 (M=3.0950, F=2.8218)`**, **`WER=4.17% (10/240)`** — **NEW ALL-TIME BEST pure-physics `held16` UV2 & WER** (vs `Iter5_turbo 2.8469 / 5.00%`, `Iter4_v5 2.9248 / 5.42%`, `B0 2.7932 / 5.83%`).
  - **`dev16`**: `UV2=3.1211 (M=3.2717, F=2.9705)`, `WER=4.90% (12/245)`.
  - **`dev48`**: `UV2=3.0475 (M=3.1815, F=2.9136)`, `WER=6.11% (36/589)`, `sfm=0.0743`, `z4=-0.4267`, `lp=5.452`, `abs=0.411`, `hf_mrd48=1.383`, `ctc=1.298`.
  - **Live 9-Column HTML Gallery**: updated & verified (`HTTP/2 200` + `RouteA_v6_p2` FLAC `HTTP/2 206`).
- **Native-48kHz 4-Head Judge `disc_v5.pt` (`exp_phys/train_disc_v5.py`, 14 epochs, speaker-disjoint VCTK-48k vs multi-era `B0/Iter1/Iter4/Iter5/v6_p1`)**:
  - Best ep 13: **`val_AUROC=1.0000`** (`mpd=0.994, mrd24=0.956, mrd48=0.984, ssl=1.000`).
  - **Cross-judge honesty catch (`dev48` / `held16`)**: `B_ref (-0.019 / -0.124)` >> `B0 (-0.600 / -0.683)` > **`RouteA_v6_p2 UNSEEN (-0.744 / -0.823, ssl=-1.85 / -1.90)`** > `Iter5 (-0.813 / -0.914)` > `v6_p1 (-0.818)` > `Iter4 (-0.837 / -0.930)` > `Iter1 (held16 -0.984)`.
  - **Takeaway**: `disc_v4.pt` had gone stale on `Iter4/5` static signatures; `disc_v5.pt` exposed that static-tuned arms still carry spectral tells relative to `B0` (`mrd24/mrd48`), yet **`RouteA_v6_p2` (never seen by `disc_v5`) beats every prior calibrated arm (`+0.07..+0.16`, Female `+0.20..+0.23`)**. Keep `disc_v4.pt` FROZEN as unseen audit judge during Phase 4 `P2MotorNet` training with `disc_v5.pt`.
- **AB+BA Dual-Order `dev48` Blind Audits (`RouteA_v6_p2`, unprimed, `d_f10_short` mux fix VERIFIED `video_view_ok=2`)**:
  - **`dev48_s12_v6p2_vs_i4` (`8M+4F`)**: `Slot A=7/24, B=17/24, B-A=+0.167, ties=7/12`. Consistent wins: **`v6_p2=1/12` vs `Iter4_v5=4/12`** (Male `0-3`, Female `1-1`); debiased `ov=3.104 vs 3.229`.
  - **`dev48_s16_v6p2_vs_b0` (`8M+8F`)**: `Slot A=14/32, B=18/32, B-A=+0.094, ties=8/16`. Overall tie **`v6_p2=4/16` vs `B0=4/16`**, debiased `ov=3.20 vs 3.14 (+0.06)`. **Split reveals exact root cause**:
    - **Female (`8F`)**: **`v6_p2` CRUSHED `B0` `3-0` (`5` ties), `ov=3.125 vs 2.875 (+0.250!)`, `timb=2.875 vs 2.688`, `artf=3.219 vs 3.000`**!
    - **Male (`8M`)**: `B0` beat `v6_p2` `4-1` (`3` ties), `ov=3.406 vs 3.281`. **On nearly every Male clip, Astra noted `v6_p2` had sharper articulation but audible *"faint rough/fuzzy/grainy/fluttering/buzzy texture on sustained voiced sounds"*** — matching `disc_v5` (`B0 M=-0.549` vs `v6_p2 M=-0.731`) and caused by dropping `viscHiScale=0.044` & `zipperWedgeMs=0.289` while leaving `sheenScale=1.71` & `voicedNoiseScale=1.70` maxed out.
- **Next Action**: Finish Codex `max` **Phase 3 (`v6ShortChcf`, `v6PhraseQ`, `v6EventPlan`) + Phase 4 (`motor_track_100hz` + `plan_features`)**, build/test/ablate `chimera_v6_p3`, run targeted **6D De-Grain & Smoothness Polish** (`exp_phys/polish_v6_p3_degrain.py`, `disc_v5` objective, locking natural B0 tract lengths), then train Phase 4 `P2MotorNet`!

### 2026-12-25 21:29 UTC — Phase 3 `chimera_v6_p3` (`v6ShortChcf` + 6D De-Grain Polish) + Phase 4 Motor Interface Verified
- **Engine (`chimera_v6_p3`)**: 4 Rust files (`human_voice.rs`, `conformer.rs`, `planner.rs`, `render.rs`). Added Phase 3 switches (`v6ShortChcf`, `v6PhraseQ`, `v6EventPlan`) and Phase 4 pre-phonation interface (12-channel 100 Hz `motor_track_100hz` + 31-dim `plan_features`, zero neural code in Rust).
  - **Smoke-test catch & fix**: guarded all 12 motor channels with `if d[k] != 0.0` so passing an all-zero motor track never clamps baseline values (`zero_diff` went `3.723e-03 → 0.000e+00`).
  - **Verification (Vast)**: `chimera --lib 75/75`, `denormals`, `engine`, `golden_creatures`, `golden_voice`, `chimera-plugin --test core_alloc` (0B heap alloc), `chimera-cli 23/23 + 14/14`. Bit-identical parity vs `chimera_v6_p2`: **`max_abs_diff = 0.000e+00`**. `plan_features`: `(T, 31)`, all finite (`27/31` non-constant). `motor_track_100hz`: `zero_diff = 0.000e+00`, `nonzero_diff = 1.041 / 0.437`, all finite.
- **2×2×2 Phase 3 `dev48` Ablation (`exp_phys/ablate_v6_p3.py`, overlaid on `route_a_v6_p2.json`)**:
  - `S0_Q0_E0` (base): `UV2=3.0473(M=3.184,F=2.910)`, `WER=6.11%(36/589)`, `z5=-0.744`, `z4=-0.427`
  - **`S1_Q0_E0` (`v6ShortChcf=1.0`) WINNER**: **`UV2=3.0907(M=3.233,F=2.949)` (`+0.0434`!)**, `WER=6.11%(36/589)` (zero regression), `z5=-0.743`
  - `S0_Q1_E0` (`v6PhraseQ=1.0`): `UV2=3.0279`, `WER=6.79%(40/589)`, `z5=-0.752` (rejected — hurt M UV2 & WER)
  - `S0_Q0_E1` (`v6EventPlan=1.0`): `UV2=2.9557`, `WER=13.92%(82/589)`, `z5=-0.784`, `ctc=1.707` (rejected — severe regression)
- **6D De-Grain & Smoothness Polish (`exp_phys/polish_v6_p3_degrain.py` → `exp_phys/configs/route_a_v6_p3.json`, natural B0 tract lengths locked, `disc_v5.pt` objective, `disc_v4.pt` post-hoc unseen only)**:
  - **Male (`idx=27`)**: `z_v5` **`-0.735 → -0.6807 (+0.054)`** (all 4 heads improved: `mpd -0.77→-0.75, m24 -0.15→-0.12, m48 -0.45→-0.40, ssl -1.87→-1.85`), `ltas` vs VCTK-48k **`2.63 → 2.314 dB`**, `UV2=3.2095`, `WER=6.56%(20/305)`, `audit_z4=-0.4925`. Key shift: `sheenScale 1.71→1.415, voicedNoiseScale 1.70→1.308, viscHiScale 0.044→0.206, chestTilt 0.33→0.55`.
  - **Female (`idx=33`)**: `z_v5` **`-0.750 → -0.7295 (+0.020)`**, **`WER=5.63% → 4.93%(14/284)` (all-time best Female `dev48` WER!)**, `ltas` **`1.82 → 1.763 dB`**, `UV2=2.9351`, `audit_z4=-0.4622`. Key shift: `sheenScale 0.57→0.15, viscHiScale 0.38→0.227, zipperWedgeMs 0.39→0.46, openSkew 1.23→1.003`.
  - **Pooled `dev48` `RouteA_v6_p3`**: **`z_v5=-0.7051` (`+0.039` vs `v6_p2`, `+0.108` vs `Iter5`, `+0.132` vs `Iter4`)**, **`UV2=3.0723`**, **`WER=5.77%(34/589)`** (tied best pure-physics `dev48` WER!).
- **HTML Gallery**: decluttered to 4 core columns (`B0, Iter4_v5, v6_p2, B_ref`), stripped all old `Loss/GAN/MPD/P2V` metrics (`UV2 + WER` only).
- **Next Action**: Commit & push Phase 3 + Phase 4 Rust/tooling, then launch **Phase 4 `P2MotorNet`** (`exp_phys/train_p2_motor.py`, 4×3090, 3 rounds Real-FDTD-Verified Surrogate Teacher + Hybrid Policy + DAgger on strictly disjoint `train240`; `disc_v4.pt` frozen unseen audit, `held64` SEALED).

### 2026-12-25 22:57 UTC — Phase 4 `P2MotorNet` (100% Pre-Phonation 100 Hz Glottal Controller) + 3× AB+BA `dev48` Blind Audits
- **Training (`exp_phys/train_p2_motor.py`, 4×3090, `51m39s`, `train240` strictly 0-overlap, `501,260` params)**:
  - Offline sequence surrogate held-out `Spearman rho`: **`+0.189 (R1) → +0.544 (R2) → +0.628 (R3)`**.
  - Teacher real-FDTD reward: **`237/240`** improved with 0 WER regression (`+0.349 → +0.442 → +0.517`).
  - Channel-group ablation (`ablation_channels.json`): tongue/lip/jaw/velum (`ch 6..11`) drove `WER 9.3–44.8%` at `α≥0.35`, while **glottal-only (`ch 0..5`: `d_f0_st, d_breath, d_oq, d_sharp, d_asym, d_asp`)** at `a=1.00` kept articulation clean and jumped both judges sharply. Predicted `a=1.0` channel means: `d_f0_st=+1.234 st, d_breath=-0.133, d_oq=+0.059, d_sharp=-0.088, d_asym=-0.018, d_asp=+0.120`.
- **Cross-Judge Formal Summary (`held64` 100% SEALED; `disc_v4.pt` FROZEN unseen audit)**:
  - **`held16`**:
    - `B0_pure_fdtd`: `UV2=2.7932, WER=5.83%, z5=-0.6830 (M=-0.538, F=-0.828), z4=-0.7122`
    - `RouteA_Iter4_v5`: `UV2=2.9248, WER=5.42%, z5=-0.9300 (M=-0.726, F=-1.134), z4=-0.3943`
    - `RouteA_v6_p2`: `UV2=2.9584, WER=4.17%, z5=-0.8232 (M=-0.714, F=-0.932), z4=-0.5075`
    - `RouteA_v6_p3`: `UV2=2.9541, WER=4.17%, z5=-0.7869 (M=-0.657, F=-0.917), z4=-0.5525`
    - **`RouteA_v6_p4_P2` (glottal 0–5, `a=1.00`)**: `UV2=2.8942 (M=3.1035, F=2.6848), WER=5.00%, z5=-0.6842 (M=-0.651, F=-0.718!), z4=-0.4070 (M=-0.521, F=-0.293!)` — **`+0.246 z5` vs `Iter4`, `+0.103 z5 / +0.146 z4` vs `v6_p3`, `+0.305 z4` vs `B0`!**
  - **`dev48`**:
    - `B0_pure_fdtd`: `UV2=2.7610, WER=10.02%, z5=-0.6001 (M=-0.549, F=-0.651), z4=-0.6140`
    - `RouteA_Iter4_v5`: `UV2=2.9400, WER=5.94%, z5=-0.8368 (M=-0.732, F=-0.941), z4=-0.3166`
    - `RouteA_v6_p3`: `UV2=3.0719 (M=3.2060, F=2.9378), WER=5.77%, z5=-0.7051 (M=-0.681, F=-0.730), z4=-0.4774`
    - **`RouteA_v6_p4_P2`**: `UV2=3.0136 (M=3.1269, F=2.9003), WER=6.96%, z5=-0.6076 (M=-0.660, F=-0.555!), z4=-0.3312 (M=-0.481, F=-0.182!)` — Female beats `B0` Female on `z5` by `+0.096`!
- **3× AB+BA Dual-Order `dev48` Blind Audits (`8M+8F`, unprimed)**:
  - **`dev48_s16_v6p4_vs_b0`** (`Slot B-A=+0.047, ties=5/16`): **`RouteA_v6_p4_P2` CRUSHED `B0` `9–2`**, `ov=3.14 vs 2.94 (+0.20, timb +0.23, artf +0.27)`! **Female `6–0` (`ov 3.031 vs 2.656, +0.375!`), Male `3–2` (`ov 3.250 vs 3.219`)** — completely overturned `v6_p2`'s `1–4` Male loss to `B0`!
  - **`dev48_s16_v6p4_vs_v6p3`** (`Slot B-A=+0.172, ties=12/16`): **`RouteA_v6_p4_P2` edged `v6_p3` `3–1`** (`ov 3.12 vs 3.17`). **Female `3–1` (`timb 2.812 vs 2.688`), Male `0–0` (`8` ties, `ov 3.125 vs 3.312`)**.
  - **`dev48_s16_v6p4_vs_i4`** (`Slot B-A=+0.047, ties=10/16`): **DEAD TIE `3–3` (`ov 3.14 vs 3.16`)** (vs `v6_p2`'s `1–4` loss!). **Female `2–1` (`ov 3.062 vs 3.000`), Male `1–2` (`ov 3.219 vs 3.312`, narrowing `v6_p2`'s `0–3` loss without `Iter4`'s deep/muddy `+10%` tract elongation)**.
- **Clean 5-Column HTML Gallery**: live at `https://protest-nuclear-empirical-june.trycloudflare.com` (`UV2 + WER` only, zero old `Loss/GAN`).
- **Takeaway / Open Opportunity**: `P2MotorNet (glottal 0–5)` was a **huge win on Female** (`6–0` vs `B0`, `3–1` vs `v6_p3`, `2–1` vs `Iter4`, `z5 +0.199` on `held16`!), whereas on Male `v6_p3` (`ov 3.312`) + slight residual `P2` flutter left `1–2` vs `Iter4`. Handing back to planning model to decide whether to run a clean Male-vs-Female hybrid / dedicated `glottal-only` `P2MotorNet v2` + `v6_p3` blind check!

### 2026-12-26 02:03 UTC — `v6_p3` Blind Validation, `P2MotorNetV2` Failure Diagnosis, `LP6` Ablation, & `P2MotorNetV3` (Physiological LP Glottal Control)
- **Red-Line Check**: **`held64` remained 100% SEALED** (0 renders, 0 scores); **`disc_v4.pt` remained 100% FROZEN** (unseen audit only); 100% pure FDTD (`disable_cavity=true`, zero neural at/after phonation).
- **Static Zero-Neural Winner `RouteA_v6_p3` AB+BA Dual-Order `dev48` Blind Audits (`8M+8F`, unprimed)**:
  - **`dev48_s16_v6p3_vs_i4`** (`Slot B-A=+0.219, ties=10/16`): **`RouteA_v6_p3` BEAT `RouteA_Iter4_v5` `4–2`** (`M 2–1 [ov 3.188 vs 3.125, timb 3.094 vs 3.000]`, `F 2–1 [ov 2.969 vs 2.906]`, overall `ov 3.078 vs 3.016`).
  - **`dev48_s16_v6p3_vs_b0`** (`Slot B-A=+0.000, A=17/32 B=15/32, ties=7/16`): **`RouteA_v6_p3` BEAT `B0_pure_fdtd` `6–3`** (`ov 3.11 vs 2.98, +0.13`, ALL 5 dims > B0; **`F 4–0 [ov 3.031 vs 2.781, +0.250]`**, `M 2–3 [ov 3.188 vs 3.188]`).
- **`P2MotorNetV2` (7-ch incl. `d_epi`, 2-pass binomial smoothing, REJECTED after blind tests)**:
  - Objective scores looked great (`train280`, `R3 rho=+0.640`, `280/280`, `held16 WER=3.75%`, `dev16 WER=3.67%`, `dev48 z5=-0.6146`), **but AB+BA blind audits exposed severe regression**:
    - `dev48_s16_v6p4v2_vs_i4` (`B-A=+0.188, ties=8/16`): **1–7 LOSS** (`M 0–4, F 1–3`, `ov 3.02 vs 3.17`).
    - `dev48_s16_v6p4v2_vs_b0` (`B-A=-0.219, ties=7/16`): **3–6 LOSS** (`M 1–5, F 2–1`, `ov 2.88 vs 2.97`).
    - `dev48_s16_v6p4v2_vs_v6p4` (`B-A=+0.109, ties=9/16`): **3–4 LOSS** (`M 1–3, F 2–1`, `ov 3.06 vs 3.11`).
  - **Proven Root Cause**: 2-pass `[0.25, 0.5, 0.25]` + `SurrogateNetV2` `max_h` pooling + `hybrid_v2 (huber_w=0.18)` + `d_epi` (ch 10) let `P2v2` pump **3×–7× faster 10–35 Hz wobble (`|du|/std = 0.20–0.25` vs `P2v1 0.10–0.15`)** to game `disc_v5`'s `MPD` head, inflating waveform `am_flutter(10-35Hz)` to worst-of-all-arms (`M 0.1313 vs v6_p3 0.1210`, `F 0.0898 vs v6_p3 0.0824`) and inverting Female `d_breath` (`-0.138 → +0.051`) / `d_asp` (`+0.120 → -0.027`).
- **`ablate_p2_smooth.py` (`dev48` LP6 & Channel Ablation, 536.7s)**:
  - `P2v1_lp6_g05_a1.00`: `du/s 0.129 → 0.067`, `ALL UV2 3.015 → 3.038`, **`M WER 6.88% → 5.25%`**, `flut 0.1017` (< `v6_p3 0.1023`), `z5=-0.607`.
  - `P2v1_lp6_g15_a1.00` (no F0): **`M UV2 3.247`**, `z5 -0.622`, `WER 6.23%`, but `ALL z4 -0.523`.
  - `P2v2_lp6_g05` (no `d_epi` + LP6): recovered `dev48 UV2 2.986 → 3.050 (+0.064)` and eliminated flutter spike.
- **`P2MotorNetV3` (`exp_phys/train_p2_motor_v3.py`, 4×3090, `55m26s`, `train280` 0-overlap, 502,808 params)**:
  - Fixes: strictly 6 glottal channels `[0..5]` (zero `d_epi`, zero `ch 6..11`), gender-specific clamps (`M F0 ±0.75 st`, `F F0 ±1.35 st`), **two-stage differentiable Gaussian LP (`sigma=4.5`, eff `63.6 ms`)**, `SurrogateNetV3` `mean+std` pooling, `am_flutter` penalty (`-10.0`), `UV2 +1.35 / WER -14.0`, strong teacher anchoring (`huber_w=0.45`).
  - Rounds: `R1 rho=+0.393 (270/280)` → **`R2 rho=+0.644 (M=+0.634, F=+0.656, 276/280)`** → `R3 rho=+0.625 (279/280, rew=+0.590)`. Best ckpt: **`r2_hyb_med (alpha_m=0.75, alpha_f=1.25)`**. Track smoothness verified on `dev48`: **`M |du|/std=0.058–0.070`, `F 0.036–0.083`, `ch 6..11 = 0`**.
  - **Formal `RouteA_v6_p4_P2v3` Cross-Judge Metrics (`held64` SEALED)**:
    - **`held16`**: **`WER=3.33% (8/240; M=4.03%, F=2.59%)` — NEW ALL-TIME BEST pure-physics `held16` WER!** (`-2.50 pp` vs `B0 5.83%`, `-2.09 pp` vs `Iter4 5.42%`, `-1.67 pp` vs `P2v1 5.00%`, `-0.84 pp` vs `v6_p3 4.17%`), `UV2=2.9528 (M=3.1274 BEST, F=2.7781)`, `z5=-0.6900 (M=-0.6430, F=-0.7370)`, **`z4_unseen=-0.3731` (ALL-TIME BEST `held16 z4`, beating `Iter4 -0.3943`, `P2v1 -0.4070`, `v6_p3 -0.5525`, `B0 -0.7122`)**.
    - **`dev16`**: `UV2=3.1095 (M=3.1958, F=3.0232)`, `WER=4.08% (10/245)`, `z5=-0.5460`, `z4_unseen=-0.3936`.
    - **`dev48`**: `UV2=3.0661 (M=3.1608, F=2.9713)`, `WER=6.28% (37/589)`, `z5=-0.6198 (M=-0.6610, F=-0.5786)`, **`z4_unseen=-0.3151 (M=-0.5163, F=-0.1138)` ALL-TIME BEST**, **`am_flutter=0.10197` (< `v6_p3 0.1023`)**.
- **4× AB+BA Dual-Order `dev48` Blind Audits (`RouteA_v6_p4_P2v3`, `8M+8F`, unprimed)**:
  - **`dev48_s16_v6p4v3_vs_b0`** (`B-A=-0.109, ties=8/16`): **`P2v3` BEAT `B0` `5–3`** (`ov 2.98 vs 2.91`, ALL 5 dims > B0; **`F 3–0 [ov 2.906 vs 2.688]`**, `M 2–3 [ov 3.062 vs 3.125]`). Flipped `P2v2`'s `3–6` loss!
  - **`dev48_s16_v6p4v3_vs_i4`** (`B-A=+0.156, ties=12/16`): **`1–3` vs `Iter4_v5`** (`ov 3.09 vs 3.16`, `artf 3.17 vs 3.20`, `int 4.33 vs 4.34`; `M 0–1 [7 ties]`, `F 1–2 [5 ties]`). Recovered massively from `P2v2`'s `1–7`.
  - **`dev48_s16_v6p4v3_vs_v6p3`** (`B-A=+0.203, ties=10/16`): **`3–3` TIE** (`M 1–1, F 2–2`, `ov 3.06 vs 3.17`).
  - **`dev48_s16_v6p4v3_vs_v6p4`** (`B-A=+0.203, ties=13/16`): **`1–2` vs `P2v1`** (`M 0–2 [6 ties, ov 3.219 vs 3.344], F 1–0 [7 ties, ov 3.062 vs 3.031]`, overall `ov 3.14 vs 3.19`). Promoted `RouteA_v6_p4_P2v3` to Column 4 per pre-registered tie/margin-≤1 rule (`held16 WER 3.33% vs 5.00%`, `UV2 2.953 vs 2.894`, `dev48 UV2 3.066 vs 3.014`, `z4 -0.373 vs -0.407`).
- **Clean 5-Column HTML Gallery (`UV2 + WER` only, zero old `Loss/GAN`)**: `B0_pure_fdtd, RouteA_Iter4_v5, RouteA_v6_p3, RouteA_v6_p4_P2v3, B_ref_chcv0008` live at `https://protest-nuclear-empirical-june.trycloudflare.com`.
- **Next-Stage Bottleneck (Consistent Across ALL Blind Audits)**: Across every pure-physics arm (`B0, Iter4, v6_p3, P2v1, P2v3`), Astra repeatedly flagged **pre-phonation prosody/rhythm (`prosody-en.chcf` + planner timing: *"segmented/mechanical rhythm, limited melodic variation"*)** and residual synthetic vowel resonance as the dominant gap vs `B_ref` (`UV2 3.495, WER 0.42%`). Recommended next options after user's morning audition: (1) unlock `held64` once for formal final eval, (2) upgrade pre-phonation prosody/rhythm (`prosody-en.chcf` + planner timing/duration/pitch contour modeling, still 100% pure FDTD at/after phonation).

### 2026-12-26 06:35 UTC — Formal `held64` Unlock (6-Arm Objective + 3× AB+BA Blind), `VCTK-48k` Gap Audit, & `dev48` F0/Rate/Flutter Sweep
- **`held64` Formal 6-Arm Cross-Judge Evaluation (`32M + 32F = 64` completely unseen, `835` words, `disable_cavity=true` on all `RouteA/B0`)**:
  - `B0_pure_fdtd`: `UV2=2.8077 (M=3.046, F=2.570)`, `WER=6.71% (56/835 | M=6.21%, F=7.25%)`, `z5=-0.6338`, `z4_unseen=-0.5841`, `flut=0.10566`.
  - `RouteA_Iter4_v5`: `UV2=2.9094 (M=2.878, F=2.941)`, `WER=8.62% (72/835 | M=9.88%, F=7.25%)`, `z5=-0.8747`, `z4_unseen=-0.2947`, `flut=0.09874`.
  - `RouteA_v6_p3`: `UV2=3.0240 (M=3.101, F=2.947)`, `WER=7.31% (61/835 | M=6.67%, F=8.00%)`, `z5=-0.7316`, `z4_unseen=-0.4516`, `flut=0.10031`.
  - `RouteA_v6_p4_P2` (`v1`): `UV2=2.9936 (M=3.137, F=2.850)`, `WER=7.19% (60/835 | M=6.90%, F=7.50%)`, `z5=-0.6485`, `z4_unseen=-0.3071`, `flut=0.09877`.
  - **`RouteA_v6_p4_P2v3`**: **`UV2=3.0492 (M=3.139, F=2.959)` BEST**, `WER=7.66% (64/835 | M=6.44%, F=9.00%)`, `z5=-0.6590 (mpd=-0.82, m24=-0.30, m48=-0.64, ssl=-0.88)`, **`z4_unseen=-0.2948` BEST**, **`flut=0.09842` LOWEST pure-FDTD**.
  - `B_ref_chcv0008` (red-line ref): `UV2=3.4782 (M=3.508, F=3.448)`, `WER=1.92% (16/835)`, `z5=-0.1288 (mpd=-0.33, m24=-0.56, m48=-0.16, ssl=+0.53)`, `z4_unseen=+0.5036`, **`flut=0.06573`**.
  - **WER regression root cause on `held64`**: `exclamation` (`7.1% → 1.0%/3.1%`) & `nasals_liquids` (`17.2% → 6.9%/10.3%`) improved, while **`stops_plosives` (`10.3% → 11.1%/13.7%`)** and **`sibilant_dense` (`9.5% → 12.4%`)** regressed (`B_ref 0.9%/1.0%`) due to reduced Female `teethNoiseScale=0.75 / constrictionNoiseScale=0.69 / sheenScale=0.15` plus `P2v3` `d_breath=+0.18, d_sharp=-0.15`.
- **3× AB+BA Dual-Order `held64` Blind Audits (`8M+8F`, all 9 categories, unprimed)**:
  - **`held64_s16_v6p3_vs_b0`** (`B-A=+0.094, ties=8/16`): **`4–4` TIE** (`ov 3.03 vs 3.03`) — **Female `4–0` (`ov 2.812 vs 2.656`)**, **Male `0–4` (`ov 3.250 vs 3.406`)**.
  - **`held64_s16_v6p4v3_vs_b0`** (`B-A=-0.016, ties=6/16`): **`5–5` TIE** (`ov 2.89 vs 2.94`) — **Female `5–0` (`ov 2.750 vs 2.500`)**, **Male `0–5` (`ov 3.031 vs 3.375`)**.
  - **`held64_s16_v6p4v3_vs_v6p3`** (`B-A=+0.234, ties=10/16`): **`5–1` WIN** (`ov 2.98 vs 2.91`) — **Male `2–1`**, **Female `3–0`**.
  - **Takeaway**: `v6_p3 / P2v3` Male carried excessive voiced grainy buzz (`sheenScale=1.41, voicedNoiseScale=1.31, zipperWedgeMs=0.28`) compared to smoother `B0` Male. Next calibration MUST anchor Male smoothness on `B0`.
- **200-Clip `VCTK-48k` Real-vs-FDTD Gap Audit (`100M+100F`, 98 speakers, `exp_phys/runs/prephonation_gap_audit.json`)**:
  - **MAJOR LEAK FOUND (`crates/chimera-cli/src/render.rs:571`)**: `text_f0()` hardcodes **`M=84.5 Hz, F=168.0 Hz`** (-3.4 to -4.5 st below real `VCTK-48k` **`M=111 Hz, F=204 Hz`** and `B_ref` **`M=111 Hz, F=191 Hz`**; `v6_p3` sat at `91 / 162 Hz`).
  - **Silent Override Leak**: `has_full_prosody=true` in `conformer.rs` makes `f0Gain`, `postAcGain`, `slopeGain`, `aDurZm`, `aDurSon` exact no-ops (`dev48` probe bit-identical).
  - **Rate/Dynamics Gap**: `v6_p3/P2v3` duration `0.78× (M) / 0.69× (F)` vs Real VCTK (`pause share 5.7–9.2%` vs `25–26%`), `rms_p90_p10_db` `14.6–15.9 dB` vs Real `18.5 dB`. Notably, on 100 real VCTK Male texts, **`P2v3` Male `WER=2.86%` matched real VCTK Male (`2.86%`)**.
- **`dev48` Controlled F0/Rate/Burst/`am_flutter` Sweep (`exp_phys/runs/f0_wer_fix_dev48.json`)**:
  - **`F=204 Hz` (`f0_vctk`)**: `UV2 2.938 → 2.971`, **`z5 -0.729 → -0.394 (+0.335)`**, **`z4 -0.462 → +0.251 (+0.713)`**, `flut 0.0972 → 0.0938`, `WER 4.93% → 5.28%` (note: partially reflects `disc_v5/v4` never seeing `111/204 Hz` pure-FDTD fakes → motivating `disc_v6.pt`!).
  - **`rate=0.88`**: `stops+sibilant WER 12.2% → 9.5% (-2.7 pp)`, `M WER 6.56% → 5.90%`.
  - **`am_flutter` ablation**: `all_noise=0` cut flutter `0.1043 → 0.0924` (`M 0.0997 → 0.0838`), remaining excess linked to abrupt segment gating.
- **Next Active Steps**: Training refreshed 11-era `disc_v6.pt` (`exp_phys/train_disc_v6.py`, incl. `P2v2` flutter negatives + `111/204 Hz` fakes), awaiting Codex `max` full-pipeline leak & 6-equation physics audit (`task-3084`), then launching `chimera_v7` physics upgrades + leak fixes + GPU differentiable FDTD prototype.


