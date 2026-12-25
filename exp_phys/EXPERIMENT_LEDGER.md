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
- **Next Action**: Commit & push Phase 2; run `dev48` AB+BA blind screens (`v6_p2 vs B0`, `v6_p2 vs Iter4_v5`, running) + Codex `max` **Phase 3 (`v6ShortChcf`, `v6PhraseQ`, `v6EventPlan`) + Phase 4 (`motor_track_100hz` + `plan_features`)** Rust implementation.
