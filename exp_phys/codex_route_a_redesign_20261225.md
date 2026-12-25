# Universal Throat Route A — `chimera_v6` engineering redesign

**Decision: retain `RouteA_Iter4_v5` as the perceptual incumbent, finish Track 11/12, then retire unrestricted 69D/73D static optimization.** The next substantial gain should come from changing how the physical instrument behaves over time.

My highest-priority investment is a better kinematic glottal source, followed by event-based motor planning, conservative tract acoustics and dynamic upstream control. Keep the two-mass oscillator as a separately qualified research path.

All recommendations preserve `disable_cavity: true`, pure physical waveform generation and zero neural processing from phonation onward.

## A. What the experiments actually established

### A1. Genuine progress, with substantial artifact substitution

| Arm | Engineering assessment |
|---|---|
| `B0` | Intelligible physical synthesis with conspicuous synthetic excitation and coloration. |
| `Iter1` | Modest improvement. Best UV2, lowest HF error, only 4/8 preferences over B0. The smoother sound sacrifices some texture. |
| `Iter2_perc` | Better reference reconstruction. No independent listening evidence establishes a perceptual improvement. |
| `Iter2_v2gan` | Genuine progress in articulation and timbre. Best WER and 5/8 preferences over B0 despite poor UV2. |
| `Iter3_v3ssl` | Clear objective exploitation. Excellent old discriminator scores coexist with deteriorating female UV2 and male intelligibility. No blind verdict available. |
| **`Iter4_v5`** | **Strongest current perceptual candidate.** Better naturalness, timbre and artifact freedom, with unresolved high-frequency distortion and source regularity. |

The most informative result is the **composition of Iter4's improvement** over B0.

- Overall quality increased **2.81 → 3.38**.
- Artifact freedom increased **2.75 → 3.50**.
- Naturalness increased **2.69 → 3.12**.
- Intelligibility remained **4.12 → 4.12**.
- The separate CHCV reference evaluation remains far ahead at 4.67 overall.

I also checked the individual rankings in `exp_phys/astra/held16_4way_b0_i1_i2_i4.json`. Iter4 beat Iter1 **6/8** and Iter2 **5/8**. Against Iter2, it won **all four sibilant/stop cases and only one of four conversational/prose cases**.

That is evidence of a real consonant-quality improvement. The evidence for a substantial improvement in sustained natural voicing is considerably weaker.

**Statistical restraint matters.** Seven wins in eight comparisons gives a two-sided exact sign-test \(p=0.0703\), before accounting for model selection. Four male wins are encouraging, with considerable uncertainty.

The judge is also a multimodal model, and `astra_blind_eval.py:183–199` explicitly supplies examples of buzzy voicing, hollow resonance, narrow formants and stiff endings. The rankings are useful independent evidence. The repeated diagnoses deserve physical verification before accepting their precise frequencies or causes.

### A2. Why the judges disagree

| Judge | What it actually observes | Failure mode here |
|---|---|---|
| UTMOSv2 | 16 kHz speech-quality prediction, deterministic crops | Cannot directly observe 8–22 kHz. Distribution-dependent preferences for voicing, spectral smoothness and recording characteristics. |
| `disc_v2` | 24 kHz MPD and magnitude MRD | Rewards familiar periodic and spectral textures. Vulnerable to narrow distribution shortcuts. |
| `disc_v4` | More diverse real data, MPD, complex MRD and 16 kHz WavLM head | Better coverage of phase, articulation and recording diversity. Still blind above 12 kHz and directly optimized by Iter4. |
| `perc_loss`, EnCodec, CTC | Similarity to a particular synthesized reference | Penalize legitimate alternative timing, excitation and realization. |
| Astra | Whole-utterance relative preference | Small sample, prompt sensitivity, presentation order and AAC transport. |

Sources include `exp_phys/gan_discriminator.py:41–42,210–232,354–442`, `fast_gpu_scorer.py:92–110,203–216` and the stage-3 audit §4.

One numerical correction: male `disc_v2` **improved** from −1.085 to −1.035. Its pooled score deteriorated from −0.932 to −1.000.

**The body-specific discrepancy is physically plausible.**

- Male Iter4 recovered SFM from .0730 to .0812, close to .0835 in the reference. More textured excitation and stronger consonants can improve relative preference while hurting a learned quality predictor.
- Female Iter4 substantially restored previously suppressed mid/high-frequency energy, helping UV2. Female SFM nevertheless fell to .0546 against .1109 in the reference. Her periodicity problem remains severe.
- Iter3 demonstrates the danger directly. The ledger records female MPD reaching +2.03 while SSL remained −0.810. One head effectively purchased improvements in the aggregate score.
- Iter4's female 8–16 kHz energy is still **3.11 dB below** the reference. The increase in `hf_mrd48` cannot establish uniform HF excess. Investigate excessive individual peaks, 16–22 kHz energy, temporal mismatch and spectral shape separately.

`codec_scorer.py:92–107` computes relative spectral convergence plus log-magnitude error in two bands. Its score is neither signed energy error nor a dB measurement.

**Verdict:** use UV2 as a warning signal, WER as a constraint, discriminators as complementary diagnostics and blinded preference as the release criterion.

---

## B. Exact defect-to-code mapping

Paths below are relative to `crates/chimera/src/`. I checked the current source against all three supplied audits. Several earlier audit findings have already been repaired.

### B1. Periodic, buzzy glottal voicing

| Location | Mechanism | Classification |
|---|---|---|
| `sources/glottis.rs:351–425,479–685,692–736` | Prescribed phase oscillator with four cached zipper slices, deterministic opening and closing functions, pressure gating and cycle perturbations. | Source-model limitation |
| `sources/glottis.rs:403–405,470,641–653,734` | Posterior leakage remains inside the pulse multiplied by `cycle_amp`. Changes in shimmer and cached leakage change the nominally static gap at cycle boundaries. | **Equation/continuity defect** |
| `sources/glottis.rs:360,499,648–649` | Phase advances using perturbed period, while millisecond closure parameters convert using unperturbed `f0_ref`. | Timing inconsistency |
| `voice/human_voice.rs:744–754,1715–1731,1795–1828,2642–2780` | Body-dependent OQ, pressure response, tail effects, sonorant shading and neural source residuals accumulate through multiple control paths. | Wiring and calibration |
| `voice/human_voice.rs:2794–2826`, `airway/network.rs:2389–2455` | Empirical sheen and aspiration gains follow voicing, flow proxies and common onset/tail envelopes. | Noise-model limitation |

The engine already has substantial stochastic machinery, including 48 ms correlated perturbations, pressure-dependent modulation, return jitter and source drift. Simply increasing jitter risks producing flutter over the same artificial pulse.

**The most revealing calculation from the actual Iter4 profiles** is nominal OQ at speaking effort, before dynamic corrections.

\[
OQ_0=0.78-0.36T+OP_\text{body}+OP_\text{bias}+OQ_\text{offset}
\]

| | Male | Female |
|---|---:|---:|
| Iter4 nominal OQ | **0.553** | **0.865** |
| `openSkew` | 1.129 | 1.736 |
| `returnFilletMs` | .0664 | .0439 |
| `oqDyn` | 1.489 | .403 |

The female source combines a very long open phase with a strongly reshaped opening and short closure fillet. High-F0 corrections and source spans further modify it. Measure the resulting flow pulse and OQ saturation distribution before assigning blame to any individual parameter.

The stage-2 audit's original high-OQ rebound discontinuity has been addressed in the current `glottis.rs:669–683,722–728,867–883`. The separate leakage problem remains.

### B2. Hollow / nasal / tubular 400–800 Hz resonance

| Location | Mechanism | Classification |
|---|---|---|
| `anatomy/human.rs:1343–1417` | Eight-point harmonic-mean area plus minimum aperture. | Geometry approximation |
| `airway/network.rs:1838–1884,1997–2011` | Harmonic area drives both series inertance and stored volume/compliance. | **Physical discretization defect** |
| `airway/network.rs:1847–1905,2188–2218` | Moving-volume injection is gated, redistributed using partially updated neighbors, potentially discarded, then low-pass filtered. Closed-cell pressure relaxation is heuristic. | **Conservation defect** |
| `voice/human_airway.rs:978–1001`, `airway/network.rs:2115–2169` | Wall and mucosal oscillators influence resonant bandwidth, absorption and radiated wall flow. | Calibration and coupling |
| `voice/human_voice.rs:507–536,561–583` | Torso shelf, mid peaking filter and delayed reflection paths can reinforce low-mid coloration. | Static propagation tuning |

**Investigate the propagation filter immediately.** The selected Iter4 configurations contain the following unusually relevant values.

| Parameter | Male | Female |
|---|---:|---:|
| `mucosaHz` | 685 Hz | 485 Hz |
| `propMidHz` | 726 Hz | 522 Hz |
| Effective mid-filter gain, including chest tilt | +0.32 dB | **+2.53 dB** |
| Reflection wet coefficient | .239 | .220 |

These frequencies fall directly inside the reported defect region. The mucosal branch is absorptive and its effect must be measured independently. The female propagation peak is an explicit reinforcement.

Run separate dry-output, neutral-mid, wall-radiation and mucosal ablations before attributing the coloration entirely to FDTD geometry.

Also distinguish genuine vowel F1 from a stationary unwanted resonance. A blanket 400–800 Hz suppression would damage speech identity.

### B3. Detached sibilants and exaggerated releases

- `voice/human_airway.rs:1549–1689` selects the narrowest constriction, rounds injection locations, applies slit compensation and introduces an explicitly female alveolar branch.
- `human_airway.rs:1679–1749` switches alveolar behavior at hard geometry thresholds. Constriction gain changes to 20%, the teeth source can jump one cell, HP becomes 3.4 kHz and gain receives a 1.65× factor.
- `airway/network.rs:1706–1728` preserves filter state only when `(src,fwd)` matches. A moving constriction can consequently lose its turbulence history.
- `network.rs:2457–2523` combines Reynolds-based amplitude with a smoothed positive \(\Delta pU\) gate. The injection has no enforced acoustic-work bound.
- `human_airway.rs:1444–1463,1655–1666,1740` arms a release envelope using oral closure and glottal abduction. The 18 ms transient can multiply constriction gain by **3×**.

This is a combination of discrete source placement, empirical spectral shaping and an inadequately constrained energy model.

The weak `/g/` has a different likely cause. The strong burst mechanism requires abduction, whereas `/g/` uses voiced-stop cavity gestures in `phonetics/planner.rs:1803–1850,2535–2538,3792–3820`. Inspect velar seal, pressure accumulation and release timing in `/gl/` before adding burst gain.

### B4. Rigid phrasing, final nasals and decay

| Location | Actual behavior |
|---|---|
| `phonetics/conformer.rs:1441–1478` | ≤3 words bypass the neural refinement path. Duration refinement further requires three vowels. |
| `conformer.rs:1595,1829,1874,2000–2021` | Global question handling and minimum-vowel conditions disable portions of F0, breath and source control. |
| `conformer.rs:1579,3372–3442` | Neural duration warp modifies existing gesture times and ramps. `release_hold` is not correspondingly reconstructed. |
| `conformer.rs:1921–1960,2151–2152` | Sonorant articulation is disabled by default. The neural velum residual remains unused. |
| `phonetics/planner.rs:2251–2280,2628–2652` | Rule-based velum timing, fixed anticipation and limited spoken phrase-end breath support. |
| `voice/human_voice.rs:2301–2315,2565–2628` | Breath gestures define one overall phrase envelope. Female-specific pressure decay, breath smoothing and effort use partially different pressure signals. |

Another important inconsistency is that the V5 statement-end breath multiplier defaults to **1.18** over the final 260 ms, while the female physical pressure path separately reduces pressure by up to 9%.

`NASAL_PRESSURE_CUT` currently equals zero. It should be excluded from causal explanations of compressed final nasals.

The five enabled V5 fixes address specific earlier defects. They leave this broader timing architecture intact. `votFix` is a separate optional switch and is absent from Iter4's five enabled fixes.

---

## C. `chimera_v6` redesign, ranked by expected listening ROI

| Rank | Intervention | Expected leverage | Risk |
|---:|---|---|---|
| 1 | Continuous, pressure-conditioned kinematic glottis | Very high, affects nearly every voiced frame | Medium |
| 2 | Final-duration event planning and respiratory control | Very high, affects whole-utterance naturalness | Medium |
| 3 | Conservative tract geometry and low-mid calibration | High, affects vowel identity and transitions | Medium–high |
| 4 | Energy-constrained moving jet and releases | High, especially consonant realism | Medium |
| 5 | Radiation and unified material losses | Medium–high | Medium–high |
| 6 | Fully coupled two-mass oscillator | Potentially very high, uncertain near-term return | High |

The ranking is my engineering judgment. Existing evidence cannot quantify the human preference contribution of these interventions independently.

### C1. Build `GlottisV6` first

Retain the four-slice zipper, prescribed pitch accuracy and current pressure-feedback mechanism.

**Separate three physical components.**

\[
A_g(t)=A_{\rm abduction}(t)+A_{\rm gap}(t)+A_{\rm vibrating}(t).
\]

1. Give posterior leakage an independent, smooth, nonnegative physical area state. Apply shimmer exclusively to vibrating excursion. Respect full glottal closure.
2. Make each opening, contact, return and rebound segment continuous in area and first derivative at joins. Preserve steep, finite closure velocity. Convert physical times using the realized cycle period.
3. Replace independently adjustable cycle noise with a correlated stochastic motor state controlling period, excursion, contact duration, return asymmetry and mucosal delay.
4. Condition covariance on transglottal pressure, pressure derivative, adduction, F0, onset and release. Preserve existing correlated perturbation as the starting implementation.
5. Model asymmetric left/right or anterior/posterior timing variation with bounded, correlated delays. Avoid persistent alternating-cycle effects unless the motor state actually supports subharmonic phonation.
6. Couple aspiration to gap/open-flow dissipation with separate low and upper turbulence bands. Remove the ability to purchase lower HNR through indiscriminate hiss.

Use measured distributions of period variation, shimmer, CPP, HNR, H1*–H2*, maximum flow-declination rate and normalized cycle-to-cycle waveform differences. Stratify by F0 and phonation context.

The primary target is **natural variation in individual closure events while preserving a stable intended pitch**.

### C2. Two-mass FSI — qualify separately

The current oscillator already receives real instantaneous FDTD transglottal pressure through `human_voice.rs:2440–2446`. It is partially coupled today.

The remaining shortcomings are consequential.

| Current source | Required change |
|---|---|
| `two_mass.rs:330–341` clamps pressure and rescales mechanical time using a pitch table | Calibrate mechanical stiffness and adduction against body size and pressure. Preserve signed pressure physics through a consistent flow model. |
| `:415–422` abruptly sets aerodynamic force to zero at aperture cutoff | Compute continuous pressure loading on the exposed fold surfaces through contact and separation. |
| `:423–429` injects velocity-aligned onset energy | Remove the sustained onset kick. Use a bounded initial perturbation and physical instability above phonation threshold pressure. |
| `:435–447` uses a linear-plus-cubic penetration law with switched contact stiffness | Implement continuous non-tensile Hertzian viscoelastic contact. |
| `:385–386,500–546` caps substeps and subsequently filters the mechanical aperture | Select substeps from actual stiffness and collision dynamics. Couple the effective mechanical aperture consistently to airflow. |

A suitable contact-law starting point is

\[
F_c=\delta_+^{3/2}\,[K_c+D_c\dot\delta]_+.
\]

Use a local predictor-corrector between fold displacement, transglottal flow, pressure and the two adjacent airway nodes. Account for aerodynamic work transferred to fold tissue. Avoid counting the same flow loss in both solvers.

Qualify using pressure-rise and pressure-fall sweeps, onset/offset hysteresis, voiced obstruents, pitch glides and both bodies. Require median steady pitch error ≤30 cents and p95 ≤60 cents, with no unintended sustained oscillation below the measured extinction threshold.

**Promotion rule:** the oscillator must beat the redesigned zipper in paired listening after matching intended F0, pressure and articulation. Self-oscillation alone can still produce extremely regular synthetic vowels.

### C3. Dual-area FDTD and conservative moving boundaries

Reuse the existing eight geometry samples in `HumanTract::resample()`.

\[
A_V=\frac1N\sum_j A_j,\qquad
A_L=\left(\frac1N\sum_j A_j^{-1}\right)^{-1}.
\]

| Quantity | Physical use |
|---|---|
| \(A_V\) | Volume \(V=A_V\Delta x\), acoustic compliance \(C=V/(\rho c^2)\) |
| \(A_L\) | Inertance \(L=\rho\Delta x/A_L\), with separate half-cell contributions |
| \(A_{\min}\) | Contact, constriction, separation and jet geometry |
| Integrated perimeter | Wall surface and thermoviscous losses |

A cell split equally between 0.1 and 1.0 cm² has \(A_V=0.55\) and \(A_L=0.182\) cm². Reusing the harmonic mean for volume underestimates storage by **67%**.

Implement two geometry passes over preallocated arrays.

1. Compute consistent old/new volumes, apertures and topology for every cell.
2. Apply a conservative moving-control-volume mass update, including motion of cell faces and \(-\Delta V/\Delta t\). Account for changing cell lengths.
3. Handle sealed pockets through trapped gas compression or conservative cell merging. Preserve their mass on reopening.
4. Replace lossy, order-dependent spill redistribution. Any deliberate low-frequency regularization must account for retained and released volume.
5. Check the branched network stability condition using the actual inertance/compliance graph. Use local implicit coupling for stiff short ports and junctions.

The existing informational CFL check and junction compliance floor cannot establish network-wide stability.

Acceptance tests should include a translating constant-volume constriction, sealed compression/release, reversed node numbering, branch closures and fixed-geometry source-free decay.

### C4. Power-bounded unsteady jet and continuous sibilants

Use the separation loss already represented by the branch solver in `network.rs:1997–2011,2069–2102`.

\[
P_{\rm sep}=K_{\rm direction}|U|^3,\qquad
P_{\rm available}=\eta(Re,M,\text{geometry})P_{\rm sep}.
\]

Positive pressure-flow work contains recoverable inertial energy. It is an unsuitable standalone turbulence budget.

Introduce a small reservoir per physical jet.

\[
E_{n+1}=E_n+\Delta t(P_{\rm available}-P_{\rm injected}-P_{\rm decay}),
\qquad E_{n+1}\ge0.
\]

- Use causal, time-centered dissipation measurements and calibrated injection impedance.
- Bound actual positive source work after the pressure/flow solve. Share the budget between constriction and teeth excitation.
- Maintain directional reservoirs through flow reversal. Preserve source identity as its location moves between cells.
- Use hydraulic diameter \(d_h=4A/P\), jet speed, tooth distance, groove geometry, lip aperture and downstream cavity length to determine continuous bandwidth and source position.
- Blend adjacent injection locations and normalized colored-noise bands continuously. Retain the tract's physical resonances.
- Replace `alv_s`, hard gain switches and fixed 18 ms burst amplification with geometry-conditioned impingement and stored-pressure release.

For `/s/` and `/ʃ/`, optimize conditional spectral centroid, bandwidth, peak prominence, spectral slope and time-varying envelope. Preserve `/θ/`, `/f/` and voiced-fricative discrimination.

### C5. Radiation and unified damping

`airway/network.rs:2304–2381` currently uses a Flanagan parallel R–L load, a separate lip derivative and differentiated aggregate wall/nose flow.

The lip derivative is centered at \(n+\frac12\). The other output derivative is centered at \(n\). At 96 kHz internal rate that half-sample discrepancy reaches **30° at 16 kHz**, but only about **1° at 500 Hz**. Its direct role in low-mid hollow resonance is therefore limited.

Implement:

- A positive-real rational radiation impedance \(Z_r=(\rho c/A)\,z(ka)\), with \(ka=2\pi fa/c\), calibrated separately for mouth and nostrils.
- Consistent near-field loading and far-field directivity. Sum lip, nose and wall radiation at the same time center, including physical propagation delays.
- A continuous closing-aperture boundary replacing the sample-rate-dependent `.995` sealed-flow decay.
- A shared material model with positive series viscous poles and parallel thermal poles. Scale losses by geometry, fit both magnitude and phase, and retain anatomically meaningful regional wall differences.
- Time-centered RLC branch currents. Reassess the remaining female 1760/2950 Hz absorbers after recalibrating material losses.

Separate dry radiated pressure, free-field microphone pressure and optional room response in diagnostics.

Iter4's `hfAirHz` values of **20.15/21.55 kHz** removed much of the previous HF attenuation. Recalibrate distance, radiation and source spectra jointly. Increasing that corner again has little engineering justification.

### C6. Rebuild the pre-phonation planner

Change the planning sequence to:

```text
Text / semantics / body
    → segment and syllable representation
    → final duration and prosody prediction
    → constrained event timeline
    → gesture and respiratory trajectory generation
    → feasibility projection
    → immutable physical motor plan
```

Specific changes:

- Replace the ≤3-word bypass with locally confidence-weighted CHCF residuals, trained explicitly on one-, two- and three-word utterances. Keep safeguards for underdetermined duration normalization.
- Apply question behavior per phrase. Preserve unaffected statements in mixed utterances.
- Generate closure, release, aspiration, velum and breath gestures **after** final duration solving. Include `release_hold` and ramp feasibility in the same temporal contract.
- Solve VOT against actual blended abduction and physical onset. The stage-1 audit found the modal re-entry fraction was approximately .801 versus the legacy .641 assumption.
- For `/g/`, plan tongue-body seal, cavity expansion, pre-release pressure, release area slope and subsequent voicing together. Measure `/g/→/l/` directly.
- Give final nasals explicit murmur duration, velum-area trajectory, oral seal timing and residual lung pressure.
- Replace stacked tail multipliers with one respiratory state controlling lung pressure, adduction relaxation, phonation extinction and airflow decay. Derive effort from the pressure actually applied.

---

## D. Optimization and dynamic motor control

### D1. Stop global static optimization after Track 11/12

**Yes.** Finish the current jobs and retain their Pareto candidates. The reported glottis-block HF and WER gains justify completing that search. They do not yet establish generalization.

Keep TuRBO-Blocks for targeted identification of newly introduced physical parameters, typically a small coupled group with a specific observable and mechanism. Freeze calibrated anatomy, material constants and microphone geometry between experiments.

Do not spend another optimization campaign encouraging static body parameters to imitate missing temporal behavior.

### D2. Fix the evaluation contract first

Three repository findings materially affect the next experiment.

1. **`panel_v2.json` contains the original panels.** `dev48` includes all 16 previous dev prompts. `held64` includes all 16 previous held prompts. The genuinely fresh held subset has **48 prompts**.
2. `opt_cmaes_surrogate.py:727–729` still explicitly loads `panel.json["dev16"]` and asserts eight items per body. Adding the expanded panel file did not migrate the optimizer.
3. `cached_plan_info` returns the original cached segments. `crates/chimera-cli/src/render.rs:1662–1776` can replan jobs, while `save_phones` at `1836–1844` exports actual rendered-plan segments. Dynamic planning requires the latter alignment contract.

Also correct the treatment of variable durations. `codec_scorer.py:92–107` and `phoneme_scorer.py:290–304` compare common prefixes. Once timing changes, use explicitly versioned monotonic phone alignment and separate duration penalties. Preserve the legacy metrics for historical comparison.

### D3. Multi-judge Pareto selection

Use five independent objective families.

| Family | Measures |
|---|---|
| Linguistic | Transcript WER, transcript-conditioned CTC, consonant errors, VOT |
| Excitation | CPP/HNR distributions, H1*–H2*, cycle variability, tilt, voiced SFM |
| Tract | Conditional F1–F4 trajectories and bandwidths, P2V, excess low-mid peak prominence, nasal coupling |
| Turbulence/HF | `/s/–/ʃ/` distributions, burst/vowel ratios, 8–12/12–16/16–22 kHz shapes, `hf_mrd48` |
| Learned realism | Independently calibrated discriminator heads, EnCodec features, WavLM, UV2 monitoring |

Use `dev48` for development, with stratified folds by body and utterance category. Use training-only text for dense search and generated hard negatives.

Hard-reject broken physics and intelligibility regressions. Pareto-rank the remainder using body-specific normalized errors and worst-group performance. Cap each discriminator head's influence. Reserve an entire judge version from optimization.

**`disc_v5`** should include native-48-kHz complex spectral and transient heads, conditional voiced/unvoiced and phone-class heads, and an independent SSL branch. Train against VCTK48 plus replayed historical and current physical fakes. Match channel, bandwidth, loudness, silence and pitch distributions to prevent recording-domain shortcuts.

Select checkpoints by generalization to unseen physical arms and blinded pairwise ranking accuracy. A real/fake AUROC of .999 offers little assurance about ranking two neighboring FDTD candidates.

### D4. P2 — 100 Hz neural motor controller, entirely before phonation

Build a compact residual controller on top of CHCF0002. Begin with a 128-channel, five-block temporal convolutional network with dilations 1, 2, 4, 8 and 16, conditioned on segment embeddings and the finalized baseline plan.

Inputs should include stress, neighboring phones, within-segment phase, phrase boundaries, semantic features, body dimensions, intended F0, baseline articulation and planned respiratory state.

| Motor group | Proposed dynamic outputs |
|---|---|
| Respiratory | `log_lung_pressure`, `breath_tail` relaxation |
| Laryngeal | `adduction_bias`, `abduction`, `posterior_gap`, bounded F0 residual |
| Closure | `open_skew`, `return_fillet_ms`, `zipper_wedge_ms`, `glottal_return_asym`, perturbation covariance scale |
| Airflow | `open_aspiration`, `open_asp_low`, `sheen` energy fractions |
| Tract | `epilarynx`, `jaw`, `tb_x`, `tb_y`, `velum`, effective fossa entrance area |

This gives **20 interpretable control channels**. Fossa length, tissue mass and anatomical dimensions remain fixed.

Start with conservative residual bounds, for example ±12% pressure, ±.04 OQ-equivalent adjustment, ±20% closure times, ±25 cents pitch and millimeter-scale tongue/jaw movement. Tune those proposed bounds against measured feasible ranges.

Generate the complete trajectory before rendering. Use shape-preserving interpolation, physical velocity/acceleration limits and explicit seal constraints. Preserve event timestamps at finer resolution than the 10 ms controller grid.

The FDTD renderer receives only numerical motor trajectories. Cycle randomness, flow, collision, turbulence and radiation remain physical processes.

### D5. Train it without creating a hidden vocoder

1. **Generate training rollouts.** Sample feasible, temporally smooth residual trajectories around calibrated plans. Render through real `chimera_v6`. Record realized controls, physical states and scoring observables.
2. **Fit a differentiable proxy.** Predict acoustic observables and trajectory-level judge responses from motor controls and anatomy. Use a simplified differentiable tract/source model plus a learned offline residual estimator. No deployment dependency.
3. **Optimize a teacher.** Use constrained trajectory optimization with the proxy, then evaluate proposed improvements through actual FDTD with common random seeds.
4. **Distill the teacher.** Train P2 to predict the accepted motor residuals, with smoothness, effort, anatomical and contact constraints.
5. **Run DAgger.** Roll out the current controller on training-only utterances. Query the real-FDTD teacher around visited states, aggregate successful corrections, and retrain both proxy and policy.
6. **Refresh offline judges independently.** Use speaker-disjoint VCTK48 train/validation splits. Match conditional natural-speech distributions when reference timing or speaker identity differs. Keep a frozen unseen judge and the release panel outside this loop.

VCTK supplies acoustic supervision. It does not provide unique ground-truth glottal or articulatory trajectories.

**Realistic planning estimate:** P2 alone could add approximately **+0.10–0.25/5** over a strong corrected static v6 and achieve 55–65% preference against that predecessor. A cumulative **+0.3–0.6/5 over Iter4** is a reasonable research target for the complete redesign. These are engineering estimates with substantial uncertainty, not measured forecasts.

---

## E. Four-phase execution plan and stop/go gates

The following are proposed preregistered acceptance criteria. Preserve the existing `v5_fast` optimizations, deterministic seeds, 48 kHz output and zero audio-thread allocation throughout.

Define \(D_X\) as the mean normalized distribution distance to matched natural speech for observable family \(X\), using fixed training-derived scales and body/F0/phone strata. Use relative improvements against the frozen phase-entry configuration.

| Phase | Deliverable | Mandatory GO criteria |
|---|---|---|
| **1. Source and evaluation** | Freeze Track 11/12 candidates, migrate panel/alignment, implement continuous kinematic source | Zero invalid states or cycle-boundary area jumps. \(D_{\rm excitation}\) ↓15% in each body. WER regression ≤0.5 percentage points. Astra ≥28/48 against Iter4 on dev48. |
| **2. Acoustics** | Independent switches for dual area, volume conservation, jet, damping and radiation | Constant-volume test relative residual ≤\(10^{-6}\). No unexplained source-free energy growth. No jet-budget violations. \(D_{\rm tract}\) ↓15%, \(D_{\rm frication}\) ↓20%. `hf_mrd48` ↓20% against Iter4 with matched timing. Astra ≥28/48 against phase 1. |
| **3. Event planning** | Short-phrase CHCF, post-warp gestures, respiratory trajectory, voiced release and nasal timing | Zero invalid gestures or dropped controls. \(D_{\rm tail}\) ↓20%. Median absolute VOT error ↓20%. No additional short-phrase word deletions. Astra ≥28/48 against phase 2. |
| **4. P2 and release** | Train residual controller, real-FDTD DAgger, freeze exactly one candidate | Astra ≥28/48 against phase 3 on dev48. Meet every sealed release gate below. |

For phases 1–4 development comparisons, require at least **12/24 preferences per body**. A failed mechanism returns to diagnosis or remains disabled. Preserve independently successful changes.

### Final `held64` gate — mandatory `gpt-6.3-astra`

Run two separate blinded pairwise comparisons using the same frozen candidate, full utterances, counterbalanced presentation, matched listening loudness, anonymous mapping and verified audio access. Ask for preference before requesting defect descriptions. Do not prime the judge with suspected frequencies.

| Required result | Against B0 | Against Iter4 |
|---|---:|---:|
| **All held64** | **≥48/64 · 75%** | **≥42/64 · 65.6%** |
| Male | ≥22/32 | ≥19/32 |
| Female | ≥22/32 | ≥19/32 |
| **Fresh 48 prompts** | **≥36/48** | **≥32/48** |
| Mean naturalness improvement | ≥0.45 | ≥0.20 |
| Mean artifact-freedom improvement | ≥0.50 | ≥0.20 |

Additional mandatory release constraints:

- Pooled WER ≤ the better of B0 and Iter4 on this panel. Per-body WER regression ≤0.5 percentage points against the better body-specific baseline.
- HF shape error and excitation-distribution error each improve ≥15% against Iter4 in **both** bodies under the frozen evaluation contract.
- No new systematic short-phrase, final-nasal, voiced-stop or question failure.
- Zero neural execution at or after phonation, no textual audio conditioning, no numerical instability, zero audio-thread allocation.
- Report paired uncertainty intervals and individual losses. UV2 and discriminator disagreement trigger investigation, without automatically vetoing a verified listening improvement.

**Open `held64` once, after candidate selection.** Repeatedly selecting candidates on those 64 cases would recreate the dev16 problem. If release fails and development uses the revealed failures, establish a new sealed panel for the next confirmatory evaluation.

Finally, obtain a randomized human headphone evaluation before claiming human-level perceptual gains. Astra should remain a mandatory, economical engineering gate.

---

**Bottom line:** Iter4 demonstrates that Route A still has meaningful perceptual headroom. The most expensive mistake now would be another large global search that rewards a better average spectrum while leaving identical closure behavior, release dynamics and phrasing intact. Build a physically better instrument, give the upstream brain time-varying control of that instrument, and make independent listening decide whether it improved.

*Read-only review completed. No files changed, no experiments launched, and no intervention in Track 11/12. The reported live-job results are treated as preliminary evidence.*