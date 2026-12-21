//! Physical speaker identity (`VoiceProfile`): a low-dimensional, interpretable set of anatomical,
//! acoustic-wall, articulatory-setting, and glottal-source parameters for sculpting or cloning a
//! human voice without samples or neural audio.
//!
//! Leaving all fields `None` (`VoiceProfile::default()`) leaves the voice bit-identical to the
//! underlying body/spoken-English baseline. Every numeric field is clamped to safe physiological
//! and CFL-safe bounds when applied; applying a profile allocates nothing.

use std::collections::BTreeMap;

use crate::anatomy::human::BodyMix;
use crate::math::{clamp, pow};
use crate::phonetics::planner::VowelAffine;
use serde::{Deserialize, Serialize};

/// Habitual pharyngeal / velopharyngeal articulatory setting offsets applied on top of scored
/// gestures before computing airway areas (Laver 1980 vocal settings).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArticSettingBias {
    pub larynx: f64,
    pub root: f64,
    pub velum: f64,
    pub jaw: f64,
    pub lip_prot: f64,
    pub tb_x: f64,
    pub tb_y: f64,
}

impl ArticSettingBias {
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.larynx == 0.0
            && self.root == 0.0
            && self.velum == 0.0
            && self.jaw == 0.0
            && self.lip_prot == 0.0
            && self.tb_x == 0.0
            && self.tb_y == 0.0
    }
}

/// Single-source-of-truth schema for all `VoiceProfile` fields, clamp bounds, and WASM C-ABI slot
/// indices — guarantees `is_empty()`, `clamped()`, and `from_wasm_slice()` can never drift.
macro_rules! define_voice_profile {
    (
        engine: [ $( ($slot:expr, $ef:ident, $elo:expr, $ehi:expr $(, alias = $ea:literal )? ) ),* $(,)? ],
        planner: [ $( ($pf:ident, $plo:expr, $phi:expr $(, alias = $pa:literal )? ) ),* $(,)? ]
    ) => {
        /// Pure-physical speaker identity profile.
        /// Every field is optional so partial JSON patches work cleanly and `VoiceProfile::default()`
        /// is a guaranteed bit-identical no-op.
        #[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
        #[serde(rename_all = "camelCase", default)]
        pub struct VoiceProfile {
            #[serde(skip_serializing_if = "Option::is_none")]
            pub name: Option<String>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub base: Option<BodyMix>,
            /// Optional speaker-specific per-phoneme articulatory offsets (calibrated on speaker formants).
            #[serde(skip_serializing_if = "Option::is_none")]
            pub phone_shift: Option<BTreeMap<String, BTreeMap<String, f64>>>,
            $(
                #[serde( $( alias = $pa, )? skip_serializing_if = "Option::is_none")]
                pub $pf: Option<f64>,
            )*
            $(
                #[serde( $( alias = $ea, )? skip_serializing_if = "Option::is_none")]
                pub $ef: Option<f64>,
            )*
        }

        impl VoiceProfile {
            /// Whether no engine or planner override is set.
            pub fn is_empty(&self) -> bool {
                self.base.is_none()
                    && self.phone_shift.as_ref().is_none_or(|m| m.is_empty())
                    $( && self.$pf.is_none() )*
                    $( && self.$ef.is_none() )*
            }

            /// Return a copy with every present scalar clamped into safe physical/CFL bounds.
            pub fn clamped(&self) -> Self {
                let c = |v: Option<f64>, lo: f64, hi: f64| v.filter(|x| x.is_finite()).map(|x| clamp(x, lo, hi));
                let phone_shift = self.phone_shift.as_ref().map(|m| {
                    m.iter()
                        .map(|(ph, kvs)| {
                            let clean = kvs
                                .iter()
                                .filter_map(|(k, &v)| v.is_finite().then(|| (k.clone(), clamp(v, -1.6, 1.6))))
                                .collect();
                            (ph.clone(), clean)
                        })
                        .collect()
                });
                Self {
                    name: self.name.clone(),
                    base: self.base.map(|b| BodyMix::new(b.female, b.child)),
                    phone_shift,
                    $( $pf: c(self.$pf, $plo, $phi), )*
                    $( $ef: c(self.$ef, $elo, $ehi), )*
                }
            }

            /// Decode the engine-side physical scalars from a flat NaN-patched slice (WASM C-ABI).
            pub fn from_wasm_slice(v: &[f64]) -> Self {
                let opt = |i: usize| v.get(i).copied().filter(|x| x.is_finite());
                Self {
                    $( $ef: opt($slot), )*
                    ..Default::default()
                }
            }
        }
    };
}

/// Number of scalar engine parameters packed into the WASM value area for `engine_set_voice_profile`.
pub const VOICE_PROFILE_WASM_LEN: usize = 105;

define_voice_profile! {
    engine: [
        // ---- Acoustic tract & side-cavity proportions (slots 0..6) ----
        (0,  pharynx_scale,      0.80,    1.25),
        (1,  oral_scale,         0.82,    1.22),
        (2,  trachea_scale,      0.75,    1.35),
        (3,  nasal_scale,        0.75,    1.35),
        (4,  vallecula_scale,    0.0,     2.50),
        (5,  sphenoid_scale,     0.0,     2.50),
        (6,  nasal_coupling,     0.35,    1.80),
        // ---- Wall, viscothermal & radiation acoustics (slots 7..12) ----
        (7,  pharynx_wall_r,     0.35,    2.40),
        (8,  oral_wall_r,        0.35,    2.40),
        (9,  wall_mass_scale,    0.40,    1.60),
        (10, thermal_loss_scale, 0.0,     2.50),
        (11, lip_radiation,      0.60,    2.40),
        (12, trachea_rad,        0.0,     0.50),
        // ---- Habitual articulatory setting (slots 13..18) ----
        (13, larynx_offset,     -1.0,     1.0),
        (14, epilarynx,          0.0,     1.0),
        (15, root_offset,       -0.65,    0.65),
        (16, velum_bias,         0.0,     0.25),
        (17, jaw_offset,        -0.20,    0.25),
        (18, lip_prot_offset,   -0.25,    0.35),
        // ---- Glottal source & dynamic zipper (slots 19..31) ----
        (19, pressure,           5.0,    10.5),
        (20, tension,            0.15,    0.85),
        (21, brightness,         0.0,     0.80),
        (22, breathiness,        0.0,     0.35),
        (23, roughness,          0.0,     0.35),
        (24, oq_delta,          -0.18,    0.18),
        (25, chink_scale,        0.0,     1.50),
        (26, zipper_wedge_ms,    0.06,    1.15),
        (27, return_fillet_ms,   0.02,    0.80),
        (28, skew2,              0.38,    0.92),
        (29, mucosal_lag,       -0.06,    0.08),
        (30, sheen_scale,        0.0,     3.00),
        (31, tail_creak,         0.0,     0.70),
        // ---- Mucosa, area morphology, dynamic glottal coupling (slots 32..39) ----
        (32, mucosa_r,           0.14,    2.40),
        (33, mucosa_hz,        450.0,   950.0),
        (34, pharynx_area_scale, 0.55,    1.75),
        (35, oral_area_scale,    0.55,    1.75),
        (36, lip_area_scale,     0.50,    1.85),
        (37, dp_couple,         -0.80,    1.50),
        (38, onset_couple,       0.0,     1.50),
        (39, f0_per_cm,          0.0,     1.20),
        // ---- Chassis v3: taper, tongue setting, fossa, source micro-dynamics (slots 40..51) ----
        (40, oral_area_taper,   -0.45,    0.45),
        (41, tb_x_offset,       -0.45,    0.45),
        (42, tb_y_offset,       -0.35,    0.35),
        (43, fossa_scale,        0.60,    1.60),
        (44, fossa_area_scale,   0.40,    2.00),
        (45, jitter_floor,       0.0,     0.015),
        (46, shimmer_floor,      0.0,     0.12),
        (47, glottal_noise_scale,0.20,    3.00),
        (48, posterior_gap,      0.0,     0.10),
        (49, source_drift,       0.0,     0.14),
        (50, effort_sharp,       0.0,     1.00),
        (51, effort_oq,         -0.85,    0.40),
        // ---- Chassis v4: pitch-synchronous open aspiration & F0 tilt (slots 52..55) ----
        (52, open_aspiration,    0.0,     5.00),
        (53, sheen_band_scale,   0.45,    1.65),
        (54, f0_tilt_couple,    -1.00,    1.20),
        (55, return_jitter,      0.0,     0.35),
        // ---- Chassis v5: 8-mode cosine tract basis, lip baffle, thermal corner, sub-2kHz asp (slots 56..66) ----
        (56, tract_cos1,        -0.35,    0.35),
        (57, tract_cos2,        -0.35,    0.35),
        (58, tract_cos3,        -0.35,    0.35),
        (59, tract_cos4,        -0.35,    0.35),
        (60, tract_cos5,        -0.35,    0.35),
        (61, tract_cos6,        -0.35,    0.35),
        (62, tract_cos7,        -0.35,    0.35),
        (63, tract_cos8,        -0.35,    0.35),
        (64, lip_baffle,         0.20,    2.20),
        (65, thermal_hz,      1100.0,  6500.0),
        (66, open_asp_low,       0.0,     2.50),
        // ---- Chassis v6: F4-F6 cosine modes (9..16), oral mucosa B1/B2 damping & sibilant scales (slots 67..77) ----
        (67, tract_cos9,        -0.35,    0.35),
        (68, tract_cos10,       -0.35,    0.35),
        (69, tract_cos11,       -0.35,    0.35),
        (70, tract_cos12,       -0.35,    0.35),
        (71, tract_cos13,       -0.35,    0.35),
        (72, tract_cos14,       -0.35,    0.35),
        (73, tract_cos15,       -0.35,    0.35),
        (74, tract_cos16,       -0.35,    0.35),
        (75, oral_mucosa,        0.0,     1.00),
        (76, teeth_noise_scale,  0.35,    2.00),
        (77, constriction_noise_scale, 0.35, 2.00),
        // ---- Chassis v7: asymmetric double piriform fossa, subglottal trachea area, open skew,
        //      voicing pole, phrase creak, articulator damping & sibilant band (slots 78..84) ----
        (78, fossa_asym,         0.72,    1.38),
        (79, trachea_area_scale, 0.55,    1.75),
        (80, open_skew,          0.55,    1.85),
        (81, voice_pole_hz,     18.0,    95.0),
        (82, phrase_rough,       0.0,     0.45),
        (83, artic_zeta,         0.75,    1.65),
        (84, sibilant_band_scale,0.72,    1.35),
        // ---- Chassis v8: female & expressive dynamic range unlocks (slots 85..86) ----
        (85, tail_oq,           -0.32,    0.20),
        (86, oq_dyn,             0.40,    2.40),
        // ---- Chassis v9: decoupled fold geometry, deep chest excitation & dynamic vowel tract (slots 87..98) ----
        (87, fold_length_scale,  0.50,    1.65),
        (88, fold_open_phase_bias, -0.18, 0.18),
        (89, glottal_return_asym, -0.58,  0.40),
        (90, subglottal_couple, -0.40,    1.00),
        (91, chest_tilt,        -0.60,    0.80),
        (92, chest_subharm,      0.0,     0.45),
        (93, dyn_jaw_cos1,      -0.35,    0.35),
        (94, dyn_jaw_cos2,      -0.35,    0.35),
        (95, dyn_jaw_cos3,      -0.35,    0.35),
        (96, dyn_tbx_cos1,      -0.35,    0.35),
        (97, dyn_tbx_cos2,      -0.35,    0.35),
        (98, dyn_open_damp,     -0.65,    1.50),
        // ---- Chassis v10 (SIM-o): aspiration resonance, voiced turbulence, 4.8k directivity, torso chest Hz, sonorant shade, glottic slit (slots 99..104) ----
        (99,  aspiration_hz,       900.0,  4800.0),
        (100, voiced_noise_scale,  0.25,     2.20),
        (101, directivity_db,     -6.0,      6.0),
        (102, chest_freq_hz,     110.0,   340.0),
        (103, sonorant_shade_scale, 0.0,     1.80),
        (104, glottal_slit_scale,  0.50,     1.80),
    ],
    planner: [
        (f0_hz,            60.0,  340.0),
        (accent,            0.08,   0.45),
        (rate,              0.68,   1.45),
        (vowel_tb_xx,       0.60,   1.40, alias = "vowelTbXX"),
        (vowel_tb_yy,       0.60,   1.40, alias = "vowelTbYY"),
        (vowel_tb_xy,      -0.45,   0.45, alias = "vowelTbXY"),
        (vowel_tb_yx,      -0.45,   0.45, alias = "vowelTbYX"),
        (vowel_tb_x_shift, -0.50,   0.50),
        (vowel_tb_y_shift, -0.45,   0.45),
        (vowel_jaw_scale,   0.60,   1.45),
        (vowel_jaw_shift,  -0.30,   0.30),
        (vowel_lip_round,   0.50,   1.50),
        (vowel_root_shift, -0.50,   0.50),
        (rhotic_curl,       0.55,   1.45),
        (f0_decl,           0.04,   0.36),
        (vowel_dur_scale,   0.75,   1.35),
        (stressed_dur_scale, 0.75,  1.35),
        (end_breath,        0.62,   1.05),
        (f0_gain,           0.55,   2.20),
        (artic_speed,       0.72,   1.42),
        (overlap,           0.75,   1.30),
        (velum_coart,       0.00,   2.20),
        (vowel_space,       0.70,   1.45),
        (breath_dyn,        0.00,   0.30),
        (breath_span,       0.55,   2.20),
    ]
}

impl VoiceProfile {
    /// Build a [`VowelAffine`] when any speaker vowel-space warp field is set.
    pub fn vowel_affine(&self) -> Option<VowelAffine> {
        if self.vowel_tb_xx.is_none()
            && self.vowel_tb_yy.is_none()
            && self.vowel_tb_xy.is_none()
            && self.vowel_tb_yx.is_none()
            && self.vowel_tb_x_shift.is_none()
            && self.vowel_tb_y_shift.is_none()
            && self.vowel_jaw_scale.is_none()
            && self.vowel_jaw_shift.is_none()
            && self.vowel_lip_round.is_none()
            && self.vowel_root_shift.is_none()
            && self.rhotic_curl.is_none()
        {
            return None;
        }
        let p = self.clamped();
        let af = VowelAffine {
            tb_xx: p.vowel_tb_xx.unwrap_or(1.0),
            tb_yy: p.vowel_tb_yy.unwrap_or(1.0),
            tb_xy: p.vowel_tb_xy.unwrap_or(0.0),
            tb_yx: p.vowel_tb_yx.unwrap_or(0.0),
            tb_x_shift: p.vowel_tb_x_shift.unwrap_or(0.0),
            tb_y_shift: p.vowel_tb_y_shift.unwrap_or(0.0),
            jaw_scale: p.vowel_jaw_scale.unwrap_or(1.0),
            jaw_shift: p.vowel_jaw_shift.unwrap_or(0.0),
            lip_round: p.vowel_lip_round.unwrap_or(1.0),
            root_shift: p.vowel_root_shift.unwrap_or(0.0),
            rhotic_curl: p.rhotic_curl.unwrap_or(1.0),
        };
        (!af.is_identity()).then_some(af)
    }

    /// Built-in hand-sculpted physical speaker presets for quick testing and UI demos.
    pub fn preset(name: &str) -> Option<Self> {
        match name {
            "baritone" => Some(Self {
                name: Some("Warm Baritone".into()),
                base: Some(BodyMix::MALE),
                f0_hz: Some(78.0),
                pharynx_scale: Some(1.09),
                oral_scale: Some(1.05),
                trachea_scale: Some(1.10),
                larynx_offset: Some(-0.45),
                root_offset: Some(-0.18),
                epilarynx: Some(0.72),
                trachea_rad: Some(0.26),
                pharynx_wall_r: Some(1.15),
                thermal_loss_scale: Some(1.15),
                zipper_wedge_ms: Some(0.28),
                return_fillet_ms: Some(0.11),
                skew2: Some(0.62),
                tail_creak: Some(0.42),
                ..Default::default()
            }),
            "crisp_tenor" => Some(Self {
                name: Some("Crisp Tenor".into()),
                base: Some(BodyMix::MALE),
                f0_hz: Some(118.0),
                pharynx_scale: Some(0.93),
                oral_scale: Some(0.95),
                larynx_offset: Some(0.28),
                epilarynx: Some(0.88),
                brightness: Some(0.32),
                zipper_wedge_ms: Some(0.19),
                return_fillet_ms: Some(0.075),
                skew2: Some(0.72),
                lip_radiation: Some(1.65),
                thermal_loss_scale: Some(0.80),
                ..Default::default()
            }),
            "warm_alto" => Some(Self {
                name: Some("Warm Alto".into()),
                base: Some(BodyMix::FEMALE),
                f0_hz: Some(152.0),
                pharynx_scale: Some(1.08),
                oral_scale: Some(1.04),
                larynx_offset: Some(-0.35),
                epilarynx: Some(0.72),
                pharynx_wall_r: Some(1.20),
                oral_wall_r: Some(1.15),
                trachea_rad: Some(0.24),
                zipper_wedge_ms: Some(0.28),
                return_fillet_ms: Some(0.11),
                oq_delta: Some(-0.03),
                sheen_scale: Some(0.65),
                ..Default::default()
            }),
            "breathy_soprano" => Some(Self {
                name: Some("Soft Breathy Soprano".into()),
                base: Some(BodyMix::FEMALE),
                f0_hz: Some(212.0),
                pharynx_scale: Some(0.92),
                oral_scale: Some(0.94),
                larynx_offset: Some(0.25),
                epilarynx: Some(0.65),
                breathiness: Some(0.14),
                chink_scale: Some(0.35),
                oq_delta: Some(0.05),
                zipper_wedge_ms: Some(0.30),
                return_fillet_ms: Some(0.12),
                skew2: Some(0.58),
                sheen_scale: Some(1.15),
                ..Default::default()
            }),
            "nasal_narrator" => Some(Self {
                name: Some("Bright Nasal Narrator".into()),
                base: Some(BodyMix::new(0.25, 0.0)),
                f0_hz: Some(106.0),
                pharynx_scale: Some(0.96),
                oral_scale: Some(0.98),
                nasal_coupling: Some(1.25),
                velum_bias: Some(0.07),
                epilarynx: Some(0.86),
                brightness: Some(0.30),
                skew2: Some(0.70),
                ..Default::default()
            }),
            _ => None,
        }
    }

    /// Names of all built-in presets.
    pub const PRESET_NAMES: &'static [&'static str] = &["baritone", "crisp_tenor", "warm_alto", "breathy_soprano", "nasal_narrator"];

    /// Overlay physiological emotion & expressivity adjustments onto this profile at full intensity
    /// (`1.0`). Neutral leaves `self` bit-identically unchanged.
    pub fn apply_emotion(&self, emotion: Emotion, is_female: bool) -> Self {
        self.apply_emotion_with_intensity(emotion, is_female, 1.0)
    }

    /// Overlay physiological emotion & expressivity adjustments onto this profile at continuous
    /// `intensity` (`0.0` = Neutral/bit-identical, `1.0` = calibrated full emotion, up to `1.5` =
    /// heightened expressive delivery).
    ///
    /// Every glottal, tract, and planner control is applied as a preset-relative delta or scale
    /// around the active speaker profile (falling back to Phase-4 spoken defaults when unset),
    /// preserving speaker identity across stock voices and studio presets (`ML/MF/MH/FI/FA/FC`)
    /// while smoothly scaling F0 headroom for high-register voices.
    pub fn apply_emotion_with_intensity(&self, emotion: Emotion, is_female: bool, intensity: f64) -> Self {
        let Some(spec) = emotion.spec() else {
            return self.clone();
        };
        if !intensity.is_finite() || intensity <= 1e-4 {
            return self.clone();
        }
        let k = clamp(intensity, 0.0, 1.5);
        let mut out = self.clone();

        // Phase-4 spoken-English baselines when a speaker preset leaves a field unset.
        let tens0 = out.tension.unwrap_or(if is_female { 0.40766 } else { 0.45217 });
        let bri0 = out.brightness.unwrap_or(if is_female { 0.25561 } else { 0.25648 });
        let epi0 = out.epilarynx.unwrap_or(if is_female { 0.59 } else { 0.8397 });
        let fillet0 = out.return_fillet_ms.unwrap_or(if is_female { 0.078 } else { 0.095 });
        let zipper0 = out.zipper_wedge_ms.unwrap_or(if is_female { 0.26 } else { 0.265 });
        let asym0 = out.glottal_return_asym.unwrap_or(-0.07513);
        let breath0 = out.breathiness.unwrap_or(0.08);
        let open_asp0 = out.open_aspiration.unwrap_or(if is_female { 0.16 } else { 0.08 });
        let open_asp_lo0 = out.open_asp_low.unwrap_or(if is_female { 0.28 } else { 0.14 });
        let rough0 = out.roughness.unwrap_or(0.0);
        let press0 = out.pressure.unwrap_or(7.2);
        let open_skew0 = out.open_skew.unwrap_or(if is_female { 1.34 } else { 1.50 });
        let tail_oq0 = out.tail_oq.unwrap_or(if is_female { 0.045 } else { 0.040 });
        let f0_per_cm0 = out.f0_per_cm.unwrap_or(0.52455);
        let f0_decl0 = out.f0_decl.unwrap_or(0.20932);
        let accent0 = out.accent.unwrap_or(0.26);
        let vdur0 = out.vowel_dur_scale.unwrap_or(0.99);
        let sdur0 = out.stressed_dur_scale.unwrap_or(1.0);
        let bdyn0 = out.breath_dyn.unwrap_or(0.05598);
        let bspan0 = out.breath_span.unwrap_or(1.09243);
        let ebreath0 = out.end_breath.unwrap_or(0.84);
        let artic0 = out.artic_speed.unwrap_or(1.0);
        let vspace0 = out.vowel_space.unwrap_or(1.0);
        let f0_gain0 = out.f0_gain.unwrap_or(1.0);
        let rate0 = out.rate.unwrap_or(1.0);
        let base_f0 = out.f0_hz.unwrap_or(if is_female { 168.0 } else { 84.5 });

        // Register-headroom scaling for upward F0 shifts so high voices (e.g. FC ~241 Hz, MH ~124 Hz)
        // retain wide melodic contour headroom without clipping against the F0 ceiling or OOD cavity band.
        let f0_st = if spec.f0_st > 0.0 {
            let headroom = if is_female {
                clamp((310.0 - base_f0) / (310.0 - 168.0), 0.45, 1.0)
            } else {
                clamp((175.0 - base_f0) / (175.0 - 84.5), 0.55, 1.0)
            };
            spec.f0_st * headroom * k
        } else {
            spec.f0_st * k
        };
        let f0_mul = pow(2.0, f0_st / 12.0);
        let rate_scale = pow(spec.rate_scale, k);
        let f0_gain_scale = pow(spec.f0_gain_scale, k);
        let vdur_scale = pow(spec.vowel_dur_mul, k);
        let sdur_scale = pow(spec.stressed_dur_mul, k);
        let fillet_scale = pow(spec.fillet_mul, k);
        let zipper_scale = pow(spec.zipper_mul, k);
        let epi_scale = pow(spec.epilarynx_scale, k);
        let lip_round_scale = pow(spec.lip_round_mul, k);
        let artic_scale = pow(spec.artic_speed_mul, k);
        let vspace_scale = pow(spec.vowel_space_mul, k);
        let bspan_scale = pow(spec.breath_span_mul, k);

        out.rate = Some(clamp(rate0 * rate_scale, 0.50, 1.80));
        out.f0_hz = Some(clamp(base_f0 * f0_mul, 45.0, 420.0));
        out.f0_gain = Some(clamp(f0_gain0 * f0_gain_scale, 0.55, 2.20));
        out.vowel_dur_scale = Some(clamp(vdur0 * vdur_scale, 0.75, 1.35));
        out.stressed_dur_scale = Some(clamp(sdur0 * sdur_scale, 0.75, 1.35));
        out.f0_decl = Some(clamp(f0_decl0 + spec.f0_decl_delta * k, 0.04, 0.36));
        out.accent = Some(clamp(accent0 + spec.accent_delta * k, 0.05, 0.45));
        out.breath_dyn = Some(clamp(bdyn0 + spec.breath_dyn_delta * k, 0.0, 0.30));
        out.breath_span = Some(clamp(bspan0 * bspan_scale, 0.55, 2.20));
        out.end_breath = Some(clamp(ebreath0 + spec.end_breath_delta * k, 0.62, 1.05));
        out.pressure = Some(clamp(press0 + spec.pressure_delta * k, 5.0, 10.5));
        out.tension = Some(clamp(tens0 + spec.tension_delta * k, 0.20, 0.85));
        out.oq_delta = Some(clamp(out.oq_delta.unwrap_or(0.0) + spec.oq_delta * k, -0.18, 0.18));
        out.brightness = Some(clamp(bri0 + spec.brightness_delta * k, 0.10, 0.75));
        out.return_fillet_ms = Some(clamp(fillet0 * fillet_scale, 0.03, 0.40));
        out.zipper_wedge_ms = Some(clamp(zipper0 * zipper_scale, 0.05, 0.90));
        out.glottal_return_asym = Some(clamp(asym0 + spec.glottal_return_asym_delta * k, -0.50, 0.50));
        out.open_skew = Some(clamp(open_skew0 + spec.open_skew_delta * k, 0.60, 2.00));
        out.tail_oq = Some(clamp(tail_oq0 + spec.tail_oq_delta * k, -0.20, 0.25));
        out.breathiness = Some(clamp(breath0 + spec.breathiness_delta * k, 0.02, 0.35));
        out.open_aspiration = Some(clamp(open_asp0 + spec.open_aspiration_delta * k, 0.0, 1.20));
        out.open_asp_low = Some(clamp(open_asp_lo0 + spec.open_asp_low_delta * k, 0.0, 1.20));
        out.roughness = Some(clamp(rough0 + spec.roughness_delta * k, 0.0, 0.40));
        out.epilarynx = Some(clamp(epi0 * epi_scale, 0.30, 1.15));
        out.larynx_offset = Some(clamp(out.larynx_offset.unwrap_or(0.0) + spec.larynx_offset * k, -0.60, 0.60));
        out.jaw_offset = Some(clamp(out.jaw_offset.unwrap_or(0.0) + spec.jaw_offset * k, -0.20, 0.25));
        out.lip_prot_offset = Some(clamp(out.lip_prot_offset.unwrap_or(0.0) + spec.lip_prot_offset * k, -0.25, 0.35));
        out.vowel_lip_round = Some(clamp(out.vowel_lip_round.unwrap_or(1.0) * lip_round_scale, 0.50, 1.50));
        out.artic_speed = Some(clamp(artic0 * artic_scale, 0.72, 1.42));
        out.vowel_space = Some(clamp(vspace0 * vspace_scale, 0.70, 1.45));
        out.f0_per_cm = Some(clamp(f0_per_cm0 + spec.f0_per_cm_delta * k, 0.0, 1.60));
        out
    }
}

/// Pure-physical spoken English emotion overlays calibrated against UTMOST (`eMOS` / `V/A/D` / `CAT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Emotion {
    #[default]
    Neutral,
    Happy,
    Angry,
    Sad,
    Surprise,
}

#[derive(Clone, Copy)]
struct EmotionSpec {
    rate_scale: f64,
    vowel_dur_mul: f64,
    stressed_dur_mul: f64,
    f0_st: f64,
    f0_gain_scale: f64,
    f0_decl_delta: f64,
    accent_delta: f64,
    breath_dyn_delta: f64,
    breath_span_mul: f64,
    end_breath_delta: f64,
    pressure_delta: f64,
    tension_delta: f64,
    oq_delta: f64,
    brightness_delta: f64,
    fillet_mul: f64,
    zipper_mul: f64,
    glottal_return_asym_delta: f64,
    open_skew_delta: f64,
    tail_oq_delta: f64,
    breathiness_delta: f64,
    open_aspiration_delta: f64,
    open_asp_low_delta: f64,
    roughness_delta: f64,
    epilarynx_scale: f64,
    larynx_offset: f64,
    jaw_offset: f64,
    lip_prot_offset: f64,
    lip_round_mul: f64,
    artic_speed_mul: f64,
    vowel_space_mul: f64,
    f0_per_cm_delta: f64,
}

impl Emotion {
    /// Supported spoken emotion names.
    pub const NAMES: &'static [&'static str] = &["neutral", "happy", "angry", "sad", "surprise"];

    /// Parse case-insensitively (`"neutral"`, `"happy"`, `"angry"`, `"sad"`, `"surprise"`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "neutral" => Some(Self::Neutral),
            "happy" => Some(Self::Happy),
            "angry" => Some(Self::Angry),
            "sad" => Some(Self::Sad),
            "surprise" => Some(Self::Surprise),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Happy => "happy",
            Self::Angry => "angry",
            Self::Sad => "sad",
            Self::Surprise => "surprise",
        }
    }

    /// Nominal baseline pitch shift (semitones) for this emotion at intensity `1.0`.
    pub const fn nominal_f0_st(self) -> f64 {
        match self.spec() {
            Some(s) => s.f0_st,
            None => 0.0,
        }
    }

    const fn spec(self) -> Option<EmotionSpec> {
        match self {
            Self::Neutral => None,
            // Smiling, warm, bright modal voice with lively bounce, wide melodic range & clean articulation.
            Self::Happy => Some(EmotionSpec {
                rate_scale: 1.12,
                vowel_dur_mul: 0.96,
                stressed_dur_mul: 1.11,
                f0_st: 2.9,
                f0_gain_scale: 1.16,
                f0_decl_delta: -0.16,
                accent_delta: 0.14,
                breath_dyn_delta: 0.09,
                breath_span_mul: 1.26,
                end_breath_delta: 0.16,
                pressure_delta: 0.78,
                tension_delta: 0.035,
                oq_delta: -0.020,
                brightness_delta: 0.11,
                fillet_mul: 0.87,
                zipper_mul: 0.89,
                glottal_return_asym_delta: 0.06,
                open_skew_delta: -0.06,
                tail_oq_delta: -0.028,
                breathiness_delta: -0.014,
                open_aspiration_delta: -0.012,
                open_asp_low_delta: -0.025,
                roughness_delta: 0.0,
                epilarynx_scale: 1.10,
                larynx_offset: 0.24,
                jaw_offset: 0.045,
                lip_prot_offset: -0.20,
                lip_round_mul: 0.76,
                artic_speed_mul: 1.10,
                vowel_space_mul: 1.11,
                f0_per_cm_delta: 0.15,
            }),
            // Fierce, dominant, high-effort pressed phonation — snappy clipped unstressed syllables,
            // heavy percussive stressed punches, hard authoritative ending, zero buzzy roughness.
            Self::Angry => Some(EmotionSpec {
                rate_scale: 1.13,
                vowel_dur_mul: 0.88,
                stressed_dur_mul: 1.20,
                f0_st: 0.45,
                f0_gain_scale: 1.06,
                f0_decl_delta: 0.02,
                accent_delta: 0.14,
                breath_dyn_delta: 0.22,
                breath_span_mul: 0.94,
                end_breath_delta: 0.21,
                pressure_delta: 1.38,
                tension_delta: 0.16,
                oq_delta: -0.090,
                brightness_delta: 0.15,
                fillet_mul: 0.62,
                zipper_mul: 0.66,
                glottal_return_asym_delta: 0.20,
                open_skew_delta: -0.14,
                tail_oq_delta: -0.035,
                breathiness_delta: -0.036,
                open_aspiration_delta: -0.060,
                open_asp_low_delta: -0.10,
                roughness_delta: 0.001,
                epilarynx_scale: 1.22,
                larynx_offset: -0.14,
                jaw_offset: 0.13,
                lip_prot_offset: -0.08,
                lip_round_mul: 0.94,
                artic_speed_mul: 1.13,
                vowel_space_mul: 1.18,
                f0_per_cm_delta: 0.16,
            }),
            // Tender, vulnerable, low-effort breathy melancholy — soft onset, progressive sighing
            // deceleration, preserves speaker gender & studio clarity.
            Self::Sad => Some(EmotionSpec {
                rate_scale: 0.83,
                vowel_dur_mul: 1.06,
                stressed_dur_mul: 1.04,
                f0_st: -0.65,
                f0_gain_scale: 0.64,
                f0_decl_delta: 0.07,
                accent_delta: -0.14,
                breath_dyn_delta: 0.015,
                breath_span_mul: 0.84,
                end_breath_delta: -0.20,
                pressure_delta: -1.15,
                tension_delta: -0.11,
                oq_delta: 0.088,
                brightness_delta: -0.075,
                fillet_mul: 1.42,
                zipper_mul: 1.30,
                glottal_return_asym_delta: -0.28,
                open_skew_delta: 0.11,
                tail_oq_delta: 0.042,
                breathiness_delta: 0.055,
                open_aspiration_delta: 0.07,
                open_asp_low_delta: 0.07,
                roughness_delta: 0.0,
                epilarynx_scale: 0.72,
                larynx_offset: -0.04,
                jaw_offset: -0.035,
                lip_prot_offset: 0.035,
                lip_round_mul: 0.96,
                artic_speed_mul: 0.90,
                vowel_space_mul: 0.92,
                f0_per_cm_delta: -0.22,
            }),
            // Bright startled exclamation — crisp focal leap + wide sustained rising arch with clean headroom.
            Self::Surprise => Some(EmotionSpec {
                rate_scale: 1.08,
                vowel_dur_mul: 1.00,
                stressed_dur_mul: 1.10,
                f0_st: 2.6,
                f0_gain_scale: 1.14,
                f0_decl_delta: -0.16,
                accent_delta: 0.12,
                breath_dyn_delta: 0.12,
                breath_span_mul: 1.10,
                end_breath_delta: 0.16,
                pressure_delta: 0.95,
                tension_delta: 0.015,
                oq_delta: 0.015,
                brightness_delta: 0.11,
                fillet_mul: 0.84,
                zipper_mul: 0.86,
                glottal_return_asym_delta: -0.06,
                open_skew_delta: 0.0,
                tail_oq_delta: -0.02,
                breathiness_delta: 0.022,
                open_aspiration_delta: 0.055,
                open_asp_low_delta: 0.055,
                roughness_delta: 0.0,
                epilarynx_scale: 0.98,
                larynx_offset: 0.20,
                jaw_offset: 0.08,
                lip_prot_offset: -0.05,
                lip_round_mul: 0.95,
                artic_speed_mul: 1.08,
                vowel_space_mul: 1.12,
                f0_per_cm_delta: 0.17,
            }),
        }
    }
}
