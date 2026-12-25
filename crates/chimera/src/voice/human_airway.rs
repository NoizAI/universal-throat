//! Human airway: lungs → trachea → glottis → pharynx ─┬─ oral → lips
//!                                                    └─ velum port → nasal (+maxillary sinus) → nostrils
//! plus piriform fossae (closed side branch above the epilarynx).
//! Applies HumanArtic configurations (geometry → area function → tube targets) and manages
//! the turbulence noise sources at constrictions and the teeth.

use crate::airway::network::{AirwayNetwork, Area, NoiseSpec, PortSpec, Tube, TubeSpec};
use crate::anatomy::human::{HumanArtic, HumanBody, HumanFrame, HumanVocalTract};
use crate::math::{PI, cbrt, clamp, cos, exp, js_max, js_min, js_round, lerp, pow, smoothstep as smooth, sqrt};
use crate::physics::{C_SOUND, CM_H2O, RHO, WALL_CHEEK, WALL_NASAL, WALL_TRACHEA, WallParams};

/// The teeth source's band tops out at f = St·u/δ, the jet's speed and eddy size where it meets the
/// teeth. St is of order 1 for a near-circular jet such as /s/ or /ʃ/ (Krane 2005, JASA 118, eq. 13),
/// and 1.0 is that, with no fitted factor. The real speakers' /s/ and /ʃ/ (TSP) start to fall at 0.8-1.0
/// of this model's v/D (hill-climb log, experiments 21, 30 and 32).
const TEETH_STROUHAL: f64 = 1.0;
/// Lower-airway resistance, male (cmH₂O per L/s): what air flowing out of the lungs loses below the
/// modelled trachea. Plethysmography gives 1.3-1.5 from the mouth to the alveoli (DuBois 1956, Fisher
/// 1968), 1.40 in eight young men (Juntendo 1980); about 1/3-1/2 of it is above the mid-trachea (Ferris
/// 1964 and others), in what the tract already models, and the rest is linear up to 2 L/s (Ferris
/// 1964). A woman's 1.87 in the same study is 1.34 times his, about 1/k³ (0.9 → 1.37): Poiseuille's
/// ℓ/r⁴, as resistance goes with 1/lung volume (hill-climb log, experiment 30).
const LOWER_AIRWAY_R: f64 = 0.8;
/// The gas's inertance in the bronchial tree below the trachea, male (g/cm⁴): ρ·Σℓ/A over Weibel's model
/// A is about 4.6 /cm. Body scale k: 1/k, as ℓ/A.
const LOWER_AIRWAY_L: f64 = 5.2e-3;
/// A turbulent mixing layer grows about as δ ≈ 0.17·x (textbook range, Pope 2000, ch. 5), so δ
/// reaches the jet's diameter about 6 D downstream, where a round jet's core ends.
const JET_SPREAD: f64 = 0.17;
/// The narrowest point's frication fades in below this area (cm², at body scale 1, scaled by
/// scale²) and is full below 0.35 of it.
pub const FRICATION_FADE_AREA: f64 = 0.9;
/// Nasal-tube viscous multiplier the constructor builds. Spoken English raises it;
/// singing, creatures and `set_spoken_english(false)` write this back.
const NASAL_VISCOUS: f64 = 2.5;
/// Spoken-English nasal cavity: keeps the natural open nasal tract and nostril aperture so
/// /m, n, ŋ/ match human murmur levels and 1–3.5 kHz nasal formants without hyponasality
/// ("stuffy nose"), while a gentle 3.8 kHz pole pairs with the zipper glottis to tame >4 kHz hiss.
const SPOKEN_NASAL_WALL: WallParams = WALL_NASAL;
const SPOKEN_NASAL_VISCOUS: f64 = 2.1;
const SPOKEN_NOSE_APERTURE: f64 = 1.0;
const SPOKEN_NOSE_LP_HZ: f64 = 3800.0;
const NASAL_PERIMETER: f64 = 3.2;
const SPOKEN_NASAL_PERIMETER: f64 = 3.2;
/// How far spoken constriction and teeth noise fall while the folds are
/// vibrating and adducted. Voiceless /f θ s ʃ/ stay at the 2.10× / 1.55× gains:
/// their abduction is already past the gate. 0.58 leaves about 0.42 (−7.5 dB)
/// on /v ð z ʒ/, where the same gains were +9 dB at 3.5–6 kHz.
const SPOKEN_VOICED_NOISE_CUT: f64 = 0.50;
/// Transient release burst gain multiplier for sealed voiceless spoken stops (/p t k/).
/// Decays over ~18 ms so steady fricatives, voiced stops, and vowels are untouched.
const SPOKEN_PTK_BURST: f64 = 2.0;
/// The band the teeth source's Re² gain was levelled on (Hz).
const TEETH_LEVEL_HZ: f64 = 5000.0;
const TEETH_HIGHPASS_HZ: f64 = 1200.0;

/// The aspiration noise's band centre (Hz) at the female body scale and below.
/// Left at 2500 Hz: dropping it darkened /h/ enough that more of them were deleted,
/// and it pushed glottal noise down into the band `voiced_fricatives` measures.
/// /f/ is separated from /h/ by the labiodental slit band, not by dulling /h/.
const ASPIRATION_HZ: f64 = 2500.0;
/// The aspiration noise's band centre (Hz) at the male body scale.
const MALE_ASPIRATION_HZ: f64 = 1700.0;
/// Flat-slit jet Strouhal number, f·d_h/v with d_h = 2h (Crow and Champagne's preferred mode is
/// about 0.3; a slit's height is the eddy scale). The band top, not a spectral peak.
const SLIT_STROUHAL: f64 = 0.30;
/// Dental and labiodental slits are about 2.2–2.6 body-cm wide (Stevens 1998).
const SLIT_WIDTH_K: f64 = 2.4;
/// Highpass of the flat-slit band (Hz). 900 Hz stripped the 0.2–2 kHz energy /θ/
/// shares with /f/ and pushed the whole phone above 8 kHz. The old constriction
/// source highpasses at 350 Hz.
const SLIT_HIGHPASS_HZ: f64 = 400.0;
/// The old constriction lowpass. Sibilants, bilabial releases, and anything outside
/// the slit blend stay here.
const CONSTRICTION_LOWPASS_HZ: f64 = 2600.0;
const CONSTRICTION_HIGHPASS_HZ: f64 = 350.0;
/// Flat-slit band top (Hz). Dental /θ ð/ and labiodental /f v/ are the same wide
/// slit: real speakers spread energy across about 1–9 kHz (centroids near 4–4.7 kHz,
/// 6–10 kHz about a quarter of the power). A 9.5 kHz cap parked /θ/ above 8 kHz
/// (heard as /s/). The jet's Strouhal frequency is clamped here.
/// Labiodental slit band top (Hz). The source sits at the lips, so this cap is heard
/// directly: ~5.2 kHz with the lip radiation lands a centroid near 4.5–5 kHz and keeps
/// female /f/ cleanly brighter than /h/ in 4–8 kHz.
const LABIO_SLIT_HZ: f64 = 5200.0;
/// Dental slit band top (Hz). Kept under the labiodental cap: the dental jet also
/// excites the lip tube, and a higher cap fed that whistle.
const DENTAL_SLIT_HZ: f64 = 4500.0;
/// Fraction of pharyngeal and oral wall volume velocity heard as skin sound. The
/// yielding wall was audible at 0.25 and duller below it. 0.40 is as high as the /f/
/// onset stays under the click test; 0.45 crossed it (exp 224).
const TRACT_WALL_RADIATION: f64 = 0.55;

/// Band of the constriction source `(lowpass Hz, highpass Hz, gain compensation)`.
///
/// Behind the teeth by less than ~1.4 body-cm a wide flat opening is not a circle:
/// `d_h = 2A/w` is several times smaller than `2√(A/π)`, so the same jet's Strouhal frequency
/// sits above the 2600 Hz lowpass the circular source was levelled on. `behind` ≥ 1.55 (the
/// sibilants) returns that old band, gain and Reynolds number exactly.
///
/// Dental /θ ð/ (`labiodental` 0, `behind` about 0.7–1.4) and labiodental /f v/
/// (`labiodental` ≈ 1, `behind` about −0.24…+0.24) are the same flat anterior slit, and
/// both take this band. Leaving /f v/ on the 2600 Hz lowpass made them as dark as /h/.
/// Bilabial /p b/ releases are in front of the teeth (`behind` < −0.1) with `labiodental` 0,
/// so place alone would treat a lip burst as a slit; the slit weight is off there.
/// `w_slit` is the labiodental ramp or, when the lip is not raised, the dental place ramp.
fn flat_slit_band(behind: f64, area: f64, u_abs: f64, k: f64, labiodental: f64) -> (f64, f64, f64) {
    let w_place = 1.0 - smooth(1.38, 1.55, behind);
    // A sealed stop is not a slit yet. /θ/ holds ~0.15 cm², above this ramp.
    let w_open = smooth(0.02 * k * k, 0.06 * k * k, area);
    let w_labio = smooth(0.15, 0.55, labiodental);
    let w_dental_place = smooth(-0.10, 0.10, behind);
    // A wide labiodental (/v/ near 0.2 cm²) is too slow a jet for this band, and the
    // sharper noise makes its voiced onset read as a click. /f/ sits near 0.12 cm²,
    // under the ramp, and keeps it.
    let w_tight = 1.0 - smooth(0.16 * k * k, 0.20 * k * k, area);
    let w_slit = w_labio * w_tight + (1.0 - w_labio) * w_dental_place;
    let w = w_place * w_open * w_slit;
    if !(w > 0.0) {
        return (CONSTRICTION_LOWPASS_HZ, CONSTRICTION_HIGHPASS_HZ, 1.0);
    }
    let f_hi = if w_labio > 0.5 { LABIO_SLIT_HZ } else { DENTAL_SLIT_HZ };
    let hp_target = SLIT_HIGHPASS_HZ;
    let a_gap = js_max(area, 1e-6);
    let h = a_gap / (SLIT_WIDTH_K * k);
    let d_circle = 2.0 * sqrt(a_gap / PI);
    let d_h = js_min(2.0 * h, d_circle);
    let v_jet = u_abs / a_gap;
    let f_raw = SLIT_STROUHAL * v_jet / js_max(d_h, 1e-4);
    let f_slit = js_min(f_hi, js_max(CONSTRICTION_LOWPASS_HZ, f_raw));
    let f_top = CONSTRICTION_LOWPASS_HZ + (f_slit - CONSTRICTION_LOWPASS_HZ) * w;
    let hp = CONSTRICTION_HIGHPASS_HZ + (hp_target - CONSTRICTION_HIGHPASS_HZ) * w;
    // Wider band, same total power: the Re² source was levelled on the 2600 Hz lowpass.
    // The slit's smaller d_h would also lower Re, but at fricative speed both the slit and the
    // circle sit in the saturated part of that law, and scaling Re by d_h/d_circle (about 0.25)
    // ducked /f/ and /θ/ by 5–20 dB without moving the 4–9 kHz band. The diameter corrects the
    // Strouhal cutoff; the level stays the one the gain was tuned on.
    let comp = sqrt(CONSTRICTION_LOWPASS_HZ / f_top);
    (f_top, hp, comp)
}

/// Where a smooth constriction sits inside the section that holds it, in sections from the centre.
///
/// The section centre is half a bin off whenever the narrowest point lies on a boundary, and it
/// jumps a whole bin when that point crosses one. The female oral grid is 0.60 body-cm, and her
/// /ʃ/ sits about 0.02 cm from the next section back, so before an open vowel the centre steps
/// from behind ≈ 2.45 to ≈ 3.04 body-cm and the teeth weight falls into `1 − smooth(2.6, 4.0)`.
/// A parabola through this section and its open neighbours stays on the constriction (the raw
/// grid sample does not: at the start of /s/ it sits on the incisors and the /θ/ gate cuts the
/// hiss). A sealed neighbour is a contact, not a lower point of the same channel. Clamped to the
/// section, so the jet's branch stays the section that owns the minimum.
fn constriction_offset(areas: &[f64], i: usize) -> f64 {
    let y1 = areas[i];
    let y0 = if i > 0 && areas[i - 1] > 0.0 { areas[i - 1] } else { y1 };
    let y2 = if i + 1 < areas.len() && areas[i + 1] > 0.0 { areas[i + 1] } else { y1 };
    let c = 0.5 * (y0 + y2) - y1;
    if !(c > 1e-12) {
        return 0.0;
    }
    let b = 0.5 * (y2 - y0);
    js_min(0.5, js_max(-0.5, -b / (2.0 * c)))
}

/// Spoken-English biomimetic airway extensions (active only when `set_spoken_english(true)`):
/// - Epiglottic vallecula side pocket (~5.0–5.5 kHz antiresonance, Takemoto et al. 2013)
/// - Sphenoid sinus Helmholtz branch (~0.9–1.1 kHz nasal antiresonance, Dang & Honda 1994)
/// - Passive RC viscothermal high-frequency wall boundary-layer loss (>2.8 kHz, zero DC leak)
/// - Trachea/chest-wall low-frequency wall radiation
const SPOKEN_VALLECULA_PORT_AREA: f64 = 0.24;
const SPOKEN_SPHENOID_PORT_AREA: f64 = 0.10;
const SPOKEN_THERMAL_G: f64 = 3.6e-5;
const SPOKEN_THERMAL_HZ: f64 = 2800.0;
/// Spoken female/child anatomical vocal-fold duct depth (cm per body scale, Titze 1989:
/// ~0.18–0.22 cm vs male 0.30 cm) and membranous slit width factor (0.80× vs male 1.0×).
/// Lowers open-phase glottal inertance & slit resistance so F2/F3 couple cleanly into the
/// lossy subglottal trachea during the open phase while sealing completely when closed.
const SPOKEN_FEMALE_GLOTTAL_LEN: f64 = 0.20;
const SPOKEN_FEMALE_GLOTTAL_SLIT: f64 = 0.80;
/// Spoken-English pharyngeal & oral wall radiation (lowered from constructor 0.55 so sealed
/// voiced stops /b d g/ and taps /ɾ/ drop cleanly while keeping male /n/ murmur > -14 dB re /ɑ/).
pub const SPOKEN_WALL_RADIATION: f64 = 0.26;
/// Spoken-English trachea/chest-wall low-frequency radiation (keeps chest warmth without filling stop closures).
const SPOKEN_TRACHEA_RAD: f64 = 0.08;
/// Real 3D finite spherical-head lip radiation inertance factor (Levine & Schwinger 1948 /
/// Caussé et al. 1984: unflanged/finite-head mouth end-correction is ~0.62× infinite rigid wall).
const SPOKEN_LIP_BAFFLE: f64 = 0.50;
const SPOKEN_LIP_AREA_SCALE: f64 = 1.20;
/// Non-radiated pharyngeal mucosal resonator (~650 Hz, Q = 0.9, R = 18000 dyn·s/cm³):
/// gently damps 500–1000 Hz F1 boom while keeping 2–4 kHz clarity and leaving singing bit-identical.
const SPOKEN_MUCOSA_HZ: f64 = 650.0;
const SPOKEN_MUCOSA_Q: f64 = 0.9;
const SPOKEN_MUCOSA_R: f64 = 18000.0;

#[derive(Clone, Copy, Debug)]
pub struct NoiseGains {
    pub glottis: f64,
    pub constriction: f64,
    pub teeth: f64,
}

#[derive(Clone, Debug)]
pub struct HumanAirway {
    pub net: AirwayNetwork,
    pub tract: HumanVocalTract,
    pub body: HumanBody,
    pub trachea: Tube,
    pub pharynx: Tube,
    pub oral: Tube,
    pub nasal: Tube,
    pub fossa: Tube,
    pub fossa2: Tube,
    pub fossa2_port: usize,
    pub vallecula_cav: usize,
    pub vallecula_port: usize,
    pub sphenoid: usize,
    pub sphenoid_port: usize,
    pub ventricle_cav: usize,
    pub ventricle_port: usize,
    pub sublingual_cav: usize,
    pub sublingual_port: usize,
    pub buccal_cav: usize,
    pub buccal_port: usize,
    sublingual_base_area: f64,
    alv_boost_scale: f64,
    pub lungs: usize,
    pub lung_port: usize,
    /// what the lung port's resistance has over the lower airways' (dyn·s/cm⁵)
    pub lung_port_excess: f64,
    /// one-pole coefficient per internal sample at the corner where the lower airways' inertance
    /// reaches that excess: below it the lungs see the lower airways' resistance, above it the
    /// port's acoustic termination
    pub lung_port_coef: f64,
    pub glottis_port: usize,
    pub velum_port: usize,
    pub rad_lips: usize,
    pub rad_nose: usize,
    pub n_ph: usize,
    pub n_or: usize,
    pub ph_areas: Vec<f64>,
    pub or_areas: Vec<f64>,
    ph_vol: Vec<f64>,
    or_vol: Vec<f64>,
    pub ph_min: Vec<f64>,
    pub or_min: Vec<f64>,
    /// the frame of the last `apply` (None before the first)
    pub frame: Option<HumanFrame>,
    pub ph_len: f64,
    pub or_len: f64,
    /// shortest section (cm) the airway's time step allows, at Courant number 0.97: a pharynx or
    /// oral tube is never shorter than its node count times this. (The node counts are sized for
    /// 0.93; the beatbox's raised larynx already reaches 0.954, stably, and stays as it was.)
    pub dx_stable: f64,
    /// noise gains (tunable)
    pub noise_gain: NoiseGains,
    /// Last constriction/teeth multiplier from glottal state. 1 leaves those
    /// gains bit-identical. Spoken English writes it in `update_noise`.
    pub voice_noise_scale: f64,
    /// When false, `update_noise` does not read glottal state and does not scale.
    spoken_noise: bool,
    jet_continuous: bool,
    /// Copied at control rate, before `apply`, and only while spoken English is on.
    glottal_voicing: f64,
    glottal_abduction: f64,
    /// Acoustic pharynx length multiplier (1.0 = constructor/singing default, bit-identical).
    /// Spoken English uses 1.055 (equivalent to +7% lower pharynx) to warm low-mid cavity
    /// resonance without changing oral consonant places or 1/k³ turbulence scaling.
    spoken_pharynx_scale: f64,
    /// Speaker-profile multipliers applied on top of acoustic tract lengths and nasal coupling.
    /// All default to 1.0 (bit-identical to the stock body).
    profile_pharynx_scale: f64,
    profile_oral_scale: f64,
    profile_pharynx_area_scale: f64,
    profile_oral_area_scale: f64,
    profile_oral_area_taper: f64,
    profile_lip_area_scale: f64,
    profile_mucosa_r: f64,
    profile_mucosa_hz: f64,
    profile_oral_mucosa: f64,
    /// Spoken-English baseline piriform fossa length multiplier (0.80 on female/child, 1.0 on male/non-spoken).
    spoken_fossa_scale: f64,
    profile_fossa_scale: f64,
    profile_fossa_area_scale: f64,
    profile_fossa_asym: f64,
    profile_trachea_area_scale: f64,
    profile_sibilant_band_scale: f64,
    /// Schroeder-Fant 16-mode cosine vocal-tract log-area perturbation (0 = off, bit-identical).
    profile_tract_cos: [f64; 16],
    profile_tract_cos_on: bool,
    /// Precomputed per-section log-area weights (pharynx pre-weighted by `w_epi`; zero alloc in `commit`).
    profile_tract_cos_ph: Vec<f64>,
    profile_tract_cos_or: Vec<f64>,
    /// Precomputed vowel-dependent dynamic cosine basis (cos(πu), cos(2πu), cos(3πu)) built at init.
    dyn_cos_ph: Vec<[f64; 3]>,
    dyn_cos_or: Vec<[f64; 3]>,
    profile_dyn_tract_on: bool,
    profile_dyn_jaw: [f64; 3],
    profile_dyn_tbx: [f64; 2],
    profile_dyn_open_damp: f64,
    pub mod0_mode: u8,
    spoken_bio: bool,
    profile_fold_scale: f64,
    profile_glottal_slit_scale: f64,
    profile_aspiration_hz: Option<f64>,
    profile_voiced_noise_scale: f64,
    /// True once any `set_profile_*` override has touched this airway (so `reset_profile_scales` is a fast no-op otherwise).
    profile_active: bool,
    profile_thermal_scale: f64,
    profile_thermal_hz: f64,
    profile_lip_baffle: f64,
    nasal_coupling: f64,
    tr_len_base: f64,
    tr_area_base: f64,
    na_len_base: f64,
    fossa_len_base: f64,
    fossa_area_base: f64,
    /// Armed state for sealed voiceless oral stop closure and 18 ms release burst envelope.
    /// Zero while `spoken_noise` is false (singing, beatbox, creatures stay bit-identical).
    stop_armed: f64,
    burst_env: f64,
    /// When false, locks the velopharyngeal port shut (0 cm²) to isolate oral-only output.
    /// Default `true` leaves normal nasal coupling bit-identical.
    nasal_enabled: bool,
    /// max area change rate (cm²/s, body-scaled): a physiological guard against geometric jumps
    pub max_area_rate: f64,
    /// additional rate per cm² of current area (1/s)
    pub area_rate_gain: f64,
    /// The last part of a closure is slower than a release: contact spreads over the palate as
    /// tissue compresses, while a release is ballistic. Sealing at the opening rate drove the air
    /// the articulator displaces through a slit that shut within ~1 ms (an audible click). Below
    /// sealHi cm² the closing rate eases from maxAreaRate down to sealRate, and below sealEase it
    /// slows further (∝ √A) so the seal itself is reached smoothly.
    pub seal_rate: f64,
    pub seal_lo: f64,
    pub seal_hi: f64,
    /// below this area (cm²) the closing rate slows with √A, so the seal is reached smoothly
    pub seal_ease: f64,
    /// Lips part from a point, so their gap and width grow together and the area starts slowly
    /// (cm²/s at contact, reaching maxAreaRate by twice sealLo). Opened at the full rate from the
    /// first sample, the flow's slope stepped up, the release's counterpart of the seal's click: a
    /// /p/ read 6-10 dB over the speakers' below 500 Hz, its first millisecond the loudest.
    pub lip_open_rate: f64,
    /// areas committed at the start of the current control step (slew-limit baseline)
    base: Option<[Vec<f64>; 4]>,
    base_dt: f64,
    noise_list: Vec<NoiseSpec>,
    scratch_frame: HumanFrame,
}

/// Experiment 218A. −dV/dt is adiabatic compression behind a seal and a negligible monopole in an
/// open tube; a discrete articulator sweep of an open tract rings F1. Mode 1 scales every pharynx
/// and oral section by one factor of the minimum oral area. Mode 2 scales each section by how open
/// the path from it to the lips is, so a tongue or lip seal keeps the cavity behind it whole.
/// `S` is the residual fraction once the path is wider than `HI` (both edges are × k², cm²).
/// Kept: per-section downstream gate, residual 0.25, open from 0.15 to 0.60 × k².
const VOL_GATE_MODE: u8 = 2;
const VOL_GATE_S: f64 = 0.25;
const VOL_GATE_LO: f64 = 0.15;
const VOL_GATE_HI: f64 = 0.60;

/// Constructor turbulence gains. Glottis stays 6.4e-6 (the fold's own jet). Constriction and
/// teeth were levelled on the male (`k = 1`) and scale as 1/k³.
pub fn constructor_noise_gain(scale: f64) -> NoiseGains {
    NoiseGains { glottis: 6.4e-6, constriction: 1.364e-6 / pow(scale, 3.0), teeth: 3.0e-6 / pow(scale, 3.0) }
}

impl HumanAirway {
    /// `fs`: internal sample rate (Hz).
    pub fn new(fs: f64, body: HumanBody) -> Self {
        let k = body.scale;
        let tract = HumanVocalTract::new(body);
        let mut net = AirwayNetwork::new(fs);
        let dx_min = (C_SOUND / fs) / 0.93;
        // node counts from the shortest expected lengths (larynx raised, lips retracted)
        let ph_min_len = 8.7 * k * (0.55 + 0.45 * body.pharynx) - 1.6 * k;
        let or_min_len = 8.3 * k - 1.0 * k;
        let n_ph = (8.0f64).max((ph_min_len / dx_min).floor()) as usize;
        let n_or = (8.0f64).max((or_min_len / dx_min).floor()) as usize;

        // Adult subglottal acoustic tract: trachea + main bronchi (~17 cm male, scaled with k;
        // Ishizaka, Matsudaira & Kaneko 1976; Cranen & Boves 1987; Lulich 2010). Moves Sg1 down
        // from ~750 Hz (12 cm trachea-only) into the physiological 550–620 Hz band (exp 223).
        let tr_len = 17.0 * k;
        let tr_a = 2.5 * k * k;
        let trachea = net.add_tube(TubeSpec::new("trachea", js_max(6.0, (tr_len / js_max(dx_min, 0.9 * k)).floor()) as usize, tr_len, Area::Uniform(tr_a)).wall(Some(WALL_TRACHEA)));
        let pharynx = net.add_tube(TubeSpec::new("pharynx", n_ph, 8.8 * k, Area::Uniform(3.0 * k * k)).wall(Some(WALL_CHEEK)).radiating(TRACT_WALL_RADIATION).perimeter(1.25));
        let oral = net.add_tube(TubeSpec::new("oral", n_or, 8.3 * k, Area::Uniform(3.0 * k * k)).wall(Some(WALL_CHEEK)).radiating(TRACT_WALL_RADIATION).perimeter(1.5));
        let na_len = 11.4 * k;
        let n_na = js_max(8.0, (na_len / js_max(dx_min, 0.5 * k)).floor()) as usize;
        let na_areas: Vec<f64> = (0..n_na)
            .map(|i| {
                let u = (i as f64 + 0.5) / n_na as f64;
                let a = if u < 0.18 {
                    2.6
                } else if u < 0.75 {
                    2.0 - 0.6 * (u - 0.18)
                } else if u < 0.9 {
                    1.4
                } else {
                    1.0
                };
                a * k * k
            })
            .collect();
        let nasal = net.add_tube(TubeSpec::new("nasal", n_na, na_len, Area::Profile(na_areas)).wall(Some(WALL_NASAL)).perimeter(NASAL_PERIMETER).viscous(NASAL_VISCOUS));
        // three sections where they fit the time step: a child's 1.5 cm fossa in a 64 kHz airway
        // (a 16 or 32 kHz device) had 0.49 cm sections, Courant number 1.09, and the voice rang 3x loud
        let n_fo = js_max(1.0, js_min(3.0, (2.0 * k / dx_min).floor())) as usize;
        let fossa = net.add_tube(TubeSpec::new("piriform", n_fo, 2.0 * k, Area::Uniform(0.9 * k * k)).wall(Some(WALL_CHEEK)).perimeter(1.3));
        // Spoken-English biomimetic side cavities (1 node each, CFL-safe at all device rates,
        // dormant at construction so singing, beatbox, creatures, and set_spoken_english(false)
        // stay bit-identical).
        let val_vol = 0.50 * k * k * k;
        let val_len = js_max(cbrt(val_vol), dx_min * 1.1);
        let vallecula_cav = net.add_tube(TubeSpec::new("vallecula", 1, val_len, Area::Uniform(val_vol / val_len)).wall(Some(WALL_CHEEK)).perimeter(1.2)).first_node();
        let sph_vol = 7.0 * k * k * k;
        let sph_len = js_max(cbrt(sph_vol), dx_min * 1.1);
        let sphenoid = net.add_tube(TubeSpec::new("sphenoid", 1, sph_len, Area::Uniform(sph_vol / sph_len)).wall(Some(WALL_NASAL)).perimeter(1.4)).first_node();
        // Second piriform fossa branch for speaker-specific L/R asymmetric double antiresonance
        // (Dang & Honda 1997; Takemoto et al. 2006). Dormant until `fossa_asym != 1.0`.
        let fossa2 = net.add_tube(TubeSpec::new("piriform2", n_fo, 2.0 * k, Area::Uniform(0.45 * k * k)).wall(Some(WALL_CHEEK)).perimeter(1.3));
        // Route A v2 anatomical side-branch cavities (all dormant until explicitly enabled via
        // `SpokenV2Tuning` so stock/singing/creatures stay 100% bit-identical):
        // - Morgagni's laryngeal ventricle (Takemoto et al. 2006)
        // - Sublingual cavity (Espy-Wilson et al. 2000; Takemoto 2010)
        // - Bilateral buccal cheek pockets (expands F2/F3 damping)
        let vent_vol = 0.28 * k * k * k;
        let vent_len = js_max(cbrt(vent_vol), dx_min * 1.1);
        let ventricle_cav = net.add_tube(TubeSpec::new("ventricle", 1, vent_len, Area::Uniform(vent_vol / vent_len)).wall(Some(WALL_CHEEK)).perimeter(1.4)).first_node();
        let sub_vol = 0.85 * k * k * k;
        let sub_len = js_max(cbrt(sub_vol), dx_min * 1.1);
        let sublingual_cav = net.add_tube(TubeSpec::new("sublingual", 1, sub_len, Area::Uniform(sub_vol / sub_len)).wall(Some(WALL_CHEEK)).perimeter(1.3)).first_node();
        let buc_vol = 1.35 * k * k * k;
        let buc_len = js_max(cbrt(buc_vol), dx_min * 1.1);
        let buccal_cav = net.add_tube(TubeSpec::new("buccal", 1, buc_len, Area::Uniform(buc_vol / buc_len)).wall(Some(WALL_CHEEK)).perimeter(1.5)).first_node();

        let lungs = net.add_pressure_node("lungs");
        // half the trachea's characteristic impedance terminates its sound. That's a value for waves,
        // not for the steady flow: at /ʃ/'s 0.5 L/s it took 4 of the lungs' 8 cmH₂O
        let r_ac = (0.5 * RHO * C_SOUND) / tr_a;
        let lung_port = net.add_port(lungs, trachea.first_node(), PortSpec::new(tr_a, 1.0).kinetic(0.0, 0.0).resistance(r_ac));
        let lung_port_excess = r_ac - LOWER_AIRWAY_R * (CM_H2O / 1000.0) / (k * k * k);
        let lung_port_coef = 1.0 - exp((-lung_port_excess * k / LOWER_AIRWAY_L) / fs);
        let glottis_port = net.add_port(trachea.last_node(), pharynx.first_node(), PortSpec::new(0.0, 0.3 * k).kinetic(0.37, 1.0).slit(1.4 * k));
        net.connect(pharynx.last_node(), oral.first_node());
        let velum_port = net.add_port(pharynx.last_node(), nasal.first_node(), PortSpec::new(0.0, 1.0 * k).kinetic(0.3, 0.8));
        // piriform fossae branch off ≈2.6 cm above the glottis
        let fossa_node = pharynx.node(((n_ph - 1) as f64).min(js_round((2.6 / 8.8) * n_ph as f64)) as usize);
        net.connect(fossa_node, fossa.first_node());
        let fossa2_port = net.add_port(fossa_node, fossa2.first_node(), PortSpec::new(0.45 * k * k, 0.35 * k).kinetic(0.0, 0.0).no_half_sections());
        // vallecula pocket ≈4.2 cm above glottis (between tongue root and epiglottis)
        let val_node = pharynx.node(((n_ph - 1) as f64).min(js_round((4.2 / 8.8) * n_ph as f64)) as usize);
        let vallecula_port = net.add_port(val_node, vallecula_cav, PortSpec::new(0.0, 0.45 * k).kinetic(0.0, 0.0).no_half_sections());
        // maxillary sinus (Helmholtz) on the nasal cavity
        let sinus = net.add_cavity("sinus", 14.0 * k * k * k, None);
        net.add_port(nasal.node(js_round(n_na as f64 * 0.45) as usize), sinus, PortSpec::new(0.12 * k * k, 0.5 * k).kinetic(0.0, 0.0).no_half_sections());
        // sphenoid sinus (Helmholtz, ~1 kHz) on posterior nasal roof
        let sphenoid_port = net.add_port(nasal.node(js_round(n_na as f64 * 0.20) as usize), sphenoid, PortSpec::new(0.0, 0.45 * k).kinetic(0.0, 0.0).no_half_sections());
        // Route A v2 dormant side-branch ports
        let ventricle_port = net.add_port(pharynx.node(1.min(n_ph - 1)), ventricle_cav, PortSpec::new(0.0, 0.30 * k).kinetic(0.0, 0.0).no_half_sections());
        let sublingual_port = net.add_port(oral.node(((n_or as f64 * 0.68) as usize).min(n_or - 1)), sublingual_cav, PortSpec::new(0.0, 0.50 * k).kinetic(0.0, 0.0).no_half_sections());
        let buccal_port = net.add_port(oral.node(((n_or as f64 * 0.42) as usize).min(n_or - 1)), buccal_cav, PortSpec::new(0.0, 0.60 * k).kinetic(0.0, 0.0).no_half_sections());
        let rad_lips = net.add_radiation(oral.last_node());
        let rad_nose = net.add_radiation(nasal.last_node());
        net.finalize();
        // Keep spoken-only side cavities dormant until activated
        net.set_branch_active(vallecula_port, false);
        net.set_branch_active(sphenoid_port, false);
        net.set_branch_active(fossa2_port, false);
        net.set_branch_active(ventricle_port, false);
        net.set_branch_active(sublingual_port, false);
        net.set_branch_active(buccal_port, false);
        // Pharynx then oral are contiguous and ordered glottis → lips, so a backward scan is the
        // downstream minimum. Thresholds are body-scaled cm². Mode 0 would leave the source whole.
        if VOL_GATE_MODE != 0 {
            let k2 = k * k;
            net.set_volume_gate(pharynx.first_node(), oral.last_node() + 1, oral.first_node(), oral.last_node() + 1, VOL_GATE_LO * k2, VOL_GATE_HI * k2, VOL_GATE_S, VOL_GATE_MODE);
        }
        // Closed-phase sheen injects into the epilarynx, gated by the glottal port. Gain stays 0
        // until spoken English asks for it.
        net.configure_sheen(pharynx.branch(1), glottis_port);
        let n_tot_dyn = (n_ph + n_or).max(1) as f64;
        let d_ph_dyn = n_ph.saturating_sub(1).max(1) as f64;
        let mut dyn_cos_ph = Vec::with_capacity(n_ph);
        for i in 0..n_ph {
            let u = (i as f64 + 0.5) / n_tot_dyn;
            let w_epi = smooth(0.02, 0.14, i as f64 / d_ph_dyn);
            dyn_cos_ph.push([w_epi * cos(PI * u), w_epi * cos(2.0 * PI * u), w_epi * cos(3.0 * PI * u)]);
        }
        let mut dyn_cos_or = Vec::with_capacity(n_or);
        for i in 0..n_or {
            let u = ((n_ph + i) as f64 + 0.5) / n_tot_dyn;
            dyn_cos_or.push([cos(PI * u), cos(2.0 * PI * u), cos(3.0 * PI * u)]);
        }
        HumanAirway {
            net,
            tract,
            body,
            trachea,
            pharynx,
            oral,
            nasal,
            fossa,
            fossa2,
            fossa2_port,
            vallecula_cav,
            vallecula_port,
            sphenoid,
            sphenoid_port,
            ventricle_cav,
            ventricle_port,
            sublingual_cav,
            sublingual_port,
            buccal_cav,
            buccal_port,
            sublingual_base_area: 0.0,
            alv_boost_scale: 1.0,
            lungs,
            lung_port,
            lung_port_excess,
            lung_port_coef,
            glottis_port,
            velum_port,
            rad_lips,
            rad_nose,
            n_ph,
            n_or,
            ph_areas: vec![0.0; n_ph],
            or_areas: vec![0.0; n_or],
            ph_vol: vec![0.0; n_ph],
            or_vol: vec![0.0; n_or],
            ph_min: vec![0.0; n_ph],
            or_min: vec![0.0; n_or],
            frame: None,
            ph_len: 8.8,
            or_len: 8.3,
            dx_stable: (C_SOUND / fs) / 0.97,
            // glottis 6.4e-6 = the old 3.2e-6 × 2: with the band at 2500 Hz the source loses high
            // power, and this restores /h/'s level (experiment 108). The two supraglottal gains
            // were levelled on the male (k = 1). Re² noise scales as 1/k³ (experiment 200): his
            // stay put, hers (k = 0.9) rise ×1.37, a child's (k = 0.74) ×2.47. Glottal aspiration
            // is the fold's own jet and is not part of that scale.
            noise_gain: constructor_noise_gain(k),
            voice_noise_scale: 1.0,
            spoken_noise: false,
            jet_continuous: false,
            glottal_voicing: 0.0,
            glottal_abduction: 0.0,
            spoken_pharynx_scale: 1.0,
            profile_pharynx_scale: 1.0,
            profile_oral_scale: 1.0,
            profile_pharynx_area_scale: 1.0,
            profile_oral_area_scale: 1.0,
            profile_oral_area_taper: 0.0,
            profile_lip_area_scale: 1.0,
            profile_mucosa_r: 1.0,
            profile_mucosa_hz: SPOKEN_MUCOSA_HZ,
            profile_oral_mucosa: 0.0,
            spoken_fossa_scale: 1.0,
            profile_fossa_scale: 1.0,
            profile_fossa_area_scale: 1.0,
            profile_fossa_asym: 1.0,
            profile_trachea_area_scale: 1.0,
            profile_sibilant_band_scale: 1.0,
            profile_tract_cos: [0.0; 16],
            profile_tract_cos_on: false,
            profile_tract_cos_ph: vec![0.0; n_ph],
            profile_tract_cos_or: vec![0.0; n_or],
            dyn_cos_ph,
            dyn_cos_or,
            profile_dyn_tract_on: false,
            profile_dyn_jaw: [0.0; 3],
            profile_dyn_tbx: [0.0; 2],
            profile_dyn_open_damp: 0.0,
            mod0_mode: 0,
            spoken_bio: false,
            profile_fold_scale: 1.0,
            profile_glottal_slit_scale: 1.0,
            profile_aspiration_hz: None,
            profile_voiced_noise_scale: 1.0,
            profile_active: false,
            profile_thermal_scale: 1.0,
            profile_thermal_hz: SPOKEN_THERMAL_HZ,
            profile_lip_baffle: 1.0,
            nasal_coupling: 1.0,
            tr_len_base: tr_len,
            tr_area_base: tr_a,
            na_len_base: na_len,
            fossa_len_base: 2.0 * k,
            fossa_area_base: 0.9 * k * k,
            stop_armed: 0.0,
            burst_env: 0.0,
            nasal_enabled: true,
            max_area_rate: 45.0,
            area_rate_gain: 40.0,
            seal_rate: 5.0,
            seal_lo: 0.03,
            seal_hi: 0.4,
            seal_ease: 0.03,
            lip_open_rate: 7.0,
            base: Some([vec![0.0; n_ph], vec![0.0; n_or], vec![0.0; n_ph], vec![0.0; n_or]]),
            base_dt: 0.0,
            noise_list: Vec::with_capacity(8),
            scratch_frame: HumanFrame::with_capacity(),
        }
    }

    /// Pharynx and oral yielding walls. Trachea, piriform fossa, nose and sinus stay as built.
    /// No allocation. Spoken English calls this; singing never does.
    pub fn set_pharynx_oral_walls(&mut self, pharynx: WallParams, oral: WallParams) {
        self.net.set_tube_wall(self.pharynx, pharynx);
        self.net.set_tube_wall(self.oral, oral);
    }

    /// Spoken-English nasal loss: mucosa, a higher viscous factor, a smaller nostril,
    /// and a high-frequency pole on nasal radiation. `false` restores the constructor
    /// tube (wall, viscous 2.5, full aperture, no pole), which is what singing and a
    /// voice that never calls this already have. No allocation.
    pub fn set_spoken_nasal(&mut self, on: bool) {
        if on {
            self.net.set_tube_wall(self.nasal, SPOKEN_NASAL_WALL);
            self.net.set_tube_viscous(self.nasal, SPOKEN_NASAL_VISCOUS);
            self.net.set_tube_perimeter(self.nasal, SPOKEN_NASAL_PERIMETER);
            self.net.set_nose_radiation(self.rad_nose, SPOKEN_NOSE_APERTURE, SPOKEN_NOSE_LP_HZ);
        } else {
            self.net.set_tube_wall(self.nasal, WALL_NASAL);
            self.net.set_tube_viscous(self.nasal, NASAL_VISCOUS);
            self.net.set_tube_perimeter(self.nasal, NASAL_PERIMETER);
            self.net.set_nose_radiation(self.rad_nose, 1.0, 0.0);
        }
    }

    /// Spoken-English turbulence follows the folds. Off restores scale 1 and
    /// `update_noise` stops reading glottal state, which is the constructor path.
    pub fn set_spoken_noise(&mut self, on: bool) {
        self.spoken_noise = on;
        if !on {
            self.voice_noise_scale = 1.0;
            self.stop_armed = 0.0;
            self.burst_env = 0.0;
        }
    }

    /// Glottal state for the noise scale, sampled before this control's `apply`.
    pub fn set_glottal_drive(&mut self, voicing: f64, abduction: f64) {
        self.glottal_voicing = voicing;
        self.glottal_abduction = abduction;
    }

    /// Acoustic pharynx length multiplier applied only in the wave solver.
    /// `1.0` leaves the constructor/singing path bit-identical. No allocation.
    pub fn set_spoken_pharynx_scale(&mut self, scale: f64) {
        self.spoken_pharynx_scale = scale.clamp(0.85, 1.25);
    }

    /// Current acoustic pharynx length multiplier.
    pub fn spoken_pharynx_scale(&self) -> f64 {
        self.spoken_pharynx_scale
    }

    /// Enable (`true`, default) or close (`false`) velopharyngeal nasal-cavity coupling. No allocation.
    pub fn set_nasal_enabled(&mut self, on: bool) {
        self.nasal_enabled = on;
    }

    /// Whether nasal-cavity coupling through the velum is enabled.
    pub fn nasal_enabled(&self) -> bool {
        self.nasal_enabled
    }

    /// Spoken-English biomimetic airway extensions: epiglottic vallecula (~5.0–5.5 kHz),
    /// sphenoid sinus (~0.9–1.1 kHz), passive RC viscothermal wall damping (>2.8 kHz, zero DC leak),
    /// and trachea/chest-wall low-frequency radiation. `false` restores the exact constructor airway
    /// with zero allocation so singing, beatbox, and creatures stay bit-identical.
    pub fn set_spoken_biomimetic(&mut self, on: bool) {
        self.spoken_bio = on;
        let k2 = self.body.scale * self.body.scale;
        if on {
            self.net.set_branch_active(self.vallecula_port, true);
            self.net.set_port_target(self.vallecula_port, SPOKEN_VALLECULA_PORT_AREA * k2);
            self.net.set_branch_active(self.sphenoid_port, true);
            self.net.set_port_target(self.sphenoid_port, SPOKEN_SPHENOID_PORT_AREA * k2);
            self.net.set_thermal_loss(SPOKEN_THERMAL_G, SPOKEN_THERMAL_HZ, &[self.pharynx, self.oral, self.nasal]);
            self.net.set_tube_wall_radiation(self.trachea, SPOKEN_TRACHEA_RAD);
            self.net.set_flanagan_rad_out(true);
            self.net.set_lip_radiation_baffle(SPOKEN_LIP_BAFFLE);
            self.profile_lip_area_scale = SPOKEN_LIP_AREA_SCALE;
            let w = 2.0 * PI * SPOKEN_MUCOSA_HZ;
            let m = SPOKEN_MUCOSA_Q * SPOKEN_MUCOSA_R / w;
            let k = m * w * w;
            self.net.set_mucosa(&[self.pharynx], m, SPOKEN_MUCOSA_R, k);
            // Adult female/child piriform fossa is anatomically shallower (~1.45 cm vs 2.0 cm male,
            // Dang & Honda 1997), placing its antiresonance near ~4.8 kHz above female F4 (~3.9 kHz)
            // instead of notching F4 at 3.8 kHz. Use open_phase >= 0.065 (female >= 0.50) so
            // blended male presets keep adult male fossa geometry.
            if self.body.open_phase >= 0.065 {
                self.spoken_fossa_scale = 0.80;
                let flen = js_max(self.fossa_len_base * self.spoken_fossa_scale, self.fossa.n as f64 * self.dx_stable);
                self.net.set_tube_length(self.fossa, flen);
            } else {
                self.spoken_fossa_scale = 1.0;
            }
        } else {
            self.spoken_fossa_scale = 1.0;
            self.profile_lip_area_scale = 1.0;
            self.net.set_branch_active(self.vallecula_port, false);
            self.net.set_branch_active(self.sphenoid_port, false);
            self.net.set_thermal_loss(0.0, 0.0, &[]);
            self.net.set_tube_wall_radiation(self.trachea, 0.0);
            self.net.set_flanagan_rad_out(false);
            self.net.set_lip_radiation_baffle(1.0);
            self.net.set_mucosa(&[], 0.0, 0.0, 0.0);
            if self.body.open_phase >= 0.02 {
                self.net.set_tube_length(self.fossa, self.fossa_len_base);
            }
        }
        self.apply_glottis_port_geometry();
    }

    fn apply_glottis_port_geometry(&mut self) {
        // Anatomical thinner & shorter female/child vocal folds while spoken (Titze 1989);
        // male (`open_phase` near 0) and `set_spoken_english(false)` keep the constructor duct & slit.
        let female = self.body.open_phase >= 0.02;
        let mut len = if self.spoken_bio && female { SPOKEN_FEMALE_GLOTTAL_LEN } else { 0.30 } * self.body.scale;
        let mut slit = (1.4 * self.body.scale) * if self.spoken_bio && female { SPOKEN_FEMALE_GLOTTAL_SLIT } else { 1.0 };
        if self.profile_fold_scale != 1.0 {
            len *= self.profile_fold_scale;
            slit *= self.profile_fold_scale;
        }
        if self.profile_glottal_slit_scale != 1.0 {
            slit *= self.profile_glottal_slit_scale;
        }
        self.net.set_port_length(self.glottis_port, len);
        self.net.set_port_slit(self.glottis_port, slit);
    }

    /// Zero-allocation speaker-profile vocal-fold aerodynamic length/slit multiplier (`0.50..1.65`).
    pub fn set_profile_fold_scale(&mut self, scale: Option<f64>) {
        if let Some(s) = scale {
            self.profile_active = true;
            self.profile_fold_scale = s.clamp(0.50, 1.65);
            self.apply_glottis_port_geometry();
        }
    }

    /// Zero-allocation speaker-profile glottal slit width multiplier (`0.50..1.80`), independent of fold length.
    pub fn set_profile_glottal_slit_scale(&mut self, scale: Option<f64>) {
        if let Some(s) = scale {
            self.profile_active = true;
            self.profile_glottal_slit_scale = s.clamp(0.50, 1.80);
            self.apply_glottis_port_geometry();
        }
    }

    /// Zero-allocation speaker-profile glottal aspiration bandpass center override (`900..4800` Hz).
    pub fn set_profile_aspiration_hz(&mut self, hz: Option<f64>) {
        if let Some(f) = hz {
            self.profile_active = true;
            self.profile_aspiration_hz = Some(f.clamp(900.0, 4800.0));
        }
    }

    /// Zero-allocation speaker-profile voiced fricative/constriction turbulence multiplier (`0.25..2.20`).
    pub fn set_profile_voiced_noise_scale(&mut self, scale: Option<f64>) {
        if let Some(s) = scale {
            self.profile_active = true;
            self.profile_voiced_noise_scale = s.clamp(0.25, 2.20);
        }
    }

    /// Zero-allocation dynamic vowel-dependent vocal-tract cosine & bandwidth overrides.
    pub fn set_profile_dyn_tract(
        &mut self,
        jaw_c1: Option<f64>,
        jaw_c2: Option<f64>,
        jaw_c3: Option<f64>,
        tbx_c1: Option<f64>,
        tbx_c2: Option<f64>,
        open_damp: Option<f64>,
    ) {
        if jaw_c1.is_none() && jaw_c2.is_none() && jaw_c3.is_none() && tbx_c1.is_none() && tbx_c2.is_none() && open_damp.is_none() {
            return;
        }
        self.profile_active = true;
        if let Some(v) = jaw_c1 {
            self.profile_dyn_jaw[0] = v.clamp(-0.35, 0.35);
        }
        if let Some(v) = jaw_c2 {
            self.profile_dyn_jaw[1] = v.clamp(-0.35, 0.35);
        }
        if let Some(v) = jaw_c3 {
            self.profile_dyn_jaw[2] = v.clamp(-0.35, 0.35);
        }
        if let Some(v) = tbx_c1 {
            self.profile_dyn_tbx[0] = v.clamp(-0.35, 0.35);
        }
        if let Some(v) = tbx_c2 {
            self.profile_dyn_tbx[1] = v.clamp(-0.35, 0.35);
        }
        if let Some(v) = open_damp {
            self.profile_dyn_open_damp = v.clamp(-0.65, 1.50);
            if self.profile_dyn_open_damp == 0.0 {
                self.net.set_tube_viscous(self.pharynx, 1.0);
                self.net.set_tube_viscous(self.oral, 1.0);
            }
        }
        self.profile_dyn_tract_on = self.profile_dyn_jaw.iter().any(|&x| x != 0.0)
            || self.profile_dyn_tbx.iter().any(|&x| x != 0.0)
            || self.profile_dyn_open_damp != 0.0;
    }

    /// Current profile pharynx length multiplier (`1.0` when unset).
    #[inline]
    pub fn profile_pharynx_scale(&self) -> f64 {
        self.profile_pharynx_scale
    }

    /// Current profile oral cavity length multiplier (`1.0` when unset).
    #[inline]
    pub fn profile_oral_scale(&self) -> f64 {
        self.profile_oral_scale
    }

    /// Zero-allocation speaker-profile acoustic tract & nasal-coupling overrides.
    /// Every scaled tube length is clamped above `n * dx_stable` so Courant number stays <= 0.97
    /// across all sample rates (16–96 kHz).
    pub fn set_profile_tract_scales(
        &mut self,
        pharynx: Option<f64>,
        oral: Option<f64>,
        trachea: Option<f64>,
        nasal: Option<f64>,
        nasal_coupling: Option<f64>,
    ) {
        if let Some(p) = pharynx {
            self.profile_pharynx_scale = p.clamp(0.80, 1.25);
            self.profile_active = true;
        }
        if let Some(o) = oral {
            self.profile_oral_scale = o.clamp(0.82, 1.22);
            self.profile_active = true;
        }
        if let Some(tr) = trachea {
            let tr = tr.clamp(0.75, 1.35);
            let len = js_max(self.tr_len_base * tr, self.trachea.n as f64 * self.dx_stable);
            self.net.set_tube_length(self.trachea, len);
            self.profile_active = true;
        }
        if let Some(na) = nasal {
            let na = na.clamp(0.75, 1.35);
            let len = js_max(self.na_len_base * na, self.nasal.n as f64 * self.dx_stable);
            self.net.set_tube_length(self.nasal, len);
            self.profile_active = true;
        }
        if let Some(nc) = nasal_coupling {
            self.nasal_coupling = nc.clamp(0.35, 1.80);
            self.profile_active = true;
        }
    }

    /// Zero-allocation speaker-profile side-cavity, viscothermal, and chest-radiation overrides.
    pub fn set_profile_biomimetic_overrides(
        &mut self,
        vallecula_scale: Option<f64>,
        sphenoid_scale: Option<f64>,
        thermal_loss_scale: Option<f64>,
        trachea_rad: Option<f64>,
    ) {
        let k2 = self.body.scale * self.body.scale;
        if let Some(vs) = vallecula_scale {
            self.profile_active = true;
            let vs = vs.clamp(0.0, 2.5);
            if vs <= 0.0 {
                self.net.set_branch_active(self.vallecula_port, false);
            } else {
                self.net.set_branch_active(self.vallecula_port, true);
                self.net.set_port_target(self.vallecula_port, SPOKEN_VALLECULA_PORT_AREA * vs * k2);
            }
        }
        if let Some(ss) = sphenoid_scale {
            self.profile_active = true;
            let ss = ss.clamp(0.0, 2.5);
            if ss <= 0.0 {
                self.net.set_branch_active(self.sphenoid_port, false);
            } else {
                self.net.set_branch_active(self.sphenoid_port, true);
                self.net.set_port_target(self.sphenoid_port, SPOKEN_SPHENOID_PORT_AREA * ss * k2);
            }
        }
        if let Some(ts) = thermal_loss_scale {
            self.profile_active = true;
            self.profile_thermal_scale = ts.clamp(0.0, 2.5);
            if self.profile_thermal_scale <= 0.0 {
                self.net.set_thermal_loss(0.0, 0.0, &[]);
            } else {
                self.net.set_thermal_loss(
                    SPOKEN_THERMAL_G * self.profile_thermal_scale,
                    self.profile_thermal_hz,
                    &[self.pharynx, self.oral, self.nasal],
                );
            }
        }
        if let Some(tr) = trachea_rad {
            self.profile_active = true;
            self.net.set_tube_wall_radiation(self.trachea, tr.clamp(0.0, 0.50));
        }
    }

    /// Zero-allocation speaker-profile thermal boundary-layer corner frequency override (Hz).
    /// Only updates active thermal loss so non-spoken voices never gain hidden damping.
    pub fn set_profile_thermal_hz(&mut self, hz: Option<f64>) {
        if let Some(f) = hz {
            self.profile_active = true;
            self.profile_thermal_hz = f.clamp(1100.0, 6500.0);
            if self.profile_thermal_scale > 0.0 && self.net.thermal_loss() > 0.0 {
                self.net.set_thermal_loss(
                    SPOKEN_THERMAL_G * self.profile_thermal_scale,
                    self.profile_thermal_hz,
                    &[self.pharynx, self.oral, self.nasal],
                );
            }
        }
    }

    /// Zero-allocation speaker-profile Flanagan lip-baffle inertance multiplier.
    pub fn set_profile_lip_baffle(&mut self, baffle: Option<f64>) {
        if let Some(b) = baffle {
            self.profile_active = true;
            self.profile_lip_baffle = b.clamp(0.20, 2.20);
            self.net.set_lip_radiation_baffle(self.profile_lip_baffle);
        }
    }

    /// Zero-allocation Schroeder-Fant 16-mode cosine vocal-tract log-area basis coefficients.
    /// Precomputes per-section log-area tables in place so `commit()` runs zero trig per control step.
    pub fn set_profile_tract_cos(&mut self, coeffs: [Option<f64>; 16]) {
        let mut touched = false;
        for (i, c) in coeffs.iter().enumerate() {
            if let Some(v) = c {
                self.profile_tract_cos[i] = v.clamp(-0.35, 0.35);
                touched = true;
            }
        }
        if touched {
            self.profile_active = true;
            self.profile_tract_cos_on = self.profile_tract_cos.iter().any(|&x| x != 0.0);
            if !self.profile_tract_cos_on {
                self.profile_tract_cos_ph.fill(0.0);
                self.profile_tract_cos_or.fill(0.0);
                return;
            }
            let c = self.profile_tract_cos;
            let eval_cos = |u: f64| -> f64 {
                let c1 = cos(PI * u);
                let mut t_prev = 1.0;
                let mut t_cur = c1;
                let mut sum = c[0] * t_cur;
                let mut m = 1usize;
                while m < 16 {
                    let t_next = 2.0 * c1 * t_cur - t_prev;
                    sum += c[m] * t_next;
                    t_prev = t_cur;
                    t_cur = t_next;
                    m += 1;
                }
                clamp(sum, -0.52, 0.52)
            };
            let n_tot = (self.n_ph + self.n_or).max(1) as f64;
            let d_ph = (self.n_ph.saturating_sub(1).max(1)) as f64;
            for i in 0..self.n_ph {
                let u = (i as f64 + 0.5) / n_tot;
                // Keep glottis junction node 0 safe while letting cosines sculpt the epilarynx/hypopharynx
                // (first 2.5 cm above glottis — primary generator of F4/F5 speaker individuality).
                let w_epi = smooth(0.02, 0.14, i as f64 / d_ph);
                self.profile_tract_cos_ph[i] = eval_cos(u) * w_epi;
            }
            for i in 0..self.n_or {
                let u = ((self.n_ph + i) as f64 + 0.5) / n_tot;
                self.profile_tract_cos_or[i] = eval_cos(u);
            }
        }
    }

    /// Zero-allocation speaker-profile overrides for the pharyngeal (+ optional oral) mucosal resonator.
    /// Only updates an already-active mucosal resonator so non-spoken voices stay untouched.
    pub fn set_profile_mucosa(&mut self, r_scale: Option<f64>, hz: Option<f64>, oral_mucosa: Option<f64>) {
        if r_scale.is_none() && hz.is_none() && oral_mucosa.is_none() {
            return;
        }
        self.profile_active = true;
        if let Some(rs) = r_scale {
            self.profile_mucosa_r = rs.clamp(0.14, 2.40);
        }
        if let Some(f) = hz {
            self.profile_mucosa_hz = f.clamp(450.0, 950.0);
        }
        if let Some(om) = oral_mucosa {
            self.profile_oral_mucosa = om.clamp(0.0, 1.0);
        }
        if self.net.mucosa_active() {
            let r = SPOKEN_MUCOSA_R * self.profile_mucosa_r;
            let w = 2.0 * PI * self.profile_mucosa_hz;
            let m = SPOKEN_MUCOSA_Q * r / w;
            let k = m * w * w;
            if self.profile_oral_mucosa > 0.0 {
                self.net.set_mucosa_weighted(&[(self.pharynx, 1.0), (self.oral, self.profile_oral_mucosa)], m, r, k);
            } else {
                self.net.set_mucosa(&[self.pharynx], m, r, k);
            }
        }
    }

    /// Zero-allocation speaker-profile cross-sectional area morphology multipliers.
    pub fn set_profile_area_scales(&mut self, pharynx_area: Option<f64>, oral_area: Option<f64>, oral_taper: Option<f64>, lip_area: Option<f64>) {
        if let Some(p) = pharynx_area {
            self.profile_pharynx_area_scale = p.clamp(0.55, 1.75);
            self.profile_active = true;
        }
        if let Some(o) = oral_area {
            self.profile_oral_area_scale = o.clamp(0.55, 1.75);
            self.profile_active = true;
        }
        if let Some(ot) = oral_taper {
            self.profile_oral_area_taper = ot.clamp(-0.45, 0.45);
            self.profile_active = true;
        }
        if let Some(l) = lip_area {
            self.profile_lip_area_scale = l.clamp(0.50, 1.85);
            self.profile_active = true;
        }
    }

    /// Zero-allocation speaker-profile piriform fossa length, area, and L/R asymmetry overrides.
    pub fn set_profile_fossa(&mut self, len_scale: Option<f64>, area_scale: Option<f64>, asym: Option<f64>) {
        if len_scale.is_none() && area_scale.is_none() && asym.is_none() {
            return;
        }
        self.profile_active = true;
        if let Some(ls) = len_scale {
            self.profile_fossa_scale = ls.clamp(0.60, 1.60);
        }
        if let Some(ar) = area_scale {
            self.profile_fossa_area_scale = ar.clamp(0.40, 2.00);
        }
        if let Some(ay) = asym {
            self.profile_fossa_asym = ay.clamp(0.72, 1.38);
        }
        let min_len = self.fossa.n as f64 * self.dx_stable;
        let base_len = self.fossa_len_base * self.spoken_fossa_scale * self.profile_fossa_scale;
        let total_area = self.fossa_area_base * self.profile_fossa_area_scale;
        let n = self.fossa.n.min(8);
        if (self.profile_fossa_asym - 1.0).abs() > 1e-4 {
            let l1 = js_max(base_len * self.profile_fossa_asym, min_len);
            let l2 = js_max(base_len / self.profile_fossa_asym, min_len);
            let half_a = 0.5 * total_area;
            let a = [half_a; 8];
            self.net.set_tube_targets(self.fossa, &a[..n], Some(l1), None);
            self.net.set_tube_targets(self.fossa2, &a[..n], Some(l2), None);
            self.net.set_port_target(self.fossa2_port, half_a);
            self.net.set_branch_active(self.fossa2_port, true);
        } else {
            let len = js_max(base_len, min_len);
            let a = [total_area; 8];
            self.net.set_tube_targets(self.fossa, &a[..n], Some(len), None);
            self.net.set_branch_active(self.fossa2_port, false);
        }
    }

    /// Zero-allocation speaker-profile subglottal trachea cross-sectional area multiplier (`Sg1/Sg2` coupling).
    pub fn set_profile_trachea_area(&mut self, area_scale: Option<f64>) {
        if let Some(s) = area_scale {
            self.profile_active = true;
            self.profile_trachea_area_scale = s.clamp(0.55, 1.75);
            let tr_a = self.tr_area_base * self.profile_trachea_area_scale;
            let buf = [tr_a; 64];
            let n = self.trachea.n.min(64);
            self.net.set_tube_targets(self.trachea, &buf[..n], None, None);
        }
    }

    /// Zero-allocation speaker-profile sibilant / teeth turbulence band multiplier.
    pub fn set_profile_sibilant_band(&mut self, scale: Option<f64>) {
        if let Some(s) = scale {
            self.profile_active = true;
            self.profile_sibilant_band_scale = s.clamp(0.72, 1.35);
        }
    }

    /// Zero-allocation Route A v2 anatomical side-branch cavities (0 = dormant, bit-identical).
    pub fn set_v2_organs(&mut self, ventricle_area: f64, sublingual_area: f64, buccal_area: f64) {
        let k2 = self.body.scale * self.body.scale;
        let va = clamp(ventricle_area, 0.0, 0.50);
        if va > 0.0 {
            self.net.set_branch_active(self.ventricle_port, true);
            self.net.set_port_target(self.ventricle_port, va * k2);
        } else {
            self.net.set_branch_active(self.ventricle_port, false);
        }
        let sa = clamp(sublingual_area, 0.0, 0.60);
        self.sublingual_base_area = sa * k2;
        if sa > 0.0 {
            self.net.set_branch_active(self.sublingual_port, true);
            self.net.set_port_target(self.sublingual_port, self.sublingual_base_area * 0.5);
        } else {
            self.net.set_branch_active(self.sublingual_port, false);
        }
        let ba = clamp(buccal_area, 0.0, 0.70);
        if ba > 0.0 {
            self.net.set_branch_active(self.buccal_port, true);
            self.net.set_port_target(self.buccal_port, ba * k2);
        } else {
            self.net.set_branch_active(self.buccal_port, false);
        }
    }

    /// Zero-allocation multiplier on spoken alveolar `/s/` boost (`1.0` = legacy `1.65×`).
    pub fn set_alv_boost_scale(&mut self, scale: f64) {
        self.alv_boost_scale = if scale > 0.0 { clamp(scale, 0.25, 1.50) } else { 1.0 };
    }

    pub fn set_jet_continuous(&mut self, on: bool) {
        self.jet_continuous = on;
        self.net.set_jet_continuous(on);
    }

    /// Reset all speaker-profile airway multipliers to exact identity (1.0).
    /// Returns `true` if a profile had been active, `false` for a bit-identical no-op.
    pub fn reset_profile_scales(&mut self) -> bool {
        if !self.profile_active {
            return false;
        }
        self.profile_active = false;
        self.profile_pharynx_scale = 1.0;
        self.profile_oral_scale = 1.0;
        self.profile_pharynx_area_scale = 1.0;
        self.profile_oral_area_scale = 1.0;
        self.profile_oral_area_taper = 0.0;
        self.profile_lip_area_scale = if self.spoken_bio { SPOKEN_LIP_AREA_SCALE } else { 1.0 };
        self.profile_mucosa_r = 1.0;
        self.profile_mucosa_hz = SPOKEN_MUCOSA_HZ;
        self.profile_oral_mucosa = 0.0;
        self.profile_fossa_scale = 1.0;
        self.profile_fossa_area_scale = 1.0;
        self.profile_fossa_asym = 1.0;
        self.profile_trachea_area_scale = 1.0;
        self.profile_sibilant_band_scale = 1.0;
        self.profile_tract_cos = [0.0; 16];
        self.profile_tract_cos_on = false;
        self.profile_tract_cos_ph.fill(0.0);
        self.profile_tract_cos_or.fill(0.0);
        self.profile_dyn_tract_on = false;
        self.profile_dyn_jaw = [0.0; 3];
        self.profile_dyn_tbx = [0.0; 2];
        self.profile_dyn_open_damp = 0.0;
        self.net.set_tube_viscous(self.pharynx, 1.0);
        self.net.set_tube_viscous(self.oral, 1.0);
        self.profile_fold_scale = 1.0;
        self.profile_glottal_slit_scale = 1.0;
        self.profile_aspiration_hz = None;
        self.profile_voiced_noise_scale = 1.0;
        self.apply_glottis_port_geometry();
        self.profile_thermal_scale = 1.0;
        self.profile_thermal_hz = SPOKEN_THERMAL_HZ;
        self.profile_lip_baffle = 1.0;
        self.net.set_lip_radiation_baffle(1.0);
        self.nasal_coupling = 1.0;
        let tr_len = js_max(self.tr_len_base, self.trachea.n as f64 * self.dx_stable);
        let na_len = js_max(self.na_len_base, self.nasal.n as f64 * self.dx_stable);
        let fo_len = js_max(self.fossa_len_base * self.spoken_fossa_scale, self.fossa.n as f64 * self.dx_stable);
        let tr_a = [self.tr_area_base; 64];
        let n_tr = self.trachea.n.min(64);
        let fo_a = [self.fossa_area_base; 8];
        let n_fo = self.fossa.n.min(8);
        self.net.set_tube_targets(self.trachea, &tr_a[..n_tr], Some(tr_len), None);
        self.net.set_tube_length(self.nasal, na_len);
        self.net.set_tube_targets(self.fossa, &fo_a[..n_fo], Some(fo_len), None);
        self.net.set_branch_active(self.fossa2_port, false);
        true
    }

    /// Internal branch index helpers
    #[inline]
    pub fn branch_of(&self, t: Tube, i: isize) -> usize {
        t.branch(i.clamp(0, t.n as isize - 2) as usize)
    }

    /// Geometry → targets for the next block. `dt > 0` enables slew limiting.
    pub fn apply(&mut self, a: &HumanArtic, dt: f64) -> &HumanFrame {
        if dt > 0.0 {
            let base = self.base.get_or_insert_with(|| [vec![0.0; self.n_ph], vec![0.0; self.n_or], vec![0.0; self.n_ph], vec![0.0; self.n_or]]);
            base[0].copy_from_slice(&self.ph_areas);
            base[1].copy_from_slice(&self.or_areas);
            base[2].copy_from_slice(&self.ph_min);
            base[3].copy_from_slice(&self.or_min);
        }
        self.base_dt = dt;
        self.commit(a, dt, true)
    }

    /// Recompute the geometry within the same control step (after a contact correction moved an
    /// articulator), still slew-limited against the areas the step started from: re-applying
    /// without the limit let closures appear within one block, a pressure and output spike.
    pub fn reapply(&mut self, a: &HumanArtic) -> &HumanFrame {
        self.commit(a, self.base_dt, false)
    }

    fn commit(&mut self, a: &HumanArtic, dt: f64, advance_stop_env: bool) -> &HumanFrame {
        // compute into the frame kept from last time (its buffers are reused)
        let mut f = self.frame.take().unwrap_or_else(|| core::mem::take(&mut self.scratch_frame));
        self.tract.compute(a, &mut f);
        let dual = self.net.dual_area_enabled();
        let (ph_len, or_len) = if dual {
            self.tract.resample_dual(
                a, &f, &mut self.ph_areas, &mut self.or_areas,
                Some(&mut self.ph_min), Some(&mut self.or_min), &mut self.ph_vol, &mut self.or_vol,
            )
        } else {
            self.tract.resample(a, &f, &mut self.ph_areas, &mut self.or_areas, Some(&mut self.ph_min), Some(&mut self.or_min))
        };
        // A profile scales every sample in the section by the same factor,
        // so it scales both means without a division at point closures.
        let scale_section = |areas: &mut [f64], volumes: &mut [f64], i: usize, factor: f64| {
            areas[i] *= factor;
            if dual {
                volumes[i] *= factor;
            }
        };
        if self.profile_pharynx_area_scale != 1.0
            || self.profile_oral_area_scale != 1.0
            || self.profile_oral_area_taper != 0.0
            || self.profile_lip_area_scale != 1.0
        {
            let k2 = self.body.scale * self.body.scale;
            let lo = 0.25 * k2;
            let hi = 0.85 * k2;
            if self.profile_pharynx_area_scale != 1.0 {
                let d_ph = (self.n_ph.saturating_sub(1).max(1)) as f64;
                let dp = self.profile_pharynx_area_scale - 1.0;
                for i in 0..self.n_ph {
                    let w_epi = smooth(0.20, 0.42, i as f64 / d_ph);
                    let w_a = smooth(lo, hi, self.ph_areas[i]);
                    let w_m = smooth(lo, hi, self.ph_min[i]);
                    scale_section(&mut self.ph_areas, &mut self.ph_vol, i, 1.0 + dp * w_epi * w_a);
                    self.ph_min[i] = js_min(self.ph_areas[i], self.ph_min[i] * (1.0 + dp * w_epi * w_m));
                }
            }
            if self.profile_oral_area_scale != 1.0 || self.profile_oral_area_taper != 0.0 || self.profile_lip_area_scale != 1.0 {
                // Keep sibilant/labiodental/dental/liquid/stop front-cavity geometry exact; apply
                // oral & lip cross-sectional morphology only on voiced open vowels.
                let min_or = self.or_min.iter().copied().fold(f64::INFINITY, f64::min);
                let open_cons = smooth(0.28 * k2, 0.55 * k2, min_or)
                    * smooth(0.24, 0.48, a.lip_ap)
                    * (1.0 - smooth(0.15, 0.55, a.labiodental))
                    * (1.0 - smooth(0.20, 0.60, a.lateral))
                    * (1.0 - smooth(7.85, 8.35, a.tt_y))
                    * (1.0 - smooth(7.85, 8.35, a.tb_y));
                let voice_w = if self.spoken_noise {
                    smooth(0.20, 0.65, self.glottal_voicing)
                } else {
                    1.0
                };
                let or_gate = open_cons * voice_w;
                if or_gate > 0.0 {
                    let lips_from_f = self.or_areas.len() as f64 * (1.0 - (f.lip_s - f.teeth_s) / js_max(or_len, 1e-9));
                    let or_denom = js_max(1.0, lips_from_f - 1.0);
                    for i in 0..self.n_or {
                        let w_lip = smooth(lips_from_f - 1.5, lips_from_f + 0.5, i as f64);
                        let u_or = clamp(i as f64 / or_denom, 0.0, 1.0);
                        let s_or = self.profile_oral_area_scale * (1.0 + self.profile_oral_area_taper * (2.0 * u_or - 1.0));
                        let s = clamp(s_or * (1.0 - w_lip) + self.profile_lip_area_scale * w_lip, 0.50, 1.85);
                        let d = (s - 1.0) * or_gate;
                        let w_a = smooth(lo, hi, self.or_areas[i]);
                        let w_m = smooth(lo, hi, self.or_min[i]);
                        scale_section(&mut self.or_areas, &mut self.or_vol, i, 1.0 + d * w_a);
                        self.or_min[i] = js_min(self.or_areas[i], self.or_min[i] * (1.0 + d * w_m));
                    }
                }
            }
        }
        // Schroeder-Fant 8-mode cosine vocal-tract log-area perturbation: applies smoothly across
        // BOTH open AND close vowels (/i, u/) while guarding narrow consonant constrictions (<0.16 k²).
        if self.profile_tract_cos_on {
            let k2 = self.body.scale * self.body.scale;
            let lo = 0.16 * k2;
            let hi = 0.55 * k2;
            let voice_w = if self.spoken_noise {
                smooth(0.15, 0.55, self.glottal_voicing)
            } else {
                1.0
            };
            if voice_w > 0.0 {
                for i in 0..self.n_ph {
                    let log_s = self.profile_tract_cos_ph[i] * voice_w;
                    if log_s != 0.0 {
                        let w_a = smooth(lo, hi, self.ph_areas[i]);
                        let w_m = smooth(lo, hi, self.ph_min[i]);
                        scale_section(&mut self.ph_areas, &mut self.ph_vol, i, exp(log_s * w_a));
                        self.ph_min[i] = js_min(self.ph_areas[i], self.ph_min[i] * exp(log_s * w_m));
                    }
                }
                let cons_guard = (1.0 - smooth(0.15, 0.55, a.labiodental))
                    * (1.0 - smooth(0.20, 0.60, a.lateral))
                    * (1.0 - smooth(8.15, 8.60, a.tt_y));
                let or_w = cons_guard * voice_w;
                if or_w > 0.0 {
                    for i in 0..self.n_or {
                        let log_s = self.profile_tract_cos_or[i] * or_w;
                        if log_s != 0.0 {
                            let w_a = smooth(lo, hi, self.or_areas[i]);
                            let w_m = smooth(lo, hi, self.or_min[i]);
                            scale_section(&mut self.or_areas, &mut self.or_vol, i, exp(log_s * w_a));
                            self.or_min[i] = js_min(self.or_areas[i], self.or_min[i] * exp(log_s * w_m));
                        }
                    }
                }
            }
        }
        // Dynamic vowel-dependent vocal-tract shape (jaw/tb_x -> cos1..3) and open-vowel viscous
        // damping modulation (B1..B3), gated to voiced open vowels so consonants stay exact.
        if self.profile_dyn_tract_on {
            let k2 = self.body.scale * self.body.scale;
            let lo = 0.16 * k2;
            let hi = 0.55 * k2;
            let voice_w = if self.spoken_noise {
                smooth(0.15, 0.55, self.glottal_voicing)
            } else {
                1.0
            };
            let cons_guard = (1.0 - smooth(0.15, 0.55, a.labiodental))
                * (1.0 - smooth(0.20, 0.60, a.lateral))
                * (1.0 - smooth(8.15, 8.60, a.tt_y))
                * smooth(0.18, 0.42, a.lip_ap);
            let w_all = voice_w * cons_guard;
            if w_all > 0.0 {
                let d_jaw = clamp((a.jaw - 0.60) / 0.55, -1.0, 1.5);
                let d_tbx = clamp((a.tb_x - 2.90) / 1.10, -1.2, 1.2);
                let c1 = self.profile_dyn_jaw[0] * d_jaw + self.profile_dyn_tbx[0] * d_tbx;
                let c2 = self.profile_dyn_jaw[1] * d_jaw + self.profile_dyn_tbx[1] * d_tbx;
                let c3 = self.profile_dyn_jaw[2] * d_jaw;
                if c1 != 0.0 || c2 != 0.0 || c3 != 0.0 {
                    for i in 0..self.n_ph {
                        let b = self.dyn_cos_ph[i];
                        let log_s = clamp(c1 * b[0] + c2 * b[1] + c3 * b[2], -0.48, 0.48) * w_all;
                        if log_s != 0.0 {
                            let w_a = smooth(lo, hi, self.ph_areas[i]);
                            let w_m = smooth(lo, hi, self.ph_min[i]);
                            scale_section(&mut self.ph_areas, &mut self.ph_vol, i, exp(log_s * w_a));
                            self.ph_min[i] = js_min(self.ph_areas[i], self.ph_min[i] * exp(log_s * w_m));
                        }
                    }
                    for i in 0..self.n_or {
                        let b = self.dyn_cos_or[i];
                        let log_s = clamp(c1 * b[0] + c2 * b[1] + c3 * b[2], -0.48, 0.48) * w_all;
                        if log_s != 0.0 {
                            let w_a = smooth(lo, hi, self.or_areas[i]);
                            let w_m = smooth(lo, hi, self.or_min[i]);
                            scale_section(&mut self.or_areas, &mut self.or_vol, i, exp(log_s * w_a));
                            self.or_min[i] = js_min(self.or_areas[i], self.or_min[i] * exp(log_s * w_m));
                        }
                    }
                }
                if self.profile_dyn_open_damp != 0.0 {
                    let open01 = clamp(0.5 + 0.5 * d_jaw, 0.0, 1.25);
                    let vf = clamp(1.0 + self.profile_dyn_open_damp * open01 * w_all, 0.35, 3.20);
                    self.net.set_tube_viscous(self.pharynx, vf);
                    self.net.set_tube_viscous(self.oral, vf);
                }
            } else if self.profile_dyn_open_damp != 0.0 {
                self.net.set_tube_viscous(self.pharynx, 1.0);
                self.net.set_tube_viscous(self.oral, 1.0);
            }
        }
        if dt > 0.0
            && let Some(base) = &self.base
        {
            // both section areas and sub-section minima are rate-limited: the minima set the jet
            // (Borda–Carnot) losses ∝ 1/A², so a fast drop chokes the flow within a block
            // rate limit grows with cross-section: wide cavities reshape fast, narrow constrictions
            // (lateral extent ~1–2 cm) open and close at physiological rates (sets burst sharpness)
            let k2 = self.body.scale * self.body.scale;
            let open_r = self.max_area_rate * k2;
            let gain = self.area_rate_gain;
            let seal_r = self.seal_rate * k2;
            let lo = self.seal_lo * k2;
            let hi = self.seal_hi * k2;
            let ease = self.seal_ease * k2;
            // closing rate at area A: the release rate eased down to the seal rate near contact,
            // and in the last part slowing with √A, so the area (and the jet through it, ∝ A) comes
            // to rest at the seal instead of stopping dead: at a constant rate the flow's slope
            // dropped to zero at once, a step in the radiated pressure (an audible click)
            let close_r = |area: f64| -> f64 {
                if area < ease {
                    return seal_r * sqrt(js_max(0.0, area) / ease);
                }
                let u = if area <= lo {
                    0.0
                } else if area >= hi {
                    1.0
                } else {
                    (area - lo) / (hi - lo)
                };
                seal_r + (open_r - seal_r) * u * u * (3.0 - 2.0 * u)
            };
            let lip_r = self.lip_open_rate * k2;
            // opening rate of section i at area A: the sections ahead of the teeth are the lips'
            let open_rate = |i: usize, lips_from: usize, area: f64| -> f64 { if i < lips_from { open_r } else { lip_r + (open_r - lip_r) * smooth(lo, 2.0 * lo, area) } };
            let net = &self.net;
            let clamp_arr = |cur: &mut [f64], old: &[f64], mins: &mut [f64], old_mins: &[f64],
                             lips_from: usize, vol: &mut [f64], tube: Tube| {
                for i in 0..cur.len() {
                    let target = cur[i];
                    let d = cur[i] - old[i];
                    if d > 0.0 {
                        let lim = (open_rate(i, lips_from, old[i]) + gain * cur[i]) * dt;
                        if d > lim {
                            cur[i] = old[i] + lim;
                        }
                    } else {
                        let lim = (close_r(old[i]) + gain * old[i]) * dt;
                        if d < -lim {
                            cur[i] = old[i] - lim;
                        }
                    }
                    // Advance the arithmetic mean by the same fraction of the
                    // requested motion. Reapply still sees the start-of-block V.
                    if dual && cur[i] != target && d != 0.0 {
                        let fraction = (cur[i] - old[i]) / d;
                        vol[i] = lerp(net.node_vol_area(tube.node(i)), vol[i], fraction);
                    }
                    let dm = mins[i] - old_mins[i];
                    if dm > 0.0 {
                        let lim_m = (open_rate(i, lips_from, old_mins[i]) + gain * mins[i]) * dt;
                        if dm > lim_m {
                            mins[i] = old_mins[i] + lim_m;
                        }
                    } else {
                        let lim_m = (close_r(old_mins[i]) + gain * old_mins[i]) * dt;
                        if dm < -lim_m {
                            mins[i] = old_mins[i] - lim_m;
                        }
                    }
                    if mins[i] > cur[i] {
                        mins[i] = cur[i];
                    }
                    if mins[i] < 0.0 {
                        mins[i] = 0.0;
                    }
                }
            };
            clamp_arr(&mut self.ph_areas, &base[0], &mut self.ph_min, &base[2], usize::MAX, &mut self.ph_vol, self.pharynx);
            let lips_from = (self.or_areas.len() as f64 * (1.0 - (f.lip_s - f.teeth_s) / or_len)) as usize;
            clamp_arr(&mut self.or_areas, &base[1], &mut self.or_min, &base[3], lips_from, &mut self.or_vol, self.oral);
        }
        // A pose past the expected extremes (the tongue pressed into the floor of the mouth moves
        // the pharynx/oral split forward: issue #50, a 5.3 cm oral tube) made sections shorter than
        // one time step allows: Courant number 1.24, a self-oscillating airway that squealed at the
        // limiter with the voice off. Such a tube is stretched instead; poses in range are unchanged.
        // Only the network gets the stretch: ph_len/or_len stay anatomical, since the noise sources
        // (against the teeth) and the UI's overlays map sections to places in the head with them.
        self.ph_len = ph_len;
        self.or_len = or_len;
        let ph_scale = if self.profile_pharynx_scale == 1.0 { self.spoken_pharynx_scale } else { self.spoken_pharynx_scale * self.profile_pharynx_scale };
        let ph_sim = js_max(ph_len * ph_scale, self.n_ph as f64 * self.dx_stable);
        let or_raw = if self.profile_oral_scale == 1.0 { or_len } else { or_len * self.profile_oral_scale };
        let or_sim = js_max(or_raw, self.n_or as f64 * self.dx_stable);
        self.net.set_tube_targets(self.pharynx, &self.ph_areas, Some(ph_sim), Some(&self.ph_min));
        self.net.set_tube_targets(self.oral, &self.or_areas, Some(or_sim), Some(&self.or_min));
        if dual {
            for i in 0..self.n_ph {
                self.net.set_node_vol_area(self.pharynx.node(i), self.ph_vol[i]);
            }
            for i in 0..self.n_or {
                self.net.set_node_vol_area(self.oral.node(i), self.or_vol[i]);
            }
        }
        let vp = if self.nasal_enabled {
            if self.nasal_coupling == 1.0 { f.velum_port } else { f.velum_port * self.nasal_coupling }
        } else {
            0.0
        };
        self.net.set_port_target(self.velum_port, vp);
        if self.sublingual_base_area > 0.0 {
            // Dynamic sublingual opening increases as tongue tip raises toward alveolar ridge / retroflex curl.
            let k = self.body.scale;
            let tip_lift = smooth(0.4 * k, 1.9 * k, a.tt_y - a.tb_y);
            let curl_w = clamp(a.tt_curl, 0.0, 1.0);
            let mod_f = 0.35 + 0.65 * clamp(js_max(tip_lift, curl_w), 0.0, 1.0);
            self.net.set_port_target(self.sublingual_port, self.sublingual_base_area * mod_f);
        }
        if advance_stop_env {
            if self.spoken_noise && dt > 0.0 {
                let k2 = self.body.scale * self.body.scale;
                let mut oral_min_raw = f64::INFINITY;
                for &area in &self.or_min {
                    if area < oral_min_raw {
                        oral_min_raw = area;
                    }
                }
                let abducted = self.glottal_abduction > 0.08 * k2;
                if oral_min_raw < 0.025 * k2 && abducted {
                    self.stop_armed = 1.0;
                    self.burst_env = 0.0;
                } else if self.stop_armed > 0.2 && oral_min_raw >= 0.008 * k2 {
                    self.burst_env = 1.0;
                    self.stop_armed = 0.0;
                } else {
                    self.stop_armed *= exp(-dt / 0.08);
                    self.burst_env *= exp(-dt / 0.018);
                }
            } else if !self.spoken_noise {
                self.stop_armed = 0.0;
                self.burst_env = 0.0;
            }
        }
        self.update_noise(&f, a.lateral, a.labiodental);
        self.frame = Some(f);
        self.frame.as_ref().unwrap()
    }

    /// Register turbulence sources: glottis, narrowest supraglottal constriction, teeth obstacle.
    pub fn set_mod0_mode(&mut self, mode: u8) {
        self.mod0_mode = mode;
        let n_nodes = self.net.n_nodes;
        if mode == 0 || n_nodes == 0 {
            for s in 0..3 {
                self.net.set_rlc_branch(s, &[], 0.0, 0.0, 0.0, false);
            }
            return;
        }
        let k2 = self.body.scale * self.body.scale;
        self.net.set_rlc_area_gate(0.16 * k2, 0.45 * k2);
        let mut w0 = [0.0f64; 256];
        let mut w1 = [0.0f64; 256];
        let mut w2 = [0.0f64; 256];
        let nn = n_nodes.min(256);
        if (mode & 1) != 0 {
            let d_ph = js_max(1.0, (self.pharynx.n.saturating_sub(1)) as f64);
            for i in 0..self.pharynx.n {
                let k = self.pharynx.node(i);
                if k < nn {
                    let u = i as f64 / d_ph;
                    w0[k] = 0.65 * smooth(0.45, 0.88, u);
                    w1[k] = 0.65 * smooth(0.55, 0.95, u);
                }
            }
            let d_or = js_max(1.0, (self.oral.n.saturating_sub(1)) as f64);
            for i in 0..self.oral.n {
                let k = self.oral.node(i);
                if k < nn {
                    let u = i as f64 / d_or;
                    w0[k] = 0.85 * (1.0 - smooth(0.40, 0.78, u));
                    w1[k] = smooth(0.04, 0.20, u) * (1.0 - smooth(0.68, 0.90, u));
                }
            }
            let f0 = 1760.0;
            let q0 = 1.40;
            let r0 = 760.0;
            let w_b2 = 2.0 * PI * f0;
            let m0 = q0 * r0 / w_b2;
            let k0 = m0 * w_b2 * w_b2;
            self.net.set_rlc_branch(0, &w0[..nn], m0, r0, k0, true);

            let f1 = 2950.0;
            let q1 = 2.25;
            let r1 = 580.0;
            let w_b3 = 2.0 * PI * f1;
            let m1 = q1 * r1 / w_b3;
            let k1 = m1 * w_b3 * w_b3;
            self.net.set_rlc_branch(1, &w1[..nn], m1, r1, k1, true);
        } else {
            self.net.set_rlc_branch(0, &[], 0.0, 0.0, 0.0, true);
            self.net.set_rlc_branch(1, &[], 0.0, 0.0, 0.0, true);
        }
        if (mode & 2) != 0 {
            let d_tr = js_max(1.0, (self.trachea.n.saturating_sub(1)) as f64);
            for i in 0..self.trachea.n {
                let k = self.trachea.node(i);
                if k < nn {
                    let u = i as f64 / d_tr;
                    w2[k] = 1.0 - 0.75 * smooth(0.35, 0.85, u);
                }
            }
            let f2 = 1750.0;
            let q2 = 0.85;
            let r2 = 1500.0;
            let w_tr = 2.0 * PI * f2;
            let m2 = q2 * r2 / w_tr;
            let k2_s = m2 * w_tr * w_tr;
            self.net.set_rlc_branch(2, &w2[..nn], m2, r2, k2_s, false);
        } else {
            self.net.set_rlc_branch(2, &[], 0.0, 0.0, 0.0, false);
        }
    }

    fn update_noise(&mut self, f: &HumanFrame, lateral: f64, labiodental: f64) {
        let g = self.noise_gain;
        let mut list = core::mem::take(&mut self.noise_list);
        list.clear();
        // aspiration: jet from the glottis hits the epilarynx/ventricular region.
        // 2500 Hz × 2 gain passes the click test, UTMOS and phone recognition (experiment 108).
        // The male body's /h/ falls to 1700 Hz (experiment 115), leaving female/child at 2500 Hz.
        let male = ((self.body.scale - 0.9) / 0.1).clamp(0.0, 1.0);
        let default_aspiration_hz = ASPIRATION_HZ + (MALE_ASPIRATION_HZ - ASPIRATION_HZ) * male;
        let aspiration_hz = self.profile_aspiration_hz.unwrap_or(default_aspiration_hz);
        list.push(NoiseSpec::new(self.glottis_port, self.branch_of(self.pharynx, 1), self.branch_of(self.trachea, self.trachea.n as isize - 2), g.glottis).band(aspiration_hz, 300.0));
        // narrowest open point in pharynx+oral (global position index p over concatenated tubes)
        let (n_ph, n_or) = (self.n_ph, self.n_or);
        let mut min_a = f64::INFINITY;
        let mut min_i: isize = -1;
        for i in 0..n_ph + n_or {
            let area = if i < n_ph { self.ph_min[i] } else { self.or_min[i - n_ph] };
            if area > 0.0 && area < min_a {
                min_a = area;
                min_i = i as isize;
            }
        }
        // narrowest open point: its jet makes frication noise. Every weight below is a smooth function
        // of geometry so sources fade in/out instead of toggling (toggling = audible noise bursts).
        let k2 = self.body.scale * self.body.scale;
        // Voiceless fricatives are abducted, so this stays 1 and the gains below
        // are the spoken 2.10× / 1.55× figures unchanged. A vibrating, adducted
        // glottis through an oral slit (/v ð z ʒ/) scales the supraglottal sources
        // down. The epilarynx is narrow on a vowel too, so the gate is the oral
        // tube only. The glottal-jet source is never scaled.
        let mut oral_min = f64::INFINITY;
        for a in &self.or_min {
            if *a > 0.0 && *a < oral_min {
                oral_min = *a;
            }
        }
        let noise_vs = if self.spoken_noise {
            let vibrating = smooth(0.28, 0.58, self.glottal_voicing);
            let adducted = 1.0 - smooth(0.12 * k2, 0.22 * k2, self.glottal_abduction);
            let narrow = if oral_min.is_finite() { smooth(0.02 * k2, 0.07 * k2, oral_min) * (1.0 - smooth(0.85 * k2, 1.5 * k2, oral_min)) } else { 0.0 };
            let vf = vibrating * adducted * narrow;
            if self.profile_voiced_noise_scale == 1.0 {
                1.0 - SPOKEN_VOICED_NOISE_CUT * vf
            } else {
                clamp((1.0 - SPOKEN_VOICED_NOISE_CUT * vf) * (1.0 + (self.profile_voiced_noise_scale - 1.0) * vf), 0.10, 1.25)
            }
        } else {
            1.0
        };
        self.voice_noise_scale = noise_vs;
        let w_area = if min_i >= 0 { 1.0 - smooth(0.35 * k2, FRICATION_FADE_AREA * k2, min_a) } else { 0.0 };
        if w_area > 0.0 {
            let n_ph_i = n_ph as isize;
            let n_tot = (n_ph + n_or) as isize;
            let dx_ph = self.ph_len / n_ph as f64;
            let dx_or = self.or_len / n_or as f64;
            // global index n_ph is the oral tube's first section (the pharynx's last node is joined
            // to the oral tube's first): mapping it to no branch dropped the source whenever the
            // narrowest point, or its reach, landed just past the velum (#124)
            let to_branch = |gi: isize| -> isize {
                if gi < n_ph_i {
                    self.branch_of(self.pharynx, gi) as isize
                } else {
                    self.branch_of(self.oral, gi - n_ph_i) as isize
                }
            };
            let dx = if min_i < n_ph_i { dx_ph } else { dx_or };
            let off = js_max(1.0, js_round((0.9 * self.body.scale) / dx)) as isize;
            let src = to_branch(min_i.min(n_tot - 2));
            let fwd = to_branch((n_tot - 2).min(min_i + off));
            let bwd = to_branch(0.max(min_i - off));
            if src >= 0 && fwd >= 0 && bwd >= 0 {
                // A lateral keeps a side channel: it does not hiss down the midline (experiment 200).
                let w_lat_c = 1.0 - smooth(0.65, 0.95, lateral);
                // obstacle source: a narrow anterior jet impinging on the incisors (sibilants).
                // The section centre is where /s/ and a mid-section /ʃ/ were weighed. It is wrong
                // only when the constriction sits on the section's edge and the centre has stepped
                // into the far fade (`behind` 2.6–4) while the constriction has not: the female
                // /ʃ/ before an open vowel. A posterior narrowing (an affricate's closure) stays
                // on the centre, and so does anything the sub-bin place would move toward the
                // teeth gate.
                let s_min = {
                    let local = if min_i < n_ph_i { min_i as usize } else { (min_i - n_ph_i) as usize };
                    let areas = if min_i < n_ph_i { self.ph_min.as_slice() } else { self.or_min.as_slice() };
                    let centre = if min_i < n_ph_i { (min_i as f64 + 0.5) * dx_ph } else { self.ph_len + (local as f64 + 0.5) * dx_or };
                    let s_par = centre + constriction_offset(areas, local) * dx;
                    let scale = self.body.scale;
                    let behind_of = |s: f64| (f.teeth_s - s) / scale;
                    let weight = |b: f64| smooth(1.42, 1.58, b) * (1.0 - smooth(2.6, 4.0, b));
                    let (b_c, b_p) = (behind_of(centre), behind_of(s_par));
                    let (w_c, w_p) = (weight(b_c), weight(b_p));
                    if b_c > b_p && w_p >= 0.9 && w_c < w_p { s_par } else { centre }
                };
                let behind = (f.teeth_s - s_min) / self.body.scale;
                let (mut lp, mut hp, comp) = flat_slit_band(behind, min_a, self.net.u[src as usize].abs(), self.body.scale, labiodental);
                // When a labiodental constriction (or bilabial /p/ stop release) lands on the last
                // oral branch (fwd == src), there is no wide downstream branch to carry the dipole:
                // injecting into `src` itself drives through the slit's own 1/A inertance and kinetic
                // loss, choking radiated frication/burst as the slit narrows. Compensate that load.
                let bilabial_release = self.spoken_noise && self.glottal_abduction > 0.08 * k2 && labiodental <= 0.5;
                let self_comp = if fwd == src && (labiodental > 0.5 || bilabial_release) {
                    let cap = if labiodental > 0.5 { 3.2 } else { 2.8 };
                    js_min(cap, js_max(1.0, (0.75 * k2) / js_max(min_a, 0.04 * k2)))
                } else {
                    1.0
                };
                // Transient voiceless stop release burst: fires only during the ~18 ms release
                // following a sealed voiceless oral closure (never on steady fricatives or vowels).
                let burst_w = if self.spoken_noise && self.burst_env > 0.01 && self.glottal_abduction > 0.06 * k2 {
                    self.burst_env
                } else {
                    0.0
                };
                let burst_gain = if self.jet_continuous {
                    1.0 + 0.55 * SPOKEN_PTK_BURST * burst_w
                } else {
                    1.0 + SPOKEN_PTK_BURST * burst_w
                };
                if burst_w > 0.0 && lp < 4200.0 {
                    lp = js_min(4200.0, lp + 1600.0 * burst_w);
                    hp = js_max(hp, 550.0 * burst_w + hp * (1.0 - burst_w));
                }
                // A dental slit (~0.3–1.4 body-cm behind the incisors) opens into a tube
                // about 0.8 cm long. That tube's quarter-wave is near 10 kHz, and injecting
                // the jet there made /θ/ a sibilant horn. The jet is heard at the incisors.
                // Sibilants (behind ≥ 1.55) and labiodentals (already at the lips) stay put.
                let dental_exit = labiodental < 0.3 && behind > 0.25 && behind < 1.45 && lp > CONSTRICTION_LOWPASS_HZ + 400.0;
                let inject = if dental_exit {
                    let teeth_i = n_ph_i + js_min((n_or - 2) as f64, js_max(0.0, js_round((f.teeth_s - self.ph_len) / dx_or))) as isize;
                    let tb = to_branch(teeth_i);
                    if tb >= 0 { tb } else { fwd }
                } else {
                    fwd
                };
                // A jet leaving its channel at the teeth or through a side channel
                // does not strike the incisors. Keep the dental /θ/ release out of /s/.
                let w_dist = smooth(1.42, 1.58, behind) * (1.0 - smooth(2.6, 4.0, behind));
                let w_jet = 1.0 - smooth(0.2 * k2, 0.5 * k2, min_a);
                let w_lat = 1.0 - smooth(0.15, 0.6, lateral);
                let wt = w_dist * w_jet * w_lat;
                let w_alv = if self.jet_continuous {
                    smooth(0.055, 0.080, self.body.open_phase)
                        * smooth(1.40, 1.56, behind) * (1.0 - smooth(1.98, 2.22, behind))
                        * (1.0 - smooth(0.18 * k2, 0.30 * k2, min_a))
                        * (1.0 - smooth(0.12, 0.32, labiodental))
                        * (1.0 - smooth(0.08, 0.25, lateral))
                        * smooth(0.35, 0.58, wt)
                } else {
                    0.0
                };
                let alv_s = !self.jet_continuous && self.spoken_noise && self.body.open_phase >= 0.065
                    && behind > 1.45 && behind < 2.10 && min_a < 0.25 * k2 && labiodental < 0.3 && lateral < 0.2;
                let mut cgain = g.constriction * w_area * w_lat_c * comp * self_comp * burst_gain;
                if self.jet_continuous {
                    cgain *= 1.0 - 0.80 * w_alv;
                } else if alv_s {
                    // Female alveolar /s/ has a short sub-dental front cavity: trim low 0.35-2.6 kHz
                    // constriction rumble so /s/ does not shift down into postalveolar /ʃ/ ("shtunned").
                    cgain *= 0.20;
                }
                if noise_vs != 1.0 {
                    cgain *= noise_vs;
                }
                list.push(NoiseSpec::new(src as usize, inject as usize, bwd as usize, cgain).band(lp, hp));
                if wt > 1e-3 {
                    let base_teeth = js_max(0.0, js_round((f.teeth_s - self.ph_len) / dx_or));
                    // For female alveolar /s/, place the obstacle dipole on the outermost oral branch
                    // (`n_or - 2`, right at the outer incisor edge / lip vestibule) so the short ~0.95 cm
                    // front cavity peaks in 6.5-9.5 kHz instead of 4.5 kHz (/ʃ/).
                    let teeth_off = if alv_s && wt > 0.45 {
                        js_min((n_or - 2) as f64, base_teeth + 1.0)
                    } else {
                        js_min((n_or - 2) as f64, base_teeth)
                    };
                    let teeth_i = n_ph_i + teeth_off as isize;
                    let tb = to_branch(teeth_i);
                    if tb >= 0 {
                        // the band follows the jet as it reaches the teeth: within its core the jet's
                        // own speed and diameter; past it a wider eddy, slowed as v·D/δ. So /s/ reaches
                        // higher than /ʃ/, and a stop's narrow first opening is no brighter than the
                        // channel it opens into. The Re² law sets the source's power, so a wider band
                        // spreads it thinner.
                        let a_jet = js_max(self.net.branch_area[src as usize], 1e-6);
                        let v_jet = self.net.u[src as usize].abs() / a_jet;
                        let d_jet = 2.0 * sqrt(a_jet / PI);
                        let eddy = js_max(d_jet, JET_SPREAD * (f.teeth_s - s_min));
                        let mut top = TEETH_STROUHAL * (v_jet * d_jet / (eddy * eddy));
                        let mut hp_teeth = TEETH_HIGHPASS_HZ;
                        let mut alv_boost = 1.0;
                        if self.jet_continuous {
                            top = lerp(js_min(top, 10800.0), js_min(top * 1.35, 11400.0), w_alv);
                            hp_teeth = lerp(TEETH_HIGHPASS_HZ, 3400.0, w_alv);
                            alv_boost = lerp(1.0, 1.65 * self.alv_boost_scale, w_alv);
                        } else if self.spoken_noise {
                            // Finite incisor-edge vortex scale caps sibilant turbulence near ~10.8 kHz
                            // (13.8 kHz for crisp female alveolar /s/, whose short ~0.95 cm front cavity high-passes ~5.6 kHz).
                            if alv_s && wt > 0.45 {
                                top = js_min(top * 1.35, 11400.0);
                                hp_teeth = 3400.0;
                                alv_boost = 1.65 * self.alv_boost_scale;
                            } else {
                                top = js_min(top, 10800.0);
                            }
                        }
                        // Anchor /s/ (about 10.5 kHz) at 0 dB. The extra √(10.5 kHz / f_top) — the
                        // kept teethRadExp of 0.5 — stops a slower jet (/ʃ/, a stop burst) being
                        // diluted by a band the lips then radiate harder (experiment 200).
                        let mut spread = sqrt(TEETH_LEVEL_HZ / js_max(top, hp_teeth));
                        spread *= sqrt(10500.0 / js_max(top, 4500.0));
                        let mut tgain = g.teeth * wt * spread * alv_boost * (1.0 + 0.5 * SPOKEN_PTK_BURST * burst_w);
                        if noise_vs != 1.0 {
                            tgain *= noise_vs;
                        }
                        let (top_s, hp_s) = if self.profile_sibilant_band_scale == 1.0 {
                            (top, hp_teeth)
                        } else {
                            (top * self.profile_sibilant_band_scale, hp_teeth * self.profile_sibilant_band_scale)
                        };
                        // Independent obstacle dipoles share squared gain. At the
                        // last branch both positions coincide, so keep one full jet.
                        let tb1 = if w_alv > 1e-4 { to_branch((teeth_i + 1).min(n_tot - 2)) } else { -1 };
                        if tb1 >= 0 && tb1 != tb {
                            list.push(NoiseSpec::new(src as usize, tb as usize, bwd as usize, tgain * sqrt(1.0 - w_alv)).band(top_s, hp_s));
                            list.push(NoiseSpec::new(src as usize, tb1 as usize, bwd as usize, tgain * sqrt(w_alv)).band(top_s, hp_s));
                        } else {
                            list.push(NoiseSpec::new(src as usize, tb as usize, bwd as usize, tgain).band(top_s, hp_s));
                        }
                    }
                }
            }
        }
        self.net.set_noise_sources(&list);
        self.noise_list = list;
    }
}

#[cfg(test)]
mod slit_tests {
    use super::*;

    /// The old constriction band, exactly: lowpass, highpass, gain compensation.
    const OLD: (f64, f64, f64) = (2600.0, 350.0, 1.0);

    #[test]
    fn continuous_teeth_split_preserves_squared_gain() {
        let mut airway = HumanAirway::new(96_000.0, crate::anatomy::human::BODY_FEMALE);
        airway.set_spoken_noise(true);
        airway.set_jet_continuous(true);
        airway.ph_min.fill(1.0);
        let dx = airway.or_len / airway.n_or as f64;
        let mut gains = [0.0; 2];
        for (i, place) in [3, airway.n_or - 5].into_iter().enumerate() {
            airway.or_min.fill(1.0);
            airway.or_min[place] = 0.08;
            let src = airway.oral.branch(place);
            airway.net.branch_area[src] = 0.08;
            airway.net.u[src] = 250.0;
            let frame = HumanFrame {
                // Halfway down the alveolar weight's posterior ramp.
                teeth_s: airway.ph_len + (place as f64 + 0.5) * dx + 2.10 * airway.body.scale,
                ..Default::default()
            };
            airway.update_noise(&frame, 0.0, 0.0);
            let teeth = &airway.net.noise_sources()[2..];
            assert_eq!(teeth.len(), 2 - i);
            assert!((teeth[0].highpass_hz - 2300.0).abs() < 1e-8);
            if i == 0 {
                assert_eq!(teeth[0].fwd + 1, teeth[1].fwd);
                assert!((teeth[0].gain - teeth[1].gain).abs() < 1e-15);
            }
            gains[i] = teeth.iter().map(|s| s.gain * s.gain).sum::<f64>();
        }
        assert!(gains[0] > 0.0 && (gains[0] - gains[1]).abs() < 1e-10 * gains[0]);
    }

    #[test]
    fn dental_slit_opens_above_the_lips_and_the_sibilants() {
        // Male /θ/ in the frication window: behind ~0.9, area ~0.15 cm², labiodental 0.
        // h = 0.15/2.4, f = 0.30·v/d_h sits near 8 kHz, clamped to the 6 kHz slit cap.
        let (lp, hp, comp) = flat_slit_band(0.89, 0.15, 500.0, 1.0, 0.0);
        assert!((lp - DENTAL_SLIT_HZ).abs() < 1.0, "dental lowpass {lp}");
        assert!(hp > 380.0 && hp < 450.0, "dental highpass {hp}");
        assert!(comp < 1.0 && comp > 0.5, "wider band keeps most of the levelled power, comp {comp}");

        // /f v/: labiodental ≈ 1, just behind or just in front of the teeth, same flat slit.
        let labio = flat_slit_band(0.10, 0.14, 300.0, 1.0, 0.99);
        assert!(labio.0 > 4000.0 && labio.0 <= LABIO_SLIT_HZ + 1.0, "labiodental lowpass {}", labio.0);
        assert!(labio.1 > 380.0, "labiodental highpass {}", labio.1);
        let front = flat_slit_band(-0.20, 0.12, 250.0, 0.9, 0.99);
        assert!(front.0 > 3500.0 && front.0 <= LABIO_SLIT_HZ + 1.0, "front labiodental lowpass {}", front.0);
        // /p b/ release in front of the teeth. labiodental stays 0, so only `behind` keeps it off.
        assert_eq!(flat_slit_band(-0.40, 0.08, 200.0, 1.0, 0.0), OLD);
        assert_eq!(flat_slit_band(-0.10, 0.08, 200.0, 1.0, 0.0), OLD);
        // /s ʃ/: behind the teeth gate. The old band, gain 1.
        assert_eq!(flat_slit_band(2.05, 0.09, 320.0, 1.0, 0.0), OLD);
        // A seal is not a slit yet.
        assert_eq!(flat_slit_band(0.90, 0.001, 10.0, 1.0, 0.0).0, OLD.0);
    }

    /// Lowpass of the brightest supraglottal noise source while `phone` is on.
    fn slit_lowpass(ipa_word: &str, phone: &str, body_name: &str, f0: f64) -> (f64, bool) {
        use crate::anatomy::human::BodyMix;
        use crate::phonetics::ipa::tokenize_ipa;
        use crate::phonetics::planner::{PlanOptions, plan_utterance};
        use crate::voice::human_voice::{HumanVoice, SourcePatch};
        let mix: BodyMix = body_name.into();
        let plan = plan_utterance(
            &tokenize_ipa(ipa_word),
            &PlanOptions { body: mix, t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        );
        let seg = plan.segments.iter().find(|s| s.ipa == phone).unwrap_or_else(|| panic!("{ipa_word} has no /{phone}/"));
        let mut v = HumanVoice::new(48_000.0, mix.body(), 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(f0));
        v.schedule(&plan.gestures);
        let mut buf = [0.0f32; 128];
        let mid = 0.5 * (seg.t0 + seg.t1);
        let n = (48_000.0 * (mid + 0.02)).round() as usize;
        let mut done = 0usize;
        let mut best = (0.0, false);
        while done < n {
            v.render(&mut buf);
            done += buf.len();
            if v.clock >= mid && v.clock < seg.t1 {
                let mut hi = 0.0;
                let mut teeth = false;
                for src in v.airway.net.noise_sources() {
                    // The glottal aspiration source sits on the trachea side of the folds.
                    if src.highpass_hz < 350.0 {
                        continue;
                    }
                    if src.highpass_hz >= TEETH_HIGHPASS_HZ - 1.0 && src.gain > 1e-8 {
                        teeth = true;
                        continue;
                    }
                    if src.lowpass_hz > hi {
                        hi = src.lowpass_hz;
                    }
                }
                best = (hi, teeth);
                break;
            }
        }
        best
    }

    #[test]
    fn running_slits_use_the_flat_band_and_sibilants_keep_the_teeth() {
        for (body, f0) in [("male", 112.0), ("female", 200.0)] {
            let (f_lp, f_teeth) = slit_lowpass("fˈæn", "f", body, f0);
            assert!(f_lp > 4000.0 && f_lp <= LABIO_SLIT_HZ + 50.0, "{body} /f/ lowpass {f_lp}");
            assert!(!f_teeth, "{body} /f/ must not take the sibilant teeth source");
            let (th_lp, th_teeth) = slit_lowpass("θˈɪn", "θ", body, f0);
            assert!(th_lp > 3000.0 && th_lp <= DENTAL_SLIT_HZ + 50.0, "{body} /θ/ lowpass {th_lp}");
            assert!(!th_teeth, "{body} /θ/ must not take the sibilant teeth source");
            let (s_lp, s_teeth) = slit_lowpass("sˈʌn", "s", body, f0);
            assert!((s_lp - 2600.0).abs() < 50.0 || s_teeth, "{body} /s/ left the old constriction band ({s_lp})");
            assert!(s_teeth, "{body} /s/ lost the teeth source");
        }
    }

    #[test]
    fn subglottal_trachea_has_adult_bronchial_length() {
        use crate::anatomy::human::BODY_MALE;
        let aw = HumanAirway::new(96000.0, BODY_MALE);
        assert!(aw.trachea.n >= 16, "17 cm male trachea should span >=16 sections at 96 kHz, got {}", aw.trachea.n);
        assert!(aw.lung_port_excess > 0.0, "acoustic termination exceeds DC lower-airway R");
    }
}
