//! Segment sequence → gestural score. Timing and phonation are articulatory: aspiration is a
//! glottal opening gesture peaking at the release (VOT emerges), nasality is velum lowering with
//! anticipation, coarticulation comes from overlapping vowel gestures beneath consonant gestures.
//!
//! Most planners allocate and run off the audio thread. [`plan_timed`] (live notes) and
//! [`oral_gestures_into`] (the beat sequencer) build into a caller's `Vec` and allocate nothing
//! once it has capacity, for up to [`INLINE_SEGMENTS`] segments.

use super::durations::{KlattScale, SegInfo, inherent_ms, speech_durations};
use super::english::{base_of, kept_len, kept_shift, spoken_shift};
use super::inventory::{Glottal, Manner, PhonemeDef, Voicing, dental_closure, phoneme};
use super::syllables::is_english_onset;
use super::{Intonation, Plan, PlannedSegment, Segment};
use crate::anatomy::human::{ArticKey, ArticPatch, BodyMix, BodyName};
use crate::control::score::{ControlKey, Gesture, Targets};
use crate::math::{clamp, js_max, js_min, js_round, pow};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// label of the end-of-breath-group abduction (a live note can drop it when the next one starts)
pub const EXHALE_LABEL: &str = "exhale";
/// The end of a sung phrase on a vowel or sonorant (s): the folds are fully apart this long after
/// the last segment's end, having parted over `LET_GO_OPENING` before that; the breath stays on
/// for `LET_GO_BREATH` after the end. Trained singers' notes fall from -3 to -20 dB in about 50 ms
/// and stop about 90 ms after -3 dB (8,095 releases in VocalSet and GTSinger).
const LET_GO_OPEN_AT: f64 = 0.06;
const LET_GO_OPENING: f64 = 0.15;
const LET_GO_BREATH: f64 = 0.015;
/// the opening's gesture strength: low enough that the folds follow its ramp (the voice takes a
/// gesture's glottal opening in full from a weight of 2, which a strength of 6 reaches at a third
/// of its activation, about 39 % of the way along the cosine ramp's time)
const LET_GO_STRENGTH: f64 = 2.0;
/// The shortest final note (its vowel and the sonorants that close it, s) the folds let go of
/// this way. The opening starts `LET_GO_OPENING - LET_GO_OPEN_AT` (90 ms) before
/// the phrase's end; on a shorter note it would start before the note has sounded and the whole
/// note comes out quiet and breathy. Under twice that lead the phrase ends as it did before.
const LET_GO_ROOM: f64 = 2.0 * (LET_GO_OPENING - LET_GO_OPEN_AT);

/// when a sung phrase's breath reaches full drive, after the plan start (its first segment starts at 0.06)
const BREATH_SUNG_AT: f64 = 0.06;

/// How far a voiced fricative's folds part (cm², scaled with the body in the voice).
/// 0.09 → 0.06 for the phone recogniser (experiment 115); below ~0.055 male /v/ is louder than
/// `voiced_fricatives` allows.
const VOICED_FRICATIVE_OPENING: f64 = 0.06;
/// /z/ keeps 0.09: at 0.07 its voice is louder than `voiced_fricatives` allows (experiment 115).
const Z_OPENING: f64 = 0.09;
/// With protruded lips, /ʃ/ and the release of /dʒ/ need a broader opening
/// to carry the upper friction band in English reading.
const POSTALVEOLAR_FRICTION_WIDTH: f64 = 0.50;
/// /ð/'s opening (cm², scaled with the body). 0.035 after experiment 115 left almost no
/// 4–8 kHz dental friction (a voice bar). 0.075 restores flow through the slit and stays
/// under the 0.22 cm² devoicing gate.
const DH_OPENING: f64 = 0.075;
/// Tip height for a stop-like /ð/: 8.5, a slit short of contact so its voice bar sounds through (experiment 123).
const DH_SLIT_TT_Y: f64 = 8.5;
/// How far a spoken English vowel reaches into its neighbours, relative to the historical lead of 1 (experiment 220).
const SPOKEN_OVERLAP: f64 = 1.25;
/// Connected multi-word English only (experiment 234). A slightly longer vowel-to-vowel
/// reach, so citation words stay on [`SPOKEN_OVERLAP`].
/// Tried 1.90: male |dF2/dt| only 5086→4658, and micro-F0 plus "a narrow"→"an arrow"
/// got worse. 1.35 was the same story, smaller. Stay on the citation overlap.
const CONNECTED_OVERLAP: f64 = 1.25;
/// Share of the way a connected-speech stress-0 lax vowel (`/ɪ ɛ ʊ/`) moves toward schwa
/// on [`SPACE_KEYS`]. Phrase-final nuclei, tense `/i u/`, and stressed vowels stay put.
const LAX_SCHWA_BLEND: f64 = 0.28;
/// Vowel-inherent spectral change (VISC, Nearey & Assmann 1986; Hillenbrand 1995) for
/// connected English monophthongs longer than [`VISC_MIN_DUR`]: tense `/i u/` begin with a
/// subtle centralized on-glide (`[ɪi, ʊu]`) over their first 30%, while lax/open monophthongs
/// (`/ɪ ɛ æ ʌ ɑ ɔ ʊ/`) glide through a 56% midpoint toward central
/// schwa plus half that share toward the following vowel on tongue body and jaw.
const VISC_MIN_DUR: f64 = 0.085;
const VISC_BLEND: f64 = 0.16;
const VISC_NEXT_SHARE: f64 = 0.50;
/// Phrase-final lengthening cap for a spoken English vowel (s, experiment 220).
const SPOKEN_VOWEL_CAP: f64 = 0.31;
/// Below this segment length (s), a fixed 40–60 ms ramp swallows the phone.
/// Spoken English scales `ramp_in` / `ramp_out` down to [`SHORT_RAMP_FRAC`] of the
/// span, never under [`SHORT_RAMP_FLOOR`] (experiment 233). Connected speech keeps
/// that fraction on closures (strength ≥ 8) and uses [`VOWEL_RAMP_FRAC`] on vowel
/// gestures and low-strength tongue-body transitions so F2 does not snap (experiment 234).
const SHORT_SEG_S: f64 = 0.065;
const SHORT_RAMP_FRAC: f64 = 0.42;
const VOWEL_RAMP_FRAC: f64 = 0.62;
const SHORT_RAMP_FLOOR: f64 = 0.015;
/// Release holds on a closure stay at least this long so the burst does not click.
const SHORT_HOLD_FLOOR: f64 = 0.018;
/// Reading-rate anchor. Ramps shrink smoothly as spoken rate rises above it,
/// instead of waiting for the `rate > 1` step in [`shorten_timing`].
const RAMP_RATE_ANCHOR: f64 = 0.86;
/// Share of the duration speedup applied to ramps. The short-segment clamp does the rest.
const RAMP_RATE_SHARE: f64 = 0.60;
/// Spoken English F0 gesture ramp (s), inside the cricothyroid range (Titze 1994, 60–110 ms; experiment 220).
/// Sung notes use [`pitch_ramp`] and ignore this. Other languages keep 60 ms.
const SPOKEN_PITCH_RAMP: f64 = 0.09;
/// Declination across a spoken-English phrase (experiment 228). 0.10 left the line flat;
/// 0.12 lifted UTMOS further but training word error went 2.98% → 4.30%. Stacked with the
/// forward release, 0.11 keeps training word error at 1.66% when an ordinary primary's
/// stress breath is +0.10. Track 2 does not retune this (experiment 233).
const SPOKEN_DECL: f64 = 0.11;

/// Experiment 233 track 2: micro F0 on spoken English only. Macro declination stays
/// [`SPOKEN_DECL`]. Singing, live notes and other languages never enter `push_spoken_contour`.
const MICRO_ALIGN: bool = true;
const MICRO_TROUGH: bool = true;
const MICRO_CF0: bool = true;
/// Intra-vowel pitch-accent peak, as a ratio on the accent target (experiment 234).
/// 1.08 sat under the consonant bump, so the measured peak was the first 40 ms.
/// 1.095 stays above that bump and inside the vowel's own quintile.
pub const SPOKEN_ACCENT_PEAK: f64 = 1.095;
/// Opening of the accent, on the tier. The peak above it is the rise inside the vowel.
const ACCENT_ONSET: f64 = 1.000;
/// End of a non-final accent (~−0.26 st). The swing stays in the accent register.
const ACCENT_FALL: f64 = 0.985;
/// Unstressed vowel between pitch accents, under the declination line (~−0.89 st).
const UNSTRESSED_TROUGH: f64 = 0.950;
/// Weak vowel right after the first pitch accent. A deeper trough here dropped Q2.
const POST_ONSET_TROUGH: f64 = 0.945;
/// Voiceless onset raise. Under [`SPOKEN_ACCENT_PEAK`] so the accent is the peak,
/// and above 1.05 so the consonant-F0 test still sees the lift. 1.06 sank Q1.
const CF0_RISE: f64 = 1.075;
/// L+H* peak window, as a fraction of the vowel. 0.50–0.74 moved the high into Q3.
const LH_PEAK_LO: f64 = 0.36;
const LH_PEAK_HI: f64 = 0.58;
/// Fraction of the vowel at which a non-final accent starts to settle.
const LH_FALL_AT: f64 = 0.68;
/// Same window when a reduced vowel follows in the word ("every"). The late peak
/// landed on /v/ and both speakers heard "there very".
const LH_TAIL_LO: f64 = 0.12;
const LH_TAIL_HI: f64 = 0.34;
const LH_TAIL_FALL: f64 = 0.55;
/// Contrastive pole (`pitch_role` 2), as a multiple of the stress excursion.
const CONTRAST_TIER: f64 = 1.35;
/// Voiced stop onset dip, about −0.53 st.
const CF0_DIP: f64 = 0.970;
/// How long the consonant perturbation holds before it relaxes (s).
const CF0_HOLD: f64 = 0.036;
/// Spoken-English cosine ramp on a flat F0 gesture (s). 70 ms, on top of the scored
/// glide, left stressed vowels as flat terraces. Micro pieces use a shorter ramp.
const SPOKEN_CONTOUR_RAMP: f64 = 0.048;

const VOWEL_KEYS: [ArticKey; 9] = [ArticKey::TbX, ArticKey::TbY, ArticKey::Jaw, ArticKey::LipAp, ArticKey::LipProt, ArticKey::LipWidth, ArticKey::Root, ArticKey::Larynx, ArticKey::TtCurl];
/// what `PlanOptions::vowel_space` moves: tongue, jaw and lips, not larynx or rhotic curl
const SPACE_KEYS: [ArticKey; 7] = [ArticKey::TbX, ArticKey::TbY, ArticKey::Jaw, ArticKey::LipAp, ArticKey::LipProt, ArticKey::LipWidth, ArticKey::Root];

/// One calibrated vowel of `vowelTargets.generated.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct VowelTarget {
    pub artic: ArticPatch,
    #[serde(default)]
    pub formants: Vec<f64>,
}

/// body name → IPA → calibrated vowel
pub type VowelTable = BTreeMap<String, BTreeMap<String, VowelTarget>>;

/// The calibrated vowel table (parsed once).
pub fn vowel_table() -> &'static VowelTable {
    static T: OnceLock<VowelTable> = OnceLock::new();
    T.get_or_init(|| serde_json::from_str(include_str!("vowelTargets.generated.json")).expect("vowelTargets.generated.json"))
}

/// Diphthongs and r-coloured vowels expand to vowel sequences. American /eɪ oʊ/ glide toward
/// [i u] (Hillenbrand et al. 1995: /e/ F2 rises ~150 Hz, /o/ F1 falls with F2 steady); with
/// [ɪ ʊ] as targets they barely moved (/e/ and /ɪ/ share F2) and sounded like the steady
/// [eː oː] of Indian English. The other offglides undershoot toward [ɪ ʊ].
pub fn expand(ipa: &str) -> Option<&'static [&'static str]> {
    Some(match ipa {
        "aɪ" => &["a", "ɪ"],
        "aʊ" => &["a", "ʊ"],
        "ɔɪ" => &["ɔ", "ɪ"],
        "eɪ" => &["e", "i"],
        "oʊ" => &["o", "u"],
        // Finnish opening diphthongs (non-rising: both halves sing inside the note, targeting
        // mid-open [ɛ ɔ œ] so the jaw visibly opens from [i u̝ y]; `ʊɔ` avoids Mandarin's rising `uɔ`)
        "ie" => &["i", "ɛ"],
        "ʊɔ" => &["u̝", "ɔ"],
        "yœ" => &["y", "œ"],
        // Finnish closing/front diphthongs with calibrated Finnish endpoints
        "ɑ̠i" => &["ɑ̠", "i"],
        "ɑ̠u̝" => &["ɑ̠", "u̝"],
        "oi" => &["o", "i"],
        "ou̝" => &["o", "u̝"],
        "æ̞i" => &["æ̞", "i"],
        "œi" => &["œ", "i"],
        "u̝i" => &["u̝", "i"],
        "yi" => &["y", "i"],
        "æ̞y" => &["æ̞", "y"],
        "œy" => &["œ", "y"],
        "eu̝" => &["e", "u̝"],
        "iu̝" => &["i", "u̝"],
        "ey" => &["e", "y"],
        "iy" => &["i", "y"],
        "ɚ" => &["ɝ"],
        // English running-speech diphthongs (experiments 88 and 144). Shared symbols above stay plain.
        "aɪ\u{0320}" => &["a\u{0320}", "i\u{0320}"],
        "aʊ\u{0318}" => &["a\u{0320}", "ʊ\u{031F}"],
        "ɔɪ\u{0320}" => &["ɔ\u{0320}", "ɪ\u{0320}"],
        "eɪ\u{0320}" => &["e\u{0320}", "i\u{0320}"],
        "oʊ\u{0320}" => &["o\u{0320}", "u\u{031F}"],
        "ɚ\u{031F}" => &["ɝ\u{031F}"],
        // rising diphthongs: a short close glide into the main vowel (Mandarin's medials: 话 ua,
        // 天 iɛ, 学 yɛ), written as one nucleus so the glide sings on the beat, inside the note
        "ia" => &["i", "a"],
        "iɛ" => &["i", "ɛ"],
        "iɑ" => &["i", "ɑ"],
        "iʊ" => &["i", "ʊ"],
        "ua" => &["u", "a"],
        "uo" => &["u", "o"],
        "uɑ" => &["u", "ɑ"],
        "uə" => &["u", "ə"],
        "yɛ" => &["y", "ɛ"],
        // Mandarin's er: a central (er4: open) start, the r-colouring arriving in the held vowel
        "əɝ" => &["ə", "ɝ"],
        "aɝ" => &["a", "ɝ"],
        "uɔ" => &["u", "ɔ"],
        // Mandarin's own back u (Zee & Lee 2001: F2 ~660, English /u/'s is ~1000) as the medial glide:
        // the same compounds with `u̠` (vowel_data.rs), beside the ones above, which stay as they were
        "u̠a" => &["u̠", "a"],
        "u̠ɔ" => &["u̠", "ɔ"],
        "u̠ɑ" => &["u̠", "ɑ"],
        "u̠ə" => &["u̠", "ə"],
        "u̠aɪ" => &["u̠", "a", "ɪ"],
        "u̠eɪ" => &["u̠", "e", "i"],
        // and Mandarin's ʊ (ong, and the off-glide of ao ou iao iou, Zee & Lee: F2 ~730 where English /ʊ/ has ~1120)
        "iʊ̠" => &["i", "ʊ̠"],
        "aʊ̠" => &["a", "ʊ̠"],
        "əʊ̠" => &["ə", "ʊ̠"],
        "iaʊ̠" => &["i", "a", "ʊ̠"],
        "iəʊ̠" => &["i", "ə", "ʊ̠"],
        // a central start, Mandarin's ou ([əʊ], where English [oʊ] starts nearly at [u])
        "əʊ" => &["ə", "ʊ"],
        // triphthongs: a glide into a falling diphthong (Mandarin iao, iou, uai, uei)
        "iaʊ" => &["i", "a", "ʊ"],
        "iəʊ" => &["i", "ə", "ʊ"],
        "uaɪ" => &["u", "a", "ɪ"],
        "ueɪ" => &["u", "e", "i"],
        _ => return None,
    })
}

/// A rising nucleus (a rising diphthong or a triphthong): its first part is a short glide.
pub fn is_rising(ipa: &str) -> bool {
    let ipa = base_of(ipa);
    matches!(ipa, "ia" | "iɛ" | "iɑ" | "iʊ" | "ua" | "uo" | "uɑ" | "uə" | "yɛ" | "uɔ" | "əɝ" | "aɝ" | "iaʊ" | "iəʊ" | "uaɪ" | "ueɪ" | "u̠a" | "u̠ɔ" | "u̠ɑ" | "u̠ə" | "u̠aɪ" | "u̠eɪ" | "iʊ̠" | "iaʊ̠" | "iəʊ̠")
}

/// A rising nucleus's on-glide (its first part), sung short at the note's start.
pub fn onglide(ipa: &str) -> Option<&'static str> {
    let key = base_of(ipa);
    if is_rising(key) { expand(key).map(|p| p[0]) } else { None }
}

/// The vowel a sung note holds: a falling diphthong's first part, a rising nucleus's second, else
/// the vowel itself. A variant diphthong holds the same part as its base (the shared symbol).
pub fn held_vowel(ipa: &str) -> &str {
    let key = base_of(ipa);
    match expand(key) {
        Some(p) if p.len() >= 2 => p[usize::from(is_rising(key))],
        _ => ipa,
    }
}

/// What a held note glides off to at its end: a falling diphthong's (or a triphthong's) last part.
pub fn offglide(ipa: &str) -> Option<&'static str> {
    let key = base_of(ipa);
    match expand(key) {
        Some(p) if p.len() == 3 || (p.len() == 2 && !is_rising(key)) => Some(p[p.len() - 1]),
        _ => None,
    }
}

/// The two vowel targets of a falling diphthong ("aɪ" → ("a", "ɪ"): held, then glided to), or None.
pub fn diphthong_parts(ipa: &str) -> Option<(&'static str, &'static str)> {
    let key = base_of(ipa);
    match expand(key) {
        Some(p) if p.len() == 2 && !is_rising(key) => Some((p[0], p[1])),
        _ => None,
    }
}

/// The symbol a calibrated vowel table is read under. A listed variant with no entry of its own
/// uses its base; one with its own entry (English ɑ̘, u̟; Finnish ɑ̠, æ̞, u̝) stays itself.
fn vowel_symbol(ipa: &str) -> &str {
    let t = vowel_table();
    if t.values().any(|b| b.contains_key(ipa)) { ipa } else { base_of(ipa) }
}

pub fn is_vowel(ipa: &str, body: BodyMix) -> bool {
    let t = vowel_table();
    let sym = vowel_symbol(ipa);
    body.weights().iter().any(|(b, w)| *w > 0.0 && t.get(b.as_str()).is_some_and(|t| t.contains_key(sym))) || expand(ipa).is_some()
}

/// The calibrated articulation of a vowel for a body: between presets, the presets' calibrated
/// articulations blended by the body's weights.
pub fn vowel_artic(ipa: &str, body: BodyMix) -> Option<ArticPatch> {
    if let Some(b) = body.preset() {
        return preset_vowel_artic(ipa, b);
    }
    let w = body.weights();
    let mut parts = [(0.0, ArticPatch::default()); 3];
    for (i, (b, wi)) in w.iter().enumerate() {
        if *wi > 0.0 {
            parts[i] = (*wi, preset_vowel_artic(ipa, *b)?);
        }
    }
    Some(ArticPatch::blend(&parts))
}

fn preset_vowel_artic(ipa: &str, body: BodyName) -> Option<ArticPatch> {
    let t = vowel_table();
    let sym = vowel_symbol(ipa);
    let v = t.get(body.as_str()).and_then(|b| b.get(sym)).or_else(|| t.get("male").and_then(|m| m.get(sym)))?;
    let mut out = ArticPatch::default();
    for k in VOWEL_KEYS {
        if let Some(x) = v.artic.get(k) {
            out.set(k, x);
        }
    }
    // a rhotic's tip is raised and curled back, not resting behind the teeth: without its
    // calibrated position the tip stayed down and /ɝ/'s F3 sat ~15–20 % high (weakly rhotic). The
    // apical vowels are made with the tongue tip, at the place of the sibilant before them (ʅ
    // curled, ɿ not): their tip is part of the vowel too
    if v.artic.get(ArticKey::TtCurl).unwrap_or(0.0) > 0.05 || ipa == "ɿ" {
        if let Some(x) = v.artic.get(ArticKey::TtX) {
            out.set(ArticKey::TtX, x);
        }
        if let Some(x) = v.artic.get(ArticKey::TtY) {
            out.set(ArticKey::TtY, x);
        }
    }
    Some(out)
}

/// Parse the vowel and consonant tables now (so nothing initialises lazily on the audio thread).
pub fn init() {
    vowel_table();
    super::inventory::init();
}

/// Apply a speaker's uniform articulatory vowel-space scale around `schwa` on [`SPACE_KEYS`].
/// Shared by [`plan_speech`] and `chimera calibrate speaker`.
pub fn apply_vowel_space(v: &mut ArticPatch, schwa: &ArticPatch, space: f64) {
    if (space - 1.0).abs() <= 1e-12 {
        return;
    }
    for k in SPACE_KEYS {
        if let (Some(x), Some(c)) = (v.get(k), schwa.get(k)) {
            v.set(k, c + space * (x - c));
        }
    }
}

/// Apply a speaker's 2×2 articulatory vowel-space affine warp to a single vowel patch `v`
/// centred on `schwa`. Shared by [`plan_speech`] and `chimera calibrate speaker`.
pub fn apply_vowel_affine(v: &mut ArticPatch, schwa: &ArticPatch, ipa: &str, af: &VowelAffine) {
    if let (Some(x), Some(y), Some(cx), Some(cy)) = (
        v.get(ArticKey::TbX),
        v.get(ArticKey::TbY),
        schwa.get(ArticKey::TbX),
        schwa.get(ArticKey::TbY),
    ) {
        let dx = x - cx;
        let dy = y - cy;
        v.set(ArticKey::TbX, clamp(cx + af.tb_xx * dx + af.tb_xy * dy + af.tb_x_shift, 1.2, 5.4));
        v.set(ArticKey::TbY, clamp(cy + af.tb_yx * dx + af.tb_yy * dy + af.tb_y_shift, 4.6, 8.7));
    }
    if let (Some(j), Some(cj)) = (v.get(ArticKey::Jaw), schwa.get(ArticKey::Jaw)) {
        v.set(ArticKey::Jaw, clamp(cj + af.jaw_scale * (j - cj) + af.jaw_shift, -0.1, 2.6));
    }
    if af.lip_round != 1.0 {
        if let Some(lp) = v.get(ArticKey::LipProt) {
            v.set(ArticKey::LipProt, clamp(lp * af.lip_round, -0.1, 1.5));
        }
        if let Some(lw) = v.get(ArticKey::LipWidth) {
            v.set(ArticKey::LipWidth, clamp(1.0 - (1.0 - lw) * af.lip_round, 0.04, 1.0));
        }
    }
    if af.root_shift != 0.0
        && let Some(rt) = v.get(ArticKey::Root)
    {
        v.set(ArticKey::Root, clamp(rt + af.root_shift, -1.35, 1.35));
    }
    if af.rhotic_curl != 1.0 && matches!(base_of(ipa), "ɝ" | "ɚ") {
        if let Some(tc) = v.get(ArticKey::TtCurl) {
            v.set(ArticKey::TtCurl, clamp(tc * af.rhotic_curl, 0.0, 1.25));
        }
        if let Some(rt) = v.get(ArticKey::Root) {
            v.set(ArticKey::Root, clamp(rt - 0.35 * (af.rhotic_curl - 1.0), -1.35, 1.35));
        }
    }
}

/// Speaker-specific 2×2 articulatory vowel-space affine warp + rhotic/rounding scaling.
/// Applied to ALL spoken vowels (including close `/i, u, ɝ/`) before consonant gestures.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VowelAffine {
    #[serde(alias = "tbXX")]
    pub tb_xx: f64,
    #[serde(alias = "tbYY")]
    pub tb_yy: f64,
    #[serde(alias = "tbXY")]
    pub tb_xy: f64,
    #[serde(alias = "tbYX")]
    pub tb_yx: f64,
    pub tb_x_shift: f64,
    pub tb_y_shift: f64,
    pub jaw_scale: f64,
    pub jaw_shift: f64,
    pub lip_round: f64,
    pub root_shift: f64,
    pub rhotic_curl: f64,
}

impl Default for VowelAffine {
    fn default() -> Self {
        Self {
            tb_xx: 1.0,
            tb_yy: 1.0,
            tb_xy: 0.0,
            tb_yx: 0.0,
            tb_x_shift: 0.0,
            tb_y_shift: 0.0,
            jaw_scale: 1.0,
            jaw_shift: 0.0,
            lip_round: 1.0,
            root_shift: 0.0,
            rhotic_curl: 1.0,
        }
    }
}

impl VowelAffine {
    pub fn is_identity(&self) -> bool {
        self.tb_xx == 1.0
            && self.tb_yy == 1.0
            && self.tb_xy == 0.0
            && self.tb_yx == 0.0
            && self.tb_x_shift == 0.0
            && self.tb_y_shift == 0.0
            && self.jaw_scale == 1.0
            && self.jaw_shift == 0.0
            && self.lip_round == 1.0
            && self.root_shift == 0.0
            && self.rhotic_curl == 1.0
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlanOptions {
    pub body: BodyMix,
    /// voice-clock start time (s)
    pub t0: f64,
    /// speaking-rate multiplier (>1 = faster)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    /// baseline pitch (Hz)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f0: Option<f64>,
    /// "statement" (final fall) or "question" (final rise)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intonation: Option<Intonation>,
    /// pitch excursion for stressed syllables (fraction)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accent: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vowel_space: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlap: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vot: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vowel_back: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dur_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artic_speed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phone_len: Option<BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phone_overlap: Option<BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_open_delay: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v_open_delay: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s_sonorant_hold: Option<BTreeMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w_after_s_late: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phone_shift: Option<BTreeMap<String, BTreeMap<String, f64>>>,
    /// the last segment is held open-ended (a sung note): no end-of-breath release
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_end: Option<bool>,
    /// a sung phrase (`plan_song`): consonants given a pitch hold it, and pitch ramps shrink to
    /// fit short notes. Speech and live notes leave it unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sung: Option<bool>,
    /// English speech or plain IPA Speak input: contextual aspiration and weak-vowel timing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub english_speech: bool,
    /// The user supplied a phonetic transcription to Speak. Keep its existing spoken style
    /// while applying English word-reading adjustments only to words.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ipa_input: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vowel_final: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vowel_unstressed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vowel_coda: Option<f64>,
    /// Spoken-English phrase-final breathy taper: extra glottal abduction (cm²) over the last
    /// `phrase_taper_ms` before the exhale, on a vowel or sonorant ending only. `None` uses the
    /// spoken-English default (0.025 cm²); `Some(0.0)` disables it. Singing and other languages
    /// never apply this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phrase_taper: Option<f64>,
    /// Length of [`Self::phrase_taper`] in milliseconds (default 90).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phrase_taper_ms: Option<f64>,
    /// Spoken-English intonation tiers. `None` uses [`SpokenContour::DEFAULT`] on spoken English
    /// (`english_speech && !sung`), and the legacy pitch law on other languages and singing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contour: Option<SpokenContour>,
    /// Speaker-specific 2×2 articulatory vowel-space affine warp (spoken only, None = bit-identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vowel_affine: Option<VowelAffine>,
    /// Override declarative phrase F0 declination slope (`STMT_DECL = 0.195` default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f0_decl: Option<f64>,
    /// Speaker vowel-to-consonant duration multiplier (`1.0` = default, bit-identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vowel_dur_scale: Option<f64>,
    /// Speaker stressed-to-unstressed vowel duration contrast (`1.0` = default, bit-identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stressed_dur_scale: Option<f64>,
    /// Speaker velar nasal coarticulation multiplier on vowels next to /m n ŋ/ (`1.0` = default, bit-identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub velum_coart: Option<f64>,
    /// Speaker syllable stress-to-unstressed subglottal breath modulation (`0.0` = default, bit-identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub breath_dyn: Option<f64>,
    /// Speaker phrase Q1->Q4 breath declination span multiplier (`1.0` = default, bit-identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub breath_span: Option<f64>,
    /// The previous phrase was a continuation: lift the first vowel slightly (phrase-start reset).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub onset_reset: bool,
    /// Declination clock shared with neighbouring phrases (experiment 233 soft juncture).
    /// `None` declines across this phrase alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decl_origin: Option<f64>,
    /// Length of the shared declination clock, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decl_span: Option<f64>,
    /// Pre-nuclear primaries already spoken in earlier phrases of the same declination.
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub primary_k0: usize,
    /// Medial piece of a statement: statement tiers, no nuclear accent, no final fall.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub medial_phrase: bool,
    /// The previous flat cut had no pause of its own. The onset lead is 40 ms
    /// instead of 60 ms, so the gap stays under the 50 ms pause counter.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub short_juncture: bool,
    /// This phrase shares a declination with a following yes/no question. Flat pieces
    /// keep the question's [`SPOKEN_DECL`] instead of stepping to [`STMT_DECL`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub question_chain: bool,
    /// Use exact `min(1, weight/2)` + `strength=6` aspiration threshold inversion (false = legacy).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub vot_fix: bool,
    /// Keep utterance-final stop burst breath window un-clipped past `breath_end` (false = legacy).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub final_burst_fix: bool,
    /// Support transglottal flow through a spoken English voiced velar closure.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub v6_event_plan: bool,
}

fn is_zero_usize(n: &usize) -> bool {
    *n == 0
}

/// Accent tiers for spoken English, as multiples of the stress excursion (`accent`, 0.22).
/// The nuclear vowel falls; a continuation keeps its accent through the first half and settles
/// +5.5% above the declination line; an exclamation widens the register and breath.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpokenContour {
    /// First primary, when the phrase has another primary after it.
    pub onset: f64,
    /// Other pre-nuclear primaries. 1.0 does not dip.
    pub medial: f64,
    /// Nuclear vowel (or an explicit `*focus*` uses its wider focus tier: 1.75 / 1.90).
    pub nuclear: f64,
    /// F0 gesture ramp (s). Sung notes with a written pitch ignore this.
    pub ramp: f64,
}

impl SpokenContour {
    /// Spoken-English default (experiment 226, ramp shortened in 233): onset ×1.05,
    /// medial ×1.00, nuclear ×1.45, 48 ms ramp.
    pub const DEFAULT: Self = Self { onset: 1.05, medial: 1.00, nuclear: 1.45, ramp: SPOKEN_CONTOUR_RAMP };
}

/// Spoken-English phrase-final breathy taper (experiment 226): 0.025 cm² over the last 90 ms before exhale.
/// A longer 0.045 cm² / 170 ms opening, stacked on the convex breath fade, pushed the
/// phrase-final intensity drop past 7 dB and the female HNR drop to 6 dB (experiment 233).
const SPOKEN_PHRASE_TAPER_CM2: f64 = 0.025;
const SPOKEN_PHRASE_TAPER_MS: f64 = 90.0;

/// JS truthiness of an optional number (`if (s.f0)`: 0 and NaN are false).
#[inline]
pub(crate) fn truthy(x: Option<f64>) -> bool {
    matches!(x, Some(v) if v != 0.0 && !v.is_nan())
}

/// `Partial<HumanArtic>` as gesture targets
#[inline]
pub(crate) fn artic_targets(p: &ArticPatch) -> Targets {
    let mut t = Targets::default();
    for (k, x) in p.iter() {
        t.set(k, x);
    }
    t
}

#[inline]
fn one(k: impl Into<ControlKey>, x: f64) -> Targets {
    Targets::default().with(k, x)
}

/// A planner segment: the input segment plus what the planner attaches to it.
/// Segments [`plan_timed`] handles without allocating (a live note has at most 19: a legato
/// triphthong's off-glide and 8 coda consonants, 8 onset consonants, an on-glide and the vowel).
pub const INLINE_SEGMENTS: usize = 24;

/// A segment whose duration is settled: what [`plan_timed`] plans from. The marks are
/// [`Segment`]'s.
#[derive(Clone, Copy, Debug, Default)]
pub struct TimedSegment<'a> {
    pub ipa: &'a str,
    /// duration (s), before the speaking rate
    pub dur: f64,
    pub stress: Option<u8>,
    pub f0: Option<f64>,
    pub aspirated: Option<bool>,
    pub vot: Option<f64>,
    pub short_ramp: Option<bool>,
    pub nasalized: Option<bool>,
    pub palatalized: Option<bool>,
    pub breathy: Option<bool>,
    pub glide: Option<f64>,
    pub word_end: bool,
    pub pitch_role: u8,
}

/// What [`plan_timed`] returns besides the gestures.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    /// end of the last segment (s)
    pub end: f64,
    /// start and end of the last segment (s)
    pub last: (f64, f64),
}

struct Seg<'a> {
    ipa: &'a str,
    dur: f64,
    stress: Option<u8>,
    f0: Option<f64>,
    def: Option<PhonemeDef>,
    vowel: Option<ArticPatch>,
    glide_from: bool,
    aspirated: Option<bool>,
    vot: Option<f64>,
    short_ramp: Option<bool>,
    nasalized: Option<bool>,
    palatalized: Option<bool>,
    breathy: Option<bool>,
    /// a glide off the vowel before it, reached over this long (s): see `Segment::glide`
    glide: Option<f64>,
    word_end: bool,
    pitch_role: u8,
}

/// Lateral side-channel release before a tip closure (experiment 111).
const SIDES_CLOSE_LEAD: f64 = 0.045;
const SIDES_CLOSE_SPEED: f64 = 3.0;
/// Before /ɹ/ the same seal is shorter. A 45 ms close turns the tail of dark /ɫ/
/// into a stop; 25 ms shuts the side channel as the rhotic begins (experiment 213).
const RHOTIC_SIDES_LEAD: f64 = 0.025;

fn sides_open(d: &PhonemeDef) -> bool {
    d.targets.get(ArticKey::Lateral).is_some()
}

fn sides_close_lead(d: &PhonemeDef, rhotic: bool) -> Option<f64> {
    if sides_open(d) || !d.dominant.contains(&ArticKey::TtY) {
        return None;
    }
    match d.manner {
        Manner::Stop | Manner::Nasal | Manner::Affricate | Manner::Tap => Some(SIDES_CLOSE_LEAD),
        // Spoken only (`rhotic`): dark /ɫ/ was leaving its side channel open into /ɹ/
        // ("small river" → "small lever", experiment 213).
        Manner::Approximant if rhotic && matches!(d.ipa, "ɹ" | "ɻ") => Some(RHOTIC_SIDES_LEAD),
        Manner::Fricative => Some(0.0),
        _ => None,
    }
}

fn is_approx_phone(ipa: &str) -> bool {
    matches!(ipa, "l" | "ɫ" | "ɭ" | "ʎ" | "ɹ" | "w" | "j")
}

fn is_front_vowel(ipa: &str) -> bool {
    matches!(base_of(ipa), "i" | "ɪ" | "e" | "ɛ" | "æ" | "y")
}

fn following_vowel<'a>(segs: &'a [Seg<'a>], i: usize) -> Option<&'a Seg<'a>> {
    let next = segs.get(i + 1)?;
    if next.vowel.is_some() {
        return Some(next);
    }
    if is_approx_phone(next.ipa) {
        return segs.get(i + 2).filter(|n| n.vowel.is_some());
    }
    None
}

fn nearest_vowel_patch<'a>(segs: &'a [Seg<'a>], i: usize, dir: isize) -> Option<&'a ArticPatch> {
    let mut j = i as isize + dir;
    while j >= 0 && (j as usize) < segs.len() {
        if let Some(v) = segs[j as usize].vowel.as_ref() {
            return Some(v);
        }
        j += dir;
    }
    None
}

/// glottal abduction of breathy voice: /ɦ/'s, a gap the folds still vibrate across
const BREATHY_ABDUCTION: f64 = 0.1;
/// how long past its release a breathy-voiced stop's folds stay apart (s), at most to the end of
/// the next segment
const BREATHY_RELEASE: f64 = 0.08;

/// A trill's strikes, `TRILL_HZ` a second: the share of each cycle spent at the place, the
/// ramps (s), the articulator speed, and how far (cm) the tongue is pulled back between strikes.
/// The tongue is too slow (13 Hz) to strike 26 times a second and reopen: at 26 Hz it hovered
/// near the ridge with the voicing all but gone; and above speed 6 it overshot and bounced.
const TRILL_HZ: f64 = 20.0;
const TRILL_STRIKE: f64 = 0.45;
const TRILL_RAMP: f64 = 0.004;
const TRILL_SPEED: f64 = 3.5;
const TRILL_OPEN: f64 = 1.6;

/// where a trill's articulator is pulled back to between strikes: away from the place by
/// `TRILL_OPEN` (cm) for the tongue, by an open lip gap for the lips
fn trill_open(closed: &ArticPatch) -> ArticPatch {
    let mut open = ArticPatch::default();
    for (k, v) in closed.iter() {
        match k {
            ArticKey::TtY | ArticKey::TbY => {
                open.set(k, v - TRILL_OPEN);
            }
            ArticKey::LipAp => {
                open.set(k, v + 0.4);
            }
            _ => {}
        }
    }
    open
}

/// velum port area (cm²) of a nasalized vowel, and the ramps of its lowering and raising (s)
const NASAL_VOWEL_PORT: f64 = 0.3;
const NASAL_VOWEL_RAMP: f64 = 0.04;

#[derive(Clone, Copy)]
struct Span {
    t0: f64,
    t1: f64,
}

/// Whether this stop starts a word/component onset or a stressed syllable's onset.
fn english_stop_aspirates(input: &[Segment], i: usize, body: BodyMix) -> bool {
    let word_initial = i == 0 || input[i].component_start
        || input[i - 1].word_end == Some(true) || input[i - 1].ipa == "_";
    for j in i + 1..input.len() {
        let next = &input[j];
        if input[j - 1].word_end == Some(true) || next.component_start || next.ipa == "_" {
            break;
        }
        if is_vowel(&next.ipa, body) {
            let after_onset_s = !word_initial && input[i - 1].ipa == "s"
                && is_english_onset(&input[i - 1..j]);
            return (word_initial || next.stress.unwrap_or(0) > 0) && !after_onset_s;
        }
        // Longer English onsets extend legal shorter clusters.
        if !is_english_onset(&input[i..=j]) {
            break;
        }
    }
    false
}

pub fn plan_utterance(input: &[Segment], o: &PlanOptions) -> Plan {
    let mut plan = Plan::default();
    plan.end = plan_utterance_into(input, o, Some(&mut plan), false).end;
    plan
}

/// With no output, stop once the segment clock is known. The pitch-span preview and
/// the emitted plan then apply exactly the same timing rules, including split vowels.
fn plan_utterance_into(input: &[Segment], o: &PlanOptions, output: Option<&mut Plan>, share_r_lead: bool) -> Timing {
    let body = o.body;
    let spoken = o.sung != Some(true);
    let english_speech = o.english_speech && spoken && o.open_end != Some(true);
    // durations by the Klatt rules, on whole segments (diphthongs before they are split)
    let mut durs = speech_durations(
        input,
        |s| {
            if is_vowel(&s.ipa, body) {
                return SegInfo { vowel: true, ..Default::default() };
            }
            let d = phoneme(&s.ipa, body);
            SegInfo { vowel: false, manner: d.map(|d| d.manner), voiced: Some(d.is_some_and(|d| d.voicing == Voicing::Voiced)), dur: d.map(|d| d.dur) }
        },
        english_speech,
        KlattScale { phrase_final: o.vowel_final, unstressed: o.vowel_unstressed, voiceless_coda: o.vowel_coda },
        !(english_speech && o.intonation == Some(Intonation::Flat)),
        english_speech && !o.ipa_input,
    );
    if spoken {
        for (d, s) in durs.iter_mut().zip(input) {
            let styled = o.phone_len.as_ref().and_then(|len| {
                let b = base_of(&s.ipa);
                len.get(&s.ipa).copied().or_else(|| (b != s.ipa).then(|| len.get(b)).flatten().copied())
            });
            if let Some(k) = styled.or_else(|| kept_len(&s.ipa)) {
                *d *= k;
            }
        }
    }
    if share_r_lead {
        // The tongue starts shaping /ɹ/ in the automatic breath lead. Count that
        // preparation once, leaving at least the Klatt minimum for the rhotic.
        let min_r = inherent_ms("ɹ").expect("English rhotic duration").1 * 0.001;
        let room = (durs[0] - min_r).max(0.0);
        durs[0] -= room.min(SHORT_JUNCTURE_LEAD * o.rate.unwrap_or(1.0));
    }
    let timed = input.iter().zip(&durs).enumerate().map(|(i, (s, d))| {
        // Resolve English's contextual default before expanding diphthongs. Timed singing
        // and live notes keep their existing release rule, as do front ends with their own timing.
        let aspirated = s.aspirated.or_else(|| {
            if !english_speech || s.vot.is_some() {
                return None;
            }
            let stop = phoneme(&s.ipa, body).is_some_and(|p| p.manner == Manner::Stop && p.voicing == Voicing::Voiceless);
            stop.then(|| english_stop_aspirates(input, i, body))
        });
        TimedSegment {
            ipa: &s.ipa,
            dur: *d,
            stress: s.stress,
            f0: s.f0,
            aspirated,
            vot: s.vot,
            short_ramp: s.short_ramp,
            nasalized: s.nasalized,
            palatalized: s.palatalized,
            breathy: s.breathy,
            glide: s.glide,
            word_end: s.word_end == Some(true),
            pitch_role: s.pitch_role,
        }
    });
    let (gestures, segments) = output.map(|p| {
        p.segments.reserve(input.len());
        (&mut p.gestures, &mut p.segments)
    }).unzip();
    plan_timed_inner(timed, o, gestures, segments, false)
}

/// [`plan_utterance`] after the durations are known: appends the gestures to `gestures` and, if
/// given, the timeline to `planned` (which allocates, for its strings).
pub fn plan_timed<'a>(input: impl Iterator<Item = TimedSegment<'a>>, o: &PlanOptions, gestures: &mut Vec<Gesture>, planned: Option<&mut Vec<PlannedSegment>>) -> Timing {
    plan_timed_inner(input, o, Some(gestures), planned, true)
}

fn plan_timed_inner<'a>(input: impl Iterator<Item = TimedSegment<'a>>, o: &PlanOptions, gestures: Option<&mut Vec<Gesture>>, mut planned: Option<&mut Vec<PlannedSegment>>, is_live: bool) -> Timing {
    let rate = o.rate.unwrap_or(1.0);
    let body = o.body;
    let spoken = !is_live && o.sung != Some(true);
    // expand diphthongs into two vowel targets sharing the duration
    let mut segs: SmallVec<[Seg; INLINE_SEGMENTS]> = SmallVec::new();
    for s in input {
        if let Some(parts) = expand(s.ipa) {
            let base = s.dur;
            // English spoken falling diphthongs take 40/60 (experiment 136); singing and other
            // languages keep 55/45. Spoken /ɔɪ/ spans back-rounded [o] to front [i] (45/55);
            // spoken /aɪ/ takes 50/50 so its open /a/ nucleus clears /w/ rounding and stop
            // aspiration before the /i/ offglide rises.
            let fall: &[f64] = if spoken && base_of(s.ipa) != s.ipa {
                match s.ipa {
                    "ɔɪ\u{0320}" => &[0.45, 0.55],
                    "aɪ\u{0320}" => &[0.50, 0.50],
                    _ => &[0.40, 0.60],
                }
            } else {
                &[0.55, 0.45]
            };
            let shares: &[f64] = match (parts.len(), is_rising(s.ipa)) {
                (2, false) => fall,
                (2, true) => &[0.3, 0.7],
                (3, _) => &[0.25, 0.45, 0.3],
                _ => &[1.0],
            };
            for (i, p) in parts.iter().enumerate() {
                let dur = base * shares.get(i).copied().unwrap_or(1.0);
                segs.push(Seg { ipa: p, dur, stress: s.stress, f0: s.f0, def: None, vowel: None, glide_from: i > 0, aspirated: None, vot: None, short_ramp: None, nasalized: s.nasalized, palatalized: None, breathy: s.breathy, glide: None, word_end: s.word_end && i + 1 == parts.len(), pitch_role: if i == 0 { s.pitch_role } else { 0 } });
            }
        } else {
            segs.push(Seg { ipa: s.ipa, dur: s.dur, stress: s.stress, f0: s.f0, def: None, vowel: None, glide_from: false, aspirated: s.aspirated, vot: s.vot, short_ramp: s.short_ramp, nasalized: s.nasalized, palatalized: s.palatalized, breathy: s.breathy, glide: s.glide, word_end: s.word_end, pitch_role: s.pitch_role });
        }
    }
    // 196: spoken English /ʊ/ takes 0.68 of its Klatt length (keeping 0.8 on /aʊ/'s offglide),
    // with the posture below.
    if spoken {
        for s in segs.iter_mut() {
            if s.ipa == "ʊ\u{031F}" {
                s.dur *= if s.glide_from { 0.8 } else { 0.68 };
            }
        }
    }
    let space = o.vowel_space.filter(|_| spoken).unwrap_or(1.0);
    let affine = o.vowel_affine.filter(|a| spoken && !a.is_identity());
    let v_dur_scale = o.vowel_dur_scale.filter(|&s| spoken && s != 1.0);
    let s_dur_scale = o.stressed_dur_scale.filter(|&s| spoken && s != 1.0);
    let schwa = if space != 1.0 || affine.is_some() { vowel_artic("ə", body) } else { None };
    // Multi-word spoken English. Isolated citation words have `word_end` only on the last segment.
    let connected_en = spoken && o.english_speech && segs.iter().enumerate().any(|(i, s)| s.word_end && i + 1 < segs.len());
    let lax_schwa = if connected_en { vowel_artic("ə", body) } else { None };
    let last_nuc = if connected_en {
        segs.iter().enumerate().rev().find(|(_, s)| !s.glide_from && vowel_artic(s.ipa, body).is_some()).map(|(i, _)| i)
    } else {
        None
    };
    for vi in 0..segs.len() {
        // A backed GOOSE after a labial or dorsal consonant lowers as it
        // retracts. Horizontal retraction alone can close the soft palate.
        let backed_goose = connected_en && !o.ipa_input && segs[vi].ipa == "u\u{031F}"
            && segs[vi].stress == Some(1) && !segs[vi].glide_from && segs[vi].dur / rate >= 0.120
            && vi > 0 && !segs[vi - 1].word_end
            && matches!(segs[vi - 1].ipa, "p" | "b" | "f" | "v" | "m" | "k" | "g" | "ɡ" | "h")
            && (segs[vi].word_end || !segs.get(vi + 1).is_some_and(|s| matches!(s.ipa, "l" | "ɫ" | "ɹ")));
        let tongue_shift = |key, offset| {
            if backed_goose && matches!(key, ArticKey::TbX | ArticKey::TbY) { 0.5 * offset } else { offset }
        };
        // The end of a stressed oral MOUTH diphthong stays farther back than
        // the standalone FOOT target on the adult male tract.
        let mouth_offglide = connected_en && !o.ipa_input && o.open_end != Some(true)
            && segs[vi].glide_from && segs[vi].stress == Some(1)
            && vi > 1 && segs[vi - 1].ipa == "a\u{0320}"
            && segs.get(vi + 1).is_some_and(|n|
                !matches!(base_of(n.ipa), "m" | "n" | "ŋ" | "ɹ" | "ɫ" | "l" | "ɚ" | "ɝ"));
        let s = &mut segs[vi];
        let v = vowel_artic(s.ipa, body);
        if let Some(mut v) = v {
            if let Some(n) = schwa.as_ref() {
                apply_vowel_space(&mut v, n, space);
            }
            if base_of(s.ipa) == "ɔ" {
                if let Some(dx) = o.vowel_back.filter(|_| spoken) {
                    if let Some(x) = v.get(ArticKey::TbX) {
                        v.set(ArticKey::TbX, x + dx);
                    }
                }
            }
            // English running-speech tongue-body offsets (experiment 88), skipped on offglides (138).
            if spoken && !s.glide_from {
                if let Some((dx, dy)) = spoken_shift(s.ipa, body) {
                    if let Some(x) = v.get(ArticKey::TbX) {
                        v.set(ArticKey::TbX, x + tongue_shift(ArticKey::TbX, dx));
                    }
                    if let Some(y) = v.get(ArticKey::TbY) {
                        v.set(ArticKey::TbY, y + tongue_shift(ArticKey::TbY, dy));
                    }
                }
            }
            if spoken {
                if let Some(rows) = kept_shift(s.ipa) {
                    for (name, dx) in rows {
                        if let Some(k) = ArticKey::from_name(name) {
                            if let Some(x) = v.get(k) {
                                v.set(k, x + tongue_shift(k, *dx));
                            }
                        }
                    }
                }
                // Kept dual-recogniser spoken vowel fits (experiments 196 and 198): English variants only.
                match s.ipa {
                    "ʌ\u{0320}" => {
                        if let Some(x) = v.get(ArticKey::TbX) { v.set(ArticKey::TbX, x + 0.35); }
                    }
                    "ʊ\u{031F}" => {
                        if body.preset() == Some(BodyName::Female) && !s.glide_from {
                            // Female monophthong FOOT (/ʊ/: "good", "book", "Pure") does not take
                            // the male forward/closed Extra FOOT pinch (which trapped female F1 -97 Hz
                            // and LipProt at 1.575); open jaw/lips and back tongue slightly instead.
                            if let Some(x) = v.get(ArticKey::TbX) { v.set(ArticKey::TbX, clamp(x - 0.005, 1.2, 5.4)); }
                            if let Some(x) = v.get(ArticKey::Jaw) { v.set(ArticKey::Jaw, clamp(x + 0.025, -0.1, 2.6)); }
                            if let Some(x) = v.get(ArticKey::LipProt) { v.set(ArticKey::LipProt, clamp(x - 0.175, -0.1, 1.5)); }
                            if let Some(x) = v.get(ArticKey::LipAp) { v.set(ArticKey::LipAp, clamp(x - 0.015, 0.02, 1.8)); }
                        } else {
                            let foot_shift = if mouth_offglide { 0.175 * (1.0 - body.weights()[0].1) } else { 0.175 };
                            if let Some(x) = v.get(ArticKey::TbX) { v.set(ArticKey::TbX, x + foot_shift); }
                            if let Some(x) = v.get(ArticKey::Jaw) { v.set(ArticKey::Jaw, x - foot_shift); }
                            if let Some(x) = v.get(ArticKey::LipProt) { v.set(ArticKey::LipProt, x + 0.175); }
                            if let Some(x) = v.get(ArticKey::LipAp) { v.set(ArticKey::LipAp, x - 0.175); }
                        }
                    }
                    "ə\u{031F}" => {
                        if let Some(x) = v.get(ArticKey::TbX) { v.set(ArticKey::TbX, x - 0.3); }
                    }
                    _ => {}
                }
            }
            // Experiment 234: stress-0 lax monophthongs in connected English undershoot toward
            // schwa. Tense /i u/, stressed vowels, diphthong offglides, and the phrase-final
            // nucleus keep their citation reach so the last word stays identifiable.
            if let Some(n) = lax_schwa.as_ref()
                && s.stress == Some(0)
                && !s.glide_from
                && last_nuc != Some(vi)
                && matches!(base_of(s.ipa), "ɪ" | "ɛ" | "ʊ")
            {
                for k in SPACE_KEYS {
                    if let (Some(x), Some(c)) = (v.get(k), n.get(k)) {
                        v.set(k, x + LAX_SCHWA_BLEND * (c - x));
                    }
                }
            }
            if let Some(ds) = v_dur_scale {
                s.dur *= ds;
            }
            if let Some(ss) = s_dur_scale {
                if s.stress.unwrap_or(0) > 0 {
                    s.dur *= ss;
                } else if s.stress == Some(0) {
                    s.dur /= pow(ss, 0.45);
                }
            }
            s.vowel = Some(v);
        } else {
            s.def = phoneme(s.ipa, body);
            if spoken && o.english_speech && !o.ipa_input && s.ipa == "ʃ"
                && let Some(d) = s.def.as_mut()
            {
                d.targets.set(ArticKey::LipWidth, POSTALVEOLAR_FRICTION_WIDTH);
            }
            // Spoken-female dark /ɫ/ backing: lowers female dark-L F2 (+556 Hz bias) toward ~1.1 kHz
            // without touching male, clear /l/, typed IPA, or singing.
            if spoken && o.english_speech && !o.ipa_input && s.ipa == "ɫ"
                && body.preset() == Some(BodyName::Female)
                && let Some(d) = s.def.as_mut()
            {
                if let Some(x) = d.targets.get(ArticKey::TbX) { d.targets.set(ArticKey::TbX, x - 0.25); }
                if let Some(y) = d.targets.get(ArticKey::TbY) { d.targets.set(ArticKey::TbY, y - 0.18); }
                if let Some(j) = d.targets.get(ArticKey::Jaw) { d.targets.set(ArticKey::Jaw, j + 0.08); }
            }
            if let (Some(d), Some(af)) = (s.def.as_mut(), affine.as_ref()) {
                if af.rhotic_curl != 1.0 && s.ipa == "ɹ" {
                    if let Some(tc) = d.targets.get(ArticKey::TtCurl) {
                        d.targets.set(ArticKey::TtCurl, clamp(tc * af.rhotic_curl, 0.0, 1.25));
                    }
                    if let Some(rt) = d.targets.get(ArticKey::Root) {
                        d.targets.set(ArticKey::Root, clamp(rt - 0.35 * (af.rhotic_curl - 1.0), -1.35, 1.35));
                    }
                }
            }
            if let (Some(d), Some(shift)) = (s.def.as_mut(), o.phone_shift.as_ref().filter(|_| spoken).and_then(|m| m.get(s.ipa))) {
                let deferred_sonorant = d.voicing == Voicing::Voiced
                    && matches!(d.manner, Manner::Approximant | Manner::Lateral | Manner::Nasal);
                for (k, dx) in shift {
                    if let Some(k) = ArticKey::from_name(k) {
                        if deferred_sonorant
                            && matches!(
                                k,
                                ArticKey::TbX
                                    | ArticKey::TbY
                                    | ArticKey::Jaw
                                    | ArticKey::LipProt
                                    | ArticKey::Root
                                    | ArticKey::Larynx
                            )
                        {
                            continue;
                        }
                        if let Some(x) = d.targets.get(k) {
                            d.targets.set(k, x + dx);
                        }
                    }
                }
            }
        }
    }
    // Spoken English /ɔɪ/ ("boy", "coin", "voice"): American /ɔɪ/ starts mid-back rounded
    // [o] (Lehiste & Peterson 1961: F1 ~505 Hz, F2 ~880 Hz M; calibrated /o/: 496/915 M,
    // 544/1053 F) and glides to [i] like /aɪ eɪ/.
    if spoken {
        let o_v = vowel_artic("o", body);
        let i_v = vowel_artic("i", body);
        let ih_v = vowel_artic("ɪ", body);
        for i in 0..segs.len().saturating_sub(1) {
            if segs[i].ipa == "ɔ\u{0320}" && segs[i + 1].glide_from && segs[i + 1].ipa == "ɪ\u{0320}" {
                if let Some(o_art) = o_v {
                    segs[i].vowel = Some(o_art);
                }
                if let Some(i_art) = i_v {
                    segs[i + 1].vowel = Some(i_art);
                }
            }
            // Spoken /eɪ/ before dark /ɫ/ ("pale"): the default 40/60 split + /i/ offglide reads
            // as /iɫ/ (*peel*). Keep more mid nucleus and undershoot the offglide toward /ɪ/.
            if o.english_speech
                && segs[i].ipa == "e\u{0320}"
                && segs[i + 1].glide_from
                && segs[i + 1].ipa == "i\u{0320}"
                && segs.get(i + 2).is_some_and(|nx| nx.ipa == "ɫ")
            {
                let total = segs[i].dur + segs[i + 1].dur;
                segs[i].dur = total * 0.55;
                segs[i + 1].dur = total * 0.45;
                if let Some(ih) = ih_v {
                    segs[i + 1].vowel = Some(ih);
                }
            }
        }
        // Phase 2 P0 connected spoken-female rounded-vowel lip relaxation (0.82x on connected
        // female English reading only, leaving citation words, /aʊ/ offglide, male, and singing untouched).
        let is_connected_female = o.english_speech && !o.ipa_input && body.preset() == Some(BodyName::Female) && segs.iter().filter(|s| s.word_end).count() >= 2;
        if is_connected_female && affine.as_ref().is_none_or(|af| (af.lip_round - 1.0).abs() < 1e-6) {
            for s in &mut segs {
                if s.glide_from && base_of(s.ipa) == "ʊ" {
                    continue;
                }
                // Preserve full lip rounding on inherently rounded / rhotic nuclei (/ɝ o u ɔ ʊ/).
                if matches!(base_of(s.ipa), "ɝ" | "o" | "u" | "ɔ" | "ʊ") {
                    continue;
                }
                let Some(v) = s.vowel.as_mut() else { continue };
                if let Some(lp) = v.get(ArticKey::LipProt) {
                    v.set(ArticKey::LipProt, clamp(lp * 0.82, -0.1, 1.5));
                }
                if let Some(lw) = v.get(ArticKey::LipWidth) {
                    v.set(ArticKey::LipWidth, clamp(1.0 - (1.0 - lw) * 0.82, 0.04, 1.0));
                }
            }
        }
        // Apply speaker 2x2 vowel-space affine warp AFTER /ɔɪ/ and /eɪɫ/ vowel substitutions so
        // every spoken vowel (including "boy", "voice", "pale") receives the warp consistently.
        if let (Some(af), Some(n)) = (affine.as_ref(), schwa.as_ref()) {
            for s in &mut segs {
                let Some(v) = s.vowel.as_mut() else { continue };
                apply_vowel_affine(v, n, s.ipa, af);
            }
        }
        // Apply per-phoneme articulatory shifts (`phone_shift`: exact IPA or base symbol) after
        // /ɔɪ/ & /eɪɫ/ rewrites and VowelAffine so speaker-calibrated vowel targets hit exact formants.
        if let Some(pmap) = o.phone_shift.as_ref().filter(|_| spoken) {
            for s in &mut segs {
                let Some(v) = s.vowel.as_mut() else { continue };
                let Some(shift) = pmap.get(s.ipa).or_else(|| pmap.get(base_of(s.ipa))) else { continue };
                for (name, dx) in shift {
                    let Some(k) = ArticKey::from_name(name) else { continue };
                    let Some(x) = v.get(k) else { continue };
                    let (lo, hi) = match k {
                        ArticKey::TbX => (1.2, 5.4),
                        ArticKey::TbY => (4.6, 8.7),
                        ArticKey::Jaw => (0.0, 2.5),
                        ArticKey::LipAp => (0.08, 2.2),
                        ArticKey::LipProt => (-0.1, 1.5),
                        ArticKey::LipWidth => (0.04, 1.0),
                        ArticKey::Root => (-1.35, 1.35),
                        ArticKey::Larynx => (-1.4, 1.4),
                        ArticKey::TtX => (3.5, 6.8),
                        ArticKey::TtY => (6.0, 9.75),
                        ArticKey::TtCurl => (0.0, 1.25),
                        ArticKey::Epilarynx => (0.0, 1.0),
                        _ => (-10.0, 10.0),
                    };
                    v.set(k, clamp(x + dx, lo, hi));
                }
            }
        }
        // After inserted prevocalic /ɹ/ on ER+V ("every"), clear tip curl / lip protrusion on the
        // following vowel so F3 recovers and the tail is a plain /i/, not more rhotic colour.
        if o.english_speech {
            for i in 1..segs.len().saturating_sub(1) {
                if segs[i].ipa == "ɹ"
                    && segs[i + 1].vowel.is_some()
                    && !segs[i - 1].word_end
                    && (segs[i - 1].ipa.starts_with('ɝ') || segs[i - 1].ipa.starts_with('ɚ'))
                {
                    if let Some(v) = segs[i + 1].vowel.as_mut() {
                        v.set(ArticKey::TtCurl, 0.0);
                        if let Some(p) = v.get(ArticKey::LipProt) {
                            v.set(ArticKey::LipProt, 0.3 * p);
                        }
                    }
                }
            }
        }
    }
    for i in 0..segs.len() {
        // (a pause: the utterance's start, or an explicit one, the `_` of IPA's `|` or a comma)
        let after_pause_or_obstruent = i == 0 || segs[i - 1].ipa == "_" || segs[i - 1].def.is_some_and(|d| matches!(d.manner, Manner::Stop | Manner::Affricate | Manner::Fricative));
        // Spoken English /p # ð/ ("Help the"): promoting /ð/ to a dental stop right behind a
        // voiceless bilabial stop produces a voiceless [pt] double burst ("helped the"). Keeping
        // /ð/ as a tightened dental fricative lets /p/ release directly into voiced dental friction.
        let after_voiceless_bilabial = spoken
            && o.english_speech
            && i > 0
            && segs[i - 1].def.is_some_and(|d| d.manner == Manner::Stop && d.voicing == Voicing::Voiceless && d.place == "bilabial");
        if segs[i].ipa == "ð" && after_pause_or_obstruent && !after_voiceless_bilabial {
            // /ð/ after a pause or obstruent is a dental stop held a slit short of contact so its
            // voice bar sounds through (experiments 24 and 123).
            let d = segs[i].def.as_mut().unwrap();
            d.manner = Manner::Stop;
            let mut targets = dental_closure();
            targets.set(ArticKey::TtY, DH_SLIT_TT_Y);
            d.targets = targets;
        } else if segs[i].ipa == "ð" && after_voiceless_bilabial {
            if let Some(d) = segs[i].def.as_mut() {
                if let Some(y) = d.targets.get(ArticKey::TtY) {
                    d.targets.set(ArticKey::TtY, y + 0.18);
                }
            }
        }
    }
    // Kept dual-recogniser consonant fits (experiments 195 and 196), spoken only.
    if spoken {
        let n = segs.len();
        // Spoken English rhotic & dental coarticulation:
        // 1. Dental fricatives /ð θ/ require a flat, uncurled tip at the incisors; without
        //    TtCurl = 0, a preceding /ɝ ɹ/ ("over there", "for the") leaves the blade curled
        //    through the dental span and spoils the calibrated 0.17 cm² slit.
        // 2. General American /ɛ/ before same-word coda /ɹ/ ("there", "their", "where", "chair",
        //    "bear") raises toward [e̞] (Labov et al. 2006; TSP 578 tokens: F1 −113 Hz F / −79 Hz M
        //    vs non-R /ɛ/). Blend height (TbY, Jaw, LipAp) toward calibrated /e/ without fronting
        //    TbX or lifting Larynx.
        // 3. Coda /ɹ/ lowers the larynx (−0.8, secondary for smooth transition) and retracts the
        //    root (−0.9) like calibrated /ɝ/ (Alwan et al. 1997; Espy-Wilson et al. 2000), pulling
        //    F3 down ~90–160 Hz toward the human 1.7–2.1 kHz rhotic band without touching singing
        //    or onset /ɹ/.
        if o.english_speech {
            const DH_CURL_DOM: &[ArticKey] = &[ArticKey::TtX, ArticKey::TtY, ArticKey::TtCurl];
            const L_DARK_CURL_DOM: &[ArticKey] = &[ArticKey::TtX, ArticKey::TtY, ArticKey::TtCurl, ArticKey::Lateral, ArticKey::TbX, ArticKey::TbY];
            const W_SPOKEN_DOM: &[ArticKey] = &[ArticKey::LipAp, ArticKey::LipProt, ArticKey::LipWidth, ArticKey::TbX, ArticKey::TbY, ArticKey::TtCurl];
            const PRE_R_EH_HEIGHT_BLEND: f64 = 0.65;
            const PRE_R_IH_HEIGHT_BLEND: f64 = 0.65;
            const PRE_R_AO_BLEND: f64 = 0.65;
            const PRE_R_HEIGHT_KEYS: [ArticKey; 3] = [ArticKey::TbY, ArticKey::Jaw, ArticKey::LipAp];
            const PRE_R_AO_KEYS: [ArticKey; 5] = [ArticKey::TbY, ArticKey::Jaw, ArticKey::LipAp, ArticKey::LipProt, ArticKey::LipWidth];
            for i in 0..n {
                // Spoken English prevocalic /tʃ/: the Klatt 145 ms base stretched by rate 0.86
                // reaches ~165–170 ms (+oral release lag), giving ~100 ms of voiceless frication
                // once abduction holds through release (reads as /ʃ/). Coda /tʃ/ before a
                // consonant or pause already loses tail to the next closure or exhale and needs
                // its full span to hold closure after /ɹ/ (*porch*, *birch*).
                if segs[i].ipa == "tʃ" && segs.get(i + 1).is_some_and(|nx| nx.vowel.is_some()) {
                    segs[i].dur *= 0.86;
                }
                // Stressed /ɪ/ into same-word /tʃ/ ("pitcher"): a short nucleus + strong closure
                // leaves a gap Whisper fills as /k/ (*picture*). Give the vowel a little more
                // modal voice before the seal.
                if segs[i].ipa.starts_with('ɪ')
                    && segs[i].stress.unwrap_or(0) > 0
                    && !segs[i].word_end
                    && segs.get(i + 1).is_some_and(|nx| nx.ipa == "tʃ")
                {
                    segs[i].dur += 0.018;
                }
                // Spoken English non-utterance-final pre-fortis /ɑ̘/ before a voiceless stop (*shop*
                // at a medial break, *box*, *stockings*): Klatt's long (240, 100) /ɑ/
                // stretched by medial phrase-final lengthening reached 276 ms (> *sharp*'s /ɑɹ/ at
                // 205 ms), causing both voices to read *shop* as *sharp*. Utterance-final words
                // (*chalk.*) keep true sentence-final lengthening; medial/internal pre-fortis /ɑ̘/
                // is capped at 155 ms pre-rate (~180 ms spoken). A soft juncture is medial too.
                if segs[i].ipa == "ɑ\u{0318}" {
                    // A fricative can stand between the nucleus and the final stop (*soft*, *cost*).
                    // Follow it only inside this word, and retain lengthening at the utterance end.
                    let cluster = !o.ipa_input
                        && segs[i].stress.unwrap_or(0) > 0
                        && !segs[i].word_end
                        && segs.get(i + 1).is_some_and(|s| {
                            !s.word_end && s.def.is_some_and(|d| d.manner == Manner::Fricative && d.voicing == Voicing::Voiceless)
                        })
                        && segs.get(i + 2).is_some_and(|s| s.word_end);
                    let stop = i + if cluster { 2 } else { 1 };
                    let medial = stop + 1 < n || intonation_is_medial(o.intonation);
                    let voiceless_stop = segs.get(stop).and_then(|s| s.def)
                        .is_some_and(|d| d.manner == Manner::Stop && d.voicing == Voicing::Voiceless);
                    if medial && voiceless_stop {
                        segs[i].dur = js_min(segs[i].dur, 0.155);
                    }
                }
            }
            for s in segs.iter_mut() {
                if matches!(s.ipa, "ð" | "θ") {
                    if let Some(d) = s.def.as_mut() {
                        d.targets.set(ArticKey::TtCurl, 0.0);
                        d.dominant = DH_CURL_DOM;
                        // The old +0.20 tip raise, on a 9.5 kHz slit cap, parked /θ/ above 8 kHz
                        // (heard as /s/). The flat-slit band carries that energy now, so /θ/
                        // keeps its calibrated height. /ð/ is closed by the following vowel
                        // down to a leak; a slightly lower tip leaves a fricative slit.
                        if s.ipa == "ð" {
                            if let Some(y) = d.targets.get(ArticKey::TtY) {
                                d.targets.set(ArticKey::TtY, y - 0.12);
                            }
                        }
                    }
                } else if s.ipa == "dʒ" {
                    // Spoken English /dʒ/: 0.75 lip protrusion over-rounded the postalveolar release
                    // into /u̟/ (*juice* → /dʒɹus/); moderating protrusion to 0.45 cleans the transition.
                    if let Some(d) = s.def.as_mut() {
                        d.targets.set(ArticKey::LipProt, 0.45);
                    }
                } else if s.ipa == "ɹ" {
                    if let Some(d) = s.def.as_mut() {
                        d.targets.set(ArticKey::Larynx, -0.8);
                        d.targets.set(ArticKey::Root, -0.9);
                    }
                } else if s.ipa == "ʒ" {
                    if let Some(d) = s.def.as_mut() {
                        if let Some(y) = d.targets.get(ArticKey::TtY) {
                            d.targets.set(ArticKey::TtY, y + 0.055);
                        }
                    }
                } else if s.ipa == "w" {
                    // Spoken English /w/: the default approximant (LipAp 0.28, TbX 2.30) leaves
                    // ~0.36–0.41 cm² at the lips and F2 ~930–1090 Hz (right in /l/ territory,
                    // especially under Exp 227's 1.5x lip radiation). Narrowing the rounded lip
                    // channel (~0.11–0.13 cm², Stevens 1998), nudging the velar body slightly
                    // back/down along the soft palate, and uncurling the tip after rhotics lowers
                    // F1/F2 into the human /w/ band (~360/740 Hz M, ~405/875 Hz F) without
                    // frication or disturbing singing / other languages.
                    if let Some(d) = s.def.as_mut() {
                        if let Some(x) = d.targets.get(ArticKey::LipAp) {
                            d.targets.set(ArticKey::LipAp, x - 0.24);
                        }
                        if let Some(x) = d.targets.get(ArticKey::LipProt) {
                            d.targets.set(ArticKey::LipProt, x + 0.10);
                        }
                        if let Some(x) = d.targets.get(ArticKey::LipWidth) {
                            d.targets.set(ArticKey::LipWidth, x - 0.05);
                        }
                        if let Some(x) = d.targets.get(ArticKey::TbX) {
                            d.targets.set(ArticKey::TbX, x - 0.15);
                        }
                        if let Some(x) = d.targets.get(ArticKey::TbY) {
                            d.targets.set(ArticKey::TbY, x - 0.05);
                        }
                        d.targets.set(ArticKey::TtCurl, 0.0);
                        d.dominant = W_SPOKEN_DOM;
                    }
                }
            }
            let e_v = vowel_artic("e", body);
            let i_v = vowel_artic("i", body);
            let o_v = vowel_artic("o", body);
            for i in 0..n.saturating_sub(1) {
                // Dark /ɫ/ after /ʊ/ ("full", "wolf"): /ʊ/'s high lip protrusion (1.5) + advanced
                // root (+0.44) carried into /ɫ/'s high dorsum (TbY=6.8) creates a rhotic F3~2.0 kHz
                // cavity ("full" → "third/thirl", "wolf" → /wɝ/). Lowering the dorsum and retracting
                // the root (Sproat & Fujimura 1993) while easing lip protrusion restores dark /ɫ/.
                if segs[i].ipa == "ʊ\u{031F}" && !segs[i].word_end && segs[i + 1].ipa == "ɫ" {
                    if let Some(d) = segs[i + 1].def.as_mut() {
                        d.targets.set(ArticKey::TbY, 6.4);
                        d.targets.set(ArticKey::Root, -0.35);
                        d.targets.set(ArticKey::LipProt, 0.3);
                    }
                }
                // Connected English dark /ɫ/ after rhotic /ɝ ɚ ɹ/ ("curls", "world", "girl"):
                // uncurl the blade so the preceding rhotic curl doesn't leak into the lateral.
                // Connected English /ɝ/ F3 grounding: the calibrated female table sits at F3=2183 Hz
                // (vs target 1929 Hz); lowering larynx by -0.20 pulls F3 down naturally without hurting
                // tongue height or typed IPA.
                if !o.ipa_input && segs[i].ipa.starts_with('ɝ') {
                    if let Some(v) = segs[i].vowel.as_mut() {
                        if let Some(l) = v.get(ArticKey::Larynx) { v.set(ArticKey::Larynx, clamp(l - 0.20, -1.4, 1.4)); }
                    }
                }
                if !o.ipa_input
                    && !segs[i].word_end
                    && (segs[i].ipa.starts_with('ɝ') || segs[i].ipa.starts_with('ɚ') || segs[i].ipa == "ɹ")
                    && segs[i + 1].ipa == "ɫ"
                {
                    if let Some(d) = segs[i + 1].def.as_mut() {
                        d.targets.set(ArticKey::TtCurl, 0.0);
                        d.dominant = L_DARK_CURL_DOM;
                    }
                }
                let same_word_coda_r = segs[i].vowel.is_some()
                    && !segs[i].word_end
                    && segs[i + 1].ipa == "ɹ"
                    && (segs[i + 1].word_end || segs.get(i + 2).is_none_or(|nx| nx.vowel.is_none()));
                if same_word_coda_r {
                    if let Some(d) = segs[i + 1].def.as_mut() {
                        d.targets.set(ArticKey::TtX, 5.18);
                        d.targets.set(ArticKey::TtY, 9.48);
                        d.targets.set(ArticKey::LipProt, 0.90);
                    }
                    if segs[i].ipa == "ɔ\u{0320}" {
                        if let (Some(v), Some(target)) = (segs[i].vowel.as_mut(), o_v.as_ref()) {
                            for k in PRE_R_AO_KEYS {
                                if let (Some(x), Some(t)) = (v.get(k), target.get(k)) {
                                    v.set(k, x + PRE_R_AO_BLEND * (t - x));
                                }
                            }
                        }
                    } else {
                        let raise_to = if segs[i].ipa == "ɛ\u{0320}" {
                            e_v.as_ref().map(|t| (t, PRE_R_EH_HEIGHT_BLEND))
                        } else if segs[i].ipa.starts_with('ɪ') && segs[i].stress.unwrap_or(0) > 0 {
                            i_v.as_ref().map(|t| (t, PRE_R_IH_HEIGHT_BLEND))
                        } else {
                            None
                        };
                        if let (Some(v), Some((target, blend))) = (segs[i].vowel.as_mut(), raise_to) {
                            for k in PRE_R_HEIGHT_KEYS {
                                if let (Some(x), Some(t)) = (v.get(k), target.get(k)) {
                                    v.set(k, x + blend * (t - x));
                                }
                            }
                        }
                    }
                }
            }
        }
        for i in 0..n {
            let before_front = segs[i].ipa == "l" && following_vowel(&segs, i).is_some_and(|v| is_front_vowel(v.ipa));
            if before_front {
                if let Some(d) = segs[i].def.as_mut() {
                    d.targets.set(ArticKey::TbX, 3.1);
                    d.targets.set(ArticKey::TbY, 7.0);
                    if let Some(y) = d.targets.get(ArticKey::TtY) {
                        d.targets.set(ArticKey::TtY, y + 0.25);
                    }
                }
            } else if segs[i].ipa == "f" || (o.english_speech && segs[i].ipa == "v") {
                let is_f = segs[i].ipa == "f";
                let female_coda = o.english_speech && segs[i].word_end && body.preset() == Some(BodyName::Female);
                if let Some(d) = segs[i].def.as_mut() {
                    if let Some(x) = d.targets.get(ArticKey::LipAp) {
                        let next = if is_f {
                            // Calibrated lipAp is already the slit (0.016 M / 0.013 F). A fixed
                            // 0.02 cm tuck drives it negative, pins minA under the self-branch
                            // cap, and chokes the middle of /f/ by about 4 dB. Keep a small
                            // tuck, never below a radiating aperture. A word-final female /f/
                            // tucks less: her tract was the one the full tuck pinched shut.
                            let tuck = if female_coda { 0.0 } else { 0.008 };
                            js_max(0.008, x - tuck)
                        } else {
                            // Spoken /v/ at the calibrated aperture (0.031 M / 0.028 F) is a
                            // voice bar: almost no labiodental jet. A tuck tightens the slit
                            // enough to fricate and leaves it wider than /f/. Her smaller
                            // tract (k = 0.9) chokes the same coordinate, so she tucks less.
                            let (tuck, floor) = if body.preset() == Some(BodyName::Female) { (0.008, 0.020) } else { (0.016, 0.014) };
                            js_max(floor, x - tuck)
                        };
                        d.targets.set(ArticKey::LipAp, next);
                    }
                }
            }
        }
        // Apply per-speaker articulatory posture shifts (`phone_shift`) to voiced sonorants
        // (/ɫ l ɹ w j m n ŋ/) on non-closure posture keys only (never touching tip/lip seals).
        if let Some(pmap) = o.phone_shift.as_ref() {
            for s in &mut segs {
                if s.vowel.is_some() {
                    continue;
                }
                let Some(d) = s.def.as_mut() else { continue };
                if d.voicing != Voicing::Voiced || !matches!(d.manner, Manner::Approximant | Manner::Lateral | Manner::Nasal) {
                    continue;
                }
                let Some(shift) = pmap.get(s.ipa).or_else(|| pmap.get(base_of(s.ipa))) else { continue };
                for (name, dx) in shift {
                    let Some(k) = ArticKey::from_name(name) else { continue };
                    let (lo, hi) = match k {
                        ArticKey::TbX => (1.2, 5.2),
                        ArticKey::TbY => (4.8, 8.2),
                        ArticKey::Jaw => (0.05, 2.2),
                        ArticKey::LipProt => (-0.1, 1.5),
                        ArticKey::Root => (-1.35, 1.35),
                        ArticKey::Larynx => (-1.4, 1.4),
                        _ => continue,
                    };
                    let base = d.targets.get(k).unwrap_or_else(|| crate::anatomy::human::NEUTRAL.get(k));
                    d.targets.set(k, clamp(base + dx, lo, hi));
                }
            }
        }
    }
    // Breath onset lead. A flat cut with no pause of its own uses 40 ms, under
    // the 50 ms pause counter, and that phrase does not exhale. A real break
    // (vowel-final or heavy, 140 ms) keeps 60 ms so the gap matches the
    // intelligibility of the longer hole. A multi-word utterance's first piece
    // uses 30 ms: a 60 ms lead phonated a schwa Whisper heard as "a" before
    // "strong". Citation words and singing keep 60 ms.
    let first_piece = o.decl_origin.is_none_or(|origin| (o.t0 - origin).abs() < 1e-3);
    let onset_lead = if !first_piece && o.english_speech && o.short_juncture {
        SHORT_JUNCTURE_LEAD
    } else if connected_en && first_piece {
        0.030
    } else {
        0.06
    };
    let mut t = o.t0 + onset_lead;
    let mut times: SmallVec<[Span; INLINE_SEGMENTS]> = SmallVec::new();
    let dur_scale = o.dur_scale.filter(|_| spoken).unwrap_or(1.0);
    for s in &segs {
        let mut d = s.dur / rate;
        if s.vowel.is_none() {
            d *= dur_scale;
        }
        // Heard cap. Phrase-final ×1.4 and a voiced fricative's ×1.6, then the reading rate,
        // stretched "served"'s /ɝ/ to ~345 ms against TSP's ~170 ms. 310 ms trims only that
        // extreme outlier without clipping the next tier ("chair" ~303 ms, "planks" ~294 ms).
        if o.english_speech && spoken && s.vowel.is_some() && d > SPOKEN_VOWEL_CAP {
            d = SPOKEN_VOWEL_CAP;
        }
        times.push(Span { t0: t, t1: t + d });
        t += d;
    }
    let end = t;
    let last = times.last().map_or((end, end), |x| (x.t0, x.t1));
    let timing = Timing { end, last };
    let Some(gestures) = gestures else { return timing };
    let first_gesture = gestures.len();
    let overlap = o.overlap.filter(|_| spoken).unwrap_or(if connected_en {
        CONNECTED_OVERLAP
    } else if o.english_speech && spoken {
        SPOKEN_OVERLAP
    } else {
        1.0
    });
    let default_vot = o.vot.filter(|_| spoken).unwrap_or(DEFAULT_VOT);
    // ---- vowel gestures: overlap neighbours so the tongue travels vowel-to-vowel
    let v_idx: SmallVec<[usize; INLINE_SEGMENTS]> = segs.iter().enumerate().filter(|(_, s)| s.vowel.is_some()).map(|(i, _)| i).collect();
    for (n, &i) in v_idx.iter().enumerate() {
        let prev = if n > 0 { times[v_idx[n - 1]].t1 } else { times[i].t0 - 0.08 };
        let next = if n < v_idx.len() - 1 { times[v_idx[n + 1]].t0 } else { times[i].t1 + 0.08 };
        let mut r_in = js_max(0.03, 0.75 * overlap * (times[i].t0 - prev)) + 0.01;
        let mut r_out = js_max(0.03, 0.4 * overlap * (next - times[i].t1)) + 0.01;
        if let Some(k) = o.phone_overlap.as_ref().filter(|_| spoken).and_then(|m| m.get(segs[i].ipa)).copied() {
            r_in = js_max(0.01, (r_in - 0.01) * k) + 0.01;
            r_out = js_max(0.01, (r_out - 0.01) * k) + 0.01;
        }
        if let Some(g) = segs[i].glide.filter(|_| i > 0 && segs[i - 1].vowel.is_some()) {
            r_in = js_max(0.01, g);
        }
        if i + 1 < segs.len() && segs[i + 1].vowel.is_some() && segs[i + 1].glide.is_some() {
            r_out = js_max(0.01, times[i + 1].t1 - times[i + 1].t0);
        }
        // English falling diphthong offglide: ramp through 65% of span, hold last 35% (experiments 136, 144).
        // /ɔɪ/ uses 45% on 45/55 (~20% [o] onset, ~30% [i] tail); /aɪ/ uses 50% on 50/50 so /a/
        // opens after /w/ rounding or stop aspiration instead of collapsing into /ɛ/.
        // /eɪ/ before dark /ɫ/ ("pale") uses 45% on the 55/45 split so the mid nucleus stays clear.
        if spoken && segs[i].glide_from && base_of(segs[i].ipa) != segs[i].ipa {
            let span = times[i].t1 - times[i].t0;
            let pale_l = i > 0
                && segs[i - 1].ipa == "e\u{0320}"
                && segs[i].ipa == "i\u{0320}"
                && segs.get(i + 1).is_some_and(|nx| nx.ipa == "ɫ");
            let k = if i > 0 && segs[i - 1].ipa == "ɔ\u{0320}" && segs[i].ipa == "ɪ\u{0320}" {
                0.45
            } else if i > 0 && segs[i - 1].ipa == "a\u{0320}" && segs[i].ipa == "i\u{0320}" {
                0.50
            } else if pale_l {
                0.45
            } else {
                0.65
            };
            r_in = js_max(0.01, k * span);
        }
        if spoken && i + 1 < segs.len() && segs[i + 1].glide_from && base_of(segs[i + 1].ipa) != segs[i + 1].ipa {
            let span = times[i + 1].t1 - times[i + 1].t0;
            let pale_l = segs[i].ipa == "e\u{0320}"
                && segs[i + 1].ipa == "i\u{0320}"
                && segs.get(i + 2).is_some_and(|nx| nx.ipa == "ɫ");
            let k = if segs[i].ipa == "ɔ\u{0320}" && segs[i + 1].ipa == "ɪ\u{0320}" {
                0.45
            } else if segs[i].ipa == "a\u{0320}" && segs[i + 1].ipa == "i\u{0320}" {
                0.50
            } else if pale_l {
                0.45
            } else {
                0.65
            };
            r_out = js_max(0.01, k * span);
        }
        let h_vowel = spoken && !segs[i].glide_from && i > 0 && matches!(base_of(segs[i - 1].ipa), "h" | "ɦ");
        let (hold0, hold_in) = if h_vowel {
            (times[i - 1].t0, 0.025)
        } else {
            (times[i].t0, r_in)
        };
        let mut vowel_targets = artic_targets(segs[i].vowel.as_ref().unwrap());
        // An intervocalic or post-nasal/post-liquid /s z/ keeps its tongue groove into GOAT or stressed GOOSE.
        // The acoustic release lags the planned segment boundary by about 25 ms. Reaching the
        // fully rounded outlet sooner pulls the noise peak down more than a kilohertz in both bodies
        // (and on /n z # oʊ/ like "runs over", premature rounding drops /z/ to ~2.9 kHz like /ʃ/).
        let goat = segs[i].ipa == "o\u{0320}"
            && segs.get(i + 1).is_some_and(|next| next.glide_from && next.ipa == "u\u{031F}");
        let goose = segs[i].ipa == "u\u{031F}" && segs[i].stress == Some(1) && !segs[i].glide_from;
        let prev_is_s = i >= 2 && segs[i - 1].ipa == "s";
        let prev_is_z = i >= 2 && segs[i - 1].ipa == "z";
        let sibilant_left_ok = i >= 2
            && ((prev_is_s
                && (matches!(base_of(segs[i - 2].ipa), "i" | "ɪ" | "e" | "ɛ" | "æ" | "a" | "ɑ" | "ʌ" | "ə" | "ɐ")
                    || matches!(base_of(segs[i - 2].ipa), "m" | "n" | "ŋ")))
                || (prev_is_z
                    && (segs[i - 2].vowel.is_some()
                        || matches!(base_of(segs[i - 2].ipa), "m" | "n" | "ŋ" | "l" | "ɫ" | "ɹ"))));
        let rounded_after_sibilant = spoken && o.english_speech && !o.ipa_input && o.open_end != Some(true)
            && (goat || goose) && sibilant_left_ok
            && o.overlap.is_none() && o.phone_overlap.as_ref().is_none_or(|m| !m.contains_key(segs[i].ipa))
            && segs[i].glide.is_none() && !segs[i - 1].short_ramp.unwrap_or(false);
        if rounded_after_sibilant {
            let mut lips = Targets::default();
            for key in [ArticKey::LipAp, ArticKey::LipWidth, ArticKey::LipProt] {
                if let Some(value) = vowel_targets.get(key) {
                    lips.set(key, value);
                    vowel_targets.set(key, f64::NAN);
                }
            }
            let onset = hold0 + js_min(0.025, (times[i].t1 - hold0) * 0.5);
            let label = match (goose, prev_is_z) {
                (true, false) => "GOOSE lips after s",
                (false, false) => "GOAT lips after s",
                (true, true) => "GOOSE lips after z",
                (false, true) => "GOAT lips after z",
            };
            gestures.push(Gesture::new(onset, times[i].t1, js_min(hold_in, 0.045), r_out, 1.0, lips).label(label));
        }
        gestures.push(Gesture::new(hold0, times[i].t1, hold_in, r_out, 1.0, vowel_targets).label(segs[i].ipa));
        // Vowel-inherent spectral change (VISC) for long connected English monophthongs:
        // prevents >85 ms vowels from freezing on a flat synthetic boxcar while keeping the
        // calibrated nucleus target intact across the core. Typed IPA, singing, live notes,
        // citation words, diphthongs, and s/z-rounded GOOSE/GOAT stay untouched.
        if connected_en
            && !o.ipa_input
            && o.open_end != Some(true)
            && !segs[i].glide_from
            && !(i + 1 < segs.len() && segs[i + 1].glide_from)
            && !rounded_after_sibilant
            && let Some(sch) = lax_schwa.as_ref()
        {
            let vdur = times[i].t1 - times[i].t0;
            if vdur > VISC_MIN_DUR {
                let b = base_of(segs[i].ipa);
                if matches!(b, "i" | "u") {
                    let mut tg = Targets::default();
                    for k in [ArticKey::TbX, ArticKey::TbY, ArticKey::Jaw] {
                        if let (Some(x), Some(c)) = (vowel_targets.get(k), sch.get(k)) {
                            tg.set(k, x + VISC_BLEND * (c - x));
                        }
                    }
                    let t_end = times[i].t0 + 0.30 * vdur;
                    gestures.push(Gesture::new(times[i].t0, t_end, 0.025, 0.045, 1.3, tg).label("visc-on"));
                } else if matches!(b, "ɪ" | "ɛ" | "æ" | "ʌ" | "ɑ" | "ɔ" | "ʊ") {
                    let next_v = (n + 1 < v_idx.len()).then(|| segs[v_idx[n + 1]].vowel).flatten();
                    let mut tg = Targets::default();
                    for k in [ArticKey::TbX, ArticKey::TbY, ArticKey::Jaw] {
                        if let (Some(x), Some(c)) = (vowel_targets.get(k), sch.get(k)) {
                            let mut dst = x + VISC_BLEND * (c - x);
                            if let Some(nv) = next_v.as_ref().and_then(|v| v.get(k)) {
                                dst += VISC_NEXT_SHARE * VISC_BLEND * (nv - x);
                            }
                            tg.set(k, dst);
                        }
                    }
                    // Gesture::t0 ends the rise. A fixed 45 ms lead began
                    // almost at vowel onset on a 90 ms nucleus and froze
                    // its tail. Centre the rise at 56% and use the late
                    // measurement point of Fox & Jacewicz (2009) as its end.
                    let late = times[i].t0 + 0.80 * vdur;
                    let rise = 2.0 * (0.80 - 0.56) * vdur;
                    gestures.push(Gesture::new(late, times[i].t1, rise, 0.030, 1.3, tg).label("visc-off"));
                }
            }
        }
        // Anticipatory and carryover velar nasal coarticulation on connected English vowels
        // adjacent to /m, n, ŋ/: smoothly pre-opens / releases the velopharyngeal port without
        // altering the nasal consonant's own 0.45 aperture or rhotic /ɝ ɚ/. Typed IPA, singing,
        // live notes, citation words, and explicitly nasalized vowels stay untouched.
        if connected_en
            && !o.ipa_input
            && o.open_end != Some(true)
            && segs[i].nasalized != Some(true)
            && !matches!(base_of(segs[i].ipa), "ɝ" | "ɚ")
        {
            let t0_v = times[i].t0;
            let t1_v = times[i].t1;
            let dur_v = js_max(0.02, t1_v - t0_v);
            let next_nasal = i + 1 < segs.len() && matches!(base_of(segs[i + 1].ipa), "m" | "n" | "ŋ");
            let prev_nasal = i > 0 && matches!(base_of(segs[i - 1].ipa), "m" | "n" | "ŋ");
            let vc = o.velum_coart.filter(|_| spoken).unwrap_or(1.0);
            if vc > 0.0 {
                if next_nasal {
                    let a0 = t0_v + 0.45 * dur_v;
                    let a1 = js_max(a0, t1_v - 0.012);
                    let amp = if vc == 1.0 { 0.12 } else { clamp(0.12 * vc, 0.0, 0.32) };
                    gestures.push(Gesture::new(a0, a1, 0.45 * dur_v, 0.010, 1.6, one(ArticKey::Velum, amp)).label("velum-ant"));
                }
                if prev_nasal {
                    let c0 = t0_v + 0.012;
                    let c1 = js_max(c0, t0_v + 0.45 * dur_v);
                    let amp = if vc == 1.0 { 0.09 } else { clamp(0.09 * vc, 0.0, 0.28) };
                    gestures.push(Gesture::new(c0, c1, 0.010, 0.45 * dur_v, 1.6, one(ArticKey::Velum, amp)).label("velum-car"));
                }
            }
        }
        // after /w/: short lip rounding into the nucleus (experiment 211; softened from
        // experiment 142's strength 12 / 50 ms so the on-glide doesn't overpower the vowel).
        if spoken && i > 0 && base_of(segs[i - 1].ipa) == "w" && !segs[i].glide_from {
            let dur = times[i].t1 - times[i].t0;
            let hold = js_min(0.025, 0.25 * dur);
            gestures.push(
                Gesture::new(
                    times[i].t0,
                    times[i].t0 + hold,
                    0.015,
                    0.020,
                    4.0,
                    Targets::default()
                        .with(ArticKey::LipProt, 1.4)
                        .with(ArticKey::LipWidth, 0.05)
                        .with(ArticKey::LipAp, 0.35),
                )
                .label("w-round"),
            );
        }
    }
    // utterance-initial/final consonants: lend them the nearest vowel's body posture
    // ---- consonant gestures
    let fast = o.artic_speed.filter(|_| spoken).unwrap_or(1.0);
    for (i, s) in segs.iter().enumerate() {
        let Span { t0, t1 } = times[i];
        let dur = t1 - t0;
        if let Some(planned) = planned.as_deref_mut() {
            planned.push(PlannedSegment {
                ipa: s.ipa.to_string(),
                t0,
                t1,
                stress: if s.vowel.is_some() { Some(s.stress.unwrap_or(0)) } else { None },
                kind: if s.vowel.is_some() { "vowel".to_string() } else { s.def.map_or("?", |d| d.manner.as_str()).to_string() },
            });
        }
        if s.vowel.is_some() && !s.glide_from {
            // what a vowel's marks hold for the whole vowel, through a diphthong's glide
            let end = times[(i + 1..segs.len()).take_while(|&j| segs[j].glide_from).last().unwrap_or(i)].t1;
            if s.nasalized == Some(true) {
                // nasalized: the velum is down
                gestures.push(Gesture::new(t0, end, NASAL_VOWEL_RAMP, NASAL_VOWEL_RAMP, 4.0, one(ArticKey::Velum, NASAL_VOWEL_PORT)).label("velum"));
            }
            if s.breathy == Some(true) {
                // breathy: the folds part-open, as for /ɦ/
                gestures.push(Gesture::new(t0, end, 0.03, 0.03, 5.0, one(ControlKey::ABDUCTION, BREATHY_ABDUCTION)).label("breathy"));
            }
        }
        let Some(def) = s.def.as_ref() else { continue };
        let seg_first_gesture = gestures.len();
        let next_vowel = i < segs.len() - 1 && segs[i + 1].vowel.is_some();
        let prev_seg = if i > 0 { Some(&segs[i - 1]) } else { None };
        let closes_sides = segs.get(i + 1).and_then(|n| n.def.as_ref()).and_then(|d| sides_close_lead(d, spoken));
        let reading_english = spoken && o.english_speech && !o.ipa_input;
        let expand_g = o.v6_event_plan && reading_english && def.manner == Manner::Stop
            && def.place == "velar" && def.voicing == Voicing::Voiced;
        let mut add_oral = |tg: &ArticPatch, a: f64, b: f64, speed: f64, label: &str| {
            if expand_g {
                // Use the actual hold (including pre-placed stops), after vowel conditioning.
                let mut seal = *tg;
                if let Some(y) = seal.get(ArticKey::TbY) {
                    seal.set(ArticKey::TbY, (y + 0.08).min(8.85));
                }
                oral_gestures_into(def, &seal, a, b, speed, label, gestures);
                gestures.push(Gesture::new(a, b, 0.018, 0.025, 2.0, one(ArticKey::Larynx, -0.10)).label("g-expand"));
            } else {
                oral_gestures_into(def, tg, a, b, speed, label, gestures);
            }
        };
        // Where a stop's oral hold ends: through a same-organ stop (Exp 208), through a
        // homorganic nasal across a word (nasal plosion), early onto a tip affricate
        // (Exp 206), early onto a homorganic fricative groove (Exp 207), else t1.
        let stop_end = |closure_at: f64| stop_hold_end(&segs, &times, i, def, t1, spoken, o.english_speech, reading_english, closure_at);
        match def.manner {
            Manner::Stop if pre_placed_behind_closure(&segs, i) => {
                let c = t0 + js_min(PLACED_CLOSURE_DELAY, js_max(0.0, dur - 0.03));
                add_oral(&def.targets, c, stop_end(c), 1.55 * fast, def.ipa)
            }
            // The 25 ms delay is for a BACK stop that was already in place. A FRONT
            // stop delayed that long lets the back one burst into an open tract
            // ("dark blue" → "dark glue"). Aim the lips or the tip at the span
            // start: their movement lead closes them while the back stop is still shut.
            Manner::Stop if closes_ahead_of_held_closure(&segs, i) => {
                add_oral(&def.targets, t0, stop_end(t0), 1.55 * fast, def.ipa)
            }
            Manner::Stop => {
                let bilab_after_labiodental = reading_english
                    && def.place == "bilabial"
                    && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(|d| d.place == "labiodental");
                let c = if bilab_after_labiodental {
                    t0 - 0.014
                } else {
                    t0 + js_min(stop_closure_delay(def.place, prev_seg, spoken && o.english_speech), js_max(0.0, dur - 0.03))
                };
                let mut tg = def.targets;
                // Connected English velar stops adjacent to front vowels (/i ɪ e ɛ æ/) raise
                // tongue body to 8.65 cm for a clean palatalized seal against airway slew,
                // while back/central contexts use 8.48 cm so stops seal without palatal clicks.
                if reading_english && def.place == "velar" {
                    let is_front = |seg: Option<&Seg<'_>>| {
                        seg.is_some_and(|s| s.vowel.is_some() && matches!(base_of(s.ipa), "i" | "ɪ" | "e" | "ɛ" | "æ"))
                    };
                    let tby = if is_front(prev_seg) || is_front(segs.get(i + 1)) { 8.65 } else { 8.48 };
                    tg.set(ArticKey::TbY, tby);
                }
                let end = stop_end(c);
                let mut velar_front_x = None;
                if reading_english && def.place == "velar"
                    && let Some(nv) = segs.get(i + 1)
                    && let Some(vt) = nv.vowel.as_ref()
                    && matches!(base_of(nv.ipa), "i" | "ɪ" | "e" | "ɛ" | "æ")
                {
                    let fx = if base_of(nv.ipa) == "ɪ" {
                        js_min(2.90, js_max(2.65, vt.get(ArticKey::TbX).unwrap_or(2.85) - 0.45))
                    } else {
                        js_min(3.55, js_max(3.25, vt.get(ArticKey::TbX).unwrap_or(3.25)))
                    };
                    tg.set(ArticKey::TbX, fx);
                    velar_front_x = Some(fx);
                }
                add_oral(&tg, c, end, 1.55 * fast, def.ipa);
                if let Some(fx) = velar_front_x {
                    gestures.push(
                        Gesture::new(
                            js_max(t0 - 0.024, c - 0.022),
                            js_max(c + 0.010, end - 0.015),
                            0.018,
                            0.015,
                            12.0,
                            one(ArticKey::TbX, fx),
                        )
                        .speed(1.55 * fast)
                        .label("velar-front"),
                    );
                }
                clear_labiodental_on_bilabial(reading_english, def, prev_seg, t0, fast, gestures);
                delay_tip_closure_after_short_coronal_vowel(reading_english, &segs, &times, i, def, &mut gestures[seg_first_gesture..]);
            }
            Manner::Nasal => {
                let bilab_after_labiodental = reading_english
                    && def.place == "bilabial"
                    && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(|d| d.place == "labiodental");
                let c = if bilab_after_labiodental {
                    t0 - 0.014
                } else {
                    t0 + js_min(nasal_closure_delay(def.place, o.english_speech), js_max(0.0, dur - 0.03))
                };
                add_oral(&def.targets, c, t1, 1.55 * fast, def.ipa);
                clear_labiodental_on_bilabial(reading_english, def, prev_seg, t0, fast, gestures);
                delay_tip_closure_after_short_coronal_vowel(reading_english, &segs, &times, i, def, &mut gestures[seg_first_gesture..]);
            }
            Manner::Tap => {
                let prev_open = reading_english
                    && def.ipa == "ɾ"
                    && prev_seg.and_then(|p| p.vowel.as_ref()).is_some_and(|v| {
                        v.get(ArticKey::Jaw).unwrap_or(0.6) > 1.35 || v.get(ArticKey::TbX).unwrap_or(3.0) < 2.55
                    });
                // After a rhotic (/ɹ ɚ ɝ/), the curled tip is pulled back and misses a light
                // alveolar tap unless it briefly uncurls (TtCurl = 0.0) and aims at full contact.
                let prev_rhotic = reading_english
                    && def.ipa == "ɾ"
                    && prev_seg.is_some_and(|p| p.ipa == "ɹ" || matches!(base_of(p.ipa), "ɚ" | "ɝ"));
                if prev_open || prev_rhotic {
                    // Spoken English alveolar tap aims at true contact (unlike /l/'s 9.43) so
                    // the blade seals briefly against the airway slew limiter. Back/open vowels
                    // (/ɑ ʌ ɔ/) raise only the jaw (leaving tongue body unshifted so vowel
                    // formants stay intact); front/close vowels keep the calibrated lighter tap.
                    let mut dom = Targets::default();
                    for &k in &[ArticKey::TtX, ArticKey::TtY] {
                        if let Some(x) = def.targets.get(k) {
                            dom.set(k, x);
                        }
                    }
                    if prev_rhotic {
                        dom.set(ArticKey::TtCurl, 0.0);
                    }
                    let min_hold = if prev_rhotic { 0.012 } else { 0.010 };
                    if !dom.is_empty() {
                        gestures.push(
                            Gesture::new(t0 - 0.015, js_max(t0 + min_hold, t1 + 0.008), 0.010, 0.010, 40.0, dom)
                                .speed(6.0 * fast)
                                .label(def.ipa),
                        );
                    }
                    if prev_open {
                        gestures.push(
                            Gesture::new(
                                t0 - 0.014,
                                js_max(t0 + 0.010, t1 + 0.008),
                                0.012,
                                0.012,
                                12.0,
                                one(ArticKey::Jaw, 0.65),
                            )
                            .speed(4.0 * fast)
                            .label("tap-jaw"),
                        );
                    }
                } else {
                    // Lighter, faster alveolar tap reads less like /d/ (experiment 109).
                    // Connected English reading aims closer to contact (0.08 drop, 6.0 speed) so
                    // 20 ms flaps seal briefly instead of passing through as open vowels.
                    let mut tg = def.targets;
                    let (drop, tspd) = if reading_english { (0.08, 6.0) } else { (TAP_CONTACT_DROP, TAP_SPEED) };
                    if let Some(v) = tg.get(ArticKey::TtY) {
                        tg.set(ArticKey::TtY, v - drop);
                    }
                    add_oral(&tg, t0, t1, tspd * fast, def.ipa)
                }
            }
            Manner::Trill => {
                let n = js_max(2.0, js_round(dur * TRILL_HZ));
                let mut k = 0.0;
                while k < n {
                    let a = t0 + (k / n) * dur;
                    let b = a + TRILL_STRIKE * dur / n;
                    gestures.push(Gesture::new(a, b, TRILL_RAMP, TRILL_RAMP, 40.0, artic_targets(&def.targets)).speed(TRILL_SPEED * fast).release_hold(TRILL_RAMP).label(def.ipa));
                    if k + 1.0 < n {
                        gestures.push(Gesture::new(b + 2.0 * TRILL_RAMP, a + dur / n - TRILL_RAMP, TRILL_RAMP, TRILL_RAMP, 40.0, artic_targets(&trill_open(&def.targets))).speed(TRILL_SPEED * fast).label(def.ipa));
                    }
                    k += 1.0;
                }
            }
            Manner::Affricate => {
                let split = t0 + dur * AFFRICATE_CLOSURE;
                let spoken_vl = spoken && o.english_speech && def.voicing == Voicing::Voiceless;
                // Diphthong offglide across a word boundary into /tʃ/ (*shy chairs*,
                // *pay cheap*): a ~50 ms seal, delayed only 15 ms, is heard as its own
                // coda stop. Keep a short seal (~28 ms) and open it straight into the
                // groove. Same-word /ɪ tʃ/ (*pitcher*) is not an offglide.
                let offglide_tsh = spoken_vl
                    && def.ipa == "tʃ"
                    && prev_seg.is_some_and(|p| p.glide_from && p.word_end && p.vowel.is_some());
                let mut c = if spoken_vl {
                    t0 + js_min(affricate_closure_delay(prev_seg), js_max(0.0, split - t0 - 0.025))
                } else {
                    t0
                };
                if offglide_tsh {
                    c = js_max(t0 + 0.012, split - 0.028);
                }
                add_oral(&def.targets, c, split, 2.0 * fast, def.ipa);
                if offglide_tsh {
                    // Blade at the postalveolar place for the last 25 ms of the offglide,
                    // so the short seal is the continuation of that tongue, not a new stop.
                    gestures.push(
                        Gesture::new(
                            t0 - 0.025,
                            c,
                            0.018,
                            0.012,
                            18.0,
                            Targets::default().with(ArticKey::TtX, 5.75).with(ArticKey::TtY, 9.55),
                        )
                        .label("diph-affricate-hold"),
                    );
                }
                if let Some(mut rel) = def.release.and_then(|r| phoneme(r, body)) {
                    if spoken && o.english_speech && def.voicing == Voicing::Voiced {
                        rel.targets.set(ArticKey::LipProt, 0.45);
                        if !o.ipa_input && def.ipa == "dʒ" {
                            rel.targets.set(ArticKey::LipWidth, POSTALVEOLAR_FRICTION_WIDTH);
                        }
                    }
                    let rel_end = if spoken_vl && next_vowel { js_max(split + 0.015, t1 - 0.016) } else { t1 };
                    // Groove is the release target through the short seal.
                    let fric_at = if offglide_tsh { c } else { split - 0.015 };
                    oral_gestures_into(&rel, &rel.targets, js_max(t0, fric_at), rel_end, 1.4 * fast, def.ipa, gestures);
                }
            }
            // Lateral before a tip closure releases its side opening early (experiment 111).
            Manner::Fricative | Manner::Lateral if sides_open(def) && closes_sides.is_some_and(|lead| lead > 0.0) => {
                let mut tg = def.targets;
                let open = tg.get(ArticKey::Lateral).unwrap_or(1.0);
                tg.values[ArticKey::Lateral.index()] = None;
                add_oral(&tg, t0, t1, 1.3 * fast, def.ipa);
                gestures.push(Gesture::new(t0 - 0.008, js_max(t0 + 0.01, t1 - closes_sides.unwrap_or(0.0)), 0.03, 0.018, 40.0, one(ArticKey::Lateral, open)).speed(1.3 * fast).label(def.ipa));
                // Dark /ɫ/ holds TbX/TbY at strength 40. Let that posture go with the side
                // channel, or /ɹ/ inherits a velarised lateral (experiment 213).
                if spoken && segs.get(i + 1).is_some_and(|n| matches!(n.ipa, "ɹ" | "ɻ")) {
                    split_keys_ending_early(gestures, seg_first_gesture, t1 - RHOTIC_SIDES_LEAD, &[ArticKey::TbX, ArticKey::TbY]);
                }
            }
            Manner::Fricative | Manner::Approximant | Manner::Lateral => {
                let mut a = t0;
                let mut b = t1;
                let after_word_final_rhotic = reading_english
                    && connected_en
                    && !o.ipa_input
                    && o.open_end != Some(true)
                    && def.ipa == "ɹ"
                    && prev_seg.is_some_and(|p| p.word_end && (p.ipa == "ɹ" || matches!(base_of(p.ipa), "ɝ" | "ɚ")));
                let before_word_initial_r = reading_english
                    && connected_en
                    && !o.ipa_input
                    && o.open_end != Some(true)
                    && def.ipa == "ɹ"
                    && s.word_end
                    && segs.get(i + 1).is_some_and(|n| n.ipa == "ɹ");
                if spoken && o.english_speech && def.ipa == "ɹ" {
                    let early_r = if after_word_final_rhotic {
                        0.0
                    } else if reading_english && prev_seg.is_some_and(|p| p.vowel.is_some()) {
                        let pd = times[i - 1].t1 - times[i - 1].t0;
                        if pd < 0.070 { js_max(0.0, js_min(0.018, pd - 0.045)) } else { 0.018 }
                    } else {
                        0.018
                    };
                    a = t0 - early_r;
                    if before_word_initial_r {
                        b = js_max(t0 + 0.015, t1 - 0.012);
                    } else if next_vowel {
                        // After a rhotic nucleus ("every", "memory") or a cross-word rhotic boundary
                        // ("clear river", "river runs"), release earlier so F2 rises into the vowel.
                        let after_er = prev_seg.is_some_and(|p| p.ipa.starts_with('ɝ') || p.ipa.starts_with('ɚ'));
                        let early = if after_er { 0.032 } else if after_word_final_rhotic { 0.025 } else { 0.020 };
                        b = js_max(t0 + 0.015, t1 - early);
                    }
                }
                if spoken && def.ipa == "w" && prev_seg.is_some_and(|p| p.ipa == "s" && !p.word_end) {
                    a += o.w_after_s_late.unwrap_or(0.025);
                }
                // The groove is the stop's release target: be there as the closure lets go.
                // After /n t s/ ("paints"), a full 30 ms lead turns the nasal+/t/ into an
                // affricate-like /ntʃ/ (*pinches*); keep a shorter handoff so /t/ still bursts.
                if spoken && def.manner == Manner::Fricative && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(|p| homorganic_stop_fricative(p, def)) {
                    let after_nasal_stop = o.english_speech
                        && i >= 2
                        && !segs[i - 2].word_end
                        && !segs[i - 1].word_end
                        && segs[i - 2].def.as_ref().is_some_and(|d| d.manner == Manner::Nasal);
                    let lead = if after_nasal_stop { 0.012 } else { HOMORGANIC_FRIC_LEAD };
                    a = js_max(times[i - 1].t0 + 0.02, t0 - lead);
                }
                // /s ʃ θ/ → /f/: the glottis stays abducted while /s/ lets go before the
                // labiodental slit is in place, and the open tract is an /h/ ("fine" → "hand").
                // Land the slit 25 ms early so the jet changes place without an open gap.
                let mut fric_speed = 1.3;
                if reading_english && matches!(def.ipa, "f" | "v")
                    && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(|d| d.place == "bilabial")
                {
                    // Labiodental >= 0.5 unlocks bilabial lip closure (ap_eff = INFINITY). After /m p b/,
                    // start after t0 so the 8 ms early lead does not blow the preceding lips open.
                    a = t0 + 0.012;
                    fric_speed = 1.6;
                } else if spoken && def.ipa == "f" && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(voiceless_fric_before_f) {
                    a = js_max(times[i - 1].t0 + 0.02, t0 - CROSS_FRIC_F_LEAD);
                } else if spoken && def.ipa == "f"
                    && prev_seg.is_some_and(|p| p.vowel.is_some() || p.def.as_ref().is_some_and(|d| matches!(d.manner, Manner::Approximant | Manner::Nasal)))
                {
                    // Labiodental tuck (10 Hz) after a vowel/sonorant otherwise reaches
                    // frication ~25 ms into /f/, after the vowel has already devoiced. Start
                    // 17 ms early (25 ms total with oral_gestures_into's 8 ms lead) and tuck
                    // slightly brisker so the preceding sonorant gets a labial transition,
                    // onset click stays low, and frication lands at t0.
                    a = js_max(times[i - 1].t0 + 0.02, t0 - 0.017);
                    fric_speed = 1.5;
                } else if spoken && def.ipa == "f" {
                    // Spoken /f/ labial tuck anticipation (Bell-Berti & Harris 1979, exp 227).
                    a = js_min(a, t0 - LABIODENTAL_ANTICIPATION);
                } else if spoken && o.english_speech && def.ipa == "v"
                    && prev_seg.is_some_and(|p| p.vowel.is_some() || p.def.as_ref().is_some_and(|d| matches!(d.manner, Manner::Approximant | Manner::Nasal)))
                {
                    // Same 10 Hz tuck as /f/: from a vowel it is still at the voice-bar
                    // aperture halfway through /v/ ("every"). Land it 20 ms early, except after
                    // a short same-word stressed vowel (<95 ms, e.g. "river") where 20 ms eats the nucleus.
                    let lead = if reading_english
                        && prev_seg.is_some_and(|p| p.vowel.is_some() && !p.word_end && p.stress.unwrap_or(0) > 0)
                    {
                        let prev_dur = times[i - 1].t1 - times[i - 1].t0;
                        if prev_dur < 0.095 {
                            (prev_dur - 0.072).clamp(0.006, 0.020)
                        } else {
                            0.020
                        }
                    } else {
                        0.020
                    };
                    a = js_max(times[i - 1].t0 + 0.02, t0 - lead);
                    fric_speed = 1.45;
                } else if reading_english
                    && connected_en
                    && !o.ipa_input
                    && o.body.body().open_phase >= 0.02
                    && def.ipa == "s"
                    && prev_seg.is_some_and(|p| p.vowel.is_some() || p.def.as_ref().is_some_and(|d| matches!(d.manner, Manner::Approximant | Manner::Lateral | Manner::Nasal)))
                {
                    // Seamless vowel/sonorant -> /s/ aerodynamic handoff: form the alveolar
                    // tongue-tip groove 14 ms early so frication rises out of the same airstream.
                    a = js_max(times[i - 1].t0 + 0.02, t0 - 0.014);
                    fric_speed = 1.45;
                }
                // /j/ after /v/ ("view"): the glide's 24 ms early start plus its 30 ms ramp
                // moves the palate while the lips are still closing. That closure is the
                // /v/ (one HuBERT frame, on the closing gesture). Starting the tuck in the
                // onset silence instead removed it. Cancel the lead so the palate waits
                // until /v/ has closed. A short /j/ keeps the lead; it has no room to be late.
                if spoken && o.english_speech && def.ipa == "j" && prev_seg.is_some_and(|p| p.ipa == "v") && dur > 0.05 {
                    a = t0 + 0.024;
                }
                let from = js_min(a, b - 0.02);
                // Let the lip tuck release as the next tongue groove forms. Both /v/
                // oral gestures own only the lip, so phonation retains its original clock.
                let clear_bilab_lab = reading_english
                    && matches!(def.ipa, "f" | "v")
                    && segs.get(i + 1).and_then(|n| n.def.as_ref()).is_some_and(|d| d.place == "bilabial");
                if spoken && o.english_speech && !o.ipa_input && def.ipa == "v" && !s.word_end
                    && segs.get(i + 1).is_some_and(|n| n.ipa == "z" && n.word_end)
                {
                    b = js_max(t0 + 0.010, b - LIP_RELEASE_LEAD);
                } else if clear_bilab_lab {
                    // Hold labiodental contact right up to the bilabial boundary so the early
                    // lip seal is already shut before the lower-lip tuck releases.
                    b = js_max(t0 + 0.010, b - 0.002);
                }
                add_oral(&def.targets, from, b, fric_speed * fast, def.ipa);
                // After a rounded vowel ("view stunned", "two stops"), unround and open the lips
                // cleanly onto /s/ so /u/ rounding doesn't drop /s/ into postalveolar /ʃ/.
                if reading_english
                    && connected_en
                    && !o.ipa_input
                    && o.body.body().open_phase >= 0.02
                    && def.ipa == "s"
                    && prev_seg.is_some_and(|p| matches!(base_of(p.ipa), "u" | "ʊ" | "oʊ" | "ɔ" | "ɔɪ" | "aʊ"))
                {
                    let mut unround = ArticPatch::default();
                    unround.set(ArticKey::LipProt, 0.02);
                    unround.set(ArticKey::LipWidth, 0.68);
                    unround.set(ArticKey::LipAp, 0.78);
                    add_oral(&unround, js_max(times[i - 1].t0 + 0.020, t0 - 0.022), b, 2.5 * fast, "s-unround");
                }
                if clear_bilab_lab {
                    for g in &mut gestures[seg_first_gesture..] {
                        if g.targets.has(ArticKey::Labiodental) {
                            g.release_hold = Some(0.0);
                            g.ramp_out = js_min(g.ramp_out, 0.010);
                        }
                    }
                }
                if spoken && o.english_speech && !o.ipa_input && def.ipa == "z" && s.word_end
                    && prev_seg.is_some_and(|p| p.ipa == "v" && !p.word_end)
                {
                    // Prepare the tongue groove while the separate lip-and-teeth slit holds /v/.
                    // Keep the jaw and breath on their own clocks.
                    if let Some(groove) = gestures[seg_first_gesture..].iter_mut()
                        .find(|g| g.strength >= 8.0 && g.targets.get(ArticKey::TtY).is_some())
                    {
                        let mut tip = groove.clone();
                        tip.targets = Targets::default();
                        for key in [ArticKey::TtX, ArticKey::TtY] {
                            if let Some(x) = groove.targets.get(key) {
                                tip.targets.set(key, x);
                                groove.targets.remove(key);
                            }
                        }
                        tip.t0 = t0 - HOMORGANIC_FRIC_LEAD;
                        gestures.push(tip);
                    }
                }
                if spoken && o.english_speech && def.ipa == "v" && !clear_bilab_lab {
                    if let Some(lip) = def.targets.get(ArticKey::LipAp) {
                        let mut tg = one(ArticKey::LipAp, lip);
                        // A rounded vowel's strength-1 gesture reaches back across /v/ when a
                        // sonorant precedes it ("a view"): LipProt climbed to ~0.4 through the
                        // slit. Citation /vj/ does not — pinning it unrounded there made HuBERT
                        // drop the /v/ into /j/. LipAp is already held either way.
                        if prev_seg.is_some_and(|p| p.vowel.is_some() || p.def.as_ref().is_some_and(|d| matches!(d.manner, Manner::Approximant | Manner::Nasal)))
                            && segs.get(i + 1).is_some_and(rounding_through_v)
                        {
                            tg.set(ArticKey::LipProt, V_SLIT_PROT);
                            tg.set(ArticKey::LipWidth, V_SLIT_WIDTH);
                        }
                        gestures.push(
                            Gesture::new(from - 0.008, b, 0.025, 0.016, V_SLIT_LIP_STRENGTH, tg)
                                .speed(fric_speed * fast)
                                .label("v-slit"),
                        );
                    }
                }
                if spoken && o.english_speech && def.ipa == "ɹ" {
                    let next_bilabial = segs.get(i + 1).and_then(|n| n.def.as_ref()).is_some_and(|d| {
                        d.place == "bilabial" && matches!(d.manner, Manner::Nasal | Manner::Stop)
                    });
                    // Word-internal /ɹm/ ("farming", "charmed") needs the lips free to close for
                    // /m/ on time; cross-word /ɹ # m/ ("air moving") and /ɹ p|b/ keep the hold.
                    let same_word_m = !s.word_end && segs.get(i + 1).is_some_and(|n| n.ipa == "m");
                    if next_bilabial && !same_word_m {
                        gestures.push(
                            Gesture::new(t0, t1, 0.018, 0.012, R_OPEN_LIP_STRENGTH, one(ArticKey::LipAp, R_OPEN_LIP)).label("ɹ-open"),
                        );
                    }
                    if after_word_final_rhotic {
                        let r_end = t0 + js_min(0.045, 0.65 * dur);
                        let mut reartic = Targets::default();
                        reartic.set(ArticKey::LipAp, 0.34);
                        reartic.set(ArticKey::LipProt, 1.05);
                        reartic.set(ArticKey::LipWidth, 0.16);
                        reartic.set(ArticKey::TtX, 5.20);
                        reartic.set(ArticKey::TtY, 9.52);
                        reartic.set(ArticKey::TtCurl, 1.0);
                        reartic.set(ArticKey::Root, -0.95);
                        gestures.push(
                            Gesture::new(t0, r_end, 0.014, 0.018, 28.0, reartic).label("r-onset-reartic"),
                        );
                        gestures.push(
                            Gesture::new(t0 - 0.004, js_min(t0 + 0.024, t1), 0.016, 0.022, 2.8, one(ControlKey::BREATH, 0.45)).label("r-onset-dip"),
                        );
                    }
                }
            }
            Manner::Glottal | Manner::Vowel => {}
        }
        // After a lateral, a consonant made at the tip brings the tongue's sides up fast (experiment 111).
        if let Some(mut lead) = sides_close_lead(def, spoken).filter(|_| prev_seg.and_then(|p| p.def.as_ref()).is_some_and(sides_open)) {
            // A 45 ms side-channel lead inside a short lateral or a short following
            // consonant seals the phone it is crossing. Keep at least 24 ms so dark
            // /ɫ/ before /ɹ/ still closes on time (experiment 213).
            if spoken && o.english_speech {
                let prev_dur = if i > 0 { times[i - 1].t1 - times[i - 1].t0 } else { dur };
                let room = js_min(dur, prev_dur);
                if room < SHORT_SEG_S {
                    lead = js_min(lead, js_max(0.024, 0.50 * room));
                }
            }
            gestures.push(Gesture::new(t0 - lead, t1, 0.018, 0.02, 40.0, one(ArticKey::Lateral, 0.0)).speed(SIDES_CLOSE_SPEED).label("sides"));
        }
        // /ɹ/ after dark /ɫ/: own the tongue body, or the lateral's strength-40 dorsum
        // is still the posture when the rhotic starts (experiment 213).
        if spoken && matches!(def.ipa, "ɹ" | "ɻ") && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(|p| sides_open(p) && p.dominant.contains(&ArticKey::TbX)) {
            if let (Some(x), Some(y)) = (def.targets.get(ArticKey::TbX), def.targets.get(ArticKey::TbY)) {
                gestures.push(Gesture::new(t0 - 0.012, t1, 0.02, 0.025, 8.0, Targets::default().with(ArticKey::TbX, x).with(ArticKey::TbY, y)).label("rhotic-body"));
            }
        }
        // nasality: the velum lowers in anticipation (into the preceding vowel, as in English). The
        // port opens about 37 ms before the span and seals about 29 ms after it, as its lag isn't
        // compensated. 0.45 cm² is ample for the murmur. Before a voiced stop it seals about 44 ms
        // after: the velum's offset is later than before a voiceless one (Beddor 2007), and the
        // speakers' murmur before /d b g/ falls 10-20 ms later than one sealed at 29 (hill-climb log,
        // experiments 25 and 26).
        if def.nasal == Some(true) {
            let next = segs.get(i + 1).and_then(|n| n.def.as_ref());
            let before_voiced_stop = next.is_some_and(|d| d.manner == Manner::Stop && d.voicing == Voicing::Voiced);
            // Before a voiceless affricate the port has to be shut as the oral closure starts.
            // The old seal (20 ms before the nasal's end, then a 30 ms ramp that stays fully
            // open for its first half) left ~0.33 cm² of velum port through the first 20 ms of
            // /tʃ/, so *green chair* hissed through a sealed tongue and read as *shirt*.
            // Beddor 2007: the velum's offset is earlier before a voiceless obstruent than
            // before a voiced one. 60 ms early, same 30 ms ramp, puts the port near closed
            // at the affricate's start without a step.
            let before_voiceless_affricate = next.is_some_and(|d| d.manner == Manner::Affricate && d.voicing == Voicing::Voiceless);
            let before_fricative = reading_english && !s.word_end && next.is_some_and(|d| d.manner == Manner::Fricative);
            let short_voiced_stop = reading_english && before_voiced_stop && times.get(i + 1).is_some_and(|nx| nx.t1 - nx.t0 < 0.055);
            let seal = if before_voiced_stop && !short_voiced_stop {
                t1 - 0.005
            } else if before_voiceless_affricate {
                t1 - NASAL_VOICELESS_AFFRICATE_SEAL
            } else if before_fricative {
                t1 - 0.038
            } else {
                t1 - 0.02
            };
            gestures.push(Gesture::new(t0 - 0.02, seal, 0.05, 0.03, 4.0, one(ArticKey::Velum, 0.45)).label("velum"));
        }
        // phonation
        let k2 = 1.0; // abduction is body-scaled in the voice
        let mut voiced_again = t1; // when the folds are back, after an aspirated release
        if def.glottal == Some(Glottal::Open) {
            // The folds close 10 ms before the span's end (experiment 32). The 30 ms ramp
            // begins another 10 ms before that target, so /h/ is audible 40 ms early.
            // After a voiced stop those 40 ms are the closure: measured abduction is already
            // ~0.27 cm² (voicing 0) when the stop lets go, and the burst is aspirated /tʰ/
            // ("and hailed" → "and tailed", "and hung" → "and tongue"). Löfqvist & Yoshioka
            // 1984: /h/'s glottal opening is aligned with the fricative, and a voiced stop
            // stays adducted through the closure. Start the ramp at the release. Strength 3
            // (not 5) keeps the blend from saturating in the first ~10 ms, so the burst
            // stays voiced. Holding the ramp another 18 ms past the release turned the
            // remaining /t/ into a deletion but also deleted the stop on "and heat", so
            // the release-aligned ramp is the one that keeps the burst voiced. Singing,
            // live notes and other languages keep the early ramp.
            let mut gt0 = t0 - 0.01;
            let mut ramp_in = 0.03;
            let mut strength = 5.0;
            let after_voiced_stop = spoken
                && o.english_speech
                && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(|p| p.manner == Manner::Stop && p.voicing == Voicing::Voiced);
            if after_voiced_stop && t1 - t0 > 0.045 {
                ramp_in = 0.030;
                gt0 = t0 + ramp_in;
                strength = 3.0;
            }
            gestures.push(Gesture::new(gt0, t1 - 0.01, ramp_in, 0.035, strength, one(ControlKey::ABDUCTION, 0.33 * k2)).label("h"));
        } else if def.glottal == Some(Glottal::Breathy) {
            gestures.push(Gesture::new(t0, t1, 0.03, 0.03, 5.0, one(ControlKey::ABDUCTION, 0.1 * k2)).label("ɦ"));
        } else if def.glottal == Some(Glottal::Stop) {
            // Unstressed function-word hiatus ("the old", "to open"): a shorter, weaker stop.
            // Content-word hiatus ("saw apples") keeps the full glottal attack.
            let soft = spoken && o.english_speech && i > 0 && segs[i - 1].word_end && segs[i - 1].vowel.is_some() && prev_word_reduced(&segs, i);
            let (closure, strength) = if soft { (0.55, 4.0) } else { (1.0, 8.0) };
            gestures.push(Gesture::new(t0, t1, 0.012, 0.015, strength, one(ControlKey::CLOSURE, closure)).label("ʔ"));
        } else if def.voicing == Voicing::Voiceless {
            if def.manner == Manner::Affricate && s.aspirated.is_none() && s.vot.is_none() {
                // apart from the closure on, and together again as the frication ends: in an
                // affricate the frication is the voice onset time, with no [h] after it, and the
                // vowel keeps its planned length. A front end that sets `aspirated` or `vot`
                // (Mandarin's aspirated affricates) gets the stop's gesture below instead.
                let g = if spoken && o.english_speech {
                    // Open the folds early in the closure (0.10·dur, no [dʒ] bleed) and hold
                    // abduction through the fricative release so voicing resumes as the
                    // constriction opens rather than 20–30 ms early into the held groove.
                    let open_at = t0 + 0.10 * dur;
                    let hold = if next_vowel { js_max(open_at, t1 - 0.006) } else { js_max(open_at, t1 - 0.010) };
                    Gesture::new(open_at, hold, 0.035, 0.022, 6.0, one(ControlKey::ABDUCTION, 0.36)).label("aspiration")
                } else {
                    affricate_folds(t0 + 0.15 * dur, t1).label("aspiration")
                };
                voiced_again = g.end();
                gestures.push(g);
                // Word-final /tʃ/ before word-initial /ʃ/ (*each shadow*, *rich shoreline*):
                // both share the exact same postalveolar groove, merging into one flat ~180 ms
                // [ʃ] that reads as /t+ʃ/. A brief glottal airflow dip at the boundary keeps
                // the affricate release and following fricative onset distinct.
                if spoken && o.english_speech && def.ipa == "tʃ" && s.word_end
                    && segs.get(i + 1).is_some_and(|n| n.ipa == "ʃ")
                {
                    gestures.push(Gesture::new(t1 - 0.005, t1 + 0.015, 0.012, 0.015, 8.0, one(ControlKey::CLOSURE, 0.90)).label("tsh-sh-dip"));
                }
            } else if def.manner == Manner::Stop || def.manner == Manner::Affricate {
                // as the front end or speech planner says; the remaining default is aspiration
                // before a vowel except after /s/
                let aspirated = s.aspirated.unwrap_or_else(|| next_vowel && !prev_seg.is_some_and(|p| p.ipa == "s"));
                // 30 ms accounted for by the 45 ms default ramp-out (used for explicit front-end VOT).
                let ramp_vot = 0.03;
                let mut past = match (aspirated, s.vot) {
                    (true, None) => default_vot / rate * 0.4,
                    (true, Some(v)) => js_max(0.0, v - ramp_vot) / rate,
                    (false, _) => 0.012 * 0.4,
                };
                if !aspirated
                    && spoken
                    && o.english_speech
                    && def.manner == Manner::Stop
                    && def.place == "bilabial"
                    && segs.get(i + 1).is_some_and(|n| n.ipa == "ð")
                {
                    // End /p/'s glottal abduction slightly before the boundary into /ð/ so the
                    // dental fricative voices instead of devoicing into a [t] (*Help the* → *helped the*).
                    past = -0.005;
                }
                // Only when a front end explicitly opts in (`short_ramp: Some(true)`), a short VOT
                // (< 30 ms) also tightens the glottal closing ramp so the folds open early during
                // closure (0.36, no [d] bleed) and snap shut on release without an English [tʰ]
                // breathy tail.
                let (open_frac, mut ramp_out) = match (aspirated, s.short_ramp == Some(true), s.vot) {
                    (true, true, Some(v)) if v < ramp_vot => (0.10, js_max(0.010, 0.045 * (v / ramp_vot))),
                    (true, _, _) => (0.25, 0.045),
                    (false, _, _) => (0.25, 0.02),
                };
                // English default aspiration before an unstressed vowel only. Stressed onsets keep
                // experiment 109. An explicit VOT or `short_ramp` (Mandarin, Korean, Finnish) is left
                // alone, and so is singing.
                if aspirated && s.vot.is_none() && s.short_ramp != Some(true) && o.english_speech && spoken && o.open_end != Some(true) {
                    if let Some(vdur) = unstressed_nucleus_dur(&segs, &times, i) {
                        let (p, r) = unstressed_aspiration_tail(vdur, rate, o.vot_fix);
                        past = p;
                        ramp_out = r;
                    }
                }
                let abd = if aspirated {
                    if s.short_ramp == Some(true) { 0.36 } else { ASPIRATED_ABDUCTION }
                } else {
                    UNASPIRATED_ABDUCTION
                };
                let (abd_open, abd_ramp_in) = if reading_english
                    && def.manner == Manner::Stop
                    && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(|d| d.voicing == Voicing::Voiced && d.manner == Manner::Fricative)
                {
                    let ri = 0.020;
                    (js_max(t0 + ri, t0 + open_frac * dur), ri)
                } else {
                    (t0 + open_frac * dur, 0.035)
                };
                let g = Gesture::new(abd_open, t1 + past, abd_ramp_in, ramp_out, 6.0, one(ControlKey::ABDUCTION, abd)).label("aspiration");
                voiced_again = g.end();
                gestures.push(g);
            } else {
                let mut end = t1 + 0.005;
                let mut from = t0 - 0.015;
                let mut ramp_in = 0.03;
                let ramp_out = 0.03;
                let prev_sonorant = prev_seg.is_some_and(|p| {
                    p.vowel.is_some()
                        || p.def.as_ref().is_some_and(|d| {
                            d.voicing == Voicing::Voiced
                                && matches!(d.manner, Manner::Approximant | Manner::Lateral | Manner::Nasal)
                        })
                });
                if spoken && o.english_speech && def.manner == Manner::Fricative && prev_sonorant {
                    if reading_english && connected_en && !o.ipa_input && o.body.body().open_phase >= 0.02 && def.ipa == "s" {
                        from = t0 + 0.004;
                        ramp_in = 0.032;
                    } else {
                        from = t0;
                        ramp_in = 0.025;
                    }
                }
                if spoken && def.manner == Manner::Fricative && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(|p| homorganic_stop_fricative(p, def)) {
                    let after_nasal_stop = o.english_speech
                        && i >= 2
                        && !segs[i - 2].word_end
                        && !segs[i - 1].word_end
                        && segs[i - 2].def.as_ref().is_some_and(|d| d.manner == Manner::Nasal);
                    let lead = if after_nasal_stop { 0.012 } else { HOMORGANIC_FRIC_LEAD };
                    from = js_max(times[i - 1].t0 + 0.01, from - lead);
                }
                if spoken && def.ipa == "s" && !s.word_end {
                    if let Some(n) = segs.get(i + 1) {
                        let key = base_of(n.ipa);
                        if let Some(extra) = o.s_sonorant_hold.as_ref().and_then(|m| m.get(key)).copied() {
                            if matches!(key, "l" | "ɫ" | "w" | "ɹ" | "j" | "m" | "n") {
                                end += extra;
                            }
                        }
                    }
                }
                gestures.push(Gesture::new(from, end, ramp_in, ramp_out, 6.0, one(ControlKey::ABDUCTION, 0.3)).label("voiceless"));
            }
        } else if def.ipa == "ð" && def.manner == Manner::Stop {
            let open = if spoken && o.english_speech { DH_OPENING } else { 0.035 };
            gestures.push(Gesture::new(t0 - 0.015, t1, 0.03, 0.03, 6.0, one(ControlKey::ABDUCTION, open)).label("stop-like ð"));
        } else if def.manner == Manner::Fricative {
            // Past ~42% of the breath span the declination has left /v/ on too little
            // pressure: the onset's 0.06 cm² opening devoices ("every" in "paid every
            // third week" → /f/ or nothing). Only that late phone is retuned.
            let v_late = spoken && o.english_speech && def.ipa == "v" && {
                let breath_a = o.t0 + 0.04;
                let phrase_end = times.last().map(|s| s.t1).unwrap_or(t1);
                let u = (t0 - breath_a) / (phrase_end - breath_a).max(0.20);
                u > V_LATE_SUPPORT_U
            };
            let last_primary = segs.iter().rposition(|s| s.vowel.is_some() && s.stress == Some(1));
            let prev_vowel = prev_seg.is_some_and(|p| p.vowel.is_some());
            let prev_nuclear = i > 0 && last_primary == Some(i - 1);
            let female = body.preset() == Some(BodyName::Female);
            let v_strong = v_late && female && prev_vowel && !prev_nuclear;
            let opening = match def.ipa {
                // Spoken English only. Other languages and singing keep the smaller
                // openings the click test and the voiced-fricative level were tuned on.
                "ð" if spoken && o.english_speech => DH_OPENING,
                "ð" => 0.035,
                "z" => Z_OPENING,
                // Medial /ʒ/ at 0.075 left the female glottis at 0.061 cm²: fully periodic,
                // centroid ~1.8 kHz, and Meta deleted it (*usual*, *vision*, *leisure*).
                // 0.090 raises DC flow while staying under the 0.22 cm² devoicing gate.
                // Word-final /ʒ/ keeps the default 0.06. It is already 1.4× long, and both
                // 0.075 and 0.090 devoiced *beige* toward /s/. The exhale no longer opens
                // inside a final /ʒ/.
                "ʒ" if spoken && o.english_speech && !s.word_end => 0.090,
                "v" if v_strong => VOICED_FRICATIVE_OPENING * V_SUPPORT_ABD_LATE,
                "v" if v_late => VOICED_FRICATIVE_OPENING * V_SUPPORT_ABD,
                _ => VOICED_FRICATIVE_OPENING,
            };
            // Spoken English /z/ waits 60 ms (experiment 181); /v/ waits 18 ms rather than
            // 60 (experiment 192): the long wait held frication off for half the phone.
            // Plain IPA / non-English keeps immediate fold opening (delay 0) unless overridden.
            let mut delay = if spoken {
                match def.ipa {
                    "z" => o.z_open_delay.unwrap_or(if o.english_speech {
                        if reading_english && !next_vowel { 0.015 } else { 0.06 }
                    } else {
                        0.0
                    }),
                    "v" => o.v_open_delay.unwrap_or(if o.english_speech { 0.018 } else { 0.0 }),
                    _ => 0.0,
                }
            } else {
                0.0
            };
            // A 60 ms open-delay on a phone shorter than that leaves only the ramp.
            if spoken && o.english_speech && delay > 0.0 && dur < 0.090 {
                delay = js_min(delay, js_max(0.012, 0.45 * dur));
            }
            let open_at = js_min(t0 - 0.015 + delay, t1 - 0.02);
            gestures.push(Gesture::new(open_at, t1, 0.03, 0.03, 3.0, one(ControlKey::ABDUCTION, opening)).label("voiced frication"));
            if reading_english
                && def.ipa == "z"
                && !next_vowel
                && dur > 0.045
                && segs.get(i + 1).and_then(|n| n.def.as_ref()).is_some_and(|d| {
                    d.voicing == Voicing::Voiceless && matches!(d.manner, Manner::Stop | Manner::Affricate)
                })
            {
                gestures.push(
                    Gesture::new(t0 + 0.48 * dur, t1, 0.02, 0.02, 3.0, one(ControlKey::ABDUCTION, 0.24))
                        .label("z-devoice"),
                );
            }
            if v_late {
                let (breath, w, hold) = if v_strong {
                    (V_SUPPORT_BREATH_LATE, V_SUPPORT_BREATH_LATE_W, V_SUPPORT_LATE_HOLD)
                } else {
                    (V_SUPPORT_BREATH, V_SUPPORT_BREATH_W, 0.048)
                };
                gestures.push(
                    Gesture::new(t0 - 0.018, t0 + hold, 0.016, 0.018, w, one(ControlKey::BREATH, breath)).label("v-support"),
                );
            }
        } else if def.manner == Manner::Affricate {
            let open = t0 + dur * AFFRICATE_CLOSURE;
            let g = if spoken && o.english_speech && !next_vowel {
                // Coda/final English /dʒ/ (*sponge*, *edge*): 0.36 cm² abduction exceeded voiceless
                // /tʃ/ (0.30) and devoiced the release to /tʃ/. Half abduction preserves voicing
                // while retaining postalveolar friction.
                affricate_folds_abduction(open, t1, 0.18)
            } else {
                affricate_folds(open, t1)
            };
            gestures.push(g.label("voiced affricate"));
        } else if def.manner == Manner::Stop {
            // Keep a front tongue from sliding back through a voiced closure (batch 10).
            push_voiced_stop_hold(gestures, &segs, i, t0, t1);
        }
        // a breathy-voiced release (Hindi bʱ): the folds part as the closure lets go and stay
        // apart into the start of the vowel
        if s.breathy == Some(true) && def.voicing == Voicing::Voiced && matches!(def.manner, Manner::Stop | Manner::Affricate) {
            let until = js_min(t1 + BREATHY_RELEASE, times.get(i + 1).map_or(f64::MAX, |n| n.t1));
            gestures.push(Gesture::new(t1 - 0.02, until, 0.03, 0.03, 5.0, one(ControlKey::ABDUCTION, BREATHY_ABDUCTION)).label("breathy"));
        }
        // palatalization: the tongue body goes toward /j/ under the consonant, stays there until the
        // voice returns, and lets go into the vowel, so the release carries the [j]-like transition
        if s.palatalized == Some(true) {
            if let Some(tg) = palatal_body(def, body) {
                gestures.push(Gesture::new(t0, voiced_again, PALATAL_RAMP, PALATAL_RAMP, PALATAL_STRENGTH, artic_targets(&tg)).label("palatalized"));
            }
        }
        // Postalveolar /ʃ ʒ tʃ dʒ/ dome the anterior tongue body behind the blade (Stevens 1998;
        // Toda, Maeda & Honda 2010), preventing back/low vowels (/u ɑ/) from pulling the body back
        // through the frication (experiment 203). Before a spoken English high-front vowel (/i ɪ/,
        // whose TbY 7.4–8.0 already sits above POSTALV_DOME_TBY 7.0), release the dome 20 ms before
        // t1 with a 15 ms ramp_out instead of trailing 40 ms into the vowel, avoiding an [e]-like
        // onset glide in "sheep", "cheap", "ship", and "chin".
        // After a high-front vowel ("pitcher"), delay the dome until frication: a body peak through
        // the closure makes a second (velar) seal that HuBERT/Whisper hear as /k/ (*picture*).
        if def.place == "postalveolar" && def.targets.get(ArticKey::TbX).is_none() && matches!(def.manner, Manner::Fricative | Manner::Affricate) {
            let next_hi_front = spoken && o.english_speech && next_vowel
                && matches!(base_of(segs[i + 1].ipa), "i" | "ɪ");
            let prev_hi_front = spoken
                && o.english_speech
                && i > 0
                && segs[i - 1].vowel.is_some()
                && matches!(base_of(segs[i - 1].ipa), "i" | "ɪ");
            let (d_end, d_ro) = if next_hi_front {
                (js_max(t0 + 0.015, t1 - 0.020), 0.015)
            } else {
                (t1, 0.04)
            };
            let d_start = if prev_hi_front && def.manner == Manner::Affricate {
                t0 + dur * AFFRICATE_CLOSURE
            } else {
                t0
            };
            if d_end > d_start + 0.012 {
                gestures.push(
                    Gesture::new(
                        d_start,
                        d_end,
                        0.04,
                        d_ro,
                        POSTALV_DOME_STRENGTH,
                        Targets::default().with(ArticKey::TbX, POSTALV_DOME_TBX).with(ArticKey::TbY, POSTALV_DOME_TBY),
                    )
                    .label("postalv-dome"),
                );
            }
        }
        // Coarticulation trail capped at TRAIL_SHARE of the following vowel (experiment 122).
        // Speech only, and not for front-end explicit aspiration/VOT.
        if spoken && next_vowel && s.aspirated.is_none() && s.vot.is_none() {
            let own = |g: &Gesture| !matches!(g.label_str(), "palatalized" | "breathy");
            let reach = |g: &Gesture| g.t1 + g.ramp_out + g.release_hold.unwrap_or(0.0) - t1;
            let trail = gestures[seg_first_gesture..].iter().filter(|g| own(g)).map(reach).fold(0.0, f64::max);
            let mut v_end = times[i + 1].t1;
            let mut j = i + 2;
            while j < segs.len() && segs[j].glide_from {
                v_end = times[j].t1;
                j += 1;
            }
            let room = TRAIL_SHARE * (v_end - times[i + 1].t0);
            if trail > room {
                let k = js_max(TRAIL_FLOOR, room / trail);
                // The postalveolar dome's ramp is tuned (40 ms into /ɑ/, 15 ms before /i ɪ/).
                // A shorter English vowel must not pull that ramp down with the consonant trail.
                let scale = |g: &Gesture| own(g) && !(o.english_speech && g.label_str() == "postalv-dome");
                for g in gestures[seg_first_gesture..].iter_mut().filter(|g| scale(g)) {
                    g.t1 = t1 + js_max(0.0, g.t1 - t1) * k + js_min(0.0, g.t1 - t1);
                    g.ramp_out *= k;
                    g.release_hold = g.release_hold.map(|h| h * k);
                }
            }
        }
    }
    let open_end = o.open_end == Some(true);
    let sung = o.sung == Some(true);
    // ---- breath: on through the utterance. A sung phrase's onset is planned (its first vowel
    // lands on the beat), so a singer times the breath to it: the pressure reaches full drive as
    // the first segment starts, and builds into adducted folds or behind the first constriction
    // rather than voicing ahead of the note. Citation speech and live notes keep a 40 ms aim.
    // Citation speech and a connected utterance's first piece both aim the breath
    // at +40 ms. An earlier plateau (tried at +20 ms, so the ramp would finish
    // before a +30 ms onset) turned "Four hours of steady work faced us" into
    // "4 hours of schedule work" for Whisper. The onset stays on the ramp.
    let breath_at = if sung { BREATH_SUNG_AT } else { 0.04 };
    let last = segs.last();
    let sonorant = last.is_some_and(|l| l.vowel.is_some()) || last.and_then(|l| l.def).is_some_and(|d| matches!(d.manner, Manner::Nasal | Manner::Approximant | Manner::Lateral | Manner::Tap | Manner::Trill));
    // how long the phrase's last note sounds at its end: back from the end over the sonorants that
    // close it, then over its vowel, and over a vowel right before that only at the same pitch (a
    // diphthong's two halves; the note before in a melisma or a hiatus has its own pitch and is
    // not this note). No vowel there: the closing sonorants alone (a hummed or syllabic ending).
    let closing = |g: &Seg| g.vowel.is_none() && g.def.is_some_and(|d| matches!(d.manner, Manner::Nasal | Manner::Approximant | Manner::Lateral | Manner::Tap | Manner::Trill));
    let mut from = segs.len();
    while from > 0 && closing(&segs[from - 1]) {
        from -= 1;
    }
    if from > 0 && segs[from - 1].vowel.is_some() {
        let pitch = segs[from - 1].f0;
        from -= 1;
        while from > 0 && segs[from - 1].vowel.is_some() && segs[from - 1].f0 == pitch {
            from -= 1;
        }
    }
    let room = if from < segs.len() { end - times[from].t0 } else { 0.0 };
    // a sung phrase that ends on a vowel or sonorant is let go by the folds, with the breath still
    // on, where the last voiced stretch is long enough to keep its tone until the opening starts
    let let_go = sung && sonorant && !open_end && room >= LET_GO_ROOM;
    let breath_end = if let_go { end + LET_GO_BREATH } else { end };
    let breath_a = o.t0 + breath_at;
    // Experiment 225: spoken English declines subglottal effort across the phrase.
    // Experiment 233: a statement or exclamation holds a fuller onset and spends the drop
    // in the last quarter (TSP phrase-final intensity falls ~6 dB; the linear +0.12 → −0.18
    // line, plus a nuclear stress-breath on that same quarter, managed about half of that).
    // A question, continuation or flat boundary keeps the linear +0.12 → −0.18 support so
    // the rise is not starved. Singing, live notes and other languages keep the flat breath of 1.
    // Experiment 226: an exclamation speaks on a fuller breath (+0.06 / +0.08).
    let phrase_breath = o.english_speech && spoken && !open_end;
    let tone = o.intonation.unwrap_or(Intonation::Statement);
    // A short final piece ("faced us", under 0.8 s) would spend the whole drop on those
    // words. Keep the linear support line there.
    let short_tail = o.english_speech && o.decl_origin.is_some() && !o.medial_phrase && (end - o.t0) < 0.80;
    let steep_fade = matches!(tone, Intonation::Statement | Intonation::Exclamation) && !short_tail;
    let breath_curve = if !steep_fade {
        BreathCurve::Linear
    } else if o.ipa_input {
        BreathCurve::SteepIpa
    } else {
        BreathCurve::SteepReading
    };
    let exclaim_breath = phrase_breath && tone == Intonation::Exclamation;
    let male_body = o.body.body().open_phase < 0.02;
    let stmt_end = match (o.ipa_input, male_body) {
        (true, true) => PHRASE_BREATH_1_IPA,
        (true, false) => FEMALE_PHRASE_BREATH_1_IPA,
        (false, true) => PHRASE_BREATH_1,
        (false, false) => FEMALE_PHRASE_BREATH_1,
    };
    let (breath0, breath1) = if steep_fade {
        (
            if exclaim_breath { PHRASE_BREATH_0 + 0.06 } else { PHRASE_BREATH_0 },
            if exclaim_breath { stmt_end + 0.08 } else { stmt_end },
        )
    } else {
        (PHRASE_BREATH_SUPPORT_0, PHRASE_BREATH_SUPPORT_1)
    };
    let b_span = o.breath_span.filter(|&s| spoken && (s - 1.0).abs() > 1e-6);
    let (breath0, breath1) = if let Some(bs) = b_span {
        (clamp(breath0 * bs, -0.36, 0.45), clamp(breath1 * bs, -0.46, 0.25))
    } else {
        (breath0, breath1)
    };
    let b_dyn = o.breath_dyn.filter(|&d| spoken && d > 1e-4);
    let primary_breath = b_dyn.unwrap_or(PRIMARY_BREATH);
    if phrase_breath {
        push_breath_declination(gestures, breath_a, breath_end, open_end, breath0, breath1, breath_curve);
    } else {
        gestures.push(Gesture::new(breath_a, breath_end, 0.04, if open_end { 0.07 } else { 0.05 }, 1.0, one(ControlKey::BREATH, 1.0)).label("breath"));
    }
    // Experiment 199: stressed spoken vowels carry slightly higher lung pressure (+0.86 cmH₂O on
    // primary stress, half on secondary; Liljencrants ICSLP 2000). Spoken only; singing and live
    // notes stay at flat 1.0. Clamped strictly inside [breath_a, breath_end]. On a declined
    // phrase the stress gesture is aimed at the local plateau, so the blend is still 1 + delta
    // plus that plateau. An exclamation uses a slightly larger primary delta.
    let stress_breath = if exclaim_breath { 0.16 } else { 0.12 };
    // Hierarchical stress breath is spoken English only. Focus and the nuclear accent carry more
    // lung pressure than an ordinary primary; a light word carries less; anything after the focus
    // word, after the nuclear accent, or marked `pitch_role` 4 carries none. The same
    // [`spoken_prominence`] chooses the nucleus for the contour below.
    let prom = if phrase_breath { Some(spoken_prominence(&segs, &v_idx)) } else { None };
    if spoken && !open_end && breath_end - breath_a > 0.05 {
        for &i in &v_idx {
            let s = &segs[i];
            if s.glide_from {
                continue;
            }
            let db = if let Some(p) = prom.as_ref() {
                let base_db = tier_breath(s, i, p, exclaim_breath, primary_breath);
                let tiered = if let Some(bd) = b_dyn
                    && base_db == 0.0
                    && s.stress == Some(0)
                    && s.pitch_role != 1
                    && p.nuclear_i != i
                {
                    -0.75 * bd
                } else {
                    base_db
                };
                if connected_en && !o.ipa_input {
                    syllabic_breath_contrast(s, i, p, tiered, !male_body)
                } else {
                    tiered
                }
            } else if s.stress == Some(1) {
                stress_breath
            } else if s.stress == Some(2) {
                0.5 * stress_breath
            } else {
                0.0
            };
            // Typed IPA keeps the legacy vowel-height breath offset; spoken English reading drops
            // it so close vowels (/i u ɪ ʊ/) and phrase tails are not starved in noise (noise-probe
            // ablation: +5 dB SSN −12.4 pp, +5 dB babble −16.6 pp; replicated on 30 unseen texts).
            let open_db = if phrase_breath && o.ipa_input { vowel_open_breath(s.ipa) } else { 0.0 };
            let lift = db + open_db;
            if lift.abs() < 0.004 {
                continue;
            }
            let v_t0 = times[i].t0;
            let mut v_t1 = times[i].t1;
            let mut j = i + 1;
            while j < segs.len() && segs[j].glide_from {
                v_t1 = times[j].t1;
                j += 1;
            }
            let st0 = js_max(v_t0, breath_a + 0.015);
            let st1 = js_min(v_t1, breath_end - 0.015);
            if st1 >= st0 {
                let sr_in = js_min(0.035, st0 - breath_a);
                let sr_out = js_min(0.035, breath_end - st1);
                let mut target = if phrase_breath {
                    breath_step(0.5 * (st0 + st1), breath_a, breath_end, breath0, breath1, breath_curve) + 2.0 * lift
                } else {
                    1.0 + 2.0 * db
                };
                if b_dyn.is_some() || b_span.is_some() {
                    target = clamp(target, 0.62, 1.48);
                }
                let label = if db == 0.0 { "vowel-openness" } else { "stress-breath" };
                gestures.push(Gesture::new(st0, st1, sr_in, sr_out, 1.0, one(ControlKey::BREATH, target)).label(label));
            }
        }
    }
    // Final obstruent support. /t/ and voiceless affricates are owned by burst-breath
    // (strength 8), so this strength-1 bump does not add on top of that hold: the mixer
    // is a weighted mean. Other codas (/p k s f/) keep the small bump and no extra abduction.
    if phrase_breath && !sonorant {
        if let Some(last_i) = segs.len().checked_sub(1) {
            let burst_phone = segs[last_i].def.is_some_and(|d| d.ipa == "t" || (d.manner == Manner::Affricate && d.voicing == Voicing::Voiceless));
            let burst_owned = connected_en && steep_fade && burst_phone;
            if !burst_owned {
                let t0 = js_max(times[last_i].t0, breath_a);
                let t1 = js_min(times[last_i].t1, breath_end);
                if t1 > t0 + 0.008 {
                    let step = breath_step(0.5 * (t0 + t1), breath_a, breath_end, breath0, breath1, breath_curve);
                    gestures.push(Gesture::new(t0, t1, 0.015, 0.02, 1.0, one(ControlKey::BREATH, step + 2.0 * CODA_BREATH)).label("coda-support"));
                }
            }
        }
    }
    // Experiment 234: the steep fade starved the /t/ burst of
    // "faced us" and "parked". Hold breath through that closure and release, then let the
    // plateau fade the voiced tail. Citation words and non-statements are not on this path.
    if connected_en && (steep_fade || short_tail) {
        push_final_burst_breath(gestures, &segs, &times, breath_a, breath_end, o.final_burst_fix);
    }
    // Experiment 226: spoken English eases a vowel or sonorant ending out with a tiny abduction
    // (0.025 cm² over the last 90 ms) before the exhale, instead of holding a pressed closure
    // until the breath cuts off. Obstruent endings keep their consonant release; singing uses
    // `let_go` and never this. A longer abduction on top of the convex breath fade overshot
    // both the intensity drop and the female HNR drop (experiment 233).
    let flat_taper = o.english_speech && spoken && o.intonation == Some(Intonation::Flat);
    if phrase_breath && sonorant && !open_end && !flat_taper {
        let ab = o.phrase_taper.unwrap_or(SPOKEN_PHRASE_TAPER_CM2);
        if ab > 0.0 {
            let ms = o.phrase_taper_ms.unwrap_or(SPOKEN_PHRASE_TAPER_MS);
            let want = js_min(0.12, js_max(0.05, ms / 1000.0));
            let exhale_at = end + 0.045;
            // Stay inside the closing vowel/sonorant. A short final nucleus keeps a modal onset
            // so the taper cannot swallow the consonant that identifies the last word.
            let earliest = end - js_max(0.0, room - 0.025);
            let t0 = js_max(exhale_at - want, earliest);
            if exhale_at - t0 >= 0.055 {
                let ramp = js_min(0.055, (exhale_at - t0) * 0.65);
                gestures.push(Gesture::new(t0, exhale_at, ramp, 0.025, 2.0, one(ControlKey::ABDUCTION, ab)).label("phrase-taper"));
            }
        }
    }
    // ---- end of the breath group: the folds part as the breath stops, so a final obstruent is
    // released into silence instead of into an added vowel ("cat-uh"). After a spoken vowel or
    // sonorant they part once the pressure has fallen, so the voice fades out instead of ending in
    // an [h]. A sung one ends the way a singer ends a note: the folds part slowly, from before the
    // vowel's end, while the breath is still there, and the tone thins over the last tenth of a
    // second instead of being cut off as the pressure crosses the voicing threshold.
    // A spoken-English Flat juncture is not the end of the breath group. The
    // 0.22 cm² exhale is an [h] on the next onset when the gap is only the 40 ms
    // lead ("river eats" → "river hits", "canoe slid" → "canoes laid"). Singing
    // uses Flat for a held note and is not on this path (`spoken` is false).
    let flat_juncture = o.english_speech && spoken && o.intonation == Some(Intonation::Flat);
    if !open_end && !flat_juncture {
        if let_go {
            let at = end + LET_GO_OPEN_AT;
            gestures.push(Gesture::new(at, end + 0.1, LET_GO_OPENING, 0.06, LET_GO_STRENGTH, one(ControlKey::ABDUCTION, 0.22)).label(EXHALE_LABEL));
        } else {
            let mut at = end + if sonorant { 0.045 } else { 0.015 };
            // Utterance-final voiced affricate /dʒ/ (*sponge*, *edge*): a 30 ms exhale ramp-in at
            // `end + 0.015` begins parting the folds 15 ms inside the /ʒ/ release groove, creating
            // a voiceless [ʃ] exhale tail. Tightening ramp-in to 15 ms starts abduction right at
            // `end` while reaching full exhale at the same `end + 0.015` (no vocalic puff).
            // Clause-medial breaks (*judge |*, *badge |*), continuation or soft juncture, keep
            // the gentler 30 ms ramp.
            let mut exh_ramp_in = if spoken
                && o.english_speech
                && !intonation_is_medial(o.intonation)
                && last.is_some_and(|l| l.ipa == "dʒ")
            {
                0.015
            } else {
                0.03
            };
            // Utterance-final /ʒ/ (*collage*, *mirage*, *garage*): the same 30 ms ramp was
            // opening the glottis 15 ms inside the postalveolar groove. The tail devoiced
            // into [ʃ] or a stop-like offset and Meta/HuBERT heard /dʒ/ or dropped the
            // fricative. Begin the opening at the segment boundary.
            if spoken && o.english_speech && !sonorant && last.is_some_and(|l| l.ipa == "ʒ") {
                exh_ramp_in = 0.018;
                at = end + exh_ramp_in;
            }
            gestures.push(Gesture::new(at, end + 0.1, exh_ramp_in, 0.06, 6.0, one(ControlKey::ABDUCTION, 0.22)).label(EXHALE_LABEL));
        }
    }
    // ---- intonation: pitch targets on vowels
    let f0 = o.f0.unwrap_or(110.0);
    // Spoken F0 gesture ramp (s). Sung notes (`has_f0 && sung`) use `pitch_ramp` and ignore this.
    let spoken_pitch_ramp = if o.english_speech { SPOKEN_PITCH_RAMP } else { 0.06 };
    // Stressed-syllable excursion and nuclear multiplier for spoken English (experiment 220).
    // Keeping both defaults in the planner ensures browser, plugin, and CLI stay aligned.
    // Other languages keep 0.14 / 1.8. Sung notes carry written pitches and do not use this.
    let accent = o.accent.unwrap_or(if o.english_speech { 0.22 } else { 0.14 });
    let nuclear_mult = if o.english_speech { 1.4 } else { 1.8 };
    let total = js_max(0.2, end - o.t0);
    // Experiment 226: spoken English uses the structured contour (boundary tones, exclamation,
    // explicit `*focus*`, onset ×1.05 / medial ×1.00 / nuclear ×1.45, 70 ms ramp). Singing, live
    // notes and other languages keep the legacy pitch path.
    if o.english_speech && spoken {
        let contour = o.contour.unwrap_or(SpokenContour::DEFAULT);
        push_spoken_contour(gestures, &segs, &times, &v_idx, o, contour, f0, accent, total, sung);
    } else {
        // the nuclear accent: the phrase's last primary-stressed vowel, a bigger excursion that falls
        // (statements) into the final low; earlier accents are smaller (a "hat" pattern)
        let mut nuclear: isize = -1;
        for &i in &v_idx {
            if segs[i].stress == Some(1) && !segs[i].glide_from {
                nuclear = i as isize;
            }
        }
        for (n, &i) in v_idx.iter().enumerate() {
            let s = &segs[i];
            let Span { t0, t1 } = times[i];
            // pitch holds through the consonants up to the next vowel (instead of sagging to the base)
            let hold = if n < v_idx.len() - 1 { js_max(t1, times[v_idx[n + 1]].t0 - 0.03) } else { t1 };
            let mut target: f64;
            let has_f0 = truthy(s.f0);
            if has_f0 {
                target = s.f0.unwrap();
            } else {
                let prog = (t0 - o.t0) / total;
                let decl = 1.0 - 0.1 * prog;
                let is_nuclear = i as isize == nuclear;
                let acc = if s.stress == Some(1) {
                    1.0 + (if is_nuclear { accent * nuclear_mult } else { accent })
                } else if s.stress == Some(2) {
                    1.0 + accent * 0.5
                } else {
                    1.0
                };
                target = f0 * decl * acc;
                let last = n == v_idx.len() - 1;
                if last && o.intonation.is_some_and(Intonation::is_question) {
                    target = f0 * 1.35;
                }
                if last && o.intonation.unwrap_or(Intonation::Statement) == Intonation::Statement {
                    if is_nuclear && t1 - t0 > 0.08 {
                        // accent peak early in the vowel, then the fall within it
                        gestures.push(Gesture::new(t0, t0 + 0.35 * (t1 - t0), 0.05, 0.05, 1.0, one(ControlKey::F0, target)).label("pitch"));
                        gestures.push(Gesture::new(t0 + 0.55 * (t1 - t0), t1, spoken_pitch_ramp, spoken_pitch_ramp, 1.0, one(ControlKey::F0, f0 * 0.82)).label("pitch"));
                        continue;
                    }
                    target = f0 * 0.82;
                }
            }
            let r = if has_f0 && sung { pitch_ramp(t1 - t0) } else { spoken_pitch_ramp };
            gestures.push(Gesture::new(t0, if has_f0 { t1 } else { hold }, r, r, if has_f0 { 6.0 } else { 1.0 }, one(ControlKey::F0, target)).label("pitch"));
        }
    }
    // sung: a consonant given its note's pitch holds it, so the pitch moves during an onset
    // consonant and has arrived when the vowel starts
    for (i, s) in segs.iter().enumerate() {
        if sung && s.vowel.is_none() && truthy(s.f0) {
            let Span { t0, t1 } = times[i];
            let r = pitch_ramp(t1 - t0);
            gestures.push(Gesture::new(t0, t1, r, r, 6.0, one(ControlKey::F0, s.f0.unwrap())).label("pitch"));
        }
    }
    if spoken && o.english_speech {
        // Durations already divide by `rate`. Ramps used to stay put until rate > 1,
        // so a lift from 0.86 toward 1.0 shortened phones under a fixed 40–60 ms ramp.
        let k = spoken_ramp_divisor(rate);
        if k > 1.001 {
            scale_ramps(&mut gestures[first_gesture..], k, false);
        }
        // Aspiration is pre-compensated in `unstressed_aspiration_tail` for this exact
        // divisor, and only when rate > 1. Leave that path alone.
        if rate > 1.0 {
            scale_ramps(&mut gestures[first_gesture..], rate, true);
        }
        fit_short_english_ramps(&mut gestures[first_gesture..], &segs, &times, connected_en);
    } else if rate > 1.0 {
        shorten_timing(&mut gestures[first_gesture..], rate);
    }
    timing
}

/// Breath offset from vowel openness (height 0 close … 1 open). Mid vowels are nearly flat.
fn vowel_open_breath(ipa: &str) -> f64 {
    let key = base_of(ipa);
    let height = super::vowel_data::VOWELS.iter().find(|v| v.ipa == key).map(|v| v.height).unwrap_or(0.5);
    (height - 0.45) * OPEN_BREATH_SPAN
}

/// Where the spoken-English nuclear accent sits. Stress-breath and [`push_spoken_contour`] both
/// call [`spoken_prominence`], so a `pitch_role` of 4 cannot be nuclear in one and accented in the other.
struct SpokenProminence {
    nuclear_i: usize,
    post_from: usize,
    primaries: SmallVec<[usize; INLINE_SEGMENTS]>,
}

/// Focus vowel wins; otherwise the last primary that is not a deaccented tail (`pitch_role` 4).
/// `post_from` is the first segment after an explicit `*focus*` word.
fn spoken_prominence(segs: &[Seg<'_>], v_idx: &[usize]) -> SpokenProminence {
    let mut focus: isize = -1;
    let mut primaries: SmallVec<[usize; INLINE_SEGMENTS]> = SmallVec::new();
    for &i in v_idx {
        if segs[i].pitch_role == 1 && !segs[i].glide_from {
            focus = i as isize;
        }
        // Role 4 is a post-nuclear tail: it must not steal the nuclear accent.
        if segs[i].stress == Some(1) && !segs[i].glide_from && segs[i].pitch_role != 4 {
            primaries.push(i);
        }
    }
    let nuclear_i = if focus >= 0 {
        focus as usize
    } else {
        primaries.last().copied().unwrap_or(usize::MAX)
    };
    let mut post_from = usize::MAX;
    if focus >= 0 {
        let mut j = focus as usize;
        while j < segs.len() && !segs[j].word_end {
            j += 1;
        }
        post_from = j + 1;
    }
    SpokenProminence {
        nuclear_i,
        post_from,
        primaries,
    }
}

/// Zero-mean syllabic lung-pressure contrast for connected English reading: pushes ordinary
/// primary-stressed vowels and relaxes unstressed nuclei so syllabic dynamic contrast matches
/// studio speech without altering nuclear, focus, post-nuclear, typed IPA, or citation words.
fn syllabic_breath_contrast(s: &Seg<'_>, i: usize, prom: &SpokenProminence, db: f64, female: bool) -> f64 {
    let post = i >= prom.post_from;
    let nuclear = prom.nuclear_i != usize::MAX && i == prom.nuclear_i;
    let after_nuclear = prom.nuclear_i != usize::MAX && i > prom.nuclear_i;
    if female || post || nuclear || s.pitch_role == 1 || s.pitch_role == 4 || (after_nuclear && s.pitch_role != 1) {
        return db;
    }
    let (push, second, light, weak) = (0.09, 0.04, -0.04, -0.07);
    if s.stress == Some(1) && db <= 0.0 {
        push
    } else if s.stress == Some(2) && db.abs() < 1e-9 {
        second
    } else if s.pitch_role == 3 {
        light
    } else if s.stress.unwrap_or(0) == 0 && s.pitch_role != 1 {
        weak
    } else {
        db
    }
}

/// Stress-breath delta for one vowel. An exclamation keeps experiment 226's extra +0.04 on any
/// vowel that still carries stress breath. A vowel after the focus word, after the nuclear accent,
/// or tagged `pitch_role` 4 adds nothing.
fn tier_breath(s: &Seg<'_>, i: usize, prom: &SpokenProminence, exclaim: bool, primary: f64) -> f64 {
    let is_nuclear = prom.nuclear_i != usize::MAX && i == prom.nuclear_i;
    let post = i >= prom.post_from;
    let after_nuclear = prom.nuclear_i != usize::MAX && i > prom.nuclear_i;
    let mut db = if s.pitch_role == 4 || post || (after_nuclear && s.pitch_role != 1) {
        0.0
    } else if s.pitch_role == 1 {
        FOCUS_BREATH
    } else if is_nuclear {
        NUCLEAR_BREATH
    } else if s.pitch_role == 3 {
        LIGHT_BREATH
    } else if s.stress == Some(1) {
        primary
    } else if s.stress == Some(2) {
        0.5 * primary
    } else {
        0.0
    };
    if exclaim && db > 0.0 {
        db += 0.04;
    }
    db
}

/// End of a coda sonorant run after this vowel (`table` /əɫ/, `garden` /ən/), still inside
/// the word. A stop or the next vowel ends it. Yes/no H% uses this so the rise is heard on
/// the sonorant, not only on a quiet schwa. The nuclear L* does not call it: starting the
/// rise inside a short nucleus dropped yes/no UTMOS (experiment 234).
fn coda_sonorant_end(segs: &[Seg<'_>], times: &[Span], vowel_i: usize) -> f64 {
    let mut end = times[vowel_i].t1;
    let mut k = vowel_i + 1;
    while k < segs.len() {
        if segs[k - 1].word_end || segs[k].vowel.is_some() {
            break;
        }
        let sonorant = segs[k].def.is_some_and(|d| matches!(d.manner, Manner::Nasal | Manner::Approximant | Manner::Lateral));
        if !sonorant {
            break;
        }
        end = times[k].t1;
        k += 1;
    }
    end
}

/// End of this vowel, through the offglide halves that belong to it. A stressed vowel stops
/// there instead of bridging into a following unstressed vowel.
fn cover_through(segs: &[Seg<'_>], times: &[Span], v_idx: &[usize], n: usize) -> f64 {
    let mut end_t = times[v_idx[n]].t1;
    let mut k = n + 1;
    while k < v_idx.len() && segs[v_idx[k]].glide_from {
        end_t = times[v_idx[k]].t1;
        k += 1;
    }
    if k < v_idx.len() {
        let release =
            segs[v_idx[n]].stress.unwrap_or(0) >= 1 && segs[v_idx[k]].stress.unwrap_or(0) == 0;
        if !release {
            end_t = js_max(end_t, times[v_idx[k]].t0 - 0.03);
        }
    }
    end_t
}

/// Voiceless obstruent raises the next vowel's onset; a voiced stop dips it.
fn cf0_scale(segs: &[Seg<'_>], vowel_i: usize) -> f64 {
    if !MICRO_CF0 || vowel_i == 0 {
        return 1.0;
    }
    let Some(d) = segs[vowel_i - 1].def else { return 1.0 };
    if !matches!(d.manner, Manner::Stop | Manner::Fricative | Manner::Affricate) {
        return 1.0;
    }
    if d.voicing == Voicing::Voiceless {
        CF0_RISE
    } else if d.manner == Manner::Stop {
        CF0_DIP
    } else {
        1.0
    }
}

fn is_pitch_accent(s: &Seg<'_>) -> bool {
    !s.glide_from && s.pitch_role != 4 && (s.stress == Some(1) || s.pitch_role == 1)
}

fn push_f0(gestures: &mut Vec<Gesture>, t0: f64, t1: f64, rin: f64, rout: f64, hz: f64) {
    if t1 > t0 + 1e-4 {
        gestures.push(Gesture::new(t0, t1, rin, rout, 1.0, one(ControlKey::F0, hz)).label("pitch"));
    }
}

/// Flat level, with a consonant F0 pulse on the first [`CF0_HOLD`] when `cf0` is not 1.
fn push_level(gestures: &mut Vec<Gesture>, t0: f64, t1: f64, ramp: f64, hz: f64, cf0: f64) {
    if (cf0 - 1.0).abs() > 1e-6 && t1 - t0 > CF0_HOLD + 0.030 {
        push_f0(gestures, t0, t0 + CF0_HOLD, 0.012, 0.014, hz * cf0);
        push_f0(gestures, t0 + CF0_HOLD + 0.006, t1, 0.016, ramp, hz);
    } else {
        push_f0(gestures, t0, t1, ramp, ramp, hz);
    }
}

/// L+H* on a spoken-English stressed vowel. Opens on the accent, rises to a peak at
/// `peak_lo`..`peak_hi` of the vowel, then settles to `fall_hz`. A consonant perturbation
/// may lead, but it stays under the peak.
fn push_accent(gestures: &mut Vec<Gesture>, t0: f64, end_t: f64, vowel_span: f64, target: f64, cf0: f64, ramp: f64, fall_hz: f64, peak_lo: f64, peak_hi: f64, fall_at: f64) {
    let span = end_t - t0;
    if !(span > 0.036) {
        push_level(gestures, t0, end_t, ramp, target, cf0);
        return;
    }
    let body = js_max(vowel_span, 0.04);
    let peak_hz = target * SPOKEN_ACCENT_PEAK;
    let onset_hz = target * ACCENT_ONSET;
    let bumped = (cf0 - 1.0).abs() > 1e-6;
    let min_peak = if bumped { CF0_HOLD + 0.014 } else { 0.016 };
    let peak0 = t0 + js_min(js_max(peak_lo * body, min_peak), span * 0.66);
    let peak1 = t0 + js_min(js_max(peak_hi * body, (peak0 - t0) + 0.016), span * 0.84);
    let fall0 = t0 + js_min(js_max(fall_at * body, (peak1 - t0) + 0.008), span * 0.93);
    let micro = 0.020;
    let bump_hz = (target * cf0).min(peak_hz * 0.985);
    if bumped && peak0 - t0 > CF0_HOLD + 0.010 {
        push_f0(gestures, t0, t0 + CF0_HOLD, 0.012, 0.014, bump_hz);
        let relax = t0 + CF0_HOLD + 0.004;
        if peak0 > relax + 0.008 {
            push_f0(gestures, relax, peak0 - 0.004, 0.016, micro, peak_hz);
        }
    } else {
        let onset_end = js_min(js_max(t0 + 0.014, peak0 - 0.006), peak0);
        if onset_end > t0 + 1e-4 {
            push_f0(gestures, t0, onset_end, micro, micro, if bumped { bump_hz } else { onset_hz });
        }
    }
    if peak1 > peak0 + 1e-4 {
        push_f0(gestures, peak0, peak1, micro, micro, peak_hz);
    }
    let fall_from = js_min(js_max(fall0, peak1), end_t - 0.008);
    push_f0(gestures, js_max(t0, fall_from), end_t, 0.030, js_min(ramp, 0.036), fall_hz);
}

/// True when an unstressed vowel follows in the same word ("every", "music").
/// The late L+H* peak then sits on the reduced syllable and splits the word.
/// The word that ends at `i` (a glottal stop inserted after it) has no stressed vowel.
fn prev_word_reduced(segs: &[Seg<'_>], i: usize) -> bool {
    let mut k = i;
    loop {
        if k == 0 {
            return true;
        }
        k -= 1;
        if segs[k].vowel.is_some() && segs[k].stress.unwrap_or(0) >= 1 {
            return false;
        }
        if k == 0 || segs[k - 1].word_end {
            return true;
        }
    }
}

/// Tense /i u/ kept an early peak so a late rise was not heard as a diphthong.
fn early_window(segs: &[Seg<'_>], v_idx: &[usize], n: usize) -> bool {
    reduced_tail(segs, v_idx, n) || matches!(base_of(segs[v_idx[n]].ipa), "i" | "u")
}

fn reduced_tail(segs: &[Seg<'_>], v_idx: &[usize], n: usize) -> bool {
    let i = v_idx[n];
    let mut k = n + 1;
    while k < v_idx.len() && segs[v_idx[k]].glide_from {
        k += 1;
    }
    if k >= v_idx.len() {
        return false;
    }
    let j = v_idx[k];
    if (i..j).any(|t| segs[t].word_end) {
        return false;
    }
    segs[j].stress.unwrap_or(0) == 0
}

/// Spoken-English contour (experiment 226, stack of 228, micro shape of 233): onset / medial / nuclear tiers,
/// light and given words (0.58), deaccented tails (`pitch_role` 4, not a nuclear candidate),
/// a downstep across three or more ordinary pre-nuclear primaries, secondary stress (0.40),
/// explicit `*focus*` (1.75 / 1.90) with post-focus deaccenting, continuation boundary
/// (+5.5% above declination while keeping the accent), exclamation register (+3.5% lift,
/// deeper fall to 0.78×f0), and a yes/no L* H-H%. A stressed F0 gesture can end on the vowel
/// when an unstressed vowel follows, so its ramp no longer fills the trough. Statements
/// (experiment 233 track 1) open high, step later primaries down, and fall at the boundary.
/// Non-final stressed vowels rise to a peak and fall inside the vowel; unstressed vowels
/// between accents sit under the declination line; a voiceless obstruent lifts the next onset.
fn push_spoken_contour(
    gestures: &mut Vec<Gesture>,
    segs: &[Seg<'_>],
    times: &[Span],
    v_idx: &[usize],
    o: &PlanOptions,
    contour: SpokenContour,
    f0: f64,
    accent: f64,
    total: f64,
    sung: bool,
) {
    const LIGHT: f64 = 0.58;
    const SECONDARY: f64 = 0.40;
    let tone = match o.intonation.unwrap_or(Intonation::Statement) {
        Intonation::Alternative => Intonation::Statement,
        other => other,
    };
    let exclaim = tone == Intonation::Exclamation;
    let cont = tone == Intonation::Continuation;
    // Declarative high-onset + progressive downstep (experiment 233). Focus, questions,
    // exclamations, and continuation rises keep the experiment 226/228 contour.
    let stmt = tone == Intonation::Statement || (tone == Intonation::Flat && o.medial_phrase);
    // A flat cut inside a yes/no question used to decline at STMT_DECL (0.195) and
    // the question piece at SPOKEN_DECL (0.11), so the shared clock jumped at the cut.
    let decl_rate = if stmt && !o.question_chain { o.f0_decl.unwrap_or(STMT_DECL) } else { SPOKEN_DECL };
    // Accent 1 keeps the 18% step. From accent 2 the step is 34%, which is what
    // pulls Q3 down. "every" is protected by an earlier peak, not by a tier floor:
    // a floor lifted the whole third quintile.
    let stmt_trend = |k: usize| -> f64 {
        let mut trend = STMT_ONSET;
        let mut i = 0usize;
        while i < k {
            i += 1;
            let step = if i >= 2 { STMT_STEP_LATE } else { STMT_STEP };
            trend *= 1.0 - step;
        }
        trend
    };
    let stmt_accent = |k: usize, nuclear_here: bool| -> f64 {
        let trend = stmt_trend(k);
        if nuclear_here && k == 0 {
            STMT_ONSET
        } else if nuclear_here {
            STMT_NUCLEAR
        } else {
            trend
        }
    };
    let ramp = contour.ramp;
    let reg = if exclaim { 1.035 } else { 1.0 };
    let fall_hz = f0
        * if exclaim {
            0.85
        } else if stmt {
            STMT_FALL
        } else {
            0.805
        };
    let prom = spoken_prominence(segs, v_idx);
    let onset_i = prom.primaries.first().copied();
    let nuclear_i = prom.nuclear_i;
    let post_from = prom.post_from;
    let q_mode = tone == Intonation::Question;
    // pitch_role 5: a comma tag ("isn't it?"), set by the English front end.
    let tag_q = q_mode && segs.iter().any(|s| s.pitch_role == TAG_PITCH_ROLE);
    // pitch_role 6: wh-question. The statement fall holds through a final sonorant.
    let wh_fall = !q_mode && segs.iter().any(|s| s.pitch_role == WH_FALL_ROLE);
    // Function-word yes/no questions ("Are you?", "Is it?") have no primary, so the
    // anchor is the first vowel rather than a missing nucleus.
    let q_anchor = if q_mode {
        if nuclear_i != usize::MAX { nuclear_i } else { v_idx.iter().copied().find(|&i| !segs[i].glide_from).unwrap_or(usize::MAX) }
    } else {
        usize::MAX
    };
    let mut q_posts: SmallVec<[usize; INLINE_SEGMENTS]> = SmallVec::new();
    let mut nuclear_decl = 1.0;
    if q_anchor != usize::MAX {
        for &i in v_idx {
            if i > q_anchor && !segs[i].glide_from {
                q_posts.push(i);
            }
        }
        let prog = (times[q_anchor].t0 - o.t0) / total;
        nuclear_decl = 1.0 - SPOKEN_DECL * prog;
    }
    // Gentle downstep across 3+ ordinary pre-nuclear primaries (experiment 228). Given and
    // light words are already lowered and do not step again. Exp 194's 0.90 step is not this.
    let mut plain_pre: SmallVec<[usize; INLINE_SEGMENTS]> = SmallVec::new();
    for &i in &prom.primaries {
        if i != nuclear_i && segs[i].pitch_role == 0 {
            plain_pre.push(i);
        }
    }
    let do_step = plain_pre.len() >= 3;
    let push = |gestures: &mut Vec<Gesture>,
                t0: f64,
                t1: f64,
                rin: f64,
                rout: f64,
                strength: f64,
                hz: f64| {
        if t1 > t0 {
            gestures.push(
                Gesture::new(t0, t1, rin, rout, strength, one(ControlKey::F0, hz)).label("pitch"),
            );
        }
    };
    // Offglide halves covered by a nucleus accent, so they do not paint a second plateau.
    let mut covered_until = -1.0;
    for (n, &i) in v_idx.iter().enumerate() {
        let s = &segs[i];
        let Span { t0, t1 } = times[i];
        // A stressed gesture used to run to 30 ms before the next vowel, and its ramp then
        // covered a 60–80 ms unstressed vowel, so pitch never reached the trough. End that
        // gesture on the stressed vowel. A weak vowel still holds toward the next accent.
        // Diphthong halves share a stress and stay joined.
        let mut hold = if n + 1 < v_idx.len() {
            let j = v_idx[n + 1];
            let full = js_max(t1, times[j].t0 - 0.03);
            if !segs[j].glide_from && segs[j].stress.unwrap_or(0) == 0 && s.stress.unwrap_or(0) >= 1
            {
                t1
            } else {
                full
            }
        } else {
            t1
        };
        if wh_fall && n + 1 == v_idx.len() {
            hold = js_max(hold, coda_sonorant_end(segs, times, i));
        }
        let dur = t1 - t0;
        if truthy(s.f0) {
            let r = if sung { pitch_ramp(dur) } else { ramp };
            push(gestures, t0, t1, r, r, 6.0, s.f0.unwrap());
            continue;
        }
        if q_mode && s.glide_from {
            continue;
        }
        if s.glide_from && t0 < covered_until {
            continue;
        }
        if q_mode {
            hold = cover_through(segs, times, v_idx, n);
            // H-H% on a reduced syllable (`table` /əɫ/) was ending at the schwa, so the
            // audible sonorant carried no high target and the last fifth stayed flat.
            // Keep L* on the nuclear vowel; only a post-nuclear vowel reaches into its coda.
            if q_anchor != usize::MAX && i > q_anchor && !s.glide_from {
                hold = js_max(hold, coda_sonorant_end(segs, times, i));
            }
        }
        let origin = o.decl_origin.unwrap_or(o.t0);
        let span = o.decl_span.filter(|s| *s > 1e-3).unwrap_or(total);
        let prog = ((t0 - origin) / span).clamp(0.0, 1.0);
        let decl = 1.0 - decl_rate * prog;
        let is_nuclear = i == nuclear_i && !o.medial_phrase;
        let post = i >= post_from;
        let light = s.pitch_role == 3 && !is_nuclear;
        let after_nuclear = nuclear_i != usize::MAX && i > nuclear_i;
        let k_primary = prom.primaries.iter().position(|&j| j == i).map(|k| k + o.primary_k0);
        let tier = if s.pitch_role == 2 {
            CONTRAST_TIER
        } else if s.pitch_role == 4 || post || (after_nuclear && s.pitch_role != 1) {
            0.0
        } else if s.pitch_role == 1 {
            if exclaim { 1.90 } else { 1.75 }
        } else if is_nuclear && stmt {
            k_primary.map(|k| stmt_accent(k, true)).unwrap_or(STMT_NUCLEAR)
        } else if is_nuclear {
            if exclaim {
                contour.nuclear * 1.12
            } else {
                contour.nuclear
            }
        } else if stmt && s.stress == Some(1) && !light {
            k_primary.map(|k| stmt_accent(k, false)).unwrap_or(STMT_ONSET)
        } else if s.stress == Some(1) && Some(i) == onset_i && prom.primaries.len() > 1 {
            contour.onset
        } else if s.stress == Some(1) && light {
            LIGHT
        } else if s.stress == Some(1) {
            let mut medial = contour.medial;
            if do_step && let Some(k) = plain_pre.iter().position(|&j| j == i) {
                let scale = 1.0 - DOWNSTEP * (k as f64);
                if scale > 0.0 {
                    medial *= scale;
                }
            }
            medial
        } else if s.stress == Some(2) {
            SECONDARY
        } else {
            0.0
        };
        let mut target = f0 * decl * (1.0 + accent * tier) * reg;
        if post {
            target = f0 * decl * 0.94 * reg;
        }
        if o.onset_reset && n == 0 && !post {
            target *= 1.020;
        }
        // Middle of a statement sits high against the speakers. Accents after the onset,
        // past the first third, sag about a semitone. The nuclear vowel keeps its peak.
        // A reduced tail ("every") keeps its tier: sagging it made "there very".
        if stmt && !is_nuclear && prog > 0.36 && k_primary.is_some_and(|k| k >= 1) && !reduced_tail(segs, v_idx, n) {
            target *= 0.94;
        }
        let last = n + 1 == v_idx.len();
        if q_mode {
            // L* on the anchor vowel, then a late-weighted rise across following vowels
            // (or across the second half of a one-syllable question) to H-H%.
            // Starting that rise inside a short nucleus dropped yes/no UTMOS (experiment 234).
            // A tag reaches its gentler ceiling on the auxiliary so a devoiced pronoun
            // still carries the rise. A function-word question ("Are you?") anchors L* on
            // the auxiliary and rises across the pronoun.
            let low_hz = QUESTION_LSTAR * f0 * nuclear_decl * reg;
            let high_hz = (if tag_q { TAG_QUESTION_HIGH } else { QUESTION_HIGH }) * f0 * reg;
            let span = hold - t0;
            let on_anchor = q_anchor != usize::MAX && i == q_anchor && !o.medial_phrase;
            let last_content = (n + 1..v_idx.len()).all(|k| segs[v_idx[k]].glide_from);
            if tag_q && on_anchor {
                if span > 0.05 {
                    let climb = low_hz + (high_hz - low_hz) * 0.90;
                    push(gestures, t0, t0 + 0.34 * span, 0.050, 0.040, 1.0, low_hz);
                    push(gestures, t0 + 0.46 * span, hold, 0.045, 0.040, 1.1, climb);
                } else {
                    push(gestures, t0, hold, ramp, ramp, 1.0, high_hz);
                }
                continue;
            }
            if tag_q && q_posts.iter().any(|&x| x == i) {
                push(gestures, t0, hold, ramp, ramp, 1.15, high_hz);
                continue;
            }
            if (on_anchor && q_posts.is_empty()) || (q_anchor == usize::MAX && last_content) {
                let low = if q_anchor == usize::MAX {
                    QUESTION_LSTAR * f0 * decl * reg
                } else {
                    low_hz
                };
                if span > 0.07 {
                    push(gestures, t0, t0 + 0.42 * span, 0.050, 0.040, 1.0, low);
                    push(gestures, t0 + 0.55 * span, hold, 0.050, 0.050, 1.2, high_hz);
                } else {
                    push(gestures, t0, hold, ramp, ramp, 1.0, high_hz);
                }
                continue;
            }
            if on_anchor {
                push(gestures, t0, hold, ramp, ramp, 1.0, low_hz);
                continue;
            }
            if let Some(k) = q_posts.iter().position(|&x| x == i) {
                let npost = q_posts.len() as f64;
                let u = question_curve((k as f64 + 1.0) / npost);
                let hz = low_hz + (high_hz - low_hz) * u;
                if k + 1 == q_posts.len() && span > 0.045 {
                    let start = low_hz + (high_hz - low_hz) * question_curve(k as f64 / npost);
                    push(gestures, t0, t0 + 0.48 * span, 0.050, 0.040, 1.0, start);
                    push(gestures, t0 + 0.64 * span, hold, 0.040, 0.045, 1.2, high_hz);
                } else {
                    push(gestures, t0, hold, ramp, ramp, 1.0, hz);
                }
                continue;
            }
        }
        let last_content = (n + 1..v_idx.len()).all(|k| segs[v_idx[k]].glide_from);
        if cont && last_content && (s.pitch_role == REDUP_FIRST_ROLE || s.pitch_role == REDUP_SECOND_ROLE) {
            let line = f0 * decl * reg;
            let mut k = n + 1;
            while k < v_idx.len() && segs[v_idx[k]].glide_from {
                k += 1;
            }
            let last_v = v_idx[k - 1];
            let end_t = js_max(times[last_v].t1, coda_sonorant_end(segs, times, last_v));
            let span = js_max(end_t - t0, dur);
            let smooth_r = (0.28 * span).clamp(0.045, 0.080);
            if s.pitch_role == REDUP_FIRST_ROLE {
                // Warm lifted arch: rises smoothly into an expressive peak, then glides down
                // across the vowel and coda sonorant without any mid-vowel step break.
                push(gestures, t0, t0 + 0.36 * span, smooth_r, smooth_r, 1.15, line * 1.24);
                push(gestures, t0 + 0.42 * span, end_t, smooth_r, smooth_r, 1.10, line * 0.96);
            } else {
                // Second word of the pair: distinctly lower, rounder scoop-and-lift into the
                // following clause so the two words sound complementary instead of cloned.
                push(gestures, t0, t0 + 0.44 * span, smooth_r, smooth_r, 1.10, line * 0.90);
                push(gestures, t0 + 0.48 * span, end_t, smooth_r, smooth_r, 1.15, line * 1.10);
            }
            covered_until = end_t;
            continue;
        }
        if last && cont {
            let line = f0 * decl * reg;
            // H% on the last 40% of the nucleus, including a diphthong offglide and a
            // one-word item. The old last-22% window under a 40 ms ramp never arrived.
            let end_t = cover_through(segs, times, v_idx, n);
            let span = js_max(end_t - t0, dur);
            let hi = line * 1.055;
            let stressed = s.stress == Some(1) || s.pitch_role == 1 || s.pitch_role == 2;
            let boundary_ramp = 0.020;
            if stressed && span > 0.05 {
                let hi_b = line * 1.09;
                push(gestures, t0, t0 + 0.42 * span, 0.022, 0.016, 1.15, target);
                push(gestures, t0 + 0.48 * span, t0 + 0.58 * span, 0.016, 0.014, 1.0, line * 0.99);
                push(gestures, t0 + 0.60 * span, end_t, boundary_ramp, boundary_ramp, 1.15, hi_b.max(line * 1.06));
            } else if span > 0.04 {
                push(gestures, t0, t0 + 0.52 * span, 0.018, 0.016, 1.0, line);
                push(gestures, t0 + 0.58 * span, end_t, boundary_ramp, boundary_ramp, 1.15, hi.max(line * 1.08));
            } else {
                push(gestures, t0, end_t, boundary_ramp, boundary_ramp, 1.1, hi.max(target));
            }
            covered_until = end_t;
            continue;
        }
        if last && (tone == Intonation::Statement || tone == Intonation::Exclamation) {
            let end_t = cover_through(segs, times, v_idx, n);
            let span = js_max(end_t - t0, dur);
            if s.pitch_role == 2 && !post && span > 0.032 {
                let cf0 = cf0_scale(segs, i);
                push_accent(gestures, t0, end_t, span, target, cf0, ramp, target * 0.97, 0.48, 0.70, 0.78);
                covered_until = end_t;
                continue;
            }
            // Nuclear peak, then a smooth fall. Short nuclei ("there") used to sit on the floor.
            if is_nuclear && !post && span > 0.032 && s.pitch_role != 1 {
                let cf0 = cf0_scale(segs, i);
                let (lo, hi, fall_at) = if early_window(segs, v_idx, n) { (LH_TAIL_LO, LH_TAIL_HI, LH_TAIL_FALL) } else { (0.40, 0.58, 0.66) };
                push_accent(gestures, t0, end_t, span, target, cf0, ramp, fall_hz, lo, hi, fall_at);
                covered_until = end_t;
                continue;
            }
            if is_nuclear && !post && dur > 0.08 {
                push(gestures, t0, t0 + 0.35 * dur, 0.05, 0.05, 1.0, target);
                push(gestures, t0 + 0.55 * dur, t1, ramp, ramp, 1.0, fall_hz);
                continue;
            }
            if !is_nuclear && span > 0.032 && s.pitch_role != 1 && s.pitch_role != 4 {
                let hi = js_max(target, fall_hz);
                let cf0 = cf0_scale(segs, i);
                let g_mid = t0 + 0.35 * span;
                let g_end = js_max(end_t, g_mid + 0.045);
                push(gestures, t0, g_mid, js_max(ramp, 0.036), 0.040, 1.0, hi);
                push_level(gestures, g_mid + 0.006, g_end, js_max(ramp, 0.045), fall_hz, cf0);
                covered_until = g_end;
                continue;
            }
            target = fall_hz;
        }
        // Micro F0 (experiment 233). Questions, continuation finals and the nuclear boundary
        // fall already continued above. Declination (`line`) is unchanged.
        let line = f0 * decl * reg;
        let cf0 = cf0_scale(segs, i);
        let boundary_low = last && (tone == Intonation::Statement || tone == Intonation::Exclamation);
        // Explicit `*focus*` already sits on the 1.75 tier. A second peak on it cost the
        // expressive probe two focus words (experiment 233), so it keeps the flat accent.
        let accented = is_pitch_accent(s) && !post && s.pitch_role != 1;
        let mut body_end = t1;
        let mut k = n + 1;
        while k < v_idx.len() && segs[v_idx[k]].glide_from {
            body_end = times[v_idx[k]].t1;
            k += 1;
        }
        let vowel_span = body_end - t0;
        let align = MICRO_ALIGN && accented && !boundary_low && vowel_span > 0.042;
        if align {
            let end_t = js_max(body_end, cover_through(segs, times, v_idx, n));
            let settle = target * ACCENT_FALL;
            let (lo, hi, fall_at) = if early_window(segs, v_idx, n) { (LH_TAIL_LO, LH_TAIL_HI, LH_TAIL_FALL) } else { (LH_PEAK_LO, LH_PEAK_HI, LH_FALL_AT) };
            push_accent(gestures, t0, end_t, vowel_span, target, cf0, ramp, settle, lo, hi, fall_at);
            covered_until = end_t;
        } else {
            let prev_accents = v_idx[..n].iter().filter(|&&j| is_pitch_accent(&segs[j])).count();
            let next_accent = v_idx[n + 1..].iter().any(|&j| is_pitch_accent(&segs[j]));
            let between = prev_accents >= 1 && next_accent;
            let mut hz = target;
            if MICRO_TROUGH && between && !boundary_low && !post && s.pitch_role != 1 && s.pitch_role != 4 && s.stress.unwrap_or(0) == 0 {
                let trough = if prev_accents == 1 { POST_ONSET_TROUGH } else { UNSTRESSED_TROUGH };
                hz = line * trough;
            }
            push_level(gestures, t0, hold, ramp, hz, cf0);
        }
    }
}

/// Stress-breath deltas on the phrase plateau (experiment 228, softened in 233). Focus stays
/// strong. An ordinary primary and the nuclear accent used to lift lung pressure in lockstep
/// with F0 (voiced-frame r(F0, intensity) 0.68 / 0.55 against TSP 0.45 / 0.37), and the nuclear
/// delta sat on the final quarter and cancelled the phrase fade. F0 and duration carry those
/// accents; `*focus*` still gets the full breath. An exclamation adds +0.04 on top of any
/// positive delta.
const FOCUS_BREATH: f64 = 0.20;
const NUCLEAR_BREATH: f64 = 0.09;
/// 0.065 still tracked the accent arc. 0 leaves the phrase curve, and vowel openness, to move intensity.
const PRIMARY_BREATH: f64 = 0.0;
/// Open-vowel breath minus close-vowel breath, scaled by `(height − 0.45)`. Orthogonal to F0.
const OPEN_BREATH_SPAN: f64 = 0.48;
/// Extra breath on a final obstruent that is not already held by burst-breath.
const CODA_BREATH: f64 = 0.07;
const LIGHT_BREATH: f64 = 0.04;
/// Yes/no question: L* on the nuclear vowel, then H-H% (experiment 228).
const QUESTION_LSTAR: f64 = 0.90;
/// About +6.4 st above L* (0.90 → 1.30). 1.38 was a +7.4 st staircase.
const QUESTION_HIGH: f64 = 1.30;
/// Late-weighted rise: u^2 stays near L* and bends up into the final syllable.
const QUESTION_RISE_EXP: f64 = 2.0;
/// Tag questions ("isn't it?") land lower than a shocked echo rise.
const TAG_QUESTION_HIGH: f64 = 1.32;
/// English front end marks tag-question vowels with this pitch role.
const TAG_PITCH_ROLE: u8 = 5;
/// English front end marks one vowel of a wh-question so the final fall covers a coda sonorant.
const WH_FALL_ROLE: u8 = 6;
/// English front end marks comma-separated reduplicated interjections ("Well, well,").
const REDUP_FIRST_ROLE: u8 = 7;
const REDUP_SECOND_ROLE: u8 = 8;

fn question_curve(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    if (QUESTION_RISE_EXP - 1.0).abs() < 1e-9 {
        u
    } else {
        pow(u, QUESTION_RISE_EXP)
    }
}
/// Downstep per ordinary pre-nuclear primary once a phrase has three or more of them.
const DOWNSTEP: f64 = 0.03;

/// Statement declination (experiment 233). Questions, continuations, and exclamations keep
/// [`SPOKEN_DECL`]. A line near 0.11 left the nuclear accent above Q2–Q3.
const STMT_DECL: f64 = 0.195;
/// First pitch accent of a statement, as a multiple of the stress excursion.
/// 1.58 left Q1 about 0.4 st under the speakers; 1.88 overshot the slope.
/// 1.72 keeps the accent contrast. Flattening it to 1.52 cut MacroF0 but
/// cost subset-A WER and UTMOS, so the steeper onset stays.
const STMT_ONSET: f64 = 1.72;
/// Neutral declarative nuclear accent once a phrase has an earlier primary.
const STMT_NUCLEAR: f64 = 0.80;
/// First downstep, accent index 1 (18%).
const STMT_STEP: f64 = 0.18;
/// Downstep from accent index 2 on, so a long phrase's third quarter is not a plateau.
const STMT_STEP_LATE: f64 = 0.34;
/// Statement final fall, as a fraction of f0. Exclamations stay at 0.78.
const STMT_FALL: f64 = 0.79;

/// Spoken-English statement breath (experiment 234, eased for noise robustness). Onset +0.16.
/// Men hold at −0.20 and women at −0.22 (typed IPA retains the legacy −0.26 / −0.32 floor).
/// A connected /t/ or voiceless affricate still gets burst-breath on top of this floor;
/// other final obstruents get the small coda bump. The mixer averages, it does not add.
const PHRASE_BREATH_0: f64 = 0.16;
const PHRASE_BREATH_1: f64 = -0.20;
const FEMALE_PHRASE_BREATH_1: f64 = -0.22;
const PHRASE_BREATH_1_IPA: f64 = -0.26;
const FEMALE_PHRASE_BREATH_1_IPA: f64 = -0.32;
/// Breath multiplier restored under a final voiceless burst. Blended at [`BURST_BREATH_W`]
/// over the 0.66 plateau, the release sits near full pressure and ends with the burst.
const BURST_BREATH: f64 = 1.18;
const BURST_BREATH_W: f64 = 8.0;
/// How early (s) before the last-quarter boundary a word-final stop's release still
/// counts as inside the fade. The last plateau ramps in over 90 ms, so a /t/ whose
/// phonological end is just before the quarter ("faced us") already opens into it.
const BURST_BREATH_LEAD: f64 = 0.10;
const PHRASE_BREATH_SUPPORT_0: f64 = 0.12;
const PHRASE_BREATH_SUPPORT_1: f64 = -0.18;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BreathCurve {
    Linear,
    SteepReading,
    SteepIpa,
}

/// Fraction of `(d1 - d0)` completed on each of the four plateaus. Linear is the quarter
/// midpoint (experiment 225). SteepReading eases the mid-phrase drop so Q3–Q4 vowels and
/// consonants stay audible under noise; SteepIpa retains the legacy typed-IPA profile.
fn breath_plateau_w(bin: usize, curve: BreathCurve) -> f64 {
    const LINEAR: [f64; 4] = [0.125, 0.375, 0.625, 0.875];
    const STEEP_READING: [f64; 4] = [0.06, 0.42, 0.76, 1.0];
    const STEEP_IPA: [f64; 4] = [0.06, 0.48, 0.82, 1.0];
    match curve {
        BreathCurve::Linear => LINEAR[bin],
        BreathCurve::SteepReading => STEEP_READING[bin],
        BreathCurve::SteepIpa => STEEP_IPA[bin],
    }
}

/// Four breath plateaus from `1 + d0` at the phrase start toward `1 + d1` at the end. Outer ramps
/// match the flat breath gesture; neighbours crossfade over 50 ms (90 ms into a steep final drop).
fn push_breath_declination(gestures: &mut Vec<Gesture>, breath_a: f64, breath_end: f64, open_end: bool, d0: f64, d1: f64, curve: BreathCurve) {
    let steep = curve != BreathCurve::Linear;
    let span = js_max(1e-4, breath_end - breath_a);
    let n = 4.0;
    let xf = 0.05;
    let mut k = 0.0;
    while k < n {
        let u0 = k / n;
        let u1 = (k + 1.0) / n;
        let val = 1.0 + d0 + (d1 - d0) * breath_plateau_w(k as usize, curve);
        let t0 = breath_a + u0 * span;
        let t1 = breath_a + u1 * span;
        let rin = if k == 0.0 {
            0.04
        } else if steep && k + 1.0 == n {
            0.09
        } else {
            xf
        };
        let rout = if k + 1.0 == n {
            if open_end { 0.07 } else { 0.05 }
        } else {
            xf
        };
        gestures.push(Gesture::new(t0, t1, rin, rout, 1.0, one(ControlKey::BREATH, val)).label("breath"));
        k += 1.0;
    }
}

/// Breath multiplier of the declination plateau that covers time `t`.
fn breath_step(t: f64, breath_a: f64, breath_end: f64, d0: f64, d1: f64, curve: BreathCurve) -> f64 {
    let span = breath_end - breath_a;
    if !(span > 1e-6) {
        return 1.0 + d0;
    }
    let u = js_min(0.999, js_max(0.0, (t - breath_a) / span));
    let bin = if u >= 0.75 { 3 } else if u >= 0.50 { 2 } else if u >= 0.25 { 1 } else { 0 };
    1.0 + d0 + (d1 - d0) * breath_plateau_w(bin, curve)
}

/// How far a consonant's gestures may reach into the vowel after it (experiment 122).
const TRAIL_SHARE: f64 = 0.25;
const TRAIL_FLOOR: f64 = 0.4;

/// The share of an affricate's span that is closure, the rest being frication (the TSP speakers'
/// /tʃ/: about 55 ms of closure, 60-65 ms of frication and a fading tail; their /dʒ/: 45-55, about 45).
const AFFRICATE_CLOSURE: f64 = 0.45;
/// How early (s before the nasal's end) the velum gesture lets go before a voiceless affricate.
/// With the 30 ms ramp, the port is near shut as that affricate's closure starts (experiment 206).
const NASAL_VOICELESS_AFFRICATE_SEAL: f64 = 0.060;
const POSTALV_DOME_TBX: f64 = 3.4;
const POSTALV_DOME_TBY: f64 = 7.0;
const POSTALV_DOME_STRENGTH: f64 = 1.2;

/// An affricate's folds: apart by `open` for the frication, and together again by `t1`, as it ends. A
/// span too short for the 30 ms closing (a fast sung note) closes faster, so the breath doesn't spill
/// into the vowel.
fn affricate_folds(open: f64, t1: f64) -> Gesture {
    affricate_folds_abduction(open, t1, 0.36)
}

fn affricate_folds_abduction(open: f64, t1: f64, abduction: f64) -> Gesture {
    let (hold, closing) = if t1 - open > 0.03 { (t1 - 0.03, 0.03) } else { (open, t1 - open) };
    Gesture::new(open, hold, 0.035, closing, 6.0, one(ControlKey::ABDUCTION, abduction))
}

fn nasal_closure_delay(place: &str, english_speech: bool) -> f64 {
    match place {
        "bilabial" | "labiodental" => 0.01,
        "velar" | "uvular" | "palatal" => if english_speech { 0.04 } else { 0.02 },
        _ => 0.013,
    }
}

const VOICED_STOP_ROOT: f64 = 0.4;
const VOICED_STOP_HOLD: f64 = 12.0;
const VOICED_STOP_RELEASE: f64 = 0.02;
const VOICED_STOP_FRONT: f64 = 3.0;
const VOICED_STOP_ROOF: f64 = 7.0;
const VOICED_STOP_FRONT_ROOT: f64 = 0.35;

fn voiced_stop_root_gesture(t0: f64, t1: f64) -> Gesture {
    Gesture::new(t0, t1, 0.02, 0.02, 6.0, one(ArticKey::Root, VOICED_STOP_ROOT)).label("voiced-stop cavity")
}

/// Keep a front tongue from sliding back through a voiced closure, and advance the root from
/// where that vowel left it (batch 10).
fn push_voiced_stop_hold(gestures: &mut Vec<Gesture>, segs: &[Seg], i: usize, t0: f64, t1: f64) {
    let Some(v) = nearest_vowel_patch(segs, i, -1) else {
        gestures.push(voiced_stop_root_gesture(t0, t1));
        return;
    };
    let (Some(tb), Some(root0)) = (v.get(ArticKey::TbX), v.get(ArticKey::Root)) else {
        gestures.push(voiced_stop_root_gesture(t0, t1));
        return;
    };
    if tb < VOICED_STOP_FRONT {
        gestures.push(voiced_stop_root_gesture(t0, t1));
        return;
    }
    let lim = crate::control::articulators::artic_spec(ArticKey::Root);
    let root = js_max(lim.min, js_min(lim.max, root0 + VOICED_STOP_FRONT_ROOT));
    let mut tg = Targets::default().with(ArticKey::TbX, tb).with(ArticKey::Root, root);
    if v.get(ArticKey::TbY).is_some_and(|y| y < VOICED_STOP_ROOF) {
        if let Some(y) = v.get(ArticKey::TbY) {
            tg.set(ArticKey::TbY, y);
        }
    }
    let until = js_max(t0 + 0.015, t1 - VOICED_STOP_RELEASE);
    gestures.push(Gesture::new(t0, until, 0.01, VOICED_STOP_RELEASE, VOICED_STOP_HOLD, tg).label("voiced-stop cavity"));
}

fn stop_closure_delay(place: &str, prev: Option<&Seg>, english_speech: bool) -> f64 {
    let Some(prev) = prev else { return 0.0 };
    let (lips, tip, dorsum) = if prev.vowel.is_some() {
        (0.003, 0.019, 0.015)
    } else if matches!(prev.ipa, "s" | "z" | "ʃ" | "ʒ") {
        (0.02, 0.035, 0.02)
    } else if english_speech && prev.ipa == "ɹ" {
        // Post-vocalic coda /ɹ/ before a stop (~69 ms at reading rate) needs closure latency
        // compensation like a vowel so the following stop's 22–31 ms lead does not seal the tract
        // before /ɹ/ completes its F3 fall (exp 229).
        (0.008, 0.012, 0.012)
    } else {
        return 0.0;
    };
    match place {
        "bilabial" | "labiodental" => lips,
        "velar" | "uvular" | "palatal" => dorsum,
        _ => tip,
    }
}

/// Closure latency compensation for a spoken English voiceless affricate (mirrors
/// `stop_closure_delay`): without it, the 31 ms closing lead seals 20–30 ms inside a
/// preceding vowel, coda /ɹ/, or fricative/affricate release, truncating /ɹ ʃ v dʒ/ and stretching
/// the closure to 80–95 ms.
fn affricate_closure_delay(prev: Option<&Seg>) -> f64 {
    let Some(prev) = prev else { return 0.0 };
    if prev.vowel.is_some() {
        0.015
    } else if matches!(prev.ipa, "s" | "z" | "ʃ" | "ʒ" | "tʃ" | "dʒ") {
        0.025
    } else if prev.ipa == "ɹ" {
        0.012
    } else {
        0.0
    }
}

/// How early a spoken voiceless stop hands its constriction to a following homorganic
/// voiceless fricative. The tip is still approaching the seal when the stop's span ends,
/// so contact lands on the fricative and the groove stays shut for the first ~40 ms —
/// the /s/ of "stone" after "sweet" is ~10 dB down in 3–8 kHz against an /s/ after a vowel.
/// The release target is the fricative's aperture (Stevens 1998: a homorganic fricative is
/// the opening the closure lets go into). Voiced /d z/ is left alone: its folds are adducted
/// and an early groove made "reads a soft hill" into "soft tale".
const HOMORGANIC_FRIC_LEAD: f64 = 0.030;
const LIP_RELEASE_LEAD: f64 = 0.019;
/// How early a voiceless /f/ closes after /s ʃ θ/ (experiment 213). The two fricatives
/// are not homorganic, so the alveolar groove used to open into a bare abducted tract
/// ("fine punch" → "hand punch").
const CROSS_FRIC_F_LEAD: f64 = 0.025;
/// Extra anticipation of a spoken /f/ (s), on top of the 8 ms articulator early and 30 ms ramp.
const LABIODENTAL_ANTICIPATION: f64 = 0.012;
/// Extra LipAp weight on spoken English /v/. The strength-40 slit is a weighted mean
/// with the flanking vowels' aperture (~0.7): one vowel pulls the 0.015 cm tuck back to
/// ~0.032 cm, the voice-bar opening, so "every" is an /ɛ/–/ɝ/ transition. 260 keeps the
/// blend under 0.02 cm. Singing and other languages never schedule this gesture.
const V_SLIT_LIP_STRENGTH: f64 = 260.0;
/// Unrounded lip held through a spoken /v/ that follows a sonorant and precedes
/// /j w/ or /u o ʊ/ ("a view"). The vowel's strength-1 rounding otherwise covers
/// the fricative. Citation /vj/ is not pinned: that hold made HuBERT drop /v/.
/// Not used before /ɝ/ ("every", "over").
const V_SLIT_PROT: f64 = 0.06;
const V_SLIT_WIDTH: f64 = 0.50;
/// Fraction of the breath span after which spoken /v/ is no longer at onset pressure.
/// Earlier than this, an extra hold buzzed "see every" into /z/ and took /v/ off "view".
const V_LATE_SUPPORT_U: f64 = 0.42;
/// Scale on the 0.06 cm² voiced-fricative opening once the phrase breath has fallen.
/// The full opening is a voiced jet at the onset and an /f/, or nothing, by the third quarter.
const V_SUPPORT_ABD: f64 = 0.72;
/// Still tighter for a late /v/ that is not the nuclear vowel's tail. The female
/// glottis on "every" before "third week" was still an /f/ one frame after the
/// milder hold let go (HuBERT F 0.45 at +46 ms).
const V_SUPPORT_ABD_LATE: f64 = 0.58;
/// Breath held across the closing transition of a late /v/ (target, strength).
/// The nuclear vowel already spills its stress breath into the fricative ("paid every."),
/// so that /v/ takes the milder hold. "every" before "third week" does not, and the
/// female glottis needs the stronger one or HuBERT hears /f/.
const V_SUPPORT_BREATH: f64 = 1.18;
const V_SUPPORT_BREATH_W: f64 = 1.6;
const V_SUPPORT_BREATH_LATE: f64 = 1.40;
const V_SUPPORT_BREATH_LATE_W: f64 = 2.8;
/// How far past /v/'s start the strong hold lasts. +48 ms ended on the /f/ frame.
const V_SUPPORT_LATE_HOLD: f64 = 0.072;
/// Lip aperture held through a spoken-English /ɹ/ whose following bilabial would otherwise
/// close during the rhotic ("air moving" → no /ɹ/). Above the bilabial's strength 40.
const R_OPEN_LIP: f64 = 0.80;
const R_OPEN_LIP_STRENGTH: f64 = 160.0;

fn voiceless_fric_before_f(d: &PhonemeDef) -> bool {
    d.manner == Manner::Fricative && d.voicing == Voicing::Voiceless && matches!(d.ipa, "s" | "ʃ" | "θ")
}

/// The next phone would round a spoken /v/ if its lip target is left free.
/// /j w/ carry the following vowel's rounding back through the fricative ("view").
/// /ɝ/ is rounded too, and is left alone ("every", "over").
fn rounding_through_v(next: &Seg<'_>) -> bool {
    matches!(next.ipa, "j" | "w") || matches!(base_of(next.ipa), "u" | "o" | "ʊ" | "oʊ")
}

/// Move `keys` off the strong gestures added for this segment onto a copy that ends at `t_end`,
/// with no release hold, so they do not trail into the next phone.
fn split_keys_ending_early(gestures: &mut Vec<Gesture>, from: usize, t_end: f64, keys: &[ArticKey]) {
    let mut extra = Vec::new();
    for g in &mut gestures[from..] {
        if g.strength < 8.0 {
            continue;
        }
        let mut kept = Targets::default();
        let mut any = false;
        for &k in keys {
            if let Some(x) = g.targets.get(k) {
                kept.set(k, x);
                g.targets.remove(k);
                any = true;
            }
        }
        if !any {
            continue;
        }
        let end = js_min(g.t1, t_end);
        if end < g.t0 + 0.008 {
            continue;
        }
        let mut ng = Gesture::new(g.t0, end, js_min(g.ramp_in, 0.02), 0.012, g.strength, kept);
        if let Some(s) = g.speed {
            ng = ng.speed(s);
        }
        if let Some(l) = g.label {
            ng.label = Some(l);
        }
        extra.push(ng);
    }
    gestures.extend(extra);
}

fn homorganic_stop_fricative(stop: &PhonemeDef, fric: &PhonemeDef) -> bool {
    stop.manner == Manner::Stop
        && fric.manner == Manner::Fricative
        && stop.voicing == Voicing::Voiceless
        && fric.voicing == Voicing::Voiceless
        && !stop.place.is_empty()
        && stop.place == fric.place
}

/// How firmly a palatalized consonant's tongue body is held (the overlapping vowel has 1.0, the
/// consonant's own articulators 40), and how long it takes to take and let go of the posture (s)
const PALATAL_STRENGTH: f64 = 3.0;
const PALATAL_RAMP: f64 = 0.04;

/// The tongue body's posture for a palatalized consonant: /j/'s, on the coordinates the consonant
/// itself does not use. A velar closes with the body's height, so only its front-back
/// place moves (fronted); a consonant with no free body coordinate (palatals, uvulars, /w/, /ɫ/,
/// glottals) has nothing to add.
fn palatal_body(def: &PhonemeDef, body: BodyMix) -> Option<ArticPatch> {
    let j = phoneme("j", body)?;
    let mut out = ArticPatch::default();
    for k in [ArticKey::TbX, ArticKey::TbY] {
        if let (false, Some(x)) = (def.dominant.contains(&k), j.targets.get(k)) {
            out.set(k, x);
        }
    }
    (!out.is_empty() && def.place != "palatal" && def.manner != Manner::Glottal).then_some(out)
}

/// How far spoken-English ramps shrink when the reading rate rises above [`RAMP_RATE_ANCHOR`].
/// 1 at the anchor. Continuous through 0.94–1.08, so there is no step at rate 1.
fn spoken_ramp_divisor(rate: f64) -> f64 {
    if !(rate > RAMP_RATE_ANCHOR) {
        return 1.0;
    }
    let speed = rate / RAMP_RATE_ANCHOR;
    1.0 + (speed - 1.0) * RAMP_RATE_SHARE
}

fn ramp_scale_skipped(g: &Gesture, aspiration_only: bool) -> bool {
    let asp = g.label_str() == "aspiration";
    if aspiration_only {
        return !asp;
    }
    if asp || g.targets.has(ControlKey::F0) || g.targets.has(ControlKey::BREATH) {
        return true;
    }
    matches!(g.label_str(), "exhale" | "postalv-dome" | "pitch" | "breath")
}

fn shrink_ramp(ramp: f64, rate: f64) -> f64 {
    if ramp >= SHORT_RAMP_FLOOR {
        js_max(SHORT_RAMP_FLOOR, ramp / rate)
    } else {
        ramp / rate
    }
}

/// Divide ramps by `rate`. `aspiration_only` is the `rate > 1` path that
/// [`unstressed_aspiration_tail`] pre-compensates. The other path skips aspiration,
/// pitch, breath, and the exhale / postalveolar dome (their timings are tested exactly).
fn scale_ramps(gestures: &mut [Gesture], rate: f64, aspiration_only: bool) {
    for g in gestures.iter_mut() {
        if ramp_scale_skipped(g, aspiration_only) {
            continue;
        }
        // Aspiration must divide exactly by `rate`: `unstressed_aspiration_tail` stored
        // the pre-rate ramp so this step restores the intended VOT. Other ramps keep
        // an anti-click floor.
        if aspiration_only {
            g.ramp_in /= rate;
            g.ramp_out /= rate;
            g.release_hold = g.release_hold.map(|h| h / rate);
        } else {
            g.ramp_in = shrink_ramp(g.ramp_in, rate);
            g.ramp_out = shrink_ramp(g.ramp_out, rate);
            g.release_hold = g.release_hold.map(|h| shrink_ramp(h, rate));
        }
    }
}

fn short_ramp_protected(label: &str) -> bool {
    matches!(label, "aspiration" | "pitch" | "breath" | "exhale" | "postalv-dome")
}

/// Owning segment: the span with the greatest overlap of the gesture's hold.
fn owning_segment(g: &Gesture, times: &[Span]) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut best_ov = 0.0;
    for (i, sp) in times.iter().enumerate() {
        let ov = g.t1.min(sp.t1) - g.t0.max(sp.t0);
        if ov > best_ov + 1e-6 {
            best_ov = ov;
            best = Some(i);
        }
    }
    best
}

/// On a short spoken-English phone, a 40–60 ms ramp never reaches the target.
/// Scale `ramp_in` / `ramp_out` (and a trailing release hold) to about half the
/// span, with an anti-click floor. Diphthong offglides already set their ramp to
/// a fraction of their own span and are left alone. Aspiration, pitch, breath,
/// the exhale, and the postalveolar dome are left alone. Closure latency
/// (the gesture's `t0` lead) stays: it is what lands the seal on the span boundary.
///
/// Connected speech (experiment 234) keeps [`SHORT_RAMP_FRAC`] on consonants so
/// closures stay crisp, and uses [`VOWEL_RAMP_FRAC`] for vowel gestures so a
/// short nucleus is not a 15 ms snap. Citation words pass `connected = false`
/// and stay on the closure fraction.
fn fit_short_english_ramps(gestures: &mut [Gesture], segs: &[Seg<'_>], times: &[Span], connected: bool) {
    for g in gestures.iter_mut() {
        if g.targets.has(ControlKey::F0) || g.targets.has(ControlKey::BREATH) || short_ramp_protected(g.label_str()) {
            continue;
        }
        let Some(i) = owning_segment(g, times) else { continue };
        let dur = times[i].t1 - times[i].t0;
        if dur >= SHORT_SEG_S || dur < 1e-4 {
            continue;
        }
        let vowel_g = segs[i].vowel.is_some() && g.strength <= 1.5;
        // Closures and consonant tongue-body gestures stay on [`SHORT_RAMP_FRAC`].
        // Loosening those snapped F2 the other way and softened /ɹ/ before "round".
        let gentle = connected && vowel_g;
        let frac = if gentle { VOWEL_RAMP_FRAC } else { SHORT_RAMP_FRAC };
        let cap = js_max(SHORT_RAMP_FLOOR, frac * dur);
        let glide_in = vowel_g && segs[i].glide_from;
        let glide_out = vowel_g && segs.get(i + 1).is_some_and(|s| s.glide_from);
        if !glide_in && g.ramp_in > cap {
            g.ramp_in = cap;
        }
        if !glide_out && g.ramp_out > cap {
            g.ramp_out = cap;
        }
        // A plain vowel still needs a hold. Diphthong offglides set their own fraction.
        if vowel_g && !glide_in && !glide_out {
            let sum = g.ramp_in + g.ramp_out;
            let room = dur + 0.004;
            if sum > room && sum > 1e-6 {
                let k = room / sum;
                g.ramp_in *= k;
                g.ramp_out *= k;
            }
        }
        if let Some(h) = g.release_hold {
            let h_floor = if g.strength >= 8.0 { SHORT_HOLD_FLOOR } else { SHORT_RAMP_FLOOR };
            // Closures keep the tight hold cap even when a neighbouring tongue gesture is gentle.
            let hold_cap = if g.strength >= 8.0 { js_max(SHORT_RAMP_FLOOR, SHORT_RAMP_FRAC * dur) } else { cap };
            let hcap = js_max(h_floor, hold_cap);
            if h > hcap {
                g.release_hold = Some(hcap);
            }
        }
    }
}

/// Hold lung pressure through a connected-speech voiceless stop or affricate that would
/// otherwise release into the steep phrase-final breath fade. The gesture ends with the
/// burst; the declination plateau underneath still drops the voiced quarter.
fn push_final_burst_breath(gestures: &mut Vec<Gesture>, segs: &[Seg<'_>], times: &[Span], breath_a: f64, breath_end: f64, final_burst_fix: bool) {
    let span = breath_end - breath_a;
    if span < 0.05 {
        return;
    }
    let last_vowel = segs.iter().rposition(|s| s.vowel.is_some());
    for (i, s) in segs.iter().enumerate() {
        let Some(def) = s.def.as_ref() else { continue };
        if def.ipa == "ʔ" {
            continue;
        }
        // /t/ and voiceless affricates only. A strong hold on final /p/ turned
        // "rope" into "robe"; /k/ closures were not the codas Whisper dropped.
        let burst = def.ipa == "t" || (def.manner == Manner::Affricate && def.voicing == Voicing::Voiceless);
        if !burst {
            continue;
        }
        let Span { t0, t1 } = times[i];
        let quarter = breath_a + 0.75 * span;
        let in_final_cluster = last_vowel.is_none_or(|v| i > v);
        // Word-final, and the release opens into the steep fade. Early codas stay
        // on the high plateau and must not be pulled down toward [`BURST_BREATH`].
        if !in_final_cluster && !(s.word_end && t1 >= quarter - BURST_BREATH_LEAD) {
            continue;
        }
        // Cover the closure and the 25 ms release window the burst is measured in.
        // Ending at the phonological boundary left that window on the 0.66 plateau
        // ("faced us" 2–8 kHz stayed ~0.44 against 0.69 before the fade).
        let bt0 = js_max(breath_a + 0.008, t0);
        let bt1 = if final_burst_fix {
            t1 + 0.025
        } else {
            js_min(breath_end - 0.008, t1 + 0.028)
        };
        if bt1 <= bt0 + 0.012 {
            continue;
        }
        gestures.push(Gesture::new(bt0, bt1, 0.010, 0.016, BURST_BREATH_W, one(ControlKey::BREATH, BURST_BREATH)).label("burst-breath"));
    }
}

/// Fast speech: segments shrink by the rate, so the gestures' ramps and release holds must shrink
/// too. With fixed ones, a stop's closure outlasted the short vowel after it: at rate 1.8 the /ɑ/
/// of "ɑtɑtɑ" never opened (tests/fast_speech.rs). Pitch and breath gestures keep their ramps.
/// Spoken English does not use this step: [`spoken_ramp_divisor`] scales ramps continuously
/// above the 0.86 anchor, and [`fit_short_english_ramps`] covers phones under 65 ms.
fn shorten_timing(gestures: &mut [Gesture], rate: f64) {
    for g in gestures.iter_mut().filter(|g| !g.targets.has(ControlKey::F0) && !g.targets.has(ControlKey::BREATH)) {
        g.ramp_in /= rate;
        g.ramp_out /= rate;
        g.release_hold = g.release_hold.map(|h| h / rate);
    }
}

/// Front-to-back order of the oral places of articulation.
fn place_rank(place: &str) -> Option<u8> {
    Some(match place {
        "bilabial" => 0,
        "labiodental" => 1,
        "dental" => 2,
        "alveolar" => 3,
        "postalveolar" => 4,
        "retroflex" => 5,
        "palatal" => 6,
        "velar" => 7,
        "uvular" => 8,
        _ => return None,
    })
}

/// How much later a pre-placed closure behind another stop's closure is aimed (s): the time its
/// shorter travel saves, so it seals as the front closure opens.
const PLACED_CLOSURE_DELAY: f64 = 0.025;
/// An aspirated stop's voice onset time when its front end doesn't say (English's), in seconds (experiment 109).
const DEFAULT_VOT: f64 = 0.035;
const ASPIRATED_ABDUCTION: f64 = 0.28;
const UNASPIRATED_ABDUCTION: f64 = 0.22;
/// Where a cosine ramp of abduction 0.28 reaches modal adduction (below 0.08 cm²).
/// activation = 0.5 + 0.5·cos(πu); u = arccos(2·0.08/0.28 − 1) / π. The voicing gate
/// (0.22 cm²) is crossed earlier, near 0.31 of the ramp. A female body scales the
/// gesture by scale², so she crosses sooner and keeps at least this much modal voice.
const ASP_MODAL_FRAC: f64 = 0.641;
/// Modal voice to leave in an unstressed nucleus after a word-initial voiceless stop (s).
const UNSTRESSED_MODAL_LEFT: f64 = 0.040;

/// Duration (s, on the timed grid) of the unstressed vowel this stop releases into, in the
/// same word. None when the next nucleus is stressed, missing, or across a word boundary.
fn unstressed_nucleus_dur(segs: &[Seg<'_>], times: &[Span], i: usize) -> Option<f64> {
    let mut j = i + 1;
    while j < segs.len() && segs[j].vowel.is_none() {
        if segs[j - 1].word_end {
            return None;
        }
        j += 1;
    }
    if j >= segs.len() || segs[j - 1].word_end || segs[j].vowel.is_none() {
        return None;
    }
    if segs[j].stress.unwrap_or(0) != 0 {
        return None;
    }
    let mut t1 = times[j].t1;
    let mut k = j + 1;
    while k < segs.len() && segs[k].glide_from {
        t1 = times[k].t1;
        k += 1;
    }
    Some(t1 - times[j].t0)
}

/// Post-release hold and stored closing ramp for an English aspirated stop before an
/// unstressed vowel. Lisker & Abramson 1967 and Klatt 1975 put that voice onset near
/// 25–35 ms, against the stressed-onset tail from [`DEFAULT_VOT`] (experiment 109).
/// At rate 1 the hold is 19.4 ms and the close is 28 ms (voice onset ≈ 28 ms). When
/// that tail would leave the nucleus under [`UNSTRESSED_MODAL_LEFT`] of modal voice,
/// the hold shortens first, down to a 4 ms voiceless burst and a 12 ms close.
/// The ramp is what `shorten_timing` divides when `rate > 1`; below rate 1 it plays as stored.
fn unstressed_aspiration_tail(vowel_dur: f64, rate: f64, vot_fix: bool) -> (f64, f64) {
    let rate = if rate > 1e-6 { rate } else { 1.0 };
    // Exact min(1, weight/2) with strength=6 shifts modal/voicing thresholds from 0.641 -> 0.801 (0.08 cm²) and 0.31 -> 0.659 (0.22 cm²).
    let past0 = if vot_fix { 0.0096 } else { 0.0194 };
    let modal_frac = if vot_fix { 0.801 } else { ASP_MODAL_FRAC };
    const RAMP0: f64 = 0.028;
    let mut past = past0 / rate;
    let mut ramp_final = if rate > 1.0 { RAMP0 / rate } else { RAMP0 };
    let modal_at = past + modal_frac * ramp_final;
    let cap = vowel_dur - UNSTRESSED_MODAL_LEFT;
    if modal_at > cap {
        // 18 ms was the old floor. A ~50 ms unstressed nucleus (TSP's mean) cannot
        // keep 40 ms of modal voice behind an 18 ms close; 12 ms still clears the
        // anti-click floor and leaves the nucleus voiced.
        let min_ramp = if rate > 1.0 { 0.012 / rate } else { 0.012 };
        past = cap - modal_frac * ramp_final;
        if past < 0.004 {
            past = 0.004;
            ramp_final = js_max(min_ramp, (cap - past) / modal_frac);
        }
    }
    let ramp_store = if rate > 1.0 { ramp_final * rate } else { ramp_final };
    (js_max(0.0, past), ramp_store)
}
fn clear_labiodental_on_bilabial(
    reading_english: bool,
    def: &PhonemeDef,
    prev_seg: Option<&Seg<'_>>,
    t0: f64,
    fast: f64,
    gestures: &mut Vec<Gesture>,
) {
    if reading_english
        && def.place == "bilabial"
        && prev_seg.and_then(|p| p.def.as_ref()).is_some_and(|d| d.place == "labiodental")
    {
        gestures.push(
            Gesture::new(
                t0 - 0.002,
                t0 + 0.025,
                0.008,
                0.012,
                40.0,
                one(ArticKey::Labiodental, 0.0),
            )
            .speed(4.0 * fast)
            .label("bilab-clear-lab"),
        );
    }
}

fn delay_tip_closure_after_short_coronal_vowel(
    reading_english: bool,
    segs: &[Seg<'_>],
    times: &[Span],
    i: usize,
    def: &PhonemeDef,
    seg_gestures: &mut [Gesture],
) {
    if !reading_english || !def.dominant.contains(&ArticKey::TtY) || i < 2 {
        return;
    }
    if segs[i - 1].vowel.is_none() || (times[i - 1].t1 - times[i - 1].t0) >= 0.075 {
        return;
    }
    if !segs[i - 2].def.as_ref().is_some_and(|d| {
        d.dominant.contains(&ArticKey::TtY)
            && !matches!(d.manner, Manner::Fricative | Manner::Affricate)
    }) {
        return;
    }
    let min_t0 = times[i - 1].t0 + 0.045;
    for g in seg_gestures.iter_mut() {
        if g.strength >= 8.0 && (g.targets.has(ArticKey::TtX) || g.targets.has(ArticKey::TtY)) {
            if g.t0 < min_t0 && g.t1 > min_t0 + 0.008 {
                g.t0 = min_t0;
            }
            g.ramp_in = js_min(g.ramp_in, 0.016);
        }
    }
}

const TAP_CONTACT_DROP: f64 = 0.30;
const TAP_SPEED: f64 = 4.0;

/// Whether stop `i` closes behind the closure of the stop before it, with its own articulators
/// already set by the consonant before that one (/t/ in /ɹpt/: the tip is up for the /ɹ/ and
/// stays free during the lip closure; a rhotic vowel raises it too). After any other vowel ("apt",
/// "napkin") the timing is unchanged.
fn pre_placed_behind_closure(segs: &[Seg], i: usize) -> bool {
    let (Some(def), Some(prev)) = (segs[i].def.as_ref(), i.checked_sub(1).and_then(|j| segs[j].def.as_ref())) else { return false };
    if def.manner != Manner::Stop || prev.manner != Manner::Stop || !closes_in_front(prev.place, def.place) || i < 2 {
        return false;
    }
    let before = &segs[i - 2];
    let rhotic = before.vowel.as_ref().filter(|v| v.get(ArticKey::TtCurl).unwrap_or(0.0) > 0.05);
    let Some(tg) = before.def.as_ref().map(|d| &d.targets).or(rhotic) else { return false };
    def.dominant.iter().all(|k| tg.get(*k).is_some())
}

/// Where a stop's oral hold ends. Speech may hold a same-organ seal through the next stop
/// ("background"), through a homorganic nasal across a word ("bad news"), hand a tip stop
/// to a tip affricate 40 ms early ("fed chopped"), or hand a voiceless stop to a same-place
/// fricative 30 ms early ("sweet stone"); singing still ends inside its own note.
fn stop_hold_end(segs: &[Seg], times: &[Span], i: usize, def: &PhonemeDef, t1: f64, spoken: bool, english_speech: bool, reading_english: bool, closure_at: f64) -> f64 {
    let next = segs.get(i + 1).and_then(|n| n.def.as_ref());
    // Do not merge a same-organ stop's full closure across spoken English /ð/ (*at the*): /t/'s
    // alveolar seal (TtY 9.68) would override /ð/'s dental slit (8.5) and crush /ð/ to silence.
    // A cross-word geminate coda is only ~36 ms after coalescence ("not too"). That caps
    // `stop_closure_delay` at `dur - 30 ms`, and `oral_gestures_into` would then end the
    // seal at `closure + 10 ms` if the hold stopped on this segment. Extending through the
    // next stop overlaps its early closure (tip 31 ms, lips 22 ms, dorsum 24 ms), which
    // is longer than the release lead (20 / 19 / 34 ms), so the tract stays shut across
    // the boundary and opens on the second release.
    if spoken && next.is_some_and(|n| n.manner == Manner::Stop && !(english_speech && n.ipa == "ð") && closing_organ(n.place) == closing_organ(def.place)) {
        return times[i + 1].t1;
    }
    // Spoken English /p # ð/ (*Help the*): oral_gestures_into releases lips 19 ms early, which
    // opens a voiceless labial burst into /ð/; holding to `t1 + 0.019` places the release at `t1`.
    if spoken && english_speech && def.place == "bilabial" && def.voicing == Voicing::Voiceless && next.is_some_and(|n| n.ipa == "ð") {
        return t1 + 0.019;
    }
    // Nasal plosion (*bad news*, *stop me*): oral articulators stay sealed across the word
    // boundary while the velum drops. Same-word /tn/ (*partner*) keeps its own release.
    // The same `times[i + 1].t1` hold as a geminate stop, so a short coda does not open
    // before the nasal's closure (its lead is the same articulator class).
    if reading_english && segs[i].word_end && next.is_some_and(|n| n.manner == Manner::Nasal && closing_organ(n.place) == closing_organ(def.place)) {
        return times[i + 1].t1;
    }
    // Tip stop into a tip affricate (*fed chopped*): the tip was still sliding onto
    // the affricate's place as the closure started, so the first 20 ms hissed
    // (male −71 dB at 2–8 kHz, against −96 dB in *chicken*). Let the stop go 40 ms
    // early: the slide finishes inside the voiced stop and /tʃ/ starts sealed.
    if next.is_some_and(|d| {
        d.manner == Manner::Affricate && d.dominant.contains(&ArticKey::TtY) && def.dominant.contains(&ArticKey::TtY)
    }) {
        return js_max(closure_at + 0.02, t1 - 0.040);
    }
    if spoken && next.is_some_and(|n| homorganic_stop_fricative(def, n)) {
        // /n t s/ ("paints"): keep more of the /t/ seal so the release is a stop burst, not an
        // affricate that reads as /tʃ/ (*pinches*).
        let after_nasal = english_speech
            && i > 0
            && !segs[i - 1].word_end
            && segs[i - 1].def.as_ref().is_some_and(|d| d.manner == Manner::Nasal);
        let lead = if after_nasal { 0.012 } else { HOMORGANIC_FRIC_LEAD };
        let b = t1 - lead;
        return if b >= closure_at + 0.02 { b } else { t1 };
    }
    t1
}

fn closing_organ(place: &str) -> u8 {
    match place {
        "bilabial" | "labiodental" => 0,
        "velar" | "uvular" | "palatal" => 2,
        _ => 1,
    }
}

/// Whether stop `i` closes in front of a still-held oral closure (/p/ after /d/ or /n/, /t/ after /k/; experiment 111).
fn closes_ahead_of_held_closure(segs: &[Seg], i: usize) -> bool {
    let (Some(def), Some(prev)) = (segs[i].def.as_ref(), i.checked_sub(1).and_then(|j| segs[j].def.as_ref())) else { return false };
    def.manner == Manner::Stop && matches!(prev.manner, Manner::Stop | Manner::Nasal) && closing_organ(def.place) < closing_organ(prev.place)
}

/// Whether a closure at `front` lies in front of one at `back`.
fn closes_in_front(front: &str, back: &str) -> bool {
    matches!((place_rank(front), place_rank(back)), (Some(f), Some(b)) if f < b)
}

/// Ramps of a given pitch (a sung note's) on a segment `dur` long: 60 ms, but at most half the
/// segment. A ramp-in starts before the segment, so in a fast run a full 60 ms would pull the
/// previous vowel off its note for most of its length.
fn pitch_ramp(dur: f64) -> f64 {
    js_min(0.06, js_max(0.008, 0.5 * dur))
}

/// Oral gestures for one consonant constriction held acoustically from `a` to `b` (closure to
/// release): a dominant gesture on the consonant's own articulators and a weak one on the rest.
/// Movement latencies are compensated so that contact and the acoustic release land about on a and
/// b. The closure is heard earlier than contact: see `nasal_closure_delay`, `stop_closure_delay`.
pub fn oral_gestures(def: &PhonemeDef, tg: &ArticPatch, a: f64, b: f64, speed: f64, label: &str) -> Vec<Gesture> {
    let mut out = Vec::with_capacity(4);
    oral_gestures_into(def, tg, a, b, speed, label, &mut out);
    out
}

/// [`oral_gestures`], appended to `out` (at most four gestures; no allocation when `out` has
/// room for them).
pub fn oral_gestures_into(def: &PhonemeDef, tg: &ArticPatch, a: f64, b: f64, speed: f64, label: &str, out: &mut Vec<Gesture>) {
    let mut dom = ArticPatch::default();
    let mut sec = ArticPatch::default();
    for (k, v) in tg.iter() {
        if def.dominant.contains(&k) {
            dom.set(k, v);
        } else {
            sec.set(k, v);
        }
    }
    let is = |k: &ArticKey, a: ArticKey, b: ArticKey, c: ArticKey| *k == a || *k == b || *k == c;
    // the dorsum is heavy: its releases are slower than tip and lip releases
    let body_only = def.dominant.iter().all(|k| is(k, ArticKey::TbX, ArticKey::TbY, ArticKey::Root));
    let sp = if body_only { 1.0 + (speed - 1.0) * 0.35 } else { speed };
    // articulators need ~10–15 ms to climb out of the overshoot (contact) target, so the
    // gesture releases early and the acoustic release lands on the planned boundary:
    // measured movement latencies (closure lag / release lag) per articulator class
    // A glide's narrowing lags the same way (experiments 25 and 38).
    let glide = def.manner == Manner::Approximant && !def.dominant.contains(&ArticKey::TtX);
    let closing = glide || matches!(def.manner, Manner::Stop | Manner::Nasal | Manner::Affricate);
    let lips_only = def.dominant.iter().all(|k| *k == ArticKey::LipAp || *k == ArticKey::Labiodental);
    let lead = if closing { if body_only { 0.034 } else if lips_only { LIP_RELEASE_LEAD } else { 0.02 } } else { 0.0 };
    // a consonant must own its constriction articulators (Task-Dynamics style): at strength 40
    // the overlapping vowel contributes ~2 %, so closures seal instead of being diluted
    let early = if closing { if body_only { 0.024 } else if lips_only { 0.022 } else { 0.031 } } else { 0.008 };
    if !dom.is_empty() {
        out.push(Gesture::new(a - early, js_max(a + 0.01, b - lead), 0.03, if body_only { 0.03 } else { 0.018 }, 40.0, artic_targets(&dom)).speed(sp).release_hold(0.045).label(label));
    }
    // alveolars front the tongue body during the closure (the alveolar F2 locus, ~1.8 kHz)
    let alveolar = def.place == "alveolar" && tg.get(ArticKey::TbX).is_none() && matches!(def.manner, Manner::Stop | Manner::Nasal | Manner::Fricative | Manner::Affricate | Manner::Tap);
    if alveolar {
        out.push(Gesture::new(a, b, 0.05, 0.05, 1.2, Targets::default().with(ArticKey::TbX, 3.2).with(ArticKey::TbY, 7.4)).label(label));
    }
    if !sec.is_empty() {
        // a velar's front–back place follows the vowel (fronted /k/ in "key", backed in "caw"):
        // its own tbX only weakly, so the F2 locus moves with the vowel as in natural speech
        let place = if body_only { sec.get(ArticKey::TbX) } else { None };
        if place.is_some() {
            sec.values[ArticKey::TbX.index()] = None;
        }
        if !sec.is_empty() {
            out.push(Gesture::new(a, b, 0.05, 0.05, 2.2, artic_targets(&sec)).label(label));
        }
        if let Some(x) = place {
            out.push(Gesture::new(a, b, 0.05, 0.05, 0.25, one(ArticKey::TbX, x)).label(label));
        }
    }
}

/// One phrase of [`plan_phrases`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhraseInput {
    pub segments: Vec<Segment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intonation: Option<Intonation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause: Option<f64>,
}

fn intonation_is_medial(tone: Option<Intonation>) -> bool {
    matches!(tone, Some(Intonation::Continuation | Intonation::Flat))
}

fn primary_vowel_count(segs: &[Segment], body: crate::anatomy::human::BodyMix) -> usize {
    segs.iter().filter(|s| s.stress == Some(1) && s.pitch_role != 4 && is_vowel(&s.ipa, body)).count()
}

/// In a short English phrase juncture the next piece normally spends this long preparing its breath.
const SHORT_JUNCTURE_LEAD: f64 = 0.040;

/// At a light English /k | ɹV/ juncture the upcoming rhotic already shapes the
/// tract during the breath lead. An added full rhotic hold delays the vowel.
fn rhotic_shares_juncture_lead(left: Option<&PhraseInput>, right: &PhraseInput, o: &PlanOptions) -> bool {
    let Some(left) = left else { return false };
    let [r, vowel, ..] = right.segments.as_slice() else { return false };
    o.english_speech && !o.ipa_input && o.sung != Some(true) && o.open_end != Some(true)
        && o.dur_scale.is_none() && !o.phone_len.as_ref().is_some_and(|m| m.contains_key("ɹ"))
        && left.intonation == Some(Intonation::Flat) && left.pause == Some(0.0)
        && left.segments.last().is_some_and(|s| s.ipa == "k" && s.word_end == Some(true) && s.dur.is_none() && s.length.is_none())
        && r.ipa == "ɹ" && r.dur.is_none() && r.length.is_none() && r.f0.is_none()
        && is_vowel(&vowel.ipa, o.body)
}

/// At an automatic /t | t/ cut the next breath can start preparing during the preceding closure.
/// Keep both segment durations and the second stop's complete breath-to-release sequence.
fn gap_after_phrase(p: &PhraseInput, next: Option<&PhraseInput>, timing: Timing, o: &PlanOptions) -> f64 {
    let pause = p.pause.unwrap_or(0.25);
    if o.english_speech
        && !o.ipa_input
        && o.sung != Some(true)
        && o.open_end != Some(true)
        && o.body.body().open_phase >= 0.02
        && p.intonation == Some(Intonation::Flat)
        && pause > 0.045
        && pause <= 0.145
        && p.segments.last().is_some_and(|s| is_vowel(&s.ipa, o.body))
        && next.and_then(|n| n.segments.first()).is_some_and(|s| matches!(base_of(&s.ipa), "s" | "ʃ" | "f" | "θ"))
    {
        // A female vowel -> voiceless-fricative Flat juncture ("view | stunned") has no vowel
        // hiatus; trimming the 140 ms + 40 ms lead down to a 15 ms transition keeps connected airflow seamless.
        return -0.025;
    }
    if o.english_speech
        && !o.ipa_input
        && o.sung != Some(true)
        && o.open_end != Some(true)
        && o.body.body().open_phase >= 0.02
        && p.intonation == Some(Intonation::Flat)
        && pause == 0.0
        && p.segments.last().is_some_and(|s| matches!(base_of(&s.ipa), "z" | "s" | "v" | "n" | "l" | "ɫ" | "m" | "ɹ"))
        && next.and_then(|n| n.segments.first()).is_some_and(|s| matches!(base_of(&s.ipa), "h" | "s" | "ʃ" | "f" | "θ" | "v" | "ð"))
    {
        // A female consonant -> fricative/h Flat juncture ("poodles | have") keeps a smooth 18 ms
        // connected flow instead of dropping to a 40 ms dead silence hole.
        return -0.022;
    }
    if !o.english_speech || o.sung == Some(true) || o.open_end == Some(true) || p.intonation != Some(Intonation::Flat) || pause != 0.0 {
        return pause;
    }
    let plain_t = |s: &Segment| {
        s.ipa == "t" && s.dur.is_none() && s.length.is_none() && s.f0.is_none()
            && s.vot.is_none() && s.aspirated.is_none() && !s.short_ramp.unwrap_or(false)
            && !s.breathy.unwrap_or(false) && !s.palatalized.unwrap_or(false)
            && !s.nasalized.unwrap_or(false) && s.glide.is_none()
    };
    let t_timing_override = o.vot.is_some()
        || o.phone_len.as_ref().is_some_and(|m| m.contains_key("t"))
        || o.phone_overlap.as_ref().is_some_and(|m| m.contains_key("t"));
    if !t_timing_override
        && p.segments.last().is_some_and(|s| s.word_end == Some(true) && plain_t(s))
        && next.and_then(|p| p.segments.first()).is_some_and(plain_t)
    {
        return -SHORT_JUNCTURE_LEAD.min(timing.last.1 - timing.last.0);
    }
    pause
}

/// Plan consecutive phrases (each with its own breath group and intonation) from t0.
/// `o.intonation` is ignored (each phrase brings its own). A spoken-English [`Intonation::Flat`]
/// phrase is a soft juncture: it shares one declination and one downstep with the phrase that
/// follows, and does not take a continuation rise or a nuclear fall.
pub fn plan_phrases(phrases: &[PhraseInput], o: &PlanOptions) -> Plan {
    let linked = o.english_speech && phrases.iter().any(|p| p.intonation == Some(Intonation::Flat));
    let share_r_lead = |i: usize| rhotic_shares_juncture_lead(i.checked_sub(1).map(|j| &phrases[j]), &phrases[i], o);
    let mut durations = Vec::new();
    let mut starts = Vec::new();
    if linked {
        let mut t = o.t0;
        for (i, p) in phrases.iter().enumerate() {
            let tone = p.intonation.unwrap_or(Intonation::Statement);
            let preview = plan_utterance_into(&p.segments, &PlanOptions { t0: 0.0, intonation: Some(tone), onset_reset: false, ..o.clone() }, None, share_r_lead(i));
            starts.push(t);
            durations.push(preview.end);
            t += preview.end + gap_after_phrase(p, phrases.get(i + 1), preview, o);
        }
    }
    let chain_of = |i: usize| -> Option<(usize, usize)> {
        if !linked {
            return None;
        }
        let mut a = i;
        while a > 0 && phrases[a - 1].intonation == Some(Intonation::Flat) {
            a -= 1;
        }
        let mut b = i;
        while phrases[b].intonation == Some(Intonation::Flat) && b + 1 < phrases.len() {
            b += 1;
        }
        (b > a).then_some((a, b))
    };
    let mut all = Plan { gestures: Vec::new(), segments: Vec::new(), end: o.t0, src_spans: Vec::new(), cavity_spans: Vec::new() };
    let mut t = o.t0;
    let mut chain_origin = t;
    let mut reset = false;
    let mut prev_gap = 1.0;
    for (i, p) in phrases.iter().enumerate() {
        let tone = p.intonation.unwrap_or(Intonation::Statement);
        let mut opts = PlanOptions { t0: t, intonation: Some(tone), onset_reset: reset && o.english_speech, ..o.clone() };
        if let Some((a, b)) = chain_of(i) {
            // The preview estimates the pitch span. Anchor each new chain to the
            // emitted timeline so earlier juncture leads cannot advance its origin.
            if i == a {
                chain_origin = t;
            }
            let span = (starts[b] + durations[b] - starts[a]).max(0.2);
            let mut k0 = 0usize;
            for phrase in phrases.iter().take(i).skip(a) {
                k0 += primary_vowel_count(&phrase.segments, o.body);
            }
            opts.decl_origin = Some(chain_origin);
            opts.decl_span = Some(span);
            opts.primary_k0 = k0;
            opts.medial_phrase = i < b;
            opts.question_chain = phrases[b].intonation == Some(Intonation::Question);
            opts.onset_reset = false;
        }
        if i > 0 && phrases[i - 1].intonation == Some(Intonation::Flat) && prev_gap < 0.05 {
            opts.short_juncture = true;
        }
        let timing = plan_utterance_into(&p.segments, &opts, Some(&mut all), share_r_lead(i));
        let gap = gap_after_phrase(p, phrases.get(i + 1), timing, o);
        t = timing.end + gap;
        prev_gap = gap;
        all.end = timing.end;
        reset = tone == Intonation::Continuation;
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v6_event_plan_expands_only_spoken_english_g() {
        let plan = |ipa: &str, opts: &PlanOptions| plan_utterance(&[Segment::new(ipa), Segment::new("ɑ")], opts);
        let legacy = PlanOptions { english_speech: true, t0: 0.05, ..Default::default() };
        let enabled = PlanOptions { v6_event_plan: true, ..legacy.clone() };
        let old = plan("g", &legacy);
        let new = plan("g", &enabled);
        let seal = |p: &Plan| p.gestures.iter().filter(|g| g.label_str() == "g")
            .find_map(|g| g.targets.get(ArticKey::TbY)).unwrap();
        assert!((seal(&new) - seal(&old) - 0.08).abs() < 1e-10);
        assert!(seal(&new) <= 8.85);
        assert!(!old.gestures.iter().any(|g| g.label_str() == "g-expand"));
        let expand = new.gestures.iter().find(|g| g.label_str() == "g-expand").unwrap();
        assert_eq!(expand.targets.get(ArticKey::Larynx), Some(-0.10));
        assert!(expand.t1 > expand.t0);
        // Unset target slots contain NaN, so compare the serialized plans.
        let encoded = |ipa: &str, opts: &PlanOptions| serde_json::to_vec(&plan(ipa, opts)).unwrap();
        assert_eq!(encoded("k", &legacy), encoded("k", &enabled));
        for opts in [
            PlanOptions { sung: Some(true), ..legacy.clone() },
            PlanOptions { english_speech: false, ..legacy },
        ] {
            assert_eq!(encoded("g", &opts), encoded("g", &PlanOptions { v6_event_plan: true, ..opts.clone() }));
        }
    }
}
