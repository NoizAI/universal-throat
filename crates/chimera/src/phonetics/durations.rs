//! Segment durations by the Klatt (1979) / MITalk rules (Allen, Hunnicutt & Klatt 1987, ch. 9):
//!   DUR = MIN + (INH − MIN) · PRCNT
//! with PRCNT the product of context factors: phrase-final lengthening, non-final shortening,
//! non-word-final and polysyllabic shortening, unstressed shortening (MIN halved), the vowel
//! length cue of the following consonant (bat/bad), cluster shortening, and aspiration. A vowel and
//! the /ɹ/ after it in its syllable share the span Klatt gives the nucleus.
//! Inherent / minimum durations (ms) per phoneme follow Klatt's table.

use super::Segment;
use super::inventory::Manner;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Floor (ms) for an English unstressed vowel between a voiceless stop or affricate and
/// the next stop or affricate. The release and early closure both cut into the nucleus.
const BETWEEN_STOPS_MIN_MS: f64 = 100.0;
/// Spoken-English unstressed vowels (experiment 233). Klatt's `min × 0.5` and `p × 0.7`
/// left the mean at 79 ms against TSP's 50 ms; below the voiceless-stop floor these
/// factors pull schwa toward ~45 ms pre-rate without touching the 100 ms between-stop nucleus.
const EN_UNSTRESSED_MIN: f64 = 0.46;
const EN_UNSTRESSED_P: f64 = 0.64;
/// Extra factor on a word whose vowels are all unstressed (function words: "on", "the", "is").
/// Kept near 1: crushing function words below ~50 ms is what Whisper deletes.
const EN_FUNCTION_P: f64 = 0.90;
/// Phrase-final lengthening when the coda contains a voiceless obstruent. Klatt's 1.4×
/// on top of rate 0.86 made "planks" /æ/ ~300 ms; open and voiced codas keep 1.4.
const EN_FORTIS_PHRASE: f64 = 1.22;
/// Pre-fortis clipping a nasal or liquid had hidden ("planks", "belts").
const EN_SONORANT_FORTIS: f64 = 0.72;
/// Slight nuclear / focus lengthening, for stress-timed nPVI. Fortis phrase-finals are capped after.
const EN_NUCLEAR: f64 = 1.04;
/// Cap (ms, before rate) on a phrase-final vowel closed by a voiceless obstruent.
/// 170 ms still halves the 300 ms monsters without turning "chalk" into a reduced vowel.
const EN_FORTIS_CAP_MS: f64 = 170.0;
/// Unstressed tense /i/ ("every") stays audible; lax /ɪ/ and schwa do not use this.
const EN_TENSE_I_FLOOR_MS: f64 = 66.0;
/// Anti-swallow floor (ms, before rate) for an unstressed vowel that is not between stops.
const EN_UNSTRESSED_FLOOR_MS: f64 = 50.0;
/// Phrase-final lengthening on a Flat internal cut. 1.40 is Klatt's clause-final
/// factor (no change). 1.0 is what track 1 tried; it swallowed "canoe" / "served".
const FLAT_PRE_CUT_LEN: f64 = 1.40;

/// Pre-rate cap (ms) on a phrase-final spoken-English diphthong before a voiceless
/// stop. Klatt's 0.7 leaves "coat" at 276 ms and "lake" at 218 ms, inside the
/// voiced-coda range. Medial codas are not capped: shortening "colt" dropped the
/// /t/, and an unreleased medial /t/ needs a burst rather than a shorter vowel.
const DIPHTHONG_FORTIS_FINAL_CAP_MS: f64 = 140.0;
/// Floor (ms, pre-rate) for a same-word schwa after a voiceless stop. A 55–63 ms
/// schwa leaves the male voice only two glottal cycles once aspiration has taken its
/// onset ("canoe" → "glue"). Scoped strictly to /ə/ (not /ɪ ɚ/ in "chicken", "purple",
/// "catches") so natural reduced vowels stay short.
const SHORT_SCHWA_AFTER_FORTIS_MS: f64 = 80.0;

fn is_diphthong(ipa: &str) -> bool {
    let b = super::english::base_of(ipa);
    matches!(b, "aɪ" | "aʊ" | "ɔɪ" | "eɪ" | "oʊ")
}

/// Klatt's inherent / minimum durations (ms).
fn table(ipa: &str) -> Option<(f64, f64)> {
    Some(match ipa {
        // vowels
        "i" => (155.0, 55.0),
        "ɪ" => (135.0, 40.0),
        "e" => (190.0, 70.0),
        "eɪ" => (190.0, 70.0),
        "ɛ" => (150.0, 70.0),
        "æ" => (230.0, 80.0),
        // Finnish open front ä (vowel_data.rs): as long as æ
        "æ̞" => (230.0, 80.0),
        "a" => (230.0, 80.0),
        "ɑ" | "ɑ̠" => (240.0, 100.0),
        "ɒ" => (240.0, 100.0),
        "ɔ" => (240.0, 100.0),
        "o" => (220.0, 80.0),
        "oʊ" => (220.0, 80.0),
        "ʊ" => (160.0, 60.0),
        // Mandarin's ʊ and ao (vowel_data.rs): as long as ʊ and aʊ
        "ʊ̠" => (160.0, 60.0),
        "aʊ̠" => (240.0, 100.0),
        "u" => (210.0, 70.0),
        // Mandarin's back u and Finnish's close back u (vowel_data.rs): as long as u
        "u̠" | "u̝" => (210.0, 70.0),
        "ʌ" => (140.0, 60.0),
        "ə" => (120.0, 60.0),
        "ɚ" => (180.0, 80.0),
        "ɝ" => (180.0, 80.0),
        // aɪ was 250/150: at rate 0.88 the synth spans ~215 ms vs TSP ~120–150, with most of
        // that a held [a]. 180/100 aims nearer the speakers; falling-share and glide ramps in the
        // planner finish the continuous F2 (experiment 136).
        "aɪ" => (180.0, 100.0),
        "aʊ" => (240.0, 100.0),
        "ɔɪ" => (280.0, 150.0),
        "ɨ" => (110.0, 40.0),
        // Turkish vowels outside Klatt's table, by their nearest English kin: /y/ high like /i/,
        // /ø/ mid like /e/, /ɯ/ high and short like /ɪ/ (without them they fell back to 80 ms
        // inherent, and an unstressed /ɯ/ inside a word lasted ~40 ms)
        "y" => (155.0, 55.0),
        "ø" => (190.0, 70.0),
        "ɯ" => (135.0, 40.0),
        // Finnish diphthongs (shared duration before `plan_timed` splits them 55/45 in speech)
        "ie" | "ʊɔ" | "yœ" | "ɑ̠i" | "ɑ̠u̝" | "oi" | "ou̝" | "æ̞i" | "œi" | "u̝i" | "yi" | "æ̞y" | "œy" | "eu̝" | "iu̝" | "ey" | "iy" => (230.0, 120.0),
        // consonants
        "p" => (85.0, 50.0),
        // ×1.25 on Klatt's (75, 50): with a shorter VOT the hold was reading short (experiment 109)
        "t" => (93.75, 62.5),
        "t̪" => (75.0, 50.0),
        "k" => (80.0, 60.0),
        "b" => (85.0, 60.0),
        "d" => (75.0, 50.0),
        "g" => (80.0, 60.0),
        "ʔ" => (40.0, 30.0),
        // not Klatt's 70/50 and 50/30, which can't hold a closure and its frication (his /t/ alone is 75):
        // the TSP speakers' phones, /tʃ/ 125-140 ms and /dʒ/ 100-110, with Klatt's ratios of minimum to inherent.
        // The rules below shorten an inherent /tʃ/ of 125 to 120 / 110 ms where the speakers' is 140 / 130 (experiment 37).
        "tʃ" => (145.0, 102.0),
        "dʒ" => (100.0, 60.0),
        "f" => (100.0, 80.0),
        // ×1.40 of Klatt's 60/40: spoken /v/ was short for the recogniser (hill-climb log, experiment 113)
        "v" => (84.0, 56.0),
        // ×1.35 of Klatt's 90/60: synth /θ/ was ~88 ms vs TSP path's ~150 (experiment 144)
        "θ" => (121.5, 81.0),
        "ð" => (50.0, 30.0),
        "s" => (105.0, 60.0),
        "z" => (75.0, 40.0),
        "ʃ" => (105.0, 80.0),
        "ʒ" => (70.0, 40.0),
        "h" => (80.0, 20.0),
        "m" => (70.0, 60.0),
        "n" => (60.0, 50.0),
        "ŋ" => (95.0, 45.0),
        "l" => (80.0, 40.0),
        "l̪" => (80.0, 45.0),
        "ɫ" => (80.0, 40.0),
        "ɹ" => (80.0, 30.0),
        "w" => (80.0, 60.0),
        "j" => (80.0, 40.0),
        // ×0.70 on (20, 20): a shorter, lighter tap (planner TAP_CONTACT_DROP) reads less like /d/ (experiment 109)
        "ɾ" => (14.0, 14.0),
        _ => return None,
    })
}

/// The next word begins with /ɹ/ ("her round", "for real").
fn next_word_starts_with_r(i: usize, n: usize, word: &[usize], segs: &[super::Segment]) -> bool {
    let w = word[i];
    let mut k = i + 1;
    while k < n && word[k] == w {
        k += 1;
    }
    k < n && super::english::base_of(&segs[k].ipa) == "ɹ"
}

/// The least left of a vowel in a vowel + /ɹ/ nucleus (s): Klatt's shortest vowel minimum, /ɪ/'s.
const NUCLEUS_VOWEL_MIN: f64 = 0.04;
/// Unstressed /ɚ/ before a same-word onset /ɹ/ ("every", "memory"): the coda-style subtract
/// otherwise floors at [`NUCLEUS_VOWEL_MIN`] (~46 ms after rate 0.86) while /ɹ/ stays ~84 ms and
/// /i/ ~148 ms, so the rhotic never establishes then releases — ear/HuBERT collapse to *ever*
/// (`EH V ER IY`). Keep a short but audible rhotic nucleus (pre-rate).
const PREVOCALIC_ER_MIN: f64 = 0.075;
/// Cap on that onset /ɹ/ hold (s) so the tip can let go into a clear non-rhotic /i/.
const PREVOCALIC_R_MAX: f64 = 0.058;

/// Klatt's inherent and minimum duration (ms) of a phoneme, if the table has it.
/// A phone with no row takes its base's (`english::base_of`), so an English variant lasts
/// as long as the shared vowel. A phone that has its own row (Mandarin's u̠, Finnish's ɑ̠) keeps it.
pub fn inherent_ms(ipa: &str) -> Option<(f64, f64)> {
    if let Some(d) = table(ipa) {
        return Some(d);
    }
    let base = super::english::base_of(ipa);
    // English's open schwa is a variant of ɐ standing in for ə, so it takes ə's length.
    if base == "ɐ" && ipa != "ɐ" {
        return table("ə");
    }
    if base != ipa { table(base) } else { None }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SegInfo {
    pub vowel: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manner: Option<Manner>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voiced: Option<bool>,
    /// fallback inherent duration (s) for phonemes outside the table
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dur: Option<f64>,
}

/// Replacements for three of Klatt's context factors. Unset keeps the factor written below
/// (phrase-final 1.4, unstressed 0.7, a voiceless stop after a vowel 0.7).
#[derive(Clone, Copy, Debug, Default)]
pub struct KlattScale {
    pub phrase_final: Option<f64>,
    pub unstressed: Option<f64>,
    pub voiceless_coda: Option<f64>,
}

/// Durations (s) for one phrase of segments (explicit `dur` values are kept).
pub fn klatt_durations(segs: &[Segment], info: impl Fn(&Segment) -> SegInfo) -> Vec<f64> {
    speech_durations(segs, info, false, KlattScale::default(), true, false)
}

/// Same-word coda contains a voiceless stop, affricate, or fricative ("planks", "truck", "dish").
fn coda_has_voiceless_obstruent(i: usize, n: usize, word: &[usize], inf: &[SegInfo]) -> bool {
    let mut k = i + 1;
    let mut fortis = false;
    let mut any = false;
    while k < n && word[k] == word[i] && !inf[k].vowel {
        any = true;
        let obs = matches!(inf[k].manner, Some(Manner::Stop | Manner::Affricate | Manner::Fricative));
        if obs && inf[k].voiced == Some(false) {
            fortis = true;
        }
        k += 1;
    }
    any && fortis
}

pub(super) fn speech_durations(segs: &[Segment], info: impl Fn(&Segment) -> SegInfo, english_speech: bool, scale: KlattScale, lengthen_final: bool, reading_english: bool) -> Vec<f64> {
    let n = segs.len();
    let inf: Vec<SegInfo> = segs.iter().map(info).collect();
    // words: index ranges split after wordEnd
    let mut word = vec![0usize; n];
    let mut word_start: Vec<usize> = Vec::new();
    for i in 0..n {
        if i == 0 || segs[i - 1].word_end == Some(true) {
            word_start.push(i);
        }
        word[i] = word_start.len() - 1;
    }
    let mut vowels_in_word: BTreeMap<usize, usize> = BTreeMap::new();
    for i in 0..n {
        if inf[i].vowel {
            *vowels_in_word.entry(word[i]).or_insert(0) += 1;
        }
    }
    let mut last_vowel: isize = -1;
    let mut last_primary: isize = -1;
    let mut word_has_stress = vec![false; word_start.len()];
    for i in 0..n {
        if inf[i].vowel {
            last_vowel = i as isize;
            if segs[i].stress.unwrap_or(0) > 0 {
                word_has_stress[word[i]] = true;
            }
            if segs[i].stress == Some(1) {
                last_primary = i as isize;
            }
        }
    }

    let connected_en = english_speech && word_start.len() > 1;
    let has_en_variant = (0..n).any(|i| inf[i].vowel && super::english::base_of(&segs[i].ipa) != segs[i].ipa);
    let reading_rhythm = connected_en && reading_english && has_en_variant;

    let mut durs: Vec<f64> = segs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if let Some(d) = s.dur {
                return d;
            }
            let fallback = inf[i].dur.unwrap_or(0.08);
            // inherent_ms, not table: a listed variant has no row of its own.
            let (mut inh0, min0) = inherent_ms(&s.ipa).unwrap_or((1000.0 * fallback, 600.0 * fallback));
            // Spoken English stressed monophthong /ɪ/ (not before same-word coda /ɹ/):
            // Klatt's 135 ms inherent stretched by rate 0.86 reaches 155–201 ms on monosyllables
            // and phrase-final words ("ship", "chin", "milk", "hill"), overlapping tense /eɪ/
            // (~173 ms) vs real TSP /ɪ/ (60–70 ms median). Lowering inherent to 105 ms while
            // keeping min=40 ms trims overstretched nuclei without crushing short polysyllabic
            // tokens ("fixes", "pitcher"), unstressed /ɪ/ ("is", "in"), or /ɪɹ/ ("clear").
            if english_speech && s.ipa == "ɪ\u{0320}" && s.stress.unwrap_or(0) > 0 {
                let is_coda_r = i + 1 < n
                    && word[i + 1] == word[i]
                    && segs[i + 1].ipa == "ɹ"
                    && (i + 2 >= n || word[i + 2] != word[i + 1] || !inf[i + 2].vowel);
                if !is_coda_r {
                    inh0 = 105.0;
                }
            }
            let (inh, mut min, mut p) = (inh0, min0, 1.0f64);
            if inf[i].vowel {
                let stress = s.stress.unwrap_or(0);
                let final_syl = i as isize == last_vowel;
                let mut word_final_syl = true;
                let mut k = i + 1;
                while k < n && word[k] == word[i] {
                    if inf[k].vowel {
                        word_final_syl = false;
                    }
                    k += 1;
                }
                // Connected-speech English rhythm rules (experiment 233) apply to multi-word
                // phrases, leaving isolated single-word citation forms ("ˈhɛloʊ", "clear", "boy")
                // on Klatt's base durations. Reading English scopes `between_vl` to the same
                // stressed word so function words across a word boundary ("like it", "to take")
                // are not inflated to 100 ms, while citation words and plain `raw_ipa` stay put.
                let between_vl = english_speech
                    && stress == 0
                    && i > 0
                    && matches!(inf[i - 1].manner, Some(Manner::Stop | Manner::Affricate))
                    && inf[i - 1].voiced != Some(true)
                    && inf.get(i + 1).is_some_and(|nx| matches!(nx.manner, Some(Manner::Stop | Manner::Affricate)))
                    && (!reading_rhythm || (word[i - 1] == word[i] && word[i + 1] == word[i] && word_has_stress[word[i]]));
                let fortis_closed = connected_en && coda_has_voiceless_obstruent(i, n, &word, &inf);
                // Word-final /ɝ ə/ before a word-initial /ɹ/ ("her round"): the connected
                // unstressed factors took this nucleus 115 → 100 ms and Whisper lost the link.
                // Keep Klatt's unstressed factors here. Other unstressed vowels still compress.
                let link_rhotic = connected_en
                    && word_final_syl
                    && next_word_starts_with_r(i, n, &word, segs)
                    && matches!(super::english::base_of(&s.ipa), "ɝ" | "ɚ" | "ə" | "ɐ");
                if final_syl {
                    // A Flat cut is not a clause boundary. Dropping all the way to the
                    // non-final 0.6 factor swallowed the pre-cut vowel; a milder factor
                    // keeps the word while shortening the pause budget.
                    let default_pf = if fortis_closed {
                        EN_FORTIS_PHRASE
                    } else if lengthen_final {
                        1.4
                    } else {
                        FLAT_PRE_CUT_LEN
                    };
                    p *= scale.phrase_final.unwrap_or(default_pf); // clause-final lengthening
                } else {
                    p *= 0.6; // non-phrase-final shortening
                }
                if !word_final_syl {
                    p *= 0.85; // non-word-final shortening
                }
                if vowels_in_word.get(&word[i]).copied().unwrap_or(1) > 1 {
                    p *= 0.8; // polysyllabic shortening
                }
                if stress == 0 {
                    if connected_en && !between_vl && !link_rhotic && !(is_diphthong(&s.ipa) && word_has_stress[word[i]]) {
                        min *= EN_UNSTRESSED_MIN;
                        p *= scale.unstressed.unwrap_or(EN_UNSTRESSED_P);
                        if !word_has_stress[word[i]] {
                            p *= EN_FUNCTION_P;
                        }
                    } else {
                        min *= 0.5; // unstressed: minimum halved, shortened
                        p *= scale.unstressed.unwrap_or(0.7);
                    }
                }
                // the following consonant (same word): voiced fricatives lengthen, voiceless stops shorten.
                // In spoken English, post-vocalic coda conditioning looks through a same-word coda /ɹ/
                // ("port" vs "poured", "short" vs "board", "storm", "corn", "warm").
                let nx_idx = if english_speech
                    && i + 2 < n
                    && word[i + 1] == word[i]
                    && word[i + 2] == word[i]
                    && segs[i + 1].ipa == "ɹ"
                    && !inf[i + 2].vowel
                {
                    i + 2
                } else {
                    i + 1
                };
                let nx = if nx_idx < n && word[nx_idx] == word[i] && !inf[nx_idx].vowel { Some(inf[nx_idx]) } else { None };
                let mut fortis_stop = false;
                if let Some(nx) = nx {
                    let voiced = nx.voiced == Some(true);
                    let mut f = 1.0;
                    if nx.manner == Some(Manner::Fricative) {
                        f = if voiced { 1.6 } else { 1.0 };
                    } else if nx.manner == Some(Manner::Stop) || nx.manner == Some(Manner::Affricate) {
                        f = if voiced { 1.2 } else { scale.voiceless_coda.unwrap_or(0.7) };
                        fortis_stop = !voiced;
                    } else if nx.manner == Some(Manner::Nasal) {
                        f = 0.85;
                    }
                    p *= if final_syl { f } else { 0.7 + 0.3 * f };
                    // A nasal or liquid before a voiceless obstruent ("planks") never saw Klatt's
                    // pre-fortis factor, so the vowel kept nearly its full inherent length.
                    if fortis_closed
                        && final_syl
                        && !matches!(nx.manner, Some(Manner::Stop | Manner::Affricate | Manner::Fricative))
                    {
                        p *= EN_SONORANT_FORTIS;
                    }
                }
                // vowel next to vowel (same word when reading connected English: cross-word hiatus uses `ʔ` when stressed,
                // and must not crush an unstressed word-initial diphthong like "hardly ideal")
                if i + 1 < n && (!(connected_en && reading_english) || word[i + 1] == word[i]) && inf[i + 1].vowel {
                    p *= 1.2;
                }
                if i > 0 && (!(connected_en && reading_english) || word[i - 1] == word[i]) && inf[i - 1].vowel {
                    p *= 0.7;
                }
                let mut d = min + (inh - min) * p;
                // aspiration after a voiceless stop eats into a stressed vowel's onset: give it back
                let pv = if i > 0 { Some(inf[i - 1]) } else { None };
                if stress > 0 && pv.is_some_and(|pv| pv.manner == Some(Manner::Stop) && pv.voiced != Some(true)) {
                    d += 20.0;
                }
                if connected_en && stress > 0 && (s.pitch_role == 1 || i as isize == last_primary) {
                    d *= EN_NUCLEAR;
                }
                if connected_en && final_syl && fortis_closed {
                    d = d.min(EN_FORTIS_CAP_MS);
                }
                // Leave a short English nucleus room to voice between the preceding release
                // and the early closure of the next stop.
                if between_vl {
                    d = d.max(BETWEEN_STOPS_MIN_MS);
                } else if connected_en && stress == 0 {
                    d = d.max(EN_UNSTRESSED_FLOOR_MS);
                    if s.ipa.starts_with('i') {
                        d = d.max(EN_TENSE_I_FLOOR_MS);
                    }
                }
                // Phrase-final only. A medial cap shortened "wipe" until it was
                // heard as "let", and it never moved unreleased "coat before".
                if english_speech && fortis_stop && final_syl && is_diphthong(&s.ipa) {
                    d = d.min(DIPHTHONG_FORTIS_FINAL_CAP_MS);
                }
                // Pre-tonic /ə/ after a word-initial aspirated voiceless stop ("canoe",
                // "today", "police"): ~35 ms of VOT eats the schwa's onset, leaving only
                // ~2 male pitch cycles if reduced to ~60 ms ("canoe" → "glue"). Scoped to
                // word-initial stop + /ə/ before a later stressed syllable in the same word
                // so post-tonic syllabic reductions ("chicken", "gentle", "purple") and
                // monosyllabic function words ("to") keep their natural brevity.
                let word_initial_stop = i > 0 && i - 1 == word_start[word[i]];
                let has_later_stress = (i + 1..n)
                    .take_while(|&k| word[k] == word[i])
                    .any(|k| segs[k].stress.unwrap_or(0) > 0);
                if english_speech
                    && stress == 0
                    && word_initial_stop
                    && has_later_stress
                    && super::english::base_of(&s.ipa) == "ə"
                    && pv.is_some_and(|pv| pv.manner == Some(Manner::Stop) && pv.voiced != Some(true))
                    && d < SHORT_SCHWA_AFTER_FORTIS_MS
                {
                    d = SHORT_SCHWA_AFTER_FORTIS_MS;
                }
            if english_speech
                && reading_english
                && connected_en
                && s.ipa.starts_with('ɪ')
                && stress == 0
                && i > 0
                && word[i - 1] != word[i]
                && i + 1 < n
                && word[i + 1] == word[i]
                && inf[i + 1].manner == Some(Manner::Nasal)
                && s.dur.is_none()
                && s.length.is_none()
                && d < 66.0
            {
                d = 66.0;
            }
                return d / 1000.0;
            }
            // consonants
            let word_initial = i == word_start[word[i]];
            if i as isize > last_vowel && matches!(inf[i].manner, Some(Manner::Nasal | Manner::Lateral | Manner::Approximant)) {
                p *= 1.4;
            }
            if !word_initial {
                p *= 0.85;
            }
            let prev_c = i > 0 && !inf[i - 1].vowel;
            let next_c = i + 1 < n && !inf[i + 1].vowel;
            if prev_c && next_c {
                p *= 0.5;
            } else if prev_c || next_c {
                p *= 0.7;
            }
            // stop after a fricative ("path to", "ask to"): speakers' hold ~60 ms; synth ~96 ms
            // of near-silence ate the weak vowel (exp. 144).
            if i > 0 && inf[i].manner == Some(Manner::Stop) && inf[i - 1].manner == Some(Manner::Fricative) {
                p *= 0.65;
            }
            let mut d = min + (inh - min) * p;
            // A nasal and a stop at the same place share their oral closure.
            // The ordinary cluster factor barely shortens /m n/ because it
            // scales only the few milliseconds above their Klatt minima.
            if reading_english && i > 0 && i + 1 < n
                && word[i - 1] == word[i] && word[i] == word[i + 1] && word[i] + 1 < word_start.len()
                && inf[i - 1].vowel && segs[i - 1].stress == Some(1)
                && matches!((s.ipa.as_str(), segs[i + 1].ipa.as_str()),
                    ("m", "p" | "b") | ("n", "t" | "d") | ("ŋ", "k" | "ɡ" | "g"))
            {
                d *= 2.0 / 3.0;
            }
            if english_speech && s.ipa == "ʒ" && s.word_end == Some(true) {
                d *= 1.40;
            }
            // Spoken English word-medial intervocalic /ð/ (`slithered`) at Klatt's 50 ms base
            // (~54 ms at 0.86 rate) leaves the tongue tip short of the dental constriction;
            // keeping ~64 ms pre-rate lets the teeth slit form while leaving `the`/`this`/post-stop /ð/ untouched.
            if english_speech
                && reading_english
                && word_start.len() > 1
                && s.ipa == "ð"
                && i > 0
                && i + 1 < n
                && word[i - 1] == word[i]
                && word[i + 1] == word[i]
                && inf[i - 1].vowel
                && matches!(super::english::base_of(&segs[i - 1].ipa), "i" | "ɪ" | "u" | "ʊ")
                && inf[i + 1].vowel
                && s.dur.is_none()
                && s.length.is_none()
            {
                d = d.max(64.0);
            }
            // Cross-word /t/ after /ɔ/ before a reduced vowel (`thought about`): lighten stop hold
            // to match conversational boundary timing without relapping into /l/.
            if english_speech
                && reading_english
                && word_start.len() > 1
                && s.ipa == "t"
                && s.word_end == Some(true)
                && i > 0
                && i + 1 < n
                && super::english::base_of(&segs[i - 1].ipa) == "ɔ"
                && inf[i + 1].vowel
                && segs[i + 1].stress == Some(0)
                && s.dur.is_none()
                && s.length.is_none()
            {
                d *= 0.68;
            }
            // Word-final coda /z/ after a same-word sonorant (`conventions`, `textiles`) or
            // stop (`shepherds`, `dogs`, `jobs`) loses turbulence under cluster + weak-coda
            // compression; restore audible duration so plurals/possessives stay distinct.
            if english_speech
                && reading_english
                && connected_en
                && s.ipa == "z"
                && s.word_end == Some(true)
                && i > 0
                && word[i - 1] == word[i]
                && s.dur.is_none()
                && s.length.is_none()
            {
                if matches!(inf[i - 1].manner, Some(Manner::Nasal | Manner::Lateral | Manner::Approximant)) {
                    d *= 1.32;
                } else if inf[i - 1].manner == Some(Manner::Stop) {
                    d *= 1.25;
                }
            }
            // Word-initial /h/ before a primary-stressed vowel after a preceding schwa (`the heather`)
            // needs full aspiration span after lip unrounding so early rounded friction does not read
            // as /w/ (leaving unstressed `to his` untouched).
            if english_speech
                && reading_english
                && connected_en
                && matches!(s.ipa.as_str(), "h" | "ɦ")
                && i > 0
                && word[i - 1] != word[i]
                && super::english::base_of(&segs[i - 1].ipa) == "ə"
                && i + 1 < n
                && word[i + 1] == word[i]
                && segs[i + 1].stress == Some(1)
                && s.dur.is_none()
                && s.length.is_none()
            {
                d = d.max(105.0);
            }
            // Post-consonantal word-final voiced /d/ (`returned`, `turned`, `compared`, `found`,
            // `world`) lacks /t/'s 1.25x Klatt base and collapses under double-cluster compression,
            // erasing regular past-tense `-ed`; restore 1.25x while leaving voiceless /t/ untouched.
            if english_speech
                && reading_english
                && connected_en
                && s.ipa == "d"
                && s.word_end == Some(true)
                && i > 0
                && word[i - 1] == word[i]
                && !inf[i - 1].vowel
                && s.dur.is_none()
                && s.length.is_none()
            {
                d *= 1.25;
            }
            d / 1000.0
        })
        .collect();
    // Klatt transcribes a vowel and its /ɹ/ as one nucleus (/AR/ "bar", /OR/ "boar"...), where the
    // G2P gives two segments: without this the pair gets the vowel's whole span and the /ɹ/'s on top.
    // The same split applies to unstressed /ɚ/ + prevocalic /ɹ/ ("every", "memory", "around").
    for i in 0..n.saturating_sub(1) {
        // (a vowel in the next word doesn't make it an onset: "car is" has "car"'s nucleus)
        let coda = i + 2 >= n || word[i + 2] != word[i + 1] || !inf[i + 2].vowel;
        let prevocalic_er = !coda && segs[i].ipa.starts_with('ɚ');
        let rhotic_split = coda || prevocalic_er;
        if inf[i].vowel && segs[i + 1].ipa == "ɹ" && word[i + 1] == word[i] && rhotic_split && segs[i].dur.is_none() && segs[i + 1].dur.is_none() {
            // Stressed /ɪɹ/ ("clear", "near", "here", "fear", "beer") averages ~70 ms /ɪ/ + 80 ms /ɹ/
            // in TSP; subtracting /ɹ/ from lax /ɪ/'s 135 ms inherent otherwise crushes it to 40 ms.
            // Prevocalic /ɚ ɹ V/ keeps a higher /ɚ/ floor and trims the onset /ɹ/ hold.
            if prevocalic_er {
                durs[i + 1] = durs[i + 1].min(PREVOCALIC_R_MAX);
            }
            let floor = if coda && segs[i].ipa.starts_with('ɪ') && segs[i].stress.unwrap_or(0) > 0 {
                0.065
            } else if prevocalic_er {
                PREVOCALIC_ER_MIN
            } else {
                NUCLEUS_VOWEL_MIN
            };
            durs[i] = (durs[i] - durs[i + 1]).max(floor);
        }
    }
    // Connected English reading treats a cross-word geminate, a voicing pair, or a
    // homorganic stop+nasal as one constriction. Two full Klatt holds, at the 0.86
    // reading rate, put ~192 ms on /t#t/ ("not too") and ~170 ms on /k#k/ ("black
    // cat"); the factors below bring those to ~119 ms and ~105 ms. Citation words,
    // typed IPA, singing, and other languages never reach this (no second word, or
    // `reading_english` is false). An explicit `dur` or `length` keeps its span.
    let connected_en = english_speech && word_start.len() > 1;
    if connected_en && reading_english {
        // Word-final /s/ before a vowel-initial word (`associates and`, `tastes off`, `this app`):
        // trimming from full 105 ms onset length avoids resyllabifying onto the next word,
        // while preserving /nts # V/ (`elements of`) and post-diphthong /s/ (`vice and`).
        for i in 0..n.saturating_sub(1) {
            if word[i] != word[i + 1]
                && segs[i].ipa == "s"
                && inf[i + 1].vowel
                && segs[i].dur.is_none()
                && segs[i].length.is_none()
            {
                let post_stop = i > 0
                    && word[i - 1] == word[i]
                    && inf[i - 1].manner == Some(Manner::Stop)
                    && !(i >= 2 && word[i - 2] == word[i] && inf[i - 2].manner == Some(Manner::Nasal));
                let post_lax_mono = i > 0
                    && word[i - 1] == word[i]
                    && inf[i - 1].vowel
                    && !(i >= 2 && word[i - 2] == word[i] && inf[i - 2].vowel)
                    && matches!(super::english::base_of(&segs[i - 1].ipa), "ɪ" | "ɛ" | "æ" | "ʌ" | "ə" | "ɐ");
                if post_stop {
                    durs[i] *= 0.64;
                } else if post_lax_mono {
                    durs[i] *= 0.74;
                }
            }
        }
        for i in 0..n.saturating_sub(1) {
            if word[i] == word[i + 1] || inf[i].vowel || inf[i + 1].vowel {
                continue;
            }
            if segs[i].dur.is_some() || segs[i + 1].dur.is_some() || segs[i].length.is_some() || segs[i + 1].length.is_some() {
                continue;
            }
            let (b0, b1) = (coalesce_base(&segs[i].ipa), coalesce_base(&segs[i + 1].ipa));
            if (b0, b1) == ("d", "t") && i > 0 && word[i - 1] == word[i] && inf[i - 1].manner == Some(Manner::Nasal) {
                continue;
            }
            // Post-consonantal word-final /s, z/ (plural/possessive coda clusters like
            // "skunk's spray", "stamps since") already undergo cluster compression; skipping
            // cross-word fricative coalescence preserves the plural/possessive sibilant.
            if inf[i].manner == Some(Manner::Fricative)
                && matches!(b0, "s" | "z")
                && i > 0
                && word[i - 1] == word[i]
                && !inf[i - 1].vowel
            {
                continue;
            }
            let Some((mut f0, f1)) = cross_word_coalesce(inf[i].manner, inf[i + 1].manner, b0, b1) else {
                continue;
            };
            if inf[i].manner == Some(Manner::Fricative) && matches!(b0, "s" | "z") {
                f0 = 0.64;
            }
            durs[i] *= f0;
            durs[i + 1] *= f1;
        }
    }
    // a long sound: the rules' duration, so many times over
    for (d, s) in durs.iter_mut().zip(segs) {
        if let (None, Some(k)) = (s.dur, s.length) {
            *d *= k;
        }
    }
    durs
}

/// `base_of`, with dark /ɫ/ the same lateral as /l/ and both scripts of the velar stop.
fn coalesce_base(ipa: &str) -> &str {
    match super::english::base_of(ipa) {
        "ɫ" => "l",
        "ɡ" => "g",
        base => base,
    }
}

/// Duration scales for one cross-word consonant pair, coda then onset.
/// Identical stops share a closure ("not too", "black cat"). Identical fricatives,
/// nasals, and laterals do too ("this city", "some more", "full length", including
/// /ɫ#l/). A voicing pair ("good time", "big game") and a homorganic stop released
/// into a nasal ("bad news", "stop me") shorten less: the second consonant is still
/// its own segment, but the first hold is no longer a full closure of its own.
fn cross_word_coalesce(a_manner: Option<Manner>, b_manner: Option<Manner>, a: &str, b: &str) -> Option<(f64, f64)> {
    let (Some(ma), Some(mb)) = (a_manner, b_manner) else { return None };
    if ma == Manner::Stop && mb == Manner::Stop && a == b {
        Some((0.38, 0.85))
    } else if matches!(ma, Manner::Fricative | Manner::Nasal | Manner::Lateral) && ma == mb && a == b {
        Some((0.45, 0.88))
    } else if ma == Manner::Stop && mb == Manner::Stop && matches!((a, b), ("t", "d") | ("d", "t") | ("k", "g") | ("g", "k") | ("p", "b") | ("b", "p")) {
        Some((0.60, 0.90))
    } else if ma == Manner::Stop && mb == Manner::Nasal && matches!((a, b), ("t" | "d", "n") | ("p" | "b", "m") | ("k" | "g", "ŋ")) {
        Some((0.62, 0.92))
    } else {
        None
    }
}
