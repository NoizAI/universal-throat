//! English text → phoneme segments: CMUdict (ARPAbet with stress) when loaded, letter-to-sound
//! rules otherwise; American flapping and dark /l/; numbers spelled out; punctuation → phrase
//! breaks and intonation.

use super::pos_tagger::{self, Pos};
use super::syllables::WordSource;
use super::{Intonation, Segment};
use crate::anatomy::human::BodyMix;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// English running-speech vowels. Each row is `(variant, base)`. The base is the shared symbol
/// other languages and IPA input use. `ɑ̘` (`U+0318`, avoiding Finnish's `ɑ̠` `U+0320`) and `u̟`
/// have their own calibrated targets. The rest are that base's target plus a tongue-body shift
/// ([`spoken_shift`]); they have no table entry of their own.
pub const VARIANTS: &[(&str, &str)] = &[
    ("ɑ\u{0318}", "ɑ"),
    ("i\u{0320}", "i"),
    ("ɪ\u{0320}", "ɪ"),
    ("ɛ\u{0320}", "ɛ"),
    ("æ\u{0320}", "æ"),
    ("ɔ\u{0320}", "ɔ"),
    ("ʌ\u{0320}", "ʌ"),
    ("ʊ\u{031F}", "ʊ"),
    ("u\u{031F}", "u"),
    ("ə\u{031F}", "ə"),
    ("ɝ\u{031F}", "ɝ"),
    // diphthong offglides and ɚ's expansion
    ("a\u{0320}", "a"),
    ("e\u{0320}", "e"),
    ("o\u{0320}", "o"),
    // diphthongs and ɚ themselves
    ("aɪ\u{0320}", "aɪ"),
    ("aʊ\u{0318}", "aʊ"),
    ("ɔɪ\u{0320}", "ɔɪ"),
    ("eɪ\u{0320}", "eɪ"),
    ("oʊ\u{0320}", "oʊ"),
    ("ɚ\u{031F}", "ɚ"),
    // The article "a" and a word-initial unstressed a- (apart, across).
    ("ɐ\u{031E}", "ɐ"),
];

/// Tongue-body offsets (cm) added to an English running-speech vowel's TbX and TbY, per body:
/// `(variant, female (tbX, tbY), male (tbX, tbY))`. Hill-climb experiment 88, kept in batch 10.
const SPOKEN_SHIFT: &[(&str, [f64; 2], [f64; 2])] = &[
    ("i\u{0320}", [-0.27, 0.29], [-0.38, 0.09]),
    ("ɪ\u{0320}", [-0.03, -0.06], [-0.31, 0.05]),
    ("ɛ\u{0320}", [-0.11, 0.16], [-0.22, 0.49]),
    ("æ\u{0320}", [-0.46, -0.50], [-0.34, -0.04]),
    ("ɔ\u{0320}", [-0.17, 0.19], [-0.40, -0.14]),
    ("ʌ\u{0320}", [-0.10, -0.12], [-0.07, -0.05]),
    ("ʊ\u{031F}", [0.10, 0.07], [-0.03, 0.00]),
    ("u\u{031F}", [0.21, 0.14], [0.27, -0.08]),
    ("ə\u{031F}", [0.18, 0.01], [0.30, -0.28]),
    ("ɝ\u{031F}", [0.05, -0.33], [0.21, -0.22]),
    ("a\u{0320}", [-0.50, 0.19], [-0.50, 0.11]),
    ("e\u{0320}", [-0.10, 0.06], [-0.10, 0.08]),
    ("o\u{0320}", [-0.22, -0.50], [0.16, -0.20]),
];

/// The shared symbol of a listed variant, or `ipa` when it is not one.
pub fn base_of(ipa: &str) -> &str {
    VARIANTS.iter().find(|(variant, _)| *variant == ipa).map(|(_, base)| *base).unwrap_or(ipa)
}

/// The variant English emits for a shared symbol, or that symbol when none is listed.
fn variant_of(base: &'static str) -> &'static str {
    VARIANTS.iter().find(|(_, b)| *b == base).map(|(variant, _)| *variant).unwrap_or(base)
}

/// Tongue-body offset (tbX, tbY) for a running-speech variant, blended by body weight.
pub fn spoken_shift(ipa: &str, body: BodyMix) -> Option<(f64, f64)> {
    let (_, female, male) = SPOKEN_SHIFT.iter().find(|(v, _, _)| *v == ipa)?;
    let w = body.weights();
    let (male_w, female_w) = (w[0].1, w[1].1);
    Some((female_w * female[0] + male_w * male[0], female_w * female[1] + male_w * male[1]))
}

/// Extra articulator offsets kept from the wide phone-only search (experiment 175).
pub fn kept_shift(ipa: &str) -> Option<&'static [(&'static str, f64)]> {
    Some(match ipa {
        "u\u{031F}" => &[
            ("tbX", 0.055),
            ("tbY", 0.135),
            ("jaw", -0.4),
            ("lipAp", -0.164),
            ("lipProt", 0.047),
            ("lipWidth", -0.278),
            ("root", 0.029),
            ("larynx", -0.294),
            ("ttCurl", 0.152),
        ],
        _ => return None,
    })
}

/// Duration multiple kept with [`kept_shift`] (experiments 175 and 192).
pub fn kept_len(ipa: &str) -> Option<f64> {
    match ipa {
        "u\u{031F}" => Some(0.834),
        "v" => Some(1.25),
        _ => None,
    }
}

fn arpa(base: &str) -> Option<&'static str> {
    let shared = match base {
        "AA" => "ɑ",
        "AE" => "æ",
        "AH" => "ʌ",
        "AO" => "ɔ",
        "AW" => "aʊ",
        "AY" => "aɪ",
        "EH" => "ɛ",
        "ER" => "ɝ",
        "EY" => "eɪ",
        "IH" => "ɪ",
        "IY" => "i",
        "OW" => "oʊ",
        "OY" => "ɔɪ",
        "UH" => "ʊ",
        "UW" => "u",
        "B" => "b",
        "CH" => "tʃ",
        "D" => "d",
        "DH" => "ð",
        "F" => "f",
        "G" => "g",
        "HH" => "h",
        "JH" => "dʒ",
        "K" => "k",
        "L" => "l",
        "M" => "m",
        "N" => "n",
        "NG" => "ŋ",
        "P" => "p",
        "R" => "ɹ",
        "S" => "s",
        "SH" => "ʃ",
        "T" => "t",
        "TH" => "θ",
        "V" => "v",
        "W" => "w",
        "Y" => "j",
        "Z" => "z",
        "ZH" => "ʒ",
        _ => return None,
    };
    Some(variant_of(shared))
}
const VOWELS: [&str; 18] = ["ɑ", "æ", "ʌ", "ə", "ɔ", "aʊ", "aɪ", "ɛ", "ɝ", "ɚ", "eɪ", "ɪ", "i", "oʊ", "ɔɪ", "ʊ", "u", "ɐ"];
fn is_vowel(ipa: &str) -> bool {
    VOWELS.contains(&base_of(ipa))
}
fn is_diphthong(ipa: &str) -> bool {
    matches!(base_of(ipa), "aɪ" | "aʊ" | "ɔɪ" | "eɪ" | "oʊ")
}
/// Citation / no-context reading. The dictionary kept the rarer one of these six (verb "wind",
/// past "read"); without a tag the common reading still wins, so `word()` stays as it was.
fn legacy_homograph(w: &str) -> Option<&'static str> {
    Some(match w {
        "wind" => "W IH1 N D",
        "read" => "R IY1 D",
        "live" => "L IH1 V",
        "lead" => "L IY1 D",
        "close" => "K L OW1 Z",
        "wound" => "W UW1 N D",
        _ => return None,
    })
}

/// The habitual in "we used to swim" has a voiceless groove before the /t/.
/// Require a subject at the start of a clause, so "the tool I used to fix it"
/// still has the lexical past of use.
fn habitual_used(words: &[(String, bool)], tags: &[Pos], i: usize) -> bool {
    i >= 1 && i + 2 < words.len()
        && listed("i you he she it we they there", &words[i - 1].0)
        && (i == 1 || listed("and but when while because although though if", &words[i - 2].0))
        && words[i + 1].0 == "to" && !words[i + 1].1
        // "dance" and other bare infinitives can receive the noun tag after "to".
        && (matches!(tags[i + 2], Pos::VerbBase | Pos::Noun)
            || matches!(words[i + 2].0.as_str(), "be" | "have")
            // In "used to sing" the tagger reads the bare verb as a participle.
            || (tags[i + 2] == Pos::VerbIng && listed("bring cling ding fling ping ring sing sling spring sting string swing wing wring zing", &words[i + 2].0)))
}

fn pos_verb(pos: Pos) -> bool {
    matches!(pos, Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::VerbIng)
}

/// POS (plus a couple of local cues the probe sentences make obvious) picks the reading.
/// `None` is the citation path used by singing and by `word()` with no sentence.
fn homograph_phones(w: &str, pos: Option<Pos>, prev: &str, next: &str) -> Option<&'static str> {
    let Some(pos) = pos else { return legacy_homograph(w) };
    Some(match w {
        "read" => {
            if pos == Pos::VerbPast || next == "yesterday" || prev == "had" {
                "R EH1 D"
            } else {
                "R IY1 D"
            }
        }
        "live" => {
            if matches!(pos, Pos::Adj | Pos::Adv) || matches!(next, "music" | "broadcast" | "concert" | "television" | "tv") {
                "L AY1 V"
            } else {
                "L IH1 V"
            }
        }
        "lead" => {
            if matches!(pos, Pos::Noun | Pos::Adj) || matches!(next, "pipes" | "pipe" | "paint" | "poison") {
                "L EH1 D"
            } else {
                "L IY1 D"
            }
        }
        "wind" => {
            if pos_verb(pos) || matches!(prev, "to" | "will" | "would" | "can" | "could") {
                "W AY1 N D"
            } else {
                "W IH1 N D"
            }
        }
        "close" => {
            if matches!(pos, Pos::Adj | Pos::Adv) || matches!(prev, "very" | "too" | "so" | "really" | "quite") {
                "K L OW1 S"
            } else {
                "K L OW1 Z"
            }
        }
        "wound" => {
            if pos == Pos::VerbPast { "W AW1 N D" } else { "W UW1 N D" }
        }
        "record" => {
            if pos_verb(pos) || matches!(prev, "will" | "would" | "to" | "can" | "could" | "shall" | "should") {
                "R IH0 K AO1 R D"
            } else {
                "R EH1 K ER0 D"
            }
        }
        "present" => {
            if pos_verb(pos) { "P R IH0 Z EH1 N T" } else { "P R EH1 Z AH0 N T" }
        }
        "tear" => {
            if pos == Pos::Noun { "T IH1 R" } else { "T EH1 R" }
        }
        "bow" => {
            if pos == Pos::Noun { "B OW1" } else { "B AW1" }
        }
        "use" => {
            if pos_verb(pos) { "Y UW1 Z" } else { "Y UW1 S" }
        }
        "house" => {
            if pos_verb(pos) { "HH AW1 Z" } else { "HH AW1 S" }
        }
        "minute" => {
            if pos == Pos::Adj { "M AY0 N UW1 T" } else { "M IH1 N AH0 T" }
        }
        "object" => {
            if pos_verb(pos) { "AH0 B JH EH1 K T" } else { "AA1 B JH EH0 K T" }
        }
        "project" => {
            if pos_verb(pos) { "P R AH0 JH EH1 K T" } else { "P R AA1 JH EH0 K T" }
        }
        "produce" => {
            if pos == Pos::Noun { "P R OW1 D UW0 S" } else { "P R AH0 D UW1 S" }
        }
        "desert" => {
            if pos_verb(pos) { "D IH0 Z ER1 T" } else { "D EH1 Z ER0 T" }
        }
        "refuse" => {
            if pos == Pos::Noun { "R EH1 F Y UW0 S" } else { "R AH0 F Y UW1 Z" }
        }
        "permit" => {
            if pos == Pos::Noun { "P ER1 M IH0 T" } else { "P ER0 M IH1 T" }
        }
        "content" => {
            if pos == Pos::Noun { "K AA1 N T EH0 N T" } else { "K AH0 N T EH1 N T" }
        }
        "contrast" => {
            if pos_verb(pos) { "K AH0 N T R AE1 S T" } else { "K AA1 N T R AE0 S T" }
        }
        "separate" => {
            if pos == Pos::Adj { "S EH1 P R IH0 T" } else { "S EH1 P ER0 EY2 T" }
        }
        "bass" => {
            if matches!(next, "guitar" | "clef" | "drum" | "voice" | "player" | "line" | "note")
                || matches!(prev, "double" | "upright" | "electric")
            {
                "B EY1 S"
            } else {
                "B AE1 S"
            }
        }
        "does" => {
            if pos == Pos::Noun { "D OW1 Z" } else { "D AH1 Z" }
        }
        "sow" => {
            if pos_verb(pos) { "S OW1" } else { "S AW1" }
        }
        // "row" (a line, to row) shares /oʊ/; the quarrel noun is not separable by tag.
        _ => return None,
    })
}

/// monosyllabic function words are unstressed in running speech (and reduce)
const FUNCTION_WORDS: &str = "a an the of to in on at by for from with as and or but nor so if is am are was were be been do does did has have had will would can could should shall may might must it its i you he she we they me him her us them my your his our their this that than then not no";
/// Pronoun and auxiliary contractions. CMUdict marks them stress-1 ("it's" IH1), which
/// threw a full pitch accent on Harvard "It's". The vowel stays full.
const CLITIC_FUNCTION: &str = "it's that's there's he's she's we're they're i'm you're i've we've they've you've i'd he'd she'd we'd they'd you'd i'll he'll she'll we'll they'll you'll";
fn is_clitic_function(w: &str) -> bool {
    listed(CLITIC_FUNCTION, w)
}
fn is_function_word(w: &str) -> bool {
    listed(FUNCTION_WORDS, w) || is_clitic_function(w)
}

/// Existential "there" ("there is", "is there a...") is unstressed; locative/adverbial and
/// phrase-final "there" ("over there", "The boy was there", "Is there?") keeps primary stress
/// like "here" and "where" (Gimson / Wells).
const EXISTENTIAL_FOLLOW: &str = "is am are was were will would shall should must might may can could has have had seems seem appears appear exists exist comes come remains remain used isn't aren't wasn't weren't won't wouldn't can't couldn't shouldn't mustn't hasn't haven't hadn't doesn't don't didn't";
const EXISTENTIAL_INV_AUX: &str = "is are was were will would shall should must might may can could has have had isn't aren't wasn't weren't won't wouldn't can't couldn't shouldn't mustn't hasn't haven't hadn't";

fn is_existential_there(said: &[String], k: usize) -> bool {
    if said.get(k + 1).is_some_and(|next| listed(EXISTENTIAL_FOLLOW, next)) {
        return true;
    }
    k + 1 < said.len()
        && k > 0
        && listed(EXISTENTIAL_INV_AUX, &said[k - 1])
        && (k == 1 || (k == 2 && is_wh_word(&said[0])))
}

/// The tested "there is / is there" patterns win. A tag of EX also destresses "there" when the
/// next word is a verb the closed list missed ("there lived"), and never a phrase-final locative.
fn there_unstressed(said: &[String], tags: &[Pos], k: usize) -> bool {
    if is_existential_there(said, k) {
        return true;
    }
    tags.get(k) == Some(&Pos::Ex)
        && matches!(tags.get(k + 1), Some(Pos::Aux | Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::VerbIng))
}

/// No schwa weak form in Standard English (Gimson / Wells). Prepositions
/// `on in by with` (and `up off out`, which are not function words above)
/// keep the dictionary vowel; so do `then`, `nor`, and `their`. They are
/// still unstressed in running speech: full quality, no pitch accent.
/// (`in` is already IH0 in CMUdict; the others are stressed there.)
const STRONG_FORMS: &str = "on in by with up off out then nor their";

/// Multi-word wh-questions take falling statement intonation (experiment 193); yes/no and
/// lone echo questions ("Who?", "What?") keep rising.
const WH_WORDS: &str = "what when where who whom whose why which how";
/// Discourse lead-ins that do not change a following root wh-question ("So what did you do?").
const DISCOURSE_LEAD: &str = "so and but well wait now then ok okay hey please";
/// "Say what you mean?" is an imperative with an embedded free relative, not a wh-question.
/// "Say what did you do?" is a lead-in only when the rest is inverted.
const DISCOURSE_IF_INVERTED: &str = "say";
/// Pitch role the planner reads as a tag question (gentler rise than a standalone yes/no).
const TAG_PITCH_ROLE: u8 = 5;
/// Pitch role that asks the statement fall to hold through a final nasal or lateral.
/// Wh-questions reuse the statement contour; "going" was bouncing back up on /ŋ/.
const WH_FALL_ROLE: u8 = 6;
/// Pitch roles for comma-separated reduplicated discourse/interjection pairs ("Well, well,",
/// "No, no,", "Now, now,"): first word takes a warm lifted arch, second settles into a
/// rounder, lower-anchored continuation fall-rise instead of cloning the first word.
const REDUP_FIRST_ROLE: u8 = 7;
const REDUP_SECOND_ROLE: u8 = 8;
const REDUPLICATED_INTERJECTIONS: &str = "well no yes now there wait come oh ah hey hush please";

fn is_wh_word(w: &str) -> bool {
    listed(WH_WORDS, w.split('\'').next().unwrap_or(w))
}

fn is_wh_question(words: &[String]) -> bool {
    if words.len() < 2 {
        return false;
    }
    let mut i = 0usize;
    while i < words.len() && listed(DISCOURSE_LEAD, &words[i]) {
        i += 1;
    }
    if i < words.len() && listed(DISCOURSE_IF_INVERTED, &words[i]) && words[i + 1..].iter().any(|w| is_aux_word(w)) {
        i += 1;
    }
    if i >= words.len() {
        return false;
    }
    let wh_at = if is_wh_word(&words[i]) {
        i
    } else if matches!(words[i].as_str(), "at" | "in" | "on" | "for" | "to" | "from" | "with" | "by")
        && words.get(i + 1).is_some_and(|w| is_wh_word(w))
    {
        i + 1
    } else {
        return false;
    };
    // "Who?" and "So what?" have nothing after the wh-word, so they stay echo rises.
    wh_at + 1 < words.len()
}

/// Closed bare alternative: "Do you want tea or coffee?", "Is it red or blue?",
/// "Are you coming or staying?". The two heads are single parallel words after an
/// inverted pronoun. Fuller noun phrases ("a cup or a bowl", "Are the pens red or blue?")
/// and an `or` that opens a new clause stay polar rises, matching the choice-list tests.
const ALT_EMBED: &str = "if whether because while although though unless since";

fn choice_class(tag: Pos, w: &str) -> Option<u8> {
    if listed("mine yours ours theirs hers his", w) {
        return Some(5);
    }
    if is_function_word(w) || is_aux_word(w) || is_wh_word(w) {
        return None;
    }
    match tag {
        Pos::Noun | Pos::Num => Some(1),
        Pos::Adj => Some(2),
        Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::VerbIng => Some(3),
        Pos::Adv => Some(4),
        _ => None,
    }
}

fn bare_alternative_or(said: &[String], tags: &[Pos]) -> Option<usize> {
    if tags.len() != said.len() || said.len() < 5 {
        return None;
    }
    if !(is_aux_word(&said[0]) && listed("i you he she it we they this that these those", &said[1])) {
        return None;
    }
    let or_at = said.iter().rposition(|w| w == "or")?;
    // Aux, pronoun, one bare head, "or", one bare head.
    if or_at < 3 || or_at + 2 != said.len() {
        return None;
    }
    if said[..or_at].iter().any(|w| listed(ALT_EMBED, w)) {
        return None;
    }
    let left = or_at - 1;
    if tags.get(left) == Some(&Pos::Det) || (left > 0 && tags.get(left - 1) == Some(&Pos::Det)) {
        return None;
    }
    let right = or_at + 1;
    if is_wh_word(&said[right]) || is_aux_word(&said[right]) || matches!(said[right].as_str(), "not" | "no") {
        return None;
    }
    let lc = choice_class(tags[left], &said[left])?;
    let rc = choice_class(tags[right], &said[right])?;
    (lc == rc).then_some(or_at)
}

fn tag_aux_base(w: &str) -> bool {
    let base = match w {
        "won't" => "will",
        "can't" => "can",
        "shan't" => "shall",
        other => other.strip_suffix("n't").unwrap_or(other),
    };
    is_aux_word(base)
}

/// "isn't it", "didn't you", "won't they", "is it not". Not a standalone "Are you?".
fn is_tag_words(words: &[String]) -> bool {
    let pron = |w: &str| listed("i you he she it we they there", w);
    match words {
        [a, b] => tag_aux_base(a) && pron(b),
        [a, n, b] if n == "not" => tag_aux_base(a) && pron(b),
        _ => false,
    }
}

/// A comma-final statement plus a short inverted tag. Standalone yes/no questions are not tags.
fn mark_question_tag(phrases: &mut [Phrase], n0: usize) {
    let Some(last_i) = phrases.len().checked_sub(1) else { return };
    if last_i < n0 || n0 == 0 {
        return;
    }
    if phrases[last_i].intonation != Intonation::Question || !is_tag_words(&phrases[last_i].words) {
        return;
    }
    if phrases[n0 - 1].intonation != Intonation::Continuation {
        return;
    }
    for s in &mut phrases[last_i].segments {
        if is_vowel(&s.ipa) && s.pitch_role != 1 {
            s.pitch_role = TAG_PITCH_ROLE;
        }
    }
}

/// A wh-question's final fall has to stay down on a coda sonorant. Ordinary statements
/// are left alone.
fn mark_wh_fall(phrases: &mut [Phrase], n0: usize, question: bool) {
    if !question {
        return;
    }
    for phrase in &mut phrases[n0..] {
        if phrase.intonation != Intonation::Statement || !is_wh_question(&phrase.words) {
            continue;
        }
        // Only a final nasal, lateral, or approximant was drifting back up after the fall.
        // Obstruent endings ("keys", "it") keep an unmarked statement contour.
        let Some(last) = phrase.segments.last() else { continue };
        if is_vowel(&last.ipa) || !matches!(base_of(&last.ipa), "m" | "n" | "ŋ" | "l" | "ɫ" | "ɹ" | "w" | "j") {
            continue;
        }
        if last.pitch_role == 0 {
            let n = phrase.segments.len() - 1;
            phrase.segments[n].pitch_role = WH_FALL_ROLE;
        }
    }
}

/// Comma-separated reduplicated interjections ("Well, well, give it to me", "No, no, wait")
/// used to emit two identical single-word Continuation phrases with full 210-240 ms breaks.
/// Group them into one asymmetric pair: brisker high-arch lead + snug gap + fuller, rounder
/// lower-anchored continuation (or normal Statement/Exclamation fall if sentence-final).
fn shape_reduplicated_interjections(phrases: &mut [Phrase]) {
    fn single_redup(p: &Phrase) -> Option<&str> {
        if p.words.len() != 1 || p.segments.iter().any(|s| s.pitch_role == 1 || s.dur.is_some()) {
            return None;
        }
        let w = p.words[0].as_str();
        listed(REDUPLICATED_INTERJECTIONS, w).then_some(w)
    }
    let mut i = 0usize;
    while i + 1 < phrases.len() {
        let Some(w) = single_redup(&phrases[i]) else {
            i += 1;
            continue;
        };
        if phrases[i].intonation != Intonation::Continuation {
            i += 1;
            continue;
        }
        let w_owned = w.to_string();
        let mut end = i + 1;
        while end < phrases.len() && single_redup(&phrases[end]) == Some(w_owned.as_str()) {
            let tone = phrases[end].intonation;
            if tone == Intonation::Continuation {
                end += 1;
            } else if matches!(tone, Intonation::Statement | Intonation::Exclamation) {
                end += 1;
                break;
            } else {
                break;
            }
        }
        if end - i < 2 {
            i += 1;
            continue;
        }
        let scale_len = |s: &mut Segment, factor: f64| {
            s.length = Some(s.length.unwrap_or(1.0) * factor);
        };
        let target_vowel = |segs: &[Segment]| -> Option<usize> {
            segs.iter().position(|s| is_vowel(&s.ipa) && s.stress == Some(1))
                .or_else(|| segs.iter().position(|s| is_vowel(&s.ipa)))
        };
        for k in i..end - 1 {
            phrases[k].pause = 0.025;
            let v_scale = if end - i >= 3 && k == i { 0.80 } else { 0.85 };
            if let Some(vi) = target_vowel(&phrases[k].segments) {
                phrases[k].segments[vi].stress = Some(1);
                phrases[k].segments[vi].pitch_role = REDUP_FIRST_ROLE;
                scale_len(&mut phrases[k].segments[vi], v_scale);
                for s in &mut phrases[k].segments[vi + 1..] {
                    if matches!(base_of(&s.ipa), "l" | "ɫ" | "n" | "m" | "ŋ" | "ɹ" | "r") {
                        scale_len(s, 0.88);
                    }
                }
            }
        }
        let last = end - 1;
        if let Some(vi) = target_vowel(&phrases[last].segments) {
            phrases[last].segments[vi].stress = Some(1);
            scale_len(&mut phrases[last].segments[vi], 1.06);
            if phrases[last].intonation == Intonation::Continuation {
                phrases[last].segments[vi].pitch_role = REDUP_SECOND_ROLE;
                phrases[last].pause = phrases[last].pause.min(0.11);
            }
        }
        i = end;
    }
}

const SUBJECT_PAUSE: f64 = 0.14;
// A simple modified subject keeps its phrase-final stretch and the verb onset lead.
const COMPACT_SUBJECT_PAUSE: f64 = 0.040;
/// Unpunctuated clauses of at most this many words take a flat juncture instead of
/// a continuation rise, unless they contain a clause subordinator. Longer clauses
/// keep the continuation break. Commas are already their own phrases.
const SHORT_CLAUSE_MAX: usize = 10;
/// Heavy subject (5+ words, tail of 3+): a real break ("stockings | is").
const JUNCTURE_PAUSE: f64 = 0.140;
/// Light flat cut after a consonant. The pause itself is zero; the next piece's
/// 40 ms onset lead is the whole gap, under the 50 ms pause counter. The flat
/// phrase does not exhale, so this is not an [h].
const LIGHT_JUNCTURE_PAUSE: f64 = 0.0;
/// Light flat cut after a vowel ("canoe | slid", "river | eats"). A 40 ms gap
/// fused the words. The same 140 ms break as a heavy subject, with no exhale,
/// keeps them apart. Consonant-final light cuts stay at [`LIGHT_JUNCTURE_PAUSE`].
const VOWEL_JUNCTURE_PAUSE: f64 = 0.140;
/// Same cut when the rest of the sentence is a coordinate list ("tree | gave us
/// shade, comfort, and quiet"). 140 ms plus the 60 ms onset lead is a 200 ms hole
/// after an already lengthened vowel. The list's own commas still separate the
/// items. 100 ms pause plus that lead is 160 ms, between the 200 ms hole and a
/// 120 ms gap that fused "sea | brought" for Whisper. Not used for "canoe | slid".
const LIST_VOWEL_JUNCTURE_PAUSE: f64 = 0.100;

fn has_clause_subordinator(words: &[String], tags: &[Pos]) -> bool {
    words.iter().zip(tags.iter()).any(|(w, tag)| word_in_cut_list(PHRASE_CLAUSE, w, *tag))
}

/// A short unpunctuated clause keeps its cut as a flat juncture. A subordinator
/// still takes the continuation break.
fn suppress_internal_cuts(words: &[String], tags: &[Pos]) -> bool {
    words.len() <= SHORT_CLAUSE_MAX && !has_clause_subordinator(words, tags)
}

/// The punctuation at `punct_idx` opens a coordinate list: at least two commas
/// before the sentence ends, and an `and` / `or`. One comma plus a new clause
/// ("planks, and then it stopped") is not a list.
fn following_is_item_list(parts: &[String], punct_idx: usize) -> bool {
    let mut commas = 0u32;
    let mut saw_coord = false;
    for p in parts.iter().skip(punct_idx) {
        let punct = p.chars().any(is_phrase_punct) && p.chars().all(|c| c.is_whitespace() || is_phrase_punct(c));
        if punct {
            if p.contains(',') || p.contains(';') {
                commas += 1;
            }
            if p.chars().any(|c| matches!(c, '.' | '!' | '?')) {
                break;
            }
        } else {
            for w in p.split_whitespace() {
                let clean = w.trim_matches(|c: char| !c.is_ascii_alphanumeric()).to_ascii_lowercase();
                if clean == "and" || clean == "or" {
                    saw_coord = true;
                }
            }
        }
    }
    commas >= 2 && saw_coord
}
const FINITE_AUX: &str = "is am are was were be been do does did has have had will would shall should must might could";
const VERB_LEMMA: &str = "make lack sell face slide break come go drink hear push sing paint eat read fix help catch shake wash teach shove choose jump pull take give get know think look want use find tell ask seem feel try leave need become keep let begin believe hold bring happen write lose pay meet learn change lead understand speak spend grow open win remember love appear buy wait serve die send expect build stay reach kill remain suggest raise pass require decide move live include continue provide consider carry turn start put sit see kick glue like swim follow stop wonder";
const VERB_AMBIG: &str = "walk judge swing can may will fire rose watch play run set call work point stand light sound mean fall cut show";
const VERB_DET: &str = "a an the some this that these those my your his her our their its one no every each";
const VERB_PRON: &str = "it i you he she we they me him us them";

fn listed(list: &str, w: &str) -> bool {
    list.split(' ').any(|x| x == w)
}

fn irreg_verb(w: &str) -> Option<&'static str> {
    Some(match w {
        "slid" => "slide",
        "broke" => "break",
        "came" => "come",
        "sold" => "sell",
        "went" => "go",
        "saw" => "see",
        "took" => "take",
        "gave" => "give",
        "found" => "find",
        "told" => "tell",
        "knew" => "know",
        "thought" => "think",
        "became" => "become",
        "began" => "begin",
        "drank" => "drink",
        "ate" => "eat",
        "ran" => "run",
        "sat" => "sit",
        "stood" => "stand",
        "spoke" => "speak",
        "wrote" => "write",
        "rode" => "ride",
        "drove" => "drive",
        "wore" => "wear",
        "chose" => "choose",
        "paid" => "pay",
        "said" => "say",
        "heard" => "hear",
        "held" => "hold",
        "kept" => "keep",
        "felt" => "feel",
        "meant" => "mean",
        "built" => "build",
        "spent" => "spend",
        "sent" => "send",
        "bought" => "buy",
        "brought" => "bring",
        "caught" => "catch",
        "taught" => "teach",
        "left" => "leave",
        "lost" => "lose",
        "got" => "get",
        "made" => "make",
        "bound" => "bind",
        "bit" => "bite",
        "hid" => "hide",
        "led" => "lead",
        "met" => "meet",
        "woke" => "wake",
        _ => return None,
    })
}

fn verb_stems(w: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(l) = irreg_verb(w) {
        out.push(l.to_string());
    }
    if w.len() > 4 && w.ends_with("ies") {
        out.push(format!("{}y", &w[..w.len() - 3]));
    }
    if w.len() > 3 && w.ends_with("es") {
        out.push(w[..w.len() - 2].to_string());
        out.push(format!("{}e", &w[..w.len() - 2]));
    }
    if w.len() > 2 && w.ends_with('s') && !w.ends_with("ss") {
        out.push(w[..w.len() - 1].to_string());
    }
    if w.len() > 3 && w.ends_with("ed") {
        out.push(w[..w.len() - 2].to_string());
        out.push(w[..w.len() - 1].to_string());
        if w.len() > 4 {
            let b = w.as_bytes();
            let c = b[w.len() - 3];
            if c == b[w.len() - 4] && !matches!(c, b'a' | b'e' | b'i' | b'o' | b'u') {
                out.push(w[..w.len() - 3].to_string());
            }
        }
        if w.ends_with("ied") {
            out.push(format!("{}y", &w[..w.len() - 3]));
        }
    }
    out.push(w.to_string());
    out
}

fn verb_lemma(w: &str) -> Option<String> {
    verb_stems(w).into_iter().find(|s| listed(VERB_LEMMA, s) || listed(VERB_AMBIG, s))
}

fn base_verb(w: &str) -> bool {
    listed(VERB_LEMMA, w) && !listed(VERB_AMBIG, w)
}

fn is_finite_verb(words: &[String], i: usize) -> bool {
    let w = words[i].as_str();
    let prev = if i > 0 { words[i - 1].as_str() } else { "" };
    let next = words.get(i + 1).map(String::as_str).unwrap_or("");
    if prev == "to" {
        return false;
    }
    if listed(FINITE_AUX, w) {
        return true;
    }
    if matches!(w, "can" | "may" | "will") {
        return base_verb(next);
    }
    let Some(lem) = verb_lemma(w) else { return false };
    if w == lem {
        return listed(VERB_LEMMA, &lem) && !listed(VERB_AMBIG, &lem);
    }
    if listed(VERB_AMBIG, &lem) {
        return listed(VERB_DET, next) || listed(VERB_PRON, next) || next == "to" || next.is_empty();
    }
    true
}

fn first_finite(words: &[String]) -> Option<usize> {
    for i in 0..words.len() {
        if i > 0 && words[i - 1] == "to" {
            continue;
        }
        if is_finite_verb(words, i) {
            return Some(i);
        }
    }
    None
}

const PHRASE_PREP: &str = "on in at to for with from under over across through beside into onto";
const PHRASE_CONJ: &str = "and but";
const PHRASE_CLAUSE: &str = "when if because who that";
const CLAUSE_PAUSE: f64 = 0.22;
/// Left or right members that are not compound nouns: frequent adjectives and adverbs the tagger
/// sometimes calls NOUN on short sentences ("round bowls", "straight"). A verb lemma is blocked
/// in `compound_blocked` so "paper walks" is not deaccented.
const COMPOUND_BLOCK: &str = "round pink loud pale bitter purple gentle straight narrow smooth tall heavy quiet bright dark cold warm fast slow hard large small fine late green thin wet long clear cheap fresh shy rich brown deep short huge plain soft sharp sweet black white blue red young old new big high low full ready simple";

fn pos_finite(words: &[String], tags: &[Pos], i: usize) -> bool {
    if i > 0 && words[i - 1] == "to" {
        return false;
    }
    if !matches!(tags[i], Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::Aux) {
        return false;
    }
    if matches!(words[i].as_str(), "can" | "may" | "will") {
        return false;
    }
    if let Some(lem) = verb_lemma(&words[i])
        && listed(VERB_AMBIG, &lem)
    {
        return false;
    }
    // Prenominal participle: "the parked truck", not "the girl sold bonds" (next is not a bare noun
    // after a determiner). "sold bonds" has a noun on the left, so it stays finite.
    if tags[i] == Pos::VerbPast
        && matches!(tags.get(i + 1), Some(Pos::Noun))
        && i > 0
        && matches!(tags[i - 1], Pos::Det | Pos::Adj)
    {
        return false;
    }
    true
}

fn is_rel_marker(w: &str, tag: Pos) -> bool {
    match w {
        "who" | "which" => true,
        "that" => !matches!(tag, Pos::Det | Pos::Adj | Pos::Adv | Pos::Noun),
        _ => false,
    }
}

fn rel_marker_before(words: &[String], tags: &[Pos], i: usize) -> bool {
    words[..i].iter().zip(tags).any(|(w, t)| is_rel_marker(w, *t))
}

/// First finite verb by tag, skipping the verb inside a relative clause so
/// "sister who lives abroad repaired" breaks at "repaired", not at "lives".
fn first_pos_main(words: &[String], tags: &[Pos]) -> Option<usize> {
    let mut in_rel = false;
    let mut skipped = None;
    for i in 0..words.len() {
        if i > 0 && is_rel_marker(&words[i], tags[i]) {
            in_rel = true;
            continue;
        }
        if !pos_finite(words, tags, i) {
            continue;
        }
        if in_rel {
            in_rel = false;
            skipped = Some(i);
            continue;
        }
        return Some(i);
    }
    skipped
}

fn is_aux_word(w: &str) -> bool {
    listed(FINITE_AUX, w) || matches!(w, "can" | "may" | "will")
}

fn clause_between(words: &[String], tags: &[Pos], a: usize, b: usize) -> bool {
    (a + 1..b).any(|j| word_in_cut_list(PHRASE_CLAUSE, &words[j], tags[j]))
}

fn is_nominal_false_finite(words: &[String], tags: &[Pos], i: usize) -> bool {
    tags.get(i) == Some(&Pos::Noun) && i + 1 == words.len()
}

fn first_finite_tagged(words: &[String], tags: &[Pos]) -> Option<usize> {
    for i in 0..words.len() {
        if i > 0 && words[i - 1] == "to" {
            continue;
        }
        if is_nominal_false_finite(words, tags, i) {
            continue;
        }
        if is_finite_verb(words, i) {
            return Some(i);
        }
    }
    None
}

/// Where the subject pause goes. The old lemma list wins when it already found a verb, so the
/// Harvard sentences keep their breaks. A tag adds a verb the list missed when it is an *-ed*
/// form ("designed", "repaired"), moves the break out of a relative clause, or prefers a real
/// verb over a later auxiliary across a subordinator ("close ... because ... is").
fn phrasing_verb(words: &[String], tags: &[Pos]) -> Option<usize> {
    if tags.len() != words.len() {
        return first_finite(words);
    }
    let old = first_finite_tagged(words, tags);
    let pos = first_pos_main(words, tags);
    match (old, pos) {
        (None, Some(p)) if words[p].ends_with("ed") => Some(p),
        (None, _) => None,
        (Some(o), Some(p))
            if p < o && matches!(tags[p], Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg) && is_aux_word(&words[o]) && clause_between(words, tags, p, o) =>
        {
            Some(p)
        }
        (Some(o), Some(p)) if p > o && rel_marker_before(words, tags, o) && words[p].ends_with("ed") => Some(p),
        (Some(o), _) => Some(o),
    }
}

fn word_in_cut_list(list: &str, w: &str, tag: Pos) -> bool {
    if listed(list, w) {
        return true;
    }
    list == PHRASE_CLAUSE
        && tag == Pos::Conj
        && matches!(w, "although" | "though" | "while" | "which" | "whereas" | "unless" | "whether" | "since")
}

fn heavy_subject(words: &[String], verb: Option<usize>) -> Option<usize> {
    verb.filter(|&i| i >= 3 || words[..i].iter().any(|w| w == "of"))
}

fn phrase_cuts(words: &[String], tags: &[Pos]) -> Vec<(usize, f64)> {
    let verb = phrasing_verb(words, tags);
    let subject = heavy_subject(words, verb);
    let mut cuts: Vec<(usize, f64)> = Vec::new();
    if let Some(at) = subject {
        cuts.push((at, SUBJECT_PAUSE));
    }
    if let Some(c) = choose_extra(words, tags, subject, verb, PHRASE_PREP, 1, 2, true, SUBJECT_PAUSE) {
        cuts.push(c);
    }
    if let Some(c) = choose_extra(words, tags, subject, verb, PHRASE_CONJ, 3, 2, false, SUBJECT_PAUSE) {
        cuts.push(c);
    }
    if let Some(c) = choose_extra(words, tags, subject, verb, PHRASE_CLAUSE, 2, 1, false, CLAUSE_PAUSE) {
        cuts.push(c);
    }
    cuts.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.partial_cmp(&a.1).unwrap()));
    cuts.dedup_by(|b, a| {
        if a.0 == b.0 {
            a.1 = a.1.max(b.1);
            true
        } else {
            false
        }
    });
    if cuts.len() > subject.iter().count() {
        let mut points = vec![0usize];
        points.extend(cuts.iter().map(|c| c.0));
        points.push(words.len());
        if points.windows(2).any(|w| w[1] - w[0] < 3) {
            return subject.map(|at| vec![(at, SUBJECT_PAUSE)]).unwrap_or_default();
        }
    }
    cuts
}

fn choose_extra(words: &[String], tags: &[Pos], subject: Option<usize>, verb: Option<usize>, list: &str, min_before: usize, min_after: usize, after_verb: bool, pause: f64) -> Option<(usize, f64)> {
    let spans: Vec<(usize, usize)> = match subject {
        Some(at) => vec![(0, at), (at, words.len())],
        None => vec![(0, words.len())],
    };
    for (lo, hi) in spans {
        for j in lo..hi {
            let tag = tags.get(j).copied().unwrap_or(Pos::Noun);
            if !word_in_cut_list(list, &words[j], tag) {
                continue;
            }
            if after_verb && !verb.is_some_and(|v| j > v) {
                continue;
            }
            if j - lo >= min_before && hi >= j + 1 + min_after {
                return Some((j, pause));
            }
        }
    }
    None
}

fn compound_blocked(w: &str) -> bool {
    w.contains('\'') || listed(COMPOUND_BLOCK, w) || verb_lemma(w).is_some()
}

/// "out" stays unstressed: promoting it in "watch out" hurts exclamation UTMOS.
const PARTICLES: &str = "up off on in down away back over through";

fn particle_licensed(said: &[String], tags: &[Pos], k: usize) -> bool {
    if k == 0 {
        return false;
    }
    if pos_verb(tags[k - 1])
        || listed("i'm you're he's she's it's we're they're that's there's here's what's who's", &said[k - 1])
    {
        return true;
    }
    k >= 2 && tags[k - 1] == Pos::Pron && pos_verb(tags[k - 2])
}

/// Right-headed pitch on NOUN+NOUN ("coffee shop", "post office", "stone bridge"): the right
/// noun keeps its duration but is not a nuclear candidate (`pitch_role = 4`), giving English
/// compound left-stress ("COFFEE shop", "POST office", "STONE bridge"). Subject heads immediately
/// before the finite verb stay accented ("birch canoe | slid", "chicken leg | is"), and words the
/// tagger confuses with nouns (adjectives, verb lemmas) are left alone.
fn apply_compounds(spoken: &mut [Vec<Segment>], said: &[String], tags: &[Pos]) {
    if spoken.len() != said.len() || tags.len() != said.len() {
        return;
    }
    let verb = phrasing_verb(said, tags);
    for i in 0..said.len().saturating_sub(1) {
        if tags[i] != Pos::Noun || tags[i + 1] != Pos::Noun {
            continue;
        }
        if compound_blocked(&said[i]) || compound_blocked(&said[i + 1]) {
            continue;
        }
        if verb.is_some_and(|v| v == i + 2) {
            continue;
        }
        for s in &mut spoken[i + 1] {
            if is_vowel(&s.ipa) && s.stress == Some(1) && s.pitch_role == 0 {
                s.pitch_role = 4;
            }
        }
    }
}

fn push_cut_phrases(phrases: &mut Vec<Phrase>, segs: &[Segment], said: &[String], cuts: &[(usize, f64)], intonation: Intonation, pause: f64, soft: bool) -> bool {
    if cuts.is_empty() {
        return false;
    }
    let mut points = vec![0usize];
    for &(at, _) in cuts {
        if at <= *points.last().unwrap() || at >= said.len() {
            return false;
        }
        points.push(at);
    }
    points.push(said.len());
    let mut seg_at = vec![0usize];
    for &(at, _) in cuts {
        let Some(c) = word_cut(segs, at) else { return false };
        if c <= *seg_at.last().unwrap() || c >= segs.len() {
            return false;
        }
        seg_at.push(c);
    }
    seg_at.push(segs.len());
    let n = points.len() - 1;
    for i in 0..n {
        let last = i + 1 == n;
        phrases.push(Phrase {
            segments: segs[seg_at[i]..seg_at[i + 1]].to_vec(),
            intonation: if last {
                intonation
            } else if soft {
                Intonation::Flat
            } else {
                Intonation::Continuation
            },
            pause: if last { pause } else { cuts[i].1 },
            words: said[points[i]..points[i + 1]].to_vec(),
        });
    }
    true
}

/// The word ending at cut `n` finishes on a vowel ("canoe", "river").
fn cut_ends_vowel(segs: &[Segment], n: usize) -> bool {
    word_cut(segs, n).is_some_and(|cut| cut > 0 && is_vowel(&segs[cut - 1].ipa))
}

fn word_cut(segs: &[Segment], n: usize) -> Option<usize> {
    let mut seen = 0usize;
    for (i, s) in segs.iter().enumerate() {
        if s.word_end == Some(true) {
            seen += 1;
            if seen == n {
                return Some(i + 1);
            }
        }
    }
    None
}

fn reduce_vowel(ipa: &str) -> Option<&'static str> {
    let plain = match base_of(ipa) {
        "ʌ" | "æ" | "ɑ" | "ɛ" | "ɔ" | "u" | "ʊ" => "ə",
        _ => return None,
    };
    Some(variant_of(plain))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Phrase {
    pub segments: Vec<Segment>,
    pub intonation: Intonation,
    /// pause after the phrase (s)
    pub pause: f64,
    /// the words said, one per word end in `segments`
    pub words: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct EnglishG2P {
    dict: Option<HashMap<String, String>>,
    neural_g2p: Option<std::sync::Arc<super::neural_g2p::NeuralG2P>>,
}

/// JS `\s` (and what `String.prototype.trim` removes).
pub(crate) fn js_is_space(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\u{B}' | '\u{C}' | '\r' | ' ' | '\u{A0}' | '\u{1680}' | '\u{2000}'..='\u{200A}' | '\u{2028}' | '\u{2029}' | '\u{202F}' | '\u{205F}' | '\u{3000}' | '\u{FEFF}')
}

pub(crate) fn is_phrase_punct(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | ';' | ':' | ',')
}

fn english_phrase_punct(c: char) -> bool {
    is_phrase_punct(c) || c == '—'
}

/// A dash between complete words is a written break. Leave compounds, partial
/// words and number ranges on their usual tokenization path.
fn spoken_dashes<'a>(text: &'a str, dict: Option<&HashMap<String, String>>) -> std::borrow::Cow<'a, str> {
    fn has_word_before_break(mut chars: impl Iterator<Item = char>) -> bool {
        chars.find(|c| c.is_alphabetic() || matches!(c, '.' | '?' | '!' | ';' | ':'))
            .is_some_and(char::is_alphabetic)
    }
    if !text.contains("--") && !text.contains('—') {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    while let Some(start) = text[pos..].find(['-', '—']).map(|n| pos + n) {
        let from_mark = &text[start..];
        let after = from_mark.trim_start_matches(['-', '—']);
        let mark = &from_mark[..from_mark.len() - after.len()];
        out.push_str(&text[pos..start]);
        let before = text[..start].trim_end();
        let word_char = |c: char| c.is_alphanumeric() || matches!(c, '_' | '\'');
        let left = before.rsplit(|c| !word_char(c)).next().unwrap_or("");
        let right = after.trim_start().split(|c| !word_char(c)).next().unwrap_or("");
        let complete = |word: &str| {
            word.len() >= 2 && word.chars().all(|c| c.is_ascii_alphabetic() || c == '\'')
                && dict.is_none_or(|d| d.contains_key(&word.to_ascii_lowercase()))
        };
        // "Hello -- world" also uses a standalone silent formatting token.
        // This reading is supported for a dash inside a longer utterance.
        let before_left = &before[..before.len() - left.len()];
        let after_right = &after.trim_start()[right.len()..];
        let has_context = has_word_before_break(before_left.chars().rev()) && has_word_before_break(after_right.chars());
        if matches!(mark, "--" | "—") && complete(left) && complete(right) && has_context
            && !right.to_ascii_lowercase().starts_with(&left.to_ascii_lowercase())
        {
            out.push('—');
        } else {
            // The pre-existing tokenizer treated the Unicode mark as a word separator.
            for c in mark.chars() {
                out.push(if c == '—' { ' ' } else { c });
            }
        }
        pos = text.len() - after.len();
    }
    out.push_str(&text[pos..]);
    std::borrow::Cow::Owned(out)
}

/// Words of one punctuation chunk. `*word*` marks an explicit focus word for spoken-English pitch.
fn split_words(part: &str) -> Vec<(String, bool)> {
    let lower = part.to_lowercase();
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut chars = lower.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '*' {
            let mut inner = String::new();
            let mut closed = false;
            for d in chars.by_ref() {
                if d == '*' {
                    closed = true;
                    break;
                }
                inner.push(d);
            }
            if closed {
                flush_word_buf(&mut buf, &mut out);
                let word: String = inner.chars().filter(|ch| ch.is_ascii_lowercase() || *ch == '\'' || *ch == '-').collect();
                if !word.is_empty() {
                    out.push((word, true));
                }
            } else {
                buf.push('*');
                buf.push_str(&inner);
            }
        } else {
            buf.push(c);
        }
    }
    flush_word_buf(&mut buf, &mut out);
    out
}

fn flush_word_buf(buf: &mut String, out: &mut Vec<(String, bool)>) {
    for w in buf.split(|c: char| !(c.is_ascii_lowercase() || c == '\'' || c == '-')) {
        if !w.is_empty() {
            out.push((w.to_string(), false));
        }
    }
    buf.clear();
}

/// Modifiers and light verbs (not the nuclear accent, and not function words which are already stress 0).
fn is_light_word(w: &str) -> bool {
    matches!(
        w,
        "very" | "just" | "really" | "quite" | "still" | "also" | "even" | "only" | "rather" | "almost" | "often" | "always" | "never" | "said" | "went" | "came" | "got" | "made" | "took" | "looked" | "seemed" | "seems" | "kept" | "lets" | "let"
    )
}

/// Heads that license a pre-head degree "too" ("too late", "too much"). Phrase-final "too"
/// is absent here so the vague-adverb tail can still take it.
const DEGREE_HEADS: &str = "much many few little far long soon late early fast hard well badly often";
/// "not" stays in the background before these and lets the degree word carry the head.
const NOT_DEGREE: &str = "very too so quite really just even only rather almost enough";
/// Degree modifiers whose non-final primary vowel gently compresses in context without
/// touching reporting/light verbs ("said", "made") or repeated given content nouns.
const LIGHT_DEGREE: &str = "very just really quite still also even only rather almost";

fn prehead_degree_too(said: &[String], tags: &[Pos], k: usize) -> bool {
    said[k] == "too"
        && k + 1 < said.len()
        && (matches!(tags[k + 1], Pos::Adj | Pos::Adv | Pos::Num) || listed(DEGREE_HEADS, &said[k + 1]))
}

fn set_vowel_prosody(ws: &mut [Segment], stress: u8, role: u8) {
    if let Some(s) = ws.iter_mut().find(|s| is_vowel(&s.ipa)) {
        s.stress = Some(stress);
        s.pitch_role = role;
    }
}

fn scale_primary_vowel(ws: &mut [Segment], stressed_only: bool, factor: f64) {
    for s in ws.iter_mut() {
        if is_vowel(&s.ipa) && s.length.is_none() && (!stressed_only || s.stress == Some(1)) {
            s.length = Some(factor);
        }
    }
}

/// "not" stays a function word in `word()`. Running speech promotes it only from the phrase.
fn contextual_not(ws: &mut [Segment], said: &[String], tags: &[Pos], k: usize) {
    let next = said.get(k + 1).map(String::as_str);
    let next_tag = tags.get(k + 1).copied();
    if next.is_some_and(|w| listed(NOT_DEGREE, w)) {
        // Before the degree word the vowel stays unstressed and gently shortens.
        set_vowel_prosody(ws, 0, 3);
        scale_primary_vowel(ws, false, 0.80);
    } else if k + 1 == said.len() || next == Some("to") {
        set_vowel_prosody(ws, 1, 0);
    } else if next.is_some_and(|w| !is_function_word(w))
        && next_tag.is_some_and(|t| matches!(t, Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::VerbIng | Pos::Adj | Pos::Adv))
    {
        set_vowel_prosody(ws, 1, 3);
    }
}

/// Standalone "no" is the accent. "no" before a noun, adjective, or adverb is light.
fn contextual_no(ws: &mut [Segment], said: &[String], tags: &[Pos], k: usize) {
    if k + 1 == said.len() {
        set_vowel_prosody(ws, 1, 0);
    } else if tags.get(k + 1).is_some_and(|t| matches!(t, Pos::Noun | Pos::Adj | Pos::Adv)) {
        set_vowel_prosody(ws, 1, 3);
    }
}

/// Restores a function-word vowel reduced to schwa back to full /æ/ (preserving any
/// custom dictionary entry whose vowel was not reduced to /ə/).
fn unreduce_ae(ws: &mut [Segment]) {
    for s in ws.iter_mut() {
        if is_vowel(&s.ipa) && base_of(&s.ipa) == "ə" {
            s.ipa = variant_of("æ").to_string();
        }
    }
}

/// Demonstrative "that" (determiner, pronoun, or degree adverb) keeps its full /æ/ vowel
/// and light stress; the complementizer/relative pronoun ("said that...", "things that...",
/// "streak that glowed", "teaches us that humans") stays weak /ðət/. Non-final demonstrative
/// "that" trims Klatt's long /æ/ (~188 ms) down to a crisp ~117 ms so it stays distinct from
/// both "the" (/ðə/) and long content words like "last". Citation `word("that", true)` stays
/// untouched.
fn contextual_that(ws: &mut [Segment], said: &[String], tags: &[Pos], k: usize) {
    let prev = k.checked_sub(1).and_then(|j| said.get(j)).map(String::as_str);
    let prev_tag = k.checked_sub(1).and_then(|j| tags.get(j)).copied();
    let next = said.get(k + 1).map(String::as_str);
    let next_tag = tags.get(k + 1).copied();
    let looks_plural_noun = next_tag == Some(Pos::Noun)
        && next.is_some_and(|w| {
            w.len() > 3
                && w.ends_with('s')
                && !w.ends_with("ss")
                && !w.ends_with("us")
                && !w.ends_with("is")
                && !matches!(
                    w,
                    "news" | "series" | "species" | "lens" | "chaos" | "christmas" | "physics" | "politics" | "economics"
                )
        });
    // Singular demonstrative "that" cannot modify a plural noun ("teaches us that humans"),
    // nor a finite verb ("streak that glowed").
    let det_head = next_tag.is_some_and(|t| matches!(t, Pos::Noun | Pos::Adj | Pos::Num))
        && !(looks_plural_noun
            && k > 0
            && prev_tag != Some(Pos::Adp)
            && !prev.is_some_and(|w| matches!(w, "all" | "half" | "both")));
    let is_det = det_head
        && (tags[k] == Pos::Det
            || k == 0
            || (prev_tag == Some(Pos::Adp) && !matches!(prev, Some("except" | "save" | "given")))
            || prev.is_some_and(|w| matches!(w, "all" | "half" | "both")));
    let is_adv = (tags[k] == Pos::Adv && next_tag.is_some_and(|t| matches!(t, Pos::Adj | Pos::Adv)))
        || next.is_some_and(|w| listed(DEGREE_HEADS, w) || matches!(w, "bad" | "good" | "big" | "small" | "old" | "high" | "low"));
    let is_dem_pron = k + 1 == said.len()
        || (k == 0 && next_tag.is_some_and(|t| matches!(t, Pos::Aux | Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg)))
        || (prev_tag == Some(Pos::Adp)
            && !matches!(prev, Some("in" | "except" | "save" | "given"))
            && matches!(tags[k], Pos::Det | Pos::Pron))
        || (tags[k] == Pos::Pron
            && prev_tag != Some(Pos::Noun)
            && !prev.is_some_and(|w| {
                matches!(w, "all" | "everything" | "anything" | "something" | "nothing" | "none" | "one" | "those")
            })
            && next_tag.is_some_and(|t| matches!(t, Pos::Aux | Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::Adp | Pos::Conj)));
    if is_det || is_adv || is_dem_pron {
        unreduce_ae(ws);
        set_vowel_prosody(ws, 1, 3);
        if k + 1 < said.len() {
            scale_primary_vowel(ws, true, 0.62);
        }
    }
}

/// Demonstrative "this" keeps light stress in running speech (matching "these"/"those"
/// without stealing nuclear pitch accent from the head noun). Before an initial /s/
/// ("this solution", "this swallow"), its coda /s/ keeps a moderate share instead of
/// collapsing into a single /s/ under cross-word coalescence. Citation `word("this", true)`
/// stays untouched.
fn contextual_this(ws: &mut [Segment], next_starts_s: bool) {
    set_vowel_prosody(ws, 1, 3);
    if next_starts_s
        && let Some(last) = ws.last_mut()
        && last.ipa == "s"
        && last.length.is_none()
    {
        last.length = Some(0.68);
    }
}

/// Lexical main-verb "had" ("I had a memo", "had school", "had to go") keeps its full /æ/
/// vowel and light-verb stress (like "got"/"made"/"took"); past-perfect auxiliary "had"
/// ("they had left", "had been", "had already gone") stays weak /həd/.
fn contextual_had(ws: &mut [Segment], said: &[String], tags: &[Pos], k: usize) {
    let Some(next) = said.get(k + 1).map(String::as_str) else { return };
    let Some(next_tag) = tags.get(k + 1).copied() else { return };
    if matches!(next_tag, Pos::VerbPast)
        || matches!(next, "been" | "not" | "never" | "done" | "gone" | "seen" | "become" | "come" | "run")
    {
        return;
    }
    let nominal_obj = matches!(next_tag, Pos::Det | Pos::Noun | Pos::Adj | Pos::Num)
        || next == "to"
        || listed(
            "no some any many much little few more most enough nothing something anything everything none one another such",
            next,
        )
        || (tags[k] != Pos::Aux && matches!(next_tag, Pos::Pron | Pos::Adp));
    if nominal_obj {
        unreduce_ae(ws);
        set_vowel_prosody(ws, 1, 3);
        scale_primary_vowel(ws, true, 0.72);
    }
}

/// Non-contrastive temporal, locative or discourse tails. "there" is intentionally absent
/// (experiment 223).
fn is_vague_adverb(w: &str) -> bool {
    matches!(w, "today" | "tonight" | "yesterday" | "tomorrow" | "now" | "again" | "too" | "either" | "though" | "anyway" | "already" | "yet" | "here")
}

fn is_content_word(w: &str) -> bool {
    !is_function_word(w)
}

fn content_stem(w: &str) -> String {
    let w = w.strip_suffix("'s").unwrap_or(w);
    if w.len() > 4 && w.ends_with("ies") {
        return format!("{}y", &w[..w.len() - 3]);
    }
    if w.len() > 4 && w.ends_with("es") && !w.ends_with("ss") {
        return w[..w.len() - 2].to_string();
    }
    if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") {
        return w[..w.len() - 1].to_string();
    }
    w.to_string()
}

fn ends_sentence(delim: &str) -> bool {
    delim.is_empty() || delim.chars().any(|c| matches!(c, '.' | '!' | '?'))
}

/// Auxiliaries that keep a full vowel and primary stress when they are the last
/// word before phrase punctuation and the complement is missing ("to be,",
/// "I will."). A verb or adjective still in the phrase ("to be sure", "will go")
/// stays weak. Across a comma, semicolon, colon, or dash, a verb or adjective
/// that opens the next chunk is that complement and stays weak too. The next
/// sentence after `.` `?` `!` is not the complement.
const STRANDED_AUX: &str = "be do does did have has had is are was were will would should could";

fn phrase_boundary_delim(delim: &str) -> bool {
    let marks: Vec<char> = delim.chars().filter(|c| !c.is_whitespace()).collect();
    if marks.is_empty() {
        return false;
    }
    // "I will..." still introduces more speech, as sentence-final "can" does.
    if marks.iter().all(|c| *c == '.') && marks.len() >= 3 {
        return false;
    }
    marks.iter().all(|c| matches!(c, ',' | ';' | ':' | '.' | '?' | '!' | '—'))
}

/// A clause-internal boundary. The next word can still be this auxiliary's complement.
fn clause_internal_delim(delim: &str) -> bool {
    delim.chars().any(|c| matches!(c, ',' | ';' | ':' | '—')) && !delim.chars().any(|c| matches!(c, '.' | '!' | '?'))
}

fn predicate_complement(pos: Pos) -> bool {
    matches!(pos, Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::VerbIng | Pos::Adj)
}

fn next_phrase_head(parts: &[String], from: usize) -> Option<Pos> {
    for p in parts.iter().skip(from) {
        if p.is_empty() || p.chars().all(english_phrase_punct) {
            continue;
        }
        let words = split_words(p);
        if words.is_empty() {
            continue;
        }
        let refs: Vec<&str> = words.iter().map(|(w, _)| w.as_str()).collect();
        return pos_tagger::tag_sentence(&refs).into_iter().next();
    }
    None
}

struct WordProsody {
    primary: Option<usize>,
}

fn word_ranges(segs: &[Segment]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    for (i, s) in segs.iter().enumerate() {
        if s.word_end == Some(true) {
            ranges.push((start, i + 1));
            start = i + 1;
        }
    }
    ranges
}

fn set_role(seg: &mut Segment, role: u8) {
    if seg.pitch_role == 1 {
        return;
    }
    match role {
        3 if seg.pitch_role == 0 => seg.pitch_role = 3,
        4 => seg.pitch_role = 4,
        _ => {}
    }
}

/// A lexical head that can license a post-nuclear tail: a primary-stressed content word that is
/// not itself a verb, a light modifier, or one of the vague tails. "Come here" has no such head,
/// so "here" stays the focus.
fn is_semantic_head(words: &[String], j: usize, has_primary: bool) -> bool {
    if !has_primary {
        return false;
    }
    let w = words[j].as_str();
    w != "there" && !is_function_word(w) && !is_vague_adverb(w) && !is_light_word(w) && !is_finite_verb(words, j)
}

/// A content verb, including an -ing form ("coming"), but not an auxiliary.
fn is_content_verb(words: &[String], j: usize) -> bool {
    let w = words[j].as_str();
    if is_function_word(w) || is_aux_word(w) || w == "there" {
        return false;
    }
    if is_finite_verb(words, j) {
        return true;
    }
    let Some(stem) = w.strip_suffix("ing").filter(|s| s.len() >= 2) else { return false };
    if listed(VERB_LEMMA, stem) || listed(VERB_LEMMA, &format!("{stem}e")) {
        return true;
    }
    let b = stem.as_bytes();
    if b.len() >= 3 && b[b.len() - 1] == b[b.len() - 2] && !matches!(b[b.len() - 1], b'a' | b'e' | b'i' | b'o' | b'u') {
        return listed(VERB_LEMMA, &stem[..stem.len() - 1]);
    }
    false
}

/// Repeated content words and trailing vague adverbials (experiment 228 track 3). A repeat that
/// is not the only accent in the phrase drops to the light tier, and a repeat or vague tail that
/// would otherwise take the nuclear accent yields it to the fresher word before it. "there" is
/// never retagged. The memory resets at `.` `!` `?`, not at a comma.
fn apply_track3(phrases: &mut [Phrase], seen: &mut HashSet<String>) {
    for phrase in phrases {
        let ranges = word_ranges(&phrase.segments);
        if ranges.len() != phrase.words.len() || ranges.is_empty() {
            continue;
        }
        let info: Vec<WordProsody> = ranges
            .iter()
            .map(|(lo, hi)| WordProsody {
                primary: (*lo..*hi).find(|&i| is_vowel(&phrase.segments[i].ipa) && phrase.segments[i].stress == Some(1)),
            })
            .collect();
        let last_primary = info.iter().rposition(|w| w.primary.is_some());
        let mut fresh = false;
        for (wi, word) in phrase.words.iter().enumerate() {
            let content = is_content_word(word);
            let stem = content_stem(word);
            let given = content && seen.contains(&stem);
            if given && word != "there" {
                if let Some(pi) = info[wi].primary {
                    let is_last = Some(wi) == last_primary;
                    if is_last && fresh {
                        set_role(&mut phrase.segments[pi], 4);
                    } else if !is_last {
                        set_role(&mut phrase.segments[pi], 3);
                    }
                }
            }
            if content && info[wi].primary.is_some() && !given {
                fresh = true;
            }
            if content {
                seen.insert(stem);
            }
        }
        // Deaccenting "tomorrow" in a yes/no question dropped ynq UTMOS (experiment 234).
        if !phrase.intonation.is_question() {
            let mut v = phrase.words.len();
            while v > 0 && is_vague_adverb(&phrase.words[v - 1]) {
                v -= 1;
            }
            let head = v > 0 && v < phrase.words.len() && (0..v).any(|j| is_semantic_head(&phrase.words, j, info[j].primary.is_some()));
            if head {
                for j in v..phrase.words.len() {
                    if let Some(pi) = info[j].primary {
                        set_role(&mut phrase.segments[pi], 4);
                    }
                }
            }
        }
    }
}

/// Mark up to two content primaries at the end of a pole (`pitch_role` 2).
/// Given (4), light (3) and explicit focus (1) are left alone.
fn mark_contrast_pole(phrase: &mut Phrase, words_from: usize) {
    let ranges = word_ranges(&phrase.segments);
    if ranges.len() != phrase.words.len() || words_from >= phrase.words.len() {
        return;
    }
    let mut picked: Vec<usize> = Vec::new();
    for i in (words_from..phrase.words.len()).rev() {
        let w = phrase.words[i].as_str();
        if is_function_word(w) || w == "not" {
            if !picked.is_empty() {
                break;
            }
            continue;
        }
        if is_content_verb(&phrase.words, i) && !picked.is_empty() {
            break;
        }
        picked.push(i);
        if picked.len() >= 2 {
            break;
        }
    }
    for wi in picked {
        let (lo, hi) = ranges[wi];
        if let Some(s) = phrase.segments[lo..hi].iter_mut().find(|s| is_vowel(&s.ipa) && s.stress == Some(1) && s.pitch_role == 0) {
            s.pitch_role = 2;
        }
    }
}

/// "X, not Y" and "not X, Y": both contrasted heads stay prominent.
fn apply_contrast(phrases: &mut [Phrase]) {
    for i in 0..phrases.len() {
        if phrases[i].intonation.is_question() {
            continue;
        }
        let starts_not = phrases[i].words.first().is_some_and(|w| w == "not");
        if !starts_not {
            continue;
        }
        if i > 0 && !phrases[i - 1].intonation.is_question() {
            mark_contrast_pole(&mut phrases[i - 1], 0);
            mark_contrast_pole(&mut phrases[i], 0);
        }
        if i + 1 < phrases.len() && !phrases[i + 1].intonation.is_question() {
            mark_contrast_pole(&mut phrases[i], 0);
            mark_contrast_pole(&mut phrases[i + 1], 0);
        }
    }
}

impl EnglishG2P {
    pub fn new() -> EnglishG2P {
        EnglishG2P::default()
    }

    pub fn is_loaded(&self) -> bool {
        self.dict.is_some()
    }

    /// The dictionary as text ("word\tPHONES" lines, i.e. `public/data/cmudict.txt.gz` gunzipped).
    pub fn load_dict(&mut self, text: &str) {
        let mut m = HashMap::new();
        for line in text.split('\n') {
            if let Some(tab) = line.find('\t')
                && tab > 0
            {
                m.insert(line[..tab].to_string(), line[tab + 1..].to_string());
            }
        }
        self.dict = Some(m);
    }

    /// Optional CMUdict-trained Pure-Rust Neural G2P (`CHGP0001` gunzipped) for OOV fallback.
    pub fn load_neural_g2p(&mut self, bytes: &[u8]) -> Result<(), String> {
        let model = super::neural_g2p::NeuralG2P::from_bytes(bytes)?;
        self.neural_g2p = Some(std::sync::Arc::new(model));
        Ok(())
    }

    /// Text → phrases of segments (with rule-based automatic phrase cuts for offline fallback).
    pub fn to_phrases(&self, text: &str) -> Vec<Phrase> {
        self.to_phrases_inner(text, true)
    }

    /// Text → phrases split only on explicit punctuation (no hardcoded verb/subject/preposition
    /// auto-cuts). Used when neural phrasing (`G384` `HeadPause`) decides prosodic breaks directly.
    pub fn to_phrases_raw(&self, text: &str) -> Vec<Phrase> {
        self.to_phrases_inner(text, false)
    }

    fn to_phrases_inner(&self, text: &str, auto_cuts: bool) -> Vec<Phrase> {
        let mut phrases: Vec<Phrase> = Vec::new();
        let straight = text.replace('’', "'");
        let dashes = spoken_dashes(&straight, self.dict.as_ref());
        let normalized = expand_numbers(&expand_personal_titles(&dashes));
        // split on phrase punctuation, keeping the delimiter
        let parts = split_keeping(&normalized, english_phrase_punct);
        let mut words: Vec<(String, bool)> = Vec::new();
        // Content-word stems already said in this sentence. Reset on . ! ? so a new sentence
        // can accent the same word again. Commas are not a reset (experiment 228 track 3).
        let mut seen: HashSet<String> = HashSet::new();
        let mut wh_list = false;
        let mut flush = |delim: &str, words: &mut Vec<(String, bool)>, phrases: &mut Vec<Phrase>, list_after: bool, next_head: Option<Pos>| {
            let follows_wh_colon = std::mem::take(&mut wh_list);
            if words.is_empty() {
                return;
            }
            let mut segs: Vec<Segment> = Vec::new();
            // the words said: a token with no sound ("--", a lone apostrophe) is left out, so
            // the n-th word ends at the n-th word end
            let mut said: Vec<String> = Vec::new();
            let mut focus_said: Vec<bool> = Vec::new();
            let mut spoken: Vec<Vec<Segment>> = Vec::new();
            let mut tags: Vec<Pos> = Vec::new();
            let refs: Vec<&str> = words.iter().map(|(w, _)| w.as_str()).collect();
            let tags_all = pos_tagger::tag_sentence(&refs);
            for (i, (w, focused)) in words.iter().enumerate() {
                let prev = if i > 0 { words[i - 1].0.as_str() } else { "" };
                let next = words.get(i + 1).map(|(n, _)| n.as_str()).unwrap_or("");
                // With its complement omitted, a sentence-final modal takes
                // its full vowel: "We do what we can." Before a comma with a
                // non-predicate continuation ("what it can, the alchemist said")
                // it is also stranded, while "If you can, bring..." and "We can..."
                // still introduce their complement.
                let final_can = w == "can"
                    && i + 1 == words.len()
                    && ((listed("i you he she we they it", prev)
                        && delim.is_empty()
                        && !normalized.trim_end().trim_end_matches(['"', '\'', '”']).ends_with('…'))
                        || (phrase_boundary_delim(delim)
                            && !(clause_internal_delim(delim) && next_head.is_some_and(predicate_complement))))
                    && self.dict.as_ref().and_then(|dict| dict.get(w)).is_some_and(|entry| entry == "K AE1 N");
                // Phrase-final stranded auxiliary: the complement is omitted, so the
                // dictionary vowel stays full and stressed. "to be sure" / "will go"
                // are not last, and "to be, sure" still has an adjective complement.
                let stranded_aux = i + 1 == words.len()
                    && listed(STRANDED_AUX, w)
                    && phrase_boundary_delim(delim)
                    && !(clause_internal_delim(delim) && next_head.is_some_and(predicate_complement));
                // Sentence-final stranded "to" ("what they're up to?", "who did you talk to?")
                // takes its strong stressed /tu/ rather than reducing to schwa.
                let stranded_prep = i + 1 == words.len()
                    && w == "to"
                    && (delim.contains('?') || listed(PARTICLES, prev))
                    && (delim.chars().any(|c| matches!(c, '.' | '?' | '!'))
                        || (delim.is_empty()
                            && !normalized.trim_end().trim_end_matches(['"', '\'', '”']).ends_with('…')));
                let emphasized = *focused && is_function_word(w);
                let mut ws = if w == "used" && !focused && habitual_used(words, &tags_all, i)
                    && self.dict.as_ref().and_then(|dict| dict.get(w)).is_some_and(|entry| entry == "Y UW1 Z D")
                {
                    arpabet_to_segments("Y UW1 S")
                } else if emphasized || final_can || stranded_aux || stranded_prep {
                    self.focused_function_word(w, tags_all[i], prev, next)
                } else {
                    self.word_pos(w, true, Some(tags_all[i]), prev, next)
                };
                let Some(last) = ws.last_mut() else { continue };
                last.word_end = Some(true);
                spoken.push(ws);
                said.push(w.clone());
                tags.push(tags_all[i]);
                focus_said.push(*focused);
            }
            // Gimson's weak "to": /tə/ before a consonant or a pause, /tu/ before a vowel
            // (a sentence-final stranded "to?" / "up to" is already promoted above with stress 1).
            // Existential "there" loses stress while keeping /ɛ/ (matching TSP EH1 + R and "their");
            // locative/adverbial and phrase-final "there" keeps primary stress like "here"/"where".
            for k in 0..spoken.len() {
                if said[k] == "to"
                    && !focus_said[k]
                    && spoken[k].iter().filter(|s| is_vowel(&s.ipa)).all(|s| s.stress == Some(0))
                    && !spoken.get(k + 1).and_then(|n| n.first()).is_some_and(|f| is_vowel(&f.ipa))
                {
                    for s in spoken[k].iter_mut().filter(|s| is_vowel(&s.ipa)) {
                        s.ipa = variant_of("ə").to_string();
                    }
                } else if said[k] == "for"
                    && k > 0
                    && !focus_said[k]
                    && spoken[k].len() == 3
                    && spoken.get(k + 1).and_then(|n| n.first()).is_some_and(|f| !is_vowel(&f.ipa) && f.ipa != "ɹ")
                {
                    spoken[k].truncate(1);
                    spoken[k].push(Segment {
                        ipa: variant_of("ɚ").to_string(),
                        stress: Some(0),
                        length: Some(0.68),
                        word_end: Some(true),
                        ..Default::default()
                    });
                } else if said[k] == "there" && !focus_said[k] && there_unstressed(&said, &tags, k) {
                    for s in spoken[k].iter_mut().filter(|s| is_vowel(&s.ipa)) {
                        s.stress = Some(0);
                    }
                } else if listed(PARTICLES, &said[k])
                    && ((tags[k] == Pos::Rp && particle_licensed(&said, &tags, k))
                        || (k > 0
                            && listed("up off down away back", &said[k])
                            && listed("i'm you're he's she's it's we're they're that's there's here's what's who's", &said[k - 1])))
                {
                    let flat = spoken[k].iter().filter(|s| is_vowel(&s.ipa)).all(|s| s.stress == Some(0));
                    if flat && let Some(s) = spoken[k].iter_mut().find(|s| is_vowel(&s.ipa)) {
                        s.stress = Some(1);
                    }
                }
            }
            let next_starts_s: Vec<bool> = (0..spoken.len())
                .map(|k| spoken.get(k + 1).and_then(|n| n.first()).is_some_and(|f| f.ipa == "s"))
                .collect();
            for (k, ws) in spoken.iter_mut().enumerate() {
                if focus_said[k] {
                    let at = ws.iter().position(|s| is_vowel(&s.ipa) && s.stress == Some(1)).or_else(|| ws.iter().position(|s| is_vowel(&s.ipa)));
                    if let Some(at) = at {
                        ws[at].pitch_role = 1;
                    }
                } else if is_light_word(&said[k]) || prehead_degree_too(&said, &tags, k) {
                    for s in ws.iter_mut() {
                        if is_vowel(&s.ipa) && s.pitch_role == 0 && s.stress == Some(1) {
                            s.pitch_role = 3;
                        }
                    }
                    if k + 1 < said.len() {
                        if prehead_degree_too(&said, &tags, k) {
                            scale_primary_vowel(ws, true, 0.76);
                        } else if listed(LIGHT_DEGREE, &said[k]) {
                            scale_primary_vowel(ws, true, 0.84);
                        }
                    }
                } else if said[k] == "not" {
                    contextual_not(ws, &said, &tags, k);
                } else if said[k] == "no" {
                    contextual_no(ws, &said, &tags, k);
                } else if said[k] == "that" {
                    contextual_that(ws, &said, &tags, k);
                } else if said[k] == "this" {
                    contextual_this(ws, next_starts_s[k]);
                } else if said[k] == "had" {
                    contextual_had(ws, &said, &tags, k);
                }
            }
            apply_compounds(&mut spoken, &said, &tags);
            for mut ws in spoken {
                segs.append(&mut ws);
            }
            apply_allophones(&mut segs);
            let q = delim.contains('?');
            let pause = if delim.contains(['.', '!', '?']) {
                0.35
            } else if delim == "—" {
                0.12
            } else if !delim.is_empty() {
                0.18
            } else {
                0.3
            };
            words.clear();
            if segs.is_empty() {
                if ends_sentence(delim) {
                    seen.clear();
                }
                return;
            }
            let comma = delim.contains(',') && !delim.contains(['.', '!', '?', ';', ':']);
            let wh = (q || delim == ":") && is_wh_question(&said);
            // "Which one: red, green, or blue?" ends on the final choice. A fresh
            // polar clause after the colon ("did you buy red or blue?") gets its own rise.
            let head = usize::from(said[0] == "or");
            let list_item = follows_wh_colon
                && !said.get(head).is_some_and(|w| is_wh_word(w) || is_aux_word(w))
                && tags.get(head) != Some(&Pos::Aux);
            wh_list = (delim == ":" && wh) || (comma && list_item);
            let final_choice = list_item && said.iter().any(|w| w == "or");
            // Uncolonized "Aux pronoun … X or Y?": the first head continues, the last falls.
            let bare_or = if q && !final_choice && !wh { bare_alternative_or(&said, &tags) } else { None };
            let intonation = if q && final_choice {
                Intonation::Alternative
            } else if q && !wh {
                Intonation::Question
            } else if delim.contains('!') {
                Intonation::Exclamation
            } else if comma || delim == "—" {
                Intonation::Continuation
            } else {
                Intonation::Statement
            };
            // A short unpunctuated clause keeps a flat cut. Light cuts have no
            // pause of their own (the next onset lead is the gap, and the phrase
            // does not exhale). A heavy subject keeps 140 ms. Longer clauses,
            // subordinators, and commas keep a continuation break.
            let n0 = phrases.len();
            let verb_at = if auto_cuts { phrasing_verb(&said, &tags) } else { None };
            let soft = if auto_cuts { suppress_internal_cuts(&said, &tags) } else { false };
            let mut cuts = if auto_cuts { phrase_cuts(&said, &tags) } else { Vec::new() };
            if soft {
                for c in &mut cuts {
                    let tail = said.len() - c.0;
                    // Before a weak preposition, count the group after the verb.
                    // "She found the broken clock | in the corner" has a three-word object.
                    let short_postverbal_group = !list_after && !focus_said[c.0]
                        && is_function_word(&said[c.0]) && listed(PHRASE_PREP, &said[c.0])
                        && verb_at.is_some_and(|v| v < c.0 && c.0 - v - 1 < 5);
                    let heavy = c.0 >= 5 && tail >= 3 && !short_postverbal_group;
                    let vowel_edge = cut_ends_vowel(&segs, c.0);
                    c.1 = if heavy {
                        JUNCTURE_PAUSE
                    } else if vowel_edge && list_after {
                        LIST_VOWEL_JUNCTURE_PAUSE
                    } else if vowel_edge {
                        VOWEL_JUNCTURE_PAUSE
                    } else {
                        LIGHT_JUNCTURE_PAUSE
                    };
                }
            }
            let alt_cut = bare_or.and_then(|or_at| word_cut(&segs, or_at).filter(|&cut| cut > 0 && cut < segs.len()));
            if let Some(cut) = alt_cut {
                let or_at = bare_or.unwrap();
                phrases.push(Phrase {
                    segments: segs[..cut].to_vec(),
                    intonation: Intonation::Continuation,
                    pause: 0.12,
                    words: said[..or_at].to_vec(),
                });
                phrases.push(Phrase {
                    segments: segs[cut..].to_vec(),
                    intonation: Intonation::Alternative,
                    pause,
                    words: said[or_at..].to_vec(),
                });
            } else if auto_cuts && !push_cut_phrases(phrases, &segs, &said, &cuts, intonation, pause, soft) {
                if let Some(at) = heavy_subject(&said, verb_at)
                    && let Some(cut) = word_cut(&segs, at)
                    && cut < segs.len()
                {
                    let boundary = if soft { Intonation::Flat } else { Intonation::Continuation };
                    let bpause = if !soft {
                        SUBJECT_PAUSE
                    } else if at >= 5 && said.len() - at >= 3 {
                        JUNCTURE_PAUSE
                    } else if cut_ends_vowel(&segs, at) && list_after {
                        LIST_VOWEL_JUNCTURE_PAUSE
                    } else if cut_ends_vowel(&segs, at) {
                        VOWEL_JUNCTURE_PAUSE
                    } else {
                        LIGHT_JUNCTURE_PAUSE
                    };
                    phrases.push(Phrase { segments: segs[..cut].to_vec(), intonation: boundary, pause: bpause, words: said[..at].to_vec() });
                    phrases.push(Phrase { segments: segs[cut..].to_vec(), intonation, pause, words: said[at..].to_vec() });
                } else {
                    phrases.push(Phrase { segments: segs, intonation, pause, words: said });
                }
            } else if !auto_cuts {
                phrases.push(Phrase { segments: segs, intonation, pause, words: said });
            }
            // A short subject can have its own accent without a full continuation
            // pause. Preserve all phrase boundaries, including a later preposition.
            if let [subject, _, ..] = &mut phrases[n0..]
                && subject.words.len() == 3 && subject.pause > 0.0
                && verb_at == Some(3) && intonation == Intonation::Statement
                && !wh && !list_after && !focus_said.iter().any(|&focused| focused)
                && matches!(tags.as_slice(), [first, Pos::Adj | Pos::Noun | Pos::Num, Pos::Noun,
                    Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::Aux, ..]
                    if *first == Pos::Det || (*first == Pos::Pron && listed("my your his her its our their", &subject.words[0])))
            {
                subject.pause = COMPACT_SUBJECT_PAUSE;
            }
            apply_track3(&mut phrases[n0..], &mut seen);
            mark_question_tag(phrases, n0);
            mark_wh_fall(phrases, n0, q);
            if ends_sentence(delim) {
                seen.clear();
            }
        };
        let mut sentence_start = 0;
        for (idx, part) in parts.iter().enumerate() {
            if !part.is_empty() && part.chars().all(english_phrase_punct) {
                flush(part, &mut words, &mut phrases, following_is_item_list(&parts, idx), next_phrase_head(&parts, idx + 1));
                if ends_sentence(part) {
                    apply_contrast(&mut phrases[sentence_start..]);
                    shape_reduplicated_interjections(&mut phrases[sentence_start..]);
                    sentence_start = phrases.len();
                }
            } else {
                words.extend(split_words(part));
            }
        }
        flush("", &mut words, &mut phrases, false, None);
        apply_contrast(&mut phrases[sentence_start..]);
        shape_reduplicated_interjections(&mut phrases[sentence_start..]);
        // A phrase pause is already a boundary. The hiatus stop belongs only
        // inside a phrase: across a cut, the next phrase's breath lead phonates
        // and the stop releases as a consonant ("river | eats" → beats).
        let weak_article = self.dict.as_ref().and_then(|d| d.get("the")).is_some_and(|entry| entry == "DH AH0");
        for phrase in &mut phrases {
            apply_vowel_junctures(phrase, weak_article);
        }
        phrases
    }

    /// One word → segments with lexical stress. `reduce`: weak forms of function words (speech).
    pub fn word(&self, w: &str, reduce: bool) -> Vec<Segment> {
        self.word_pos(w, reduce, None, "", "")
    }

    /// A focused function word uses its stressed pronunciation. The bundled dictionary's
    /// first entries for these four words are weak. A caller's different entry takes priority.
    fn focused_function_word(&self, w: &str, pos: Pos, prev: &str, next: &str) -> Vec<Segment> {
        let entry = self.dict.as_ref().and_then(|dict| dict.get(w)).map(String::as_str);
        let strong = match (w, entry) {
            ("a", Some("AH0")) => "EY1",
            ("the", Some("DH AH0")) => "DH IY1",
            ("and", Some("AH0 N D")) => "AE1 N D",
            ("in", Some("IH0 N")) => "IH1 N",
            _ => return self.word_pos(w, false, Some(pos), prev, next),
        };
        arpabet_to_segments(strong)
    }

    /// `pos` selects homograph readings in sentence context. `None` is citation form.
    fn word_pos(&self, w: &str, reduce: bool, pos: Option<Pos>, prev: &str, next: &str) -> Vec<Segment> {
        let lower = w.to_lowercase();
        let clean = lower.trim_matches('\'');
        let entry = homograph_phones(clean, pos, prev, next).or_else(|| self.dict.as_ref().and_then(|d| d.get(clean)).map(String::as_str));
        if let Some(entry) = entry.filter(|e| !e.is_empty()) {
            let mut segs = arpabet_to_segments(entry);
            // Contractions lose the dictionary stress-1 and keep the vowel. Citation
            // and singing pass reduce=false and stay stressed.
            if reduce && is_clitic_function(clean) {
                for s in segs.iter_mut() {
                    if is_vowel(&s.ipa) {
                        s.stress = Some(0);
                    }
                }
            // A noun homograph of a function word ("does" the plural of "doe") keeps its vowel.
            } else if reduce && is_function_word(clean) && !listed(STRONG_FORMS, clean) && pos != Some(Pos::Noun) {
                let nv = segs.iter().filter(|s| is_vowel(&s.ipa)).count();
                for s in segs.iter_mut() {
                    s.stress = Some(0);
                    // short function words reduce toward schwa ("of" → əv, "and" → ənd), except /i ɪ eɪ aɪ oʊ/
                    // A medial choice can keep its rounded nucleus without acquiring an accent.
                    if nv == 1
                        && !(clean == "or" && !prev.is_empty() && !next.is_empty())
                        && let Some(r) = reduce_vowel(&s.ipa)
                        && !["you", "do", "to", "who", "not", "no"].contains(&clean)
                    {
                        s.ipa = r.to_string();
                    }
                }
            }
            // Strong forms stay unreduced (ɑ, ɪ, aɪ, …) but unstressed: Klatt's
            // unstressed duration and no pitch accent. A coda /t d/ flaps across
            // the word boundary only before a reduced vowel, so `on` keeps /d/.
            if reduce && listed(STRONG_FORMS, clean) {
                for s in segs.iter_mut() {
                    if is_vowel(&s.ipa) {
                        s.stress = Some(0);
                    }
                }
            }
            // Running speech says the article "a", and a word-initial unstressed a- (apart,
            // across, about), as ɐ. Only the reduced AH0: singing keeps ə.
            if reduce && clean.starts_with('a') && entry.split(js_is_space).next() == Some("AH0") {
                if let Some(s) = segs.first_mut()
                    && base_of(&s.ipa) == "ə"
                {
                    s.ipa = variant_of("ɐ").to_string();
                }
            }
            // Productive negative/reversive `un-` keeps full /ʌ/ quality (rather than schwa,
            // which before /n/ in `untrustworthy` merges perceptually with "and").
            if reduce
                && let Some(rest) = clean.strip_prefix("un")
                && rest.len() >= 2
                && entry.starts_with("AH0 N ")
                && !clean.starts_with("under")
                && !matches!(
                    clean,
                    "unless"
                        | "until"
                        | "unto"
                        | "uno"
                        | "unify"
                        | "union"
                        | "unions"
                        | "unison"
                        | "unit"
                        | "units"
                        | "unite"
                        | "united"
                        | "unites"
                )
                && (self.dict.as_ref().is_some_and(|d| d.contains_key(rest)) || self.morphological(rest, 1).is_some())
                && let Some(s) = segs.first_mut()
                && base_of(&s.ipa) == "ə"
            {
                s.ipa = variant_of("ʌ").to_string();
            }
            // Unstressed word-initial `en-` (`EH0 N` before stem, e.g. enslaved/endure/enforce)
            // undergoes the English weak-vowel raising to /ɪ/ before coda /n/; unreduced
            // singing (`reduce == false`) preserves /ɛ/.
            if reduce
                && let Some(rest) = clean.strip_prefix("en")
                && rest.len() >= 3
                && entry.starts_with("EH0 N ")
                && !matches!(clean, "ennui" | "enroute" | "enchilada" | "enrico" | "enrile" | "enrique")
                && let Some(s) = segs.first_mut()
                && base_of(&s.ipa) == "ɛ"
            {
                s.ipa = variant_of("ɪ").to_string();
            }
            // Inflected/derived `re-` entries in CMUdict (`revives`, `recedes`, `relieves`, `repeals`)
            // sometimes annotate `R IY0` where the base dictionary stem (`revive`, `recede`, ...)
            // uses `R IH0`; align in running speech so `tea revives` doesn't merge into `teary`.
            if reduce
                && clean.starts_with("re")
                && entry.starts_with("R IY0 ")
                && segs.get(1).is_some_and(|s| base_of(&s.ipa) == "i")
                && let Some(dict) = self.dict.as_ref()
            {
                let has_ih_stem = ["s", "es", "ed", "d", "ing", "ly", "al", "als", "ment", "ments"].iter().any(|suf| {
                    clean.strip_suffix(suf).is_some_and(|st| {
                        let st_e = if matches!(*suf, "es" | "ed" | "ing" | "al" | "als") && !dict.contains_key(st) {
                            format!("{st}e")
                        } else {
                            st.to_string()
                        };
                        dict.get(st).or_else(|| dict.get(st_e.as_str())).is_some_and(|e| e.starts_with("R IH0 "))
                    })
                });
                if has_ih_stem {
                    segs[1].ipa = variant_of("ɪ").to_string();
                }
            }
            return segs;
        }
        // hyphenated compounds (before possessive recovery so exact dictionary parts like
        // `grandmother's` win over whole-compound stem stripping)
        if clean.contains('-') {
            let split_src = if !lower.starts_with('\'') && lower.ends_with("s'") { lower.as_str() } else { clean };
            let mut segments = Vec::new();
            for part in split_src.split('-') {
                let mut component = self.word(part, reduce);
                if reduce && !segments.is_empty() && let Some(first) = component.first_mut() {
                    first.component_start = true;
                }
                segments.append(&mut component);
            }
            return segments;
        }
        // possessive `'s` / `s'` on a dictionary stem ("silicon's", "memory's", "womens'")
        if let Some(segs) = self.possessive(&lower, clean, pos) {
            return segs;
        }
        // regular morphological derivation from a CMUdict stem (`slithered`, `tutting`, `farces`,
        // `decryption`, `gabonese`, `subgenre`)
        if let Some(segs) = self.morphological(clean, 0) {
            return segs;
        }
        if let Some(ng) = &self.neural_g2p
            && let Some(arpa) = ng.predict_arpabet(clean)
        {
            return arpabet_to_segments(&arpa);
        }
        letter_to_sound(clean)
    }

    /// Possessive `'s` or plural possessive `s'` missing from CMUdict (dictionary, morphological, or OOV stem).
    fn possessive(&self, lower: &str, clean: &str, pos: Option<Pos>) -> Option<Vec<Segment>> {
        let dict = self.dict.as_ref()?;
        let stem = clean.strip_suffix("'s").or_else(|| {
            (!lower.starts_with('\'') && lower.ends_with("s'") && !clean.ends_with("ss"))
                .then(|| clean.strip_suffix('s'))
                .flatten()
        })?;
        if stem.len() < 2 || stem.contains('\'') {
            return None;
        }
        let mut segs = if let Some(entry) = homograph_phones(stem, pos, "", "")
            .or_else(|| dict.get(stem).map(String::as_str))
            .filter(|e| !e.is_empty())
        {
            arpabet_to_segments(entry)
        } else if let Some(m) = self.morphological(stem, 0) {
            m
        } else if let Some(ng) = &self.neural_g2p
            && let Some(arpa) = ng.predict_arpabet(stem)
        {
            arpabet_to_segments(&arpa)
        } else {
            letter_to_sound(stem)
        };
        append_s(&mut segs);
        Some(segs)
    }

    fn lookup_stem(&self, stem: &str) -> Option<Vec<Segment>> {
        if stem.len() < 2 || is_heteronym(stem) {
            return None;
        }
        let dict = self.dict.as_ref()?;
        let entry = legacy_homograph(stem).or_else(|| dict.get(stem).map(String::as_str))?;
        (!entry.is_empty()).then(|| arpabet_to_segments(entry))
    }

    /// Resolves a bare/CVC stem before `-ed` or `-ing` (handling consonant doubling, silent `-e`,
    /// and the heteronym / ambiguous non-CVC guards that protect `prised`, `seined`, `hayseed`).
    fn resolve_cvc_stem(&self, base: &str) -> Option<Vec<Segment>> {
        if base.len() < 2 || base.ends_with('e') {
            return None;
        }
        let b = base.as_bytes();
        let last = b[b.len() - 1];
        let e_stem = format!("{base}e");
        if is_heteronym(base) || is_heteronym(&e_stem) {
            return None;
        }
        let doubled = b.len() >= 3 && last == b[b.len() - 2] && is_ascii_consonant(last);
        let silent_e_first = is_ascii_vowel(b[b.len() - 2])
            && is_ascii_consonant(last)
            && !matches!(last, b'w' | b'x' | b'y')
            && (b.len() < 3 || !is_ascii_vowel(b[b.len() - 3]));
        if doubled {
            if matches!(last, b'l' | b's' | b'f' | b'z') {
                self.lookup_stem(base)
                    .or_else(|| self.lookup_stem(&base[..base.len() - 1]))
                    .or_else(|| self.lookup_stem(&e_stem))
            } else {
                self.lookup_stem(&base[..base.len() - 1])
                    .or_else(|| self.lookup_stem(base))
                    .or_else(|| self.lookup_stem(&e_stem))
            }
        } else if silent_e_first {
            self.lookup_stem(&e_stem).or_else(|| {
                let segs = self.lookup_stem(base)?;
                let last_v = segs.iter().rev().find(|s| is_vowel(&s.ipa))?;
                (last_v.stress == Some(0)).then_some(segs)
            })
        } else {
            match (self.lookup_stem(base), self.lookup_stem(&e_stem)) {
                (Some(a), Some(b)) if a != b => None,
                (Some(a), _) | (None, Some(a)) => Some(a),
                (None, None) => None,
            }
        }
    }

    /// Deterministic morphological decomposition against CMUdict stems before rule fallback:
    /// `-s/-es/-ies`, `-ed/-ied/-eed`, `-ing/-ying/-cking`, `-ly/-ily/-ically`,
    /// consonant+`t`+`ion`, `-ese`, and prefixes `sub-/de-/un-/re-`.
    fn morphological(&self, clean: &str, depth: u8) -> Option<Vec<Segment>> {
        let dict = self.dict.as_ref()?;
        if depth > 0 {
            if let Some(entry) = legacy_homograph(clean).or_else(|| dict.get(clean).map(String::as_str))
                && !entry.is_empty()
            {
                return Some(arpabet_to_segments(entry));
            }
        }
        if !clean.is_ascii() || clean.len() < 4 || !clean.bytes().all(|b| b.is_ascii_lowercase()) {
            return None;
        }
        // -s / -es / -ies
        if let Some(base) = clean.strip_suffix("ies")
            && base.len() >= 2
            && let Some(mut segs) = self.lookup_stem(&format!("{base}y"))
        {
            append_s(&mut segs);
            return Some(segs);
        }
        if let Some(stem) = clean.strip_suffix('s')
            && !clean.ends_with("ss")
            && stem.len() >= 3
            && let Some(mut segs) = self.lookup_stem(stem)
        {
            append_s(&mut segs);
            return Some(segs);
        }
        if let Some(base) = clean.strip_suffix("es")
            && !clean.ends_with("ees")
            && base.len() >= 2
        {
            let b = base.as_bytes();
            let stem_segs = self
                .lookup_stem(base)
                .filter(|segs| segs.last().is_some_and(|s| is_sibilant(&s.ipa) || is_vowel(&s.ipa)))
                .or_else(|| {
                    (b.len() >= 3 && b[b.len() - 1] == b[b.len() - 2] && matches!(b[b.len() - 1], b's' | b'z'))
                        .then(|| self.lookup_stem(&base[..base.len() - 1]))
                        .flatten()
                        .filter(|segs| segs.last().is_some_and(|s| is_sibilant(&s.ipa)))
                });
            if let Some(mut segs) = stem_segs {
                append_s(&mut segs);
                return Some(segs);
            }
        }
        // -ed / -ied / -eed
        if let Some(base) = clean.strip_suffix("ied")
            && base.len() >= 2
            && let Some(mut segs) = self.lookup_stem(&format!("{base}y"))
        {
            append_ed(&mut segs);
            return Some(segs);
        }
        if clean.ends_with("eed")
            && clean.len() > 4
            && let Some(mut segs) = self.lookup_stem(&clean[..clean.len() - 1])
        {
            append_ed(&mut segs);
            return Some(segs);
        }
        if let Some(base) = clean.strip_suffix("ed")
            && !clean.ends_with("eed")
            && let Some(mut segs) = self.resolve_cvc_stem(base)
        {
            append_ed(&mut segs);
            return Some(segs);
        }
        // -ing / -ying / -cking
        if let Some(base) = clean.strip_suffix("ying")
            && base.len() >= 2
            && let Some(mut segs) = self.lookup_stem(&format!("{base}ie"))
        {
            push_seg(&mut segs, variant_of("ɪ"));
            push_seg(&mut segs, "ŋ");
            return Some(segs);
        }
        if clean.ends_with("cking")
            && clean.len() > 6
            && let Some(mut segs) = self.lookup_stem(&clean[..clean.len() - 4])
        {
            push_seg(&mut segs, variant_of("ɪ"));
            push_seg(&mut segs, "ŋ");
            return Some(segs);
        }
        if let Some(base) = clean.strip_suffix("ing")
            && let Some(mut segs) = self.resolve_cvc_stem(base)
        {
            push_seg(&mut segs, variant_of("ɪ"));
            push_seg(&mut segs, "ŋ");
            return Some(segs);
        }
        // -ly / -ily / -ically
        if let Some(base) = clean.strip_suffix("ically")
            && base.len() >= 3
            && let Some(mut segs) = self.lookup_stem(&format!("{base}ic"))
        {
            push_seg(&mut segs, "l");
            push_seg(&mut segs, variant_of("i"));
            return Some(segs);
        }
        if let Some(base) = clean.strip_suffix("ily")
            && base.len() >= 2
            && let Some(mut segs) = self.lookup_stem(&format!("{base}y"))
        {
            push_seg(&mut segs, "l");
            push_seg(&mut segs, variant_of("i"));
            return Some(segs);
        }
        if let Some(base) = clean.strip_suffix("ly")
            && base.len() >= 2
        {
            if matches!(base.as_bytes().last(), Some(b'b' | b'p' | b't' | b'd' | b'g' | b'k'))
                && let Some(mut segs) = self.lookup_stem(&format!("{base}e"))
                && segs.len() >= 2
                && base_of(&segs[segs.len() - 2].ipa) == "ə"
                && segs[segs.len() - 1].ipa == "l"
            {
                segs.truncate(segs.len() - 2);
                push_seg(&mut segs, "l");
                push_seg(&mut segs, variant_of("i"));
                return Some(segs);
            }
            if let Some(mut segs) = self.lookup_stem(base) {
                if !(base.ends_with('l') && segs.last().is_some_and(|s| s.ipa == "l")) {
                    push_seg(&mut segs, "l");
                }
                push_seg(&mut segs, variant_of("i"));
                return Some(segs);
            }
        }
        // consonant + t + ion ("crypt" -> "cryption" for "decryption")
        if clean.ends_with("tion")
            && clean.len() > 6
            && is_ascii_consonant(clean.as_bytes()[clean.len() - 5])
            && let Some(mut segs) = self.lookup_stem(&clean[..clean.len() - 3])
            && segs.last().is_some_and(|s| s.ipa == "t")
        {
            segs.pop();
            let affr = segs.last().is_some_and(|s| s.ipa == "s");
            if affr {
                segs.pop();
                push_seg(&mut segs, "tʃ");
            } else {
                push_seg(&mut segs, "ʃ");
            }
            push_seg(&mut segs, variant_of("ə"));
            push_seg(&mut segs, "n");
            return Some(segs);
        }
        // -ese ("gabon" -> "gabonese")
        if let Some(base) = clean.strip_suffix("ese")
            && base.len() >= 3
        {
            let stem_segs = self.lookup_stem(base).or_else(|| self.lookup_stem(&format!("{base}e"))).or_else(|| {
                let mut s = self.lookup_stem(&format!("{base}a"))?;
                if s.last().is_some_and(|seg| is_vowel(&seg.ipa) && seg.stress == Some(0)) {
                    s.pop();
                }
                Some(s)
            });
            if let Some(mut segs) = stem_segs {
                let v_idxs: Vec<usize> = segs.iter().enumerate().filter(|(_, s)| is_vowel(&s.ipa)).map(|(idx, _)| idx).collect();
                if v_idxs.len() >= 2 && segs[*v_idxs.last().unwrap()].stress == Some(1) {
                    // Oxytone stem ("ga-BON" -> "ga-bə-NESE"): reduce the pre-tonic vowel
                    // immediately before `-ese` so it does not steal duration/prominence.
                    let last_v = *v_idxs.last().unwrap();
                    if let Some(r) = reduce_vowel(&segs[last_v].ipa) {
                        segs[last_v].ipa = r.to_string();
                    }
                    segs[last_v].stress = Some(0);
                    let first_v = v_idxs[0];
                    if base_of(&segs[first_v].ipa) == "ə" {
                        segs[first_v].ipa = variant_of("ʌ").to_string();
                    }
                    segs[first_v].stress = Some(2);
                } else {
                    for s in segs.iter_mut() {
                        if is_vowel(&s.ipa) && s.stress == Some(1) {
                            s.stress = Some(2);
                        }
                    }
                }
                segs.push(Segment { ipa: variant_of("i").to_string(), stress: Some(1), ..Default::default() });
                push_seg(&mut segs, "z");
                return Some(segs);
            }
        }
        // British -isation/-ise/-ised/-ising -> US -ization/-ize/-ized/-izing lookup or derivation
        if depth == 0 {
            for (uk, us) in [("isation", "ization"), ("isations", "izations"), ("ised", "ized"), ("ising", "izing"), ("ise", "ize")] {
                if let Some(base) = clean.strip_suffix(uk)
                    && base.len() >= 3
                {
                    let us_word = format!("{base}{us}");
                    if let Some(segs) = self.lookup_stem(&us_word).or_else(|| self.morphological(&us_word, depth + 1)) {
                        return Some(segs);
                    }
                }
            }
            if let Some(base) = clean.strip_suffix("ization").or_else(|| clean.strip_suffix("isation"))
                && base.len() >= 3
                && let Some(mut segs) = self.lookup_stem(base).or_else(|| self.lookup_stem(&format!("{base}e")))
            {
                for s in segs.iter_mut() {
                    if is_vowel(&s.ipa) && s.stress == Some(1) {
                        s.stress = Some(2);
                    }
                }
                for ph in ["ə", "z"] {
                    push_seg(&mut segs, variant_of(ph));
                }
                segs.push(Segment { ipa: variant_of("eɪ").to_string(), stress: Some(1), ..Default::default() });
                for ph in ["ʃ", "ə", "n"] {
                    push_seg(&mut segs, variant_of(ph));
                }
                return Some(segs);
            }
        }
        // common prefixes sub- / de- / un- / re- (one layer over stem or inflected stem)
        if depth == 0 {
            for (pref, phones) in [
                ("sub", &["s", "ʌ", "b"][..]),
                ("de", &["d", "ɪ"][..]),
                ("un", &["ʌ", "n"][..]),
                ("re", &["ɹ", "i"][..]),
            ] {
                if let Some(rest) = clean.strip_prefix(pref)
                    && rest.len() >= 3
                    && let Some(mut tail) = self.morphological(rest, depth + 1)
                {
                    let mut out = Vec::with_capacity(phones.len() + tail.len());
                    for (idx, &ph) in phones.iter().enumerate() {
                        let ph = if pref == "de" && idx == 1 && is_ascii_vowel(rest.as_bytes()[0]) {
                            "i"
                        } else {
                            ph
                        };
                        let ipa = variant_of(ph).to_string();
                        let stress = if pref == "sub" && is_vowel(ph) { Some(2) } else { Some(0) };
                        out.push(Segment { ipa, stress, ..Default::default() });
                    }
                    out.append(&mut tail);
                    return Some(out);
                }
            }
            // Productive scientific / combining-prefix compounds whose halves are both in CMUdict
            // (e.g. `tetrahydrate` = `tetra` + `hydrate`, `supercomputer`, `electrostatic`).
            // Restricting the left stem to combining forms prevents mis-stressing ordinary proper
            // names like `Covedale`.
            const COMBINING_PREFIXES: &str = "tetra hydro micro macro electro photo neuro multi super ultra inter trans counter over under pseudo quasi hyper hypo cyber thermo chemo chrono spectro stereo cardio gastro hemo immuno magneto mono nano paleo para penta hexa hepta octa poly proto radio semi socio techno tele video audio";
            if clean.len() >= 8 {
                for split in 4..=(clean.len() - 4) {
                    let (left, right) = clean.split_at(split);
                    if !listed(COMBINING_PREFIXES, left) {
                        continue;
                    }
                    if let (Some(mut l_segs), Some(mut r_segs)) = (self.lookup_stem(left), self.lookup_stem(right)) {
                        let r_has_stress = r_segs.iter().any(|s| is_vowel(&s.ipa) && s.stress == Some(1));
                        if r_has_stress {
                            for s in l_segs.iter_mut() {
                                if is_vowel(&s.ipa) && s.stress == Some(1) {
                                    s.stress = Some(2);
                                }
                            }
                        }
                        if let Some(first) = r_segs.first_mut() {
                            first.component_start = true;
                        }
                        l_segs.append(&mut r_segs);
                        return Some(l_segs);
                    }
                }
            }
        }
        None
    }
}

/// Known English heteronyms whose CMUdict entry stores only one reading; morphological stripping
/// skips them so inflections missing from CMUdict (`teared`, `consorts`) keep rule behavior.
fn is_heteronym(stem: &str) -> bool {
    matches!(
        stem,
        "tear"
            | "wind"
            | "lead"
            | "read"
            | "wound"
            | "bow"
            | "row"
            | "sow"
            | "live"
            | "close"
            | "use"
            | "consort"
            | "present"
            | "record"
            | "dove"
            | "bass"
    )
}

fn is_ascii_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn is_ascii_consonant(b: u8) -> bool {
    b.is_ascii_lowercase() && !is_ascii_vowel(b)
}

fn is_sibilant(ipa: &str) -> bool {
    matches!(ipa, "s" | "z" | "ʃ" | "ʒ" | "tʃ" | "dʒ")
}

fn push_seg(segs: &mut Vec<Segment>, ipa: &str) {
    segs.push(Segment { ipa: ipa.to_string(), stress: Some(0), ..Default::default() });
}

/// Appends the English `'s`/`s'` voicing allomorph: /ɪz/ after sibilants, /s/ after voiceless
/// obstruents, /z/ otherwise.
fn append_s(segs: &mut Vec<Segment>) {
    match segs.last().map(|s| s.ipa.as_str()) {
        Some(last) if is_sibilant(last) => {
            push_seg(segs, variant_of("ɪ"));
            push_seg(segs, "z");
        }
        Some("p" | "t" | "k" | "f" | "θ") => push_seg(segs, "s"),
        Some(_) => push_seg(segs, "z"),
        None => {}
    }
}

/// Appends the English `-ed` voicing allomorph: /ɪd/ after /t d/, /t/ after voiceless
/// obstruents, /d/ otherwise.
fn append_ed(segs: &mut Vec<Segment>) {
    match segs.last().map(|s| s.ipa.as_str()) {
        Some("t" | "d") => {
            push_seg(segs, variant_of("ɪ"));
            push_seg(segs, "d");
        }
        Some("p" | "k" | "f" | "θ" | "s" | "ʃ" | "tʃ") => push_seg(segs, "t"),
        Some(_) => push_seg(segs, "d"),
        None => {}
    }
}

impl WordSource for EnglishG2P {
    fn word(&self, w: &str, reduce: bool) -> Vec<Segment> {
        EnglishG2P::word(self, w, reduce)
    }
}

/// `s.split(/(<class>+)/)`: the pieces between runs of delimiter characters, with the runs.
pub(crate) fn split_keeping(s: &str, delim: fn(char) -> bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if !delim(c) {
            cur.push(c);
            continue;
        }
        out.push(std::mem::take(&mut cur));
        let mut run = String::from(c);
        while let Some(&n) = chars.peek()
            && delim(n)
        {
            run.push(n);
            chars.next();
        }
        out.push(run);
    }
    out.push(cur);
    out
}

pub fn arpabet_to_segments(phones: &str) -> Vec<Segment> {
    let mut out = Vec::new();
    // phones.trim().split(/\s+/): the empty pieces (only ever "" for a blank string) match nothing
    for ph in phones.split(js_is_space).filter(|p| !p.is_empty()) {
        // ^([A-Z]+)([012])?$
        let (base, digit) = match ph.as_bytes().last() {
            Some(d @ (b'0' | b'1' | b'2')) => (&ph[..ph.len() - 1], Some(*d)),
            _ => (ph, None),
        };
        if base.is_empty() || !base.bytes().all(|b| b.is_ascii_uppercase()) {
            continue;
        }
        let stress = match digit {
            Some(b'1') => 1,
            Some(b'2') => 2,
            _ => 0,
        };
        let Some(mut ipa) = arpa(base) else { continue };
        if base == "AH" && stress == 0 {
            ipa = variant_of("ə");
        }
        if base == "ER" && stress == 0 {
            ipa = variant_of("ɚ");
        }
        out.push(Segment { ipa: ipa.to_string(), stress: Some(if is_vowel(ipa) { stress } else { 0 }), ..Default::default() });
    }
    out
}

/// A glottal stop before a stressed vowel that starts a word after another vowel.
/// `0.035 × 0.88`: English reading runs at 0.88, so the stop comes out 35 ms (experiment 66).
const VOWEL_HIATUS_GLOTTAL: f64 = 0.035 * 0.88;
/// Same stop after an unstressed vowel ("the old", "to open"): about 16 ms at rate 0.86,
/// so the hiatus does not chop the function word off the following vowel (experiment 234).
const VOWEL_HIATUS_SOFT: f64 = 0.016 * 0.88;

/// A following vowel lax enough to license a flap across a word boundary.
/// Reduced schwa, the article's ɐ, KIT ɪ ("get it", "put it") and ɚ.
/// A full vowel (ɑ of "on", aʊ of "out") keeps the stop in read speech.
fn licenses_cross_word_flap(ipa: &str) -> bool {
    matches!(base_of(ipa), "ə" | "ɐ" | "ɪ" | "ɚ")
}

/// American English allophones: flapping and velarised coda /l/. The hiatus
/// glottal stop is applied per phrase, after phrase cuts.
fn apply_allophones(segs: &mut Vec<Segment>) {
    for i in 1..segs.len().saturating_sub(1) {
        let (prev, next) = (&segs[i - 1], &segs[i + 1]);
        let pv = is_vowel(&prev.ipa) || prev.ipa == "ɹ";
        let nv = is_vowel(&next.ipa);
        let next_stressed = next.stress.is_some_and(|s| s != 0);
        let prev_word_end = prev.word_end == Some(true);
        // Word-medial, any unstressed vowel ("water", "city"). Across a word, only a
        // reduced vowel ("got it", "at a", "put it"): a full vowel keeps /t d/
        // ("slid on"). Word-initial stops stay stops ("were disputing").
        let next_reduced = licenses_cross_word_flap(&next.ipa);
        let prev_retracted_ao = base_of(&prev.ipa) == "ɔ";
        let s = &mut segs[i];
        let cross_word_full = s.word_end == Some(true) && !next_reduced;
        // Cross-word voiceless /t/ after low-back /ɔ/ ("thought about", "bought a") fails
        // alveolar tap seal behind the retracted dorsum (`minA ~ 0.12`, sounding like /l/);
        // keep a crisp light /t/ across the boundary while leaving same-word /ɾ/ ("water") intact.
        let cross_word_back_ao_t = s.word_end == Some(true) && s.ipa == "t" && prev_retracted_ao;
        if (s.ipa == "t" || s.ipa == "d") && pv && nv && !next_stressed && !prev_word_end && !s.component_start && !cross_word_full && !cross_word_back_ao_t {
            s.ipa = "ɾ".into();
        }
    }
    for i in 0..segs.len() {
        if segs[i].ipa != "l" {
            continue;
        }
        let next_vowel = segs.get(i + 1).is_some_and(|n| is_vowel(&n.ipa));
        // coda /l/ (before a consonant, pause, or word end) is velarised
        if !next_vowel || segs[i].word_end == Some(true) {
            segs[i].ipa = "ɫ".into();
        }
    }
    // General American prevocalic /ɹ/ after a rhotic vowel inside a word (CMUdict ER0/ER1 + V:
    // "every", "memory", "delivery", "battery", "hurry", "around"). Without a consonantal /ɹ/
    // onset, the two adjacent vowels overlap and shorten the following unstressed /i/.
    let mut prevoc_r = Vec::new();
    for i in 0..segs.len().saturating_sub(1) {
        if segs[i].word_end != Some(true)
            && matches!(base_of(&segs[i].ipa), "ɚ" | "ɝ")
            && is_vowel(&segs[i + 1].ipa)
        {
            prevoc_r.push(i + 1);
        }
    }
    for at in prevoc_r.into_iter().rev() {
        segs.insert(at, Segment { ipa: "ɹ".into(), stress: Some(0), ..Default::default() });
    }
}

/// A stressed vowel starting a word after a vowel in the same phrase ("saw apples"):
/// a short glottal stop. Not used across a phrase cut.
/// The word ending at `i` (the first phone of the next word) has no primary or secondary vowel.
fn previous_word_all_unstressed(segs: &[Segment], i: usize) -> bool {
    let mut k = i;
    loop {
        if k == 0 {
            return true;
        }
        k -= 1;
        if is_vowel(&segs[k].ipa) && matches!(segs[k].stress, Some(1) | Some(2)) {
            return false;
        }
        if k == 0 || segs[k - 1].word_end == Some(true) {
            return true;
        }
    }
}

fn apply_vowel_junctures(phrase: &mut Phrase, weak_article: bool) {
    let segs = &mut phrase.segments;
    let mut words = phrase.words.iter();
    let mut start = 0;
    let mut at = Vec::new();
    for i in 1..segs.len() {
        if segs[i - 1].word_end != Some(true) {
            continue;
        }
        let word = words.next();
        let before_vowel = is_vowel(&segs[i].ipa);
        // The weak definite article is usually /ði/ before a vowel sound.
        // Use the actual onset: "the hour" and "the union" differ.
        if weak_article && before_vowel && word.is_some_and(|w| w == "the")
            && let [onset, vowel] = &mut segs[start..i]
            && onset.ipa == "ð" && base_of(&vowel.ipa) == "ə"
            && vowel.stress == Some(0) && vowel.pitch_role != 1
        {
            vowel.ipa = variant_of("i").to_owned();
        }
        start = i;
        if before_vowel
            && is_vowel(&segs[i - 1].ipa)
            && (matches!(segs[i].stress, Some(1) | Some(2)) || is_diphthong(&segs[i].ipa))
        {
            // A word ending in an unstressed vowel can still carry an earlier
            // stress ("river eats"). Keep its full glottal attack. An unstressed
            // word-initial diphthong ("hardly ideal") gets a soft separation so
            // the preceding vowel does not swallow the onglide.
            at.push((i, segs[i].stress == Some(0) || previous_word_all_unstressed(segs, i)));
        }
    }
    for (i, soft) in at.into_iter().rev() {
        let dur = if soft { VOWEL_HIATUS_SOFT } else { VOWEL_HIATUS_GLOTTAL };
        segs.insert(i, Segment { ipa: "ʔ".into(), dur: Some(dur), stress: Some(0), ..Default::default() });
    }
}

// ---------------------------------------------------------------- numbers
const ONES: [&str; 20] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
fn number_words(n: f64) -> String {
    if n < 20.0 {
        return ONES[n as usize].to_string();
    }
    if n < 100.0 {
        return TENS[(n / 10.0).floor() as usize].to_string() + &(if n % 10.0 != 0.0 { " ".to_string() + ONES[(n % 10.0) as usize] } else { String::new() });
    }
    if n < 1000.0 {
        return ONES[(n / 100.0).floor() as usize].to_string() + " hundred" + &(if n % 100.0 != 0.0 { " ".to_string() + &number_words(n % 100.0) } else { String::new() });
    }
    if n < 1e6 {
        return number_words((n / 1000.0).floor()) + " thousand" + &(if n % 1000.0 != 0.0 { " ".to_string() + &number_words(n % 1000.0) } else { String::new() });
    }
    // n.toString().split("").map((d) => ONES[+d]).join(" "): non-digits (an exponent, "Infinity") give ""
    js_integer_to_string(n).chars().map(|d| d.to_digit(10).map_or("", |k| ONES[k as usize])).collect::<Vec<_>>().join(" ")
}
/// `Number.prototype.toString` for a non-negative integer-valued double (shortest round-trip
/// digits; exponent form from 1e21).
fn js_integer_to_string(n: f64) -> String {
    if n.is_infinite() {
        return "Infinity".into();
    }
    if n < 1e21 {
        return format!("{n}");
    }
    format!("{n:e}").replacen('e', "e+", 1)
}
// A dotted title ("Mr. Smith") or dotted name initial ("W. C. Handy's", "Kenneth A. Schmied")
// belongs to the same phrase as the following name. Keep the period in an address such as
// "on Maple Dr. Turn right" and after sentence-final pronoun "I.".
fn expand_personal_titles(text: &str) -> std::borrow::Cow<'_, str> {
    let mut out = String::new();
    let mut copied = 0;
    for (dot, _) in text.match_indices('.') {
        let before = &text[..dot];
        let title = before.rsplit(|c: char| !c.is_alphanumeric() && c != '_' && c != '-').next().unwrap_or("");
        let after = &text[dot + 1..];
        let name = after.trim_start_matches([' ', '\t']);
        if after.len() == name.len() || !name.starts_with(char::is_uppercase) {
            continue;
        }
        let start = dot - title.len();
        let spoken: &str = match title {
            "Mr" => "mister",
            "Mrs" => "missus",
            "Ms" => "Ms",
            "Dr" => {
                let mut preceding = text[..start].split_whitespace().rev();
                let street_marker = |word: &str| {
                    word.ends_with(|c: char| c.is_ascii_digit())
                        || ["on", "at", "along", "down", "into", "onto", "near", "off"].iter().any(|p| word.eq_ignore_ascii_case(p))
                };
                // "On North Maple Dr." has a capitalized address marker too.
                if preceding.next().is_some_and(|word| word.starts_with(char::is_uppercase) && !street_marker(word))
                    && preceding.find(|word| !word.starts_with(char::is_uppercase) || street_marker(word)).is_some_and(street_marker)
                {
                    continue;
                }
                "doctor"
            }
            s if s.len() == 1 && s.as_bytes()[0].is_ascii_uppercase() => {
                let prev_word = text[..start].split_whitespace().next_back().unwrap_or("");
                let prev_cap = prev_word.starts_with(char::is_uppercase)
                    && !listed("vitamin grade type part section chapter appendix model class group series level phase stage plan option", &prev_word.to_lowercase());
                let next_init = name.len() >= 2
                    && name.as_bytes()[0].is_ascii_uppercase()
                    && name.as_bytes()[1] == b'.';
                // Guard against sentence-final "I." or "A." ("Neither did I. Next..."):
                // only treat as a name initial when preceded by a capitalized name/initial or
                // followed by another single-letter initial ("I. B. Singer", "Kenneth A. Schmied").
                if matches!(s, "I" | "A") && !prev_cap && !next_init {
                    continue;
                }
                // CMUdict reads bare "a" as weak indefinite article AH0; spell letter A as "ay" (EY1).
                if s == "A" { "ay" } else { s }
            }
            _ => continue,
        };
        out.push_str(&text[copied..start]);
        out.push_str(spoken);
        copied = dot + 1;
    }
    if copied == 0 {
        return std::borrow::Cow::Borrowed(text);
    }
    out.push_str(&text[copied..]);
    std::borrow::Cow::Owned(out)
}

fn expand_numbers(t: &str) -> String {
    let mut out = String::with_capacity(t.len());
    let mut digits = String::new();
    let emit = |digits: &mut String, out: &mut String| {
        if !digits.is_empty() {
            // parseInt(d, 10): the correctly rounded double
            let n: f64 = digits.parse().expect("digits");
            out.push(' ');
            out.push_str(&number_words(n));
            out.push(' ');
            digits.clear();
        }
    };
    for c in t.chars() {
        if c.is_ascii_digit() {
            digits.push(c);
        } else {
            emit(&mut digits, &mut out);
            out.push(c);
        }
    }
    emit(&mut digits, &mut out);
    out
}

// ---------------------------------------------------------------- letter-to-sound fallback
/// Compact rule set for words missing from the dictionary. Rules are tried longest-first at each
/// position; context classes: '#' word boundary, 'V' vowel letter, 'C' consonant letter.
/// (pre, grapheme, post, phones)
type Rule = (&'static str, &'static str, &'static str, &'static str);
#[rustfmt::skip]
const RULES: &[Rule] = &[
    ("", "tion", "", "ʃ ə n"), ("", "sion", "", "ʒ ə n"), ("", "ture", "", "tʃ ɚ"), ("", "ough", "#", "oʊ"), ("", "augh", "", "ɔ"),
    ("", "igh", "", "aɪ"), ("", "eigh", "", "eɪ"), ("", "tch", "", "tʃ"), ("", "dge", "", "dʒ"), ("", "sch", "", "s k"), ("", "ese", "#", "i z"),
    ("", "ch", "", "tʃ"), ("", "sh", "", "ʃ"), ("", "th", "", "θ"), ("", "ph", "", "f"), ("", "wh", "", "w"), ("", "ck", "", "k"),
    ("", "ng", "#", "ŋ"), ("", "ng", "", "ŋ g"), ("", "qu", "", "k w"), ("#", "kn", "", "n"), ("#", "wr", "", "ɹ"), ("", "gh", "", ""),
    ("", "ee", "", "i"), ("", "ea", "", "i"), ("", "oo", "", "u"), ("", "ou", "", "aʊ"), ("", "ow", "#", "oʊ"), ("", "ow", "", "aʊ"),
    ("", "oi", "", "ɔɪ"), ("", "oy", "", "ɔɪ"), ("", "ai", "", "eɪ"), ("", "ay", "", "eɪ"), ("", "au", "", "ɔ"), ("", "aw", "", "ɔ"),
    ("", "ie", "#", "aɪ"), ("", "ie", "", "i"), ("", "ei", "", "eɪ"), ("", "ey", "#", "i"), ("", "oa", "", "oʊ"), ("", "ue", "#", "u"),
    ("", "er", "#", "ɚ"), ("", "er", "C", "ɝ"), ("", "ir", "", "ɝ"), ("", "ur", "", "ɝ"), ("", "or", "", "ɔ ɹ"), ("", "ar", "", "ɑ ɹ"),
    ("", "le", "#", "ə ɫ"), ("", "ed", "#", "d"), ("", "es", "#", "z"), ("C", "s", "#", "s"), ("V", "s", "#", "z"), ("", "y", "#", "i"),
    ("#", "y", "", "j"), ("C", "y", "CC", "ɪ"), ("C", "y", "C#", "ɪ"), ("C", "y", "", "aɪ"), ("", "e", "#", ""),
    ("", "a", "CV", "eɪ"), ("", "a", "", "æ"), ("", "e", "", "ɛ"), ("", "i", "CV", "aɪ"), ("", "i", "", "ɪ"), ("", "o", "#", "oʊ"), ("", "o", "CV", "oʊ"),
    ("", "o", "", "ɑ"), ("", "u", "CV", "u"), ("", "u", "", "ʌ"), ("", "y", "", "ɪ"),
    ("", "c", "e", "s"), ("", "c", "i", "s"), ("", "c", "y", "s"), ("", "c", "", "k"), ("", "g", "e", "dʒ"), ("", "g", "i", "dʒ"), ("", "g", "", "g"),
    ("", "x", "", "k s"), ("", "j", "", "dʒ"), ("", "q", "", "k"), ("", "b", "", "b"), ("", "d", "", "d"), ("", "f", "", "f"), ("", "h", "", "h"),
    ("", "k", "", "k"), ("", "l", "", "l"), ("", "m", "", "m"), ("", "n", "", "n"), ("", "p", "", "p"), ("", "r", "", "ɹ"), ("", "s", "", "s"),
    ("", "t", "", "t"), ("", "v", "", "v"), ("", "w", "", "w"), ("", "z", "", "z"),
];
// The word is indexed in UTF-16 code units, as the JS string was.
fn is_v(ch: Option<u16>) -> bool {
    ch.is_some_and(|c| "aeiouy".bytes().any(|v| v as u16 == c))
}
fn match_ctx(word: &[u16], i: isize, ctx: &str, dir: isize) -> bool {
    if ctx.is_empty() {
        return true;
    }
    let ctx = ctx.as_bytes();
    let mut pos = i;
    for k in 0..ctx.len() {
        let c = if dir == 1 { ctx[k] } else { ctx[ctx.len() - 1 - k] };
        let ch = if pos >= 0 { word.get(pos as usize).copied() } else { None };
        if c == b'#' {
            if ch.is_some() {
                return false;
            }
        } else if c == b'V' {
            if !is_v(ch) {
                return false;
            }
        } else if c == b'C' {
            if ch.is_none() || is_v(ch) {
                return false;
            }
        } else if ch != Some(c as u16) {
            return false;
        }
        pos += dir;
    }
    true
}
fn starts_with_at(word: &[u16], i: usize, g: &str) -> bool {
    let g = g.as_bytes();
    word.len() >= i + g.len() && word[i..i + g.len()].iter().zip(g).all(|(a, b)| *a == *b as u16)
}
pub fn letter_to_sound(word: &str) -> Vec<Segment> {
    let orig = word;
    let word: Vec<u16> = word.encode_utf16().collect();
    let mut phones: Vec<&'static str> = Vec::new();
    let mut i = 0usize;
    while i < word.len() {
        let mut done = false;
        for &(pre, g, post, ph) in RULES {
            if !starts_with_at(&word, i, g) {
                continue;
            }
            if !match_ctx(&word, i as isize - 1, pre, -1) {
                continue;
            }
            if !match_ctx(&word, (i + g.len()) as isize, post, 1) {
                continue;
            }
            if !ph.is_empty() {
                phones.extend(ph.split(' ').map(variant_of));
            }
            i += g.len();
            done = true;
            break;
        }
        if !done {
            i += 1;
        }
    }
    let vowel_idxs: Vec<usize> = phones.iter().enumerate().filter(|(_, ipa)| is_vowel(ipa)).map(|(idx, _)| idx).collect();
    let stress_at = if orig.ends_with("ese") && orig.len() >= 6 {
        vowel_idxs.last().copied()
    } else if (orig.ends_with("tion") || orig.ends_with("sion")) && orig.len() > 6 && vowel_idxs.len() >= 2 {
        Some(vowel_idxs[vowel_idxs.len() - 2])
    } else {
        vowel_idxs.first().copied()
    };
    phones
        .into_iter()
        .enumerate()
        .map(|(idx, ipa)| {
            let v = is_vowel(ipa);
            let s = if v && stress_at == Some(idx) { 1 } else { 0 };
            Segment { ipa: ipa.to_string(), stress: Some(s), ..Default::default() }
        })
        .collect()
}
