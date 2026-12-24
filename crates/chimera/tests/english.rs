//! Port of tests/english.test.ts.
use chimera::phonetics::Intonation;
use chimera::phonetics::english::{EnglishG2P, base_of, letter_to_sound};
use chimera::phonetics::Segment;
use std::io::Read;
use std::sync::OnceLock;

fn g2p() -> &'static EnglishG2P {
    static G: OnceLock<EnglishG2P> = OnceLock::new();
    G.get_or_init(|| {
        let path = format!("{}/../../web/public/data/cmudict.txt.gz", env!("CARGO_MANIFEST_DIR"));
        let gz = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut text = String::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_string(&mut text).unwrap();
        let mut g = EnglishG2P::new();
        g.load_dict(&text);
        assert!(g.is_loaded());
        g
    })
}
fn ipa(s: &[Segment]) -> String {
    s.iter().map(|x| x.ipa.as_str()).collect()
}
fn base_ipa(s: &[Segment]) -> String {
    s.iter().map(|x| base_of(&x.ipa)).collect()
}

#[test]
fn personal_titles_share_the_name_phrase_and_doctor_keeps_its_vowels() {
    let g = g2p();
    for (short, spoken) in [
        ("Mr. Smith went to see Dr. Brown on Friday.", "mister Smith went to see doctor Brown on Friday."),
        ("I asked Mrs. West. Ms. Gray answered.", "I asked missus West. Ms Gray answered."),
        ("“Dr. Álvarez,” said Mr. Jones.", "“doctor Álvarez,” said mister Jones."),
    ] {
        assert_eq!(g.to_phrases(short), g.to_phrases(spoken), "{short}");
    }

    for text in ["Turn onto Elm Dr. Then stop.", "Meet at 12 North Maple Dr. Turn right.", "On North Maple Dr. Turn left."] {
        let phrases = g.to_phrases(text);
        assert!(phrases.iter().any(|phrase| phrase.words.last().is_some_and(|w| w == "dr")), "{text}");
        assert_eq!(phrases.last().unwrap().words.len(), 2);
    }
    for text in ["We printed Dr.", "Type MS. Next line.", "From Mr.\nSmith answered."] {
        assert!(!g.to_phrases(text).iter().flat_map(|p| &p.words).any(|w| w == "doctor" || w == "mister"));
    }
}

#[test]
fn a_stressed_vowel_after_a_vowel_gets_a_glottal_stop() {
    let mut g = EnglishG2P::new();
    g.load_dict("she\tSH IY1\nsaw\tS AO1\napples\tAE1 P AH0 L Z\ntake\tT EY1 K\na\tAH0\ncat\tK AE1 T\n");
    let say = |text: &str| g.to_phrases(text).iter().flat_map(|p| p.segments.iter().map(|s| s.ipa.as_str())).collect::<String>();
    assert_eq!(say("She saw apples."), "ʃi\u{0320}sɔ\u{0320}ʔæ\u{0320}pə\u{031F}ɫz");
    assert_eq!(say("Take apples."), "teɪ\u{0320}kæ\u{0320}pə\u{031F}ɫz");
    assert_eq!(say("She saw a."), "ʃi\u{0320}sɔ\u{0320}ɐ\u{031E}");
    let phrases: Vec<chimera::phonetics::planner::PhraseInput> = g
        .to_phrases("She saw apples.")
        .into_iter()
        .map(|p| chimera::phonetics::planner::PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = chimera::phonetics::planner::plan_phrases(&phrases, &chimera::phonetics::planner::PlanOptions { rate: Some(0.88), ..Default::default() });
    let stop = plan.segments.iter().find(|s| s.ipa == "ʔ").expect("glottal stop");
    let dur = stop.t1 - stop.t0;
    assert!((dur - 0.035).abs() < 0.008, "glottal stop {dur} s, wanted about 0.035");
}

#[test]
fn the_unstressed_article_follows_the_next_sound_in_its_phrase() {
    let g = g2p();
    let article = |text: &str| {
        let phrases = g.to_phrases(text);
        let mut words = phrases.iter().flat_map(|p| p.words.iter().zip(p.segments.split_inclusive(|s| s.word_end == Some(true))));
        base_ipa(words.find(|(w, _)| w.as_str() == "the").unwrap().1)
    };
    for text in ["The egg fell.", "Watch the hour pass.", "She took the orange."] {
        assert_eq!(article(text), "ði", "{text}");
    }
    for text in ["The uniform fits.", "The one you need.", "The red egg.", "We said the, and stopped."] {
        assert_eq!(article(text), "ðə", "{text}");
    }
    let letter = g.word("the", false);
    assert_eq!(base_ipa(&letter), "ðə");
    let mut custom = EnglishG2P::new();
    custom.load_dict("the\tZ AH0\nend\tEH1 N D\n");
    assert!(base_ipa(&custom.to_phrases("The end.")[0].segments).starts_with("zə"));
    custom.load_dict("the\tDH AE1\nend\tEH1 N D\n");
    assert!(base_ipa(&custom.to_phrases("The end.")[0].segments).starts_with("ðə"));
    let marked = g.to_phrases("Choose *the* apple.");
    let focus = marked.iter().flat_map(|p| &p.segments).find(|s| s.pitch_role == 1).unwrap();
    assert_eq!((base_of(&focus.ipa), focus.stress), ("i", Some(1)));
}

#[test]
fn a_phrase_pause_is_not_a_vowel_hiatus() {
    let g = g2p();
    // The pause between the phrases is the boundary. A glottal stop there rides
    // the next phrase's breath lead and is heard as a stop ("beats").
    let cut = g.to_phrases("The small river eats the black chain.");
    assert!(cut.len() >= 2, "{}", cut.iter().map(|p| p.words.join(" ")).collect::<Vec<_>>().join(" | "));
    assert_eq!(cut[0].words.last().map(String::as_str), Some("river"));
    assert_eq!(cut[1].words.first().map(String::as_str), Some("eats"));
    assert_eq!(cut[0].pause, 0.04, "a simple subject keeps a short vowel-final break");
    // A coordinate list tightens only that vowel-final flat cut. The same cut
    // with no list, and "canoe | slid", stay at 140 ms.
    let listed = g.to_phrases("The old oak tree gave us shade, comfort, and quiet.");
    assert_eq!(listed[0].words.last().map(String::as_str), Some("tree"));
    assert_eq!(listed[0].intonation, Intonation::Flat);
    assert_eq!(listed[0].pause, 0.10, "list subject cut");
    let bare = g.to_phrases("The old oak tree gave us shade.");
    assert_eq!(bare[0].pause, 0.14, "the same cut without a list stays wide");
    assert_eq!(g.to_phrases("The birch canoe slid on the smooth planks.")[0].pause, 0.14);
    assert_ne!(cut[1].segments.first().map(|s| s.ipa.as_str()), Some("ʔ"));
    let one = g.to_phrases("River eats.");
    assert_eq!(one.len(), 1);
    assert!(one[0].segments.iter().any(|s| s.ipa == "ʔ"), "{}", ipa(&one[0].segments));
}

#[test]
fn a_simple_subject_keeps_its_pitch_boundary_and_shortens_only_a_requested_pause() {
    let g = g2p();
    for (text, last, tone, pause) in [
        ("The blue sofa was by the stove.", "sofa", Intonation::Flat, 0.04),
        ("A bright lantern was hanging from a nail beside the barn door.", "lantern", Intonation::Continuation, 0.04),
        ("His green clock was broken.", "clock", Intonation::Flat, 0.0),
        ("The *blue* sofa was by the window.", "sofa", Intonation::Flat, 0.14),
    ] {
        let phrases = g.to_phrases(text);
        assert_eq!(phrases[0].words.last().unwrap(), last, "{text}");
        assert_eq!(phrases[0].intonation, tone, "{text}");
        assert_eq!(phrases[0].pause, pause, "{text}");
        assert_eq!(phrases.last().unwrap().intonation, Intonation::Statement, "{text}");
    }
}

#[test]
fn a_flat_sonorant_juncture_does_not_exhale_onto_the_next_word() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        (phrases.len(), plan_phrases(&phrases, &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(110.0), rate: Some(0.86), english_speech: true, ..Default::default() }))
    };
    // "Chicago" ends in a vowel. The flat cut must not open the glottis to 0.22 cm².
    let phrases = g.to_phrases("The tall engineer from Chicago designed a faster engine.");
    assert_eq!(phrases[0].intonation, Intonation::Flat);
    assert_eq!(phrases[0].words.last().map(String::as_str), Some("chicago"));
    let (n, plan) = plan_of("The tall engineer from Chicago designed a faster engine.");
    assert!(n >= 2);
    let exhales: Vec<_> = plan.gestures.iter().filter(|g| g.label_str() == "exhale").collect();
    assert_eq!(exhales.len(), 1, "only the true phrase end exhales");
    assert!(exhales[0].t0 > plan.segments.last().unwrap().t0 - 0.05, "exhale belongs at the end, not after Chicago");
    // A light flat cut ("canoe | slid") is the same: one exhale, at the true end,
    // and the gap is the 40 ms lead rather than a 140 ms hole.
    let canoe_phrases = g.to_phrases("The birch canoe slid on the smooth planks.");
    assert_eq!(canoe_phrases[0].pause, 0.14);
    let (_, canoe) = plan_of("The birch canoe slid on the smooth planks.");
    assert_eq!(canoe.gestures.iter().filter(|g| g.label_str() == "exhale").count(), 1);
    let gaps: Vec<f64> = canoe.segments.windows(2).map(|w| w[1].t0 - w[0].t1).filter(|g| *g > 0.05).collect();
    assert!(gaps.iter().any(|g| *g > 0.16 && *g < 0.24), "vowel-final gap keeps the 140 ms break, got {gaps:?}");
}

fn phrase_inputs(text: &str) -> Vec<chimera::phonetics::planner::PhraseInput> {
    use chimera::phonetics::planner::PhraseInput;
    g2p().to_phrases(text).into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect()
}

#[test]
fn appending_a_sentence_scales_only_its_own_gesture_ramps() {
    use chimera::phonetics::planner::{PlanOptions, plan_phrases};
    let mut phrases = phrase_inputs("Glue the sheet to the dark blue background.");
    let opts = PlanOptions { rate: Some(1.4), english_speech: true, ..Default::default() };
    let first = plan_phrases(&phrases, &opts);
    phrases.extend(phrase_inputs("The dog ran."));
    let paragraph = plan_phrases(&phrases, &opts);

    assert!(paragraph.gestures.len() > first.gestures.len());
    for (stored, solo) in paragraph.gestures.iter().zip(&first.gestures) {
        assert_eq!((stored.ramp_in, stored.ramp_out), (solo.ramp_in, solo.ramp_out));
    }
}

#[test]
fn a_flat_t_to_t_cut_shares_preparation_and_keeps_both_releases() {
    use chimera::phonetics::planner::{PlanOptions, plan_phrases};
    let phrases = phrase_inputs("Glue the sheet to the dark blue background.");
    assert_eq!(phrases.len(), 2);
    assert_eq!(phrases[0].pause, Some(0.0));
    // An explicit, neutral length keeps the ordinary standalone onset lead for comparison.
    let mut separate = phrases.clone();
    separate[0].segments.last_mut().unwrap().length = Some(1.0);
    for rate in [0.86, 4.0] {
        let opts = PlanOptions { t0: 0.05, rate: Some(rate), english_speech: true, ..Default::default() };
        let plan = plan_phrases(&phrases, &opts);
        let control = plan_phrases(&separate, &opts);
        let i = plan.segments.windows(2).position(|w| w[0].ipa == "t" && w[1].ipa == "t").unwrap();
        let coda = &control.segments[i];
        let shift = (coda.t1 - coda.t0).min(0.040);
        assert!((control.segments[i + 1].t0 - coda.t1 - 0.040).abs() < 1e-9);
        for (k, (actual, before)) in plan.segments.iter().zip(&control.segments).enumerate() {
            let advance = if k > i { shift } else { 0.0 };
            assert!((before.t0 - actual.t0 - advance).abs() < 1e-9);
            assert!((before.t1 - actual.t1 - advance).abs() < 1e-9);
        }
        assert!((control.end - plan.end - shift).abs() < 1e-9);
        // The second phrase's pressure ramps up for 40 ms before /t/ in both plans.
        for p in [&plan, &control] {
            let onset = &p.segments[i + 1];
            let breath = p.gestures.iter().find(|g| g.label_str() == "breath" && (g.t0 - onset.t0).abs() < 1e-9).unwrap();
            assert_eq!(breath.ramp_in, 0.040);
            assert!(onset.t0 >= p.segments[i].t1 - 1e-9);
        }
    }
}

#[test]
fn a_flat_k_to_r_cut_counts_the_rhotic_preparation_once() {
    use chimera::phonetics::planner::{PlanOptions, plan_phrases};
    let phrases = phrase_inputs("The long fork reads a soft hill.");
    assert_eq!((phrases[0].intonation, phrases[0].pause), (Some(Intonation::Flat), Some(0.0)));
    let mut explicit = phrases.clone();
    explicit[1].segments[0].length = Some(1.0);
    let i = phrases[0].segments.len();
    for rate in [0.86, 1.0, 4.0] {
        let opts = PlanOptions { rate: Some(rate), english_speech: true, ..Default::default() };
        let plan = plan_phrases(&phrases, &opts);
        let unshared = plan_phrases(&explicit, &opts);
        let (k, r, unshared_r) = (&plan.segments[i - 1], &plan.segments[i], &unshared.segments[i]);
        assert_eq!((k.ipa.as_str(), r.ipa.as_str()), ("k", "ɹ"));
        assert!((r.t0 - k.t1 - 0.040).abs() < 1e-9);
        assert_eq!(r.t0, unshared_r.t0);
        let length = unshared_r.t1 - unshared_r.t0;
        let shared = (length - 0.030 / rate).clamp(0.0, 0.040);
        assert!((unshared_r.t1 - r.t1 - shared).abs() < 1e-9);
        assert!((unshared.end - plan.end - shared).abs() < 1e-9);
    }
    for opts in [
        PlanOptions { english_speech: true, ipa_input: true, ..Default::default() },
        PlanOptions { english_speech: true, sung: Some(true), ..Default::default() },
        PlanOptions { english_speech: true, phone_len: Some([("ɹ".to_string(), 1.1)].into()), ..Default::default() },
    ] {
        assert_eq!(plan_phrases(&phrases, &opts).segments, plan_phrases(&explicit, &opts).segments);
    }
    let opts = PlanOptions { english_speech: true, ..Default::default() };
    let mut paused = phrases.clone();
    paused[0].pause = Some(0.14);
    let normal = plan_phrases(&paused, &opts);
    paused[1].segments[0].length = Some(1.0);
    assert_eq!(normal.segments, plan_phrases(&paused, &opts).segments);
    let mut timed = phrases;
    timed[1].segments[0].dur = Some(0.096);
    let plan = plan_phrases(&timed, &opts);
    assert!((plan.segments[i].t1 - plan.segments[i].t0 - 0.096).abs() < 1e-9);
}

#[test]
fn a_new_sentence_starts_on_the_same_clock_after_a_flat_chain() {
    use chimera::phonetics::planner::{plan_phrases, PlanOptions};
    let next = phrase_inputs("A gentle wind swept the leaves away.");
    assert!(next.iter().any(|p| p.intonation == Some(Intonation::Flat)));
    for first in ["Glue the sheet to the dark blue background.", "The paper boat floated on the lake."] {
        let first = phrase_inputs(first);
        let opts = PlanOptions { t0: 0.27, english_speech: true, rate: Some(0.86), ..Default::default() };
        let prev = plan_phrases(&first, &opts);
        let solo = plan_phrases(&next, &PlanOptions { t0: prev.end + first.last().unwrap().pause.unwrap(), ..opts.clone() });
        let mut both = first;
        both.extend(next.clone());
        let paragraph = plan_phrases(&both, &opts);
        let suffix = &paragraph.segments[prev.segments.len()..];
        assert_eq!(suffix.len(), solo.segments.len());
        for (actual, expected) in suffix.iter().zip(solo.segments) {
            assert_eq!(actual.ipa, expected.ipa);
            assert!((actual.t0 - expected.t0).abs() < 1e-9 && (actual.t1 - expected.t1).abs() < 1e-9);
        }
        let gestures = &paragraph.gestures[prev.gestures.len()..];
        assert_eq!(gestures.len(), solo.gestures.len());
        for (actual, expected) in gestures.iter().zip(&solo.gestures) {
            assert_eq!(actual.label, expected.label);
            assert!((actual.t0 - expected.t0).abs() < 1e-9 && (actual.t1 - expected.t1).abs() < 1e-9);
            for (key, target) in expected.targets.iter() {
                assert!((actual.targets.get(key).unwrap() - target).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn each_adjacent_flat_t_cut_shares_only_its_own_preparation() {
    use chimera::phonetics::planner::{PlanOptions, plan_phrases};
    let mut phrases = phrase_inputs("Glue the sheet to the dark blue background.");
    let mut middle = phrase_inputs("Take the seat.").remove(0);
    middle.intonation = Some(Intonation::Flat);
    middle.pause = Some(0.0);
    phrases.insert(1, middle);
    let mut separate = phrases.clone();
    for p in &mut separate[..2] {
        p.segments.last_mut().unwrap().length = Some(1.0);
    }
    let opts = PlanOptions { english_speech: true, ..Default::default() };
    let plan = plan_phrases(&phrases, &opts);
    let control = plan_phrases(&separate, &opts);
    let gaps: Vec<_> = plan.segments.windows(2).filter(|w| w[0].ipa == "t" && w[1].ipa == "t")
        .map(|w| w[1].t0 - w[0].t1).collect();
    assert_eq!(gaps.len(), 2);
    assert!(gaps.iter().all(|gap| gap.abs() < 1e-9), "{gaps:?}");
    assert!((control.end - plan.end - 0.080).abs() < 1e-9);
}

#[test]
fn t_cut_sharing_respects_explicit_timing_and_the_spoken_english_context() {
    use chimera::phonetics::planner::{PlanOptions, plan_phrases};
    let phrases = phrase_inputs("Glue the sheet to the dark blue background.");
    let en = PlanOptions { english_speech: true, ..Default::default() };
    let ordinary_gap = |p: &[chimera::phonetics::planner::PhraseInput], opts: &PlanOptions| {
        let mut separate = p.to_vec();
        separate[0].segments.last_mut().unwrap().length = Some(1.0);
        let plan = plan_phrases(p, opts);
        let control = plan_phrases(&separate, opts);
        assert_eq!(plan.segments, control.segments);
        assert_eq!(plan.end, control.end);
    };
    for opts in [
        PlanOptions::default(), PlanOptions { sung: Some(true), ..en.clone() },
        PlanOptions { open_end: Some(true), ..en.clone() },
        PlanOptions { phone_len: Some([("t".to_string(), 0.85)].into()), ..en.clone() },
        PlanOptions { phone_overlap: Some([("t".to_string(), 0.9)].into()), ..en.clone() },
        PlanOptions { vot: Some(0.055), ..en.clone() },
    ] {
        ordinary_gap(&phrases, &opts);
    }
    let mut explicit = phrases.clone();
    explicit[1].segments[0].vot = Some(0.055);
    ordinary_gap(&explicit, &en);
    let mut pause = phrases.clone();
    pause[0].pause = Some(0.025);
    ordinary_gap(&pause, &en);
    let mut tone = phrases;
    tone[0].intonation = Some(Intonation::Continuation);
    ordinary_gap(&tone, &en);
}

#[test]
fn dictionary_words_with_stress_and_allophones() {
    let p = &g2p().to_phrases("Hello world")[0];
    assert_eq!(ipa(&p.segments), "hə\u{031F}loʊ\u{0320}wɝ\u{031F}ɫd");
    assert_eq!(p.segments.iter().find(|s| s.ipa == "oʊ\u{0320}").unwrap().stress, Some(1));
    let w = &g2p().to_phrases("water")[0];
    assert_eq!(ipa(&w.segments), "wɔ\u{0320}ɾɚ\u{031F}");
}

#[test]
fn a_wh_choice_list_closes_on_its_final_alternative() {
    let g = g2p();
    for text in [
        "What did he choose: flat shoes or high boots?",
        "Which one will you buy: a pen, a book, or a bell?",
        "When can we meet: at noon, at dusk, or at dawn?",
    ] {
        assert_eq!(g.to_phrases(text).last().unwrap().intonation, Intonation::Alternative, "{text}");
    }
    for text in [
        "Are the pens red or blue?",
        "What do you think: did Pat bring a coat or a scarf?",
        "What do you think: did Pat bring a coat, a vest, or both?",
        "Which one: a short pen or a long one? Are the lids red or blue?",
        "What do we need: a pen, a pad, or should we pack a brush?",
        "Which pen: the blue one, or do you prefer a green one?",
        "Which pen: the blue one, or what was your other idea?",
        "Which one: a pen or a book; would you like a cup or a bowl?",
    ] {
        assert_eq!(g.to_phrases(text).last().unwrap().intonation, Intonation::Question, "{text}");
    }
}

#[test]
fn a_closed_choice_keeps_question_breath_and_falling_pitch() {
    use chimera::phonetics::planner::{plan_utterance, PlanOptions};
    let phrase = g2p().to_phrases("Or a blue bell.").remove(0);
    let plan = |tone| plan_utterance(&phrase.segments, &PlanOptions {
        english_speech: true, intonation: Some(tone), ..Default::default()
    });
    let choice = plan(Intonation::Alternative);
    let question = plan(Intonation::Question);
    let statement = plan(Intonation::Statement);
    assert_eq!(choice.segments, question.segments);
    // Unused target channels are NaN sentinels; compare the observable serialized gestures.
    let subset = |p: &chimera::phonetics::Plan, pitch| p.gestures.iter()
        .filter(|g| (g.label_str() == "pitch") == pitch).map(|g| serde_json::to_value(g).unwrap()).collect::<Vec<_>>();
    assert_eq!(subset(&choice, true), subset(&statement, true));
    assert_eq!(subset(&choice, false), subset(&question, false));
}

#[test]
fn wh_questions_fall_while_yes_no_and_echo_questions_rise() {
    let g = g2p();
    let end_intone = |text: &str| g.to_phrases(text).last().unwrap().intonation;
    for s in [
        "What time is it?",
        "What's the time?",
        "Where did you put the keys?",
        "At what time does it start?",
        "How many people came to the party?",
        "So what did you do?",
        "And where is he going?",
        "Wait, why did she leave?",
        "Well how many people came?",
        "Say what did you do?",
        "Please why did she leave?",
        "So at what time does it start?",
    ] {
        assert_eq!(end_intone(s), Intonation::Statement, "{s}");
    }
    assert!(g.to_phrases("And where is he going?").iter().any(|p| p.segments.iter().any(|seg| seg.pitch_role == 6)));
    for s in ["Where did you put the keys?", "What time is it?", "So what did you do?"] {
        assert!(
            g.to_phrases(s).iter().all(|p| p.segments.iter().all(|seg| seg.pitch_role != 6)),
            "{s}",
        );
    }
    assert!(g.to_phrases("The birch canoe slid on the smooth planks.").iter().all(|p| p.segments.iter().all(|s| s.pitch_role != 6)));
    for s in ["Is it on?", "Did you lock the door?", "Who?", "What?", "Is that what you meant?", "So what?", "Hey who?", "Say what you mean?", "So did you finish?"] {
        assert_eq!(end_intone(s), Intonation::Question, "{s}");
    }
}

#[test]
fn a_bare_pronoun_alternative_rises_on_the_first_choice_and_falls_on_the_last() {
    let g = g2p();
    for text in ["Do you want tea or coffee?", "Is it red or blue?", "Are you coming or staying?"] {
        let phrases = g.to_phrases(text);
        assert!(phrases.len() >= 2, "{text}");
        assert_eq!(phrases[phrases.len() - 2].intonation, Intonation::Continuation, "{text}");
        assert_eq!(phrases.last().unwrap().words[0], "or", "{text}");
        assert_eq!(phrases.last().unwrap().intonation, Intonation::Alternative, "{text}");
    }
    // Fuller noun phrases, embedded or, and a following clause stay polar rises.
    for text in [
        "Are the pens red or blue?",
        "Would you like a cup or a bowl?",
        "Do you know if it's red or blue?",
        "Are you coming or not?",
    ] {
        assert_eq!(g.to_phrases(text).last().unwrap().intonation, Intonation::Question, "{text}");
        assert!(g.to_phrases(text).iter().all(|p| p.intonation != Intonation::Alternative), "{text}");
    }
    // Medial or in a statement is not an alternative question.
    let stood = g.to_phrases("They stood or fell.");
    assert_eq!(stood.last().unwrap().intonation, Intonation::Statement);
    assert_eq!(stood.len(), 1);
}

#[test]
fn a_comma_tag_is_a_gentle_question_and_a_short_polar_is_not() {
    let g = g2p();
    for text in ["It's a nice day, isn't it?", "You saw him yesterday, didn't you?", "We can leave, can't we?"] {
        let phrases = g.to_phrases(text);
        let tag = phrases.last().unwrap();
        assert_eq!(tag.intonation, Intonation::Question, "{text}");
        assert!(tag.segments.iter().any(|s| s.pitch_role == 5), "{text}");
        assert_eq!(phrases[phrases.len() - 2].intonation, Intonation::Continuation, "{text}");
    }
    for text in ["Are you?", "Is it?", "Did he?", "Who? You.", "Is it on?"] {
        assert!(
            g.to_phrases(text).iter().all(|p| p.segments.iter().all(|s| s.pitch_role != 5)),
            "{text}",
        );
    }
    assert_eq!(g.to_phrases("Who? You.").last().unwrap().intonation, Intonation::Statement);
    assert_eq!(g.to_phrases("Are you?")[0].intonation, Intonation::Question);
}

#[test]
fn a_function_word_question_anchors_low_on_the_auxiliary() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    for text in ["Are you?", "Is it?", "Did he?"] {
        let phrases = g.to_phrases(text);
        assert_eq!(phrases.len(), 1, "{text}");
        let inputs: Vec<_> = phrases.iter().map(|p| PhraseInput {
            segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause),
        }).collect();
        let plan = plan_phrases(&inputs, &PlanOptions { t0: 0.05, f0: Some(100.0), english_speech: true, ..Default::default() });
        let vowels: Vec<_> = plan.segments.iter().filter(|s| s.kind == "vowel").collect();
        assert!(vowels.len() >= 2, "{text}");
        let targets = |t0: f64, t1: f64| {
            plan.gestures.iter().filter(|g| g.label_str() == "pitch" && g.t0 >= t0 - 1e-4 && g.t0 < t1 + 1e-3)
                .filter_map(|g| g.targets.get(ControlKey::F0)).collect::<Vec<_>>()
        };
        let first = targets(vowels[0].t0, vowels[0].t1);
        let last_v = vowels[vowels.len() - 1];
        let last = targets(last_v.t0, last_v.t1);
        let first_max = first.iter().copied().fold(0.0_f64, f64::max);
        let last_max = last.iter().copied().fold(0.0_f64, f64::max);
        let last_min = last.iter().copied().fold(f64::MAX, f64::min);
        assert!(first_max < 96.0, "{text}: auxiliary should sit on L*, got {first:?}");
        assert!(last_max > first_max + 20.0, "{text}: pronoun should rise, aux {first:?} pronoun {last:?}");
        assert!(last_min + 15.0 < last_max, "{text}: the rise should cross the pronoun, got {last:?}");
    }
}

#[test]
fn a_flat_cut_inside_a_question_keeps_the_question_declination() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let vow = |stress| Segment { ipa: "ɑ".into(), stress: Some(stress), dur: Some(0.22), word_end: Some(true), ..Default::default() };
    let run = |end: Intonation| {
        let phrases = vec![
            PhraseInput { segments: vec![vow(0), vow(0)], intonation: Some(Intonation::Flat), pause: Some(0.0) },
            PhraseInput { segments: vec![vow(1)], intonation: Some(end), pause: Some(0.35) },
        ];
        plan_phrases(&phrases, &PlanOptions { t0: 0.05, f0: Some(100.0), english_speech: true, ..Default::default() })
    };
    let hz_at = |plan: &chimera::phonetics::Plan, t: f64| {
        plan.gestures.iter().filter(|g| g.label_str() == "pitch" && g.t0 - 1e-4 <= t && t <= g.t1 + 1e-4)
            .filter_map(|g| g.targets.get(ControlKey::F0)).fold(0.0_f64, f64::max)
    };
    let q = run(Intonation::Question);
    let s = run(Intonation::Statement);
    let t = q.segments.iter().filter(|seg| seg.kind == "vowel").nth(1).unwrap();
    let mid = 0.5 * (t.t0 + t.t1);
    let prog = (t.t0 - 0.05) / (q.end - 0.05).max(0.2);
    let qhz = hz_at(&q, mid);
    let shz = hz_at(&s, mid);
    assert!((qhz - 100.0 * (1.0 - 0.11 * prog)).abs() < 3.0, "question decl {qhz} prog {prog}");
    assert!((shz - 100.0 * (1.0 - 0.195 * prog)).abs() < 3.0, "statement decl {shz} prog {prog}");
}

#[test]
fn a_subject_breaks_before_its_finite_verb() {
    let g = g2p();
    let words = |text: &str| g.to_phrases(text).iter().map(|p| p.words.join(" ")).collect::<Vec<_>>().join(" | ");
    assert_eq!(words("The birch canoe slid on the smooth planks."), "the birch canoe | slid on the smooth planks");
    assert_eq!(g.to_phrases("The birch canoe slid on the smooth planks.")[0].pause, 0.14);
    assert_eq!(words("The hogs were fed chopped corn and garbage."), "the hogs were fed chopped corn and garbage");
    assert_eq!(words("Four hours of steady work faced us."), "four hours of steady work | faced us");
    assert_eq!(g.to_phrases("Four hours of steady work faced us.")[0].pause, 0.0);
    assert_eq!(words("The cheap ship judges the pale shell."), "the cheap ship | judges the pale shell");
    assert_eq!(words("The tall judge washes a purple cherry."), "the tall judge | washes a purple cherry");
    assert_eq!(words("Smoky fires lack flame and heat."), "smoky fires lack flame and heat");
    assert_eq!(words("The juice of lemons makes fine punch."), "the juice of lemons | makes fine punch");
    assert_eq!(g.to_phrases("The juice of lemons makes fine punch.")[0].pause, 0.0);
    assert_eq!(words("Rice is often served in round bowls."), "rice is often served | in round bowls");
    assert_eq!(words("Glue the sheet to the dark blue background."), "glue the sheet | to the dark blue background");
    assert_eq!(words("Kick the ball straight and follow through."), "kick the ball straight | and follow through");
    // A heavy subject keeps a real 140 ms break.
    let cut = &g.to_phrases("A large size in stockings is hard to sell.");
    assert_eq!(cut.len(), 2);
    assert_eq!(cut[0].words.join(" "), "a large size in stockings");
    assert_eq!(cut[0].intonation, Intonation::Flat);
    assert_eq!(cut[0].pause, 0.14);
    assert_eq!(cut[1].intonation, Intonation::Statement);
    assert_eq!(words("These days a chicken leg is a rare dish."), "these days a chicken leg | is a rare dish");
    assert_eq!(words("The tall engineer from Chicago designed a faster engine."), "the tall engineer from chicago | designed a faster engine");
    assert_eq!(words("A cold paper walks under the sharp tree."), "a cold paper walks under the sharp tree");
    assert_eq!(words("It's easy to tell the depth of a well."), "it's easy to tell the depth of a well");
    assert_eq!(g.to_phrases("Is it on?").len(), 1);
    assert_eq!(g.to_phrases("Is it on?")[0].intonation, Intonation::Question);
}

#[test]
fn a_weak_preposition_after_a_short_object_takes_a_light_cut() {
    let g = g2p();
    for (text, cut_word, pause) in [
        ("She found the broken clock in the corner.", "clock", 0.0),
        ("She found the broken clock *in* the corner.", "clock", 0.14),
        ("Hold the hammer near the end to drive the nail.", "end", 0.14),
    ] {
        let phrases = g.to_phrases(text);
        assert_eq!(phrases.len(), 2, "{text}");
        assert_eq!(phrases[0].words.last().unwrap(), cut_word);
        assert_eq!(phrases[0].intonation, Intonation::Flat);
        assert_eq!(phrases[0].pause, pause, "{text}");
    }
}

#[test]
fn a_second_break_before_a_preposition_or_a_conjunction() {
    let g = g2p();
    let words = |text: &str| g.to_phrases(text).iter().map(|p| p.words.join(" ")).collect::<Vec<_>>().join(" | ");
    assert_eq!(words("The boy was there when the sun rose."), "the boy was there | when the sun rose");
    assert_eq!(g.to_phrases("The boy was there when the sun rose.")[0].pause, 0.22);
    assert_eq!(words("A pot of tea helps to pass the evening."), "a pot of tea | helps to pass the evening");
    let cut = &g.to_phrases("The birch canoe slid on the smooth planks.");
    assert_eq!(cut.len(), 2);
    assert_eq!(cut[0].intonation, Intonation::Flat);
    assert_eq!(cut[0].pause, 0.14);
    assert_eq!(cut[1].intonation, Intonation::Statement);
}

#[test]
fn prepositions_without_a_weak_form_keep_their_vowel() {
    let g = g2p();
    let said = |w: &str| base_ipa(&g.word(w, true));
    // Strong forms: full vowel, unstressed (no pitch accent). `on` is not AA1.
    assert_eq!(said("on"), "ɑn");
    assert_eq!(g.word("on", true)[0].stress, Some(0));
    assert_eq!(said("in"), "ɪn");
    assert_eq!(g.word("in", true)[0].stress, Some(0));
    assert_eq!(said("by"), "baɪ");
    assert_eq!(g.word("by", true)[1].stress, Some(0));
    assert_eq!(said("with"), "wɪð");
    assert_eq!(said("then"), "ðɛn");
    assert_eq!(said("their"), "ðɛɹ");
    assert_eq!(said("nor"), "nɔɹ");
    assert_eq!(said("up"), "ʌp");
    assert_eq!(said("off"), "ɔf");
    assert_eq!(said("out"), "aʊt");
    // Words that have schwa weak forms still reduce.
    assert_eq!(said("of"), "əv");
    assert_eq!(said("at"), "ət");
    assert_eq!(said("and"), "ɐnd");
    assert_eq!(said("for"), "fəɹ");
    assert_eq!(said("from"), "fɹəm");
    assert_eq!(said("was"), "wəz");
    assert_eq!(said("than"), "ðən");
    assert_eq!(said("them"), "ðəm");
    let ipa = base_ipa(&g.to_phrases("The birch canoe slid on the smooth planks.").into_iter().flat_map(|p| p.segments).collect::<Vec<_>>());
    assert!(ipa.contains("dɑn"), "{ipa}");
    assert!(!ipa.contains('ɾ'), "{ipa}");
}

#[test]
fn medial_or_keeps_its_rounded_vowel_without_an_accent() {
    let g = g2p();
    for text in ["A fine or an official warning.", "They stood or fell."] {
        let phrases = g.to_phrases(text);
        let (_, segments) = phrases.iter()
            .flat_map(|p| p.words.iter().zip(p.segments.split_inclusive(|s| s.word_end == Some(true))))
            .find(|(word, _)| word.as_str() == "or").unwrap();
        assert_eq!(base_ipa(segments), "ɔɹ", "{text}");
        assert_eq!(segments[0].stress, Some(0), "{text}");
    }
    assert_eq!(base_ipa(&g.word("or", true)), "əɹ");
    assert_eq!(g.word("or", false)[0].stress, Some(1));
}

#[test]
fn a_cross_word_flap_needs_a_reduced_following_vowel() {
    let g = g2p();
    let said = |text: &str| base_ipa(&g.to_phrases(text).into_iter().flat_map(|p| p.segments).collect::<Vec<_>>());
    // Reduced following vowel: still a tap, inside a word and across one.
    assert!(said("city").contains('ɾ'), "{}", said("city"));
    assert!(said("water").contains('ɾ'), "{}", said("water"));
    assert!(said("got it").contains('ɾ'), "{}", said("got it"));
    assert!(said("at a").contains('ɾ'), "{}", said("at a"));
    assert!(said("put it").contains('ɾ'), "{}", said("put it"));
    // Full vowel across the boundary keeps the stop ("slid on", "get out").
    assert!(said("get out").contains("taʊ"), "{}", said("get out"));
    assert!(!said("get out").contains('ɾ'), "{}", said("get out"));
    assert!(said("sit up").contains("tʌ"), "{}", said("sit up"));
}

#[test]
fn an_unstressed_to_is_tə_before_a_consonant_or_a_pause_and_tu_before_a_vowel() {
    let mut g = EnglishG2P::new();
    g.load_dict("to\tT UW1\ntoo\tT UW1\ntwo\tT UW1\ngo\tG OW1\neat\tIY1 T\nwent\tW EH1 N T\nwhat\tW AH1 T\n");
    let say = |text: &str| g.to_phrases(text).iter().flat_map(|p| p.segments.iter().map(|s| s.ipa.clone())).collect::<String>();
    assert!(say("went to go").contains("tə\u{031F}"), "{}", say("went to go"));
    assert!(say("went to eat").contains("tu\u{031F}"), "{}", say("went to eat"));
    assert!(say("what to.").contains("tə\u{031F}"), "{}", say("what to."));
    assert!(say("go to, eat").contains("tə\u{031F}"), "{}", say("go to, eat"));
    for word in ["too", "two"] {
        let said = say(&format!("go {word} go"));
        assert!(!said.contains("tə"), "{word}: {said}");
    }
}

#[test]
fn punctuation_makes_phrases_and_question_intonation() {
    let ph = g2p().to_phrases("Is it on? Yes, it is.");
    assert_eq!(ph.len(), 3);
    assert_eq!(ph[0].intonation, Intonation::Question);
    assert_eq!(ph[2].intonation, Intonation::Statement);
}

#[test]
fn numbers_are_spelled_out_and_unknown_words_fall_back_to_rules() {
    let p = &g2p().to_phrases("42")[0];
    assert_eq!(p.words, ["forty", "two"]);
    assert!(ipa(&letter_to_sound("zorblat")).chars().count() > 4);
}

#[test]
fn a_written_dash_separates_full_words_in_connected_speech() {
    let g = g2p();
    let phrases = g.to_phrases("They had left—before our arrival.");
    assert_eq!(phrases, g.to_phrases("They had left--before our arrival."));
    assert_eq!(phrases, g.to_phrases("They had left -- before our arrival."));
    assert_eq!(phrases[0].words, ["they", "had", "left"]);
    assert_eq!(phrases[0].intonation, Intonation::Continuation);
    assert!((phrases[0].pause - 0.12).abs() < 1e-8);
    for text in ["A well-known story.", "He said le--leave me.", "She—", "A—B",
                 "Twenty 2—4.", "The model AX1—BX2.", "We saw them---again.", "You--you do."] {
        assert!(!g.to_phrases(text).iter().any(|phrase| (phrase.pause - 0.12).abs() < 1e-8), "{text}");
    }
}

#[test]
fn habitual_used_to_keeps_one_unvoiced_groove_before_to() {
    let used = |g: &EnglishG2P, text: &str| {
        let phrases = g.to_phrases(text);
        let mut words = phrases.iter().flat_map(|p| p.words.iter().zip(p.segments.split_inclusive(|s| s.word_end == Some(true))));
        base_ipa(words.find(|(word, _)| word.as_str() == "used").unwrap().1)
    };
    let g = g2p();
    for text in ["We used to run.", "When she used to dance, everyone watched.", "There used to be a road.",
                 "We used to sing beside the river.", "He used to ring the bell.", "She used to wring out the cloth."] {
        assert!(used(g, text).ends_with('s'), "{text}");
    }
    for text in ["We used two ropes.", "It was used to open the gate.", "The tool I used to fix it broke.",
                 "They are used to rain.", "I *used* to live here.", "They used the car.", "They used to their advantage a hidden trap.",
                 "The boys got used to running.", "They are used to being here.", "The line I used to string the beads broke."] {
        assert!(used(g, text).ends_with("zd"), "{text}");
    }
    assert!(base_ipa(&g.word("used", false)).ends_with("zd"));
    let mut custom = EnglishG2P::new();
    custom.load_dict("used\tY UW1 Z\n");
    assert_eq!(used(&custom, "We used to run."), "juz");
}

#[test]
fn a_phrase_lists_the_words_said_one_per_word_end() {
    // "--" and a lone apostrophe have no sound: they are not words of the phrase
    for text in ["hello -- world", "rock ' roll", "it's - fine"] {
        for p in g2p().to_phrases(text) {
            let ends = p.segments.iter().filter(|s| s.word_end == Some(true)).count();
            assert_eq!(p.words.len(), ends, "{text:?}: {:?}", p.words);
        }
    }
    assert_eq!(g2p().to_phrases("hello -- world")[0].words, ["hello", "world"]);
}

#[test]
fn words_that_are_also_object_property_names_do_not_break_the_front_end() {
    for w in ["constructor", "toString", "valueOf", "hasOwnProperty", "__proto__", "prototype"] {
        let p = &g2p().to_phrases(&format!("The {w} is ready."))[0];
        assert!(p.segments.len() > 5, "{w}");
    }
    assert!(!EnglishG2P::new().is_loaded());
    assert!(EnglishG2P::new().to_phrases("constructor")[0].segments.len() > 3); // no dictionary
}

#[test]
fn speech_aspiration_follows_english_word_and_syllable_onsets() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    for (text, expected) in [
        ("apply", &[0.28][..]),
        ("betray", &[0.28][..]),
        ("play", &[0.28][..]),
        ("up-to-go", &[0.22, 0.28][..]),
        ("up to go", &[0.22, 0.28][..]),
        ("actor", &[0.22, 0.22][..]),
        ("doctor", &[0.22, 0.22][..]),
        ("after", &[0.22][..]),
        ("happy", &[0.22][..]),
        ("upon", &[0.28][..]),
        ("attack", &[0.28, 0.22][..]),
    ] {
        let phrases = g2p().to_phrases(text);
        let p = &phrases[0];
        assert_eq!(p.segments.iter().filter(|s| s.word_end == Some(true)).count(), text.split_whitespace().count(), "{text}");
        let plan = plan_utterance(&p.segments, &PlanOptions { english_speech: true, ..Default::default() });
        let aspiration: Vec<_> = plan.gestures.iter().filter(|g| g.label_str() == "aspiration")
            .map(|g| g.targets.get(ControlKey::ABDUCTION).unwrap())
            .collect();
        assert_eq!(aspiration, expected, "{text}");
    }

    for text in ["city", "better"] {
        assert!(g2p().to_phrases(text)[0].segments.iter().any(|s| s.ipa == "ɾ"), "{text}");
    }
}

#[test]
fn possessive_dictionary_stems_do_not_fall_back_to_rules() {
    let g = g2p();
    // Possessives missing from CMUdict previously fell through to letter_to_sound
    // ("silicon's" → saɪlaɪkɑns, "memory's" → mɛmɔɹaɪs, "womens'" → woʊmɛns).
    assert_eq!(base_ipa(&g.word("silicon's", false)), "sɪləkənz");
    assert_eq!(base_ipa(&g.word("memory's", false)), "mɛmɚiz");

    // All three 's / s' voicing allomorphs (/ɪz/, /s/, /z/)
    assert_eq!(base_ipa(&g.word("quartz's", false)), "kwɔɹtsɪz");
    assert_eq!(base_ipa(&g.word("cobalt's", false)), "koʊbɔlts");
    assert_eq!(base_ipa(&g.word("womens'", false)), "wɪmənz");
    assert_eq!(base_ipa(&g.word("silicons'", false)), "sɪləkənz");

    // Hyphenated compounds split first so exact dictionary parts (`grandmother's`, `safes`)
    // win, while OOV possessive parts still recover their stem (`born-silicon's`, `sub-womens'`).
    assert_eq!(base_ipa(&g.word("great-grandmother's", false)), "gɹeɪtgɹændmʌðɚz");
    assert_eq!(base_ipa(&g.word("fail-safes", false)), "feɪlseɪfs");
    assert_eq!(base_ipa(&g.word("born-silicon's", false)), "bɔɹnsɪləkənz");
    assert_eq!(base_ipa(&g.word("sub-womens'", false)), "sʌbwɪmənz");

    // Non-possessive words stay on `main`'s dictionary/rule behavior (regressions from broader
    // `-s`/`-ed` stripping reviews).
    assert_eq!(base_ipa(&g.word("hayseed", false)), "heɪsid");
    assert_eq!(base_ipa(&g.word("bargees", false)), "bɑɹdʒiz");
    assert_eq!(base_ipa(&g.word("'bargees'", false)), "bɑɹdʒiz");
    assert_eq!(base_ipa(&g.word("prised", false)), "pɹaɪsd");
    assert_eq!(base_ipa(&g.word("seined", false)), "seɪnd");
    assert_eq!(base_ipa(&g.word("teared", false)), "tiɹd");
    assert_eq!(base_ipa(&g.word("consorts", false)), "kɑnsɔɹts");

    // Without a loaded dictionary, rule fallback stays unchanged
    assert_eq!(base_ipa(&EnglishG2P::new().word("silicon's", false)), "saɪlaɪkɑns");
}

#[test]
fn phrase_final_served_r_is_capped_near_a_speaker() {
    // Klatt's phrase-final 1.4 × voiced-fricative 1.6, then the reading rate, held /ɝ/ of
    // "served" for ~345 ms against TSP's ~170 ms. The 310 ms cap trims only that outlier.
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let phrases: Vec<PhraseInput> = g2p()
        .to_phrases("Rice is often served in round bowls.")
        .into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(
        &phrases,
        &PlanOptions { body: "female".into(), t0: 0.05, f0: Some(175.0), rate: Some(0.86), english_speech: true, ..Default::default() },
    );
    let er = plan.segments.iter().find(|s| s.ipa.contains('ɝ')).unwrap();
    let dur = er.t1 - er.t0;
    assert!((dur - 0.31).abs() < 0.002, "served /ɝ/ {dur:.3} s");
    let next = plan.segments.iter().find(|s| s.t0 > er.t1 + 0.05).unwrap();
    assert!(next.t1 - next.t0 < 0.12, "the vowel after the break stays short");
}

#[test]
fn locative_there_keeps_stressed_eh_while_existential_there_destresses() {
    let g = g2p();
    // Standalone / citation "there" keeps full stressed /ɛ/ (not reduced schwa /ðəɹ/).
    let lone = g.word("there", true);
    assert_eq!(base_ipa(&lone), "ðɛɹ");
    assert_eq!(lone[1].stress, Some(1));

    let there_vowel = |text: &str| -> (String, Option<u8>) {
        let phrases = g.to_phrases(text);
        let mut word_idx = 0usize;
        for p in &phrases {
            let mut cur = Vec::new();
            for s in &p.segments {
                cur.push(s);
                if s.word_end == Some(true) {
                    if p.words.get(word_idx).map(String::as_str) == Some("there") {
                        let v = cur.iter().find(|x| matches!(base_of(&x.ipa), "ɛ" | "ə")).expect("there vowel");
                        return (base_of(&v.ipa).to_string(), v.stress);
                    }
                    cur.clear();
                    word_idx += 1;
                }
            }
            word_idx = 0;
        }
        panic!("no 'there' in {text:?}");
    };

    // Locative / adverbial / phrase-final "there": full /ɛ/, stress 1.
    for s in [
        "there",
        "Put it over there.",
        "Sit right there.",
        "The boy was there when the sun rose.",
        "He wrote his last novel there at the inn.",
        "There the flood mark is ten inches.",
        "Where is there?",
        "Is there?",
    ] {
        assert_eq!(there_vowel(s), ("ɛ".into(), Some(1)), "{s}");
    }

    // Existential "there": full /ɛ/, unstressed (stress 0).
    for s in [
        "There is a house.",
        "There are many ways to do these things.",
        "There was a sound of dry leaves outside.",
        "What joy there is in living.",
        "Is there a dog?",
        "Why is there a dog?",
    ] {
        assert_eq!(there_vowel(s), ("ɛ".into(), Some(0)), "{s}");
    }
}

#[test]
fn er_plus_vowel_inserts_prevocalic_r_inside_word_only() {
    let g = g2p();
    let phrase_ipa = |text: &str| -> String {
        g.to_phrases(text).into_iter().flat_map(|p| p.segments).map(|s| base_of(&s.ipa).to_string()).collect()
    };
    for (word, expected_sub) in [
        ("every", "vɚɹi"),
        ("battery", "ɾɚɹi"),
        ("memory", "mɚɹi"),
        ("delivery", "vɚɹi"),
        ("hurry", "hɝɹi"),
        ("around", "ɚɹaʊ"),
    ] {
        let ipa = phrase_ipa(word);
        assert!(ipa.contains(expected_sub), "{word} -> {ipa:?} should contain {expected_sub:?}");
    }
    // Cross-word /ɚ/ + vowel must NOT insert an intrusive /ɹ/.
    for phrase in ["over it", "butter is"] {
        let ipa = phrase_ipa(phrase);
        assert!(!ipa.contains("ɚɹ"), "{phrase:?} -> {ipa:?} must not insert cross-word /ɹ/");
    }
}

#[test]
fn every_third_keeps_i_open_before_voiceless_fricative() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let phrases: Vec<PhraseInput> = g
        .to_phrases("The bill was paid every third week.")
        .into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(
        &phrases,
        &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech: true, ..Default::default() },
    );
    let idx = plan.segments.windows(3).position(|w| w[0].ipa == "ɹ" && w[1].ipa.starts_with('i') && w[2].ipa == "θ").expect("every third ɹ+i+θ");
    let r = &plan.segments[idx];
    let iy = &plan.segments[idx + 1];
    let th = &plan.segments[idx + 2];
    assert!(iy.t1 - iy.t0 >= 0.070, "every /i/ should not be crushed: {:.3} s", iy.t1 - iy.t0);
    // Prevocalic /ɹ/ starts early and releases before /i/ so F2 can rise into /i/.
    let r_gest = plan.gestures.iter().find(|g| g.label.as_ref().map(|l| l.as_str()) == Some("ɹ") && (g.t1 - r.t1).abs() < 0.045).expect("/ɹ/ gesture");
    assert!(r_gest.t1 < r.t1 - 0.015, "/ɹ/ should release early into /i/: gest.t1={:.3}, seg.t1={:.3}", r_gest.t1, r.t1);
    // Voiceless /θ/ abduction after a vowel must start at t0 (not 15 ms early) so /i/ stays voiced.
    let th_abd = plan.gestures.iter().find(|g| g.label.as_ref().map(|l| l.as_str()) == Some("voiceless") && (g.t0 - th.t0).abs() < 0.025).expect("/θ/ abduction");
    assert!((th_abd.t0 - th.t0).abs() < 0.002, "/θ/ abduction should start at t0={:.3}, got {:.3}", th.t0, th_abd.t0);
}

#[test]
fn every_keeps_audible_rhotic_nucleus_before_prevocalic_r() {
    use chimera::anatomy::human::ArticKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech: true, ..Default::default() },
        )
    };
    for word in ["every", "memory", "battery", "delivery", "mystery", "around"] {
        let plan = plan_of(word);
        let idx = plan
            .segments
            .windows(3)
            .position(|w| w[0].ipa.starts_with('ɝ') && w[1].ipa == "ɹ" && w[2].kind == "vowel")
            .unwrap_or_else(|| panic!("{word}: missing ɝ ɹ V"));
        let er = &plan.segments[idx];
        let r = &plan.segments[idx + 1];
        let v = &plan.segments[idx + 2];
        let er_dur = er.t1 - er.t0;
        let r_dur = r.t1 - r.t0;
        assert!(er_dur >= 0.070, "{word}: rhotic nucleus too short ({er_dur:.3} s); collapses to *ever*");
        assert!(r_dur <= 0.075, "{word}: onset /ɹ/ hold too long ({r_dur:.3} s)");
        let r_gest = plan
            .gestures
            .iter()
            .find(|g| g.label_str() == "ɹ" && (g.t1 - r.t1).abs() < 0.04)
            .unwrap_or_else(|| panic!("{word}: /ɹ/ gesture"));
        assert!(r_gest.t1 < r.t1 - 0.025, "{word}: /ɹ/ should release early into V");
        let v_gest = plan
            .gestures
            .iter()
            .find(|g| g.label_str() == v.ipa && (g.t0 - v.t0).abs() < 0.02)
            .unwrap_or_else(|| panic!("{word}: vowel gesture"));
        assert_eq!(v_gest.targets.get(ArticKey::TtCurl).unwrap_or(0.0), 0.0, "{word}: /i/ must uncurl after ER+/ɹ/");
    }
    // Stressed ER1+V ("hurry") never used the ɚ-split floor; leave its longer nucleus alone.
    let hurry = plan_of("hurry");
    let idx = hurry.segments.windows(3).position(|w| w[0].ipa.starts_with('ɝ') && w[1].ipa == "ɹ").expect("hurry");
    assert!(hurry.segments[idx].t1 - hurry.segments[idx].t0 >= 0.100, "hurry stressed ɝ should stay long");
}

/// Spoken English /v/ between vowels, and the coda /ɹ/ of "air" before /m/.
///
/// The strength-40 labiodental was a weighted mean with the vowels' LipAp, so the
/// 0.015 cm tuck landed at ~0.032 cm (a voice bar) and "every" lost its /v/.
/// A following bilabial closed during the only /ɹ/ of "air", so "air moving" had
/// no open-tract rhotic while the misspelling "airr" (two /ɹ/) did.
#[test]
fn every_v_slit_and_air_before_moving_stay_audible() {
    use chimera::anatomy::human::{ArticKey, ArticPatch, BodyMix};
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    use chimera::phonetics::Plan;
    use chimera::voice::human_voice::{HumanVoice, SourcePatch};

    const FS: f64 = 48000.0;
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool, sung: Option<bool>| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions {
                body: "male".into(),
                t0: 0.05,
                f0: Some(84.5),
                rate: Some(0.86),
                english_speech,
                sung,
                ..Default::default()
            },
        )
    };
    let sentence = "Every sound here is air moving through a throat.";
    let spoken = plan_of(sentence, true, None);
    assert!(spoken.gestures.iter().any(|g| g.label_str() == "v-slit"), "spoken every needs the lip slit");
    assert!(spoken.gestures.iter().any(|g| g.label_str() == "ɹ-open"), "spoken air+/m/ needs an open rhotic");
    let plain = plan_of(sentence, false, None);
    assert!(plain.gestures.iter().all(|g| g.label_str() != "v-slit" && g.label_str() != "ɹ-open"));
    let sung = plan_of(sentence, true, Some(true));
    assert!(sung.gestures.iter().all(|g| g.label_str() != "v-slit" && g.label_str() != "ɹ-open"), "singing stays on the shared slit");
    // Word-internal /ɹm/ ("farming") lets /m/ close the lips on time; /ɹp/ ("sharp") keeps ɹ-open.
    let rm_plan = plan_of("One great drawback to farming in California is our long dry summer.", true, None);
    assert!(rm_plan.gestures.iter().all(|g| g.label_str() != "ɹ-open"), "word-internal /ɹm/ must not hold the lips open");
    let rp_plan = plan_of("The sharp spike pierced the curb.", true, None);
    assert!(rp_plan.gestures.iter().any(|g| g.label_str() == "ɹ-open"), "word-internal /ɹp/ keeps the open-lip hold");

    fn render(g: &EnglishG2P, text: &str, body: &str) -> (Plan, Vec<f32>) {
        let phrases = g.to_phrases(text);
        let inputs: Vec<PhraseInput> = phrases
            .iter()
            .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        let f0 = if body == "female" { 168.0 } else { 84.5 };
        let plan = plan_phrases(
            &inputs,
            &PlanOptions { body: body.into(), t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        );
        let mix: BodyMix = body.into();
        let mut v = HumanVoice::new(FS, mix.body(), 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch { f0: Some(f0), breathiness: Some(0.08), ..Default::default() });
        let mut rest = ArticPatch::default();
        rest.set(ArticKey::Epilarynx, 0.8);
        v.set_articulation(&rest, None);
        v.artic.snap(&rest);
        let x = v.artic.x;
        v.airway.apply(&x, 0.0);
        v.airway.net.snap_to_targets();
        v.schedule(&plan.gestures);
        let n = (FS * (plan.end + 0.2)).round() as usize;
        let mut pcm = Vec::with_capacity(n);
        let mut buf = [0.0f32; 128];
        let mut done = 0usize;
        while done < n {
            let take = 128.min(n - done);
            v.render(&mut buf[..take]);
            pcm.extend_from_slice(&buf[..take]);
            done += take;
        }
        (plan, pcm)
    }

    fn rms(pcm: &[f32], t0: f64, t1: f64) -> f64 {
        let i0 = ((t0 * FS) as usize).min(pcm.len());
        let i1 = ((t1 * FS) as usize).min(pcm.len());
        let s = &pcm[i0.min(i1)..i1];
        if s.is_empty() {
            return 0.0;
        }
        (s.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / s.len() as f64).sqrt()
    }

    /// Min LipAp, min oral area, max tip curl, and the brightest constriction lowpass
    /// while `t` is inside `[t0, t1]`.
    fn probe(g: &EnglishG2P, text: &str, body: &str, t0: f64, t1: f64) -> (f64, f64, f64, f64) {
        let phrases = g.to_phrases(text);
        let inputs: Vec<PhraseInput> = phrases
            .iter()
            .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        let f0 = if body == "female" { 168.0 } else { 84.5 };
        let plan = plan_phrases(
            &inputs,
            &PlanOptions { body: body.into(), t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        );
        let mix: BodyMix = body.into();
        let mut voice = HumanVoice::new(FS, mix.body(), 2);
        voice.set_spoken_english(true);
        voice.set_source(&SourcePatch { f0: Some(f0), breathiness: Some(0.08), ..Default::default() });
        let mut rest = ArticPatch::default();
        rest.set(ArticKey::Epilarynx, 0.8);
        voice.set_articulation(&rest, None);
        voice.artic.snap(&rest);
        let x = voice.artic.x;
        voice.airway.apply(&x, 0.0);
        voice.airway.net.snap_to_targets();
        voice.schedule(&plan.gestures);
        let n = (FS * (plan.end + 0.2)).round() as usize;
        let mut buf = [0.0f32; 64];
        let mut done = 0usize;
        let mut min_lip = f64::INFINITY;
        let mut min_a = f64::INFINITY;
        let mut max_curl = 0.0f64;
        let mut max_lp = 0.0f64;
        while done < n {
            let take = 64.min(n - done);
            voice.render(&mut buf[..take]);
            done += take;
            let t = voice.clock;
            if t < t0 || t >= t1 {
                continue;
            }
            min_lip = min_lip.min(voice.artic.x.get(ArticKey::LipAp));
            let a = voice.airway.or_min.iter().copied().filter(|a| *a > 0.0).fold(f64::INFINITY, f64::min);
            if a.is_finite() {
                min_a = min_a.min(a);
            }
            max_curl = max_curl.max(voice.artic.x.get(ArticKey::TtCurl));
            for src in voice.airway.net.noise_sources() {
                if src.gain > 0.0 {
                    max_lp = max_lp.max(src.lowpass_hz);
                }
            }
        }
        (min_lip, if min_a.is_finite() { min_a } else { -1.0 }, max_curl, max_lp)
    }

    for body in ["male", "female"] {
        for text in ["Every.", "heavy.", "never.", "The bill was paid every third week.", sentence] {
            let (plan, pcm) = render(g, text, body);
            let i = plan
                .segments
                .windows(3)
                .position(|w| w[0].ipa.starts_with('ɛ') && w[1].ipa == "v" && w[2].ipa.starts_with('ɝ') || w[0].ipa.starts_with('ɛ') && w[1].ipa == "v" && w[2].ipa.starts_with('i'))
                .unwrap_or_else(|| panic!("{body} {text}: no /ɛ v/"));
            let vowel = &plan.segments[i];
            let vseg = &plan.segments[i + 1];
            let span = vseg.t1 - vseg.t0;
            let core0 = vseg.t0 + 0.30 * span;
            let core1 = vseg.t0 + 0.82 * span;
            let (lip, area, _, lp) = probe(g, text, body, core0, core1);
            let rel = 20.0 * (rms(&pcm, core0, core1) / rms(&pcm, vowel.t0 + 0.02, (vowel.t1 - 0.01).max(vowel.t0 + 0.03)).max(1e-8)).log10();
            assert!(
                lip <= 0.026 && area > 0.0 && area <= 0.145,
                "{body} {text}: /v/ core is not a slit (lip {lip:.3} cm, minA {area:.3} cm², noise lp {lp:.0} Hz)"
            );
            assert!(lp >= 3200.0, "{body} {text}: /v/ core noise stayed on the dark band (lp {lp:.0} Hz, lip {lip:.3})");
            // The slit (checks above) is what makes /v/ a fricative. Full-band level sits
            // under the vowel: about −14 dB in a sentence, about −25 dB for a female
            // citation vowel that is itself ~6 dB louder. Silence is far below −30 dB.
            assert!(rel > -26.0, "{body} {text}: /v/ core too quiet ({rel:.1} dB re /ɛ/)");
        }
        let (plan, pcm) = render(g, sentence, body);
        let i = plan.segments.windows(3).position(|w| w[0].ipa.starts_with('ɛ') && w[1].ipa == "ɹ" && w[2].ipa == "m").expect("air moving");
        let eh = &plan.segments[i];
        let r = &plan.segments[i + 1];
        let m = &plan.segments[i + 2];
        let (lip, _, curl, _) = probe(g, sentence, body, r.t0, r.t1);
        let (m_lip, _, _, _) = probe(g, sentence, body, m.t0 + 0.03, m.t1);
        let rel = 20.0 * (rms(&pcm, r.t0, r.t1) / rms(&pcm, eh.t0, eh.t1).max(1e-8)).log10();
        assert!(
            lip >= 0.45 && curl >= 0.85,
            "{body}: air /ɹ/ closed by /m/ (lip {lip:.3}, curl {curl:.2})"
        );
        assert!(m_lip < 0.20, "{body}: /m/ of moving did not close (lip {m_lip:.3})");
        assert!(rel > -12.0, "{body}: air /ɹ/ too quiet ({rel:.1} dB re /ɛ/)");
    }
}

/// "every" late in "The bill was paid every third week."
///
/// The slit is already there. By the third quarter of a statement the 0.06 cm²
/// opening is an /f/ (female, HuBERT F ≈ 0.75) or drops out (male, V and F tied
/// under blank). Citation "Every." is still on the onset breath and must not take
/// the extra hold — that hold put a /z/ in "see every" and took /v/ off "view".
#[test]
fn every_late_in_a_statement_keeps_a_voiced_labiodental() {
    use chimera::anatomy::human::{ArticKey, ArticPatch, BodyMix};
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    use chimera::voice::human_voice::{HumanVoice, SourcePatch};

    const FS: f64 = 48000.0;
    let g = g2p();
    let plan_of = |text: &str, body: &str| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        let f0 = if body == "female" { 168.0 } else { 84.5 };
        plan_phrases(
            &phrases,
            &PlanOptions { body: body.into(), t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        )
    };
    for body in ["male", "female"] {
        let citation = plan_of("Every.", body);
        assert!(citation.gestures.iter().all(|g| g.label_str() != "v-support"), "{body}: citation Every. is not a late /v/");
        let plan = plan_of("The bill was paid every third week.", body);
        let support = plan.gestures.iter().find(|g| g.label_str() == "v-support").unwrap_or_else(|| panic!("{body}: late every needs v-support"));
        let breath = support.targets.get(ControlKey::BREATH).unwrap_or(0.0);
        let want = if body == "female" { 1.40 } else { 1.18 };
        assert!((breath - want).abs() < 1e-6, "{body}: v-support breath {breath} != {want}");

        let i = plan
            .segments
            .windows(3)
            .position(|w| w[0].ipa.starts_with('ɛ') && w[1].ipa == "v" && w[2].ipa.starts_with('ɝ'))
            .unwrap_or_else(|| panic!("{body}: no every /ɛ v ɝ/"));
        let vowel = &plan.segments[i];
        let vseg = &plan.segments[i + 1];
        let span = vseg.t1 - vseg.t0;
        let core0 = vseg.t0 + 0.30 * span;
        let core1 = vseg.t0 + 0.80 * span;
        let f0 = if body == "female" { 168.0 } else { 84.5 };
        let mix: BodyMix = body.into();
        let mut voice = HumanVoice::new(FS, mix.body(), 2);
        voice.set_spoken_english(true);
        voice.set_source(&SourcePatch { f0: Some(f0), breathiness: Some(0.08), ..Default::default() });
        let mut rest = ArticPatch::default();
        rest.set(ArticKey::Epilarynx, 0.8);
        voice.set_articulation(&rest, None);
        voice.artic.snap(&rest);
        let x = voice.artic.x;
        voice.airway.apply(&x, 0.0);
        voice.airway.net.snap_to_targets();
        voice.schedule(&plan.gestures);
        let n = (FS * (plan.end + 0.2)).round() as usize;
        let mut pcm = Vec::with_capacity(n);
        let mut buf = [0.0f32; 64];
        let mut done = 0usize;
        let mut min_lip = f64::INFINITY;
        let mut min_a = f64::INFINITY;
        let mut min_voi = 1.0f64;
        let mut slit = 0.0f64;
        while done < n {
            let take = 64.min(n - done);
            voice.render(&mut buf[..take]);
            pcm.extend_from_slice(&buf[..take]);
            done += take;
            let t = voice.clock;
            if t < core0 || t >= core1 {
                continue;
            }
            min_lip = min_lip.min(voice.artic.x.get(ArticKey::LipAp));
            let a = voice.airway.or_min.iter().copied().filter(|a| *a > 0.0).fold(f64::INFINITY, f64::min);
            if a.is_finite() {
                min_a = min_a.min(a);
            }
            min_voi = min_voi.min(voice.glottis.voicing);
            for src in voice.airway.net.noise_sources() {
                if src.lowpass_hz >= 3200.0 {
                    slit = slit.max(src.level);
                }
            }
        }
        let rms = |t0: f64, t1: f64| {
            let i0 = ((t0 * FS) as usize).min(pcm.len());
            let i1 = ((t1 * FS) as usize).min(pcm.len());
            let s = &pcm[i0.min(i1)..i1];
            if s.is_empty() {
                0.0
            } else {
                (s.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / s.len() as f64).sqrt()
            }
        };
        let rel = 20.0 * (rms(core0, core1) / rms(vowel.t0 + 0.02, (vowel.t1 - 0.01).max(vowel.t0 + 0.03)).max(1e-8)).log10();
        assert!(min_lip <= 0.026 && min_a > 0.0 && min_a <= 0.145, "{body}: /v/ core is not a slit (lip {min_lip:.3}, minA {min_a:.3})");
        assert!(slit >= 80.0, "{body}: labiodental noise too weak ({slit:.1})");
        assert!(rel > -20.0, "{body}: /v/ core too quiet ({rel:.1} dB re /ɛ/)");
        // Baseline before the hold, same core: female min voicing 0.48 (HuBERT /f/),
        // male 0.76 (HuBERT deleted /v/). The hold keeps the core voiced.
        assert!(min_voi >= 0.80, "{body}: late /v/ devoiced (voicing {min_voi:.2}, lip {min_lip:.3}, noise {slit:.0})");
    }
}

/// /v/ before /j/ ("view."), citation and after a vowel.
///
/// The strength-260 slit already holds LipAp. Two neighbours were washing the
/// fricative out. The following /j/ starts 24 ms early, so its palate is moving
/// during the lip closure that is the /v/. And in connected speech the /u/ rounds
/// through the slit (LipProt ~0.4). Starting the tuck in the onset silence removed
/// the closure cue instead ("view" → /j/). "every" keeps its 20 ms tuck.
#[test]
fn onset_view_v_stays_a_slit() {
    use chimera::anatomy::human::{ArticKey, ArticPatch, BodyMix};
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    use chimera::phonetics::Plan;
    use chimera::voice::human_voice::{HumanVoice, SourcePatch};

    const FS: f64 = 48000.0;
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool, sung: Option<bool>| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions {
                body: "male".into(),
                t0: 0.05,
                f0: Some(84.5),
                rate: Some(0.86),
                english_speech,
                sung,
                ..Default::default()
            },
        )
    };
    let slit_lead = |plan: &Plan, followed_by: &str| -> (f64, Option<f64>, Option<f64>) {
        let i = plan
            .segments
            .windows(2)
            .position(|w| w[0].ipa == "v" && (followed_by.is_empty() || w[1].ipa == followed_by || w[1].ipa.starts_with(followed_by)))
            .unwrap_or_else(|| panic!("no /v/ before {followed_by}"));
        let seg = &plan.segments[i];
        let gest = plan
            .gestures
            .iter()
            .find(|g| g.label_str() == "v-slit" && (g.t1 - seg.t1).abs() < 0.03)
            .unwrap_or_else(|| panic!("no v-slit on /v/ before {followed_by}"));
        (seg.t0 - gest.t0, gest.targets.get(ArticKey::LipProt), gest.targets.get(ArticKey::LipWidth))
    };

    let view = plan_of("view.", true, None);
    let (lead, prot, _) = slit_lead(&view, "j");
    assert!((0.004..0.016).contains(&lead), "citation view keeps the closure inside the phone, lead {lead:.3}");
    assert!(prot.is_none(), "citation /vj/ stays free to round; an unrounded hold dropped the /v/");
    let vseg = view.segments.iter().find(|s| s.ipa == "v").unwrap();
    let j0 = view
        .gestures
        .iter()
        .filter(|g| g.label_str() == "j")
        .map(|g| g.t0)
        .fold(f64::MAX, f64::min);
    assert!(j0 >= vseg.t1 - 0.004, "palatal /j/ starts during /v/ (j0 {j0:.3}, v ends {:.3})", vseg.t1);

    let every = plan_of("every.", true, None);
    let (lead, prot, _) = slit_lead(&every, "ɝ");
    assert!((0.022..0.036).contains(&lead), "every keeps the 20 ms sonorant tuck, lead {lead:.3}");
    assert!(prot.is_none(), "every's /ɝ/ must not take the unrounded hold");

    let van = plan_of("van.", true, None);
    let (lead, prot, _) = slit_lead(&van, "");
    assert!((0.004..0.016).contains(&lead), "van is not an onset-silence tuck, lead {lead:.3}");
    assert!(prot.is_none(), "van's open vowel must not take the unrounded hold");

    let connected = plan_of("a view of the air.", true, None);
    let (lead, prot, _) = slit_lead(&connected, "j");
    assert!((0.022..0.036).contains(&lead), "view after a vowel keeps the 20 ms tuck, lead {lead:.3}");
    assert!(prot.is_some(), "connected view still holds the unrounded slit");

    assert!(plan_of("view.", false, None).gestures.iter().all(|g| g.label_str() != "v-slit"));
    assert!(plan_of("view.", true, Some(true)).gestures.iter().all(|g| g.label_str() != "v-slit"), "singing stays on the shared slit");

    fn render(g: &EnglishG2P, text: &str, body: &str) -> (Plan, Vec<f32>) {
        let phrases = g.to_phrases(text);
        let inputs: Vec<PhraseInput> = phrases
            .iter()
            .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        let f0 = if body == "female" { 168.0 } else { 84.5 };
        let plan = plan_phrases(
            &inputs,
            &PlanOptions { body: body.into(), t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        );
        let mix: BodyMix = body.into();
        let mut voice = HumanVoice::new(FS, mix.body(), 2);
        voice.set_spoken_english(true);
        voice.set_source(&SourcePatch { f0: Some(f0), breathiness: Some(0.08), ..Default::default() });
        let mut rest = ArticPatch::default();
        rest.set(ArticKey::Epilarynx, 0.8);
        voice.set_articulation(&rest, None);
        voice.artic.snap(&rest);
        let x = voice.artic.x;
        voice.airway.apply(&x, 0.0);
        voice.airway.net.snap_to_targets();
        voice.schedule(&plan.gestures);
        let n = (FS * (plan.end + 0.2)).round() as usize;
        let mut pcm = Vec::with_capacity(n);
        let mut buf = [0.0f32; 64];
        let mut done = 0usize;
        while done < n {
            let take = 64.min(n - done);
            voice.render(&mut buf[..take]);
            pcm.extend_from_slice(&buf[..take]);
            done += take;
        }
        (plan, pcm)
    }

    /// Widest LipAp, widest oral minimum, highest LipProt, lowest LipWidth, brightest noise.
    fn probe(g: &EnglishG2P, text: &str, body: &str, t0: f64, t1: f64) -> (f64, f64, f64, f64, f64) {
        let phrases = g.to_phrases(text);
        let inputs: Vec<PhraseInput> = phrases
            .iter()
            .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        let f0 = if body == "female" { 168.0 } else { 84.5 };
        let plan = plan_phrases(
            &inputs,
            &PlanOptions { body: body.into(), t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        );
        let mix: BodyMix = body.into();
        let mut voice = HumanVoice::new(FS, mix.body(), 2);
        voice.set_spoken_english(true);
        voice.set_source(&SourcePatch { f0: Some(f0), breathiness: Some(0.08), ..Default::default() });
        let mut rest = ArticPatch::default();
        rest.set(ArticKey::Epilarynx, 0.8);
        voice.set_articulation(&rest, None);
        voice.artic.snap(&rest);
        let x = voice.artic.x;
        voice.airway.apply(&x, 0.0);
        voice.airway.net.snap_to_targets();
        voice.schedule(&plan.gestures);
        let n = (FS * (plan.end + 0.2)).round() as usize;
        let mut buf = [0.0f32; 64];
        let mut done = 0usize;
        let mut max_lip = 0.0f64;
        let mut wide = 0.0f64;
        let mut max_prot = 0.0f64;
        let mut min_width = f64::INFINITY;
        let mut max_lp = 0.0f64;
        let mut saw = false;
        while done < n {
            let take = 64.min(n - done);
            voice.render(&mut buf[..take]);
            done += take;
            let t = voice.clock;
            if t < t0 || t >= t1 {
                continue;
            }
            saw = true;
            max_lip = max_lip.max(voice.artic.x.get(ArticKey::LipAp));
            let a = voice.airway.or_min.iter().copied().filter(|a| *a > 0.0).fold(f64::INFINITY, f64::min);
            if a.is_finite() {
                wide = wide.max(a);
            }
            max_prot = max_prot.max(voice.artic.x.get(ArticKey::LipProt));
            min_width = min_width.min(voice.artic.x.get(ArticKey::LipWidth));
            for src in voice.airway.net.noise_sources() {
                if src.gain > 0.0 {
                    max_lp = max_lp.max(src.lowpass_hz);
                }
            }
        }
        assert!(saw, "{body} {text}: empty probe {t0:.3}-{t1:.3}");
        (max_lip, wide, max_prot, if min_width.is_finite() { min_width } else { -1.0 }, max_lp)
    }

    fn rms(pcm: &[f32], t0: f64, t1: f64) -> f64 {
        let i0 = ((t0 * FS) as usize).min(pcm.len());
        let i1 = ((t1 * FS) as usize).min(pcm.len());
        let s = &pcm[i0.min(i1)..i1];
        if s.is_empty() {
            return 0.0;
        }
        (s.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / s.len() as f64).sqrt()
    }

    fn peak(pcm: &[f32], t0: f64, t1: f64) -> f64 {
        let i0 = ((t0 * FS) as usize).min(pcm.len());
        let i1 = ((t1 * FS) as usize).min(pcm.len());
        pcm[i0.min(i1)..i1].iter().fold(0.0f32, |m, x| m.max(x.abs())) as f64
    }

    for body in ["male", "female"] {
        for text in ["view.", "a view of the air.", "the view from here."] {
            let (plan, pcm) = render(g, text, body);
            let i = plan.segments.windows(2).position(|w| w[0].ipa == "v" && w[1].ipa == "j").unwrap_or_else(|| panic!("{body} {text}: no vj"));
            let v = &plan.segments[i];
            let vow = plan.segments.iter().skip(i + 1).find(|s| s.kind == "vowel").unwrap_or_else(|| panic!("{body} {text}: no vowel"));
            let span = v.t1 - v.t0;
            let w0 = v.t0 + 0.45 * span;
            let w1 = v.t0 + 0.85 * span;
            let (lip, area, _, _, lp) = probe(g, text, body, w0, w1);
            let rel = 20.0 * (rms(&pcm, w0, w1) / rms(&pcm, vow.t0 + 0.02, (vow.t1 - 0.01).max(vow.t0 + 0.04)).max(1e-8)).log10();
            // The second half is the slit. The first half is the audible closing gesture;
            // pulling that into the onset silence is what deleted the /v/.
            let (lip_lim, area_lim) = if text == "view." { (0.036, 0.150) } else { (0.050, 0.180) };
            assert!(
                lip <= lip_lim && area > 0.04 && area <= area_lim,
                "{body} {text}: /v/ still open in the slit window (lip {lip:.3} cm, widest minA {area:.3} cm²)"
            );
            assert!(lp >= 3200.0, "{body} {text}: /v/ noise stayed dark (lp {lp:.0} Hz)");
            assert!(rel > -22.0, "{body} {text}: /v/ too quiet ({rel:.1} dB re the vowel)");
            if text != "view." {
                let (_, _, late_prot, late_width, _) = probe(g, text, body, v.t0 + 0.50 * span, v.t0 + 0.95 * span);
                assert!(
                    late_prot <= 0.20 && late_width >= 0.42,
                    "{body} {text}: /u/ rounded the slit (prot {late_prot:.2}, width {late_width:.2})"
                );
            }
        }
        let (plan, pcm) = render(g, "view.", body);
        let v = plan.segments.iter().find(|s| s.ipa == "v").unwrap();
        // The tuck now finishes during the onset breath, so the 2 ms median of the
        // first 40 ms is pulled down by the fade-in and a glottal pulse looks like a
        // click. Compare the pre-phone peak to the loudest 2 ms of the steady slit.
        let mut pre = 0.0f64;
        let mut t = v.t0 - 0.050;
        while t + 0.002 <= v.t0 + 0.008 + 1e-9 {
            pre = pre.max(peak(&pcm, t, t + 0.002));
            t += 0.002;
        }
        let mut steady = 0.0f64;
        t = v.t0 + 0.025;
        while t + 0.002 <= v.t0 + 0.070 + 1e-9 {
            steady = steady.max(peak(&pcm, t, t + 0.002));
            t += 0.002;
        }
        let excess = 20.0 * (pre / steady.max(1e-8)).log10();
        assert!(excess < 6.0, "{body}: citation view onset clicks ({excess:+.1} dB over the slit)");
    }
}

#[test]
fn pale_before_dark_l_keeps_mid_nucleus() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let phrases: Vec<PhraseInput> = g
        .to_phrases("The cheap ship judges the pale shell.")
        .into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(
        &phrases,
        &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech: true, ..Default::default() },
    );
    let idx = plan
        .segments
        .windows(3)
        .position(|w| w[0].ipa == "e\u{0320}" && w[1].ipa == "i\u{0320}" && w[2].ipa == "ɫ")
        .expect("pale e+i+ɫ");
    let nuc = &plan.segments[idx];
    let off = &plan.segments[idx + 1];
    let share = (nuc.t1 - nuc.t0) / ((nuc.t1 - nuc.t0) + (off.t1 - off.t0));
    assert!(share >= 0.52, "pale /eɪ/ nucleus share before /ɫ/ should be ≥0.52, got {share:.3}");
}

#[test]
fn clear_spring_preserves_ih_r_nucleus_and_r_voicing_before_s() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let phrases: Vec<PhraseInput> = g
        .to_phrases("The source of the huge river is the clear spring.")
        .into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(
        &phrases,
        &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech: true, ..Default::default() },
    );
    let idx = plan.segments.windows(4).position(|w| w[0].ipa == "l" && w[1].ipa.starts_with('ɪ') && w[2].ipa == "ɹ" && w[3].ipa == "s").expect("clear spring l+ɪ+ɹ+s");
    let ih = &plan.segments[idx + 1];
    let s_seg = &plan.segments[idx + 3];
    // Stressed /ɪ/ before coda /ɹ/ must not be crushed to the 46.5 ms floor, nor blown up to the
    // 310 ms vowel cap (a 65.0 ms-vs-s unit bug previously stretched every /ɪɹ/ vowel to 310 ms).
    assert!(
        ih.t1 - ih.t0 >= 0.070 && ih.t1 - ih.t0 <= 0.140,
        "clear /ɪ/ duration out of range: {:.3} s",
        ih.t1 - ih.t0
    );
    // Voiceless /s/ after coda /ɹ/ starts abduction at t0 (not 15 ms early) so /ɹ/ stays voiced.
    let s_abd = plan.gestures.iter().find(|g| g.label.as_ref().map(|l| l.as_str()) == Some("voiceless") && (g.t0 - s_seg.t0).abs() < 0.025).expect("/s/ abduction");
    assert!((s_abd.t0 - s_seg.t0).abs() < 0.002, "/s/ abduction after /ɹ/ should start at t0={:.3}, got {:.3}", s_seg.t0, s_abd.t0);
}

#[test]
fn uncovered_english_phonemes_map_to_expected_ipa() {
    // Verify G2P emits the expected IPA for phonemes with 0 or minimal coverage in
    // tools/asr/sentences.tsv (train): /ɔɪ/, /ʒ/, /ʊ/, /j/, plus key weak contexts.
    let g = g2p();
    let base_of_word = |w: &str| -> String {
        g.to_phrases(w).into_iter().flat_map(|p| p.segments).map(|s| base_of(&s.ipa).to_string()).collect()
    };
    for (word, expected_sub) in [
        ("boy", "ɔɪ"),
        ("coin", "ɔɪ"),
        ("point", "ɔɪ"),
        ("voice", "ɔɪ"),
        ("pleasure", "ʒ"),
        ("beige", "ʒ"),
        ("garage", "ʒ"),
        ("mirage", "ʒ"),
        ("vision", "ʒ"),
        ("book", "ʊ"),
        ("full", "ʊ"),
        ("wolf", "ʊ"),
        ("sugar", "ʊ"),
        ("yellow", "j"),
        ("cube", "ju"),
        ("pure", "jʊ"),
        ("china", "tʃ"),
        ("pitcher", "tʃ"),
        ("wide", "waɪ"),
        ("while", "waɪ"),
        ("reef", "if"),
        ("chief", "if"),
    ] {
        let got = base_of_word(word);
        assert!(got.contains(expected_sub), "{word} -> {got:?} should contain {expected_sub:?}");
    }
}

fn word_pitch_roles(text: &str) -> Vec<(String, u8)> {
    let mut out = Vec::new();
    for p in g2p().to_phrases(text) {
        let mut wi = 0usize;
        let mut role = 0u8;
        for s in &p.segments {
            if s.stress == Some(1) {
                role = s.pitch_role;
            }
            if s.word_end == Some(true) {
                out.push((p.words.get(wi).cloned().unwrap_or_default(), role));
                wi += 1;
                role = 0;
            }
        }
    }
    out
}

fn role_of(text: &str, word: &str, nth: usize) -> u8 {
    word_pitch_roles(text).into_iter().filter(|(w, _)| w == word).nth(nth).map(|(_, r)| r).unwrap_or_else(|| panic!("no {word:?} #{nth} in {text:?}"))
}

#[test]
fn clitics_are_unstressed_function_words_and_keep_their_vowel() {
    let g = g2p();
    for w in ["it's", "that's", "there's", "he's", "she's", "we're", "they're", "i'm", "you're", "i've", "we've", "they've", "you've", "i'd", "he'd", "she'd", "we'd", "they'd", "you'd", "i'll", "he'll", "she'll", "we'll", "they'll", "you'll"] {
        assert!(g.word(w, false).iter().any(|s| s.stress == Some(1)), "{w} citation keeps stress");
        assert!(g.word(w, true).iter().all(|s| s.stress != Some(1)), "{w} running speech is unstressed");
    }
    assert_eq!(base_ipa(&g.word("it's", true)), "ɪts");
    assert_eq!(base_ipa(&g.word("that's", true)), "ðæts");
    assert!(g.to_phrases("It's easy to tell the depth of a well.")[0].segments.iter().take_while(|s| s.word_end != Some(true)).all(|s| s.stress != Some(1)));
}

#[test]
fn contrastive_poles_stay_above_the_statement_floor() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let text = "He asked for a small glass, not a large bowl.";
    assert_eq!(role_of(text, "glass", 0), 2);
    assert_eq!(role_of(text, "small", 0), 2);
    assert_eq!(role_of(text, "large", 0), 2);
    assert_eq!(role_of(text, "bowl", 0), 2);
    assert_eq!(role_of("Not a large bowl, a small glass.", "bowl", 0), 2);
    assert_eq!(role_of("Not a large bowl, a small glass.", "glass", 0), 2);
    let phrases = g2p().to_phrases(text);
    let inputs: Vec<PhraseInput> = phrases.iter().map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) }).collect();
    let plan = plan_phrases(&inputs, &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(100.0), english_speech: true, ..Default::default() });
    let seg = plan.segments.iter().filter(|s| s.stress == Some(1)).next_back().unwrap();
    let peak = plan.gestures.iter().filter(|g| g.label_str() == "pitch" && g.t0 >= seg.t0 - 1e-3 && g.t0 < seg.t1).filter_map(|g| g.targets.get(ControlKey::F0)).fold(0.0_f64, f64::max);
    assert!(peak > 100.0, "contrastive bowl peaks above the floor, got {peak}");
}

#[test]
fn a_correction_keeps_its_contrast_inside_its_own_sentence() {
    let g = g2p();
    for (before, after) in [
        ("Maya bought a blue gown.", "Not a thick coat, a light cape."),
        ("Pick the black hat, not the white cap.", "I chose the green bowl."),
        ("Where are the keys?", "Not the brass lock, the gold chain."),
        ("Choose the red scarf!", "Not the green cap, the blue hat"),
        ("Not a pan, a dish.", "Not the tin cup, the glass jar."),
    ] {
        let mut separate = g.to_phrases(before);
        separate.extend(g.to_phrases(after));
        assert_eq!(g.to_phrases(&format!("{before} {after}")), separate, "{before} {after}");
    }
}

#[test]
fn a_phrase_final_stranded_auxiliary_keeps_its_full_vowel() {
    // Discovery 08_m: phrase-final "be" before the comma is stranded.
    assert_eq!(readings_of("To be or not to be, that is the question; whether 'tis nobler-", "be"), ["bi0", "bi1"]);
    assert_eq!(readings_of("To be, or not to be.", "be"), ["bi1", "bi1"]);
    // A verb or adjective complement in the same phrase stays weak.
    assert_eq!(readings_of("I want to be sure.", "be"), ["bi0"]);
    assert_eq!(readings_of("They will go home.", "will"), ["wɪ0ɫ"]);
    assert_eq!(readings_of("She was happy.", "was"), ["wə0z"]);
    assert_eq!(readings_of("We have seen it.", "have"), ["hə0v"]);
    assert_eq!(readings_of("I could do it.", "could"), ["kə0d"]);
    // Across a comma, the adjective or verb that opens the next chunk is the complement.
    assert_eq!(readings_of("I want to be, sure of the plan.", "be"), ["bi0"]);
    assert_eq!(readings_of("I will, go if I must.", "will"), ["wɪ0ɫ"]);
    // Stranded before punctuation: full vowel, stress 1. The next sentence is not the complement.
    assert_eq!(readings_of("Yes, it is.", "is"), ["ɪ1z"]);
    assert_eq!(readings_of("I think I will.", "will"), ["wɪ1ɫ"]);
    assert_eq!(readings_of("I will. Go home.", "will"), ["wɪ1ɫ"]);
    assert_eq!(readings_of("She said she was.", "was"), ["wɑ1z"]);
    assert_eq!(readings_of("They have.", "have"), ["hæ1v"]);
    assert_eq!(readings_of("We could.", "could"), ["kʊ1d"]);
    assert_eq!(readings_of("You should!", "should"), ["ʃʊ1d"]);
    assert_eq!(readings_of("Where were they?", "were"), ["wɝ0"]);
    assert_eq!(readings_of("They were.", "were"), ["wɝ1"]);
    // An ellipsis still introduces more speech.
    assert_eq!(readings_of("I will... maybe tomorrow.", "will"), ["wɪ0ɫ"]);
    // Citation reduction is unchanged.
    assert_eq!(base_ipa(&g2p().word("was", true)), "wəz");
    assert_eq!(g2p().word("be", true).iter().find(|s| vowel_base(&s.ipa)).unwrap().stress, Some(0));
}

#[test]
fn a_stranded_can_keeps_its_full_vowel_after_a_subject_pronoun() {
    assert_eq!(readings_of("We can do what we can.", "can"), ["kə0n", "kæ1n"]);
    assert_eq!(readings_of("Do you think I can?", "can"), ["kæ1n"]);
    assert_eq!(readings_of("I can", "can"), ["kæ1n"]);
    assert_eq!(readings_of("I can!!", "can"), ["kæ1n"]);
    assert_eq!(readings_of("If you can, bring a tin can.", "can")[0], "kə0n");
    assert_eq!(readings_of("We can... perhaps tomorrow.", "can"), ["kə0n"]);
    assert_eq!(readings_of("We can…", "can"), ["kə0n"]);
    assert_eq!(readings_of("Our crew *can* sail.", "can"), ["kæ1n"]);
    let mut custom = EnglishG2P::new();
    custom.load_dict("can\tK EH1 N\n");
    let custom_ipa = custom.to_phrases("I can.").into_iter().flat_map(|p| p.segments).collect::<Vec<_>>();
    assert_eq!(base_ipa(&custom_ipa), base_ipa(&custom.to_phrases("I can sail.")[0].segments[..custom_ipa.len()]));
}

#[test]
fn explicitly_focused_function_words_take_their_strong_vowel() {
    let focused = |g: &EnglishG2P, text: &str| {
        let mark = g.to_phrases(text).into_iter().flat_map(|p| p.segments).find(|s| s.pitch_role == 1).unwrap();
        (base_of(&mark.ipa).to_string(), mark.stress)
    };
    for (text, vowel) in [
        ("We *can* fix it.", "æ"), ("Give it *to* Ruth.", "u"),
        ("It is *a* choice.", "eɪ"), ("This is *the* place.", "i"),
        ("Bread *and* milk.", "æ"), ("Put it *in* storage.", "ɪ"),
        ("*There* is a key.", "ɛ"),
    ] {
        assert_eq!(focused(g2p(), text), (vowel.into(), Some(1)), "{text}");
    }
    let mut custom = EnglishG2P::new();
    custom.load_dict("the\tDH EY1\ncan\tK EH1 N\n");
    assert_eq!(focused(&custom, "*The*"), ("eɪ".into(), Some(1)));
    assert_eq!(focused(&custom, "*Can*"), ("ɛ".into(), Some(1)));
    assert_eq!(base_ipa(&g2p().word("the", false)), "ðə");
    assert_eq!(base_ipa(&g2p().word("can", true)), "kən");
}

#[test]
fn a_repeated_content_word_yields_its_accent() {
    let given = "The dark blue car hit the blue truck.";
    assert_eq!(role_of(given, "blue", 0), 0, "first blue is new");
    assert_eq!(role_of(given, "blue", 1), 3, "repeated blue is given");
    assert_eq!(role_of(given, "truck", 0), 0, "new final noun keeps the accent");
    // Contrastive poles ("X, not Y") are pitch_role 2. The repeated wine still yields.
    assert_eq!(role_of("I said red wine, not white wine.", "wine", 0), 2);
    assert_eq!(role_of("I said red wine, not white wine.", "wine", 1), 4, "repeated final wine yields to white");
    assert_eq!(role_of("I said red wine, not white wine.", "white", 0), 2);
    assert_eq!(role_of("I said red wine, not white wine.", "red", 0), 2);
    // A full stop resets the memory, so the next sentence may accent the word again.
    assert_eq!(role_of("The blue car stopped. The blue truck left.", "blue", 0), 0);
    assert_eq!(role_of("The blue car stopped. The blue truck left.", "blue", 1), 0);
    assert_eq!(role_of("Rice is often served in round bowls.", "often", 0), 3, "light words stay light");
    assert!(g2p().to_phrases("I didn't say *she* stole the money.").iter().flat_map(|p| p.segments.iter()).any(|s| s.pitch_role == 1));
}

#[test]
fn a_vague_final_adverbial_shifts_the_nuclear_accent() {
    let vague = "I think she left the keys here today.";
    assert_eq!(role_of(vague, "keys", 0), 0, "lexical head keeps the accent");
    assert_eq!(role_of(vague, "here", 0), 4);
    assert_eq!(role_of(vague, "today", 0), 4);
    assert_ne!(role_of("Come here.", "here", 0), 4, "here is the focus of a short command");
    assert_ne!(role_of("Today.", "today", 0), 4, "a lone adverb is the focus");
    assert_ne!(role_of("Put it over there.", "there", 0), 4, "there stays untouched");
    assert_eq!(role_of("Put it over there.", "there", 0), 0);
}

#[test]
fn finite_verbs_and_adjacent_modifiers_keep_a_full_accent() {
    // A mid verb tier (0.75–0.85) improved train WER and UTMOS but raised held-out WER
    // (7.67% → 8.00–8.33%). Softening stress clashes at 0.85 dropped UTMOS and the ≥4.0 count.
    assert_eq!(role_of("The young baker sold fresh bread in the morning.", "sold", 0), 0);
    assert_eq!(role_of("The young baker sold fresh bread in the morning.", "baker", 0), 0);
    assert_eq!(role_of("The birch canoe slid on the smooth planks.", "smooth", 0), 0);
    assert_eq!(role_of("The birch canoe slid on the smooth planks.", "planks", 0), 0);
    assert_eq!(role_of("The old oak tree gave us shade.", "old", 0), 0);
}

#[test]
fn three_prenuclear_primaries_step_down() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    let vowel = |ipa: &str| chimera::phonetics::Segment { ipa: ipa.into(), stress: Some(1), dur: Some(0.16), word_end: Some(true), ..Default::default() };
    let segs = vec![vowel("i"), vowel("ɛ"), vowel("ɑ"), vowel("u")];
    let plan = plan_utterance(&segs, &PlanOptions { t0: 0.0, f0: Some(100.0), english_speech: true, ..Default::default() });
    let vowels: Vec<_> = plan.segments.iter().filter(|s| s.kind == "vowel").collect();
    assert_eq!(vowels.len(), 4, "four nuclei");
    let peak_at = |t0: f64, t1: f64| {
        plan.gestures.iter().filter(|g| g.targets.get(ControlKey::F0).is_some() && g.t0 >= t0 - 1e-4 && g.t0 < t1).filter_map(|g| g.targets.get(ControlKey::F0)).fold(0.0_f64, f64::max)
    };
    let total = (plan.end - 0.0).max(0.2);
    let tier = |t0: f64, hz: f64| {
        let decl = 1.0 - 0.195 * (t0 / total);
        (hz / (100.0 * decl) - 1.0) / 0.22
    };
    let tiers: Vec<f64> = vowels.iter().map(|s| {
        let hz = peak_at(s.t0, s.t1);
        tier(s.t0, hz / chimera::phonetics::planner::SPOKEN_ACCENT_PEAK)
    }).collect();
    // Onset 1.72, 18% step, then one late step. A mid-phrase sag may lower accent 3.
    assert!((tiers[0] - 1.72).abs() < 0.04, "onset {tiers:?}");
    assert!((tiers[1] - 1.410).abs() < 0.05, "first step {tiers:?}");
    assert!(tiers[2] < 1.05 && tiers[2] > 0.30, "Q3 stepped down {tiers:?}");
    assert!((tiers[3] - 0.80).abs() < 0.04, "nuclear cap {tiers:?}");
}

#[test]
fn spoken_contour_marks_boundaries_exclamations_and_focus() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    let g = g2p();
    let hello = g.to_phrases("Hello, world.");
    assert_eq!(hello[0].intonation, Intonation::Continuation);
    assert_eq!(hello[1].intonation, Intonation::Statement);
    assert_eq!(g.to_phrases("What a brilliant idea!")[0].intonation, Intonation::Exclamation);
    assert_eq!(g.to_phrases("Did you hear that sound?").last().unwrap().intonation, Intonation::Question);
    assert_eq!(g.to_phrases("Where did it come from?").last().unwrap().intonation, Intonation::Statement);
    let focus = g.to_phrases("I didn't say *she* stole the money.");
    assert!(focus.iter().flat_map(|p| p.segments.iter()).any(|s| s.pitch_role == 1), "focused she");
    let money = g.to_phrases("I didn't say she stole the *money*.");
    assert!(money.iter().flat_map(|p| p.segments.iter()).any(|s| s.pitch_role == 1));
    let vowel = vec![chimera::phonetics::Segment { ipa: "ɑ".into(), stress: Some(1), dur: Some(0.16), ..Default::default() }];
    let pitches = |tone| {
        let plan = plan_utterance(
            &vowel,
            &PlanOptions { t0: 0.05, f0: Some(100.0), intonation: Some(tone), english_speech: true, ..Default::default() },
        );
        plan.gestures.iter().filter_map(|g| g.targets.get(ControlKey::F0)).collect::<Vec<_>>()
    };
    let statement = pitches(Intonation::Statement);
    assert!(statement.iter().any(|p| (*p - 79.0).abs() < 0.05), "statement fall {statement:?}");
    let cont = pitches(Intonation::Continuation);
    assert!(cont.iter().all(|p| *p > 90.0), "continuation fell {cont:?}");
    assert!(cont.iter().any(|p| *p > 100.0), "continuation did not lift {cont:?}");
    let shout = pitches(Intonation::Exclamation);
    let peak = shout.iter().copied().fold(0.0_f64, f64::max);
    let base_peak = statement.iter().copied().fold(0.0_f64, f64::max);
    assert!(peak > base_peak, "exclamation peak {peak} vs {base_peak}");
    let question = pitches(Intonation::Question);
    assert!(question.iter().any(|p| *p < 94.0), "yes/no L* {question:?}");
    assert!(question.iter().any(|p| *p > 128.0), "yes/no H-H% {question:?}");
}

#[test]
fn a_nuclear_close_vowel_after_h_keeps_breath_on_the_statement_fade() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let drive = |text: &str, body: &str, transcribed: bool| {
        let phrases = g2p().to_phrases(text).into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect::<Vec<_>>();
        let plan = plan_phrases(&phrases, &PlanOptions {
            body: body.into(), t0: 0.05, rate: Some(0.86), english_speech: true,
            ipa_input: transcribed, ..Default::default()
        });
        let vowel = plan.segments.iter().rfind(|s| s.stress == Some(1)).unwrap();
        let t = 0.5 * (vowel.t0 + vowel.t1);
        let target = |label| plan.gestures.iter().rev()
            .find(|g| g.label_str() == label && g.t0 <= t && t <= g.t1)
            .and_then(|g| g.targets.get(ControlKey::BREATH)).unwrap();
        target("stress-breath") - target("breath")
    };
    for body in ["female", "male"] {
        for text in ["The long fork reads a soft hill.", "Smoky fires lack flame and heat.", "The long fork reads a soft bill."] {
            assert!(drive(text, body, false) > 0.0, "{body}: weak nuclear vowel in {text}");
            assert!(drive(text, body, true) < 0.0, "{body}: transcribed vowel changed in {text}");
        }
    }
    // English reading drops the vowel-openness pressure swing and eases the Q4 floor so close
    // vowels and phrase tails keep support under noise, while typed IPA keeps the legacy curve.
    for body in ["female", "male"] {
        let phrases = g2p().to_phrases("He is supposed to sign all the checks of the concern.").into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect::<Vec<_>>();
        let read = plan_phrases(&phrases, &PlanOptions {
            body: body.into(), t0: 0.05, rate: Some(0.86), english_speech: true,
            ipa_input: false, ..Default::default()
        });
        assert!(read.gestures.iter().all(|g| g.label_str() != "vowel-openness"), "{body}: unexpected vowel-openness");
        let last_breath = read.gestures.iter().rev()
            .find(|g| g.label_str() == "breath")
            .and_then(|g| g.targets.get(ControlKey::BREATH)).unwrap();
        let want_floor = if body == "male" { 0.80 } else { 0.78 };
        assert!((last_breath - want_floor).abs() < 1e-6, "{body}: Q4 breath floor {last_breath} vs {want_floor}");
    }
}

#[test]
fn a_vague_tail_shares_the_nuclear_choice_of_breath_and_the_yes_no_rise() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases, plan_utterance};
    // Breath and the contour both refuse pitch_role 4 as the nucleus: the head keeps the accent
    // and the stress-breath, and the tail is a low plateau with no stress-breath.
    let head = chimera::phonetics::Segment { ipa: "i".into(), stress: Some(1), dur: Some(0.16), word_end: Some(true), ..Default::default() };
    let tail = chimera::phonetics::Segment { ipa: "u".into(), stress: Some(1), dur: Some(0.16), pitch_role: 4, word_end: Some(true), ..Default::default() };
    let opts = PlanOptions { t0: 0.0, f0: Some(100.0), english_speech: true, intonation: Some(Intonation::Statement), ..Default::default() };
    let plan = plan_utterance(&vec![head, tail], &opts);
    let vowels: Vec<_> = plan.segments.iter().filter(|s| s.kind == "vowel").collect();
    assert_eq!(vowels.len(), 2);
    let peak = |t0: f64, t1: f64| {
        plan.gestures.iter().filter(|g| g.label_str() == "pitch" && g.t0 >= t0 - 1e-4 && g.t0 < t1).filter_map(|g| g.targets.get(ControlKey::F0)).fold(0.0_f64, f64::max)
    };
    let breath_on = |t0: f64, t1: f64| plan.gestures.iter().any(|g| g.label_str() == "stress-breath" && g.t0 >= t0 - 1e-3 && g.t0 < t1);
    assert!(peak(vowels[0].t0, vowels[0].t1) > peak(vowels[1].t0, vowels[1].t1) + 15.0, "the head stays nuclear");
    assert!(breath_on(vowels[0].t0, vowels[0].t1), "nuclear stress-breath");
    assert!(!breath_on(vowels[1].t0, vowels[1].t1), "pitch_role 4 breath delta is 0");
    assert_eq!(plan.gestures.iter().filter(|g| g.label_str() == "stress-breath").count(), 1);

    // Yes/no question "Are you coming tomorrow?": trailing temporal adverbials stay focused in
    // questions (not deaccented as statement background), so "tomorrow" takes the L* H-H% nucleus.
    let text = "Are you coming tomorrow?";
    assert_eq!(role_of(text, "tomorrow", 0), 0);
    assert_eq!(role_of(text, "coming", 0), 0);
    let phrases = g2p().to_phrases(text);
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    assert!(inputs.iter().any(|p| p.intonation == Some(Intonation::Question)));
    let q = plan_phrases(&inputs, &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(100.0), english_speech: true, ..Default::default() });
    let stressed: Vec<_> = q.segments.iter().filter(|s| s.kind == "vowel" && s.stress == Some(1)).collect();
    assert!(stressed.len() >= 2, "coming and tomorrow are both primary, got {}", stressed.len());
    let f0_in = |t0: f64, t1: f64| {
        q.gestures
            .iter()
            .filter(|g| g.label_str() == "pitch" && g.t0 >= t0 - 1e-4 && g.t0 < t1 + 1e-4)
            .filter_map(|g| g.targets.get(ControlKey::F0))
            .fold((f64::MAX, 0.0_f64), |acc, hz| (acc.0.min(hz), acc.1.max(hz)))
    };
    let tomorrow = f0_in(stressed[stressed.len() - 1].t0, stressed[stressed.len() - 1].t1);
    let tail_hi = q
        .gestures
        .iter()
        .filter(|g| g.label_str() == "pitch" && g.t0 >= stressed[stressed.len() - 1].t1 - 1e-4)
        .filter_map(|g| g.targets.get(ControlKey::F0))
        .fold(0.0_f64, f64::max);
    assert!(tomorrow.0 < 94.0, "L* on tomorrow's stressed syllable, got {tomorrow:?}");
    assert!(tail_hi > 128.0, "H-H% on tomorrow's final syllable, got {tail_hi}");
    let q_breath = |t0: f64, t1: f64| q.gestures.iter().any(|g| g.label_str() == "stress-breath" && g.t0 >= t0 - 1e-3 && g.t0 < t1);
    assert!(q_breath(stressed[stressed.len() - 1].t0, stressed[stressed.len() - 1].t1), "tomorrow keeps the nuclear breath");
}

#[test]
fn spoken_oy_uses_rounded_mid_back_onset_and_high_front_offglide() {
    use chimera::anatomy::human::{ArticKey, BodyMix};
    use chimera::phonetics::planner::{PlanOptions, plan_utterance, vowel_artic};
    let g = g2p();
    let boy = g.to_phrases("boy");
    let saw = g.to_phrases("saw");

    for (name, body) in [("male", BodyMix::MALE), ("female", BodyMix::FEMALE)] {
        let opts = PlanOptions { body, t0: 0.05, rate: Some(0.86), english_speech: true, ..Default::default() };
        let plan = plan_utterance(&boy[0].segments, &opts);
        let idx = plan.segments.windows(2).position(|w| w[0].ipa == "ɔ\u{0320}" && w[1].ipa == "ɪ\u{0320}").expect("ɔ̠+ɪ̠ in boy");
        let nuc = &plan.segments[idx];
        let off = &plan.segments[idx + 1];
        let nuc_dur = nuc.t1 - nuc.t0;
        let off_dur = off.t1 - off.t0;
        let share = nuc_dur / (nuc_dur + off_dur);
        assert!((share - 0.45).abs() < 0.01, "{name}: /ɔɪ/ nucleus share should be ~0.45, got {share:.3}");

        let g_nuc = plan.gestures.iter().find(|g| g.label_str() == "ɔ\u{0320}").expect("nucleus gesture");
        let g_off = plan.gestures.iter().find(|g| g.label_str() == "ɪ\u{0320}").expect("offglide gesture");
        let o_art = vowel_artic("o", body).unwrap();
        let i_art = vowel_artic("i", body).unwrap();
        assert!((g_nuc.targets.get(ArticKey::LipAp).unwrap() - o_art.get(ArticKey::LipAp).unwrap()).abs() < 1e-6, "{name}: /ɔɪ/ onset should use /o/ LipAp");
        assert!((g_nuc.targets.get(ArticKey::LipProt).unwrap() - o_art.get(ArticKey::LipProt).unwrap()).abs() < 1e-6, "{name}: /ɔɪ/ onset should use /o/ LipProt");
        assert!((g_off.targets.get(ArticKey::TbX).unwrap() - i_art.get(ArticKey::TbX).unwrap()).abs() < 1e-6, "{name}: /ɔɪ/ offglide should target /i/ TbX");
        // Offglide ramp-in must leave an unblended [o] onset (~20% of the diphthong).
        let pure_onset = (g_off.t0 - g_off.ramp_in - nuc.t0) / (nuc_dur + off_dur);
        assert!(pure_onset >= 0.18, "{name}: /ɔɪ/ pure onset too short: {pure_onset:.3}");

        // Standalone monophthong /ɔ/ ("saw") must keep its calibrated open posture.
        let saw_plan = plan_utterance(&saw[0].segments, &opts);
        let g_saw = saw_plan.gestures.iter().find(|g| g.label_str() == "ɔ\u{0320}").expect("saw /ɔ/ gesture");
        assert!(g_saw.targets.get(ArticKey::LipAp).unwrap() > 0.8, "{name}: monophthong /ɔ/ LipAp should stay open");
    }

    // Singing ("ɔɪ" with sung: Some(true)) stays on calibrated /ɔ/ + /ɪ/ with 55/45 split.
    let sung_segs = vec![Segment { ipa: "ɔɪ".into(), dur: Some(0.4), stress: Some(1), ..Default::default() }];
    let sung = plan_utterance(&sung_segs, &PlanOptions { body: BodyMix::MALE, t0: 0.05, sung: Some(true), ..Default::default() });
    let g_nuc = sung.gestures.iter().find(|g| g.label_str() == "ɔ").expect("sung ɔ");
    assert!(g_nuc.targets.get(ArticKey::LipAp).unwrap() > 0.8, "sung /ɔɪ/ must not be altered");
}

#[test]
fn spoken_ch_holds_voicelessness_and_separates_homorganic_clusters() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_for = |text: &str, english_speech: bool| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech, ..Default::default() },
        )
    };

    // 1. Prevocalic /tʃ/ (*fresh chalk*): abduction opens early in closure and holds past the
    //    oral release end (preventing a voiced [ʒ] tail → /dʒ/), and closure is delayed after /ʃ/.
    let p_sh_ch = plan_for("fresh chalk", true);
    let ch_idx = p_sh_ch.segments.windows(2).position(|w| w[0].ipa == "ʃ" && w[1].ipa == "tʃ").expect("fresh chalk ʃ+tʃ") + 1;
    let ch = &p_sh_ch.segments[ch_idx];
    let ch_oral: Vec<_> = p_sh_ch.gestures.iter().filter(|g| g.label.as_ref().map(|l| l.as_str()) == Some("tʃ")).collect();
    assert!(ch_oral.len() >= 2, "expected closure + release oral gestures for /tʃ/");
    let closure = ch_oral[0];
    let release = ch_oral[1];
    assert!(
        closure.t0 > ch.t0 - 0.015,
        "after /ʃ/, /tʃ/ closure should be delayed so /ʃ/ isn't truncated: clo.t0={:.3}, seg.t0={:.3}",
        closure.t0,
        ch.t0
    );
    let abd = p_sh_ch
        .gestures
        .iter()
        .find(|g| g.label.as_ref().map(|l| l.as_str()) == Some("aspiration") && g.t0 >= ch.t0 && g.t0 < ch.t1)
        .expect("/tʃ/ abduction gesture");
    assert!(
        abd.t1 > release.t1,
        "/tʃ/ abduction hold ({:.3}) must extend past oral release ({:.3}) to avoid a voiced [ʒ] tail",
        abd.t1,
        release.t1
    );

    // 2. Word-boundary /tʃ # ʃ/ (*each shadow*): brief glottal airflow dip separates the two
    //    postalveolar grooves in English speech, and is absent when `english_speech` is false.
    let p_ch_sh = plan_for("each shadow", true);
    let ch2 = p_ch_sh.segments.iter().find(|s| s.ipa == "tʃ").expect("each /tʃ/");
    let dip = p_ch_sh
        .gestures
        .iter()
        .find(|g| g.label.as_ref().map(|l| l.as_str()) == Some("tsh-sh-dip"))
        .expect("expected tsh-sh-dip on /tʃ # ʃ/");
    assert!((dip.t0 - (ch2.t1 - 0.005)).abs() < 0.002, "dip should align with /tʃ # ʃ/ boundary");

    let p_other = plan_for("each shadow", false);
    assert!(
        p_other.gestures.iter().all(|g| g.label.as_ref().map(|l| l.as_str()) != Some("tsh-sh-dip")),
        "tsh-sh-dip must stay gated to spoken English"
    );
}

#[test]
fn spoken_ay_after_w_opens_nucleus_while_keeping_w_rounding() {
    use chimera::phonetics::english::spoken_shift;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    // Male /a̠/ must retract back like female so /aɪ/ opens to [ɑ] rather than [ɛ/e].
    let (m_tbx, _) = spoken_shift("a\u{0320}", "male".into()).expect("male a̠ shift");
    assert!(m_tbx <= -0.45, "male a̠ TbX shift should retract back, got {m_tbx}");

    let g = g2p();
    let phrases: Vec<PhraseInput> = g
        .to_phrases("The wide white wine.")
        .into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(
        &phrases,
        &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech: true, ..Default::default() },
    );
    let idx = plan
        .segments
        .windows(3)
        .position(|w| w[0].ipa == "w" && w[1].ipa == "a\u{0320}" && w[2].ipa == "i\u{0320}")
        .expect("w + a̠ + i̠ in 'wide'");
    let a = &plan.segments[idx + 1];
    let i = &plan.segments[idx + 2];
    let a_dur = a.t1 - a.t0;
    let i_dur = i.t1 - i.t0;
    // 50/50 split gives /a̠/ an equal share with /i̠/.
    assert!((a_dur - i_dur).abs() < 0.005, "spoken /aɪ/ should split 50/50: a={a_dur:.3}s i={i_dur:.3}s");
    // /w/ lip rounding must remain intact so /w/ does not collapse to /l/.
    let w_round = plan
        .gestures
        .iter()
        .find(|g| g.label_str() == "w-round" && (g.t0 - a.t0).abs() < 0.01)
        .expect("w-round carry onto /a̠/");
    assert!(w_round.t1 > w_round.t0, "w-round should have non-zero hold");
    // Offglide /i̠/ gesture ramps in over 0.50 of its span (not 0.65), leaving /a̠/ an open window.
    let i_gest = plan
        .gestures
        .iter()
        .find(|g| g.label_str() == "i\u{0320}" && (g.t0 - i.t0).abs() < 0.005)
        .expect("/i̠/ gesture");
    assert!(
        (i_gest.ramp_in / i_dur - 0.50).abs() < 0.03,
        "spoken /aɪ/ offglide ramp_in should be ~0.50 of span, got {:.3}",
        i_gest.ramp_in / i_dur
    );
}

#[test]
fn spoken_uh_duration_and_dark_l_coarticulation_preserve_aw_offglide() {
    use chimera::anatomy::human::ArticKey;
    use chimera::phonetics::english::spoken_shift;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    // Male /ʊ̟/ should not drop TbY down toward /o/.
    let (_, m_tby) = spoken_shift("ʊ\u{031F}", "male".into()).expect("male ʊ̟ shift");
    assert!(m_tby >= -0.05, "male ʊ̟ TbY shift should not drop toward /o/, got {m_tby}");

    let g = g2p();
    let plan_of = |text: &str| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech: true, ..Default::default() },
        )
    };

    // Same-word /ʊ + ɫ/ ("full", "wolf") lowers dorsum, retracts root, and eases lip protrusion
    // on dark /ɫ/ so it does not form a rhotic F3~2.0 kHz cavity.
    for word in ["full", "wolf"] {
        let plan = plan_of(word);
        let idx = plan
            .segments
            .windows(2)
            .position(|w| w[0].ipa == "ʊ\u{031F}" && w[1].ipa == "ɫ")
            .unwrap_or_else(|| panic!("expected ʊ̟ + ɫ in {word:?}"));
        let l_seg = &plan.segments[idx + 1];
        let l_gests: Vec<_> = plan
            .gestures
            .iter()
            .filter(|g| g.label_str() == "ɫ" && (g.t0 - l_seg.t0).abs() < 0.02)
            .collect();
        assert!(l_gests.iter().any(|g| g.targets.get(ArticKey::TbY).is_some_and(|v| v <= 6.5)), "{word}: ɫ TbY should be lowered");
        assert!(l_gests.iter().any(|g| g.targets.get(ArticKey::Root).is_some_and(|v| v < 0.0)), "{word}: ɫ Root should retract");
        assert!(l_gests.iter().any(|g| g.targets.get(ArticKey::LipProt).is_some_and(|v| v <= 0.4)), "{word}: ɫ LipProt should ease");
    }

    // /aʊ/'s /ʊ̟/ offglide ("loud") keeps the 0.8× ratio relative to /a̠/ (not crushed to 0.68×).
    let loud = plan_of("loud");
    let idx = loud
        .segments
        .windows(2)
        .position(|w| w[0].ipa == "a\u{0320}" && w[1].ipa == "ʊ\u{031F}")
        .expect("a̠ + ʊ̟ in 'loud'");
    let a_dur = loud.segments[idx].t1 - loud.segments[idx].t0;
    let u_dur = loud.segments[idx + 1].t1 - loud.segments[idx + 1].t0;
    let ratio = u_dur / a_dur;
    // 40/60 split with 0.8× on ʊ̟ gives 0.60*0.80 / 0.40 = 1.20 (vs 1.02 if crushed to 0.68×).
    assert!(ratio > 1.12, "/aʊ/ offglide ʊ̟ should keep 0.8× share, got u/a={ratio:.3}");
}

#[test]
fn spoken_english_coda_r_raises_ao_retracts_r_and_clips_pre_fortis() {
    use chimera::anatomy::human::ArticKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "female".into(), t0: 0.05, f0: Some(168.0), rate: Some(0.86), english_speech, ..Default::default() },
        )
    };

    // 1. Pre-rhotic /ɔ/ in "port" raises and rounds toward /o/ compared to non-rhotic "paw".
    let port = plan_of("port", true);
    let paw = plan_of("paw", true);
    let port_v = port.gestures.iter().find(|g| g.label_str() == "ɔ\u{0320}").expect("port ɔ̠");
    let paw_v = paw.gestures.iter().find(|g| g.label_str() == "ɔ\u{0320}").expect("paw ɔ̠");
    assert!(
        port_v.targets.get(ArticKey::TbY).unwrap() > paw_v.targets.get(ArticKey::TbY).unwrap() + 0.4,
        "pre-rhotic /ɔ/ should raise TbY"
    );
    assert!(
        port_v.targets.get(ArticKey::LipAp).unwrap() < paw_v.targets.get(ArticKey::LipAp).unwrap() - 0.2,
        "pre-rhotic /ɔ/ should narrow LipAp"
    );

    // 2. Coda /ɹ/ retracts and rounds (TtX=5.18, TtY=9.48, LipProt=0.90), while onset /ɹ/ stays unchanged.
    let port_r = port.gestures.iter().find(|g| g.label_str() == "ɹ").expect("port coda /ɹ/");
    let red = plan_of("red", true);
    let red_r = red.gestures.iter().find(|g| g.label_str() == "ɹ").expect("red onset /ɹ/");
    assert!((port_r.targets.get(ArticKey::TtX).unwrap() - 5.18).abs() < 1e-6);
    assert!((port_r.targets.get(ArticKey::TtY).unwrap() - 9.48).abs() < 1e-6);
    assert!((port_r.targets.get(ArticKey::LipProt).unwrap() - 0.90).abs() < 1e-6);
    assert!(red_r.targets.get(ArticKey::TtX).unwrap() > 5.3, "onset /ɹ/ must not be retracted");

    // 3. Pre-fortis clipping looks through coda /ɹ/: "port" vowel is shorter than "poured" vowel.
    let poured = plan_of("poured", true);
    let dur_ao = |p: &chimera::phonetics::Plan| {
        let s = p.segments.iter().find(|s| s.ipa.starts_with('ɔ')).expect("ɔ seg");
        s.t1 - s.t0
    };
    assert!(
        dur_ao(&port) < dur_ao(&poured) - 0.030,
        "port vowel ({:.3} s) should be shorter than poured ({:.3} s)",
        dur_ao(&port),
        dur_ao(&poured)
    );

    // 4. Non-English plans remain untouched.
    let port_plain = plan_of("port", false);
    let plain_r = port_plain.gestures.iter().find(|g| g.label_str() == "ɹ").expect("plain /ɹ/");
    assert!(plain_r.targets.get(ArticKey::TtX).unwrap() > 5.3);
}

#[test]
fn spoken_english_zh_narrows_and_lengthens_word_finally_only() {
    use chimera::anatomy::human::ArticKey;
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "female".into(), t0: 0.05, f0: Some(168.0), rate: Some(0.86), english_speech, ..Default::default() },
        )
    };

    let gar_en = plan_of("garage", true);
    let gar_plain = plan_of("garage", false);
    let zh_dur = |p: &chimera::phonetics::Plan| {
        let s = p.segments.iter().find(|s| s.ipa == "ʒ").expect("ʒ seg");
        s.t1 - s.t0
    };
    assert!(
        zh_dur(&gar_en) > zh_dur(&gar_plain) * 1.35,
        "word-final /ʒ/ should lengthen ~1.40x in spoken English ({:.3} s vs {:.3} s)",
        zh_dur(&gar_en),
        zh_dur(&gar_plain)
    );

    // Medial /ʒ/ in "measure" is not stretched by the word-final factor.
    let meas_en = plan_of("measure", true);
    let meas_plain = plan_of("measure", false);
    assert!(
        (zh_dur(&meas_en) - zh_dur(&meas_plain)).abs() < 0.005,
        "medial /ʒ/ should keep its duration ({:.3} s vs {:.3} s)",
        zh_dur(&meas_en),
        zh_dur(&meas_plain)
    );

    // Spoken English /ʒ/ narrows TtY (+0.055). Medial abduction is 0.090; word-final
    // keeps the default 0.06 (0.075 devoiced *beige*).
    let zh_tty = |p: &chimera::phonetics::Plan| {
        p.gestures.iter().find(|g| g.label_str() == "ʒ").and_then(|g| g.targets.get(ArticKey::TtY)).unwrap()
    };
    let zh_abd = |p: &chimera::phonetics::Plan| {
        p.gestures
            .iter()
            .find(|g| g.label_str() == "voiced frication")
            .and_then(|g| g.targets.get(ControlKey::ABDUCTION))
            .unwrap()
    };
    assert!((zh_tty(&gar_en) - zh_tty(&gar_plain) - 0.055).abs() < 1e-6);
    assert!((zh_abd(&gar_en) - 0.06).abs() < 1e-6, "word-final /ʒ/ keeps the default opening");
    assert!((zh_abd(&meas_en) - 0.090).abs() < 1e-6, "medial /ʒ/ opens to 0.090");
    assert!((zh_abd(&gar_plain) - 0.06).abs() < 1e-6);
}

#[test]
fn spoken_english_female_coda_f_eases_only_the_word_final_tuck() {
    use chimera::anatomy::human::ArticKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let lip = |text: &str, body: &str, english_speech: bool| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        let plan = plan_phrases(
            &phrases,
            &PlanOptions { body: body.into(), t0: 0.05, f0: Some(if body == "female" { 168.0 } else { 84.5 }), rate: Some(0.86), english_speech, ..Default::default() },
        );
        plan.gestures.iter().find(|g| g.label_str() == "f").and_then(|g| g.targets.get(ArticKey::LipAp)).expect(text)
    };
    let coda = lip("a leaf", "female", true);
    let onset = lip("a fin", "female", true);
    // Female word-final tuck is 0.003 cm less than the shared 0.006 cm tuck, and neither
    // aperture goes negative (the old 0.02 cm tuck did).
    assert!(onset >= 0.008 && coda + 1e-9 >= onset, "coda {coda} onset {onset}");
    assert!((coda - onset - 0.005).abs() < 1e-6, "coda {coda} onset {onset}");
    assert!((onset - lip("a fin", "female", false)).abs() < 1e-6, "onset tuck matches the non-English slit");
    assert!((lip("a leaf", "male", true) - lip("a leaf", "male", false)).abs() < 1e-6, "male tuck matches the non-English slit");
    assert!(lip("a leaf", "male", true) >= 0.008, "male /f/ lipAp stays open");
}

#[test]
fn voiced_stop_before_h_does_not_abduct_through_the_closure() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{EXHALE_LABEL, PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "female".into(), t0: 0.05, f0: Some(168.0), rate: Some(0.86), english_speech: true, ..Default::default() },
        )
    };
    let h_after = |text: &str, prev: &str| {
        let plan = plan_of(text);
        let i = plan
            .segments
            .windows(2)
            .position(|w| base_of(&w[0].ipa) == prev && w[1].ipa == "h")
            .unwrap_or_else(|| panic!("{text}: no {prev} h, got {}", plan.segments.iter().map(|s| s.ipa.as_str()).collect::<Vec<_>>().join(" ")));
        let h = &plan.segments[i + 1];
        let g = plan
            .gestures
            .iter()
            .find(|g| g.label_str() == "h" && g.targets.get(ControlKey::ABDUCTION).is_some() && (g.t0 - h.t0).abs() < 0.08)
            .unwrap_or_else(|| panic!("{text}: no /h/ abduction"));
        (h.t0, g.t0 - g.ramp_in, g.strength)
    };
    // Ramp begins at the release, not 40 ms back through the closure.
    for (text, prev) in [("and hailed", "d"), ("and hung", "d"), ("big house", "g"), ("cab honked", "b")] {
        let (t0, start, strength) = h_after(text, prev);
        assert!((start - t0).abs() < 0.002, "{text}: /h/ abduction starts at {start:.3}, release is {t0:.3}");
        assert!((strength - 3.0).abs() < 1e-6, "{text}: strength {strength}");
    }
    // After a vowel the early ramp stays (experiment 32).
    let (t0, start, strength) = h_after("behind", "ɪ");
    assert!((start - (t0 - 0.040)).abs() < 0.002, "behind: abduction start {start:.3}, wanted {:.3}", t0 - 0.040);
    assert!((strength - 5.0).abs() < 1e-6, "behind strength {strength}");

    // Utterance-final /ʒ/ opens the glottis at the segment boundary, not 15 ms inside it.
    let mir = plan_of("a mirage");
    let zh = mir.segments.iter().rfind(|s| s.ipa == "ʒ").expect("mirage ʒ");
    let exh = mir.gestures.iter().rev().find(|g| g.label_str() == EXHALE_LABEL).expect("exhale");
    let open_at = exh.t0 - exh.ramp_in;
    assert!(open_at >= zh.t1 - 0.001, "exhale opens at {open_at:.3}, /ʒ/ ends {:.3}", zh.t1);
}

#[test]
fn spoken_english_w_narrows_lips_velum_and_uncurls_tip() {
    use chimera::anatomy::human::ArticKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool, spoken: bool| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions {
                body: "male".into(),
                t0: 0.05,
                f0: Some(115.0),
                rate: Some(0.86),
                sung: Some(!spoken),
                english_speech,
                ..Default::default()
            },
        )
    };

    let en = plan_of("paper walks", true, true);
    let en_w = en.gestures.iter().find(|g| g.label_str() == "w").expect("spoken English /w/");
    assert!((en_w.targets.get(ArticKey::LipAp).unwrap() - 0.04).abs() < 1e-6);
    assert!((en_w.targets.get(ArticKey::LipProt).unwrap() - 1.50).abs() < 1e-6);
    assert!((en_w.targets.get(ArticKey::LipWidth).unwrap() - 0.0).abs() < 1e-6);
    assert!((en_w.targets.get(ArticKey::TbX).unwrap() - 2.15).abs() < 1e-6);
    assert!((en_w.targets.get(ArticKey::TbY).unwrap() - 7.30).abs() < 1e-6);
    assert!((en_w.targets.get(ArticKey::TtCurl).unwrap() - 0.0).abs() < 1e-6);

    // Non-English speech and singing must keep the base /w/ targets untouched.
    for (english_speech, spoken) in [(false, true), (true, false)] {
        let p = plan_of("paper walks", english_speech, spoken);
        let w = p.gestures.iter().find(|g| g.label_str() == "w").expect("base /w/");
        assert!((w.targets.get(ArticKey::LipAp).unwrap() - 0.28).abs() < 1e-6);
        assert!((w.targets.get(ArticKey::LipProt).unwrap() - 1.40).abs() < 1e-6);
        assert!((w.targets.get(ArticKey::LipWidth).unwrap() - 0.05).abs() < 1e-6);
        assert!((w.targets.get(ArticKey::TbX).unwrap() - 2.30).abs() < 1e-6);
        assert!((w.targets.get(ArticKey::TbY).unwrap() - 7.35).abs() < 1e-6);
        assert!(w.targets.get(ArticKey::TtCurl).is_none());
    }
}


#[test]
fn spoken_english_lax_ih_and_postalv_high_front_dome() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool, sung: Option<bool>| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(84.5), rate: Some(0.86), english_speech, sung, ..Default::default() },
        )
    };
    let ih_dur = |p: &chimera::phonetics::Plan| {
        let s = p.segments.iter().find(|s| s.ipa == "ɪ\u{0320}").expect("ɪ̠ seg");
        s.t1 - s.t0
    };

    // 1. Stressed monophthong /ɪ/ ("hill", "ship") trims overstretched Klatt inherent (135 -> 105 ms)
    //    in spoken English only, staying cleanly shorter than tense /eɪ/.
    let hill_en = plan_of("hill", true, None);
    let hill_plain = plan_of("hill", false, None);
    let hill_sung = plan_of("hill", true, Some(true));
    assert!(
        ih_dur(&hill_en) < ih_dur(&hill_plain) - 0.035,
        "spoken English 'hill' /ɪ/ ({:.3} s) should shorten vs plain ({:.3} s)",
        ih_dur(&hill_en),
        ih_dur(&hill_plain)
    );
    assert!((ih_dur(&hill_sung) - ih_dur(&hill_plain)).abs() < 1e-6, "sung /ɪ/ must stay untouched");

    // 2. Unstressed function-word /ɪ/ ("is") compresses in running speech; isolated
    // pre-coda-/ɹ/ /ɪ/ ("clear") and /ɔɪ/ ("boy") keep their durations untouched.
    let is_en = plan_of("Rice is warm.", true, None);
    let is_plain = plan_of("Rice is warm.", false, None);
    assert!(
        ih_dur(&is_plain) - ih_dur(&is_en) > 0.008,
        "unstressed /ɪ/ in 'is' should compress ({:.3} vs plain {:.3})",
        ih_dur(&is_en),
        ih_dur(&is_plain)
    );
    let clear_en = plan_of("clear", true, None);
    let clear_plain = plan_of("clear", false, None);
    assert!(
        (ih_dur(&clear_en) - ih_dur(&clear_plain)).abs() < 1e-6,
        "pre-rhotic /ɪɹ/ in 'clear' must keep its duration ({:.3} vs {:.3})",
        ih_dur(&clear_en),
        ih_dur(&clear_plain)
    );
    let boy_en = plan_of("boy", true, None);
    let boy_plain = plan_of("boy", false, None);
    assert!(
        (ih_dur(&boy_en) - ih_dur(&boy_plain)).abs() < 1e-6,
        "/ɔɪ/ offglide in 'boy' must keep its duration ({:.3} vs {:.3})",
        ih_dur(&boy_en),
        ih_dur(&boy_plain)
    );

    // 3. Postalveolar dome releases 20 ms early (ramp_out 15 ms) before spoken English /i ɪ/
    //    ("sheep", "ship", "cheap"), but keeps t1 / 40 ms ramp_out before non-high-front vowels
    //    ("shop") and when not spoken English.
    let dome_of = |p: &chimera::phonetics::Plan| {
        let seg = p.segments.iter().find(|s| matches!(s.ipa.as_str(), "ʃ" | "tʃ")).expect("postalv seg");
        let g = p.gestures.iter().find(|g| g.label_str() == "postalv-dome").expect("postalv-dome");
        (seg.t1, g.t1, g.ramp_out)
    };
    for word in ["sheep", "ship", "cheap"] {
        let p_en = plan_of(word, true, None);
        let (seg_t1, g_t1, ro) = dome_of(&p_en);
        let p_plain = plan_of(word, false, None);
        let (s2, g2, ro2) = dome_of(&p_plain);
        assert!(
            seg_t1 - g_t1 > 0.018 && ro < ro2 - 0.008,
            "{word} spoken English postalv-dome should release ~20 ms early with shorter ramp_out (en: seg_t1={seg_t1:.3}, g_t1={g_t1:.3}, ro={ro:.3}; plain: seg_t1={s2:.3}, g_t1={g2:.3}, ro={ro2:.3})"
        );
        assert!(
            (s2 - g2).abs() < 1e-6 && ro2 > 0.020,
            "{word} non-English postalv-dome must stay untouched (seg_t1={s2:.3}, g_t1={g2:.3}, ro={ro2:.3})"
        );
    }
    let shop_en = plan_of("shop", true, None);
    let shop_plain = plan_of("shop", false, None);
    let (s_sh, g_sh, ro_sh) = dome_of(&shop_en);
    let (s_sp, g_sp, ro_sp) = dome_of(&shop_plain);
    assert!(
        (s_sh - g_sh).abs() < 1e-6 && (g_sh - g_sp).abs() < 1e-6 && (ro_sh - ro_sp).abs() < 1e-6,
        "'shop' postalv-dome before /ɑ/ must stay untouched (en: seg_t1={s_sh:.3}, g_t1={g_sh:.3}, ro={ro_sh:.3}; plain: seg_t1={s_sp:.3}, g_t1={g_sp:.3}, ro={ro_sp:.3})"
    );
}

#[test]
fn spoken_english_delays_stop_and_affricate_closure_after_coda_r() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool, sung: Option<bool>| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(84.5), rate: Some(0.86), english_speech, sung, ..Default::default() },
        )
    };
    let lead_before_seg = |plan: &chimera::phonetics::Plan, ipa: &str| {
        let seg = plan.segments.iter().rfind(|s| s.ipa == ipa).unwrap_or_else(|| panic!("missing {ipa}"));
        let clo = plan
            .gestures
            .iter()
            .find(|g| g.label_str() == ipa && g.strength >= 20.0 && g.t0 >= seg.t0 - 0.05)
            .unwrap_or_else(|| panic!("missing closure gesture for {ipa}"));
        seg.t0 - clo.t0
    };

    // Stops (labial /p/, alveolar /d/, velar /k/) and voiceless affricate /tʃ/ after coda /ɹ/
    // delay closure in spoken English so they do not seal 22–31 ms inside the ~69 ms coda /ɹ/.
    for (word, ipa, expected_delta) in [("sharp", "p", 0.008), ("board", "d", 0.012), ("dark", "k", 0.012), ("porch", "tʃ", 0.012)] {
        let en = plan_of(word, true, None);
        let plain = plan_of(word, false, None);
        let sung = plan_of(word, true, Some(true));
        let lead_en = lead_before_seg(&en, ipa);
        let lead_plain = lead_before_seg(&plain, ipa);
        let lead_sung = lead_before_seg(&sung, ipa);
        let diff = lead_plain - lead_en;
        assert!(
            (diff - expected_delta).abs() < 1e-6,
            "{word} /{ipa}/: expected {:.3} s post-/ɹ/ closure delay in spoken English, got {:.4} s (plain={:.4}, en={:.4})",
            expected_delta,
            diff,
            lead_plain,
            lead_en
        );
        assert!(
            (lead_sung - lead_plain).abs() < 1e-6,
            "{word} /{ipa}/: singing must not get spoken-English post-/ɹ/ closure delay (sung={:.4}, plain={:.4})",
            lead_sung,
            lead_plain
        );
    }
}

#[test]
fn spoken_english_pre_fortis_aa_caps_medial_shop_not_final_chalk() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech, ..Default::default() },
        )
    };
    let aa_dur = |p: &chimera::phonetics::Plan| {
        let s = p.segments.iter().find(|s| s.ipa.starts_with('ɑ')).expect("ɑ seg");
        s.t1 - s.t0
    };

    // Medial Continuation break ("A bright shop | chooses..."): pre-fortis /ɑ̘/ before /p/
    // is capped (~180 ms spoken) instead of stretching to 276 ms (*shop* → *sharp*).
    let shop_en = plan_of("A bright shop chooses the gentle sheet.", true);
    let shop_plain = plan_of("A bright shop chooses the gentle sheet.", false);
    assert!(aa_dur(&shop_en) <= 0.195, "shop /ɑ̘/ should be capped <= 195 ms, got {:.3} s", aa_dur(&shop_en));
    assert!(aa_dur(&shop_plain) > 0.240, "non-english_speech shop /ɑ̘/ stays unchanged: {:.3} s", aa_dur(&shop_plain));

    // Utterance-final Statement ("The fresh chalk.") keeps some lengthening, but a
    // voiceless coda no longer takes Klatt's full 1.4× (that made 250–310 ms vowels).
    let chalk_en = plan_of("The fresh chalk.", true);
    let chalk = aa_dur(&chalk_en);
    assert!(
        chalk > 0.140 && chalk < 0.230,
        "utterance-final chalk /ɑ̘/ should be a moderated voiceless-coda length, got {chalk:.3} s"
    );
}

#[test]
fn reading_clips_medial_aa_in_a_fricative_stop_coda() {
    use chimera::phonetics::planner::{plan_phrases, PlanOptions};
    for body in ["male", "female"] {
        let options = PlanOptions {
            body: body.into(), rate: Some(0.86), english_speech: true, ..Default::default()
        };
        let aa_ms = |text: &str, ipa_input: bool| {
            let plan = plan_phrases(&phrase_inputs(text), &PlanOptions { ipa_input, ..options.clone() });
            let vowel = plan.segments.iter().find(|s| s.ipa == "ɑ\u{0318}").unwrap();
            (vowel.t1 - vowel.t0) * 1000.0
        };
        for text in ["The long fork reads a soft hill.", "The cost fell."] {
            let ms = aa_ms(text, false);
            assert!((179.0..182.0).contains(&ms), "{body} {text} /ɑ/ {ms} ms");
        }
        let raw = aa_ms("The long fork reads a soft hill.", true);
        assert!(raw > 190.0, "{body} explicitly transcribed /ɑ/ {raw} ms");
        for text in ["The room is soft.", "They cough twice."] {
            let ms = aa_ms(text, false);
            assert!(ms > 190.0, "{body} {text} /ɑ/ {ms} ms");
        }
    }
}

#[test]
fn spoken_english_short_phones_are_not_swallowed_by_the_ramp() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech: true, ..Default::default() },
        )
    };
    // "planks" /æ/ was ~301 ms (phrase-final ×1.4 through a nasal, then rate 0.86).
    let planks = plan_of("The planks.");
    let ae = planks.segments.iter().find(|s| s.ipa.starts_with('æ')).expect("planks æ");
    let ae_dur = ae.t1 - ae.t0;
    assert!(ae_dur < 0.230 && ae_dur > 0.100, "planks /æ/ {ae_dur:.3} s");
    // A short unstressed vowel's articulatory ramps must leave a hold, not meet in the middle.
    let on = plan_of("Sit on it.");
    if let Some(vowel) = on.segments.iter().find(|s| s.kind == "vowel" && s.stress == Some(0) && (s.t1 - s.t0) < 0.080) {
        let dur = vowel.t1 - vowel.t0;
        let gest = on
            .gestures
            .iter()
            .find(|g| g.label_str() == vowel.ipa && g.strength <= 1.5 && (g.t0 - vowel.t0).abs() < 0.03)
            .expect("vowel gesture");
        assert!(gest.ramp_in + gest.ramp_out <= dur + 0.004, "ramps {:.3}+{:.3} swallow {:.3} s {}", gest.ramp_in, gest.ramp_out, dur, vowel.ipa);
        assert!(gest.ramp_in >= 0.012 && gest.ramp_out >= 0.012, "ramp floor");
    }
    // Singing and non-English plans are not on this path.
    let plain = plan_phrases(
        &g2p()
            .to_phrases("The planks.")
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect::<Vec<_>>(),
        &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech: false, ..Default::default() },
    );
    let plain_ae = plain.segments.iter().find(|s| s.ipa.starts_with('æ')).expect("plain æ");
    assert!(plain_ae.t1 - plain_ae.t0 > ae_dur + 0.040, "non-english planks stays long");
}

#[test]
fn spoken_english_dh_after_stop_avoids_helped_and_crushed_at_the() {
    use chimera::anatomy::human::ArticKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech, ..Default::default() },
        )
    };

    // "Help the": /ð/ after voiceless bilabial /p/ stays a tightened fricative and /p/ ends
    // glottal abduction slightly before t1, avoiding a voiceless [pt] double burst (*helped the*).
    let help_en = plan_of("Help the woman get back to her feet.", true);
    let help_plain = plan_of("Help the woman get back to her feet.", false);
    let p_idx = help_en.segments.windows(2).position(|w| w[0].ipa == "p" && w[1].ipa == "ð").expect("p + ð");
    let p_seg = &help_en.segments[p_idx];
    let dh_seg = &help_en.segments[p_idx + 1];
    assert_eq!(dh_seg.kind, "fricative", "spoken English /ð/ after /p/ stays a fricative");
    let dh_plain = help_plain.segments.iter().find(|s| s.ipa == "ð").expect("plain ð");
    assert_eq!(dh_plain.kind, "stop", "non-english_speech /ð/ after /p/ remains a stop");
    let p_asp = help_en
        .gestures
        .iter()
        .find(|g| g.label_str() == "aspiration" && g.t0 >= p_seg.t0 && g.t0 < p_seg.t1)
        .expect("/p/ abduction");
    assert!(p_asp.t1 < p_seg.t1, "/p/ abduction before /ð/ should end before p.t1: {:.3} vs {:.3}", p_asp.t1, p_seg.t1);

    // "at the": alveolar /t/ must not extend its full seal (TtY) across /ð/.
    let at_en = plan_of("The girl at the booth sold fifty bonds.", true);
    let t_idx = at_en.segments.windows(2).position(|w| w[0].ipa == "t" && w[1].ipa == "ð").expect("t + ð");
    let t_seg = &at_en.segments[t_idx];
    let dh2 = &at_en.segments[t_idx + 1];
    let t_tip = at_en
        .gestures
        .iter()
        .find(|g| g.label_str() == "t" && g.targets.get(ArticKey::TtY).is_some() && (g.t0 - t_seg.t0).abs() < 0.03)
        .expect("/t/ tip gesture");
    assert!(t_tip.t1 < dh2.t0 + 0.015, "/t/ must not hold across /ð/: t_tip.t1={:.3}, dh.t0={:.3}, dh.t1={:.3}", t_tip.t1, dh2.t0, dh2.t1);
}

#[test]
fn spoken_english_voiced_affricate_keeps_coda_voicing_and_moderate_rounding() {
    use chimera::anatomy::human::ArticKey;
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{EXHALE_LABEL, PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech, ..Default::default() },
        )
    };

    let sponge_en = plan_of("The plain pitcher shoves a huge sponge.", true);
    let sponge_plain = plan_of("The plain pitcher shoves a huge sponge.", false);
    let last_abd = |p: &chimera::phonetics::Plan| {
        p.gestures
            .iter()
            .rev()
            .find(|g| g.label_str() == "voiced affricate")
            .and_then(|g| g.targets.get(ControlKey::ABDUCTION))
            .unwrap()
    };
    let last_lip = |p: &chimera::phonetics::Plan| {
        p.gestures
            .iter()
            .rev()
            .find(|g| g.label_str() == "dʒ" && g.targets.get(ArticKey::LipProt).is_some())
            .and_then(|g| g.targets.get(ArticKey::LipProt))
            .unwrap()
    };
    let last_exh_rin = |p: &chimera::phonetics::Plan| {
        p.gestures.iter().rev().find(|g| g.label_str() == EXHALE_LABEL).unwrap().ramp_in
    };
    assert!((last_abd(&sponge_en) - 0.18).abs() < 1e-6);
    assert!((last_abd(&sponge_plain) - 0.36).abs() < 1e-6);
    assert!((last_lip(&sponge_en) - 0.45).abs() < 1e-6);
    assert!((last_lip(&sponge_plain) - 0.75).abs() < 1e-6);
    assert!((last_exh_rin(&sponge_en) - 0.015).abs() < 1e-6);
    assert!((last_exh_rin(&sponge_plain) - 0.03).abs() < 1e-6);

    // Medial Continuation break ("The tall judge | washes...") keeps the gentle 30 ms exhale ramp.
    let judge_en = plan_of("The tall judge washes a purple cherry.", true);
    let first_exh = judge_en.gestures.iter().find(|g| g.label_str() == EXHALE_LABEL).unwrap();
    assert!((first_exh.ramp_in - 0.03).abs() < 1e-6);
}

#[test]
fn spoken_english_th_slit_and_male_ae_height() {
    use chimera::anatomy::human::{ArticKey, BodyMix};
    use chimera::phonetics::english::spoken_shift;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech, ..Default::default() },
        )
    };

    let thin_en = plan_of("The thin road.", true);
    let thin_plain = plan_of("The thin road.", false);
    let th_tty = |p: &chimera::phonetics::Plan| {
        p.gestures.iter().find(|g| g.label_str() == "θ").and_then(|g| g.targets.get(ArticKey::TtY)).unwrap()
    };
    assert!((th_tty(&thin_en) - th_tty(&thin_plain)).abs() < 1e-6, "spoken /θ/ keeps the calibrated tip height");

    // Male /æ̠/ must not carry positive TbY raising (which previously dropped male F1 below /ɛ/).
    let (_, male_tby) = spoken_shift("æ\u{0320}", BodyMix::new(0.0, 0.0)).expect("æ̠ shift");
    assert!(male_tby <= 0.0, "male æ̠ TbY shift should not raise the tongue: {male_tby}");
}

fn vowel_base(ipa: &str) -> bool {
    matches!(
        base_of(ipa),
        "ɑ" | "æ" | "ʌ" | "ə" | "ɔ" | "aʊ" | "aɪ" | "ɛ" | "ɝ" | "ɚ" | "eɪ" | "ɪ" | "i" | "oʊ" | "ɔɪ" | "ʊ" | "u" | "ɐ"
    )
}

/// Base IPA of each occurrence of `target`, with a stress digit on every vowel (`ɹɛ1d`).
fn readings_of(text: &str, target: &str) -> Vec<String> {
    let mut out = Vec::new();
    for p in g2p().to_phrases(text) {
        let mut wi = 0usize;
        let mut cur = String::new();
        for s in &p.segments {
            cur.push_str(base_of(&s.ipa));
            if vowel_base(&s.ipa) {
                cur.push(char::from(b'0' + s.stress.unwrap_or(0)));
            }
            if s.word_end == Some(true) {
                if p.words.get(wi).map(String::as_str) == Some(target) {
                    out.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                wi += 1;
            }
        }
    }
    out
}

fn vowel_stress_of(text: &str, word: &str, nth: usize) -> Option<u8> {
    let mut seen = 0usize;
    for p in g2p().to_phrases(text) {
        let mut wi = 0usize;
        let mut stress = None;
        let mut took = false;
        for s in &p.segments {
            if !took && vowel_base(&s.ipa) {
                stress = s.stress;
                took = true;
            }
            if s.word_end == Some(true) {
                if p.words.get(wi).map(String::as_str) == Some(word) {
                    if seen == nth {
                        return stress;
                    }
                    seen += 1;
                }
                wi += 1;
                stress = None;
                took = false;
            }
        }
    }
    None
}

#[test]
fn homograph_sentences_use_the_pos_reading() {
    // 12/12: both tokens of each of the six probe sentences.
    // Final /d/ flaps before a reduced vowel ("read it", "record a", "record in"); the vowel is the contrast.
    assert_eq!(readings_of("I read the book yesterday, and I will read it again tonight.", "read"), ["ɹɛ1d", "ɹi1ɾ"]);
    assert_eq!(readings_of("They live in a quiet town and watch live music every Friday.", "live"), ["lɪ1v", "laɪ1v"]);
    assert_eq!(readings_of("Heavy lead pipes can lead to serious trouble.", "lead"), ["lɛ1d", "li1d"]);
    assert_eq!(readings_of("Strong wind made it hard to wind the loose rope.", "wind"), ["wɪ1nd", "waɪ1nd"]);
    assert_eq!(readings_of("We will record a new record in the studio tomorrow.", "record"), ["ɹɪ0kɔ1ɹɾ", "ɹɛ1kɚ0ɾ"]);
    assert_eq!(readings_of("Please close the window because the storm is very close.", "close"), ["kloʊ1z", "kloʊ1s"]);
}

#[test]
fn out_of_list_verbs_are_tagged_and_phrased() {
    use chimera::phonetics::pos_tagger::{self, Pos};
    let g = g2p();
    let words = |text: &str| g.to_phrases(text).iter().map(|p| p.words.join(" ")).collect::<Vec<_>>().join(" | ");
    assert_eq!(words("The tall engineer from Chicago designed a faster engine."), "the tall engineer from chicago | designed a faster engine");
    assert_eq!(words("My older sister who lives abroad repaired the broken clock."), "my older sister | who lives abroad | repaired the broken clock");
    assert_eq!(
        words("Although the weather looked terrible, the small crew delivered the supplies on time."),
        "although the weather | looked terrible | the small crew | delivered the supplies on time"
    );
    assert_eq!(
        words("The curious traveler discovered a narrow trail behind the old stone bridge."),
        "the curious traveler | discovered a narrow trail behind the old stone bridge"
    );
    for verb in ["designed", "repaired", "delivered", "discovered"] {
        let tags = pos_tagger::tag_sentence(&[verb]);
        assert_eq!(tags[0], Pos::VerbPast, "{verb}");
    }
    // Short Harvard sentences stay one phrase when the old list refused the verb.
    assert_eq!(words("A cold paper walks under the sharp tree."), "a cold paper walks under the sharp tree");
    assert_eq!(words("The hogs were fed chopped corn and garbage."), "the hogs were fed chopped corn and garbage");
    // "sold" is already on the irregular list, so this held-out sentence keeps its subject break.
    assert_eq!(words("The girl at the booth sold fifty bonds."), "the girl at the booth | sold fifty bonds");
    // A verb-lemma word tagged as a noun (e.g. clause-final "on-demand spend") must not trigger a
    // heavy-subject break that strands the noun alone as a trailing phrase.
    assert_eq!(
        words("Additional usage beyond limits consumes Other Models quota or on-demand spend."),
        "additional usage beyond limits consumes other models quota or on-demand spend"
    );
}

#[test]
fn compounds_yield_and_particles_keep_stress() {
    assert_eq!(role_of("A dark green greenhouse sits beside the coffee shop.", "shop", 0), 4);
    assert_eq!(role_of("The bus driver waited near the post office.", "office", 0), 4);
    assert_eq!(role_of("The curious traveler discovered a narrow trail behind the old stone bridge.", "bridge", 0), 4);
    // Subject heads and adjective+noun pairs keep a full accent.
    assert_eq!(role_of("The bus driver waited near the post office.", "driver", 0), 0);
    assert_eq!(role_of("The birch canoe slid on the smooth planks.", "planks", 0), 0);
    assert_eq!(role_of("Rice is often served in round bowls.", "bowls", 0), 0);
    assert_eq!(role_of("The birch canoe slid on the smooth planks.", "canoe", 0), 0);
    // "off" / "up" were unstressed strong forms; as licensed verb particles they keep lexical stress.
    assert_eq!(vowel_stress_of("Turn off the bright kitchen light before you leave.", "off", 0), Some(1));
    assert_eq!(vowel_stress_of("She picked up the heavy box and put it down.", "up", 0), Some(1));
    assert_eq!(vowel_stress_of("She picked up the heavy box and put it down.", "down", 0), Some(1));
    assert_eq!(vowel_stress_of("The birch canoe slid on the smooth planks.", "on", 0), Some(0));
    // "out" stays unstressed in exclamations ("watch out").
    assert_eq!(vowel_stress_of("Watch out for the ice!", "out", 0), Some(0));
    // Musical "bass" vs fish "bass".
    assert_eq!(readings_of("He played bass guitar after eating sea bass.", "bass"), ["beɪ1s", "bæ1s"]);
}

#[test]
fn pos_model_is_small_and_tags_quickly() {
    use chimera::phonetics::pos_tagger::{self, Pos};
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;
    assert_eq!(pos_tagger::fnv_hash("bias"), 16046958360727669156);
    assert_eq!(pos_tagger::fnv_hash("w=read"), 14220720456029794961);
    let raw = pos_tagger::model_bytes();
    assert!(raw.starts_with(b"CPOS"));
    let mut enc = GzEncoder::new(Vec::new(), Compression::new(9));
    enc.write_all(raw).unwrap();
    let gz = enc.finish().unwrap().len();
    let words = ["i", "read", "the", "book", "yesterday", "and", "i", "will", "read", "it", "again", "tonight"];
    let t0 = std::time::Instant::now();
    let n = 2000;
    for _ in 0..n {
        std::hint::black_box(pos_tagger::tag_sentence(&words));
    }
    let us = t0.elapsed().as_secs_f64() * 1.0e6 / n as f64;
    eprintln!(
        "pos model raw {} bytes ({:.1} KB) gzip {} bytes ({:.1} KB) scale {:.4} features {} latency {:.2} us/sentence",
        raw.len(),
        raw.len() as f64 / 1024.0,
        gz,
        gz as f64 / 1024.0,
        pos_tagger::model_scale(),
        pos_tagger::model_features(),
        us
    );
    assert!(gz <= 100 * 1024, "gzipped model {gz} bytes");
    let tags = pos_tagger::tag_sentence(&words);
    assert_eq!(tags[1], Pos::VerbPast);
    assert_eq!(tags[8], Pos::VerbBase);
    // Release builds stay well under 0.1 ms. Debug is looser so `cargo test` without --release still passes.
    let limit = if cfg!(debug_assertions) { 2000.0 } else { 100.0 };
    assert!(us < limit, "tag latency {us:.1} us");
}

/// Sum the two halves of a falling diphthong that sit immediately before `coda`
/// (one sonorant, such as dark /l/, may intervene).
fn diphthong_before(plan: &chimera::phonetics::Plan, nucleus: &str, offglide: &str, coda: &str) -> f64 {
    let s = &plan.segments;
    let i = s
        .windows(3)
        .rposition(|w| w[0].ipa == nucleus && w[1].ipa == offglide && w[2].ipa == coda)
        .or_else(|| {
            s.windows(4).rposition(|w| w[0].ipa == nucleus && w[1].ipa == offglide && w[3].ipa == coda && w[2].kind != "vowel")
        })
        .unwrap_or_else(|| panic!("no {nucleus}+{offglide} before {coda} in {}", s.iter().map(|x| x.ipa.as_str()).collect::<String>()));
    (s[i].t1 - s[i].t0) + (s[i + 1].t1 - s[i + 1].t0)
}

#[test]
fn spoken_english_pre_fortis_final_diphthongs_separate_voiceless_and_voiced_codas() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "female".into(), t0: 0.05, f0: Some(168.0), rate: Some(0.86), english_speech: true, ..Default::default() },
        )
    };
    const O: &str = "o\u{0320}";
    const U: &str = "u\u{031F}";
    const E: &str = "e\u{0320}";
    const I: &str = "i\u{0320}";
    // Medial "coat" stays uncapped so medial stops do not drop.
    let coat = diphthong_before(&plan_of("Mend the coat before you go out."), O, U, "t");
    let code = diphthong_before(&plan_of("Mend the code before you go out."), O, U, "d");
    assert!(coat > 0.180, "medial unreleased coat stays uncapped, got {coat:.3}");
    assert!(code + 0.005 >= coat, "medial code {code:.3} vs coat {coat:.3}");
    // Phrase-final lengthening stays, but the voiceless diphthong is capped under the voiced one.
    let coat_f = diphthong_before(&plan_of("The frost air passed through the coat."), O, U, "t");
    let code_f = diphthong_before(&plan_of("The frost air passed through the code."), O, U, "d");
    assert!(code_f - coat_f >= 0.120, "final coat {coat_f:.3} vs code {code_f:.3}");
    assert!(coat_f <= 0.220, "final coat diphthong capped, got {coat_f:.3}");
    // "lake" is phrase-final /eɪ/; the cap keeps it under the monophthong of "leg".
    let lake = diphthong_before(&plan_of("Take the winding path to reach the lake."), E, I, "k");
    assert!((lake - 0.163).abs() < 0.012, "phrase-final lake /eɪ/ uses the final cap, got {lake:.3}");
    // Other languages keep the compressed factor: no diphthong cap.
    let phrases: Vec<PhraseInput> = g
        .to_phrases("The frost air passed through the coat.")
        .into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plain = plan_phrases(
        &phrases,
        &PlanOptions { body: "female".into(), t0: 0.05, f0: Some(168.0), rate: Some(0.86), english_speech: false, ..Default::default() },
    );
    let coat_plain = diphthong_before(&plain, O, U, "t");
    assert!(coat_plain > coat_f + 0.05, "other languages uncapped: english {coat_f:.3} plain {coat_plain:.3}");
}

#[test]
fn pre_tonic_aspirated_stop_schwa_is_protected_without_stretching_post_tonic_reductions() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "female".into(), t0: 0.05, f0: Some(168.0), rate: Some(0.86), english_speech: true, ..Default::default() },
        )
    };
    // "birch canoe": word-initial aspirated /k/ + pre-tonic /ə/ before stressed /u/
    // gets the 80 ms pre-rate floor so aspiration does not eat all modal voicing ("canoe" → "glue").
    let canoe = plan_of("The birch canoe slid on the smooth planks.");
    let schwa_i = canoe.segments.windows(2).position(|w| w[0].ipa == "k" && w[1].ipa.starts_with('ə')).expect("canoe schwa");
    let schwa = &canoe.segments[schwa_i + 1];
    assert!(schwa.t1 - schwa.t0 >= 0.085, "canoe schwa long enough to phonate at male pitch: {:.3}", schwa.t1 - schwa.t0);
    // Post-tonic "chicken" (/k ə n/) and monosyllabic "to" (/t ə/) stay reduced.
    let chicken = plan_of("These days a chicken leg is a rare dish.");
    let ck_i = chicken.segments.windows(2).position(|w| w[0].ipa == "k" && w[1].ipa.starts_with('ə')).expect("chicken schwa");
    let ck_schwa = &chicken.segments[ck_i + 1];
    assert!(ck_schwa.t1 - ck_schwa.t0 < 0.075, "post-tonic chicken schwa must stay reduced: {:.3}", ck_schwa.t1 - ck_schwa.t0);
    let to = plan_of("Help the woman get back to her feet.");
    let to_i = to.segments.windows(2).position(|w| w[0].ipa == "t" && w[1].ipa.starts_with('ə')).expect("to schwa");
    let to_schwa = &to.segments[to_i + 1];
    assert!(to_schwa.t1 - to_schwa.t0 < 0.075, "function-word 'to' schwa must stay reduced: {:.3}", to_schwa.t1 - to_schwa.t0);
}

#[test]
fn connected_english_protects_bursts_links_and_reduces_only_medial_lax_vowels() {
    use chimera::anatomy::human::ArticKey;
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool, sung: Option<bool>| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech, sung, ..Default::default() },
        )
    };
    let overlaps = |plan: &chimera::phonetics::Plan, label: &str, t0: f64, t1: f64| {
        plan.gestures.iter().any(|g| g.label_str() == label && g.t0 < t1 && g.t1 > t0)
    };

    // Final /t/ of a multi-word statement keeps a burst-breath; the declination plateau
    // still lands below 0.70. A one-word citation and a sung phrase do not.
    let parked = plan_of("The car is parked.", true, None);
    let t = parked.segments.iter().rfind(|s| s.ipa == "t").expect("final t");
    assert!(overlaps(&parked, "burst-breath", t.t0, t.t1), "parked /t/ burst-breath");
    let plateau = parked.gestures.iter().filter(|g| g.label_str() == "breath").filter_map(|g| g.targets.get(ControlKey::BREATH)).fold(1.0, f64::min);
    assert!(plateau > 0.65 && plateau < 0.82, "Q4 breath plateau stays supported, got {plateau}");
    assert!(plan_of("parked.", true, None).gestures.iter().all(|g| g.label_str() != "burst-breath"), "citation parked");
    assert!(plan_of("The car is parked.", true, Some(true)).gestures.iter().all(|g| g.label_str() != "burst-breath"), "sung parked");
    assert!(plan_of("The car is parked.", false, None).gestures.iter().all(|g| g.label_str() != "burst-breath"), "non-english parked");

    let faced = plan_of("Four hours of steady work faced us.", true, None);
    let ipa_line: String = faced.segments.iter().map(|s| s.ipa.as_str()).collect::<Vec<_>>().join(" ");
    let us = faced.segments.windows(2).position(|w| w[0].ipa == "t" && (w[1].ipa.starts_with('ʌ') || w[1].ipa.starts_with('ə') || w[1].ipa.starts_with('ɐ'))).unwrap_or_else(|| panic!("faced us in {ipa_line}"));
    let ft = &faced.segments[us];
    assert!(overlaps(&faced, "burst-breath", ft.t0, ft.t1), "faced /t/ {:.3}-{:.3} burst-breath", ft.t0, ft.t1);

    // Word-final /ɚ/ before /ɹ/ keeps the longer Klatt nucleus; before /b/ it stays compressed.
    let er_dur = |text: &str| {
        let p = plan_of(text, true, None);
        let s = p.segments.iter().find(|s| (s.ipa.starts_with('ɝ') || s.ipa.starts_with('ɚ')) && s.stress == Some(0)).unwrap_or_else(|| panic!("{text}"));
        s.t1 - s.t0
    };
    let before_r = er_dur("See her round.");
    let before_b = er_dur("See her book.");
    assert!(before_r > before_b + 0.012, "her round {before_r:.3} s should outlast her book {before_b:.3} s");
    let cite = er_dur("her");
    let plain = {
        let p = plan_of("her", false, None);
        let s = p.segments.iter().find(|s| s.ipa.starts_with('ɝ') || s.ipa.starts_with('ɚ')).unwrap();
        s.t1 - s.t0
    };
    assert!((cite - plain).abs() < 1e-6, "citation her stays on the non-english duration ({cite:.3} vs {plain:.3})");

    // Medial stress-0 /ɪ/ moves toward schwa. Phrase-final /ɪ/, stressed /ɪ/, and tense /i/ do not.
    let ih_x = |text: &str, stress: u8| {
        let p = plan_of(text, true, None);
        let seg = p.segments.iter().find(|s| s.ipa.starts_with('ɪ') && s.stress == Some(stress)).unwrap_or_else(|| panic!("{text} stress {stress}"));
        let g = p
            .gestures
            .iter()
            .find(|g| g.label_str() == seg.ipa && g.strength <= 1.5 && (g.t0 - seg.t0).abs() < 0.05)
            .unwrap_or_else(|| panic!("{text} gesture"));
        g.targets.get(ArticKey::TbX).unwrap()
    };
    let medial = ih_x("Rice is warm.", 0);
    let alone = ih_x("is", 0);
    let schwa_x = {
        let p = plan_of("the", true, None);
        let seg = p.segments.iter().find(|s| s.ipa.starts_with('ə') || s.ipa.starts_with('ɐ')).expect("the");
        let g = p.gestures.iter().find(|g| g.label_str() == seg.ipa && g.strength <= 1.5).expect("schwa gesture");
        g.targets.get(ArticKey::TbX).unwrap()
    };
    assert!((medial - schwa_x).abs() < (alone - schwa_x).abs() - 0.02, "medial /ɪ/ TbX {medial:.3} should undershoot citation {alone:.3} toward schwa {schwa_x:.3}");
    assert!((ih_x("Sit on it.", 0) - ih_x("it", 0)).abs() < 1e-6, "phrase-final /ɪ/ stays at citation");
    assert!((ih_x("The ship is red.", 1) - ih_x("ship", 1)).abs() < 1e-6, "stressed /ɪ/ stays at citation");

    // Unstressed "the old" is a shorter, weaker glottal stop than "saw apples".
    let glot = |text: &str| {
        let p = plan_of(text, true, None);
        let seg = p.segments.iter().find(|s| s.ipa == "ʔ").unwrap_or_else(|| panic!("{text} has no ʔ"));
        let g = p.gestures.iter().find(|g| g.label_str() == "ʔ").unwrap();
        (seg.t1 - seg.t0, g.strength, g.targets.get(ControlKey::CLOSURE).unwrap())
    };
    let (old_d, old_s, old_c) = glot("Behind the old stone.");
    let (saw_d, saw_s, saw_c) = glot("She saw apples.");
    assert!(old_d < saw_d - 0.012, "the old ʔ {old_d:.3} s vs saw apples {saw_d:.3} s");
    assert!(old_s < saw_s && old_c < saw_c, "the old closure {old_s}/{old_c} vs {saw_s}/{saw_c}");
    assert!(plan_of("A narrow trail.", true, None).segments.iter().all(|s| s.ipa != "ʔ"), "a narrow is not a hiatus");
}

#[test]
fn diphthong_offglide_affricate_binds_across_the_word() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_of = |text: &str, english_speech: bool, sung: Option<bool>| {
        let phrases: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &phrases,
            &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(115.0), rate: Some(0.86), english_speech, sung, ..Default::default() },
        )
    };
    let holds = |text: &str, label: &str| plan_of(text, true, None).gestures.iter().filter(|g| g.label_str() == label).count();

    // Offglide # /tʃ/ binds across the word. Same-word *pitcher* and *fresh cheese* do not.
    // The seal is the short one (~28 ms): a ~50 ms seal was heard as a coda stop.
    assert_eq!(holds("Two shy chairs faced the wall.", "diph-affricate-hold"), 1);
    let shy = plan_of("Two shy chairs faced the wall.", true, None);
    let tsh = shy.segments.iter().find(|s| s.ipa == "tʃ").expect("tʃ");
    let bind = shy.gestures.iter().find(|g| g.label_str() == "diph-affricate-hold").unwrap();
    let seal = bind.t1 - tsh.t0;
    assert!(seal > 0.020 && seal < 0.050, "short seal into the groove, got {seal:.3} s");
    assert_eq!(holds("The grey cheese smells fine.", "diph-affricate-hold"), 1);
    assert_eq!(holds("The plain pitcher needs a wash.", "diph-affricate-hold"), 0);
    assert_eq!(holds("Fresh cheese needs a plate.", "diph-affricate-hold"), 0);
    assert!(plan_of("Two shy chairs.", true, Some(true)).gestures.iter().all(|g| g.label_str() != "diph-affricate-hold"));
    assert!(plan_of("Two shy chairs.", false, None).gestures.iter().all(|g| g.label_str() != "diph-affricate-hold"));
}

#[test]
fn stressed_goose_after_a_labial_backs_and_lowers_together() {
    use chimera::anatomy::human::ArticKey::{LipAp, TbX, TbY};
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    for body in ["male", "female"] {
        let posture = |text: &str, shift| {
            let phrases = g2p().to_phrases(text);
            assert_eq!(phrases.len(), 1);
            let opts = PlanOptions {
                body: body.into(), english_speech: true, rate: Some(0.86),
                phone_shift: shift, ..Default::default()
            };
            let plan = plan_utterance(&phrases[0].segments, &opts);
            plan.gestures.iter().find(|g| g.label_str() == "u\u{031F}").unwrap().targets
        };
        let labial = posture("They moved it.", None);
        let coronal = posture("They took two.", None);
        assert!(labial.get(TbX).unwrap() < coronal.get(TbX).unwrap());
        assert!(labial.get(TbY).unwrap() < coronal.get(TbY).unwrap());
        assert_eq!(labial.get(LipAp), coronal.get(LipAp));

        for text in ["Move.", "They saw the pool."] {
            let ordinary = posture(text, None);
            assert_eq!(ordinary.get(TbX), coronal.get(TbX), "{text}");
            assert_eq!(ordinary.get(TbY), coronal.get(TbY), "{text}");
        }
        let shifted = posture("They moved it.", Some([("u\u{031F}".into(),
            [("tbX".into(), 0.1)].into())].into()));
        assert!((shifted.get(TbX).unwrap() - labial.get(TbX).unwrap() - 0.1).abs() < 1e-12);
    }
}

#[test]
fn spoken_primary_nasal_and_stop_share_their_medial_oral_closure() {
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    let duration = |text: &str, nasal: &str, english_speech, sung, prescribed| {
        let mut phrases = g2p().to_phrases(text);
        assert_eq!(phrases.len(), 1);
        let segments = &mut phrases[0].segments;
        segments.iter_mut().find(|s| s.ipa == nasal).unwrap().dur = prescribed;
        let plan = plan_utterance(segments, &PlanOptions {
            english_speech, sung: Some(sung), rate: Some(1.0), ..Default::default()
        });
        let span = plan.segments.iter().find(|s| s.ipa == nasal).unwrap();
        span.t1 - span.t0
    };
    for (text, nasal) in [("She sent it.", "n"), ("The lamp fell.", "m"), ("They sank it.", "ŋ")] {
        let plain = duration(text, nasal, false, false, None);
        let spoken = duration(text, nasal, true, false, None);
        assert!((spoken - 2.0 * plain / 3.0).abs() < 1e-6, "{text}: {spoken} / {plain}");
        assert!((duration(text, nasal, true, true, None) - duration(text, nasal, false, true, None)).abs() < 1e-6);
        assert!((duration(text, nasal, true, false, Some(0.1)) - duration(text, nasal, false, false, Some(0.1))).abs() < 1e-6);
    }
    for (text, nasal) in [("She lit the lamp.", "m"), ("One dog fell.", "n"), ("The wing fell.", "ŋ")] {
        let spoken = duration(text, nasal, true, false, None);
        let plain = duration(text, nasal, false, false, None);
        assert!((spoken - plain).abs() < 1e-6, "{text}: {spoken} / {plain}");
    }
}

#[test]
fn goat_after_intervocalic_s_rounds_as_the_noise_releases() {
    use chimera::anatomy::human::ArticKey::{LipAp, LipProt, LipWidth, TbX};
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    for body in ["male", "female"] {
        let opts = PlanOptions { body: body.into(), english_speech: true, rate: Some(0.86), ..Default::default() };
        let render = |text: &str, options: &PlanOptions| {
            let phrases = g2p().to_phrases(text);
            plan_utterance(&phrases[0].segments, options)
        };
        let label = "GOAT lips after s";
        let p = render("They sold it.", &opts);
        let vowel = p.gestures.iter().find(|g| g.label_str() == "o\u{0320}").unwrap();
        let lips = p.gestures.iter().find(|g| g.label_str() == label).unwrap();
        assert!(vowel.targets.has(TbX) && !lips.targets.has(TbX));
        for key in [LipAp, LipProt, LipWidth] {
            assert!(lips.targets.has(key) && !vowel.targets.has(key));
        }
        assert!(lips.t0 - vowel.t0 > 0.015 && lips.t0 - vowel.t0 <= 0.025001);
        assert_eq!(lips.t1, vowel.t1);
        for text in ["They sat there.", "They soon left.", "Sold at last.", "The bus sold out.", "They showed it."] {
            assert!(render(text, &opts).gestures.iter().all(|g| g.label_str() != label), "{text}");
        }
        for alt in [
            PlanOptions { sung: Some(true), ..opts.clone() },
            PlanOptions { open_end: Some(true), ..opts.clone() },
            PlanOptions { english_speech: false, ..opts.clone() },
            PlanOptions { overlap: Some(0.8), ..opts.clone() },
        ] {
            assert!(render("They sold it.", &alt).gestures.iter().all(|g| g.label_str() != label));
        }
    }
}

#[test]
fn raw_ipa_keeps_the_spoken_style_and_its_nasal_cluster_durations() {
    use chimera::phonetics::{ipa::tokenize_ipa, planner::{PlanOptions, plan_utterance}};
    let options = PlanOptions { english_speech: true, ipa_input: true, ..Default::default() };
    for (text, nasal) in [("ˈbæmp tə", "m"), ("ə ˈwɛnt bə", "n"), ("ˈbæŋk tə", "ŋ")] {
        let phones = tokenize_ipa(text);
        let typed = plan_utterance(&phones, &options);
        let words = plan_utterance(&phones, &PlanOptions { ipa_input: false, ..options.clone() });
        let duration = |plan: &chimera::phonetics::Plan| {
            let segment = plan.segments.iter().find(|s| s.ipa == nasal).unwrap();
            segment.t1 - segment.t0
        };
        assert!((duration(&words) - duration(&typed) * (2.0 / 3.0)).abs() < 1e-9, "{text}");
        for (a, b) in typed.segments.iter().zip(&words.segments).filter(|(a, _)| a.ipa != nasal) {
            assert!(((a.t1 - a.t0) - (b.t1 - b.t0)).abs() < 1e-9, "{text}: {}", a.ipa);
        }
    }
}

#[test]
fn oral_mouth_offglide_keeps_its_own_tongue_and_jaw_in_running_english() {
    use chimera::anatomy::human::{ArticKey::{Jaw, LipAp, LipProt, TbX}, BodyMix};
    use chimera::phonetics::planner::{plan_utterance, PlanOptions};

    let posture = |text: &str, body: BodyMix, ipa_input: bool| {
        let phrases = g2p().to_phrases(text);
        let opts = PlanOptions { body, english_speech: true, ipa_input, ..Default::default() };
        let plan = plan_utterance(&phrases[0].segments, &opts);
        plan.gestures.iter().find(|g| g.label_str() == "ʊ\u{031F}").unwrap().targets
    };
    for (body, weight) in [(BodyMix::MALE, 1.0), (BodyMix::new(0.5, 0.0), 0.5),
        (BodyMix::FEMALE, 0.0), (BodyMix::CHILD, 0.0)] {
        let oral = posture("They shout today.", body, false);
        let citation = posture("Shout.", body, false);
        assert!((citation.get(TbX).unwrap() - oral.get(TbX).unwrap() - 0.175 * weight).abs() < 1e-10);
        assert!((oral.get(Jaw).unwrap() - citation.get(Jaw).unwrap() - 0.175 * weight).abs() < 1e-10);
        assert_eq!(oral.get(LipAp), citation.get(LipAp));
        assert_eq!(oral.get(LipProt), citation.get(LipProt));
        for text in ["They count today.", "They took a book.", "They say now."] {
            let other = posture(text, body, false);
            let literal = posture(text, body, true);
            assert_eq!(other.get(TbX), literal.get(TbX), "{text}");
            assert_eq!(other.get(Jaw), literal.get(Jaw), "{text}");
        }
        let typed = posture("They shout today.", body, true);
        assert_eq!(typed.get(TbX), citation.get(TbX));
        assert_eq!(typed.get(Jaw), citation.get(Jaw));
    }
}

#[test]
fn goose_after_intervocalic_s_keeps_its_rounded_vowel_and_releases_the_fricative() {
    use chimera::anatomy::human::ArticKey::{LipAp, LipProt, LipWidth, TbX};
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    for body in ["male", "female"] {
        let opts = PlanOptions { body: body.into(), english_speech: true, ..Default::default() };
        let render = |text: &str, o: &PlanOptions| plan_utterance(&g2p().to_phrases(text)[0].segments, o);
        let label = "GOOSE lips after s";
        for text in ["They soon left.", "We assume it."] {
            let p = render(text, &opts);
            let vowel = p.gestures.iter().find(|g| g.label_str() == "u\u{031F}").unwrap();
            let lips = p.gestures.iter().find(|g| g.label_str() == label).unwrap();
            assert!(vowel.targets.has(TbX) && !lips.targets.has(TbX));
            assert!(lips.t0 > vowel.t0 && lips.t0 <= vowel.t0 + 0.025001);
            assert_eq!(lips.t1, vowel.t1);
            for key in [LipAp, LipProt, LipWidth] {
                assert!(lips.targets.has(key) && !vowel.targets.has(key));
            }
        }
        for text in ["Soon we left.", "They sold it.", "They stood up.", "We moved it."] {
            assert!(render(text, &opts).gestures.iter().all(|g| g.label_str() != label), "{text}");
        }
        for alt in [
            PlanOptions { ipa_input: true, ..opts.clone() },
            PlanOptions { sung: Some(true), ..opts.clone() },
            PlanOptions { open_end: Some(true), ..opts.clone() },
            PlanOptions { overlap: Some(0.12), ..opts.clone() },
        ] {
            assert!(render("They soon left.", &alt).gestures.iter().all(|g| g.label_str() != label));
        }
    }
}

#[test]
fn cross_word_consonant_coalescence_and_nasal_plosion() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let g = g2p();
    let opts = PlanOptions {
        body: "male".into(),
        t0: 0.08,
        rate: Some(0.86),
        english_speech: true,
        ..Default::default()
    };
    let render_text = |text: &str, o: &PlanOptions| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput {
                segments: p.segments,
                intonation: Some(p.intonation),
                pause: Some(p.pause),
            })
            .collect();
        plan_phrases(&inputs, o)
    };

    // Identical stops across a word boundary share their closure ("not too", "black cat").
    let not_too = render_text("But not too much.", &opts);
    let ts: Vec<_> = not_too.segments.iter().filter(|s| s.ipa == "t").collect();
    assert!(ts.len() >= 3, "expected t segments in 'but not too much': {ts:?}");
    let t_t = ts[2].t1 - ts[1].t0;
    assert!(t_t < 0.135, "cross-word /t#t/ should coalesce (< 135 ms), got {:.1} ms", t_t * 1000.0);

    let cat = render_text("The black cat.", &opts);
    let ks: Vec<_> = cat.segments.iter().filter(|s| s.ipa == "k").collect();
    assert_eq!(ks.len(), 2);
    let k_k = ks[1].t1 - ks[0].t0;
    assert!(k_k < 0.120, "cross-word /k#k/ should coalesce (< 120 ms), got {:.1} ms", k_k * 1000.0);

    // Cross-word homorganic Stop#Nasal ("but not"): shortens and holds oral seal through /n/.
    let n_seg = not_too.segments.iter().find(|s| s.ipa == "n").unwrap();
    let t_n = n_seg.t1 - ts[0].t0;
    assert!(t_n < 0.130, "cross-word /t#n/ should shorten (< 130 ms), got {:.1} ms", t_n * 1000.0);
    let but_t_hold = not_too
        .gestures
        .iter()
        .find(|g| g.label_str() == "t" && g.strength >= 30.0 && (g.t0 - ts[0].t0).abs() < 0.05)
        .unwrap();
    assert!(
        but_t_hold.t1 > n_seg.t0 + 0.020,
        "cross-word nasal plosion should hold /t/ seal well into /n/ ({} vs /n/ [{}, {}])",
        but_t_hold.t1,
        n_seg.t0,
        n_seg.t1
    );

    // Same-word /tn/ ("partner") keeps its own oral release before /n/ ends.
    let partner = render_text("A partner left.", &opts);
    let pt = partner.segments.iter().find(|s| s.ipa == "t").unwrap();
    let pn = partner.segments.iter().find(|s| s.ipa == "n").unwrap();
    let pt_hold = partner
        .gestures
        .iter()
        .find(|g| g.label_str() == "t" && g.strength >= 30.0 && (g.t0 - pt.t0).abs() < 0.05)
        .unwrap();
    assert!(pt_hold.t1 < pn.t1 - 0.02 && pt_hold.t1 <= pt.t1 + 1e-6, "same-word /tn/ must release early");

    // Typed IPA and singing do not coalesce cross-word pairs or extend nasal plosion.
    for alt in [
        PlanOptions { ipa_input: true, ..opts.clone() },
        PlanOptions { sung: Some(true), ..opts.clone() },
    ] {
        let p = render_text("But not too much.", &alt);
        let alt_ts: Vec<_> = p.segments.iter().filter(|s| s.ipa == "t").collect();
        let alt_n = p.segments.iter().find(|s| s.ipa == "n").unwrap();
        let alt_hold = p
            .gestures
            .iter()
            .find(|g| g.label_str() == "t" && g.strength >= 30.0 && (g.t0 - alt_ts[0].t0).abs() < 0.05)
            .unwrap();
        assert!(alt_hold.t1 <= alt_ts[0].t1 + 1e-6, "ipa_input/sung should not nasal-plode");
        assert!(alt_ts[2].t1 - alt_ts[1].t0 > 0.160, "ipa_input/sung should not coalesce /t#t/");
        assert!(alt_n.t1 - alt_ts[0].t0 > 0.140, "ipa_input/sung should not coalesce /t#n/");
    }
}

#[test]
fn connected_english_reading_scopes_between_stops_floor_out_of_function_words() {
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases, plan_utterance};

    let g = g2p();
    let opts = PlanOptions {
        body: "male".into(),
        t0: 0.08,
        rate: Some(0.86),
        english_speech: true,
        ..Default::default()
    };
    let render_text = |text: &str| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput {
                segments: p.segments,
                intonation: Some(p.intonation),
                pause: Some(p.pause),
            })
            .collect();
        plan_phrases(&inputs, &opts)
    };

    // Unstressed function words across a word boundary are no longer forced to 100 ms / 0.86 ≈ 116 ms.
    let like_it = render_text("I like it better.");
    let it_ih = like_it.segments.iter().find(|s| base_of(&s.ipa) == "ɪ").unwrap();
    assert!(
        it_ih.t1 - it_ih.t0 < 0.080,
        "non-final function word 'it' should not hit 100 ms stop floor, got {:.1} ms",
        (it_ih.t1 - it_ih.t0) * 1000.0
    );

    let to_take = render_text("She went to take two.");
    let to_schwa = to_take.segments.iter().find(|s| base_of(&s.ipa) == "ə").unwrap();
    assert!(
        to_schwa.t1 - to_schwa.t0 < 0.085,
        "function word 'to' before a stop should not hit 100 ms floor, got {:.1} ms",
        (to_schwa.t1 - to_schwa.t0) * 1000.0
    );

    // Same-word stressed context and plain `tokenize_ipa` keep the 100 ms floor.
    let ipa_opts = PlanOptions { ipa_input: true, ..opts.clone() };
    let plain = plan_utterance(&tokenize_ipa("ˈbæmp tə ˈpætə"), &ipa_opts);
    let middle_schwa = &plain.segments[5];
    assert!(
        middle_schwa.t1 - middle_schwa.t0 >= 0.110,
        "plain IPA / typed IPA keeps between-stops floor, got {:.1} ms",
        (middle_schwa.t1 - middle_schwa.t0) * 1000.0
    );
}

#[test]
fn english_reading_contextual_not_no_and_degree_modifiers() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let g = g2p();

    // Citation lexicon entries remain unaffected.
    assert!(g.word("not", true).iter().all(|s| s.stress != Some(1) && s.length.is_none()));
    assert!(g.word("no", true).iter().all(|s| s.stress != Some(1) && s.length.is_none()));
    assert!(g.word("too", false).iter().all(|s| s.length.is_none() && s.pitch_role == 0));

    let phrases = g.to_phrases("I like it, but not too much.");
    let p2 = &phrases[1];
    let not_v = p2.segments.iter().find(|s| base_of(&s.ipa) == "ɑ").unwrap();
    let too_v = p2.segments.iter().find(|s| base_of(&s.ipa) == "u").unwrap();
    let much_v = p2.segments.iter().find(|s| base_of(&s.ipa) == "ʌ").unwrap();
    assert_eq!((not_v.stress, not_v.pitch_role, not_v.length), (Some(0), 3, Some(0.80)));
    assert_eq!((too_v.stress, too_v.pitch_role, too_v.length), (Some(1), 3, Some(0.76)));
    assert_eq!((much_v.stress, much_v.pitch_role, much_v.length), (Some(1), 0, None));

    // Phrase-final "too" stays outside prehead degree demotion.
    let tail_too = &g.to_phrases("He came too.")[0];
    let tail_too_v = tail_too.segments.iter().rfind(|s| base_of(&s.ipa) == "u").unwrap();
    assert_eq!(tail_too_v.length, None);

    // "very" trims only its stressed nucleus while reporting verbs ("said") stay untouched.
    let very = &g.to_phrases("That's not very good.")[0];
    let very_e = very.segments.iter().find(|s| base_of(&s.ipa) == "ɛ").unwrap();
    let very_i = very.segments.iter().find(|s| base_of(&s.ipa) == "i").unwrap();
    assert_eq!((very_e.stress, very_e.pitch_role, very_e.length), (Some(1), 3, Some(0.84)));
    assert_eq!(very_i.length, None);

    let said = &g.to_phrases("She said yes.")[0];
    assert!(said.segments.iter().all(|s| s.length.is_none()), "reporting verbs must keep full vowel duration");

    // Contextual "not" and "no" stress/accent assignments.
    let did_not = &g.to_phrases("He did not laugh.")[0];
    let dn_aa = did_not.segments.iter().find(|s| base_of(&s.ipa) == "ɑ").unwrap();
    assert_eq!((dn_aa.stress, dn_aa.pitch_role), (Some(1), 3));

    let or_not = &g.to_phrases("To be or not to be.")[0];
    let on_aa = or_not.segments.iter().find(|s| base_of(&s.ipa) == "ɑ").unwrap();
    assert_eq!((on_aa.stress, on_aa.pitch_role), (Some(1), 0));

    let no_int = &g.to_phrases("They had no money.")[0];
    let ni_o = no_int.segments.iter().find(|s| base_of(&s.ipa) == "oʊ" || s.ipa.starts_with('o')).unwrap();
    assert_eq!((ni_o.stress, ni_o.pitch_role), (Some(1), 3));

    let just_no = &g.to_phrases("No.")[0];
    assert_eq!(just_no.segments.iter().find(|s| base_of(&s.ipa) == "oʊ" || s.ipa.starts_with('o')).unwrap().stress, Some(1));

    // Verify rendered durations of "not" and "too" in "but not too much".
    let opts = PlanOptions { body: "male".into(), t0: 0.08, rate: Some(0.86), english_speech: true, ..Default::default() };
    let inputs: Vec<PhraseInput> = phrases
        .into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(&inputs, &opts);
    let r_not = plan.segments.iter().find(|s| base_of(&s.ipa) == "ɑ").unwrap();
    let r_too = plan.segments.iter().find(|s| base_of(&s.ipa) == "u").unwrap();
    assert!(r_not.t1 - r_not.t0 < 0.110, "pre-degree 'not' should shorten (< 110 ms), got {:.1} ms", (r_not.t1 - r_not.t0) * 1000.0);
    assert!(r_too.t1 - r_too.t0 < 0.140, "pre-head 'too' should shorten (< 140 ms), got {:.1} ms", (r_too.t1 - r_too.t0) * 1000.0);
}

#[test]
fn reduplicated_interjections_use_asymmetric_timing_and_complementary_smooth_contours() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::english::base_of;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let g = g2p();
    let phrases = g.to_phrases("\"Well, well, give it to me,\" said the Princess, \"and I will give you a kiss.\"");
    assert!(phrases.len() >= 3);
    assert_eq!(phrases[0].words, vec!["well"]);
    assert_eq!(phrases[1].words, vec!["well"]);
    assert!((phrases[0].pause - 0.025).abs() < 1e-6, "inter-word gap should be compact, got {}", phrases[0].pause);
    assert!(phrases[1].pause <= 0.11 + 1e-6, "trailing pause should flow into clause, got {}", phrases[1].pause);

    let v0 = phrases[0].segments.iter().find(|s| base_of(&s.ipa) == "ɛ").unwrap();
    let v1 = phrases[1].segments.iter().find(|s| base_of(&s.ipa) == "ɛ").unwrap();
    assert_eq!(v0.pitch_role, 7, "first reduplicated interjection gets lifted-arch role 7");
    assert_eq!(v1.pitch_role, 8, "second reduplicated continuation gets lower scoop-lift role 8");
    assert!(v0.length.unwrap() < 0.90 && v1.length.unwrap() > 1.02, "asymmetric durations: {:?} vs {:?}", v0.length, v1.length);

    // Sentence-final reduplication ("No, no.") shapes the lead but keeps the final statement fall.
    let no_no = g.to_phrases("No, no.");
    assert_eq!(no_no.len(), 2);
    assert!(no_no[0].segments.iter().any(|s| s.pitch_role == 7));
    assert!(no_no[1].segments.iter().all(|s| s.pitch_role != 8), "sentence-final 'no.' must keep Statement fall");

    // Triple reduplication ("No, no, no, wait.") tightens both leading gaps and marks lead/close roles.
    let triple = g.to_phrases("No, no, no, wait.");
    assert!(triple.len() >= 4);
    assert!((triple[0].pause - 0.025).abs() < 1e-6 && (triple[1].pause - 0.025).abs() < 1e-6);
    assert!(triple[0].segments.iter().any(|s| s.pitch_role == 7));
    assert!(triple[1].segments.iter().any(|s| s.pitch_role == 7));
    assert!(triple[2].segments.iter().any(|s| s.pitch_role == 8));

    // Guards: single interjection, non-interjection repeat, explicit focus, and citation word() stay untouched.
    for text in ["Well, I think so.", "Red, red roses.", "*Well*, well, come in."] {
        assert!(
            g.to_phrases(text).iter().all(|p| p.segments.iter().all(|s| s.pitch_role != 7 && s.pitch_role != 8)),
            "should not redup-shape: {text}",
        );
    }
    assert!(g.word("well", false).iter().all(|s| s.pitch_role == 0 && s.length.is_none()));

    // Rendered pitch plan: first "Well" peaks higher and falls; second starts lower and rises smoothly.
    let inputs: Vec<PhraseInput> = phrases[..3]
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(&inputs, &PlanOptions { t0: 0.08, f0: Some(100.0), rate: Some(0.86), english_speech: true, ..Default::default() });
    let wells: Vec<_> = plan.segments.iter().filter(|s| base_of(&s.ipa) == "ɛ").take(2).collect();
    assert_eq!(wells.len(), 2);
    assert!(wells[1].t1 - wells[1].t0 > wells[0].t1 - wells[0].t0 + 0.030, "second 'well' should be fuller");
    let f0_gests = |t0: f64, t1: f64| -> Vec<(f64, f64)> {
        plan.gestures
            .iter()
            .filter(|g| g.label_str() == "pitch" && g.t0 >= t0 - 1e-3 && g.t0 < t1 + 1e-3)
            .filter_map(|g| g.targets.get(ControlKey::F0).map(|hz| (hz, g.ramp_in)))
            .collect()
    };
    let g0 = f0_gests(wells[0].t0, wells[0].t1);
    let g1 = f0_gests(wells[1].t0, wells[1].t1);
    assert!(g0.len() == 2 && g1.len() == 2, "each redup word uses 2 smooth gestures: g0={g0:?} g1={g1:?}");
    assert!(g0[0].0 > g0[1].0 + 20.0, "first 'well' should arch high then fall: {g0:?}");
    assert!(g1[1].0 > g1[0].0 + 14.0, "second 'well' should scoop low then rise: {g1:?}");
    assert!(g0[0].0 > g1[0].0 + 25.0, "first peak should sit well above second onset: {g0:?} vs {g1:?}");
    assert!(g0.iter().chain(&g1).all(|(_, r)| *r >= 0.045), "smooth ramps (>= 45 ms), got {g0:?} {g1:?}");
}

#[test]
fn connected_english_reading_adds_vowel_inherent_spectral_change() {
    use chimera::anatomy::human::ArticKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_for = |text: &str, opts: PlanOptions| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(&inputs, &opts)
    };
    let read_opts = PlanOptions { t0: 0.08, f0: Some(100.0), rate: Some(0.86), english_speech: true, ..Default::default() };

    // Connected English reading emits `visc-on` on long tense /i u/ and `visc-off` on long lax/open monophthongs.
    let plan = plan_for("The green sheet sat on the smooth planks.", read_opts.clone());
    let on_n = plan.gestures.iter().filter(|g| g.label_str() == "visc-on").count();
    let off_n = plan.gestures.iter().filter(|g| g.label_str() == "visc-off").count();
    assert!(on_n >= 2, "expected visc-on for long tense /i u/, got {on_n}");
    assert!(off_n >= 2, "expected visc-off for long lax/open /æ ɑ/, got {off_n}");
    for g in plan.gestures.iter().filter(|g| matches!(g.label_str(), "visc-on" | "visc-off")) {
        assert!(g.targets.has(ArticKey::TbX) && g.targets.has(ArticKey::TbY) && g.targets.has(ArticKey::Jaw));
        assert!(!g.targets.has(ArticKey::LipProt) && !g.targets.has(ArticKey::TtY));
    }

    // The offglide must still be moving in the second half of the
    // vowel, including when a slow rate lengthens the nucleus.
    for rate in [0.72, 1.15] {
        let plan = plan_for("The green sheet sat on the smooth planks.", PlanOptions { rate: Some(rate), ..read_opts.clone() });
        let mut count = 0;
        for glide in plan.gestures.iter().filter(|g| g.label_str() == "visc-off") {
            let seg = plan.segments.iter().find(|s| (s.t1 - glide.t1).abs() < 1e-8).unwrap();
            let weight = |fraction| chimera::control::score::activation(glide, seg.t0 + (seg.t1 - seg.t0) * fraction);
            assert_eq!(weight(0.20), 0.0);
            assert!(weight(0.60) < weight(0.80), "frozen offglide at rate {rate}");
            count += 1;
        }
        assert!(count > 0);
    }

    // Typed IPA, singing, and single-word citation forms stay untouched (zero visc-* gestures).
    let ipa_plan = plan_for("The green sheet sat on the smooth planks.", PlanOptions { ipa_input: true, ..read_opts.clone() });
    assert!(!ipa_plan.gestures.iter().any(|g| g.label_str().starts_with("visc-")), "typed IPA must not emit VISC");
    let sung_plan = plan_for("The green sheet sat on the smooth planks.", PlanOptions { sung: Some(true), ..read_opts.clone() });
    assert!(!sung_plan.gestures.iter().any(|g| g.label_str().starts_with("visc-")), "singing must not emit VISC");
    let cite_plan = plan_for("planks", read_opts);
    assert!(!cite_plan.gestures.iter().any(|g| g.label_str().starts_with("visc-")), "single-word citation must not emit VISC");
}

#[test]
fn connected_english_reading_contextual_that_this_and_had() {
    let g = g2p();

    // Citation word() entries remain unaffected.
    assert!(g.word("that", true).iter().any(|s| base_of(&s.ipa) == "ə" && s.stress == Some(0)));
    assert!(g.word("this", true).iter().all(|s| s.stress != Some(1) && s.length.is_none()));
    assert!(g.word("had", true).iter().any(|s| base_of(&s.ipa) == "ə" && s.stress == Some(0)));

    let word_segs = |text: &str, target: &str| {
        for p in g.to_phrases(text) {
            let mut wi = 0usize;
            let mut cur = Vec::new();
            for s in p.segments {
                let end = s.word_end == Some(true);
                cur.push(s);
                if end {
                    if p.words.get(wi).map(String::as_str) == Some(target) {
                        return cur;
                    }
                    cur.clear();
                    wi += 1;
                }
            }
        }
        panic!("word {target:?} not found in {text:?}");
    };

    // Demonstrative "that" (determiner, preposition object, phrase-final) keeps full /æ/ + light stress.
    for text in [
        "During that time, we worked.",
        "That same year, it opened.",
        "They were familiar with that wind.",
        "I had a poke at that and failed.",
        "I am sure I am right about that.",
    ] {
        let segs = word_segs(text, "that");
        let v = segs.iter().find(|s| base_of(&s.ipa) == "æ").unwrap_or_else(|| panic!("expected /æ/ for 'that' in {text:?}: {segs:?}"));
        assert_eq!((v.stress, v.pitch_role), (Some(1), 3), "{text}");
    }

    // Complementizer and relative pronoun "that" stay weak /ðət/.
    for text in [
        "It left a greenish streak that glowed for some seconds.",
        "History teaches us that humans do not learn from history.",
        "It seemed the ordained order of things that dogs should work.",
    ] {
        let segs = word_segs(text, "that");
        let v = segs.iter().find(|s| base_of(&s.ipa) == "ə").unwrap_or_else(|| panic!("expected /ə/ for complementizer 'that' in {text:?}: {segs:?}"));
        assert_eq!(v.stress, Some(0), "{text}");
    }

    // Demonstrative "this" keeps light stress and protects coda /s/ before initial /s/.
    let this_sol = word_segs("While this solution was workable, it passed.", "this");
    let ih = this_sol.iter().find(|s| base_of(&s.ipa) == "ɪ").unwrap();
    let coda_s = this_sol.last().unwrap();
    assert_eq!((ih.stress, ih.pitch_role), (Some(1), 3));
    assert_eq!(coda_s.length, Some(0.68));
    let this_app = word_segs("This app is not ready.", "this");
    assert_eq!(this_app.last().unwrap().length, None);

    // Lexical main-verb "had" keeps full /æ/ + light stress; past-perfect auxiliary stays weak /həd/.
    for text in ["I had a memo from Art today.", "The children had school that day.", "We had to leave early."] {
        let segs = word_segs(text, "had");
        let v = segs.iter().find(|s| base_of(&s.ipa) == "æ").unwrap_or_else(|| panic!("expected /æ/ for lexical 'had' in {text:?}: {segs:?}"));
        assert_eq!((v.stress, v.pitch_role), (Some(1), 3), "{text}");
    }
    for text in ["They had left before our arrival.", "He had been working all day.", "The industry had become huge."] {
        let segs = word_segs(text, "had");
        let v = segs.iter().find(|s| base_of(&s.ipa) == "ə").unwrap_or_else(|| panic!("expected /ə/ for auxiliary 'had' in {text:?}: {segs:?}"));
        assert_eq!(v.stress, Some(0), "{text}");
    }
}

#[test]
fn english_morphological_oov_suffixes_and_ideal_hiatus() {
    use chimera::phonetics::english::{base_of, letter_to_sound};
    let g = g2p();

    assert_eq!(base_ipa(&g.word("slithered", false)), "slɪðɚd");
    assert_eq!(base_ipa(&g.word("tutting", false)), "tʌtɪŋ");
    let farces = base_ipa(&g.word("farces", false));
    assert!(farces.starts_with("fɑɹs") && farces.ends_with('z') && farces.len() > "fɑɹsz".len(), "farces: {farces}");
    assert_eq!(base_ipa(&g.word("decryption", false)), "dɪkɹɪpʃən");

    let subgenre = g.word("subgenre", false);
    assert_eq!(base_ipa(&subgenre[..3]), "sʌb");
    assert_eq!(subgenre[1].stress, Some(2));
    assert!(base_ipa(&subgenre).contains("ʒɑnɹə"), "subgenre: {}", base_ipa(&subgenre));

    let gabonese = g.word("gabonese", false);
    assert_eq!(base_ipa(&gabonese), "gʌbəniz");
    let g_stresses: Vec<_> = gabonese.iter().filter_map(|s| s.stress).filter(|&st| matches!(st, 0 | 1 | 2)).collect();
    let v_stresses: Vec<_> = gabonese
        .iter()
        .filter(|s| matches!(base_of(&s.ipa), "ʌ" | "ə" | "i"))
        .filter_map(|s| s.stress)
        .collect();
    assert_eq!(v_stresses, vec![2, 0, 1], "gabonese stresses: {g_stresses:?}");
    let g_lts = letter_to_sound("gabonese");
    assert!(base_ipa(&g_lts).ends_with("iz") && g_lts.iter().rev().find(|s| base_of(&s.ipa) == "i").and_then(|s| s.stress) == Some(1));

    let sotho = letter_to_sound("sotho");
    assert!(base_ipa(&sotho).ends_with("oʊ"), "sotho: {}", base_ipa(&sotho));

    // Unstressed word-initial diphthong after a vowel ("hardly ideal") gets a soft glottal separation,
    // shorter than stressed hiatus ("river eats"), while citation "ideal" has no glottal stop.
    assert!(!g.word("ideal", false).iter().any(|s| s.ipa == "ʔ"));
    let soft_phrase = g.to_phrases("Hardly ideal.");
    let soft_glot = soft_phrase[0].segments.iter().find(|s| s.ipa == "ʔ").expect("soft glottal before ideal");
    let full_phrase = g.to_phrases("The river eats.");
    let full_glot = full_phrase[0].segments.iter().find(|s| s.ipa == "ʔ").expect("glottal before eats");
    assert!(soft_glot.dur.unwrap() < full_glot.dur.unwrap() - 0.010, "soft {:?} vs full {:?}", soft_glot.dur, full_glot.dur);
}

#[test]
fn english_flap_onset_weak_for_coarticulation_and_tap_guard() {
    use chimera::phonetics::english::base_of;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let g = g2p();
    let word_segs = |text: &str, target: &str| {
        g.to_phrases(text)
            .into_iter()
            .flat_map(|p| {
                let mut words = p.words.into_iter();
                p.segments
                    .split_inclusive(|s| s.word_end == Some(true))
                    .map(|slice| (words.next().unwrap_or_default(), slice.to_vec()))
                    .collect::<Vec<_>>()
            })
            .find(|(w, _)| w == target)
            .map(|(_, s)| s)
            .unwrap()
    };

    // Weak pre-consonantal "for" reduces to 2 segments [f, ɚ] with length 0.68; prevocalic & citation keep [f, ɔ, ɹ].
    let for_weak = word_segs("Rated M for Mature.", "for");
    assert_eq!(base_ipa(&for_weak), "fɚ");
    assert_eq!(for_weak.len(), 2);
    assert_eq!(for_weak[1].length, Some(0.68));
    let for_prevoc = word_segs("Wait for apples.", "for");
    assert_eq!(base_ipa(&for_prevoc), "fəɹ");
    assert_eq!(for_prevoc.len(), 3);
    assert!(for_prevoc.iter().all(|s| s.length.is_none()));
    assert_eq!(base_ipa(&g.word("for", false)), "fɔɹ");

    // Sentence-final "can" stays unreduced with terminal punctuation.
    let final_can = word_segs("Catch as catch can.", "can");
    assert_eq!(base_of(&final_can[1].ipa), "æ");
    assert_eq!(final_can[1].stress, Some(1));
    let modal_can = word_segs("I can go.", "can");
    assert_eq!(modal_can[1].stress, Some(0));

    let plan_for = |text: &str| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(&inputs, &PlanOptions { t0: 0.08, f0: Some(100.0), rate: Some(0.86), english_speech: true, ..Default::default() })
    };

    // Front velar coarticulation before front vowels ("catch"), absent before back vowels ("go").
    assert!(plan_for("Catch as catch can.").gestures.iter().any(|ges| ges.label_str() == "velar-front"));
    assert!(!plan_for("Go slow.").gestures.iter().any(|ges| ges.label_str() == "velar-front"));

    // Cross-word labiodental release on following bilabial ("live by").
    assert!(plan_for("Live by it.").gestures.iter().any(|ges| ges.label_str() == "bilab-clear-lab"));

    // `tap-jaw` fires after open back/low vowel ("body") while non-open ("steady") keeps the calibrated tap alone.
    assert!(plan_for("The body.").gestures.iter().any(|ges| ges.label_str() == "tap-jaw"));
    assert!(!plan_for("Steady.").gestures.iter().any(|ges| ges.label_str() == "tap-jaw"));
}

#[test]
fn english_prefix_coda_devoice_velum_coalesce_and_intervocalic_rules() {
    use chimera::phonetics::english::base_of;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let g = g2p();
    let word_segs = |text: &str, target: &str| {
        g.to_phrases(text)
            .into_iter()
            .flat_map(|p| {
                let mut words = p.words.into_iter();
                p.segments
                    .split_inclusive(|s| s.word_end == Some(true))
                    .map(|slice| (words.next().unwrap_or_default(), slice.to_vec()))
                    .collect::<Vec<_>>()
            })
            .find(|(w, _)| w == target)
            .map(|(_, s)| s)
            .unwrap()
    };
    let plan_for = |text: &str| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(&inputs, &PlanOptions { t0: 0.08, f0: Some(100.0), rate: Some(0.86), english_speech: true, ..Default::default() })
    };

    // Productive negative `un-` keeps /ʌ/, while non-productive lexical `un-` stays reduced /ə/.
    assert_eq!(base_of(&word_segs("The boy is untrustworthy.", "untrustworthy")[0].ipa), "ʌ");
    for (sent, word) in [
        ("Wait until tomorrow.", "until"),
        ("Go unless busy.", "unless"),
    ] {
        assert_eq!(base_of(&word_segs(sent, word)[0].ipa), "ə", "{word}");
    }

    // Reduced `en-` prefix uses /ɪ/ in connected speech while citation word() keeps CMUdict /ɛ/.
    assert_eq!(base_of(&word_segs("Why Born Enslaved.", "enslaved")[0].ipa), "ɪ");
    assert_eq!(base_of(&g.word("enslaved", false)[0].ipa), "ɛ");
    let enslaved_plan = plan_for("Why Born Enslaved.");
    let enslaved_ih = enslaved_plan.segments.iter().find(|s| base_of(&s.ipa) == "ɪ").expect("enslaved /ɪ/");
    assert!(enslaved_ih.t1 - enslaved_ih.t0 >= 0.068, "word-initial ɪ+N floor: {:.3}s", enslaved_ih.t1 - enslaved_ih.t0);

    // CMUdict `re-` inconsistency aligns `revives` to stem `revive` (/ɪ/) in connected reading.
    assert_eq!(base_of(&word_segs("Cold tea revives.", "revives")[1].ipa), "ɪ");
    assert_eq!(base_of(&g.word("revives", false)[1].ipa), "i");

    // Cross-word /t/ after /ɔ/ stays an unflapped alveolar stop (and compresses slightly), unlike "Got it."
    let thought = word_segs("I thought about it.", "thought");
    assert_eq!(base_of(&thought.last().unwrap().ipa), "t");
    let got = word_segs("Got it.", "got");
    assert_eq!(base_of(&got.last().unwrap().ipa), "ɾ");
    let thought_plan = plan_for("I thought about it.");
    let thought_t = thought_plan.segments.iter().find(|s| base_of(&s.ipa) == "t").unwrap();
    let cite_plan = plan_for("Thought.");
    let cite_t = cite_plan.segments.iter().find(|s| base_of(&s.ipa) == "t").unwrap();
    assert!(thought_t.t1 - thought_t.t0 < (cite_t.t1 - cite_t.t0) * 0.80, "post-/ɔ/ t should compress: {:.3} vs {:.3}", thought_t.t1 - thought_t.t0, cite_t.t1 - cite_t.t0);

    // Same-word `n z` seals velum early before the fricative; cross-word `n # ð` ("on the") does not.
    let conv_plan = plan_for("Conventions.");
    let conv_n = conv_plan.segments.iter().find(|s| base_of(&s.ipa) == "n").unwrap();
    let conv_velum = conv_plan
        .gestures
        .iter()
        .find(|ges| ges.label_str() == "velum" && (ges.t0 - (conv_n.t0 - 0.02)).abs() < 1e-3)
        .expect("velum on conventions n");
    assert!(conv_n.t1 - conv_velum.t1 >= 0.035, "same-word n+fricative velum should seal early: n.t1={} velum.t1={}", conv_n.t1, conv_velum.t1);
    let on_the_plan = plan_for("On the floor.");
    let on_n = on_the_plan.segments.iter().find(|s| base_of(&s.ipa) == "n").unwrap();
    let on_velum = on_the_plan
        .gestures
        .iter()
        .find(|ges| ges.label_str() == "velum" && (ges.t0 - (on_n.t0 - 0.02)).abs() < 1e-3)
        .expect("velum on 'on' n");
    assert!(on_n.t1 - on_velum.t1 < 0.025, "cross-word n#ð velum should not pre-seal at -38ms: on_n.t1={} velum.t1={}", on_n.t1, on_velum.t1);

    // Progressive coda /z/ devoicing fires before voiceless stop ("considers taking"), not before fricative/vowel.
    assert!(plan_for("Considers taking.").gestures.iter().any(|ges| ges.label_str() == "z-devoice"));
    assert!(!plan_for("Gabonese stamps.").gestures.iter().any(|ges| ges.label_str() == "z-devoice"));
    assert!(!plan_for("Hours of work.").gestures.iter().any(|ges| ges.label_str() == "z-devoice"));

    // Close-vowel intervocalic /ð/ ("slithered") stays longer than open/mid-vowel /ð/ ("whether").
    let slither_plan = plan_for("The snake slithered.");
    let slither_dh = slither_plan.segments.iter().rfind(|s| base_of(&s.ipa) == "ð").unwrap();
    let whether_plan = plan_for("Whether it rains.");
    let whether_dh = whether_plan.segments.iter().find(|s| base_of(&s.ipa) == "ð").unwrap();
    assert!(slither_dh.t1 - slither_dh.t0 > whether_dh.t1 - whether_dh.t0 + 0.015, "slither ð={:.3} vs whether ð={:.3}", slither_dh.t1 - slither_dh.t0, whether_dh.t1 - whether_dh.t0);

    // Word-final s#V shortens after stops and lax monophthongs, keeping diphthong ("vice and") and n+stop ("elements of") guards intact.
    let s_dur = |sent: &str, from_end: bool| {
        let plan = plan_for(sent);
        let seg = if from_end {
            plan.segments.iter().rfind(|s| base_of(&s.ipa) == "s").unwrap()
        } else {
            plan.segments.iter().find(|s| base_of(&s.ipa) == "s").unwrap()
        };
        seg.t1 - seg.t0
    };
    let this_s = s_dur("This app fails.", false);
    let assoc_s = s_dur("Associates and friends.", true);
    let vice_s = s_dur("Vice and virtue.", false);
    let elem_s = s_dur("Elements of style.", false);
    assert!(this_s < vice_s - 0.015 && assoc_s < elem_s - 0.015, "this_s={this_s:.3} assoc_s={assoc_s:.3} vice_s={vice_s:.3} elem_s={elem_s:.3}");

    // Post-nasal /d#t/ ("returned to") resists cross-word stop coalescence unlike post-vocalic "said to".
    let d_dur = |sent: &str| {
        let plan = plan_for(sent);
        let seg = plan.segments.iter().find(|s| base_of(&s.ipa) == "d").unwrap();
        seg.t1 - seg.t0
    };
    let ret_d = d_dur("Returned to work.");
    let said_d = d_dur("Said to work.");
    assert!(ret_d > said_d + 0.015, "returned d={ret_d:.3} vs said d={said_d:.3}");

    // Word-initial primary-stressed /h/ after word-final schwa ("the heather") holds >= ~105ms base, longer than "to his".
    let h_dur = |sent: &str| {
        let plan = plan_for(sent);
        let seg = plan.segments.iter().find(|s| base_of(&s.ipa) == "h").unwrap();
        seg.t1 - seg.t0
    };
    let heather_h = h_dur("The heather grew.");
    let his_h = h_dur("To his house.");
    assert!(heather_h > his_h + 0.025, "heather h={heather_h:.3} vs to his h={his_h:.3}");
}

#[test]
fn connected_english_reading_adds_velar_nasal_coarticulation() {
    use chimera::anatomy::human::ArticKey;
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
    let g = g2p();
    let plan_for = |text: &str, opts: PlanOptions| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(&inputs, &opts)
    };
    let read_opts = PlanOptions { t0: 0.08, f0: Some(100.0), rate: Some(0.86), english_speech: true, ..Default::default() };

    // Connected English reading emits `velum-ant` before /m n ŋ/ and `velum-car` after /m n ŋ/
    // without touching the nasal consonants' own 0.45 velum gesture or rhotic /ɝ ɚ/.
    let plan = plan_for("The man sang a calm tune near the burn.", read_opts.clone());
    let ant_n = plan.gestures.iter().filter(|g| g.label_str() == "velum-ant").count();
    let car_n = plan.gestures.iter().filter(|g| g.label_str() == "velum-car").count();
    assert!(ant_n >= 4, "expected anticipatory velum-ant gestures before nasals, got {ant_n}");
    assert!(car_n >= 2, "expected carryover velum-car gestures after nasals, got {car_n}");
    for g in plan.gestures.iter().filter(|g| matches!(g.label_str(), "velum-ant" | "velum-car")) {
        let v = g.targets.get(ControlKey::Artic(ArticKey::Velum)).expect("velum target");
        assert!(v > 0.05 && v < 0.20, "unexpected velum coartic target {v}");
    }
    // Native nasal consonants keep their 0.45 velum aperture intact.
    assert!(plan.gestures.iter().any(|g| g.label_str() == "velum" && g.targets.get(ControlKey::Artic(ArticKey::Velum)) == Some(0.45)));

    // Rhotic /ɝ/ before /n/ ("burn") must not emit anticipatory nasal coarticulation.
    let burn_plan = plan_for("The tall bird will burn.", read_opts.clone());
    assert!(!burn_plan.gestures.iter().any(|g| g.label_str() == "velum-ant"), "rhotic /ɝ/ before /n/ must skip velum-ant");

    // Typed IPA, singing, live notes, and single-word citation stay untouched.
    let ipa_plan = plan_for("The man sang a calm tune.", PlanOptions { ipa_input: true, ..read_opts.clone() });
    assert!(!ipa_plan.gestures.iter().any(|g| matches!(g.label_str(), "velum-ant" | "velum-car")), "typed IPA must not emit velum coartic");
    let sung_plan = plan_for("The man sang a calm tune.", PlanOptions { sung: Some(true), ..read_opts.clone() });
    assert!(!sung_plan.gestures.iter().any(|g| matches!(g.label_str(), "velum-ant" | "velum-car")), "singing must not emit velum coartic");
    let live_plan = plan_for("The man sang a calm tune.", PlanOptions { open_end: Some(true), ..read_opts.clone() });
    assert!(!live_plan.gestures.iter().any(|g| matches!(g.label_str(), "velum-ant" | "velum-car")), "live notes must not emit velum coartic");
    let cite_plan = plan_for("man", read_opts);
    assert!(!cite_plan.gestures.iter().any(|g| matches!(g.label_str(), "velum-ant" | "velum-car")), "single-word citation must not emit velum coartic");
}

#[test]
fn goat_and_goose_delay_lips_after_z_and_nasal_sibilants() {
    use chimera::anatomy::human::ArticKey::{Epilarynx, LipAp, LipProt, LipWidth, TbX};
    use chimera::anatomy::human::{ArticPatch, BodyMix};
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases, plan_utterance};
    use chimera::voice::human_voice::{HumanVoice, SourcePatch};

    const FS: f64 = 48000.0;
    let g = g2p();
    let plan_all = |text: &str, opts: &PlanOptions| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(&inputs, opts)
    };

    for body in ["male", "female"] {
        let opts = PlanOptions { body: body.into(), t0: 0.08, english_speech: true, rate: Some(0.86), ..Default::default() };

        // "runs over" and "goes over" emit "GOAT lips after z" and move lip targets off o̠.
        for text in ["The bright, clear river runs over there!", "It goes over."] {
            let p = plan_all(text, &opts);
            let lips = p.gestures.iter().find(|g| g.label_str() == "GOAT lips after z").unwrap_or_else(|| panic!("{body}: {text} missing GOAT lips after z"));
            let vowel = p.gestures.iter().find(|g| g.label_str() == "o\u{0320}" && (g.t1 - lips.t1).abs() < 1e-6).expect("matching o̠ gesture");
            assert!(vowel.targets.has(TbX) && !lips.targets.has(TbX));
            for key in [LipAp, LipProt, LipWidth] {
                assert!(lips.targets.has(key) && !vowel.targets.has(key));
            }
            assert!(lips.t0 - vowel.t0 > 0.014 && lips.t0 - vowel.t0 <= 0.025001, "{body}: {text} dt={:.4}", lips.t0 - vowel.t0);
        }

        // Post-nasal /s/ and post-vowel /z/ variants.
        assert!(plan_all("Once over.", &opts).gestures.iter().any(|g| g.label_str() == "GOAT lips after s"));
        assert!(plan_all("A man soon left.", &opts).gestures.iter().any(|g| g.label_str() == "GOOSE lips after s"));
        assert!(plan_all("They zoom.", &opts).gestures.iter().any(|g| g.label_str() == "GOOSE lips after z"));

        // Acoustic check on "The bright, clear river runs over there!": /z/ core spectral peak > 4500 Hz.
        let p = plan_all("The bright, clear river runs over there!", &opts);
        let z_seg = p.segments.iter().find(|s| s.ipa == "z").expect("/z/ in runs");
        let f0 = if body == "female" { 168.0 } else { 84.5 };
        let mix: BodyMix = body.into();
        let mut voice = HumanVoice::new(FS, mix.body(), 2);
        voice.set_spoken_english(true);
        voice.set_source(&SourcePatch { f0: Some(f0), breathiness: Some(0.08), ..Default::default() });
        let mut rest = ArticPatch::default();
        rest.set(Epilarynx, 0.8);
        voice.set_articulation(&rest, None);
        voice.artic.snap(&rest);
        let x = voice.artic.x;
        voice.airway.apply(&x, 0.0);
        voice.airway.net.snap_to_targets();
        voice.schedule(&p.gestures);
        let n_samp = (FS * (p.end + 0.15)).round() as usize;
        let mut pcm = vec![0.0f32; n_samp];
        for chunk in pcm.chunks_mut(128) {
            voice.render(chunk);
        }
        let i0 = ((z_seg.t0 + 0.030) * FS) as usize;
        let i1 = ((z_seg.t1 - 0.010) * FS) as usize;
        let seg = &pcm[i0.min(pcm.len())..i1.min(pcm.len())];
        let n = seg.len().max(64);
        let win: Vec<f64> = seg
            .iter()
            .enumerate()
            .map(|(k, &s)| s as f64 * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / n as f64).cos()))
            .collect();
        let mut best_f = 0.0;
        let mut best_p = -1.0;
        for k in 1..n / 2 {
            let freq = k as f64 * FS / n as f64;
            if freq < 1500.0 {
                continue;
            }
            if freq > 10000.0 {
                break;
            }
            let mut rr = 0.0;
            let mut ii = 0.0;
            for (idx, &a) in win.iter().enumerate() {
                let ang = -2.0 * std::f64::consts::PI * (k * idx) as f64 / n as f64;
                rr += a * ang.cos();
                ii += a * ang.sin();
            }
            let power = rr * rr + ii * ii;
            if power > best_p {
                best_p = power;
                best_f = freq;
            }
        }
        assert!(best_f > 3600.0, "{body}: runs over /z/ spectral peak collapsed to {best_f:.0} Hz");

        // Negative controls: double-s cluster, singing, raw IPA, live open-end, non-English.
        let render_p0 = |text: &str, o: &PlanOptions| plan_utterance(&g.to_phrases(text)[0].segments, o);
        let is_sibilant_lip_g = |l: &str| {
            matches!(l, "GOAT lips after s" | "GOOSE lips after s" | "GOAT lips after z" | "GOOSE lips after z")
        };
        assert!(render_p0("The bus sold out.", &opts).gestures.iter().all(|g| !is_sibilant_lip_g(g.label_str())));
        for alt in [
            PlanOptions { sung: Some(true), ..opts.clone() },
            PlanOptions { ipa_input: true, ..opts.clone() },
            PlanOptions { open_end: Some(true), ..opts.clone() },
            PlanOptions { english_speech: false, ..opts.clone() },
        ] {
            assert!(plan_all("It goes over.", &alt).gestures.iter().all(|g| !is_sibilant_lip_g(g.label_str())));
        }
    }
}

#[test]
fn cross_word_rhotic_boundary_separates_onset_r() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases, plan_utterance};

    let g = g2p();
    let opts = PlanOptions { body: "male".into(), t0: 0.08, english_speech: true, rate: Some(0.86), ..Default::default() };
    let plan_all = |text: &str, o: &PlanOptions| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(&inputs, o)
    };

    // "The bright, clear river runs over there!" has two post-rhotic word-initial /ɹ/s (river, runs).
    let p = plan_all("The bright, clear river runs over there!", &opts);
    let reartic: Vec<_> = p.gestures.iter().filter(|g| g.label_str() == "r-onset-reartic").collect();
    let dips: Vec<_> = p.gestures.iter().filter(|g| g.label_str() == "r-onset-dip").collect();
    assert_eq!(reartic.len(), 2, "expected 2 r-onset-reartic gestures, got {}", reartic.len());
    assert_eq!(dips.len(), 2, "expected 2 r-onset-dip gestures, got {}", dips.len());

    // Check clear # river (segments 10 and 11 are coda ɹ and onset ɹ):
    // coda ɹ releases early (< t1 - 0.008) and onset ɹ does NOT start 18 ms before t0.
    let r_pair_idx = p.segments.windows(2).position(|w| w[0].ipa == "ɹ" && w[1].ipa == "ɹ").expect("ɹ#ɹ in clear river");
    let coda_r = &p.segments[r_pair_idx];
    let onset_r = &p.segments[r_pair_idx + 1];
    let coda_g = p
        .gestures
        .iter()
        .find(|g| g.label_str() == "ɹ" && g.strength >= 39.0 && (g.t0 - (coda_r.t0 - 0.026)).abs() < 0.020)
        .expect("coda ɹ dominant gesture");
    assert!(coda_g.t1 < coda_r.t1 - 0.008, "coda ɹ should release early before onset ɹ: g.t1={:.3}, seg.t1={:.3}", coda_g.t1, coda_r.t1);
    let onset_g = p
        .gestures
        .iter()
        .find(|g| g.label_str() == "ɹ" && g.strength >= 39.0 && (g.t0 - (onset_r.t0 - 0.008)).abs() < 0.005)
        .expect("onset ɹ dominant gesture without -18ms overlap");
    assert!(onset_g.t0 >= onset_r.t0 - 0.010, "onset ɹ started too early across boundary: g.t0={:.3}, seg.t0={:.3}", onset_g.t0, onset_r.t0);

    // "Her round table sings the dark rope." also triggers at "Her round".
    let her = plan_all("Her round table sings the dark rope.", &opts);
    assert_eq!(her.gestures.iter().filter(|g| g.label_str() == "r-onset-reartic").count(), 1);
    assert_eq!(her.gestures.iter().filter(|g| g.label_str() == "r-onset-dip").count(), 1);

    // Negative controls: singing, raw IPA, live open-end, non-English, single-word citation, and lateral#r ("small river").
    for alt in [
        PlanOptions { sung: Some(true), ..opts.clone() },
        PlanOptions { ipa_input: true, ..opts.clone() },
        PlanOptions { open_end: Some(true), ..opts.clone() },
        PlanOptions { english_speech: false, ..opts.clone() },
    ] {
        let p_alt = plan_all("Her round table.", &alt);
        assert!(p_alt.gestures.iter().all(|g| !matches!(g.label_str(), "r-onset-reartic" | "r-onset-dip")));
    }
    let cite = plan_utterance(&g.word("river", false), &opts);
    assert!(cite.gestures.iter().all(|g| !matches!(g.label_str(), "r-onset-reartic" | "r-onset-dip")));
    let small_river = plan_all("The small river eats the black chain.", &opts);
    assert!(small_river.gestures.iter().all(|g| !matches!(g.label_str(), "r-onset-reartic" | "r-onset-dip")));
}

#[test]
fn short_vowel_before_v_scales_labiodental_anticipation() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let g = g2p();
    let opts = PlanOptions { body: "male".into(), t0: 0.08, english_speech: true, rate: Some(0.86), ..Default::default() };
    let plan_all = |text: &str| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(&inputs, &opts)
    };

    let river = plan_all("The bright, clear river runs over there!");
    let v_idx = river.segments.windows(2).position(|w| w[0].ipa.starts_with('ɪ') && w[1].ipa == "v").expect("ɪ+v in river");
    let v_riv = &river.segments[v_idx + 1];
    let slit_riv = river
        .gestures
        .iter()
        .find(|g| g.label_str() == "v-slit" && (g.t1 - v_riv.t1).abs() < 0.005)
        .expect("v-slit in river");
    let lead_riv = v_riv.t0 - slit_riv.t0;

    let every = plan_all("I see every bird.");
    let ev_idx = every.segments.windows(2).position(|w| w[0].ipa.starts_with('ɛ') && w[1].ipa == "v").expect("ɛ+v in every");
    let v_ev = &every.segments[ev_idx + 1];
    let slit_ev = every
        .gestures
        .iter()
        .find(|g| g.label_str() == "v-slit" && (g.t1 - v_ev.t1).abs() < 0.005)
        .expect("v-slit in every");
    let lead_ev = v_ev.t0 - slit_ev.t0;

    assert!(lead_riv < lead_ev - 0.005, "expected shorter v-slit lead after short ɪ ({lead_riv:.4}) than ɛ ({lead_ev:.4})");
    assert!(lead_riv >= 0.012, "expected non-zero lead on river /v/, got {lead_riv:.4}");
}

#[test]
fn bare_possessive_alternative_and_exclamation_f0_bridge() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let g = g2p();
    let alt_phrases = g.to_phrases("Is that yours or mine?");
    assert!(alt_phrases.len() >= 2);
    assert_eq!(alt_phrases[alt_phrases.len() - 2].intonation, Intonation::Continuation, "expected Continuation before 'or'");
    assert_eq!(alt_phrases.last().unwrap().intonation, Intonation::Alternative, "expected Alternative on final bare pronoun choice");

    let ex_phrases = g.to_phrases("Well, well, look who finally arrived at the party!");
    let opts = PlanOptions { body: "male".into(), t0: 0.05, english_speech: true, rate: Some(0.91), ..Default::default() };
    let inputs: Vec<PhraseInput> = ex_phrases
        .into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(&inputs, &opts);
    assert!(plan.gestures.iter().filter(|g| g.targets.get(ControlKey::F0).is_some()).count() >= 6, "expected multi-step bridged F0 gestures in exclamation");
}

#[test]
fn female_flat_juncture_trims_mid_clause_silence_holes() {
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};

    let g = g2p();
    let plan_for = |text: &str, body: &str| {
        let opts = PlanOptions { body: body.into(), t0: 0.08, english_speech: true, rate: Some(1.0), ..Default::default() };
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(&inputs, &opts)
    };
    let max_gap = |text: &str, body: &str| {
        plan_for(text, body)
            .segments
            .windows(2)
            .map(|w| w[1].t0 - w[0].t1)
            .fold(0.0_f64, f64::max)
    };

    // Female spoken English trims mid-clause Flat holes ("view | stunned", "poodles | have") <= 22 ms.
    let f_view = max_gap("The beauty of the view stunned the young boy.", "female");
    let f_poodles = max_gap("Pure bred poodles have curls.", "female");
    assert!(f_view <= 0.022, "expected female 'view | stunned' gap <= 22 ms, got {:.1} ms", f_view * 1000.0);
    assert!(f_poodles <= 0.022, "expected female 'poodles | have' gap <= 22 ms, got {:.1} ms", f_poodles * 1000.0);

    // Male keeps its legacy Flat juncture gaps untouched.
    let m_view = max_gap("The beauty of the view stunned the young boy.", "male");
    let m_poodles = max_gap("Pure bred poodles have curls.", "male");
    assert!(m_view >= 0.050, "male 'view | stunned' must stay legacy, got {:.1} ms", m_view * 1000.0);
    assert!(m_poodles >= 0.035, "male 'poodles | have' must stay legacy, got {:.1} ms", m_poodles * 1000.0);
}

#[test]
fn connected_english_uncurls_post_rhotic_dark_l_grounds_er_and_preserves_female_rounding() {
    use chimera::anatomy::human::{ArticKey, BodyMix};
    use chimera::control::score::ControlKey;
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases, plan_utterance, vowel_artic};

    let g = g2p();
    let opts_f = PlanOptions { body: "female".into(), t0: 0.08, english_speech: true, rate: Some(1.0), ..Default::default() };
    let inputs: Vec<PhraseInput> = g
        .to_phrases("Pure bred poodles have curls.")
        .into_iter()
        .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let plan = plan_phrases(&inputs, &opts_f);

    // 1. Dark /ɫ/ after /ɝ/ ("curls") explicitly sets TtCurl = 0.0 so rhotic curl does not leak.
    let curls_l = plan
        .segments
        .windows(2)
        .find(|w| w[0].ipa.starts_with('ɝ') && w[1].ipa == "ɫ")
        .map(|w| &w[1])
        .expect("curls ɝ+ɫ");
    let has_uncurl = plan.gestures.iter().any(|g| {
        g.label.as_ref().map(|l| l.as_str()) == Some("ɫ")
            && (g.t1 - curls_l.t1).abs() < 0.03
            && g.targets.get(ControlKey::Artic(ArticKey::TtCurl)).is_some_and(|v| v.abs() < 1e-6)
    });
    assert!(has_uncurl, "expected dark /ɫ/ after /ɝ/ in 'curls' to emit TtCurl=0.0");

    // 2. Connected English /ɝ/ lowers Larynx by -0.20 vs calibrated base to ground F3.
    let er_base = vowel_artic("ɝ", BodyMix::from("female")).unwrap().get(ArticKey::Larynx).unwrap();
    let er_gest = plan
        .gestures
        .iter()
        .find(|g| g.label.as_ref().is_some_and(|l| l.as_str().starts_with('ɝ')))
        .expect("curls ɝ gesture");
    let er_lx = er_gest.targets.get(ControlKey::Artic(ArticKey::Larynx)).unwrap();
    assert!(
        (er_lx - (er_base - 0.20)).abs() < 0.05,
        "expected connected /ɝ/ Larynx ~ {:.2}, got {:.2}",
        er_base - 0.20,
        er_lx
    );

    // 3. Connected female reading preserves full LipProt on rounded nuclei (/u/, /ɝ/) rather than 0.82x.
    let u_gest = plan
        .gestures
        .iter()
        .find(|g| g.label.as_ref().is_some_and(|l| l.as_str().starts_with('u')))
        .expect("poodles u gesture");
    let u_base = vowel_artic(u_gest.label_str(), BodyMix::from("female")).unwrap().get(ArticKey::LipProt).unwrap();
    let u_lp = u_gest.targets.get(ControlKey::Artic(ArticKey::LipProt)).unwrap();
    assert!(
        u_lp >= u_base - 1e-6,
        "expected female rounded {} LipProt unrelaxed (>= {:.2}), got {:.2}",
        u_gest.label_str(),
        u_base,
        u_lp
    );
    let er_lp_base = vowel_artic("ɝ", BodyMix::from("female")).unwrap().get(ArticKey::LipProt).unwrap();
    let er_lp = er_gest.targets.get(ControlKey::Artic(ArticKey::LipProt)).unwrap();
    assert!(
        (er_lp - er_lp_base).abs() < 0.02,
        "expected female rhotic /ɝ/ LipProt preserved (~ {:.2}), got {:.2}",
        er_lp_base,
        er_lp
    );

    // 4. Typed IPA stays untouched (legacy /ɝ/ larynx, no post-rhotic /ɫ/ uncurl).
    let ipa_plan = plan_utterance(
        &tokenize_ipa("kˈɝɫz"),
        &PlanOptions { body: "female".into(), t0: 0.08, english_speech: true, ipa_input: true, ..Default::default() },
    );
    let ipa_er = ipa_plan.gestures.iter().find(|g| g.label.as_ref().map(|l| l.as_str()) == Some("ɝ")).unwrap();
    let ipa_lx = ipa_er.targets.get(ControlKey::Artic(ArticKey::Larynx)).unwrap();
    assert!((ipa_lx - er_base).abs() < 0.02, "typed IPA /ɝ/ Larynx must stay untouched");
}
