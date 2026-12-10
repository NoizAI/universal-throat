//! Spoken-English phrase-final breathy taper (experiment 226) and the experiment 233 contour:
//! prominence-tiered stress breath, a yes/no L* H-H%, statement declination 0.24, and a stressed
//! F0 gesture that ends on the vowel when an unstressed vowel follows.
use chimera::anatomy::human::BodyMix;
use chimera::control::score::ControlKey;
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::phonetics::{Intonation, Plan, Segment};

fn taper_count(ipa: &str, o: &PlanOptions) -> usize {
    plan_utterance(&tokenize_ipa(ipa), o).gestures.iter().filter(|g| g.label_str() == "phrase-taper").count()
}

fn english(taper: Option<f64>) -> PlanOptions {
    PlanOptions { body: BodyMix::MALE, english_speech: true, phrase_taper: taper, ..Default::default() }
}

fn f0s(plan: &Plan) -> Vec<f64> {
    plan.gestures.iter().filter_map(|g| g.targets.get(ControlKey::F0)).collect()
}

#[test]
fn phrase_taper_applies_only_to_spoken_english_sonorant_endings() {
    assert_eq!(taper_count("ˈwɛl", &english(None)), 1, "spoken English defaults to 0.025 cm² taper");
    assert_eq!(taper_count("ˈwɛl", &english(Some(0.0))), 0, "explicit 0 disables taper");
    assert_eq!(taper_count("ˈkæt", &english(None)), 0, "an obstruent ending keeps its release");
    assert_eq!(taper_count("ˈwɛl", &PlanOptions { sung: Some(true), ..english(None) }), 0, "singing is untouched");
    assert_eq!(taper_count("ˈwɛl", &PlanOptions { english_speech: false, ..Default::default() }), 0);

    let plan = plan_utterance(&tokenize_ipa("ˈwɛl"), &english(None));
    let g = plan.gestures.iter().find(|g| g.label_str() == "phrase-taper").expect("taper");
    let exhale = plan.gestures.iter().find(|g| g.label_str() == "exhale").expect("exhale");
    assert!((g.targets.get(ControlKey::ABDUCTION).unwrap() - 0.025).abs() < 1e-12);
    assert!((g.t1 - exhale.t0).abs() < 1e-9, "the taper ends where the exhale starts");
    let span = g.t1 - g.t0;
    assert!(span > 0.07 && span < 0.11, "90 ms before the exhale, got {span}");
    assert_eq!(plan.gestures.iter().filter(|g| g.label_str() == "exhale").count(), 1);
}

#[test]
fn an_obstruent_ending_keeps_breath_support_without_extra_abduction() {
    let cat = plan_utterance(&tokenize_ipa("ˈkæt"), &english(None));
    let coda = cat.gestures.iter().find(|g| g.label_str() == "coda-support").expect("final stop");
    assert!(coda.targets.get(ControlKey::ABDUCTION).is_none());
    assert!(coda.targets.get(ControlKey::BREATH).unwrap() > 0.7);
    assert!(cat.gestures.iter().all(|g| g.label_str() != "phrase-taper"));
    let well = plan_utterance(&tokenize_ipa("ˈwɛl"), &english(None));
    assert!(well.gestures.iter().all(|g| g.label_str() != "coda-support"));
    let sung = plan_utterance(&tokenize_ipa("ˈkæt"), &PlanOptions { sung: Some(true), ..english(None) });
    assert!(sung.gestures.iter().all(|g| g.label_str() != "coda-support" && g.label_str() != "vowel-openness"));
    let other = plan_utterance(&tokenize_ipa("ˈkæt"), &PlanOptions { english_speech: false, ..Default::default() });
    assert!(other.gestures.iter().all(|g| g.label_str() != "coda-support" && g.label_str() != "vowel-openness"));
}

#[test]
fn a_yes_no_question_dips_the_nucleus_then_rises() {
    let opts = PlanOptions {
        body: BodyMix::MALE,
        t0: 0.05,
        f0: Some(100.0),
        intonation: Some(Intonation::Question),
        english_speech: true,
        ..Default::default()
    };
    // The question still eases out: experiment 228 did not turn the taper off.
    assert_eq!(taper_count("ˈwɛl", &opts), 1);
    let segs = vec![
        Segment { ipa: "æ".into(), stress: Some(1), dur: Some(0.16), ..Default::default() },
        Segment { ipa: "t".into(), ..Default::default() },
        Segment { ipa: "i".into(), stress: Some(0), dur: Some(0.16), ..Default::default() },
    ];
    let risen = f0s(&plan_utterance(&segs, &opts));
    assert!(risen.iter().any(|p| *p < 94.0), "L* on the nuclear vowel, got {risen:?}");
    assert!(risen.iter().any(|p| *p > 128.0), "H-H% on the following vowel, got {risen:?}");

    // Singing and a non-English question keep the legacy last-vowel rise (no L* dip).
    let sung = plan_utterance(&segs, &PlanOptions { sung: Some(true), ..opts.clone() });
    let other = plan_utterance(&segs, &PlanOptions { english_speech: false, ..opts });
    assert!(f0s(&sung).iter().all(|p| *p > 96.0), "singing has no L*, got {:?}", f0s(&sung));
    assert!(f0s(&other).iter().all(|p| *p > 96.0), "other languages have no L*, got {:?}", f0s(&other));
}

/// H-H% after L* reaches the coda sonorant (`table` /əɫ/). The nuclear vowel stays low:
/// the rise does not start inside it.
#[test]
fn yes_no_high_reaches_the_postnuclear_sonorant() {
    let opts = PlanOptions {
        body: BodyMix::MALE,
        t0: 0.05,
        f0: Some(100.0),
        intonation: Some(Intonation::Question),
        english_speech: true,
        ..Default::default()
    };
    let segs = vec![
        Segment { ipa: "e".into(), stress: Some(1), dur: Some(0.12), ..Default::default() },
        Segment { ipa: "b".into(), dur: Some(0.06), ..Default::default() },
        Segment { ipa: "ə".into(), stress: Some(0), dur: Some(0.09), ..Default::default() },
        Segment { ipa: "l".into(), dur: Some(0.08), word_end: Some(true), ..Default::default() },
    ];
    let plan = plan_utterance(&segs, &opts);
    let nuc = plan.segments.iter().find(|s| s.ipa.starts_with('e')).unwrap();
    let lat = plan.segments.iter().find(|s| s.ipa == "l" || s.ipa == "ɫ").expect("coda l");
    let high_through_l = plan.gestures.iter().any(|g| {
        g.label_str() == "pitch" && g.targets.get(ControlKey::F0).is_some_and(|hz| hz > 128.0) && g.t1 >= lat.t1 - 1e-6
    });
    assert!(high_through_l, "H% should cover the coda l ending at {:.3}", lat.t1);
    let nuclear_high = plan.gestures.iter().any(|g| {
        g.label_str() == "pitch"
            && g.t0 >= nuc.t0 - 1e-6
            && g.t0 < nuc.t1 - 0.02
            && g.targets.get(ControlKey::F0).is_some_and(|hz| hz > 110.0)
    });
    assert!(!nuclear_high, "the rise stays off the nuclear vowel");
    // A statement with the same phones still falls, and does not borrow the question hold.
    let statement = plan_utterance(&segs, &PlanOptions { intonation: Some(Intonation::Statement), ..opts });
    assert!(f0s(&statement).iter().any(|p| (*p - 79.0).abs() < 0.05), "statement fall unchanged, got {:?}", f0s(&statement));
}

#[test]
fn stress_breath_follows_focus_and_the_nuclear_accent() {
    let segs = vec![
        Segment { ipa: "e".into(), stress: Some(1), dur: Some(0.16), pitch_role: 1, word_end: Some(true), ..Default::default() },
        Segment { ipa: "s".into(), ..Default::default() },
        Segment { ipa: "o".into(), stress: Some(1), dur: Some(0.16), word_end: Some(true), ..Default::default() },
    ];
    let english = PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(100.0), english_speech: true, ..Default::default() };
    let plan = plan_utterance(&segs, &english);
    let focus = plan.segments.iter().find(|s| s.ipa == "e").unwrap();
    let later = plan.segments.iter().find(|s| s.ipa == "o").unwrap();
    let on = |t0: f64, t1: f64| plan.gestures.iter().filter(|g| g.label_str() == "stress-breath" && g.t0 >= t0 - 1e-3 && g.t0 < t1).count();
    assert!(on(focus.t0, focus.t1) >= 1, "focus keeps its breath");
    assert_eq!(on(later.t0, later.t1), 0, "the primary after focus is deaccented");

    // The same words outside spoken English keep a stress gesture on every primary.
    let other = plan_utterance(&segs, &PlanOptions { english_speech: false, ..english.clone() });
    assert_eq!(other.gestures.iter().filter(|g| g.label_str() == "stress-breath").count(), 2);

    let statement = f0s(&plan_utterance(
        &tokenize_ipa("ˈwɛl"),
        &PlanOptions { f0: Some(100.0), t0: 0.05, intonation: Some(Intonation::Statement), ..english },
    ));
    assert!(statement.iter().any(|p| (*p - 79.0).abs() < 0.05), "statements still land at 0.79×f0, got {statement:?}");
}

fn chain() -> Vec<Segment> {
    vec![
        Segment { ipa: "ɑ".into(), stress: Some(1), dur: Some(0.12), ..Default::default() },
        Segment { ipa: "t".into(), dur: Some(0.05), ..Default::default() },
        Segment { ipa: "ə".into(), stress: Some(0), dur: Some(0.07), ..Default::default() },
        Segment { ipa: "t".into(), dur: Some(0.05), ..Default::default() },
        Segment { ipa: "i".into(), stress: Some(1), dur: Some(0.12), ..Default::default() },
    ]
}

fn spoken() -> PlanOptions {
    PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(100.0), english_speech: true, intonation: Some(Intonation::Statement), ..Default::default() }
}

/// The stressed vowel's pitch ends on the vowel, so its ramp does not fill the weak vowel.
/// The weak vowel still holds toward the next accent. Other languages keep the old hold.
#[test]
fn stressed_pitch_releases_before_an_unstressed_vowel() {
    let plan = plan_utterance(&chain(), &spoken());
    let vowel = |ipa: &str| plan.segments.iter().find(|s| s.ipa == ipa).unwrap().clone();
    let a = vowel("ɑ");
    let schwa = vowel("ə");
    let stressed_gs: Vec<_> = plan.gestures.iter().filter(|g| g.label_str() == "pitch" && g.t0 >= a.t0 - 1e-9 && g.t0 < a.t1 - 1e-9).collect();
    assert!(stressed_gs.len() >= 2, "the stressed vowel rises and falls, got {}", stressed_gs.len());
    let stressed = stressed_gs.last().unwrap();
    assert!((stressed.t1 - a.t1).abs() < 1e-9, "the fall ends on the vowel, not through the consonant");
    assert!(stressed.t1 + stressed.ramp_out < schwa.t0 + 0.025, "the ramp no longer fills the weak vowel");
    let weak = plan.gestures.iter().filter(|g| g.label_str() == "pitch" && g.t0 >= schwa.t0 - 1e-9 && g.t0 < schwa.t1).max_by(|x, y| x.t1.partial_cmp(&y.t1).unwrap()).unwrap();
    assert!(weak.t1 > schwa.t1 + 0.01, "the weak vowel still bridges toward the next accent");
    let prog = (schwa.t0 - 0.05) / (plan.end - 0.05).max(0.2);
    let line = 100.0 * (1.0 - 0.24 * prog);
    let weak_hz = weak.targets.get(ControlKey::F0).unwrap();
    assert!(weak_hz < line * 0.97, "unstressed between accents sits under the line: {weak_hz} vs {line}");

    let other = plan_utterance(&chain(), &PlanOptions { english_speech: false, ..spoken() });
    let a2 = other.segments.iter().find(|s| s.ipa == "ɑ").unwrap();
    let g2 = other.gestures.iter().find(|g| g.label_str() == "pitch" && (g.t0 - a2.t0).abs() < 1e-9).unwrap();
    assert!(g2.t1 > a2.t1 + 0.01, "other languages keep the hold through the consonant");
}

fn breath_vals(plan: &Plan) -> Vec<f64> {
    plan.gestures.iter().filter(|g| g.label_str() == "breath").filter_map(|g| g.targets.get(ControlKey::BREATH)).collect()
}

/// A statement holds the onset and lands the last quarter on a supported floor, not a cliff.
/// A continuation keeps the linear support line so the boundary does not die out.
#[test]
fn statement_breath_falls_at_the_end_and_a_continuation_keeps_support() {
    let long = vec![
        Segment { ipa: "ɑ".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
        Segment { ipa: "ə".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
        Segment { ipa: "i".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
        Segment { ipa: "u".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
    ];
    let statement = breath_vals(&plan_utterance(&long, &spoken()));
    assert_eq!(statement.len(), 4, "four plateaus, got {statement:?}");
    assert!(statement[0] > 1.10, "onset stays full, got {}", statement[0]);
    assert!(statement[3] > 0.68 && statement[3] < 0.86, "last quarter stays supported, got {}", statement[3]);
    assert!(statement[0] - statement[3] > 0.30, "the phrase still falls, got {statement:?}");
    assert!(statement[2] - statement[3] < 0.15, "the coda is not a cliff, got {statement:?}");

    let cont = breath_vals(&plan_utterance(
        &long,
        &PlanOptions { intonation: Some(Intonation::Continuation), ..spoken() },
    ));
    assert!(cont[3] > 0.84 && cont[3] < 0.88, "continuation keeps the support line, got {cont:?}");
    assert!((cont[0] - 1.0825).abs() < 1e-9, "continuation onset is the linear plateau, got {}", cont[0]);

    let sung = breath_vals(&plan_utterance(&long, &PlanOptions { sung: Some(true), ..spoken() }));
    assert_eq!(sung, vec![1.0], "singing stays on the flat breath");
}

/// Statement declination is 0.24 of the phrase. Other languages stay at 0.10.
#[test]
fn spoken_declination_is_a_little_steeper() {
    let long = vec![
        Segment { ipa: "ɑ".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
        Segment { ipa: "ə".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
        Segment { ipa: "i".into(), stress: Some(0), dur: Some(0.25), ..Default::default() },
    ];
    let plan = plan_utterance(&long, &spoken());
    let seg = plan.segments.iter().find(|s| s.ipa == "ə").unwrap();
    let hz = plan.gestures.iter().find(|g| g.label_str() == "pitch" && (g.t0 - seg.t0).abs() < 1e-9).unwrap().targets.get(ControlKey::F0).unwrap();
    let prog = (seg.t0 - 0.05) / (plan.end - 0.05).max(0.2);
    let expect = 100.0 * (1.0 - 0.195 * prog);
    assert!((hz - expect).abs() < 1e-6, "spoken declination {hz} vs {expect} at prog {prog}");
    let legacy = plan_utterance(&long, &PlanOptions { english_speech: false, ..spoken() });
    let seg_l = legacy.segments.iter().find(|s| s.ipa == "ə").unwrap();
    let hz_l = legacy.gestures.iter().find(|g| g.label_str() == "pitch" && (g.t0 - seg_l.t0).abs() < 1e-9).unwrap().targets.get(ControlKey::F0).unwrap();
    let expect_l = 100.0 * (1.0 - 0.10 * prog);
    assert!((hz_l - expect_l).abs() < 1e-6, "other languages stay at 0.10: {hz_l} vs {expect_l}");
    assert!(hz < hz_l, "the spoken line has fallen further");
}

/// Consonant F0 (experiment 233): a voiceless stop lifts the next vowel's onset above the
/// accent, a voiced stop starts it below the accent, and a bare vowel opens on the accent.
#[test]
fn consonant_f0_perturbs_only_the_vowel_onset() {
    fn pair(onset: Option<&str>) -> Plan {
        let mut segs = Vec::new();
        if let Some(ipa) = onset {
            segs.push(Segment { ipa: ipa.into(), dur: Some(0.05), ..Default::default() });
        }
        segs.push(Segment { ipa: "ɑ".into(), stress: Some(1), dur: Some(0.16), word_end: Some(true), ..Default::default() });
        segs.push(Segment { ipa: "i".into(), stress: Some(1), dur: Some(0.16), word_end: Some(true), ..Default::default() });
        plan_utterance(&segs, &spoken())
    }
    let ratio = |plan: &Plan| {
        let v = plan.segments.iter().find(|s| s.ipa == "ɑ").unwrap();
        let gs: Vec<_> = plan.gestures.iter().filter(|g| g.label_str() == "pitch" && g.t0 >= v.t0 - 1e-6 && g.t0 < v.t1).collect();
        let onset = gs.iter().min_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap()).unwrap();
        let onset_hz = onset.targets.get(ControlKey::F0).unwrap();
        let peak = gs.iter().filter(|g| g.t0 > onset.t0 + 0.01).filter_map(|g| g.targets.get(ControlKey::F0)).fold(0.0_f64, f64::max);
        onset_hz / (peak / chimera::phonetics::planner::SPOKEN_ACCENT_PEAK)
    };
    let bare = ratio(&pair(None));
    let voiceless = ratio(&pair(Some("t")));
    let voiced = ratio(&pair(Some("d")));
    assert!((bare - 1.0).abs() < 0.04, "a bare vowel opens on the accent, got {bare}");
    assert!(voiceless > 1.05, "a voiceless stop lifts the onset, got {voiceless}");
    assert!(voiced < bare - 0.01, "a voiced stop dips the onset, got {voiced} vs {bare}");

    // The accent peak is later and higher than the consonant bump.
    let plan = pair(Some("t"));
    let v = plan.segments.iter().find(|s| s.ipa == "ɑ").unwrap();
    let gs: Vec<_> = plan.gestures.iter().filter(|g| g.label_str() == "pitch" && g.t0 >= v.t0 - 1e-6 && g.t0 < v.t1).collect();
    let peak_g = gs.iter().max_by(|a, b| a.targets.get(ControlKey::F0).unwrap().partial_cmp(&b.targets.get(ControlKey::F0).unwrap()).unwrap()).unwrap();
    let onset_g = gs.iter().min_by(|a, b| a.t0.partial_cmp(&b.t0).unwrap()).unwrap();
    let dur = v.t1 - v.t0;
    assert!(peak_g.t0 >= v.t0 + 0.30 * dur, "peak is after the onset, at {}", (peak_g.t0 - v.t0) / dur);
    assert!(peak_g.targets.get(ControlKey::F0).unwrap() > onset_g.targets.get(ControlKey::F0).unwrap(), "the accent outranks the consonant bump");
}
