//! Aspiration is the front end's call: a segment may say whether a voiceless stop or affricate is
//! aspirated (IPA ʰ / ˭). English speech opts into contextual defaults. Singing keeps the flag.
use chimera::anatomy::human::BodyMix;
use chimera::control::score::{ControlKey, Gesture};
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::phonetics::sing::{SongOptions, SungNote, plan_song};
use chimera::phonetics::{Segment, Syllable};

/// The abduction of the first "aspiration" gesture: 0.28 aspirated, 0.22 not.
fn aspiration(gs: &[Gesture]) -> f64 {
    let g = gs.iter().find(|g| g.label.as_ref().is_some_and(|l| l.as_str() == "aspiration")).expect("an aspiration gesture");
    g.targets.get(ControlKey::ABDUCTION).unwrap()
}

fn say(segs: Vec<Segment>) -> f64 {
    aspiration(&plan_utterance(&segs, &PlanOptions { body: BodyMix::MALE, english_speech: true, ..Default::default() }).gestures)
}

#[test]
fn ipa_marks_set_aspiration() {
    let a: Vec<Option<bool>> = tokenize_ipa("pʰa p˭a pa tɕʰi").into_iter().filter(|s| s.ipa != "a" && s.ipa != "i").map(|s| s.aspirated).collect();
    assert_eq!(a, [Some(true), Some(false), None, Some(true)]);
}

#[test]
fn the_front_end_overrides_the_english_rule() {
    // English's rule: "pa" aspirated, "spa" not
    assert_eq!(say(tokenize_ipa("pa")), 0.28);
    assert_eq!(say(tokenize_ipa("spa")), 0.22);
    // said explicitly, either way
    assert_eq!(say(tokenize_ipa("p˭a")), 0.22);
    assert_eq!(say(tokenize_ipa("spʰa")), 0.28);
}

#[test]
fn sung_onsets_keep_the_flag() {
    let syl = |aspirated| Syllable { text: "pa".into(), onset: vec![Segment { aspirated, ..Segment::new("p") }], nucleus: Segment::new("a"), coda: vec![], melisma: None, word_end: true, phrase_end: false, ..Default::default() };
    let sing = |aspirated| aspiration(&plan_song(&[SungNote { midi: 57.0, beats: 1.0, syl: syl(aspirated) }], &SongOptions { body: "male".into(), bpm: 90.0, t0: 0.5, vibrato: 0.0, ..Default::default() }).gestures);
    assert_eq!(sing(None), 0.28);
    assert_eq!(sing(Some(false)), 0.22);
}

fn aspir_abd_on(ipa: &str, stop_index: usize) -> f64 {
    let plan = plan_utterance(&tokenize_ipa(ipa), &PlanOptions { body: BodyMix::MALE, english_speech: true, ..Default::default() });
    let stop = plan.gestures.iter().filter(|g| g.label_str() == "aspiration").nth(stop_index).unwrap();
    stop.targets.get(ControlKey::ABDUCTION).unwrap()
}

#[test]
fn english_skips_aspiration_before_unstressed_medial_vowel() {
    // word-initial onset still aspirates (even before an unmarked/unstressed vowel)
    assert_eq!(aspir_abd_on("pa", 0), 0.28);
    assert_eq!(aspir_abd_on("aɪ pa", 0), 0.28);
    // coda / medial stop before unstressed ʌ: unaspirated (abd 0.22)
    assert_eq!(aspir_abd_on("ˈætʌˌtʰɔn", 0), 0.22);
    // explicit ʰ on the stressed onset still aspirates
    assert_eq!(aspir_abd_on("ˈætʌˌtʰɔn", 1), 0.28);
    assert_eq!(aspir_abd_on("ˈætʰʌˌtɔn", 0), 0.28);
    // before a stressed vowel, English aspirates
    assert_eq!(aspir_abd_on("ˈætˈʌ", 0), 0.28);
    // A marked VOT keeps the front end on the original aspiration path.
    let mut segs = tokenize_ipa("ˈætʌ");
    segs[1].vot = Some(0.08);
    assert_eq!(say(segs), 0.28);
}

/// The planned nucleus leaves time after the first stop's aspiration ramp and before the
/// next stop starts to close.
#[test]
fn unstressed_vowel_between_stops_keeps_a_nucleus() {
    let plan = plan_utterance(&tokenize_ipa("ˈætʌˌtʰɔn"), &PlanOptions { body: BodyMix::FEMALE, english_speech: true, ..Default::default() });
    let v = plan.segments.iter().find(|s| s.ipa == "ʌ").expect("ʌ");
    let dur = v.t1 - v.t0;
    assert!((dur - 0.1).abs() < 1e-9, "ʌ duration {:.2} ms", 1000.0 * dur);

    let release = plan.gestures.iter().find(|g| g.label_str() == "aspiration").unwrap().end();
    let next_closure = plan.gestures.iter()
        .filter(|g| g.label_str() == "t" && g.t0 > v.t0 && g.t0 < v.t1)
        .map(|g| g.t0)
        .min_by(f64::total_cmp)
        .expect("the second stop closes into the vowel");
    assert!(next_closure - release >= 0.04, "less than 40 ms between aspiration and closure");
}

#[test]
fn english_onsets_respect_s_clusters_and_boundaries() {
    assert_eq!(aspir_abd_on("aˈskɹæ", 0), 0.22);
    assert_eq!(aspir_abd_on("qa", 0), 0.28); // a single IPA stop needs no cluster lookup
    assert_eq!(aspir_abd_on("s pɹa", 0), 0.28);
    assert_eq!(aspir_abd_on("ˈæt ˈʌ", 0), 0.22);
    assert_eq!(aspir_abd_on("ˈæt,ˈʌ", 0), 0.22);
    assert_eq!(aspir_abd_on("ˈætɫˈʌ", 0), 0.22); // /tl/ is not an English onset
}

#[test]
fn english_speech_timing_is_opt_in_and_excludes_sung_and_open_ended_plans() {
    let segs = tokenize_ipa("ˈætʌˌtʰɔn");
    let base = PlanOptions { body: BodyMix::FEMALE, ..Default::default() };
    for options in [
        base.clone(),
        PlanOptions { english_speech: true, sung: Some(true), ..base.clone() },
        PlanOptions { english_speech: true, open_end: Some(true), ..base.clone() },
    ] {
        let plan = plan_utterance(&segs, &options);
        let v = &plan.segments[2];
        let dur = v.t1 - v.t0;
        assert!((dur - 0.058_588_56).abs() < 1e-9, "ʌ duration {:.4} ms", 1000.0 * dur);
        assert_eq!(aspiration(&plan.gestures), 0.28);
    }
}

/// Reading-rate "canoe": Klatt's unstressed /ə/ is shorter than experiment 109's stressed
/// aspiration tail, so the folds were still open when the vowel ended. The unstressed tail
/// closes with modal voice left in the nucleus. "planks" and "tell" keep that stressed tail.
#[test]
fn unstressed_word_initial_stop_closes_while_the_vowel_is_still_open() {
    let opts = PlanOptions { body: BodyMix::MALE, english_speech: true, rate: Some(0.88), ..Default::default() };
    let tail = |ipa: &str, stop: &str, vowel_stress: u8| -> (f64, f64, f64, f64) {
        let plan = plan_utterance(&tokenize_ipa(ipa), &opts);
        let stop_seg = plan.segments.iter().find(|s| s.ipa == stop).expect(stop);
        let vowel = plan.segments.iter().find(|s| s.kind == "vowel" && s.stress == Some(vowel_stress) && s.t0 + 1e-9 >= stop_seg.t1).expect("vowel");
        let g = plan.gestures.iter().find(|g| g.label_str() == "aspiration" && g.t0 >= stop_seg.t0 - 0.02 && g.t0 < stop_seg.t1 + 0.01).expect("aspiration");
        let past = g.t1 - stop_seg.t1;
        let abd = g.targets.get(ControlKey::ABDUCTION).unwrap();
        // Male abduction 0.28 crosses 0.08 cm² about 0.641 of the way down the cosine ramp.
        let left = vowel.t1 - (stop_seg.t1 + past + 0.641 * g.ramp_out);
        (past, g.ramp_out, abd, left)
    };
    let (past, ramp, abd, left) = tail("kəˈnu", "k", 0);
    assert!((abd - 0.28).abs() < 1e-9, "canoe's /k/ stays aspirated, abd {abd}");
    // Pre-tonic schwa is floored so the male voice gets several cycles after the burst.
    // The tail stays the unstressed one (not the stressed 45 ms ramp).
    assert!(left >= 0.045, "canoe /ə/ modal voice left {:.1} ms", 1000.0 * left);
    assert!(ramp <= 0.028 + 1e-9 && past < 0.025, "unstressed tail past {past} ramp {ramp}");

    let stressed = 0.035 / 0.88 * 0.4;
    for (ipa, stop) in [("tˈɛl", "t"), ("plˈæŋks", "p")] {
        let (past, ramp, abd, left) = tail(ipa, stop, 1);
        assert!((abd - 0.28).abs() < 1e-9, "{ipa} abd {abd}");
        assert!((past - stressed).abs() < 1e-9, "{ipa} past {past} wanted {stressed}");
        assert!((ramp - 0.045).abs() < 1e-9, "{ipa} ramp {ramp}");
        assert!(left > 0.05, "{ipa} modal left {left}");
    }
}

/// "dark blue" / "background": a front stop closes while the velar is still shut,
/// and a second velar does not ask the tongue to open and close again (experiment 208).
#[test]
fn stop_after_stop_keeps_the_back_closure_until_the_front_one_or_the_next_release() {
    let opts = PlanOptions { body: BodyMix::FEMALE, english_speech: true, rate: Some(0.88), ..Default::default() };
    let plan = plan_utterance(&tokenize_ipa("dɑɹkblu bækɡɹaʊnd"), &opts);
    let segs = &plan.segments;
    let kg = segs.windows(2).find(|w| w[0].ipa == "k" && w[1].ipa == "g").expect("k g");
    let k_hold = plan.gestures.iter().filter(|g| g.label_str() == "k" && g.t0 < kg[0].t1 && g.t1 > kg[0].t0 - 0.04).map(|g| g.t1).fold(0.0_f64, f64::max);
    assert!(k_hold > kg[1].t0 + 0.02, "velar let go at {:.3}, /g/ is {:.3}–{:.3}", k_hold, kg[1].t0, kg[1].t1);
    let kb = segs.windows(2).find(|w| w[0].ipa == "k" && w[1].ipa == "b").expect("k b");
    let b_start = plan.gestures.iter().filter(|g| g.label_str() == "b" && g.t1 > kb[1].t0 && g.t0 < kb[1].t1).map(|g| g.t0).fold(f64::MAX, f64::min);
    assert!(b_start < kb[1].t0 - 0.01, "lips start at {:.3}, /b/ span {:.3}", b_start, kb[1].t0);
}

#[test]
fn weak_vowel_floor_includes_affricates() {
    let segs = tokenize_ipa("ˈætʃʌˌdʒɔn");
    let options = PlanOptions { body: BodyMix::FEMALE, english_speech: true, ..Default::default() };
    let plan = plan_utterance(&segs, &options);
    let v = &plan.segments[2];
    assert_eq!(v.ipa, "ʌ");
    assert!((v.t1 - v.t0 - 0.1).abs() < 1e-9);
}

/// Spoken /h/ is the following vowel whispered: non-open nuclei ("hears", "Her") take their
/// posture from the start of /h/, not only open vowels (experiment 210).
#[test]
fn spoken_h_anticipates_non_open_vowels() {
    let opts = PlanOptions { body: BodyMix::MALE, english_speech: true, rate: Some(0.88), ..Default::default() };
    for (ipa, v_ipa) in [("hˈiɹz", "i"), ("hɝ", "ɝ"), ("hˈɪl", "ɪ")] {
        let plan = plan_utterance(&tokenize_ipa(ipa), &opts);
        let h = plan.segments.iter().find(|s| s.ipa == "h").expect("h");
        let v_g = plan.gestures.iter().find(|g| g.label_str() == v_ipa).expect("vowel gesture");
        assert!((v_g.t0 - h.t0).abs() < 1e-9, "{ipa}: vowel gesture t0 {:.4} != /h/ t0 {:.4}", v_g.t0, h.t0);
    }
}

/// Post-/w/ rounding carry stays brief and moderate so it doesn't overpower the nucleus (experiment 211).
#[test]
fn w_round_carry_is_short_and_moderate() {
    let opts = PlanOptions { body: BodyMix::FEMALE, english_speech: true, rate: Some(0.88), ..Default::default() };
    let plan = plan_utterance(&tokenize_ipa("wˈɔks"), &opts);
    let v = plan.segments.iter().find(|s| s.ipa == "ɔ").expect("ɔ");
    let wr = plan.gestures.iter().find(|g| g.label_str() == "w-round").expect("w-round");
    assert!((wr.t0 - v.t0).abs() < 1e-9);
    assert!(wr.t1 - wr.t0 <= 0.025 + 1e-9, "w-round hold {:.4} s", wr.t1 - wr.t0);
    assert!((wr.strength - 4.0).abs() < 1e-9, "w-round strength {}", wr.strength);
}

/// Dark /ɫ/ before /ɹ/ ("small river") shuts the side channel 25 ms early, lets go of its
/// strength-40 tongue body, and hands the body to /ɹ/ (experiment 213).
#[test]
fn dark_l_closes_sides_and_releases_body_before_rhotic() {
    let opts = PlanOptions { body: BodyMix::MALE, english_speech: true, rate: Some(0.88), ..Default::default() };
    let plan = plan_utterance(&tokenize_ipa("smˈɔɫ ɹˈɪvɚ"), &opts);
    let lr = plan.segments.windows(2).find(|w| w[0].ipa == "ɫ" && w[1].ipa == "ɹ").expect("ɫ ɹ");
    let sides = plan.gestures.iter().find(|g| g.label_str() == "sides").expect("sides close");
    assert!(lr[1].t0 - sides.t0 >= 0.024, "sides lead {:.1} ms", 1000.0 * (lr[1].t0 - sides.t0));
    let rb = plan.gestures.iter().find(|g| g.label_str() == "rhotic-body").expect("rhotic-body");
    assert!(rb.t0 < lr[1].t0, "rhotic-body should start ahead of /ɹ/");
}

/// /s ʃ θ/ → /f/ ("makes fine"): /f/ lands its labiodental slit 25 ms early so the abducted
/// airway does not open into an /h/ gap between the two fricatives (experiment 213).
#[test]
fn f_closes_early_after_voiceless_fricative() {
    let opts = PlanOptions { body: BodyMix::MALE, english_speech: true, rate: Some(0.88), ..Default::default() };
    let plan = plan_utterance(&tokenize_ipa("mˈeɪks fˈaɪn"), &opts);
    let sf = plan.segments.windows(2).find(|w| w[0].ipa == "s" && w[1].ipa == "f").expect("s f");
    let f_oral = plan.gestures.iter().find(|g| g.label_str() == "f" && g.t0 < sf[1].t0 && g.t1 >= sf[1].t0).expect("early /f/");
    assert!(sf[1].t0 - f_oral.t0 >= 0.024, "/f/ lead {:.1} ms", 1000.0 * (sf[1].t0 - f_oral.t0));
}
