//! How the human voice's source settings shape the glottis.
use chimera::anatomy::human::BODY_MALE;
use chimera::math::pow;
use chimera::voice::human_voice::{HumanVoice, SourcePatch};

#[test]
fn a_pressed_voice_still_closes_abruptly() {
    // a sung or spoken voice closes softly (tension 0.5-0.55), but the "Pressed" control's top end
    // keeps the abrupt closure of a pressed voice, and the closure sharpens with tension throughout
    let mut v = HumanVoice::with_defaults(48000.0);
    let mut sharpness = |tension: f64| {
        v.set_source(&SourcePatch { tension: Some(tension), ..Default::default() });
        v.glottis.params.closure_sharpness
    };
    assert!(sharpness(0.55) < 0.25);
    assert!(sharpness(1.0) > 0.9);
    let mut last = -1.0;
    for i in 0..=20 {
        let t = i as f64 / 20.0;
        let s = sharpness(t);
        assert!(s > last, "closure sharpness falls at tension {t}");
        last = s;
    }
}

#[test]
fn brightness_tilts_the_voice_and_its_default_changes_nothing() {
    // the Bright control: at its default the closure is what tension alone gives; turned up, the
    // folds close more abruptly and the voice carries more high-frequency energy
    let mut v = HumanVoice::with_defaults(48000.0);
    v.set_source(&SourcePatch { tension: Some(0.55), ..Default::default() });
    let default = v.glottis.params.closure_sharpness;
    assert!((default - 0.22).abs() < 1e-12, "{default}");
    let tilt = |b: f64| {
        let mut v = HumanVoice::with_defaults(48000.0);
        v.set_source(&SourcePatch { tension: Some(0.55), brightness: Some(b), ..Default::default() });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 48000];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        // mean squared first difference over mean square: rises with the share of high frequencies
        let x = &out[24000..];
        let d: f64 = x.windows(2).map(|w| ((w[1] - w[0]) as f64).powi(2)).sum();
        let e: f64 = x.iter().map(|s| (*s as f64).powi(2)).sum();
        (v.glottis.params.closure_sharpness, 10.0 * (d / e).log10())
    };
    let (dark, mid, bright) = (tilt(0.0), tilt(0.25), tilt(1.0));
    assert_eq!(mid.0, default);
    assert!(dark.0 < mid.0 && mid.0 < bright.0);
    println!("high-frequency share (dB): dark {:.1}, default {:.1}, bright {:.1}", dark.1, mid.1, bright.1);
    // little room to darken (the default closure is already soft), a lot to brighten
    assert!(dark.1 < mid.1 && mid.1 < bright.1 - 3.0, "{dark:?} {mid:?} {bright:?}");
}

#[test]
fn spoken_english_profile_sets_the_say_phrases_voice_and_restores_it() {
    use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE};

    for body in [BODY_MALE, BODY_FEMALE] {
        let mut v = HumanVoice::new(48_000.0, body, 1);
        let base = v.airway.noise_gain;
        assert_eq!(v.airway.seal_rate, 5.0);
        assert_eq!(v.airway.net.tube_wall(v.airway.pharynx), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.net.tube_wall(v.airway.oral), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.net.tube_wall(v.airway.fossa), Some(chimera::physics::WALL_CHEEK));

        // twice, so the noise multipliers are absolute (from body scale), not stacked
        v.set_spoken_english(true);
        v.set_spoken_english(true);
        let pharynx = v.airway.net.tube_wall(v.airway.pharynx).expect("spoken pharynx wall");
        let oral = v.airway.net.tube_wall(v.airway.oral).expect("spoken oral wall");
        assert_eq!(pharynx.mass, 3.20);
        assert_eq!(pharynx.resistance, 2200.0);
        assert_eq!(pharynx.stiffness, 3.0e5);
        assert_eq!(oral.mass, 2.10);
        assert_eq!(oral.resistance, 1300.0);
        assert_eq!(oral.stiffness, 3.0e5);
        assert_eq!(v.airway.net.tube_wall(v.airway.fossa), Some(chimera::physics::WALL_CHEEK), "piriform fossa stays the cheek");
        assert_eq!(v.airway.net.tube_wall(v.airway.trachea), Some(chimera::physics::WALL_TRACHEA));
        let nasal = v.airway.net.tube_wall(v.airway.nasal).expect("spoken nasal wall");
        assert_eq!(nasal, chimera::physics::WALL_NASAL);
        assert!(v.glottis.params.kinematic_zipper);
        assert!(v.glottis.params.dp_couple > 0.0 && v.glottis.params.onset_couple > 0.0);
        assert!((v.airway.spoken_pharynx_scale() - 0.99).abs() < 1e-9);
        assert!(v.airway.net.branch_active(v.airway.vallecula_port));
        assert!(v.airway.net.branch_active(v.airway.sphenoid_port));
        assert!(v.airway.net.thermal_loss() > 0.0);
        assert!(v.airway.net.mucosa_active());
        assert_eq!(v.chink_scale(), 0.0);
        let oq = if body.open_phase < 0.02 { -0.10 } else { -0.08 };
        assert_eq!(v.open_quotient_offset(), oq, "{}", body.name);
        assert_eq!(v.airway.seal_rate, 5.0);
        assert_eq!(v.airway.noise_gain.constriction, base.constriction * 2.44474);
        assert_eq!(v.airway.noise_gain.teeth, base.teeth * 1.59133);
        assert_eq!(v.airway.noise_gain.glottis, base.glottis * 1.40);
        assert_eq!(v.artic.zeta(chimera::anatomy::human::ArticKey::Jaw), 1.10);
        assert_eq!(v.artic.zeta(chimera::anatomy::human::ArticKey::Labiodental), 1.0);
        assert_eq!(v.artic.zeta(chimera::anatomy::human::ArticKey::TtX), 1.10);
        assert_eq!(v.artic.zeta(chimera::anatomy::human::ArticKey::TtY), 1.10);
        if body.scale == 1.0 {
            assert_eq!(v.airway.noise_gain.constriction, 1.364e-6 * 2.44474);
            assert_eq!(v.airway.noise_gain.teeth, 3.0e-6 * 1.59133);
            assert_eq!(v.airway.noise_gain.glottis, 6.4e-6 * 1.40);
        }
        assert_eq!(v.source.breathiness, 0.08);
        assert_eq!(v.glottis.params.jitter, 0.0);
        assert_eq!(v.glottis.params.shimmer, 0.0);
        let epi = if body.open_phase < 0.02 { 0.8397 } else { 0.69069 };
        assert_eq!(v.artic.x.epilarynx, epi, "{}", body.name);
        assert_eq!(v.speech_effort_shape(), Some((0.40, -0.25)));
        assert_eq!(v.pressure_f0_coupling(), 0.52455);
        assert!((v.scored_f0_glide() - 0.022).abs() < 1e-12);
        assert!((v.source.glide - 0.06).abs() < 1e-12, "the performer's glide stays 60 ms");

        v.set_spoken_english(false);
        assert!(!v.airway.net.branch_active(v.airway.vallecula_port));
        assert!(!v.airway.net.branch_active(v.airway.sphenoid_port));
        assert_eq!(v.airway.net.thermal_loss(), 0.0);
        assert!(!v.airway.net.mucosa_active());
        assert_eq!(v.airway.net.tube_wall(v.airway.pharynx), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.net.tube_wall(v.airway.oral), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.net.tube_wall(v.airway.fossa), Some(chimera::physics::WALL_CHEEK));
        assert_eq!(v.airway.seal_rate, 5.0);
        assert_eq!(v.airway.noise_gain.constriction, base.constriction);
        assert_eq!(v.airway.noise_gain.teeth, base.teeth);
        assert_eq!(v.airway.noise_gain.glottis, base.glottis);
        assert_eq!(v.chink_scale(), 1.0);
        assert_eq!(v.open_quotient_offset(), 0.0);
        assert_eq!(v.source.breathiness, 0.15);
        assert_eq!(v.glottis.params.jitter, 0.0021);
        assert_eq!(v.glottis.params.shimmer, 0.02);
        assert_eq!(v.speech_effort_shape(), None);
        assert_eq!(v.pressure_f0_coupling(), 0.0);
        assert!((v.scored_f0_glide() - 0.03).abs() < 1e-12);
        // epilarynx belongs to the next articulation, not to this switch
        let epi = if body.open_phase < 0.02 { 0.8397 } else { 0.69069 };
        assert_eq!(v.artic.x.epilarynx, epi, "{}", body.name);
    }
}

#[test]
fn male_spoken_closure_stays_bright_when_the_breath_falls() {
    use chimera::anatomy::human::BODY_FEMALE;
    let sharp = |body, pressure| {
        let mut v = HumanVoice::new(48000.0, body, 1);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch { pressure: Some(pressure), tension: Some(0.5), ..Default::default() });
        v.glottis.params.closure_sharpness
    };
    let male_rest = sharp(BODY_MALE, 7.2);
    let male_low = sharp(BODY_MALE, 5.4);
    let female_rest = sharp(BODY_FEMALE, 7.2);
    let female_low = sharp(BODY_FEMALE, 5.4);
    assert!(male_rest > female_rest + 0.08, "male presence {male_rest} vs female {female_rest}");
    assert!(male_low + 1e-9 >= male_rest, "falling breath does not darken the male closure: {male_low} vs {male_rest}");
    assert!(female_low < female_rest - 0.02, "female still softens as the breath falls: {female_low} vs {female_rest}");
    assert!(male_rest < 0.55, "stays clear of the tension cliff, got {male_rest}");
    assert_eq!(HumanVoice::new(48000.0, BODY_MALE, 1).airway.net.sheen_gain(), 0.0);
}

#[test]
fn spoken_phrase_tail_adds_shimmer_only_at_the_end() {
    use chimera::anatomy::human::BodyMix;
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    let opts = PlanOptions { body: BodyMix::MALE, english_speech: true, f0: Some(110.0), t0: 0.05, ..Default::default() };
    let plan = plan_utterance(&tokenize_ipa("ðə ˈkæt sæt ɑn ðə ˈmæt"), &opts);
    let mut v = HumanVoice::new(16_000.0, BODY_MALE, 1);
    v.set_spoken_english(true);
    v.schedule(&plan.gestures);
    let mut early = 0.0;
    let mut late = 0.0;
    let mut buf = [0.0f32; 1600];
    let steps = ((plan.end * 10.0) as usize).max(1);
    for i in 0..steps {
        v.render(&mut buf);
        let sh = v.glottis.params.shimmer;
        if i == steps / 5 {
            early = sh;
        }
        if i + 1 == steps {
            late = sh;
        }
    }
    assert!(early < 0.005, "body stays clean, shimmer {early}");
    assert!(late > 0.02, "the last fraction shimmers, got {late} (early {early})");
    let mut sung = HumanVoice::new(16_000.0, BODY_MALE, 1);
    sung.schedule(&plan.gestures);
    sung.render(&mut buf);
    assert_eq!(sung.glottis.params.shimmer, 0.02, "singing keeps its floor and ignores the phrase tail");
}

fn settled(pressure: f64, shape: Option<(f64, f64)>, f0_per_cm: f64) -> HumanVoice {
    let mut v = HumanVoice::new(48000.0, BODY_MALE, 2);
    v.set_source(&SourcePatch { pressure: Some(pressure), ..Default::default() });
    if let Some((sharp, oq)) = shape {
        v.set_speech_effort_shape(sharp, oq);
    }
    v.set_pressure_f0_coupling(f0_per_cm);
    v.set_gate(1.0);
    let mut out = vec![0.0f32; 19200]; // 0.4 s, long enough for the breath attack to settle
    v.render(&mut out);
    v
}

#[test]
fn a_zero_coupling_matches_the_default_voice_sample_for_sample() {
    let mut a = HumanVoice::new(48000.0, BODY_MALE, 2);
    let mut b = HumanVoice::new(48000.0, BODY_MALE, 2);
    b.set_pressure_f0_coupling(0.0);
    a.set_gate(1.0);
    b.set_gate(1.0);
    let mut oa = vec![0.0f32; 9600];
    let mut ob = vec![0.0f32; 9600];
    a.render(&mut oa);
    b.render(&mut ob);
    assert_eq!(oa, ob);
}

#[test]
fn symmetric_effort_softens_only_below_speaking_pressure() {
    let rest_legacy = settled(7.2, None, 0.0).glottis.params.closure_sharpness;
    let rest_sym = settled(7.2, Some((0.30, -0.18)), 0.0).glottis.params.closure_sharpness;
    assert!((rest_legacy - rest_sym).abs() < 1e-6, "rest {rest_legacy} vs {rest_sym}");
    let high_legacy = settled(8.2, None, 0.0).glottis.params.closure_sharpness;
    let high_sym = settled(8.2, Some((0.30, -0.18)), 0.0).glottis.params.closure_sharpness;
    assert!(high_legacy > rest_legacy + 0.02, "legacy should firm above 7.2: {high_legacy} vs {rest_legacy}");
    assert!((high_legacy - high_sym).abs() < 1e-4, "above speaking effort {high_legacy} vs {high_sym}");
    let low_legacy = settled(6.2, None, 0.0).glottis.params.closure_sharpness;
    let low_sym = settled(6.2, Some((0.40, -0.18)), 0.0).glottis.params.closure_sharpness;
    assert!((low_legacy - rest_legacy).abs() < 1e-4, "legacy stays bright below 7.2: {low_legacy}");
    assert!(low_sym < rest_sym - 0.03, "symmetric softens below 7.2: {low_sym} vs {rest_sym}");
}

#[test]
fn subglottal_pressure_lifts_f0_and_a_cutoff_is_clamped() {
    let plain = settled(8.2, None, 0.0).glottis.params.f0;
    let rest = settled(7.2, None, 0.45).glottis.params.f0;
    assert!((plain - 110.0).abs() < 1e-4, "no coupling ignores pressure: {plain}");
    assert!((rest - plain).abs() < 1e-4, "resting pressure is uncoupled: {rest} vs {plain}");
    let up = settled(8.2, None, 0.45).glottis.params.f0;
    let expect = plain * pow(2.0, 0.45 * (8.2 - 7.2) / 12.0);
    assert!((up - expect).abs() < 1e-4, "{up} vs {expect}");
    let cut = settled(0.5, None, 0.45).glottis.params.f0;
    let clamped = plain * pow(2.0, 0.45 * -2.4 / 12.0);
    let unclamped = plain * pow(2.0, 0.45 * (0.5 - 7.2) / 12.0);
    assert!((cut - clamped).abs() < 1e-3, "{cut} vs clamped {clamped}");
    assert!((cut - unclamped).abs() > 1.0, "cutoff must not take the full pressure dive");
}

#[test]
fn kinematic_zipper_off_is_bit_identical_to_constructor_default() {
    use chimera::anatomy::human::{ArticKey, ArticPatch, BODY_FEMALE};
    for body in [BODY_MALE, BODY_FEMALE] {
        let mut a = HumanVoice::new(48000.0, body, 2);
        let mut b = HumanVoice::new(48000.0, body, 2);
        b.set_spoken_english(true);
        b.set_spoken_english(false);
        assert!(!b.glottis.params.kinematic_zipper);
        assert_eq!(b.airway.spoken_pharynx_scale(), 1.0);
        // Epilarynx belongs to the next articulation (per contract); restore rest epilarynx = 0
        let mut rest = ArticPatch::default();
        rest.set(ArticKey::Epilarynx, 0.0);
        b.set_articulation(&rest, None);
        b.artic.snap(&rest);
        let x = b.artic.x;
        b.airway.apply(&x, 0.0);
        b.airway.net.snap_to_targets();
        a.set_gate(1.0);
        b.set_gate(1.0);
        let mut oa = vec![0.0f32; 9600];
        let mut ob = vec![0.0f32; 9600];
        a.render(&mut oa);
        b.render(&mut ob);
        assert_eq!(oa, ob, "set_spoken_english(false) must be bit-identical for {}", body.name);
    }
}

#[test]
fn kinematic_zipper_holds_across_rates_and_block_sizes() {
    use chimera::anatomy::human::BODY_FEMALE;
    use chimera::voice::human_voice::oversample_for;
    // Block-size independence with kinematic zipper + spoken pharynx scale active
    let mut v1 = HumanVoice::new(48000.0, BODY_MALE, 2);
    let mut v2 = HumanVoice::new(48000.0, BODY_MALE, 2);
    v1.set_spoken_english(true);
    v2.set_spoken_english(true);
    v1.set_gate(1.0);
    v2.set_gate(1.0);
    let mut o1 = vec![0.0f32; 4800];
    let mut o2 = vec![0.0f32; 4800];
    for c in o1.chunks_mut(128) {
        v1.render(c);
    }
    for c in o2.chunks_mut(37) {
        v2.render(c);
    }
    assert_eq!(o1, o2, "kinematic zipper must be block-size independent");
    assert!(o1.iter().all(|x| x.is_finite()) && o1.iter().any(|x| x.abs() > 0.01));

    // Device sample-rate stability 16 kHz – 96 kHz
    for &fs in &[16000.0, 24000.0, 44100.0, 48000.0, 96000.0] {
        for body in [BODY_MALE, BODY_FEMALE] {
            let mut v = HumanVoice::new(fs, body, oversample_for(fs));
            v.set_spoken_english(true);
            v.set_gate(1.0);
            let mut out = vec![0.0f32; (fs * 0.25) as usize];
            for c in out.chunks_mut(128) {
                v.render(c);
            }
            let peak = out.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            assert!(out.iter().all(|x| x.is_finite()), "NaN at fs={fs} {}", body.name);
            assert!(peak > 0.005 && peak < 1.0, "bad peak {peak} at fs={fs} {}", body.name);
        }
    }
}

#[test]
fn spoken_voiceless_stop_release_is_audible_and_finite() {
    use chimera::anatomy::human::BodyMix;
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    for (body, f0) in [("male", 84.5), ("female", 168.0)] {
        let mix: BodyMix = body.into();
        let plan = plan_utterance(
            &tokenize_ipa("pˈɑt"),
            &PlanOptions { body: mix, t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        );
        let mut v = HumanVoice::new(48000.0, mix.body(), 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(f0));
        v.schedule(&plan.gestures);
        let mut out = vec![0.0f32; (48000.0 * (plan.end + 0.15)).round() as usize];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        assert!(out.iter().all(|x| x.is_finite()), "{body} /pɑt/ produced NaN/Inf");
        let p_seg = plan.segments.iter().find(|s| s.ipa == "p").expect("p segment");
        let i0 = (p_seg.t0 * 48000.0) as usize;
        let i1 = ((p_seg.t1 + 0.025) * 48000.0).min(out.len() as f64) as usize;
        let peak = out[i0..i1].iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(peak > 0.005 && peak < 0.85, "{body} /p/ release peak {peak} out of range");
    }
}

#[test]
fn spoken_nasal_murmur_is_not_choked_relative_to_vowel() {
    use chimera::anatomy::human::BodyMix;
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    for (body, f0) in [("male", 84.5), ("female", 168.0)] {
        let mix: BodyMix = body.into();
        let plan = plan_utterance(
            &tokenize_ipa("ˈɑnɑ"),
            &PlanOptions { body: mix, t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
        );
        let mut v = HumanVoice::new(48000.0, mix.body(), 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(f0));
        v.schedule(&plan.gestures);
        let mut out = vec![0.0f32; (48000.0 * (plan.end + 0.15)).round() as usize];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        let rms = |t0: f64, t1: f64| {
            let i0 = ((t0 + 0.01) * 48000.0) as usize;
            let i1 = ((t1 - 0.01) * 48000.0).min(out.len() as f64) as usize;
            let s = &out[i0.min(out.len())..i1.min(out.len())];
            (s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / s.len().max(1) as f64).sqrt()
        };
        let n_seg = plan.segments.iter().find(|s| s.ipa == "n").expect("n segment");
        let v_seg = plan.segments.iter().find(|s| s.kind == "vowel").expect("vowel segment");
        let rel_db = 20.0 * (rms(n_seg.t0, n_seg.t1) / rms(v_seg.t0, v_seg.t1).max(1e-8)).log10();
        assert!(rel_db > -14.0, "{body} /n/ is hyponasally choked ({rel_db:.1} dB re /ɑ/)");
    }
}

#[test]
fn spoken_female_hf_rolloff_crest_and_fossa_hold() {
    use chimera::anatomy::human::{BODY_FEMALE, BodyMix};
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    let mut v = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let base_fossa_len = v.airway.net.tube_length[v.airway.fossa.index];
    v.set_spoken_english(true);
    let spoken_fossa_len = v.airway.net.tube_length[v.airway.fossa.index];
    assert!(
        spoken_fossa_len < base_fossa_len * 0.85,
        "spoken female piriform fossa should shorten anatomically ({spoken_fossa_len:.3} vs {base_fossa_len:.3})"
    );
    v.set_spoken_english(false);
    assert!(
        (v.airway.net.tube_length[v.airway.fossa.index] - base_fossa_len).abs() < 1e-12,
        "set_spoken_english(false) must restore female piriform fossa length"
    );

    // Render a spoken female vowel and check physiological GCI crest + clean >13 kHz rolloff
    // (Flanagan dU_L/dt + 4-pole Kolmogorov turbulence + 1.58x LF accelerating mucosal closure).
    let mix: BodyMix = "female".into();
    let plan = plan_utterance(
        &tokenize_ipa("hˈɑ"),
        &PlanOptions { body: mix, t0: 0.05, f0: Some(195.0), rate: Some(0.86), english_speech: true, ..Default::default() },
    );
    v.set_spoken_english(true);
    v.set_source(&SourcePatch::f0(195.0));
    v.schedule(&plan.gestures);
    let mut out = vec![0.0f32; (48000.0 * (plan.end + 0.10)).round() as usize];
    for c in out.chunks_mut(128) {
        v.render(c);
    }
    let v_seg = plan.segments.iter().find(|s| s.kind == "vowel").expect("vowel segment");
    let i0 = ((v_seg.t0 + 0.03) * 48000.0) as usize;
    let i1 = (i0 + 4096).min(out.len());
    let seg = &out[i0..i1];
    let rms = (seg.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / seg.len() as f64).sqrt();
    let peak = seg.iter().fold(0.0f64, |m, &x| m.max((x as f64).abs()));
    let crest_db = 20.0 * (peak / rms.max(1e-12)).log10();
    assert!(crest_db > 7.4, "spoken female vowel crest {crest_db:.2} dB should stay crisp (>7.4 dB)");

    // Measure 80-500 Hz vs 13-20 kHz DFT power on the steady vowel window (Hann-windowed).
    let n = 1024usize.min(seg.len());
    let mut e_lo = 0.0f64;
    let mut e_hi = 0.0f64;
    let two_pi = 2.0 * std::f64::consts::PI;
    for k in 1..(n / 2) {
        let freq = k as f64 * 48000.0 / n as f64;
        if !(80.0..=500.0).contains(&freq) && !(13000.0..=20000.0).contains(&freq) {
            continue;
        }
        let mut re = 0.0;
        let mut im = 0.0;
        for (j, &s) in seg[..n].iter().enumerate() {
            let w = 0.5 - 0.5 * (two_pi * j as f64 / n as f64).cos();
            let ang = two_pi * (k * j) as f64 / n as f64;
            let x = s as f64 * w;
            re += x * ang.cos();
            im -= x * ang.sin();
        }
        let p = re * re + im * im;
        if freq <= 500.0 {
            e_lo += p;
        } else {
            e_hi += p;
        }
    }
    let hf_rel_db = 10.0 * (e_hi / e_lo.max(1e-24)).log10();
    assert!(hf_rel_db < -42.0, "spoken female vowel 13-20 kHz ({hf_rel_db:.1} dB re 80-500 Hz) must stay cleanly rolled off");
}

#[test]
fn spoken_3d_propagation_ct_high_f0_oq_and_female_duct_hold() {
    use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE};
    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    // 1. Verify spoken female shorter glottal duct, CT high-F0 OQ, and open_skew restore cleanly when off.
    let mut vf = HumanVoice::new(48_000.0, BODY_FEMALE, 2);
    let base_len = vf.airway.net.port_length(vf.airway.glottis_port);
    let base_slit = vf.airway.net.port_slit(vf.airway.glottis_port);
    vf.set_spoken_english(true);
    assert!(vf.airway.net.port_length(vf.airway.glottis_port) < base_len * 0.75, "female spoken glottal duct shortens anatomically");
    assert!(vf.airway.net.port_slit(vf.airway.glottis_port) < base_slit * 0.85, "female spoken glottal slit narrows anatomically");
    assert!((vf.glottis.params.high_f0_oq - 0.36).abs() < 1e-12);
    assert!((vf.glottis.params.open_skew - 1.50).abs() < 1e-12);
    vf.set_spoken_english(false);
    assert!((vf.airway.net.port_length(vf.airway.glottis_port) - base_len).abs() < 1e-12);
    assert!((vf.airway.net.port_slit(vf.airway.glottis_port) - base_slit).abs() < 1e-12);
    assert_eq!(vf.glottis.params.high_f0_oq, 0.0);
    assert_eq!(vf.glottis.params.open_skew, 1.0);

    // 2. Verify male glottal duct stays at male anatomical length/slit while spoken.
    let mut vm = HumanVoice::new(48_000.0, BODY_MALE, 2);
    let m_len = vm.airway.net.port_length(vm.airway.glottis_port);
    let m_slit = vm.airway.net.port_slit(vm.airway.glottis_port);
    vm.set_spoken_english(true);
    assert!((vm.airway.net.port_length(vm.airway.glottis_port) - m_len).abs() < 1e-12);
    assert!((vm.airway.net.port_slit(vm.airway.glottis_port) - m_slit).abs() < 1e-12);

    // 3. Verify 3D propagation stage is finite and block-size independent on spoken English at 16 kHz & 48 kHz.
    for fs_out in [16_000.0, 48_000.0] {
        let os = chimera::voice::human_voice::oversample_for(fs_out);
        let plan = plan_utterance(
            &tokenize_ipa("hˈɑ"),
            &PlanOptions { body: "female".into(), t0: 0.02, f0: Some(220.0), rate: Some(0.9), english_speech: true, ..Default::default() },
        );
        let n = (fs_out * (plan.end + 0.06)).round() as usize;
        let mut v1 = HumanVoice::new(fs_out, BODY_FEMALE, os);
        let mut v2 = HumanVoice::new(fs_out, BODY_FEMALE, os);
        v1.set_spoken_english(true);
        v2.set_spoken_english(true);
        v1.set_source(&SourcePatch::f0(220.0));
        v2.set_source(&SourcePatch::f0(220.0));
        v1.schedule(&plan.gestures);
        v2.schedule(&plan.gestures);
        let mut out1 = vec![0.0f32; n];
        let mut out2 = vec![0.0f32; n];
        for c in out1.chunks_mut(128) {
            v1.render(c);
        }
        for c in out2.chunks_mut(37) {
            v2.render(c);
        }
        assert!(out1.iter().all(|x| x.is_finite()), "spoken propagation finite at {fs_out} Hz");
        let max_diff = out1.iter().zip(out2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "spoken propagation block-size invariant at {fs_out} Hz (max_diff={max_diff})");
    }
}
