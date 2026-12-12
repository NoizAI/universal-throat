use std::io::Read;
use std::path::Path;

use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE, BodyMix};
use chimera::control::score::ControlKey;
use chimera::phonetics::conformer::{ConformerModel, ProsodyConfig};
use chimera::phonetics::english::EnglishG2P;
use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
use chimera::voice::human_voice::HumanVoice;
use flate2::read::GzDecoder;

fn load_gzip(rel: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel);
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut dec = GzDecoder::new(&raw[..]);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).expect("gunzip");
    out
}

fn load_model_and_g2p() -> (ConformerModel, EnglishG2P) {
    let chcf = load_gzip("public/data/prosody-en.chcf.gz");
    let model = ConformerModel::from_bytes(&chcf).expect("parse CHCF0001");
    let dict = String::from_utf8(load_gzip("public/data/cmudict.txt.gz")).expect("utf8 dict");
    let mut g2p = EnglishG2P::new();
    g2p.load_dict(&dict);
    (model, g2p)
}

#[test]
fn conformer_modulates_connected_english_and_respects_guards() {
    let (model, g2p) = load_model_and_g2p();
    let cfg = ProsodyConfig::default();

    // Connected multi-word declarative English: model applies smooth F0 + vowel coarticulation
    let text = "Still they betrayed no intention to depart.";
    let phrases = g2p.to_phrases(text);
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let base_plan = plan_phrases(
        &inputs,
        &PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(84.5), rate: Some(1.18), english_speech: true, ..Default::default() },
    );
    let mut neural_plan = base_plan.clone();
    let applied = model.apply_english_prosody(&phrases, &mut neural_plan, false, 84.5, false, &cfg);
    assert!(applied, "expected conformer to apply on 7-word English statement");
    assert!(
        neural_plan.gestures.iter().any(|g| g.label_str() == "ctrl-f0"),
        "expected ctrl-f0 knots"
    );
    for g in &neural_plan.gestures {
        assert!(g.t0.is_finite() && g.t1.is_finite() && g.strength.is_finite());
        if let Some(f0) = g.targets.get(ControlKey::F0) {
            assert!(f0.is_finite() && (40.0..450.0).contains(&f0), "out-of-range F0 {f0}");
        }
    }

    // Guards: short utterance (<= 3 words) and rising question must remain untouched
    for guarded in ["Hello world.", "Did they go to the store today?"] {
        let gp = g2p.to_phrases(guarded);
        let gi: Vec<PhraseInput> = gp
            .iter()
            .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        let before = plan_phrases(
            &gi,
            &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(168.0), rate: Some(1.18), english_speech: true, ..Default::default() },
        );
        let mut after = before.clone();
        let applied_g = model.apply_english_prosody(&gp, &mut after, true, 168.0, false, &cfg);
        assert!(!applied_g, "guard must skip {guarded:?}");
        assert_eq!(
            serde_json::to_string(&after).unwrap(),
            serde_json::to_string(&before).unwrap(),
            "guarded utterance must stay bit-identical: {guarded:?}"
        );
    }
}

#[test]
fn conformer_plan_renders_stably_at_16k_and_48k() {
    let (model, g2p) = load_model_and_g2p();
    let cfg = ProsodyConfig::default();
    let phrases = g2p.to_phrases("If you come to me, I'll do as I see fit.");
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();

    for &(fs, is_female) in &[(16_000.0, false), (48_000.0, true)] {
        let mix = if is_female { BodyMix::FEMALE } else { BodyMix::MALE };
        let f0 = if is_female { 168.0 } else { 84.5 };
        let mut plan = plan_phrases(
            &inputs,
            &PlanOptions { body: mix, t0: 0.05, f0: Some(f0), rate: Some(1.18), english_speech: true, ..Default::default() },
        );
        assert!(model.apply_english_prosody(&phrases, &mut plan, is_female, f0, false, &cfg));
        let mut voice = HumanVoice::new(fs, if is_female { BODY_FEMALE } else { BODY_MALE }, 2);
        voice.set_spoken_english(true);
        voice.schedule(&plan.gestures);
        let n = (fs * (plan.end + 0.15)) as usize;
        let mut out = vec![0.0f32; n];
        voice.render(&mut out);
        assert!(out.iter().all(|s| s.is_finite()), "NaN/Inf at fs={fs}");
        let peak = out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak > 0.01 && peak < 2.5, "unexpected peak {peak} at fs={fs}");
    }
}

#[test]
fn statement_end_breath_taper_splits_phrase_carrier_without_touching_midpoint() {
    use chimera::control::score::GestureScore;
    use chimera::phonetics::conformer::{ExternalProsodyOverride, apply_external_override};

    let (_, g2p) = load_model_and_g2p();
    // Ends on a voiced vowel (no final stop burst-breath) so tail carrier taper is directly observable.
    let phrases = g2p.to_phrases("Still they betrayed no intention to stay.");
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let base_plan = plan_phrases(
        &inputs,
        &PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(84.5), rate: Some(1.18), english_speech: true, ..Default::default() },
    );
    let mut tapered = base_plan.clone();
    apply_external_override(
        &mut tapered,
        &ExternalProsodyOverride { end_br: Some(0.84), has_q: false, ..Default::default() },
    );

    let mut s_base = GestureScore::new();
    s_base.add_all(&base_plan.gestures);
    let mut s_tap = GestureScore::new();
    s_tap.add_all(&tapered.gestures);

    let t_mid = 0.5 * base_plan.end;
    let b_mid_base = s_base.blend(ControlKey::BREATH, t_mid).value;
    let b_mid_tap = s_tap.blend(ControlKey::BREATH, t_mid).value;
    assert!(
        (b_mid_tap - b_mid_base).abs() < 1e-6,
        "midpoint breath must stay untouched: base={b_mid_base} tap={b_mid_tap}"
    );

    let t_tail = base_plan.end - 0.02;
    let b_tail_base = s_base.blend(ControlKey::BREATH, t_tail).value;
    let b_tail_tap = s_tap.blend(ControlKey::BREATH, t_tail).value;
    assert!(
        b_tail_tap < b_tail_base * 0.90,
        "tail carrier breath must actually taper: base={b_tail_base} tap={b_tail_tap}"
    );
}

#[test]
fn chcf0002_provides_7ch_vowel_coarticulation_and_zero_auto_cut_head_pause() {
    use chimera::anatomy::human::ArticKey;
    let (model, g2p) = load_model_and_g2p();
    assert!(model.has_7ch(), "expected CHCF0002 model to carry 7-ch head_art4_extra");
    assert!(model.has_pause(), "expected CHCF0002 model to carry zero-auto-cut head_pause");

    let text = "Additional usage beyond limits consumes Other Models quota or on-demand spend.";
    let raw = g2p.to_phrases_raw(text);
    assert_eq!(raw.len(), 1, "raw G2P must not insert hardcoded auto-cuts");

    let rephrased = model.rephrase_english_raw(&raw, false);
    assert!(!rephrased.is_empty());
    for p in &rephrased {
        assert!(
            p.words.len() >= 3,
            "neural phrasing must never isolate trailing words like 'spend': {:?}",
            p.words
        );
    }

    let inputs: Vec<PhraseInput> = rephrased
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let mut plan = plan_phrases(
        &inputs,
        &PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(84.5), rate: Some(1.18), english_speech: true, ..Default::default() },
    );
    let applied = model.apply_english_prosody(&rephrased, &mut plan, false, 84.5, false, &ProsodyConfig::default());
    assert!(applied);
    assert!(
        plan.gestures.iter().any(|g| g.targets.has(ControlKey::Artic(ArticKey::Epilarynx))
            || g.targets.has(ControlKey::Artic(ArticKey::Root))),
        "expected CHCF0002 7-ch vowel splines to modulate Root/Epilarynx"
    );
}

#[test]
fn chcf0002_zero_mean_vowel_duration_preserves_total_length_and_consonants() {
    let (model, g2p) = load_model_and_g2p();
    let phrases = g2p.to_phrases("The birch canoe slid on the smooth planks.");
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let opts = PlanOptions {
        body: BodyMix::MALE,
        t0: 0.05,
        f0: Some(84.5),
        rate: Some(1.18),
        english_speech: true,
        ..Default::default()
    };
    let base_plan = plan_phrases(&inputs, &opts);
    let mut zm_plan = base_plan.clone();
    let applied = model.apply_english_prosody(&phrases, &mut zm_plan, false, 84.5, false, &ProsodyConfig::default());
    assert!(applied);
    assert_eq!(base_plan.segments.len(), zm_plan.segments.len());

    // Total utterance length stays nearly identical (~1.000x, within ±3%)
    let ratio = zm_plan.end / base_plan.end;
    assert!(
        (0.97..=1.03).contains(&ratio),
        "zero-mean vowel timing must preserve total length: base={} zm={} ratio={ratio:.4}",
        base_plan.end,
        zm_plan.end
    );

    // Consonants keep exact 1.000x duration; vowels vary smoothly inside [0.78, 1.28]
    let mut n_changed_v = 0usize;
    for (bs, zs) in base_plan.segments.iter().zip(zm_plan.segments.iter()) {
        let bd = (bs.t1 - bs.t0).max(1e-6);
        let zd = (zs.t1 - zs.t0).max(1e-6);
        let sc = zd / bd;
        let is_v = bs.ipa.chars().next().is_some_and(|c| {
            matches!(c, 'i' | 'ɪ' | 'e' | 'ɛ' | 'æ' | 'a' | 'ɑ' | 'ɒ' | 'ɔ' | 'o' | 'ʊ' | 'u' | 'ʌ' | 'ə' | 'ɚ' | 'ɝ' | 'ɨ' | 'ɐ')
        });
        if is_v {
            assert!((0.71..=1.37).contains(&sc), "vowel {} scale out of range: {sc:.4}", bs.ipa);
            if (sc - 1.0).abs() > 0.015 {
                n_changed_v += 1;
            }
        } else {
            assert!(
                (sc - 1.0).abs() < 1e-4,
                "consonant {} duration must stay exact 1.0x: base={bd:.5} zm={zd:.5} sc={sc:.5}",
                bs.ipa
            );
        }
    }
    assert!(n_changed_v >= 2, "expected zero-mean vowel timing to modulate vowels (changed={n_changed_v})");
    for g in &zm_plan.gestures {
        assert!(g.t1 >= g.t0 && g.t0.is_finite() && g.t1.is_finite(), "invalid warped gesture {:?}", g.label_str());
    }
}

#[test]
fn external_override_12ch_splines_and_stop_only_abduction_scale() {
    use chimera::anatomy::human::ArticKey;
    use chimera::phonetics::conformer::{ExternalProsodyOverride, ExternalSegSpline, apply_external_override};
    use chimera::phonetics::Segment;

    let mut s_stop_u = Segment::new("t");
    s_stop_u.aspirated = Some(false);
    s_stop_u.dur = Some(0.05);
    let mut s_v1 = Segment::new("ɤ");
    s_v1.dur = Some(0.14);
    let mut s_aff = Segment::new("tʂ");
    s_aff.dur = Some(0.095);
    let mut s_v2 = Segment::new("a");
    s_v2.dur = Some(0.14);
    let mut s_stop_a = Segment::new("t");
    s_stop_a.aspirated = Some(true);
    s_stop_a.dur = Some(0.06);
    let mut s_v3 = Segment::new("a");
    s_v3.dur = Some(0.14);

    let inputs = vec![PhraseInput {
        segments: vec![s_stop_u, s_v1, s_aff, s_v2, s_stop_a, s_v3],
        intonation: None,
        pause: Some(0.2),
    }];
    let opts = PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(91.0), rate: Some(1.0), english_speech: false, ..Default::default() };
    let base = plan_phrases(&inputs, &opts);

    // Default None/empty override is a no-op
    let mut noop = base.clone();
    apply_external_override(&mut noop, &ExternalProsodyOverride::default());
    assert_eq!(noop.gestures.len(), base.gestures.len());

    // 12-ch vowel spline (LipProt on ɤ at idx 1) + onset spline (TtX on t at idx 0) + stop-only abd scale
    let mut ov_plan = base.clone();
    let ov = ExternalProsodyOverride {
        seg_splines: Some(vec![
            ExternalSegSpline {
                seg_idx: 0,
                d_on: [0.0; 8], d_mid: [0.0; 8], d_off: [0.0; 8],
                d_on_ext: Some([-0.35, 0.25, 0.0, -0.25]),
                d_mid_ext: Some([-0.35, 0.25, 0.0, -0.25]),
                d_off_ext: Some([-0.35, 0.25, 0.0, -0.25]),
                allow_consonant: true,
            },
            ExternalSegSpline {
                seg_idx: 1,
                d_on: [0.0; 8], d_mid: [0.0; 8], d_off: [0.0; 8],
                d_on_ext: Some([-0.36, 0.0, 0.0, 0.0]),
                d_mid_ext: Some([-0.36, 0.0, 0.0, 0.0]),
                d_off_ext: Some([-0.36, 0.0, 0.0, 0.0]),
                allow_consonant: false,
            },
        ]),
        unaspirated_abd_scale: Some(0.46),
        breath_spans: Some(vec![[0.10, 0.24, 1.22], [0.35, 0.50, 0.84]]),
        ..Default::default()
    };
    apply_external_override(&mut ov_plan, &ov);

    let brs: Vec<f64> = ov_plan.gestures.iter()
        .filter(|g| g.label_str() == "stress-breath")
        .filter_map(|g| g.targets.get(ControlKey::BREATH))
        .collect();
    assert_eq!(brs.len(), 2, "expected 2 custom breath_spans replacing stress-breath: {:?}", brs);
    assert!((brs[0] - 1.22).abs() < 1e-6 && (brs[1] - 0.84).abs() < 1e-6);

    let base_e_lp = base.gestures.iter().find(|g| g.label_str() == "ɤ").unwrap().targets.get(ArticKey::LipProt).unwrap();
    let ov_e_lp = ov_plan.gestures.iter().find(|g| g.label_str() == "ɤ").unwrap().targets.get(ArticKey::LipProt).unwrap();
    assert!(ov_e_lp < base_e_lp - 0.20, "expected LipProt unrounding on ɤ: base={base_e_lp} ov={ov_e_lp}");

    // Unaspirated stop (seg 0) abduction scaled (~0.22 * 0.46 ≈ 0.101), while affricate (seg 2) & aspirated stop (seg 4) stay intact
    let asps: Vec<f64> = ov_plan.gestures.iter()
        .filter(|g| g.label_str() == "aspiration")
        .filter_map(|g| g.targets.get(ControlKey::ABDUCTION))
        .collect();
    assert_eq!(asps.len(), 3);
    assert!((asps[0] - 0.22 * 0.46).abs() < 1e-3, "unaspirated stop abd should scale: {:?}", asps);
    assert!(asps[1] >= 0.35, "affricate_folds abduction must remain >= 0.35: {:?}", asps);
    assert!((asps[2] - 0.28).abs() < 1e-3, "aspirated stop abduction must remain untouched at 0.28: {:?}", asps);
}

#[test]
fn chcf0002_head_src_and_multiplicative_breath_preserve_declination_and_stability() {
    let (model, g2p) = load_model_and_g2p();
    assert!(model.has_src(), "expected UTMOST-trained CHCF0002 model to carry head_src (flags & 4)");

    let phrases = g2p.to_phrases("The birch canoe slid on the smooth planks.");
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let mut plan = plan_phrases(
        &inputs,
        &PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(84.5), rate: Some(0.91), english_speech: true, ..Default::default() },
    );
    let mut cfg_br = ProsodyConfig::default();
    cfg_br.a_br = 0.55;
    let applied = model.apply_english_prosody(&phrases, &mut plan, false, 84.5, false, &cfg_br);
    assert!(applied);
    assert!(!plan.src_spans.is_empty(), "expected head_src to emit per-syllable src_spans");
    assert!(
        plan.gestures.iter().any(|g| g.label_str() == "stress-breath"),
        "multiplicative breath_mul_spans must preserve English stress-breath & declination"
    );
    assert!(
        plan.gestures.iter().any(|g| g.label_str() == "neural-breath"),
        "expected multiplicative head_br to emit neural-breath gestures"
    );

    for &fs in &[16_000.0, 48_000.0] {
        let mut voice = HumanVoice::new(fs, BODY_MALE, chimera::voice::human_voice::oversample_for(fs));
        voice.set_spoken_english(true);
        voice.schedule(&plan.gestures);
        voice.set_src_spans(&plan.src_spans);
        let n = (fs * (plan.end + 0.15)) as usize;
        let mut out = vec![0.0f32; n];
        voice.render(&mut out);
        assert!(out.iter().all(|s| s.is_finite()), "NaN/Inf with head_src at fs={fs}");
        let peak = out.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak > 0.01 && peak < 2.5, "unexpected peak {peak} at fs={fs}");
    }
}

#[test]
fn chcf0002_chcv0001_cavity_loads_holds_at_16khz_and_bypasses_when_spoken_off() {
    let (model, g2p) = load_model_and_g2p();
    assert!(model.has_cavity(), "expected CHCF0002 model to carry CHCV0001 cavity weights (flags & 8)");
    let cav = model.cavity().expect("cavity weights");
    assert!(cav.as_bytes().starts_with(chimera::voice::cavity::CAVITY_MAGIC));

    // 1. When set_spoken_english(false), cavity weights must be a 100% bit-identical no-op (singing/creatures safe!)
    let mut off_none = HumanVoice::new(48_000.0, BODY_MALE, 2);
    let mut off_cav = HumanVoice::new(48_000.0, BODY_MALE, 2);
    off_cav.set_cavity_weights(Some(cav.clone()));
    off_none.set_spoken_english(false);
    off_cav.set_spoken_english(false);
    let mut y_none = vec![0.0f32; 4800];
    let mut y_cav = vec![0.0f32; 4800];
    off_none.set_gate(1.0);
    off_cav.set_gate(1.0);
    off_none.render(&mut y_none);
    off_cav.render(&mut y_cav);
    assert_eq!(y_none, y_cav, "cavity must remain bit-identical no-op when spoken_english is false");

    // 2. When set_spoken_english(true), cavity is block-size invariant and finite at 16 kHz & 48 kHz
    let phrases = g2p.to_phrases("The birch canoe slid on the smooth planks.");
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let mut plan = plan_phrases(
        &inputs,
        &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(168.0), rate: Some(1.02), english_speech: true, ..Default::default() },
    );
    model.apply_english_prosody(&phrases, &mut plan, true, 168.0, false, &ProsodyConfig::default());

    for &fs in &[16_000.0, 48_000.0] {
        let os = chimera::voice::human_voice::oversample_for(fs);
        let n = (fs * 0.45) as usize;
        let mut v_big = HumanVoice::new(fs, BODY_FEMALE, os);
        let mut v_small = HumanVoice::new(fs, BODY_FEMALE, os);
        for v in [&mut v_big, &mut v_small] {
            v.set_spoken_english(true);
            v.set_cavity_weights(Some(cav.clone()));
            v.schedule(&plan.gestures);
            v.set_src_spans(&plan.src_spans);
        }
        let mut out_big = vec![0.0f32; n];
        v_big.render(&mut out_big);
        let mut out_small = vec![0.0f32; n];
        for ch in out_small.chunks_mut(73) {
            v_small.render(ch);
        }
        assert_eq!(out_big, out_small, "cavity must be bit-identical across render block sizes at fs={fs}");
        assert!(out_big.iter().all(|s| s.is_finite()), "NaN/Inf with cavity at fs={fs}");
        let peak = out_big.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(peak > 0.01 && peak < 2.5, "unexpected cavity peak {peak} at fs={fs}");
    }
}
