use std::io::Read;
use std::path::Path;

use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE, BodyMix};
use chimera::control::score::ControlKey;
use chimera::phonetics::conformer::{
    encode_english_phrases, encode_english_semantic_features, ConformerModel, ProsodyConfig,
};
use chimera::phonetics::english::{EnglishG2P, Phrase};
use chimera::phonetics::pos_tagger::{self, Pos};
use chimera::phonetics::Plan;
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
    let chcf = load_gzip("web/public/data/prosody-en.chcf.gz");
    let model = ConformerModel::from_bytes(&chcf).expect("parse CHCF0001");
    let dict = String::from_utf8(load_gzip("web/public/data/cmudict.txt.gz")).expect("utf8 dict");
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

    let ratio = zm_plan.end / base_plan.end;
    if model.has_full_prosody() {
        // CHCF0004 (`flags & 16`) unlocks ALL-segment neural timing (vowels + consonants) within safe physical bounds.
        assert!(
            (0.75..=1.35).contains(&ratio),
            "full-prosody timing ratio out of range: base={} zm={} ratio={ratio:.4}",
            base_plan.end,
            zm_plan.end
        );
        let mut n_changed = 0usize;
        for (bs, zs) in base_plan.segments.iter().zip(zm_plan.segments.iter()) {
            let bd = (bs.t1 - bs.t0).max(1e-6);
            let zd = (zs.t1 - zs.t0).max(1e-6);
            let sc = zd / bd;
            assert!(zd >= 0.025, "segment {} collapsed below physical floor: {zd:.5}", bs.ipa);
            assert!((0.45..=2.05).contains(&sc), "segment {} scale out of range: {sc:.4}", bs.ipa);
            if (sc - 1.0).abs() > 0.015 {
                n_changed += 1;
            }
        }
        assert!(n_changed >= 3, "expected full-prosody timing to modulate segments (changed={n_changed})");
    } else {
        // Legacy CHCF0002: total utterance length stays nearly identical (~1.000x, within ±3%)
        assert!(
            (0.97..=1.03).contains(&ratio),
            "zero-mean vowel timing must preserve total length: base={} zm={} ratio={ratio:.4}",
            base_plan.end,
            zm_plan.end
        );

        // Consonants keep exact 1.000x duration; vowels vary smoothly inside [0.71, 1.37]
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
    }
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
fn chcf0002_chcv0002_cavity_loads_holds_at_16khz_and_bypasses_when_spoken_off() {
    let (model, g2p) = load_model_and_g2p();
    assert!(model.has_cavity(), "expected CHCF0002 model to carry CHCV0002 cavity weights (flags & 8)");
    let cav = model.cavity().expect("cavity weights");
    assert!(
        cav.raw_magic() == chimera::voice::cavity::CAVITY_MAGIC
            || cav.raw_magic() == chimera::voice::cavity::CAVITY_MAGIC_V3
            || cav.raw_magic() == chimera::voice::cavity::CAVITY_MAGIC_V4
            || cav.raw_magic() == chimera::voice::cavity::CAVITY_MAGIC_V5
            || cav.raw_magic() == chimera::voice::cavity::CAVITY_MAGIC_V6
            || cav.raw_magic() == chimera::voice::cavity::CAVITY_MAGIC_V7
            || cav.raw_magic() == chimera::voice::cavity::CAVITY_MAGIC_V8
    );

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
        let mut v_big = HumanVoice::new(fs, BODY_FEMALE, os);
        let mut v_small = HumanVoice::new(fs, BODY_FEMALE, os);
        for v in [&mut v_big, &mut v_small] {
            v.set_spoken_english(true);
            v.set_cavity_weights(Some(cav.clone()));
            v.schedule(&plan.gestures);
            v.set_src_spans(&plan.src_spans);
        }
        let n = (fs * 0.45) as usize + v_big.cavity_latency_samples();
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

#[test]
fn chcf0005_semantic_features_and_latent_brain_roundtrip_and_determinism() {
    let (real, g2p) = load_model_and_g2p();
    assert!(
        real.has_prosody_v5(),
        "shipped CHCF0005 (flags & 32) must load ProsodyBrainV5"
    );

    let sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "The dog ran home and the cat sat down.",
    ];
    let mut encoded = Vec::new();
    for text in sentences {
        let (phrases, plan) = english_utterance(&g2p, text);
        let (cat, cont, _) = encode_english_phrases(&phrases, &plan, false);
        let sem = encode_english_semantic_features(&phrases, &plan);
        assert_eq!(sem.len(), cat.len(), "semantic rows must align with cat for {text:?}");
        assert_eq!(sem.len(), cont.len(), "semantic rows must align with cont for {text:?}");
        assert!(!sem.is_empty(), "expected encoded segments for {text:?}");
        assert_semantic_spec(&phrases, &plan, &sem, text);
        encoded.push((cat, cont, sem));
    }

    let legacy = ConformerModel::from_bytes(&synth_chcf(4)).expect("parse synthetic CHCF0002");
    assert!(!legacy.has_prosody_v5());
    assert!(legacy.has_src(), "fixture keeps head_src so the bypass can be compared");

    let v5 = ConformerModel::from_bytes(&synth_chcf(4 | 32)).expect("parse synthetic CHCF0005");
    assert!(v5.has_prosody_v5());
    assert!(v5.has_src());
    assert!(!v5.has_7ch(), "fixture leaves head_art4_extra absent");
    assert!(!v5.has_full_prosody(), "flags & 16 stays independent of flags & 32");

    let (cat_a, cont_a, sem_a) = &encoded[0];
    let (cat_b, cont_b, sem_b) = &encoded[1];

    let (once, ex_once, src_once) = v5.predict_encoded_all_v5(cat_a, cont_a, Some(sem_a));
    let (twice, ex_twice, src_twice) = v5.predict_encoded_all_v5(cat_a, cont_a, Some(sem_a));
    assert_eq!(once, twice, "same sentence must reproduce the style sample");
    assert_eq!(ex_once, ex_twice);
    assert_eq!(src_once, src_twice);
    assert!(once.iter().all(|r| r.iter().all(|v| v.is_finite())));

    let (other, _, src_other) = v5.predict_encoded_all_v5(cat_b, cont_b, Some(sem_b));
    assert_ne!(
        once[0][0], other[0][0],
        "different sentences must draw a distinct style latent (f0_on)"
    );
    // Encoder weights are zero, so every frame's articulator/source row is the shared-head
    // bias. A leak from the style latent would move these with the sentence.
    let art0 = &once[0][5..17];
    assert!(
        once.iter().chain(other.iter()).all(|r| &r[5..17] == art0),
        "ProsodyBrainV5 must not move head_art when the sentence hash changes"
    );
    let src0 = src_once.as_ref().expect("head_src")[0];
    assert!(
        src_once.as_ref().unwrap().iter().chain(src_other.as_ref().unwrap().iter()).all(|s| *s == src0),
        "ProsodyBrainV5 must not move head_src"
    );

    let (base, _, src_base) = legacy.predict_encoded_all(cat_a, cont_a);
    assert_eq!(art_cols(&once), art_cols(&base), "head_art stays on the shared encoder hidden");
    assert_eq!(src_once, src_base, "head_src stays on the shared encoder hidden");
    assert_ne!(once[0][0], base[0][0], "v5 must replace base f0");
    assert!(base.iter().all(|r| r[0] == 0.0 && r[3] == 0.0 && r[4] == 0.0));

    // sem participates in the style hash. Zero semantic rows are a different sentence id.
    let (no_sem, _, src_no_sem) = v5.predict_encoded_all(cat_a, cont_a);
    assert_ne!(once[0][0], no_sem[0][0], "semantic features must change the z draw");
    assert_eq!(art_cols(&once), art_cols(&no_sem));
    assert_eq!(src_once, src_no_sem);
    let (no_sem_again, _, _) = v5.predict_encoded_all_v5(cat_a, cont_a, None);
    assert_eq!(no_sem, no_sem_again, "predict_encoded_all is predict_encoded_all_v5(..., None)");
}

#[test]
fn prosody_v5_holds_final_f0_and_never_bleeds_breath_across_pauses() {
    let v5 = ConformerModel::from_bytes(&synth_chcf(4 | 32)).expect("load v5");
    let g2p = EnglishG2P::new();
    // Multi-phrase utterance with a comma pause between two phrases:
    let (phrases, mut plan) = english_utterance(&g2p, "Boards will warp, unless kept dry.");
    assert!(phrases.len() >= 2, "expected multi-phrase utterance");
    let applied = v5.apply_english_prosody(&phrases, &mut plan, false, 84.5, false, &ProsodyConfig::default());
    assert!(applied);

    // 1) Final F0 hold knot must extend well past plan.end so score.blend(F0) never snaps back up.
    let f0_knots: Vec<(f64, f64)> = plan
        .gestures
        .iter()
        .filter(|g| g.label_str() == "ctrl-f0")
        .filter_map(|g| g.targets.get(ControlKey::F0).map(|v| (g.t0, v)))
        .collect();
    assert!(f0_knots.len() >= 3);
    let last = *f0_knots.last().unwrap();
    let prev = f0_knots[f0_knots.len() - 2];
    assert!(last.0 >= plan.end + 0.25, "final ctrl-f0 knot must hold past plan.end: {last:?} vs {}", plan.end);
    assert!((last.1 - prev.1).abs() < 1e-6, "final hold knot must match last contour pitch: {prev:?} vs {last:?}");

    // 2) No single neural-breath gesture may span past the first phrase's end into the pause.
    let p0_end = plan
        .segments
        .iter()
        .take(phrases[0].segments.len())
        .map(|s| s.t1)
        .fold(0.0f64, f64::max);
    for g in &plan.gestures {
        if g.label_str() == "neural-breath" && g.t0 < p0_end {
            assert!(
                g.t1 <= p0_end + 0.05,
                "first-phrase neural-breath bled into inter-phrase pause: [{:.3}..{:.3}] vs p0_end={:.3}",
                g.t0,
                g.t1,
                p0_end
            );
        }
    }
}

fn art_cols(rows: &[[f32; 17]]) -> Vec<[f32; 12]> {
    rows.iter().map(|r| r[5..17].try_into().unwrap()).collect()
}

fn english_utterance(g2p: &EnglishG2P, text: &str) -> (Vec<Phrase>, Plan) {
    let phrases = g2p.to_phrases(text);
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput {
            segments: p.segments.clone(),
            intonation: Some(p.intonation),
            pause: Some(p.pause),
        })
        .collect();
    let plan = plan_phrases(
        &inputs,
        &PlanOptions {
            body: BodyMix::MALE,
            t0: 0.05,
            f0: Some(84.5),
            rate: Some(1.18),
            english_speech: true,
            ..Default::default()
        },
    );
    (phrases, plan)
}

fn assert_semantic_spec(phrases: &[Phrase], plan: &Plan, sem: &[[f32; 8]], text: &str) {
    let rows = align_encoded(phrases, plan);
    assert_eq!(rows.len(), sem.len(), "oracle walk drifted from the encoder for {text:?}");

    let mut saw_pivot = false;
    let mut saw_post = false;
    let mut saw_final = false;
    let mut saw_not_final = false;
    let mut saw_modifier = false;
    let mut cursor = 0usize;
    for (pi, ph) in phrases.iter().enumerate() {
        if cursor >= rows.len() || rows[cursor].phrase_id != pi {
            continue;
        }
        let words: Vec<String> = ph.words.iter().map(|w| w.to_lowercase()).collect();
        let refs: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
        let tags: Vec<Pos> = if refs.is_empty() { Vec::new() } else { pos_tagger::tag_sentence(&refs) };
        let n = rows[cursor..].iter().take_while(|r| r.phrase_id == pi).count();
        let phrase = &rows[cursor..cursor + n];
        cursor += n;
        if phrase.is_empty() {
            continue;
        }
        let n_words = phrase.last().unwrap().wi + 1;
        assert_eq!(words.len(), n_words, "word list must match word groups in {text:?}: {words:?} tags={tags:?}");

        let content: Vec<bool> = (0..n_words).map(|w| tags.get(w).copied().is_some_and(is_content_pos)).collect();
        let mut remaining = vec![0u32; n_words];
        let mut acc = 0u32;
        for w in (0..n_words).rev() {
            if content[w] {
                acc += 1;
            }
            remaining[w] = acc;
        }
        let mut pivot = vec![false; n_words];
        let mut modifier = vec![0.0f32; n_words];
        for w in 0..n_words {
            let Some(curr) = tags.get(w).copied() else { continue };
            let next = tags.get(w + 1).copied();
            if let Some(nxt) = next {
                let function_starter = matches!(nxt, Pos::Adp | Pos::Conj | Pos::Aux);
                let np_vp = matches!(curr, Pos::Noun | Pos::Pron) && is_lexical_verb(nxt);
                pivot[w] = (content[w] && function_starter) || np_vp;
            }
            let followed = next.is_some_and(|nxt| matches!(nxt, Pos::Noun | Pos::Adj) || is_lexical_verb(nxt));
            if matches!(curr, Pos::Adj | Pos::Adv) && followed {
                modifier[w] = 1.0;
            } else if (curr == Pos::Noun || is_lexical_verb(curr))
                && w > 0
                && tags.get(w - 1).copied().is_some_and(|p| matches!(p, Pos::Adj | Pos::Adv))
            {
                modifier[w] = 0.5;
            }
        }
        let mut nuclear: Option<usize> = None;
        for (j, row) in phrase.iter().enumerate() {
            if content[row.wi] && row.is_vowel && row.stress == 1 && row.pitch_role != 4 {
                nuclear = Some(j);
            }
        }
        let denom = (n_words - 1).max(1) as f32;
        for (j, row) in phrase.iter().enumerate() {
            let s = sem[cursor - n + j];
            let w = row.wi;
            let expect_content = if content[w] { 1.0 } else { 0.0 };
            let salience = if content[w] {
                ((words[w].len() as f32 - 3.0).clamp(0.0, 8.0)) / 8.0
            } else {
                0.0
            };
            assert_eq!(s[0], expect_content, "{text:?} seg {j} word {} content", words[w]);
            assert_eq!(s[1], salience, "{text:?} seg {j} word {} salience", words[w]);
            assert_eq!(s[2], if pivot[w] { 1.0 } else { 0.0 }, "{text:?} word {} pivot tags={tags:?}", words[w]);
            let post = if nuclear.is_some_and(|nuc| j > nuc) { 1.0 } else { 0.0 };
            assert_eq!(s[3], post, "{text:?} seg {j} ({}) post-nuclear", row.ipa);
            assert_eq!(s[4], ((remaining[w] as f32) / 6.0).min(1.0), "{text:?} content-words-left");
            assert_eq!(s[5], (w as f32) / denom, "{text:?} word-idx");
            let final_word = if w + 1 == n_words { 1.0 } else { 0.0 };
            assert_eq!(s[6], final_word, "{text:?} phrase-final {}", words[w]);
            assert_eq!(s[7], modifier[w], "{text:?} modifier {}", words[w]);
            saw_pivot |= pivot[w];
            saw_post |= post == 1.0;
            if final_word == 1.0 {
                saw_final = true;
            } else {
                saw_not_final = true;
            }
            saw_modifier |= modifier[w] == 1.0;
        }
        if let Some(nuc) = nuclear {
            assert_eq!(sem[cursor - n + nuc][3], 0.0, "the nuclear vowel itself is not post-nuclear");
            assert!(nuc + 1 < phrase.len(), "{text:?} needs a segment after the nuclear vowel, tags={tags:?}");
        }
    }
    assert_eq!(cursor, rows.len());
    assert!(saw_pivot, "clause pivot never fired for {text:?}");
    assert!(saw_post, "post-nuclear flag never fired for {text:?}");
    assert!(saw_final && saw_not_final, "phrase-final flag must be true on the last word only ({text:?})");
    if text.contains("lazy") {
        assert!(saw_modifier, "expected an Adj/Adv modifier head in {text:?}");
    }
}

struct EncRow {
    phrase_id: usize,
    wi: usize,
    ipa: String,
    is_vowel: bool,
    stress: u8,
    pitch_role: u8,
}

fn align_encoded(phrases: &[Phrase], plan: &Plan) -> Vec<EncRow> {
    let segs_c = &plan.segments;
    let mut out = Vec::new();
    let mut si = 0usize;
    for (pi, ph) in phrases.iter().enumerate() {
        let mut wi = 0usize;
        for s in &ph.segments {
            if si >= segs_c.len() {
                break;
            }
            let diph = si + 1 < segs_c.len() && is_diph_ipa(&s.ipa);
            let base = strip_diacritics(&s.ipa);
            out.push(EncRow {
                phrase_id: pi,
                wi,
                ipa: s.ipa.clone(),
                is_vowel: is_vowel_base(&base),
                stress: s.stress.unwrap_or(0),
                pitch_role: s.pitch_role,
            });
            if s.word_end.unwrap_or(false) {
                wi += 1;
            }
            si += if diph { 2 } else { 1 };
        }
    }
    out
}

fn is_lexical_verb(p: Pos) -> bool {
    matches!(p, Pos::VerbBase | Pos::VerbPast | Pos::Verb3sg | Pos::VerbIng)
}

fn is_content_pos(p: Pos) -> bool {
    matches!(p, Pos::Noun | Pos::Adj | Pos::Adv | Pos::Num) || is_lexical_verb(p)
}

fn is_diph_ipa(ipa: &str) -> bool {
    let mut chars = ipa.chars();
    let Some(c0) = chars.next() else { return false };
    let Some(c1) = chars.next() else { return false };
    matches!((c0, c1), ('a', 'ɪ') | ('a', 'ʊ') | ('ɔ', 'ɪ') | ('e', 'ɪ') | ('o', 'ʊ'))
}

fn strip_diacritics(ipa: &str) -> String {
    ipa.chars()
        .filter(|&c| !matches!(c, '\u{0318}' | '\u{0319}' | '\u{031d}' | '\u{031e}' | '\u{031f}' | '\u{0320}'))
        .collect()
}

fn is_vowel_base(base: &str) -> bool {
    base.chars().next().is_some_and(|c| {
        matches!(
            c,
            'i' | 'ɪ' | 'e' | 'ɛ' | 'æ' | 'a' | 'ɑ' | 'ɒ' | 'ɔ' | 'o' | 'ʊ' | 'u' | 'ʌ' | 'ə' | 'ɚ' | 'ɝ' | 'ɨ' | 'ɐ'
        )
    })
}

fn synth_chcf(flags: u32) -> Vec<u8> {
    let d = 8usize;
    let mut buf = Vec::new();
    buf.extend_from_slice(b"CHCF0002");
    push_u32(&mut buf, d as u32);
    push_u32(&mut buf, 0);
    push_u32(&mut buf, 1);
    push_u32(&mut buf, 7);
    for _ in 0..6 {
        push_u32(&mut buf, 1);
    }
    push_fmat_zero(&mut buf, 1, 32);
    push_fmat_zero(&mut buf, 1, 12);
    push_fmat_zero(&mut buf, 1, 12);
    push_fmat_zero(&mut buf, 1, 8);
    push_fmat_zero(&mut buf, 1, 12);
    push_fmat_zero(&mut buf, 1, 20);
    push_linear_zero(&mut buf, d, 120);
    push_ln(&mut buf, d, 1.0, 0.0);
    let hid = d / 2;
    for _ in 0..4 {
        push_gru_zero(&mut buf, d, hid);
    }
    push_ln(&mut buf, d, 1.0, 0.0);
    push_linear_zero(&mut buf, 128, d);
    push_linear_zero(&mut buf, 3, 128);
    push_linear_zero(&mut buf, 128, d);
    push_linear_zero(&mut buf, 1, 128);
    push_linear_zero(&mut buf, 64, d);
    push_linear_zero(&mut buf, 1, 64);
    // head_art reads hidden dim 0, so a non-zero h_pros would move it. Bias keeps hs=0 audible.
    push_linear(&mut buf, 128, d, |r, c| if r == 0 && c == 0 { 1i8 } else { 0 }, |_| 0.0);
    push_linear(&mut buf, 12, 128, |_, c| if c == 0 { 1i8 } else { 0 }, |_| 0.8);
    push_u32(&mut buf, flags);
    if flags & 4 != 0 {
        push_linear(&mut buf, 64, d, |r, c| if r == 0 && c == 0 { 1i8 } else { 0 }, |_| 0.0);
        push_linear(&mut buf, 3, 64, |_, c| if c == 0 { 1i8 } else { 0 }, |_| 0.4);
    }
    if flags & 32 != 0 {
        push_u32(&mut buf, 8);
        push_u32(&mut buf, 8);
        push_linear_zero(&mut buf, d, d + 8);
        push_ln(&mut buf, d, 1.0, 0.0);
        push_linear_zero(&mut buf, 64, d);
        push_linear_zero(&mut buf, 16, 64);
        push_linear(&mut buf, d, 8, |r, c| if r == c { 1i8 } else { 0 }, |_| 0.0);
        push_gru_zero(&mut buf, d, hid);
        push_gru_zero(&mut buf, d, hid);
        push_ln(&mut buf, d, 1.0, 0.0);
        push_linear(&mut buf, 128, d, |r, c| if r == 0 && c == 0 { 1i8 } else { 0 }, |_| 0.0);
        push_linear(&mut buf, 3, 128, |r, c| if r == 0 && c == 0 { 1i8 } else { 0 }, |_| 0.0);
        push_linear_zero(&mut buf, 128, d);
        push_linear_zero(&mut buf, 1, 128);
        push_linear_zero(&mut buf, 64, d);
        push_linear_zero(&mut buf, 1, 64);
    }
    buf
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_fmat_zero(buf: &mut Vec<u8>, rows: usize, cols: usize) {
    for _ in 0..(rows * cols) {
        push_f32(buf, 0.0);
    }
}
fn push_qmat(buf: &mut Vec<u8>, rows: usize, cols: usize, mut w: impl FnMut(usize, usize) -> i8) {
    for _ in 0..rows {
        push_f32(buf, 1.0);
    }
    for r in 0..rows {
        for c in 0..cols {
            buf.push(w(r, c) as u8);
        }
    }
}
fn push_linear(
    buf: &mut Vec<u8>,
    out_dim: usize,
    in_dim: usize,
    w: impl FnMut(usize, usize) -> i8,
    mut bias: impl FnMut(usize) -> f32,
) {
    push_qmat(buf, out_dim, in_dim, w);
    for r in 0..out_dim {
        push_f32(buf, bias(r));
    }
}
fn push_linear_zero(buf: &mut Vec<u8>, out_dim: usize, in_dim: usize) {
    push_linear(buf, out_dim, in_dim, |_, _| 0, |_| 0.0);
}
fn push_ln(buf: &mut Vec<u8>, dim: usize, w: f32, b: f32) {
    for _ in 0..dim {
        push_f32(buf, w);
    }
    for _ in 0..dim {
        push_f32(buf, b);
    }
}
fn push_gru_zero(buf: &mut Vec<u8>, in_dim: usize, hid: usize) {
    push_qmat(buf, 3 * hid, in_dim, |_, _| 0);
    push_qmat(buf, 3 * hid, hid, |_, _| 0);
    for _ in 0..(6 * hid) {
        push_f32(buf, 0.0);
    }
}

#[test]
fn chcf0002_probe_and_split_load_match_full_load_bit_for_bit() {
    use chimera::phonetics::conformer::CavitySpanProbe;

    let raw = load_gzip("web/public/data/prosody-en.chcf.gz");
    let full = ConformerModel::from_bytes(&raw).expect("full parse");
    let off = full.cavity_offset();
    let len = full.cavity_len();
    assert!(off > 0 && len > 0);
    assert_eq!(full.cavity().unwrap().raw_len(), len);

    // Probe must report NeedMore when truncated before the cavity header, and exact Cavity once reached.
    assert_eq!(ConformerModel::probe_cavity_span(&raw[..off - 1]), CavitySpanProbe::NeedMore);
    assert_eq!(ConformerModel::probe_cavity_span(&raw[..off]), CavitySpanProbe::Cavity { offset: off, len });
    assert_eq!(ConformerModel::probe_cavity_span(&raw), CavitySpanProbe::Cavity { offset: off, len });

    let split = ConformerModel::from_bytes_split(&raw[..off], len, &raw[off + len..]).expect("split parse");
    assert!(!split.has_cavity(), "split load must skip cavity weights");
    assert_eq!(split.cavity_offset(), off);
    assert_eq!(split.cavity_len(), len);
    assert_eq!(split.has_prosody_v5(), full.has_prosody_v5());

    // Planning output (gestures + src_spans + cavity_spans) must be 100% bit-identical.
    let dict = String::from_utf8(load_gzip("web/public/data/cmudict.txt.gz")).expect("utf8 dict");
    let mut g2p = EnglishG2P::new();
    g2p.load_dict(&dict);
    let phrases = g2p.to_phrases("The morning light fell softly across the wooden desk.");
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let base_plan = plan_phrases(
        &inputs,
        &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(210.0), rate: Some(1.02), english_speech: true, ..Default::default() },
    );
    let cfg = ProsodyConfig::default();
    let mut p_full = base_plan.clone();
    let mut p_split = base_plan;
    assert!(full.apply_english_prosody(&phrases, &mut p_full, true, 210.0, false, &cfg));
    assert!(split.apply_english_prosody(&phrases, &mut p_split, true, 210.0, false, &cfg));
    assert_eq!(p_full.gestures.len(), p_split.gestures.len());
    assert_eq!(p_full.src_spans, p_split.src_spans);
    assert_eq!(p_full.cavity_spans, p_split.cavity_spans);
    for (a, b) in p_full.gestures.iter().zip(p_split.gestures.iter()) {
        assert_eq!(a.t0.to_bits(), b.t0.to_bits());
        assert_eq!(a.t1.to_bits(), b.t1.to_bits());
        for k in 0..a.targets.0.len() {
            assert_eq!(a.targets.0[k].to_bits(), b.targets.0[k].to_bits());
        }
    }
}

#[test]
fn cavity_enabled_toggle_is_bit_identical_to_clearing_and_reloading_weights() {
    let (model, _) = load_model_and_g2p();
    let cav = model.cavity().expect("cavity weights");
    for (body, fs) in [(BODY_FEMALE, 48_000.0), (BODY_MALE, 48_000.0), (BODY_FEMALE, 16_000.0)] {
        let mut v_none = HumanVoice::new(fs, body, 2);
        v_none.set_spoken_english(true);
        v_none.set_gate(1.0);

        let mut v_bypass = HumanVoice::new(fs, body, 2);
        v_bypass.set_cavity_weights(Some(cav.clone()));
        v_bypass.set_cavity_enabled(false);
        v_bypass.set_spoken_english(true);
        v_bypass.set_gate(1.0);

        let mut y_none = vec![0.0f32; 2400];
        let mut y_bypass = vec![0.0f32; 2400];
        v_none.render(&mut y_none);
        v_bypass.render(&mut y_bypass);
        assert_eq!(y_none, y_bypass, "cavity_enabled=false must match no-cavity bit-for-bit (fs={fs})");
        assert!(!v_bypass.has_noncausal_cavity());
        assert_eq!(v_bypass.cavity_latency_samples(), 0);
    }
}

#[test]
fn emotion_prosody_config_covers_all_four_emotions_and_scales_continuously() {
    use chimera::phonetics::conformer::EmotionProsodyConfig;
    use chimera::voice::profile::Emotion;

    assert!(EmotionProsodyConfig::for_emotion(Emotion::Neutral).is_none());
    for emo in [Emotion::Happy, Emotion::Angry, Emotion::Sad, Emotion::Surprise] {
        assert!(EmotionProsodyConfig::for_emotion_with_intensity(emo, 0.0).is_none());
        let c05 = EmotionProsodyConfig::for_emotion_with_intensity(emo, 0.5).expect("0.5");
        let c10 = EmotionProsodyConfig::for_emotion_with_intensity(emo, 1.0).expect("1.0");
        let c13 = EmotionProsodyConfig::for_emotion_with_intensity(emo, 1.35).expect("1.35");
        assert!(
            (c05.f0_excursion_scale - 1.0).abs() <= (c10.f0_excursion_scale - 1.0).abs() + 1e-6,
            "{emo:?} excursion should grow with intensity"
        );
        assert!(
            (c10.f0_excursion_scale - 1.0).abs() <= (c13.f0_excursion_scale - 1.0).abs() + 1e-6,
            "{emo:?} excursion should keep growing above 1.0"
        );
    }
    let sad = EmotionProsodyConfig::for_emotion(Emotion::Sad).expect("Sad must have prosody config");
    assert!(sad.f0_excursion_scale < 0.80 && sad.tail_dur_mul > 1.10);
}

#[test]
fn refine_english_phrases_merges_smooth_flat_cuts_and_guards_obstruent_clusters() {
    use chimera::phonetics::conformer::refine_english_phrases_for_neural;
    use chimera::phonetics::Intonation;

    let (_, g2p) = load_model_and_g2p();

    // Short-clause vowel/sonorant flat cuts merge into a single fluid phrase (no 200 ms canoe|slid hole)
    for smooth in [
        "The birch canoe slid on the smooth planks.",
        "A fast window paints the sweet stone.",
        "Her round table sings the dark rope.",
    ] {
        let raw = g2p.to_phrases(smooth);
        let refined = refine_english_phrases_for_neural(&raw);
        assert_eq!(refined.len(), 1, "expected smooth short clause to merge: {smooth:?} -> {refined:?}");
        assert_eq!(refined[0].intonation, Intonation::Statement);
    }

    // Stop/affricate + obstruent/h flat boundaries keep their 40 ms onset lead (prevents badge->batch, road->rote, sheep|catches)
    for guarded in [
        "One short badge teaches the fast cushion.",
        "The thin road hears a loud milk.",
        "Her brown sheep catches the shiny cage.",
    ] {
        let raw = g2p.to_phrases(guarded);
        let refined = refine_english_phrases_for_neural(&raw);
        assert_eq!(refined.len(), raw.len(), "expected stop+obstruent/h flat cut to stay guarded: {guarded:?}");
        assert!(refined.len() >= 2 && refined[0].intonation == Intonation::Flat);
    }

    // Heavy-subject Continuation breaks (>10 words / explicit Continuation) remain untouched
    let heavy = "The water in this well is a source of good health.";
    let raw_h = g2p.to_phrases(heavy);
    let ref_h = refine_english_phrases_for_neural(&raw_h);
    assert_eq!(ref_h.len(), raw_h.len(), "heavy-subject Continuation break must remain intact");
    assert_eq!(ref_h[0].intonation, Intonation::Continuation);
}

#[test]
fn chsm0001_semantic_encoder_modulates_statements_and_unlocks_question_non_f0() {
    use chimera::phonetics::semantic::SemanticModel;
    use std::sync::Arc;

    let (mut model, g2p) = load_model_and_g2p();
    let sem_raw = load_gzip("web/public/data/sem-en.chsm.gz");
    let sem = Arc::new(SemanticModel::from_bytes(&sem_raw).expect("parse CHSM0001"));
    assert_eq!(model.prosody_sem_dim(), 72, "shipped ProsodyBrainV5 must use sem_dim=72");
    model.set_semantic_model(Some(sem));
    assert!(model.has_semantic_model());

    let cfg = ProsodyConfig::default();

    // 1. Statement: semantic encoder changes planned F0/duration deterministically vs no-semantic fallback.
    let stmt = "I didn't say he stole the money, I said he borrowed it.";
    let phrases_s = g2p.to_phrases(stmt);
    let inputs_s: Vec<PhraseInput> = phrases_s
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let base_s = plan_phrases(
        &inputs_s,
        &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(193.0), rate: Some(1.06), english_speech: true, ..Default::default() },
    );
    let mut plan_with_sem = base_s.clone();
    let mut plan_with_sem_2 = base_s.clone();
    assert!(model.apply_english_prosody(&phrases_s, &mut plan_with_sem, true, 193.0, false, &cfg));
    assert!(model.apply_english_prosody(&phrases_s, &mut plan_with_sem_2, true, 193.0, false, &cfg));
    assert_eq!(plan_with_sem.gestures.len(), plan_with_sem_2.gestures.len());
    for (a, b) in plan_with_sem.gestures.iter().zip(plan_with_sem_2.gestures.iter()) {
        assert_eq!(a.t0.to_bits(), b.t0.to_bits(), "CHSM0001 planning must be bit-deterministic");
    }

    // 2. Question: with CHSM0001 attached, non-F0 duration/breath/art/src unlock while preserving rule F0.
    let q = "Wait, are you telling me nobody locked the studio door last night?";
    let phrases_q = g2p.to_phrases(q);
    let inputs_q: Vec<PhraseInput> = phrases_q
        .iter()
        .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
        .collect();
    let base_q = plan_phrases(
        &inputs_q,
        &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(193.0), rate: Some(1.06), english_speech: true, ..Default::default() },
    );
    let mut plan_q = base_q.clone();
    assert!(
        model.apply_english_prosody(&phrases_q, &mut plan_q, true, 193.0, false, &cfg),
        "CHSM0001 must unlock non-F0 prosody/articulation on questions"
    );
    assert!(
        !plan_q.gestures.iter().any(|g| g.label_str() == "ctrl-f0"),
        "question F0 must stay guarded so rising question intonation is preserved"
    );
    assert!(!plan_q.src_spans.is_empty(), "question must receive glottal source dynamics");

    // Without CHSM0001 attached, legacy question guard still holds.
    model.set_semantic_model(None);
    let mut plan_q_legacy = base_q;
    assert!(
        !model.apply_english_prosody(&phrases_q, &mut plan_q_legacy, true, 193.0, false, &cfg),
        "without CHSM0001 attached, legacy question guard must remain active"
    );
}

#[test]
fn chcf0002_flags64_sem_gate_zero_init_identity_and_pause_scope() {
    use chimera::phonetics::semantic::SemanticModel;
    use std::sync::Arc;

    let (mut base, g2p) = load_model_and_g2p();
    let sem_raw = load_gzip("web/public/data/sem-en.chsm.gz");
    let sem = Arc::new(SemanticModel::from_bytes(&sem_raw).expect("parse CHSM0001"));
    base.set_semantic_model(Some(sem.clone()));

    let long_line = "The engineer who designed the new turbine walked across the courtyard before the rain started falling.";
    let phrases = g2p.to_phrases_raw(long_line);
    let sem64_raw = sem.encode_english_phrases_raw(&phrases);
    assert!(!sem64_raw.is_empty());

    let (cat, cont, flat) = chimera::phonetics::conformer::encode_english_phrases(&phrases, &Plan::default(), true);
    assert_eq!(sem64_raw.len(), flat.len(), "raw semantic length must align 1-to-1 with encoded segments");

    // Verify `predict_pause_encoded_with_sem` runs deterministically and active `flags & 64` SemGate modulates HeadPause.
    let p_no_sem = base.predict_pause_encoded(&cat, &cont).expect("base HeadPause");
    let p_with_sem = base.predict_pause_encoded_with_sem(&cat, &cont, Some(&sem64_raw)).expect("sem HeadPause");
    assert_eq!(p_no_sem.len(), flat.len());
    assert!(base.has_sem_gate(), "shipped CHCF0002 must carry flags&64 SemGate");
    let p_with_sem_2 = base.predict_pause_encoded_with_sem(&cat, &cont, Some(&sem64_raw)).expect("sem HeadPause 2");
    assert_eq!(p_with_sem, p_with_sem_2, "SemGate pause prediction must be bit-deterministic");
    assert_ne!(p_no_sem, p_with_sem, "active flags&64 SemGate must modulate HeadPause when CHSM0001 is attached");
}
