//! Tests for physical speaker identity profiles (`VoiceProfile`):
//! - bit-identity when default/empty
//! - stability across all device sample rates (16–96 kHz) even on extreme profiles
//! - block-size invariance
//! - zero heap allocation on `apply_voice_profile` and rendering
//! - acoustic responsiveness (tract lengths move formants, presets diverge cleanly)

use chimera::analysis::lpc::{FormantOpts, estimate_formants};
use chimera::anatomy::human::{ArticKey, ArticPatch, BODY_FEMALE, BODY_MALE, BodyMix};
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::voice::human_voice::{HumanVoice, SourcePatch, oversample_for};
use chimera::voice::profile::{Emotion, VOICE_PROFILE_WASM_LEN, VoiceProfile};

fn render_voiced(voice: &mut HumanVoice, dur_s: f64, block: usize) -> Vec<f32> {
    let segs = tokenize_ipa("ˈɑsɑ");
    let plan = plan_utterance(
        &segs,
        &PlanOptions {
            body: BodyMix::MALE,
            t0: 0.03,
            f0: Some(voice.source.f0),
            english_speech: true,
            ipa_input: true,
            ..Default::default()
        },
    );
    voice.schedule(&plan.gestures);
    let n = (voice.fs_out * dur_s) as usize;
    let mut out = vec![0.0f32; n];
    for chunk in out.chunks_mut(block) {
        voice.render(chunk);
    }
    out
}

#[test]
fn empty_profile_is_bit_identical_to_stock_voice() {
    for &spoken in &[false, true] {
        for body in [BODY_MALE, BODY_FEMALE] {
            let mut a = HumanVoice::new(48000.0, body, 2);
            let mut b = HumanVoice::new(48000.0, body, 2);
            a.set_spoken_english(spoken);
            b.set_spoken_english(spoken);
            b.apply_voice_profile(&VoiceProfile::default());
            let ya = render_voiced(&mut a, 0.35, 128);
            let yb = render_voiced(&mut b, 0.35, 128);
            assert_eq!(ya, yb, "empty VoiceProfile diverged (spoken={spoken}, body={})", body.name);
        }
    }
}

#[test]
fn sculpted_profile_is_block_size_invariant() {
    let prof = VoiceProfile::preset("baritone").expect("baritone preset");
    let mut a = HumanVoice::new(48000.0, BODY_MALE, 2);
    let mut b = HumanVoice::new(48000.0, BODY_MALE, 2);
    a.set_spoken_english(true);
    b.set_spoken_english(true);
    a.apply_voice_profile(&prof);
    b.apply_voice_profile(&prof);
    let ya = render_voiced(&mut a, 0.35, 128);
    let yb = render_voiced(&mut b, 0.35, 17);
    assert_eq!(ya, yb, "VoiceProfile must preserve block-size invariance");
}

#[test]
fn extreme_profiles_hold_at_all_device_sample_rates() {
    let extremes = [
        VoiceProfile {
            pharynx_scale: Some(0.80),
            oral_scale: Some(0.82),
            trachea_scale: Some(0.75),
            nasal_scale: Some(0.75),
            vallecula_scale: Some(2.5),
            sphenoid_scale: Some(2.5),
            nasal_coupling: Some(1.8),
            pharynx_wall_r: Some(0.35),
            oral_wall_r: Some(0.35),
            wall_mass_scale: Some(0.60),
            thermal_loss_scale: Some(2.5),
            lip_radiation: Some(2.4),
            trachea_rad: Some(0.50),
            larynx_offset: Some(1.0),
            epilarynx: Some(1.0),
            root_offset: Some(0.65),
            velum_bias: Some(0.25),
            jaw_offset: Some(0.25),
            lip_prot_offset: Some(0.35),
            f0_hz: Some(320.0),
            pressure: Some(10.0),
            tension: Some(0.85),
            brightness: Some(0.80),
            breathiness: Some(0.35),
            roughness: Some(0.35),
            oq_delta: Some(0.18),
            chink_scale: Some(1.5),
            zipper_wedge_ms: Some(0.06),
            return_fillet_ms: Some(0.02),
            skew2: Some(0.92),
            mucosal_lag: Some(0.08),
            sheen_scale: Some(2.2),
            tail_creak: Some(0.70),
            mucosa_r: Some(0.35),
            mucosa_hz: Some(950.0),
            pharynx_area_scale: Some(1.75),
            oral_area_scale: Some(1.75),
            lip_area_scale: Some(1.85),
            dp_couple: Some(1.50),
            onset_couple: Some(1.50),
            f0_per_cm: Some(1.20),
            oral_area_taper: Some(0.45),
            tb_x_offset: Some(0.45),
            tb_y_offset: Some(0.35),
            fossa_scale: Some(1.60),
            fossa_area_scale: Some(2.00),
            jitter_floor: Some(0.015),
            shimmer_floor: Some(0.12),
            glottal_noise_scale: Some(3.00),
            posterior_gap: Some(0.10),
            source_drift: Some(0.14),
            effort_sharp: Some(1.00),
            effort_oq: Some(-0.70),
            ..Default::default()
        },
        VoiceProfile {
            pharynx_scale: Some(1.25),
            oral_scale: Some(1.22),
            trachea_scale: Some(1.35),
            nasal_scale: Some(1.35),
            vallecula_scale: Some(0.0),
            sphenoid_scale: Some(0.0),
            nasal_coupling: Some(0.35),
            pharynx_wall_r: Some(2.4),
            oral_wall_r: Some(2.4),
            wall_mass_scale: Some(1.60),
            thermal_loss_scale: Some(0.0),
            lip_radiation: Some(0.60),
            trachea_rad: Some(0.0),
            larynx_offset: Some(-1.0),
            epilarynx: Some(0.0),
            root_offset: Some(-0.65),
            velum_bias: Some(0.0),
            jaw_offset: Some(-0.20),
            lip_prot_offset: Some(-0.25),
            f0_hz: Some(62.0),
            pressure: Some(5.2),
            tension: Some(0.15),
            brightness: Some(0.0),
            breathiness: Some(0.0),
            roughness: Some(0.0),
            oq_delta: Some(-0.18),
            chink_scale: Some(0.0),
            zipper_wedge_ms: Some(0.55),
            return_fillet_ms: Some(0.24),
            skew2: Some(0.38),
            mucosal_lag: Some(-0.06),
            sheen_scale: Some(0.0),
            tail_creak: Some(0.0),
            mucosa_r: Some(2.40),
            mucosa_hz: Some(450.0),
            pharynx_area_scale: Some(0.55),
            oral_area_scale: Some(0.55),
            lip_area_scale: Some(0.50),
            dp_couple: Some(0.0),
            onset_couple: Some(0.0),
            f0_per_cm: Some(0.0),
            oral_area_taper: Some(-0.45),
            tb_x_offset: Some(-0.45),
            tb_y_offset: Some(-0.35),
            fossa_scale: Some(0.60),
            fossa_area_scale: Some(0.40),
            jitter_floor: Some(0.0),
            shimmer_floor: Some(0.0),
            glottal_noise_scale: Some(0.20),
            posterior_gap: Some(0.0),
            source_drift: Some(0.0),
            effort_sharp: Some(0.0),
            effort_oq: Some(0.0),
            ..Default::default()
        },
    ];

    for &fs in &[16000.0, 24000.0, 44100.0, 48000.0, 96000.0] {
        let os = oversample_for(fs);
        for (pi, prof) in extremes.iter().enumerate() {
            for body in [BODY_MALE, BODY_FEMALE] {
                let mut v = HumanVoice::new(fs, body, os);
                v.set_spoken_english(true);
                v.apply_voice_profile(prof);
                let y = render_voiced(&mut v, 0.25, 128);
                let mut peak = 0.0f32;
                let mut energy = 0.0f64;
                for &s in &y {
                    assert!(s.is_finite(), "non-finite sample at fs={fs}, extreme={pi}, body={}", body.name);
                    peak = peak.max(s.abs());
                    energy += (s as f64) * (s as f64);
                }
                assert!(peak < 1.5, "clipping/blowup peak={peak} at fs={fs}, extreme={pi}, body={}", body.name);
                assert!(energy > 1e-6, "silent voice at fs={fs}, extreme={pi}, body={}", body.name);
            }
        }
    }
}

#[test]
fn longer_acoustic_tract_lowers_vowel_formants() {
    let measure_f1_f2 = |scale: f64| -> (f64, f64) {
        let mut v = HumanVoice::new(48000.0, BODY_MALE, 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(100.0));
        v.apply_voice_profile(&VoiceProfile {
            pharynx_scale: Some(scale),
            oral_scale: Some(scale),
            ..Default::default()
        });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        let slice: Vec<f64> = out[12000..16000].iter().map(|&x| x as f64).collect();
        let est = estimate_formants(&slice, 48000.0, FormantOpts::default());
        assert!(est.len() >= 2, "expected >=2 formants, got {est:?}");
        (est[0].freq, est[1].freq)
    };
    let (f1_short, f2_short) = measure_f1_f2(0.86);
    let (f1_long, f2_long) = measure_f1_f2(1.16);
    assert!(
        f1_long < f1_short - 30.0 && f2_long < f2_short - 120.0,
        "longer tract should lower F1 & F2: short=({f1_short:.1}, {f2_short:.1}), long=({f1_long:.1}, {f2_long:.1})"
    );
}

#[test]
fn presets_and_wasm_slice_roundtrip() {
    for &name in VoiceProfile::PRESET_NAMES {
        let p = VoiceProfile::preset(name).expect("preset exists");
        let json = serde_json::to_string(&p).expect("serialize");
        let back: VoiceProfile = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(p, back);
    }
    let mut buf = [f64::NAN; VOICE_PROFILE_WASM_LEN];
    buf[0] = 1.12;
    buf[1] = 0.94;
    buf[13] = -0.4;
    buf[30] = 0.55;
    buf[31] = 0.45;
    buf[32] = 0.80;
    buf[33] = 710.0;
    buf[34] = 1.18;
    buf[35] = 0.88;
    buf[36] = 1.10;
    buf[37] = 0.82;
    buf[38] = 0.74;
    buf[39] = 0.52;
    buf[40] = -0.25;
    buf[41] = 0.22;
    buf[42] = -0.18;
    buf[43] = 1.25;
    buf[44] = 0.75;
    buf[45] = 0.006;
    buf[46] = 0.03;
    buf[47] = 1.40;
    buf[48] = 0.04;
    buf[49] = 0.06;
    buf[50] = 0.55;
    buf[51] = -0.35;
    buf[52] = 0.85;
    buf[53] = 0.78;
    buf[54] = 0.50;
    buf[55] = 0.14;
    buf[56] = 0.12;
    buf[63] = -0.09;
    buf[64] = 1.35;
    buf[65] = 3600.0;
    buf[66] = 0.75;
    buf[67] = 0.14;
    buf[74] = -0.11;
    buf[75] = 1.0;
    buf[76] = 0.82;
    buf[77] = 1.18;
    buf[78] = 1.22;
    buf[79] = 1.35;
    buf[80] = 0.78;
    buf[81] = 62.0;
    buf[82] = 0.28;
    buf[83] = 1.32;
    buf[84] = 0.88;
    buf[85] = -0.22;
    buf[86] = 1.65;
    buf[99] = 2150.0;
    buf[100] = 1.45;
    buf[101] = -2.2;
    buf[102] = 165.0;
    buf[103] = 0.72;
    buf[104] = 1.24;
    let p = VoiceProfile::from_wasm_slice(&buf);
    assert_eq!(p.pharynx_scale, Some(1.12));
    assert_eq!(p.oral_scale, Some(0.94));
    assert_eq!(p.larynx_offset, Some(-0.4));
    assert_eq!(p.sheen_scale, Some(0.55));
    assert_eq!(p.tail_creak, Some(0.45));
    assert_eq!(p.mucosa_r, Some(0.80));
    assert_eq!(p.mucosa_hz, Some(710.0));
    assert_eq!(p.pharynx_area_scale, Some(1.18));
    assert_eq!(p.oral_area_scale, Some(0.88));
    assert_eq!(p.lip_area_scale, Some(1.10));
    assert_eq!(p.dp_couple, Some(0.82));
    assert_eq!(p.onset_couple, Some(0.74));
    assert_eq!(p.f0_per_cm, Some(0.52));
    assert_eq!(p.oral_area_taper, Some(-0.25));
    assert_eq!(p.tb_x_offset, Some(0.22));
    assert_eq!(p.tb_y_offset, Some(-0.18));
    assert_eq!(p.fossa_scale, Some(1.25));
    assert_eq!(p.fossa_area_scale, Some(0.75));
    assert_eq!(p.jitter_floor, Some(0.006));
    assert_eq!(p.shimmer_floor, Some(0.03));
    assert_eq!(p.glottal_noise_scale, Some(1.40));
    assert_eq!(p.posterior_gap, Some(0.04));
    assert_eq!(p.source_drift, Some(0.06));
    assert_eq!(p.effort_sharp, Some(0.55));
    assert_eq!(p.effort_oq, Some(-0.35));
    assert_eq!(p.open_aspiration, Some(0.85));
    assert_eq!(p.sheen_band_scale, Some(0.78));
    assert_eq!(p.f0_tilt_couple, Some(0.50));
    assert_eq!(p.return_jitter, Some(0.14));
    assert_eq!(p.tract_cos1, Some(0.12));
    assert_eq!(p.tract_cos8, Some(-0.09));
    assert_eq!(p.lip_baffle, Some(1.35));
    assert_eq!(p.thermal_hz, Some(3600.0));
    assert_eq!(p.open_asp_low, Some(0.75));
    assert_eq!(p.tract_cos9, Some(0.14));
    assert_eq!(p.tract_cos16, Some(-0.11));
    assert_eq!(p.oral_mucosa, Some(1.0));
    assert_eq!(p.teeth_noise_scale, Some(0.82));
    assert_eq!(p.constriction_noise_scale, Some(1.18));
    assert_eq!(p.fossa_asym, Some(1.22));
    assert_eq!(p.trachea_area_scale, Some(1.35));
    assert_eq!(p.open_skew, Some(0.78));
    assert_eq!(p.voice_pole_hz, Some(62.0));
    assert_eq!(p.phrase_rough, Some(0.28));
    assert_eq!(p.artic_zeta, Some(1.32));
    assert_eq!(p.sibilant_band_scale, Some(0.88));
    assert_eq!(p.tail_oq, Some(-0.22));
    assert_eq!(p.oq_dyn, Some(1.65));
    assert_eq!(p.aspiration_hz, Some(2150.0));
    assert_eq!(p.voiced_noise_scale, Some(1.45));
    assert_eq!(p.directivity_db, Some(-2.2));
    assert_eq!(p.chest_freq_hz, Some(165.0));
    assert_eq!(p.sonorant_shade_scale, Some(0.72));
    assert_eq!(p.glottal_slit_scale, Some(1.24));
    assert_eq!(p.oral_wall_r, None);
}

#[test]
fn area_morphology_shifts_formants_while_preserving_consonant_seals() {
    let measure_f1_f2 = |ph_a: f64, or_a: f64, lip_a: f64| -> (f64, f64) {
        let mut v = HumanVoice::new(48000.0, BODY_MALE, 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(105.0));
        v.apply_voice_profile(&VoiceProfile {
            pharynx_area_scale: Some(ph_a),
            oral_area_scale: Some(or_a),
            lip_area_scale: Some(lip_a),
            ..Default::default()
        });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        let slice: Vec<f64> = out[12000..16000].iter().map(|&x| x as f64).collect();
        let est = estimate_formants(&slice, 48000.0, FormantOpts::default());
        assert!(est.len() >= 2, "expected >=2 formants, got {est:?}");
        (est[0].freq, est[1].freq)
    };
    let (f1_wide_ph, f2_wide_ph) = measure_f1_f2(1.45, 0.72, 0.72);
    let (f1_wide_or, f2_wide_or) = measure_f1_f2(0.72, 1.45, 1.45);
    assert!(
        (f1_wide_or - f1_wide_ph).abs() + (f2_wide_or - f2_wide_ph).abs() > 80.0,
        "orthogonal area morphology should shift vowel formants: wide_ph=({f1_wide_ph:.1}, {f2_wide_ph:.1}), wide_or=({f1_wide_or:.1}, {f2_wide_or:.1})"
    );

    // Bilabial stop seal must remain strictly 0.0 even under large positive area expansion.
    let mut v = HumanVoice::new(48000.0, BODY_MALE, 2);
    v.set_spoken_english(true);
    v.apply_voice_profile(&VoiceProfile {
        pharynx_area_scale: Some(1.65),
        oral_area_scale: Some(1.65),
        lip_area_scale: Some(1.75),
        ..Default::default()
    });
    let mut stop = ArticPatch::default();
    stop.set(ArticKey::LipAp, -0.2);
    v.set_articulation(&stop, None);
    v.artic.snap(&stop);
    let x = v.artic.x;
    v.airway.apply(&x, 0.0);
    assert_eq!(v.airway.or_min.last(), Some(&0.0), "snapped bilabial stop minimum area must be 0.0");
    assert_eq!(v.airway.or_areas.last(), Some(&0.0), "snapped bilabial stop section area must be 0.0");
    v.set_gate(1.0);
    let mut blk = [0.0f32; 128];
    v.render(&mut blk);
    let lip_min = *v.airway.or_min.last().expect("oral sections present");
    let lip_area = *v.airway.or_areas.last().expect("oral sections present");
    assert_eq!(lip_min, 0.0, "bilabial stop minimum area must remain sealed at 0.0");
    assert_eq!(lip_area, 0.0, "bilabial stop section area must remain sealed at 0.0");

    // Velar /k/ seal must remain sealed even with strong negative tb_y_offset.
    let mut vk = HumanVoice::new(48000.0, BODY_MALE, 2);
    vk.set_spoken_english(true);
    vk.apply_voice_profile(&VoiceProfile {
        tb_x_offset: Some(-0.35),
        tb_y_offset: Some(-0.35),
        oral_area_taper: Some(0.40),
        ..Default::default()
    });
    let mut k_stop = ArticPatch::default();
    k_stop.set(ArticKey::TbX, 2.8);
    k_stop.set(ArticKey::TbY, 8.6);
    vk.set_articulation(&k_stop, None);
    vk.artic.snap(&k_stop);
    let xk = vk.artic.x;
    vk.airway.apply(&xk, 0.0);
    let velar_min = vk.airway.or_min.iter().copied().fold(f64::INFINITY, f64::min);
    assert_eq!(velar_min, 0.0, "velar stop closure must remain sealed at 0.0");

    // Vowel formants respond cleanly to oral_area_taper + tb_x_offset + fossa_scale.
    let mut v_front = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    v_front.set_spoken_english(true);
    v_front.set_source(&SourcePatch::f0(190.0));
    v_front.apply_voice_profile(&VoiceProfile {
        oral_area_taper: Some(-0.35),
        tb_x_offset: Some(-0.35),
        fossa_scale: Some(0.70),
        ..Default::default()
    });
    v_front.set_gate(1.0);
    let mut out_f = vec![0.0f32; 24000];
    for c in out_f.chunks_mut(128) {
        v_front.render(c);
    }
    let slice_f: Vec<f64> = out_f[12000..16000].iter().map(|&x| x as f64).collect();
    let est_f = estimate_formants(&slice_f, 48000.0, FormantOpts::default());
    assert!(est_f.len() >= 2 && est_f[1].freq > 1100.0, "expected finite shifted formants, got {est_f:?}");
}

#[test]
fn setting_biases_preserve_consonant_constrictions_while_shifting_vowels() {
    let prof = VoiceProfile {
        jaw_offset: Some(0.18),
        lip_prot_offset: Some(0.25),
        tb_x_offset: Some(-0.35),
        tb_y_offset: Some(-0.30),
        ..Default::default()
    };

    // Voiceless alveolar /s/ (tt_y = 9.15, jaw = 0.3, gate = 0.0) must keep baseline oral areas.
    let mut base_s = HumanVoice::new(48000.0, BODY_MALE, 2);
    let mut prof_s = HumanVoice::new(48000.0, BODY_MALE, 2);
    base_s.set_spoken_english(true);
    prof_s.set_spoken_english(true);
    prof_s.apply_voice_profile(&prof);
    let mut s_patch = ArticPatch::default();
    s_patch.set(ArticKey::TtX, 6.4);
    s_patch.set(ArticKey::TtY, 9.15);
    s_patch.set(ArticKey::Jaw, 0.3);
    for v in [&mut base_s, &mut prof_s] {
        v.set_articulation(&s_patch, None);
        v.artic.snap(&s_patch);
        let mut blk = [0.0f32; 128];
        v.render(&mut blk);
    }
    let s_diff = base_s
        .airway
        .or_areas
        .iter()
        .zip(prof_s.airway.or_areas.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(s_diff < 1e-6, "voiceless /s/ airway areas changed under vowel setting bias: max diff={s_diff}");

    // Voiced labiodental /v/ (labiodental = 1.0, lip_ap = 0.06, gate = 1.0) must keep baseline oral areas.
    let mut base_v = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let mut prof_v = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    base_v.set_spoken_english(true);
    prof_v.set_spoken_english(true);
    prof_v.apply_voice_profile(&prof);
    let mut v_patch = ArticPatch::default();
    v_patch.set(ArticKey::Labiodental, 1.0);
    v_patch.set(ArticKey::LipAp, 0.06);
    for v in [&mut base_v, &mut prof_v] {
        v.set_articulation(&v_patch, None);
        v.artic.snap(&v_patch);
        v.set_gate(1.0);
        let mut blk = [0.0f32; 128];
        for _ in 0..8 {
            v.render(&mut blk);
        }
    }
    let v_diff = base_v
        .airway
        .or_areas
        .iter()
        .zip(prof_v.airway.or_areas.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(v_diff < 1e-6, "voiced /v/ airway areas changed under vowel setting bias: max diff={v_diff}");

    // Voiced open vowel must still receive measurable formant shift.
    let measure_vowel = |with_prof: bool| -> (f64, f64) {
        let mut v = HumanVoice::new(48000.0, BODY_FEMALE, 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(185.0));
        if with_prof {
            v.apply_voice_profile(&prof);
        }
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        let slice: Vec<f64> = out[12000..16000].iter().map(|&x| x as f64).collect();
        let est = estimate_formants(&slice, 48000.0, FormantOpts::default());
        assert!(est.len() >= 2, "expected >=2 formants, got {est:?}");
        (est[0].freq, est[1].freq)
    };
    let (f1_b, f2_b) = measure_vowel(false);
    let (f1_p, f2_p) = measure_vowel(true);
    assert!(
        (f1_p - f1_b).abs() + (f2_p - f2_b).abs() > 25.0,
        "voiced open vowel formants should shift under vowel setting bias: base=({f1_b:.1}, {f2_b:.1}), prof=({f1_p:.1}, {f2_p:.1})"
    );
}

#[test]
fn oral_morphology_preserves_sibilant_and_liquid_front_cavities() {
    let prof = VoiceProfile {
        oral_area_scale: Some(1.45),
        oral_area_taper: Some(-0.30),
        lip_area_scale: Some(0.65),
        ..Default::default()
    };

    let check_patch = |label: &str, gate: f64, configure: &dyn Fn(&mut ArticPatch)| {
        let mut base = HumanVoice::new(48000.0, BODY_MALE, 2);
        let mut mod_v = HumanVoice::new(48000.0, BODY_MALE, 2);
        base.set_spoken_english(true);
        mod_v.set_spoken_english(true);
        mod_v.apply_voice_profile(&prof);
        let mut patch = ArticPatch::default();
        configure(&mut patch);
        for v in [&mut base, &mut mod_v] {
            v.set_articulation(&patch, Some(false));
            v.artic.snap(&patch);
            v.set_gate(gate);
            let mut blk = [0.0f32; 128];
            for _ in 0..8 {
                v.render(&mut blk);
            }
        }
        let max_diff = base
            .airway
            .or_areas
            .iter()
            .zip(mod_v.airway.or_areas.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-6,
            "{label} oral front-cavity areas changed under oral morphology: max diff={max_diff} (tt_y={}, min_or={}, voicing={})",
            mod_v.artic.x.tt_y,
            mod_v.airway.or_min.iter().copied().fold(f64::INFINITY, f64::min),
            mod_v.glottis.voicing,
        );
    };

    check_patch("voiceless /s/", 0.0, &|p| {
        p.set(ArticKey::TtX, 6.4);
        p.set(ArticKey::TtY, 9.15);
        p.set(ArticKey::Jaw, 0.3);
    });
    check_patch("voiced /z/", 1.0, &|p| {
        p.set(ArticKey::TtX, 6.4);
        p.set(ArticKey::TtY, 9.15);
        p.set(ArticKey::Jaw, 0.3);
    });
    check_patch("voiced /l/", 1.0, &|p| {
        p.set(ArticKey::TtX, 6.4);
        p.set(ArticKey::TtY, 9.43);
        p.set(ArticKey::Lateral, 1.0);
    });

    // Voiced open vowel must still shift formants noticeably under oral_area_scale / taper / lip_area_scale.
    let measure_open_vowel = |with_prof: bool| -> (f64, f64) {
        let mut v = HumanVoice::new(48000.0, BODY_MALE, 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(110.0));
        if with_prof {
            v.apply_voice_profile(&prof);
        }
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        let slice: Vec<f64> = out[12000..16000].iter().map(|&x| x as f64).collect();
        let est = estimate_formants(&slice, 48000.0, FormantOpts::default());
        assert!(est.len() >= 2, "expected >=2 formants, got {est:?}");
        (est[0].freq, est[1].freq)
    };
    let (f1_b, f2_b) = measure_open_vowel(false);
    let (f1_p, f2_p) = measure_open_vowel(true);
    assert!(
        (f1_p - f1_b).abs() + (f2_p - f2_b).abs() > 35.0,
        "voiced open vowel formants should shift under oral morphology: base=({f1_b:.1}, {f2_b:.1}), prof=({f1_p:.1}, {f2_p:.1})"
    );
}

#[test]
fn pitch_synchronous_glottal_excitation_and_f0_tilt() {
    let render_phrase = |fs: f64, os: usize, prof: Option<&VoiceProfile>, clear_after: bool| -> Vec<f32> {
        let mut v = HumanVoice::new(fs, BODY_MALE, os);
        v.set_spoken_english(true);
        if let Some(p) = prof {
            v.apply_voice_profile(p);
            if clear_after {
                v.clear_voice_profile();
            }
        }
        let segs = tokenize_ipa("sˈɑːsɑː");
        let plan = plan_utterance(
            &segs,
            &PlanOptions {
                body: BodyMix::MALE,
                t0: 0.03,
                f0: Some(110.0),
                english_speech: true,
                ipa_input: true,
                ..Default::default()
            },
        );
        v.schedule(&plan.gestures);
        let mut out = vec![0.0f32; (fs * 0.75) as usize];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        assert!(out.iter().all(|s| s.is_finite()), "non-finite sample at {fs} Hz");
        out
    };

    let base = render_phrase(48000.0, 2, None, false);
    let def_prof = VoiceProfile::default();
    let def_out = render_phrase(48000.0, 2, Some(&def_prof), false);
    assert_eq!(base, def_out, "VoiceProfile::default() must stay bit-identical");

    let active_prof = VoiceProfile {
        open_aspiration: Some(0.95),
        sheen_band_scale: Some(0.80),
        f0_tilt_couple: Some(0.65),
        return_jitter: Some(0.16),
        ..Default::default()
    };
    let cleared_out = render_phrase(48000.0, 2, Some(&active_prof), true);
    assert_eq!(base, cleared_out, "clear_voice_profile() must restore bit-identical baseline");

    let mod_out = render_phrase(48000.0, 2, Some(&active_prof), false);
    let diff = base.iter().zip(&mod_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff > 1e-4, "glottal v4 excitation should audibly shape speech (max diff={diff})");

    // Initial unvoiced /s/ (~30..80 ms at 48 kHz) remains untouched because sheen & return tilt are voicing-gated.
    let sibilant_diff = base[1500..3600]
        .iter()
        .zip(&mod_out[1500..3600])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(sibilant_diff < 1e-5, "unvoiced onset sibilant should stay untouched (diff={sibilant_diff})");

    // 16 kHz stability check (Bluetooth headset sample rate).
    let low_sr = render_phrase(16000.0, 4, Some(&active_prof), false);
    let peak_16k = low_sr.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    assert!(peak_16k > 1e-3 && peak_16k < 1.0, "16 kHz output out of bounds: {peak_16k}");
}

#[test]
fn chassis_v5_cosine_tract_baffle_asp_low_and_vowel_affine_hold_and_reshape_close_vowels() {
    let v5_prof = VoiceProfile {
        tract_cos1: Some(0.16),
        tract_cos2: Some(-0.14),
        tract_cos3: Some(0.18),
        tract_cos5: Some(-0.15),
        tract_cos7: Some(0.12),
        lip_baffle: Some(1.45),
        thermal_hz: Some(2100.0),
        open_asp_low: Some(0.90),
        vowel_tb_xx: Some(1.15),
        vowel_tb_yy: Some(0.90),
        vowel_tb_xy: Some(0.12),
        vowel_tb_x_shift: Some(-0.20),
        vowel_jaw_scale: Some(1.12),
        vowel_lip_round: Some(1.15),
        rhotic_curl: Some(1.18),
        ..Default::default()
    };

    let render_i = |fs: f64, prof: Option<&VoiceProfile>, clear: bool| -> Vec<f32> {
        let os = oversample_for(fs);
        let mut v = HumanVoice::new(fs, BODY_FEMALE, os);
        v.set_spoken_english(true);
        if let Some(p) = prof {
            v.apply_voice_profile(p);
            if clear {
                v.clear_voice_profile();
            }
        }
        let segs = tokenize_ipa("sˈiː");
        let plan = plan_utterance(
            &segs,
            &PlanOptions {
                body: BodyMix::FEMALE,
                t0: 0.03,
                f0: Some(190.0),
                english_speech: true,
                ipa_input: true,
                vowel_affine: prof.filter(|_| !clear).and_then(|p| p.vowel_affine()),
                ..Default::default()
            },
        );
        v.schedule(&plan.gestures);
        let mut out = vec![0.0f32; (fs * 0.45) as usize];
        for c in out.chunks_mut(128) {
            v.render(c);
        }
        assert!(out.iter().all(|s| s.is_finite()), "non-finite sample at {fs} Hz");
        out
    };

    let base = render_i(48000.0, None, false);
    let cleared = render_i(48000.0, Some(&v5_prof), true);
    assert_eq!(base, cleared, "clear_voice_profile() must restore bit-identical v5 baseline");

    let shaped = render_i(48000.0, Some(&v5_prof), false);
    // Close vowel /i/ MUST be reshaped (not killed by vowel_gate!)
    let diff_vowel = base[8000..18000]
        .iter()
        .zip(&shaped[8000..18000])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_vowel > 1e-3, "v5 tract_cos + vowel_affine must reshape close vowel /i/ (diff={diff_vowel})");

    for &sr in &[16000.0, 24000.0, 32000.0, 48000.0, 96000.0] {
        let y = render_i(sr, Some(&v5_prof), false);
        let peak = y.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 1e-3 && peak < 1.0, "v5 unstable at {sr} Hz: peak={peak}");
    }

    // Both canonical serde camelCase (`vowelTbXx`) and uppercase-pair aliases (`vowelTbXX`) deserialize cleanly.
    let from_alias: VoiceProfile = serde_json::from_str(
        r#"{"vowelTbXX":1.14,"vowelTbYY":0.88,"vowelTbXY":0.06,"vowelTbYX":-0.05,"f0Decl":0.24,"vowelDurScale":1.08,"endBreath":0.76}"#,
    )
    .expect("deserialize alias JSON");
    let af = from_alias.vowel_affine().expect("alias JSON should produce VowelAffine");
    assert!((af.tb_xx - 1.14).abs() < 1e-9 && (af.tb_yy - 0.88).abs() < 1e-9);
    assert!((af.tb_xy - 0.06).abs() < 1e-9 && (af.tb_yx + 0.05).abs() < 1e-9);
    assert_eq!(from_alias.f0_decl, Some(0.24));
    assert_eq!(from_alias.vowel_dur_scale, Some(1.08));
    assert_eq!(from_alias.end_breath, Some(0.76));
}

#[test]
fn formal_invariant_counterexamples_stay_fixed() {
    use chimera::phonetics::conformer::{ExternalProsodyOverride, apply_external_override};
    use chimera::phonetics::planner::{PlanOptions, VowelAffine, plan_utterance};
    use chimera::physics::CM_H2O;
    use chimera::sources::glottis::ParametricGlottis;

    // CE-1: VowelAffine must also warp /ɔɪ/ ("boy") and /eɪɫ/ ("pale") after their target rewrites.
    let aff = VowelAffine {
        tb_xx: 1.22,
        tb_yy: 0.84,
        tb_x_shift: -0.35,
        tb_y_shift: 0.25,
        ..Default::default()
    };
    for ipa in ["bˈɔɪ", "pˈeɪl"] {
        let segs = tokenize_ipa(ipa);
        let p_id = plan_utterance(&segs, &PlanOptions { body: BodyMix::FEMALE, t0: 0.03, f0: Some(200.0), english_speech: true, ..Default::default() });
        let p_af = plan_utterance(&segs, &PlanOptions { body: BodyMix::FEMALE, t0: 0.03, f0: Some(200.0), english_speech: true, vowel_affine: Some(aff), ..Default::default() });
        let max_tb_diff = p_id
            .gestures
            .iter()
            .zip(&p_af.gestures)
            .flat_map(|(a, b)| a.targets.0.iter().zip(&b.targets.0))
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_tb_diff > 0.05, "CE-1 regression: VowelAffine skipped {ipa} (max_tb_diff={max_tb_diff})");
    }

    // CE-2: statement-final end_breath in [0.62, 0.70) must remain live (not clamped at 0.70).
    let segs = tokenize_ipa("hˈɛloʊ");
    let mut p62 = plan_utterance(&segs, &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(200.0), english_speech: true, ..Default::default() });
    let mut p70 = p62.clone();
    apply_external_override(&mut p62, &ExternalProsodyOverride { end_br: Some(0.62), has_q: false, ..Default::default() });
    apply_external_override(&mut p70, &ExternalProsodyOverride { end_br: Some(0.70), has_q: false, ..Default::default() });
    let br_diff = p62
        .gestures
        .iter()
        .zip(&p70.gestures)
        .flat_map(|(a, b)| a.targets.0.iter().zip(&b.targets.0))
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max);
    assert!(br_diff > 1e-3, "CE-2 regression: end_breath=0.62 collapsed onto 0.70 (diff={br_diff})");

    // CE-3: non-spoken partial profiles must not turn on spoken thermal/mucosa damping,
    // and set_spoken_english(false) must strip cloned tract scales & setting biases.
    let mut non_spoken = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    non_spoken.apply_voice_profile(&VoiceProfile {
        thermal_hz: Some(1800.0),
        mucosa_r: Some(0.55),
        mucosa_hz: Some(720.0),
        ..Default::default()
    });
    assert_eq!(non_spoken.airway.net.thermal_loss(), 0.0, "CE-3a regression: thermal_hz turned on non-spoken thermal loss");
    assert!(!non_spoken.airway.net.mucosa_active(), "CE-3a regression: mucosa_r turned on non-spoken mucosa");

    let mut clean = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let mut polluted = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    polluted.set_spoken_english(true);
    polluted.apply_voice_profile(&VoiceProfile {
        pharynx_scale: Some(1.16),
        oral_scale: Some(0.90),
        tract_cos1: Some(0.22),
        tract_cos3: Some(-0.18),
        lip_baffle: Some(1.65),
        larynx_offset: Some(0.55),
        fossa_scale: Some(1.30),
        ..Default::default()
    });
    polluted.set_spoken_english(false);
    clean.set_spoken_english(true);
    clean.set_spoken_english(false);
    let yc = render_voiced(&mut clean, 0.20, 128);
    let yp = render_voiced(&mut polluted, 0.20, 128);
    assert_eq!(yc, yp, "CE-3b regression: set_spoken_english(false) leaked cloned profile state");

    // CE-4: kinematic zipper secondary fry pulse must stay in [0, 1] and C0-continuous across phase wrap.
    let mut g = ParametricGlottis::new(96000.0);
    g.params.kinematic_zipper = true;
    g.params.f0 = 120.0;
    g.params.open_quotient = 0.82;
    g.params.fry = 0.80;
    g.params.effort = 0.5;
    g.params.amplitude = 0.25;
    g.params.abduction = 0.0;
    g.params.chink = 0.0;
    g.params.posterior_gap = 0.0;
    g.params.jitter = 0.0;
    g.params.shimmer = 0.0;
    g.params.source_drift = 0.0;
    g.params.return_jitter = 0.0;
    let effort_scale = 0.45 + 0.75 * g.params.effort;
    let expected_cap = g.params.amplitude * effort_scale * 1.02;
    let mut prev_a = 0.0f64;
    let mut max_a = 0.0f64;
    let mut max_step = 0.0f64;
    for k in 0..8000 {
        let a = g.next(7.2 * CM_H2O);
        if k > 2000 {
            max_a = max_a.max(a);
            max_step = max_step.max((a - prev_a).abs());
        }
        prev_a = a;
    }
    assert!(max_a <= expected_cap, "CE-4 regression: fry pulse overshot amplitude ({max_a} > {expected_cap})");
    assert!(max_step < 0.015, "CE-4 regression: fry cycle-wrap discontinuity ({max_step})");

    // Female widened open_aspiration (4.5) + sheen_scale (2.8) + f0_gain (1.5) hold cleanly at 16–96 kHz.
    let female_airy = VoiceProfile {
        open_aspiration: Some(4.5),
        open_asp_low: Some(1.6),
        sheen_scale: Some(2.8),
        chink_scale: Some(1.2),
        posterior_gap: Some(0.06),
        f0_gain: Some(1.5),
        ..Default::default()
    };
    let clamped = female_airy.clamped();
    assert_eq!(clamped.open_aspiration, Some(4.5));
    assert_eq!(clamped.sheen_scale, Some(2.8));
    assert_eq!(clamped.f0_gain, Some(1.5));
    for &sr in &[16000.0, 48000.0, 96000.0] {
        let mut v = HumanVoice::new(sr, BODY_FEMALE, oversample_for(sr));
        v.set_spoken_english(true);
        v.apply_voice_profile(&female_airy);
        let y = render_voiced(&mut v, 0.20, 128);
        assert!(y.iter().all(|s| s.is_finite()), "female airy profile non-finite at {sr} Hz");
        let peak = y.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 1e-3 && peak < 1.2, "female airy profile peak={peak} at {sr} Hz");
    }
}

#[test]
fn chassis_v6_female_physics_and_phone_shift() {
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    use std::collections::BTreeMap;

    // 1. Soft female LF return phase (fil_ms up to 0.80) + oral mucosa + 16-mode cosine + noise scales
    //    must hold stably across 16 / 48 / 96 kHz and reset bit-identically on clear/non-spoken.
    let v6 = VoiceProfile {
        return_fillet_ms: Some(0.55),
        zipper_wedge_ms: Some(0.90),
        mucosa_r: Some(0.24),
        mucosa_hz: Some(620.0),
        oral_mucosa: Some(1.0),
        wall_mass_scale: Some(0.65),
        open_aspiration: Some(1.8),
        tract_cos9: Some(0.16),
        tract_cos12: Some(-0.14),
        tract_cos16: Some(0.10),
        teeth_noise_scale: Some(0.72),
        constriction_noise_scale: Some(0.82),
        ..Default::default()
    };
    let cl = v6.clamped();
    assert_eq!(cl.return_fillet_ms, Some(0.55));
    assert_eq!(cl.zipper_wedge_ms, Some(0.90));
    assert_eq!(cl.mucosa_r, Some(0.24));
    assert_eq!(cl.oral_mucosa, Some(1.0));
    assert_eq!(cl.tract_cos9, Some(0.16));
    assert_eq!(cl.tract_cos16, Some(0.10));
    assert_eq!(cl.teeth_noise_scale, Some(0.72));
    assert_eq!(cl.constriction_noise_scale, Some(0.82));

    for &sr in &[16000.0, 48000.0, 96000.0] {
        let mut v = HumanVoice::new(sr, BODY_FEMALE, oversample_for(sr));
        v.set_spoken_english(true);
        v.apply_voice_profile(&v6);
        let y = render_voiced(&mut v, 0.20, 128);
        assert!(y.iter().all(|s| s.is_finite()), "v6 profile non-finite at {sr} Hz");
        let peak = y.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 1e-3 && peak < 1.2, "v6 profile peak={peak} at {sr} Hz");
    }

    // 2. Oral mucosa + soft mucosa_r widens F1 bandwidth (B1) in time-domain FDTD synthesis.
    let measure_fdtd_b1 = |oral_m: f64, mr: f64| -> f64 {
        let mut v = HumanVoice::new(48000.0, BODY_FEMALE, 2);
        v.set_spoken_english(true);
        v.set_source(&SourcePatch::f0(185.0));
        v.apply_voice_profile(&VoiceProfile {
            mucosa_r: Some(mr),
            mucosa_hz: Some(620.0),
            oral_mucosa: Some(oral_m),
            ..Default::default()
        });
        let y = render_voiced(&mut v, 0.35, 128);
        let slice: Vec<f64> = y[9600..14400].iter().map(|&x| x as f64).collect();
        let est = estimate_formants(&slice, 48000.0, FormantOpts::default());
        assert!(!est.is_empty(), "expected F1 peak from FDTD render");
        est[0].bw
    };
    let b1_stiff = measure_fdtd_b1(0.0, 1.8);
    let b1_soft_oral = measure_fdtd_b1(1.0, 0.24);
    assert!(
        b1_soft_oral > b1_stiff + 10.0,
        "oral_mucosa + soft mucosa_r should widen FDTD B1: stiff={b1_stiff:.1} Hz vs soft_oral={b1_soft_oral:.1} Hz"
    );

    // 3. Reset via set_spoken_english(false) strips all v6 state bit-identically.
    let mut clean = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let mut dirty = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    dirty.set_spoken_english(true);
    dirty.apply_voice_profile(&v6);
    dirty.set_spoken_english(false);
    clean.set_spoken_english(true);
    clean.set_spoken_english(false);
    assert_eq!(render_voiced(&mut clean, 0.18, 128), render_voiced(&mut dirty, 0.18, 128));

    // 4. phone_shift warps targeted vowels (exact or base IPA) while leaving other vowels untouched.
    let mut shifts: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    let mut ae_shift = BTreeMap::new();
    ae_shift.insert("jaw".into(), 0.45);
    ae_shift.insert("tbX".into(), -0.35);
    shifts.insert("æ".into(), ae_shift);

    let segs_ae = tokenize_ipa("kˈæt");
    let p0 = plan_utterance(&segs_ae, &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(200.0), english_speech: true, ..Default::default() });
    let p1 = plan_utterance(&segs_ae, &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(200.0), english_speech: true, phone_shift: Some(shifts.clone()), ..Default::default() });
    let diff_ae: f64 = p0.gestures.iter().zip(&p1.gestures)
        .flat_map(|(a, b)| a.targets.0.iter().zip(&b.targets.0))
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert!(diff_ae > 0.30, "phone_shift should move /æ/ targets (diff={diff_ae})");

    let segs_i = tokenize_ipa("kˈit");
    let q0 = plan_utterance(&segs_i, &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(200.0), english_speech: true, ..Default::default() });
    let q1 = plan_utterance(&segs_i, &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(200.0), english_speech: true, phone_shift: Some(shifts), ..Default::default() });
    assert_eq!(q0.gestures.len(), q1.gestures.len());
    for (g0, g1) in q0.gestures.iter().zip(&q1.gestures) {
        assert_eq!(g0.t0.to_bits(), g1.t0.to_bits());
        assert_eq!(g0.t1.to_bits(), g1.t1.to_bits());
        for (a, b) in g0.targets.0.iter().zip(&g1.targets.0) {
            assert_eq!(a.to_bits(), b.to_bits(), "untargeted /i/ must be bit-identical under /æ/ phone_shift");
        }
    }
}

#[test]
fn chassis_v7_dynamic_tract_glottis_and_kinematics() {
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    let v7 = VoiceProfile {
        fossa_asym: Some(1.24),
        trachea_area_scale: Some(1.30),
        open_skew: Some(0.72),
        voice_pole_hz: Some(28.0),
        phrase_rough: Some(0.28),
        artic_zeta: Some(1.35),
        sibilant_band_scale: Some(0.85),
        tract_cos1: Some(0.14),
        tract_cos10: Some(-0.12),
        ..Default::default()
    };
    let cl = v7.clamped();
    assert_eq!(cl.fossa_asym, Some(1.24));
    assert_eq!(cl.trachea_area_scale, Some(1.30));
    assert_eq!(cl.open_skew, Some(0.72));
    assert_eq!(cl.voice_pole_hz, Some(28.0));
    assert_eq!(cl.phrase_rough, Some(0.28));
    assert_eq!(cl.artic_zeta, Some(1.35));
    assert_eq!(cl.sibilant_band_scale, Some(0.85));

    // Stability across all device sample rates (16 / 48 / 96 kHz) with asymmetric double fossa + trachea area + open_skew
    for &sr in &[16000.0, 48000.0, 96000.0] {
        let mut v = HumanVoice::new(sr, BODY_FEMALE, oversample_for(sr));
        v.set_spoken_english(true);
        v.apply_voice_profile(&v7);
        let y = render_voiced(&mut v, 0.20, 128);
        assert!(y.iter().all(|s| s.is_finite()), "v7 profile non-finite at {sr} Hz");
        let peak = y.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 1e-3 && peak < 1.2, "v7 profile peak={peak} at {sr} Hz");
    }

    // open_skew must noticeably reshape glottal waveform vs stock 1.0
    let mut v_lo = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let mut v_hi = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    v_lo.set_spoken_english(true);
    v_hi.set_spoken_english(true);
    v_lo.apply_voice_profile(&VoiceProfile { open_skew: Some(0.62), ..Default::default() });
    v_hi.apply_voice_profile(&VoiceProfile { open_skew: Some(1.52), ..Default::default() });
    let y_lo = render_voiced(&mut v_lo, 0.20, 128);
    let y_hi = render_voiced(&mut v_hi, 0.20, 128);
    let max_d = y_lo.iter().zip(&y_hi).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d > 0.02, "open_skew should audibly reshape glottal pulse (max_d={max_d})");

    // Reset via set_spoken_english(false) restores bit-identical clean state (including dormant fossa2_port)
    let mut clean = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let mut dirty = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    dirty.set_spoken_english(true);
    dirty.apply_voice_profile(&v7);
    dirty.set_spoken_english(false);
    clean.set_spoken_english(true);
    clean.set_spoken_english(false);
    assert_eq!(render_voiced(&mut clean, 0.18, 128), render_voiced(&mut dirty, 0.18, 128));

    // velum_coart scales nasal coarticulation cleanly in connected English while keeping 1.0 bit-identical
    let mut segs = tokenize_ipa("mˈæn hˈoʊm");
    segs[2].word_end = Some(true);
    let p_def = plan_utterance(&segs, &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(200.0), english_speech: true, ..Default::default() });
    let p_one = plan_utterance(&segs, &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(200.0), english_speech: true, velum_coart: Some(1.0), ..Default::default() });
    assert_eq!(p_def.gestures.len(), p_one.gestures.len());
    let p_hi = plan_utterance(&segs, &PlanOptions { body: BodyMix::FEMALE, t0: 0.05, f0: Some(200.0), english_speech: true, velum_coart: Some(2.0), ..Default::default() });
    let has_vel_diff = p_def.gestures.iter().zip(&p_hi.gestures).any(|(a, b)| {
        a.label_str().starts_with("velum-") && a.targets.0.iter().zip(&b.targets.0).any(|(x, y)| x.is_finite() && y.is_finite() && (x - y).abs() > 0.05)
    });
    assert!(has_vel_diff, "velum_coart=2.0 should boost velum-ant/velum-car gestures");
}

#[test]
fn chassis_v8_female_dynamic_range_and_stability() {
    use chimera::control::score::ControlKey;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};

    let v8_ext = VoiceProfile {
        oq_delta: Some(-0.14),
        dp_couple: Some(-0.65),
        effort_oq: Some(0.32),
        f0_tilt_couple: Some(-0.85),
        tail_oq: Some(-0.30),
        oq_dyn: Some(2.20),
        tail_creak: Some(0.55),
        vowel_space: Some(1.35),
        breath_dyn: Some(0.24),
        breath_span: Some(1.75),
        ..Default::default()
    };
    let cl = v8_ext.clamped();
    assert_eq!(cl.tail_oq, Some(-0.30));
    assert_eq!(cl.oq_dyn, Some(2.20));
    assert_eq!(cl.dp_couple, Some(-0.65));
    assert_eq!(cl.effort_oq, Some(0.32));
    assert_eq!(cl.f0_tilt_couple, Some(-0.85));
    assert_eq!(cl.vowel_space, Some(1.35));
    assert_eq!(cl.breath_dyn, Some(0.24));
    assert_eq!(cl.breath_span, Some(1.75));

    // 1. Stability across 16-96 kHz at extreme Chassis v8 female unlocks
    for &sr in &[16000.0, 24000.0, 48000.0, 96000.0] {
        let mut v = HumanVoice::new(sr, BODY_FEMALE, oversample_for(sr));
        v.set_spoken_english(true);
        v.apply_voice_profile(&v8_ext);
        let y = render_voiced(&mut v, 0.22, 128);
        assert!(y.iter().all(|s| s.is_finite()), "v8 profile non-finite at {sr} Hz");
        let peak = y.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 1e-3 && peak < 1.2, "v8 profile peak={peak} at {sr} Hz");
    }

    // 2. Neutral v8 defaults (tail_oq=0, oq_dyn=1, vowel_space=1, breath_dyn=0, breath_span=1) + reset stay bit-identical
    for &spoken in &[false, true] {
        let mut base = HumanVoice::new(48000.0, BODY_FEMALE, 2);
        let mut neut = HumanVoice::new(48000.0, BODY_FEMALE, 2);
        base.set_spoken_english(spoken);
        neut.set_spoken_english(spoken);
        neut.apply_voice_profile(&VoiceProfile {
            tail_oq: Some(0.0),
            oq_dyn: Some(if spoken { 1.42 } else { 1.0 }),
            fold_length_scale: Some(1.0),
            fold_open_phase_bias: Some(if spoken { 0.035 } else { 0.0 }),
            glottal_return_asym: Some(if spoken { -0.07513 } else { 0.0 }),
            subglottal_couple: Some(if spoken { 0.55 } else { 0.0 }),
            chest_tilt: Some(if spoken { -0.56 } else { 0.0 }),
            chest_subharm: Some(0.0),
            dyn_jaw_cos1: Some(0.0),
            dyn_jaw_cos2: Some(0.0),
            dyn_jaw_cos3: Some(0.0),
            dyn_tbx_cos1: Some(0.0),
            dyn_tbx_cos2: Some(0.0),
            dyn_open_damp: Some(0.0),
            ..Default::default()
        });
        assert_eq!(render_voiced(&mut base, 0.20, 128), render_voiced(&mut neut, 0.20, 128));
    }
    let mut dirty = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let mut clean = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    dirty.set_spoken_english(true);
    dirty.apply_voice_profile(&v8_ext);
    dirty.set_spoken_english(false);
    clean.set_spoken_english(true);
    clean.set_spoken_english(false);
    assert_eq!(render_voiced(&mut clean, 0.18, 128), render_voiced(&mut dirty, 0.18, 128));

    // 3. oq_dyn + tail_oq physically reshape female high-vs-low pressure OQ/closure & tail adduction
    let mut v_stock = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    v_stock.set_spoken_english(true);
    let mut v_dyn = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    v_dyn.set_spoken_english(true);
    v_dyn.apply_voice_profile(&VoiceProfile {
        oq_delta: Some(-0.08),
        dp_couple: Some(1.2),
        oq_dyn: Some(2.0),
        tail_oq: Some(-0.24),
        ..Default::default()
    });
    v_stock.set_source(&SourcePatch { pressure: Some(9.2), f0: Some(210.0), ..Default::default() });
    v_dyn.set_source(&SourcePatch { pressure: Some(9.2), f0: Some(210.0), ..Default::default() });
    let y_s = render_voiced(&mut v_stock, 0.20, 128);
    let y_d = render_voiced(&mut v_dyn, 0.20, 128);
    let diff = y_s.iter().zip(&y_d).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff > 0.02, "v8 oq_dyn/tail_oq should audibly reshape female phonation (diff={diff})");

    // 4. breath_dyn, breath_span & vowel_space expand BREATH & articulatory excursion while neutral stays bit-identical
    let mut segs = tokenize_ipa("ðə bˈɪɡ rˈɛd hˈɑːrs");
    for idx in [1usize, 4, 7] {
        if let Some(s) = segs.get_mut(idx) {
            s.word_end = Some(true);
        }
    }
    let p_def = plan_utterance(&segs, &PlanOptions { body: BodyMix::FEMALE, t0: 0.04, f0: Some(200.0), english_speech: true, ..Default::default() });
    let p_neut = plan_utterance(&segs, &PlanOptions {
        body: BodyMix::FEMALE,
        t0: 0.04,
        f0: Some(200.0),
        english_speech: true,
        vowel_space: Some(1.0),
        breath_dyn: Some(0.0),
        breath_span: Some(1.0),
        ..Default::default()
    });
    assert_eq!(p_def.gestures.len(), p_neut.gestures.len());
    for (a, b) in p_def.gestures.iter().zip(&p_neut.gestures) {
        assert_eq!(a.targets.0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.targets.0.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }
    let p_v8 = plan_utterance(&segs, &PlanOptions {
        body: BodyMix::FEMALE,
        t0: 0.04,
        f0: Some(200.0),
        english_speech: true,
        vowel_space: Some(1.30),
        breath_dyn: Some(0.18),
        breath_span: Some(1.60),
        ..Default::default()
    });
    let min_br = p_v8.gestures.iter().filter_map(|g| g.targets.get(ControlKey::BREATH)).fold(f64::INFINITY, f64::min);
    let max_br = p_v8.gestures.iter().filter_map(|g| g.targets.get(ControlKey::BREATH)).fold(f64::NEG_INFINITY, f64::max);
    assert!(min_br >= 0.58 && max_br <= 1.50 && (max_br - min_br) > 0.55, "breath span min={min_br:.3}, max={max_br:.3}");
    let br_def_rng = {
        let lo = p_def.gestures.iter().filter_map(|g| g.targets.get(ControlKey::BREATH)).fold(f64::INFINITY, f64::min);
        let hi = p_def.gestures.iter().filter_map(|g| g.targets.get(ControlKey::BREATH)).fold(f64::NEG_INFINITY, f64::max);
        hi - lo
    };
    assert!((max_br - min_br) > br_def_rng + 0.15, "v8 breath_dyn/breath_span should widen BREATH dynamic range ({} vs {br_def_rng})", max_br - min_br);
}

#[test]
fn chassis_v9_p0_p1_p2_controls_stability_clear_and_effect() {
    assert_eq!(VOICE_PROFILE_WASM_LEN, 105);

    // 1. WASM slot roundtrip for slots 87..98
    let mut buf = vec![f64::NAN; VOICE_PROFILE_WASM_LEN];
    buf[87] = 1.18;
    buf[88] = -0.07;
    buf[89] = 0.25;
    buf[90] = 0.65;
    buf[91] = -0.38;
    buf[92] = 0.22;
    buf[93] = 0.18;
    buf[94] = -0.14;
    buf[95] = 0.12;
    buf[96] = -0.16;
    buf[97] = 0.15;
    buf[98] = 0.85;
    let v9 = VoiceProfile::from_wasm_slice(&buf);
    assert_eq!(v9.fold_length_scale, Some(1.18));
    assert_eq!(v9.fold_open_phase_bias, Some(-0.07));
    assert_eq!(v9.glottal_return_asym, Some(0.25));
    assert_eq!(v9.subglottal_couple, Some(0.65));
    assert_eq!(v9.chest_tilt, Some(-0.38));
    assert_eq!(v9.chest_subharm, Some(0.22));
    assert_eq!(v9.dyn_jaw_cos1, Some(0.18));
    assert_eq!(v9.dyn_jaw_cos2, Some(-0.14));
    assert_eq!(v9.dyn_jaw_cos3, Some(0.12));
    assert_eq!(v9.dyn_tbx_cos1, Some(-0.16));
    assert_eq!(v9.dyn_tbx_cos2, Some(0.15));
    assert_eq!(v9.dyn_open_damp, Some(0.85));

    // 2. clear_voice_profile restores exact bit-identical spoken baseline, and block-size invariance holds
    let sculpted = VoiceProfile {
        fold_length_scale: Some(1.22),
        fold_open_phase_bias: Some(-0.08),
        glottal_return_asym: Some(0.28),
        subglottal_couple: Some(0.70),
        chest_tilt: Some(-0.42),
        chest_subharm: Some(0.25),
        dyn_jaw_cos1: Some(0.22),
        dyn_jaw_cos2: Some(-0.18),
        dyn_jaw_cos3: Some(0.14),
        dyn_tbx_cos1: Some(-0.20),
        dyn_tbx_cos2: Some(0.16),
        dyn_open_damp: Some(0.95),
        ..Default::default()
    };
    let mut base = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let mut v = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    let mut b_blk = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    base.set_spoken_english(true);
    v.set_spoken_english(true);
    b_blk.set_spoken_english(true);
    v.apply_voice_profile(&sculpted);
    b_blk.apply_voice_profile(&sculpted);
    assert_eq!(
        render_voiced(&mut v, 0.28, 128),
        render_voiced(&mut b_blk, 0.28, 19),
        "Chassis v9 sculpted profile must remain block-size invariant"
    );

    let mut clean_a = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    clean_a.set_spoken_english(true);
    let mut clean_b = HumanVoice::new(48000.0, BODY_FEMALE, 2);
    clean_b.set_spoken_english(true);
    clean_b.apply_voice_profile(&sculpted);
    clean_b.clear_voice_profile();
    assert_eq!(
        render_voiced(&mut clean_a, 0.30, 128),
        render_voiced(&mut clean_b, 0.30, 128),
        "clear_voice_profile() must restore bit-identical baseline after Chassis v9"
    );

    // 3. Acoustic responsiveness & extreme sample-rate stability (16–96 kHz)
    let mut m_base = HumanVoice::new(48000.0, BODY_MALE, 2);
    m_base.set_spoken_english(true);
    m_base.set_source(&SourcePatch { f0: Some(85.0), ..Default::default() });
    let ym_base = render_voiced(&mut m_base, 0.25, 128);

    let mut m_chest = HumanVoice::new(48000.0, BODY_MALE, 2);
    m_chest.set_spoken_english(true);
    m_chest.apply_voice_profile(&VoiceProfile {
        f0_hz: Some(85.0),
        glottal_return_asym: Some(0.30),
        subglottal_couple: Some(0.75),
        chest_tilt: Some(-0.45),
        chest_subharm: Some(0.25),
        dyn_jaw_cos1: Some(0.25),
        dyn_open_damp: Some(1.10),
        ..Default::default()
    });
    let ym_chest = render_voiced(&mut m_chest, 0.25, 128);
    let max_diff = ym_base.iter().zip(&ym_chest).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff > 0.02, "Chassis v9 chest + dyn tract should audibly reshape male phonation (diff={max_diff})");

    for &fs in &[16000.0, 24000.0, 48000.0, 96000.0] {
        let os = oversample_for(fs);
        for body in [BODY_MALE, BODY_FEMALE] {
            for ext in [
                VoiceProfile {
                    fold_length_scale: Some(0.50),
                    fold_open_phase_bias: Some(-0.18),
                    glottal_return_asym: Some(-0.58),
                    subglottal_couple: Some(-0.40),
                    chest_tilt: Some(-0.60),
                    chest_subharm: Some(0.0),
                    dyn_jaw_cos1: Some(-0.35),
                    dyn_jaw_cos2: Some(-0.35),
                    dyn_jaw_cos3: Some(-0.35),
                    dyn_tbx_cos1: Some(-0.35),
                    dyn_tbx_cos2: Some(-0.35),
                    dyn_open_damp: Some(-0.65),
                    ..Default::default()
                },
                VoiceProfile {
                    fold_length_scale: Some(1.65),
                    fold_open_phase_bias: Some(0.18),
                    glottal_return_asym: Some(0.40),
                    subglottal_couple: Some(1.00),
                    chest_tilt: Some(0.80),
                    chest_subharm: Some(0.45),
                    dyn_jaw_cos1: Some(0.35),
                    dyn_jaw_cos2: Some(0.35),
                    dyn_jaw_cos3: Some(0.35),
                    dyn_tbx_cos1: Some(0.35),
                    dyn_tbx_cos2: Some(0.35),
                    dyn_open_damp: Some(1.50),
                    ..Default::default()
                },
            ] {
                let mut hv = HumanVoice::new(fs, body, os);
                hv.set_spoken_english(true);
                hv.apply_voice_profile(&ext);
                let y = render_voiced(&mut hv, 0.25, 128);
                assert!(
                    y.iter().all(|s| s.is_finite() && s.abs() <= 1.05),
                    "extreme v9 blew up at fs={fs} ({})",
                    body.name
                );
            }
        }
    }
}

#[test]
fn explicit_neutral_spoken_profile_is_bit_identical_to_spoken_baseline() {
    for (body, male) in [(BODY_MALE, true), (BODY_FEMALE, false)] {
        let mut base = HumanVoice::new(48000.0, body, 2);
        let mut prof_v = HumanVoice::new(48000.0, body, 2);
        base.set_spoken_english(true);
        prof_v.set_spoken_english(true);
        let neutral = VoiceProfile {
            pharynx_scale: Some(if male { 1.0 } else { 0.95 }),
            oral_scale: Some(if male { 1.0 } else { 1.06 }),
            trachea_scale: Some(1.0),
            nasal_scale: Some(1.0),
            vallecula_scale: Some(1.0),
            sphenoid_scale: Some(1.0),
            nasal_coupling: Some(1.0),
            pharynx_wall_r: Some(1.0),
            oral_wall_r: Some(1.0),
            wall_mass_scale: Some(1.0),
            thermal_loss_scale: Some(1.0),
            thermal_hz: Some(2800.0),
            lip_radiation: Some(1.35),
            lip_baffle: Some(if male { 0.50 } else { 0.72 }),
            trachea_rad: Some(0.08),
            larynx_offset: Some(0.0),
            epilarynx: Some(if male { 0.8397 } else { 0.59 }),
            root_offset: Some(0.0),
            velum_bias: Some(0.0),
            jaw_offset: Some(if male { 0.0 } else { -0.03 }),
            lip_prot_offset: Some(0.0),
            tension: Some(if male { 0.45217 } else { 0.40766 }),
            brightness: Some(if male { 0.25648 } else { 0.25561 }),
            breathiness: Some(0.08),
            roughness: Some(0.0),
            oq_delta: Some(0.0),
            chink_scale: Some(0.0),
            zipper_wedge_ms: Some(if male { 0.265 } else { 0.26 }),
            return_fillet_ms: Some(if male { 0.095 } else { 0.078 }),
            skew2: Some(if male { 0.649 } else { 0.66 }),
            mucosal_lag: Some(if male { 0.02 } else { 0.01 }),
            sheen_scale: Some(if male { 0.40 } else { 0.40 * 0.45 }),
            tail_creak: Some(0.28),
            mucosa_r: Some(0.62),
            mucosa_hz: Some(650.0),
            oral_mucosa: Some(0.32),
            pharynx_area_scale: Some(if male { 0.76 } else { 1.0 }),
            oral_area_scale: Some(1.0),
            oral_area_taper: Some(if male { -0.24 } else { 0.0 }),
            lip_area_scale: Some(1.20),
            tract_cos1: Some(if male { 0.16 } else { 0.0 }),
            tract_cos2: Some(if male { 0.20 } else { 0.0 }),
            dp_couple: Some(0.80),
            onset_couple: Some(0.75),
            f0_per_cm: Some(0.52455),
            tb_x_offset: Some(if male { 0.0 } else { 0.07 }),
            fossa_scale: Some(if male { 1.0 } else { 0.94 }),
            fossa_area_scale: Some(if male { 1.0 } else { 1.45 }),
            fossa_asym: Some(if male { 1.0 } else { 1.12 }),
            trachea_area_scale: Some(1.0),
            jitter_floor: Some(0.0018),
            shimmer_floor: Some(0.0),
            glottal_noise_scale: Some(1.0),
            teeth_noise_scale: Some(1.0),
            constriction_noise_scale: Some(1.0),
            sibilant_band_scale: Some(1.0),
            posterior_gap: Some(if male { 0.0 } else { 0.050 }),
            source_drift: Some(if male { 0.050 } else { 0.080 }),
            effort_sharp: Some(0.40),
            effort_oq: Some(-0.25),
            open_aspiration: Some(if male { 0.08 } else { 0.16 }),
            open_asp_low: Some(if male { 0.14 } else { 0.28 }),
            sheen_band_scale: Some(1.0),
            f0_tilt_couple: Some(0.0),
            return_jitter: Some(if male { 0.14 } else { 0.12 }),
            open_skew: Some(if male { 1.50 } else { 1.34 }),
            voice_pole_hz: Some(45.0),
            phrase_rough: Some(if male { 0.15 } else { 0.05 }),
            artic_zeta: Some(1.10),
            tail_oq: Some(0.0),
            oq_dyn: Some(1.42),
            fold_length_scale: Some(1.0),
            fold_open_phase_bias: Some(0.035),
            glottal_return_asym: Some(-0.07513),
            subglottal_couple: Some(if male { 0.35 } else { 0.55 }),
            chest_tilt: Some(if male { -0.34 } else { -0.56 }),
            chest_subharm: Some(0.0),
            dyn_jaw_cos1: Some(0.0),
            dyn_jaw_cos2: Some(0.0),
            dyn_jaw_cos3: Some(0.0),
            dyn_tbx_cos1: Some(0.0),
            dyn_tbx_cos2: Some(0.0),
            dyn_open_damp: Some(0.0),
            aspiration_hz: Some(if male { 1700.0 } else { 2500.0 }),
            voiced_noise_scale: Some(if male { 1.0 } else { 1.40 }),
            directivity_db: Some(if male { 2.15 } else { -0.60 }),
            chest_freq_hz: Some(200.0),
            sonorant_shade_scale: Some(if male { 1.0 } else { 1.35 }),
            glottal_slit_scale: Some(1.0),
            ..Default::default()
        };
        prof_v.apply_voice_profile(&neutral);
        let ya = render_voiced(&mut base, 0.30, 128);
        let yb = render_voiced(&mut prof_v, 0.30, 128);
        assert_eq!(ya, yb, "explicit neutral spoken profile diverged for {}", body.name);
    }
}

#[test]
fn v10_simo_extensions_hold_across_sample_rates_and_reset_cleanly() {
    use chimera::voice::human_voice::oversample_for;
    for &fs in &[16000.0, 24000.0, 48000.0, 96000.0] {
        let os = oversample_for(fs);
        for body in [BODY_MALE, BODY_FEMALE] {
            for ext in [
                VoiceProfile {
                    aspiration_hz: Some(900.0),
                    voiced_noise_scale: Some(0.25),
                    directivity_db: Some(-6.0),
                    chest_freq_hz: Some(110.0),
                    sonorant_shade_scale: Some(0.0),
                    glottal_slit_scale: Some(0.50),
                    ..Default::default()
                },
                VoiceProfile {
                    aspiration_hz: Some(4800.0),
                    voiced_noise_scale: Some(2.20),
                    directivity_db: Some(6.0),
                    chest_freq_hz: Some(340.0),
                    sonorant_shade_scale: Some(1.80),
                    glottal_slit_scale: Some(1.80),
                    ..Default::default()
                },
            ] {
                let mut hv = HumanVoice::new(fs, body, os);
                hv.set_spoken_english(true);
                hv.apply_voice_profile(&ext);
                let y = render_voiced(&mut hv, 0.25, 128);
                assert!(
                    y.iter().all(|s| s.is_finite() && s.abs() <= 1.05),
                    "extreme v10 blew up at fs={fs} ({})",
                    body.name
                );
            }
        }
    }
    let mut base = HumanVoice::new(48000.0, BODY_MALE, 2);
    base.set_spoken_english(true);
    let mut dirty = HumanVoice::new(48000.0, BODY_MALE, 2);
    dirty.set_spoken_english(true);
    dirty.apply_voice_profile(&VoiceProfile {
        aspiration_hz: Some(3600.0),
        voiced_noise_scale: Some(1.8),
        directivity_db: Some(4.0),
        chest_freq_hz: Some(140.0),
        sonorant_shade_scale: Some(0.2),
        glottal_slit_scale: Some(1.5),
        ..Default::default()
    });
    let _ = render_voiced(&mut dirty, 0.15, 128);
    let mut clean = HumanVoice::new(48000.0, BODY_MALE, 2);
    clean.set_spoken_english(true);
    clean.apply_voice_profile(&VoiceProfile {
        aspiration_hz: Some(3600.0),
        voiced_noise_scale: Some(1.8),
        directivity_db: Some(4.0),
        chest_freq_hz: Some(140.0),
        sonorant_shade_scale: Some(0.2),
        glottal_slit_scale: Some(1.5),
        ..Default::default()
    });
    clean.clear_voice_profile();
    let y0 = render_voiced(&mut base, 0.25, 128);
    let y1 = render_voiced(&mut clean, 0.25, 128);
    assert_eq!(y0, y1, "clear_voice_profile did not restore exact spoken baseline for v10 slots");

    use chimera::phonetics::ipa::tokenize_ipa;
    use chimera::phonetics::planner::{PlanOptions, plan_utterance};
    let segs = tokenize_ipa("ˈbɑːbə");
    let def_plan = plan_utterance(&segs, &PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(110.0), english_speech: true, ..Default::default() });
    let id_plan = plan_utterance(&segs, &PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(110.0), english_speech: true, stressed_dur_scale: Some(1.0), ..Default::default() });
    assert_eq!(def_plan.gestures.len(), id_plan.gestures.len());
    assert_eq!(def_plan.end, id_plan.end);
    let stretched = plan_utterance(&segs, &PlanOptions { body: BodyMix::MALE, t0: 0.05, f0: Some(110.0), english_speech: true, stressed_dur_scale: Some(1.25), ..Default::default() });
    assert_ne!(def_plan.end, stretched.end);
}

#[test]
fn emotion_overlays_parse_preserve_neutral_and_apply_physically() {
    assert_eq!(Emotion::NAMES, &["neutral", "happy", "angry", "sad", "surprise"]);
    assert_eq!(Emotion::parse(" Happy "), Some(Emotion::Happy));
    assert_eq!(Emotion::parse("unknown"), None);

    let base = VoiceProfile::default();
    assert_eq!(base.apply_emotion(Emotion::Neutral, false), base);
    for emo in [Emotion::Happy, Emotion::Angry, Emotion::Sad, Emotion::Surprise] {
        assert_eq!(
            base.apply_emotion_with_intensity(emo, false, 0.0),
            base,
            "{emo:?} at intensity=0.0 must be bit-identical to base"
        );
    }

    let happy = base.apply_emotion(Emotion::Happy, true);
    let angry = base.apply_emotion(Emotion::Angry, false);
    let sad = base.apply_emotion(Emotion::Sad, false);
    let surprise = base.apply_emotion(Emotion::Surprise, true);

    assert!(happy.f0_hz.unwrap() > 168.0 * 1.15 && happy.vowel_lip_round.unwrap() < 0.90);
    assert!(angry.pressure.unwrap() > 8.2 && angry.glottal_return_asym.unwrap() > 0.10);
    assert!(sad.rate.unwrap() < 0.85 && sad.epilarynx.unwrap() < 0.78);
    assert!(surprise.open_aspiration.unwrap() >= 0.16 && surprise.f0_hz.unwrap() > 168.0 * 1.14);

    // Continuous intensity monotonicity: 0.0 -> 0.5 -> 1.0 -> 1.4.
    let h05 = base.apply_emotion_with_intensity(Emotion::Happy, true, 0.5);
    let h14 = base.apply_emotion_with_intensity(Emotion::Happy, true, 1.4);
    assert!(168.0 < h05.f0_hz.unwrap() && h05.f0_hz.unwrap() < happy.f0_hz.unwrap() && happy.f0_hz.unwrap() < h14.f0_hz.unwrap());
    let s05 = base.apply_emotion_with_intensity(Emotion::Sad, false, 0.5);
    let s14 = base.apply_emotion_with_intensity(Emotion::Sad, false, 1.4);
    assert!(1.0 > s05.rate.unwrap() && s05.rate.unwrap() > sad.rate.unwrap() && sad.rate.unwrap() > s14.rate.unwrap());

    // Preset-relative overlays preserve speaker identity & apply register headroom on high soprano.
    let ml = VoiceProfile { f0_hz: Some(86.0), epilarynx: Some(0.95), tension: Some(0.50), ..Default::default() };
    let fc = VoiceProfile { f0_hz: Some(241.0), epilarynx: Some(0.52), tension: Some(0.36), ..Default::default() };
    assert_eq!(ml.apply_emotion(Emotion::Neutral, false), ml);
    assert_eq!(fc.apply_emotion(Emotion::Neutral, true), fc);
    let ml_happy = ml.apply_emotion(Emotion::Happy, false);
    let fc_happy = fc.apply_emotion(Emotion::Happy, true);
    assert!(fc_happy.f0_hz.unwrap() > ml_happy.f0_hz.unwrap() * 2.0);
    assert!(ml_happy.epilarynx.unwrap() > fc_happy.epilarynx.unwrap());
    // High soprano (241 Hz) receives smaller semitone lift than stock female (168 Hz) due to headroom scaling.
    assert!(fc_happy.f0_hz.unwrap() / 241.0 < happy.f0_hz.unwrap() / 168.0);

    for sr in [16000.0, 48000.0] {
        for (emo, mix, is_female) in [
            (Emotion::Happy, BODY_FEMALE, true),
            (Emotion::Angry, BODY_MALE, false),
            (Emotion::Sad, BODY_MALE, false),
            (Emotion::Surprise, BODY_FEMALE, true),
        ] {
            for intensity in [1.0, 1.4] {
                let mut v = HumanVoice::new(sr, mix, oversample_for(sr));
                v.set_spoken_english(true);
                v.apply_voice_profile(&VoiceProfile::default().apply_emotion_with_intensity(emo, is_female, intensity));
                let y = render_voiced(&mut v, 0.25, 128);
                assert!(y.iter().all(|s| s.is_finite()), "{emo:?} (k={intensity}) non-finite at {sr} Hz");
                assert!(y.iter().any(|s| s.abs() > 1e-4), "{emo:?} (k={intensity}) silent at {sr} Hz");
            }
        }
    }
}
