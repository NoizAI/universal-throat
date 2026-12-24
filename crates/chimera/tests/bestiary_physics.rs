//! Behavioural bioacoustic regression tests for upgraded Bestiary creatures
//! (`alligator`, `cat`, `songbird`): locks in every fixed physics & call bug so regressions
//! cannot slip back in unnoticed.

use chimera::analysis::fft::Fft;
use chimera::creatures::{CreatureVoice, creature_by_id};

const FS: f64 = 48000.0;

fn render_isolated_call(creature_id: &str, call_id: &str, fs: f64) -> Vec<f32> {
    let def = creature_by_id(creature_id).unwrap_or_else(|| panic!("missing creature {creature_id}"));
    let call_idx = def.call_index(call_id).unwrap_or_else(|| panic!("missing call {creature_id}/{call_id}"));
    let dur = def.calls[call_idx].keys.last().map_or(1.0, |k| k.t) + 0.45;
    let mut v = CreatureVoice::new(def, fs, &[]);
    let mut pre = vec![0.0f32; (0.04 * fs) as usize];
    v.render(&mut pre);
    v.play_call(call_idx, None, 1.0);
    let mut out = vec![0.0f32; (dur * fs).round() as usize];
    for block in out.chunks_mut(128) {
        v.render(block);
    }
    out
}

fn band_fractions(x: &[f32], fs: f64, edges: &[(f64, f64)]) -> Vec<f64> {
    let nfft = 8192usize;
    let hop = 4096usize;
    let fft = Fft::new(nfft);
    let mut total = 0.0f64;
    let mut sums = vec![0.0f64; edges.len()];
    let mut re = vec![0.0f64; nfft];
    let mut im = vec![0.0f64; nfft];
    let mut pos = 0usize;
    while pos + nfft <= x.len() {
        for i in 0..nfft {
            let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / nfft as f64).cos());
            re[i] = x[pos + i] as f64 * w;
            im[i] = 0.0;
        }
        fft.transform(&mut re, &mut im);
        let df = fs / nfft as f64;
        for k in 0..=nfft / 2 {
            let p = re[k] * re[k] + im[k] * im[k];
            let f = k as f64 * df;
            total += p;
            for (bi, &(lo, hi)) in edges.iter().enumerate() {
                if f >= lo && f < hi {
                    sums[bi] += p;
                }
            }
        }
        pos += hop;
    }
    sums.into_iter().map(|s| s / total.max(1e-30)).collect()
}

fn peak_and_rms(x: &[f32]) -> (f64, f64) {
    let pk = x.iter().fold(0.0f64, |m, &v| m.max((v as f64).abs()));
    let rms = (x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len().max(1) as f64).sqrt();
    (pk, rms)
}

#[test]
fn cat_purr_is_true_low_frequency_rumble_without_shaver_leak() {
    let x = render_isolated_call("cat", "purr", FS);
    assert!(x.iter().all(|v| v.is_finite()));
    let (pk, rms) = peak_and_rms(&x);
    assert!(rms > 0.03 && pk < 0.70, "cat purr level out of range: rms={rms:.4}, pk={pk:.3}");
    let fr = band_fractions(&x, FS, &[(0.0, 350.0), (1500.0, 24000.0)]);
    assert!(fr[0] > 0.90, "cat purr should stay below 350 Hz (got {:.1}%)", fr[0] * 100.0);
    assert!(fr[1] < 0.02, "cat purr leaked >1.5 kHz buzz ({:.1}%)", fr[1] * 100.0);
}

#[test]
fn cat_hiss_has_zero_voiced_mid_bleed_and_crisp_frication() {
    let x = render_isolated_call("cat", "hiss", FS);
    assert!(x.iter().all(|v| v.is_finite()));
    let (pk, rms) = peak_and_rms(&x);
    assert!(rms > 0.02 && pk < 0.90, "cat hiss level out of range: rms={rms:.4}, pk={pk:.3}");
    let fr = band_fractions(&x, FS, &[(250.0, 1200.0), (1500.0, 24000.0)]);
    assert!(fr[0] < 0.08, "cat hiss leaked voiced low-mid band ({:.1}%)", fr[0] * 100.0);
    assert!(fr[1] > 0.85, "cat hiss should concentrate in palatal 1.5k+ band ({:.1}%)", fr[1] * 100.0);
}

#[test]
fn alligator_hiss_has_no_step_pop_and_cavernous_spectrum() {
    let x = render_isolated_call("alligator", "hiss", FS);
    assert!(x.iter().all(|v| v.is_finite()));
    let (pk, rms) = peak_and_rms(&x);
    assert!(rms > 0.04, "alligator hiss too quiet: rms={rms:.4}");
    assert!(pk < 0.85, "alligator hiss clipped/popped (peak={pk:.3})");
    // Ensure the first 80 ms and final 350 ms have no FDTD step-discontinuity pop
    let head_pk = x[..(0.08 * FS) as usize].iter().fold(0.0f64, |m, &v| m.max((v as f64).abs()));
    let tail_pk = x[x.len() - (0.35 * FS) as usize..].iter().fold(0.0f64, |m, &v| m.max((v as f64).abs()));
    assert!(head_pk < 0.35, "alligator hiss start pop: head_pk={head_pk:.3}");
    assert!(tail_pk < 0.35, "alligator hiss end pop: tail_pk={tail_pk:.3}");
    let fr = band_fractions(&x, FS, &[(250.0, 8000.0), (8000.0, 24000.0)]);
    assert!(fr[0] > 0.70, "alligator hiss should sit in cavernous 250-8k band ({:.1}%)", fr[0] * 100.0);
    assert!(fr[1] < 0.08, "alligator hiss too harsh >8 kHz ({:.1}%)", fr[1] * 100.0);
}

#[test]
fn alligator_dance_keeps_infrasonic_body_weight_without_hiss() {
    let x = render_isolated_call("alligator", "dance", FS);
    assert!(x.iter().all(|v| v.is_finite()));
    let (pk, rms) = peak_and_rms(&x);
    assert!(rms > 0.03 && pk < 0.75, "alligator dance level out of range: rms={rms:.4}, pk={pk:.3}");
    let fr = band_fractions(&x, FS, &[(0.0, 250.0), (2000.0, 24000.0)]);
    assert!(fr[0] > 0.90, "alligator dance should stay below 250 Hz ({:.1}%)", fr[0] * 100.0);
    assert!(fr[1] < 0.02, "alligator dance leaked >2 kHz hiss ({:.1}%)", fr[1] * 100.0);
}

#[test]
fn songbird_damps_rigid_beak_shriek_and_renders_clean_calls() {
    for call in ["flute", "trill", "chirps", "buzz"] {
        let x = render_isolated_call("songbird", call, FS);
        assert!(x.iter().all(|v| v.is_finite()), "songbird/{call} non-finite");
        let (pk, rms) = peak_and_rms(&x);
        assert!(rms > 0.025 && pk < 0.85, "songbird/{call} out of range: rms={rms:.4}, pk={pk:.3}");
        let fr = band_fractions(&x, FS, &[(8000.0, 24000.0)]);
        assert!(fr[0] < 0.45, "songbird/{call} shrieked >8 kHz ({:.1}%)", fr[0] * 100.0);
    }
}

#[test]
fn wolf_growl_has_chest_weight_and_howl_stays_rounded() {
    let howl = render_isolated_call("wolf", "howl", FS);
    let growl = render_isolated_call("wolf", "growl", FS);
    assert!(howl.iter().all(|v| v.is_finite()) && growl.iter().all(|v| v.is_finite()));
    let (hpk, hrms) = peak_and_rms(&howl);
    let (gpk, grms) = peak_and_rms(&growl);
    assert!(hrms > 0.04 && hpk < 0.85, "wolf howl level out of range: rms={hrms:.4} pk={hpk:.3}");
    assert!(grms > 0.03 && gpk < 0.85, "wolf growl level out of range: rms={grms:.4} pk={gpk:.3}");
    let gfr = band_fractions(&growl, FS, &[(0.0, 250.0)]);
    assert!(gfr[0] > 0.20, "wolf growl should carry deep chest energy <250 Hz ({:.1}%)", gfr[0] * 100.0);
}

#[test]
fn frog_croak_and_scream_are_balanced_without_limiter_clip() {
    let jug = render_isolated_call("frog", "jugorum", FS);
    let scr = render_isolated_call("frog", "scream", FS);
    let (jpk, jrms) = peak_and_rms(&jug);
    let (spk, srms) = peak_and_rms(&scr);
    assert!(jrms > 0.03 && jpk < 0.85, "frog jugorum out of range: rms={jrms:.4} pk={jpk:.3}");
    assert!(srms > 0.03 && spk < 0.85, "frog scream clipped/out of range: rms={srms:.4} pk={spk:.3}");
    let diff_db = (20.0 * (srms / jrms).log10()).abs();
    assert!(diff_db < 10.0, "frog scream vs jugorum loudness imbalance too wide: {diff_db:.1} dB");
}

#[test]
fn elk_chuckle_has_no_whistle_leak_and_seal_chug_is_audible() {
    let chuckle = render_isolated_call("elk", "chuckle", FS);
    let (_, crms) = peak_and_rms(&chuckle);
    assert!(crms > 0.025, "elk chuckle too quiet: rms={crms:.4}");
    let cfr = band_fractions(&chuckle, FS, &[(0.0, 250.0), (2000.0, 24000.0)]);
    assert!(cfr[0] > 0.40, "elk chuckle should stay low-pitched ({:.1}%)", cfr[0] * 100.0);
    assert!(cfr[1] < 0.20, "elk chuckle leaked >2 kHz whistle ({:.1}%)", cfr[1] * 100.0);

    let chug = render_isolated_call("seal", "chug", FS);
    let (spk, srms) = peak_and_rms(&chug);
    assert!(srms > 0.025 && spk < 0.85, "seal chug out of range: rms={srms:.4} pk={spk:.3}");
}

#[test]
fn elephant_rumble_and_trumpet_stay_clean_and_distinct() {
    let rumble = render_isolated_call("elephant", "rumble", FS);
    let trumpet = render_isolated_call("elephant", "trumpet", FS);
    let (rpk, rrms) = peak_and_rms(&rumble);
    let (tpk, trms) = peak_and_rms(&trumpet);
    assert!(rrms > 0.04 && rpk < 0.90, "elephant rumble out of range: rms={rrms:.4} pk={rpk:.3}");
    assert!(trms > 0.04 && tpk < 0.95, "elephant trumpet out of range: rms={trms:.4} pk={tpk:.3}");
    let rfr = band_fractions(&rumble, FS, &[(0.0, 250.0)]);
    let tfr = band_fractions(&trumpet, FS, &[(250.0, 8000.0)]);
    assert!(rfr[0] > 0.85, "elephant rumble should stay sub-250 Hz ({:.1}%)", rfr[0] * 100.0);
    assert!(tfr[0] > 0.75, "elephant trumpet should project brassy 250-8k ({:.1}%)", tfr[0] * 100.0);
}

#[test]
fn all_eight_upgraded_creatures_hold_across_device_sample_rates() {
    for id in ["songbird", "cat", "alligator", "wolf", "frog", "elephant", "elk", "seal"] {
        let def = creature_by_id(id).unwrap();
        for &fs in &[16000.0, 44100.0, 48000.0, 96000.0] {
            let mut v = CreatureVoice::new(def, fs, &[]);
            v.play_call(0, None, 1.0);
            let mut out = vec![0.0f32; (0.6 * fs) as usize];
            for block in out.chunks_mut(128) {
                v.render(block);
            }
            assert!(out.iter().all(|x| x.is_finite()), "{id} non-finite at {fs} Hz");
            let (_, rms) = peak_and_rms(&out);
            assert!(rms > 1e-3, "{id} silent at {fs} Hz (rms={rms:.3e})");
        }
    }
}
