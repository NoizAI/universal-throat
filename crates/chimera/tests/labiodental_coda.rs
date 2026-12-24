//! Regression tests for word-final / post-front-vowel `/f/` (`f_final`).
//!
//! Three coupled bugs caused coda `/f/` after `/i ɪ/` ("reef", "chief", "cliff", "stiff")
//! to be misheard as `/θ/` or `/s/` (~59% HuBERT / ~91% Meta error):
//! 1. `human.rs` dropped the open-front floor past the tucked lower lip by `3.5 * k`,
//!    adding ~1.3 cm of vertical centreline arc (`lip_s - teeth_s = 1.61 body-cm`, 8.9 cm²
//!    megaphone with a ~5.4 kHz quarter-wave sibilant resonance).
//! 2. With the front cavity shortened to realistic labiodental depth (`2.0 * k`), the slit
//!    lands on the final oral branch (`fwd == src`), where the slit's own 1/A inertance and
//!    quadratic kinetic loss choked radiated frication without `self_comp`.
//! 3. After a vowel/sonorant, the 10 Hz `Labiodental` articulator closed too late when started
//!    only 8 ms before `/f/`, leaving the vowel without a labial transition and `/f/` unclosed
//!    for its first ~25 ms.
use chimera::anatomy::human::{ArticKey, ArticPatch, BodyMix, HumanFrame, HumanVocalTract, NEUTRAL};
use chimera::phonetics::english::EnglishG2P;
use chimera::phonetics::inventory::phoneme;
use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use std::io::Read;

const FS: f64 = 48000.0;
const BLOCK: usize = 64;

fn dict() -> String {
    let path = format!("{}/../../web/public/data/cmudict.txt.gz", env!("CARGO_MANIFEST_DIR"));
    let gz = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut text = String::new();
    flate2::read::GzDecoder::new(&gz[..]).read_to_string(&mut text).unwrap();
    text
}

fn narrowest_oral(v: &HumanVoice) -> f64 {
    v.airway.or_min.iter().copied().filter(|&a| a > 0.0).fold(f64::INFINITY, f64::min)
}

#[test]
fn labiodental_front_cavity_is_not_a_sibilant_horn() {
    for body_name in ["male", "female"] {
        let mix: BodyMix = body_name.into();
        let body = mix.body();
        let mut tract = HumanVocalTract::new(body);
        let mut frame = HumanFrame::default();
        let mut full = NEUTRAL;
        if let Some(def) = phoneme("f", mix) {
            for (k, val) in def.targets.iter() {
                full.set(k, val);
            }
        }
        tract.compute(&full, &mut frame);
        let front_len = (frame.lip_s - frame.teeth_s) / body.scale;
        // Previously 1.61 body-cm (5.4 kHz quarter-wave resonance); must stay < 1.0 body-cm.
        assert!(
            front_len < 1.0 && front_len > 0.4,
            "{body_name} /f/: front cavity lip_s - teeth_s = {front_len:.3} body-cm (expected 0.4..1.0)"
        );
    }
}

#[test]
fn coda_f_after_high_front_vowel_closes_on_time_and_radiates() {
    let mut g = EnglishG2P::new();
    g.load_dict(&dict());
    for (body, f0) in [("male", 112.0), ("female", 205.0)] {
        for text in ["coral reef", "stiff cliff"] {
            let phrases = g.to_phrases(text);
            let inputs: Vec<PhraseInput> = phrases
                .iter()
                .map(|p| PhraseInput { segments: p.segments.clone(), intonation: Some(p.intonation), pause: Some(p.pause) })
                .collect();
            let plan = plan_phrases(
                &inputs,
                &PlanOptions {
                    body: body.into(),
                    t0: 0.05,
                    f0: Some(f0),
                    rate: Some(0.88),
                    english_speech: true,
                    ..Default::default()
                },
            );
            let f_seg = plan.segments.iter().rfind(|s| s.ipa == "f").unwrap_or_else(|| panic!("{body} {text}: no coda /f/"));
            // Post-vowel /f/ must start its labiodental tuck early (>= 20 ms before t0).
            let early_f = plan.gestures.iter().find(|gest| {
                gest.label_str() == "f" && gest.targets.get(ArticKey::Labiodental).is_some() && gest.t0 <= f_seg.t0 - 0.020 && gest.t1 >= f_seg.t0
            });
            assert!(early_f.is_some(), "{body} {text}: coda /f/ lacks early labiodental gesture before {:.3}s", f_seg.t0);

            let mix: BodyMix = body.into();
            let k2 = mix.body().scale * mix.body().scale;
            let mut v = HumanVoice::new(FS, mix.body(), 2);
            v.set_source(&SourcePatch::f0(f0));
            let mut rest = ArticPatch::default();
            rest.set(ArticKey::Epilarynx, 0.8);
            v.set_articulation(&rest, None);
            v.artic.snap(&rest);
            let x = v.artic.x;
            v.airway.apply(&x, 0.0);
            v.airway.net.snap_to_targets();
            v.schedule(&plan.gestures);

            let n = (FS * (plan.end + 0.15)).round() as usize;
            let mut pcm = Vec::with_capacity(n);
            let mut buf = [0.0f32; BLOCK];
            let mut area_at_15ms = f64::INFINITY;
            let mut saw_compensated_self_branch = false;
            let mut done = 0usize;
            while done < n {
                let take = BLOCK.min(n - done);
                v.render(&mut buf[..take]);
                pcm.extend_from_slice(&buf[..take]);
                done += take;
                let t = v.clock;
                if (t - (f_seg.t0 + 0.015)).abs() < (BLOCK as f64 / FS) {
                    area_at_15ms = area_at_15ms.min(narrowest_oral(&v));
                }
                if t >= f_seg.t0 + 0.02 && t <= f_seg.t1 - 0.01 {
                    for s in v.airway.net.noise_sources() {
                        if s.fwd == s.src && s.gain > 0.0 {
                            saw_compensated_self_branch = true;
                        }
                    }
                }
            }

            assert!(
                area_at_15ms < 0.22 * k2,
                "{body} {text}: coda /f/ still unclosed at +15 ms (min oral area {:.3} cm², k²={k2:.3})",
                area_at_15ms
            );
            assert!(saw_compensated_self_branch, "{body} {text}: expected self-branch constriction noise on coda /f/");

            // Coda /f/ must radiate audibly relative to its preceding vowel (not choked into silence/DEL).
            let f_idx = plan.segments.iter().rposition(|s| s.ipa == "f").unwrap();
            let v_seg = &plan.segments[f_idx - 1];
            let rms_of = |t0: f64, t1: f64| -> f64 {
                let i0 = (t0 * FS) as usize;
                let i1 = (t1 * FS).min(pcm.len() as f64) as usize;
                (pcm[i0..i1].iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (i1 - i0).max(1) as f64).sqrt()
            };
            let rms_v = rms_of(v_seg.t0 + 0.015, (v_seg.t1 - 0.010).max(v_seg.t0 + 0.02));
            let rms_f = rms_of(f_seg.t0 + 0.015, (f_seg.t1 - 0.010).max(f_seg.t0 + 0.02));
            let db_rel = 20.0 * (rms_f / rms_v.max(1e-9)).max(1e-9).log10();
            assert!(
                db_rel > -34.0,
                "{body} {text}: coda /f/ too quiet ({db_rel:.1} dB rel preceding vowel, rms_f={rms_f:.5}, rms_v={rms_v:.5})"
            );
        }
    }
}
