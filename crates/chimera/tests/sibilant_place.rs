//! The female /ʃ/ constriction sits on an oral-section boundary. Naming it by the section centre
//! jumps `behind` by 0.6 body-cm when an open vowel draws it across, and the teeth weight falls
//! from 1 into `1 − smooth(2.6, 4.0)` while the groove's area does not change (experiment 201).
use chimera::anatomy::human::{ArticKey, ArticPatch, BODY_FEMALE};
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::voice::human_airway::HumanAirway;
use chimera::voice::human_voice::{HumanVoice, SourcePatch};

const FS: f64 = 48000.0;
const BLOCK: usize = 64;

fn teeth_gain(air: &HumanAirway) -> f64 {
    let srcs = air.net.noise_sources();
    if srcs.len() >= 3 {
        srcs[srcs.len() - 1].gain
    } else {
        0.0
    }
}

/// Narrowest open section, and its minimum area.
fn narrowest(air: &HumanAirway) -> Option<(isize, f64)> {
    let mut min_a = f64::INFINITY;
    let mut min_i = -1isize;
    for i in 0..air.n_ph + air.n_or {
        let area = if i < air.n_ph {
            air.ph_min[i]
        } else {
            air.or_min[i - air.n_ph]
        };
        if area > 0.0 && area < min_a {
            min_a = area;
            min_i = i as isize;
        }
    }
    (min_i >= 0).then_some((min_i, min_a))
}

/// Held-groove frames of a female affricate: `(section, area, teeth gain)`.
fn groove(ipa: &str) -> Vec<(isize, f64, f64)> {
    let plan = plan_utterance(
        &tokenize_ipa(ipa),
        &PlanOptions {
            body: "female".into(),
            t0: 0.05,
            f0: Some(205.0),
            rate: Some(0.88),
            english_speech: true,
            ..Default::default()
        },
    );
    let mut v = HumanVoice::new(FS, BODY_FEMALE, 2);
    v.set_source(&SourcePatch::f0(205.0));
    let mut rest = ArticPatch::default();
    rest.set(ArticKey::Epilarynx, 0.8);
    v.set_articulation(&rest, None);
    v.artic.snap(&rest);
    let x = v.artic.x;
    v.airway.apply(&x, 0.0);
    v.airway.net.snap_to_targets();
    v.schedule(&plan.gestures);
    let n = (FS * (plan.end + 0.2)) as usize;
    let mut buf = vec![0.0f32; BLOCK];
    let mut done = 0usize;
    let mut out = Vec::new();
    while done < n {
        v.render(&mut buf);
        done += BLOCK;
        if let Some((i, a)) = narrowest(&v.airway) {
            // the held postalveolar groove, not the closure and not the vowel
            if (0.12..0.22).contains(&a) {
                out.push((i, a, teeth_gain(&v.airway)));
            }
        }
    }
    out
}

#[test]
fn female_sh_does_not_lose_the_teeth_when_its_section_changes() {
    for ipa in ["tʃɛɹ", "tʃɑ"] {
        let frames = groove(ipa);
        let mut saw = false;
        for w in frames.windows(2) {
            let (i0, a0, g0) = w[0];
            let (i1, a1, g1) = w[1];
            if i1 != i0 && (a1 - a0).abs() < 0.01 && g0 > 1e-6 {
                saw = true;
                let ratio = g1 / g0;
                println!(
                    "{ipa}: section {i0} → {i1}, area {a0:.4} → {a1:.4}, teeth gain ×{ratio:.3}"
                );
                assert!(
                    ratio > 0.85,
                    "{ipa}: teeth gain ×{ratio:.3} when the section changed and the groove did not"
                );
            }
        }
        assert!(
            saw,
            "{ipa}: the held groove never crossed a section boundary"
        );
    }
}
