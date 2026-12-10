//! Spoken-English flat slits: /f/ is a broad labiodental hiss, not the dark band it
//! shared with /h/, and /θ/ is not given /s/'s teeth source.
use chimera::anatomy::human::BodyMix;
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};

const FS: f64 = 48000.0;

fn render(ipa: &str, body: &str, f0: f64) -> (chimera::phonetics::Plan, Vec<f32>) {
    let mix: BodyMix = body.into();
    let plan = plan_utterance(
        &tokenize_ipa(ipa),
        &PlanOptions { body: mix, t0: 0.05, f0: Some(f0), rate: Some(0.86), english_speech: true, ..Default::default() },
    );
    let mut v = HumanVoice::new(FS, mix.body(), 2);
    v.set_spoken_english(true);
    v.set_source(&SourcePatch::f0(f0));
    v.schedule(&plan.gestures);
    let mut out = vec![0.0f32; (FS * (plan.end + 0.2)).round() as usize];
    for chunk in out.chunks_mut(128) {
        v.render(chunk);
    }
    (plan, out)
}

fn hilo(x: &[f32], t0: f64, t1: f64) -> f64 {
    let i0 = ((t0 + 0.2 * (t1 - t0)) * FS) as usize;
    let i1 = ((t0 + 0.8 * (t1 - t0)) * FS) as usize;
    let seg = &x[i0.min(x.len())..i1.min(x.len())];
    let n = seg.len().max(64);
    let mut re: Vec<f64> = seg.iter().enumerate().map(|(i, s)| {
        let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos();
        *s as f64 * w
    }).collect();
    if re.len() < n {
        re.resize(n, 0.0);
    }
    let mut lo = 0.0;
    let mut hi = 0.0;
    for k in 1..n / 2 {
        let freq = k as f64 * FS / n as f64;
        if freq >= 12000.0 {
            break;
        }
        let mut rr = 0.0;
        let mut ii = 0.0;
        for (i, a) in re.iter().enumerate() {
            let ang = -2.0 * std::f64::consts::PI * (k * i) as f64 / n as f64;
            rr += a * ang.cos();
            ii += a * ang.sin();
        }
        let p = rr * rr + ii * ii;
        if (200.0..2000.0).contains(&freq) {
            lo += p;
        } else if (4000.0..8000.0).contains(&freq) {
            hi += p;
        }
    }
    10.0 * ((hi + 1e-20) / (lo + 1e-20)).log10()
}

#[test]
fn spoken_f_is_brighter_than_h_and_still_audible() {
    for (body, f0) in [("male", 112.0), ("female", 205.0)] {
        let (pf, xf) = render("fˈæn", body, f0);
        let (ph, xh) = render("hˈæt", body, f0);
        let f = pf.segments.iter().find(|s| s.ipa == "f").unwrap();
        let h = ph.segments.iter().find(|s| s.ipa == "h").unwrap();
        let fv = pf.segments.iter().find(|s| s.kind == "vowel").unwrap();
        let f_hi = hilo(&xf, f.t0, f.t1);
        let h_hi = hilo(&xh, h.t0, h.t1);
        let i0 = ((f.t0 + 0.02) * FS) as usize;
        let i1 = ((f.t1 - 0.01) * FS) as usize;
        let j0 = ((fv.t0 + 0.03) * FS) as usize;
        let j1 = ((fv.t1 - 0.02) * FS) as usize;
        let rms = |x: &[f32], a: usize, b: usize| {
            let s = &x[a.min(x.len())..b.min(x.len())];
            (s.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / s.len().max(1) as f64).sqrt()
        };
        let rel = 20.0 * (rms(&xf, i0, i1) / rms(&xf, j0, j1).max(1e-8)).log10();
        assert!(f_hi > h_hi + 6.0, "{body}: /f/ hi/lo {f_hi:.1} dB should clear /h/ {h_hi:.1} dB");
        assert!(rel > -34.0, "{body}: /f/ is too quiet ({rel:.1} dB re the vowel)");
    }
}
