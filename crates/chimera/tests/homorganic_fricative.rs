//! A stop released into a homorganic fricative used to seal on the fricative.
//! The tip was still climbing to the closure when the stop's span ended, so the
//! contact landed on /s/ and the groove stayed shut for the first ~40 ms
//! ("sweet stone": the /s/ of stone ~10 dB down in 3–8 kHz, heard as "tone" / "brown").
use chimera::anatomy::human::{ArticKey, ArticPatch, BodyMix};
use chimera::phonetics::english::EnglishG2P;
use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
use chimera::phonetics::Plan;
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

fn narrowest(v: &HumanVoice) -> f64 {
    let mut m = f64::INFINITY;
    for &a in v.airway.ph_min.iter().chain(v.airway.or_min.iter()) {
        if a > 0.0 && a < m {
            m = a;
        }
    }
    if m.is_finite() { m } else { 0.0 }
}

fn speak(text: &str, body: &str, f0: f64) -> (Plan, Vec<(f64, f64)>) {
    let mut g = EnglishG2P::new();
    g.load_dict(&dict());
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
    let mix: BodyMix = body.into();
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
    let n = (FS * (plan.end + 0.25)).round() as usize;
    let mut buf = vec![0.0f32; BLOCK];
    let mut done = 0usize;
    let mut frames = Vec::new();
    while done < n {
        let take = BLOCK.min(n - done);
        v.render(&mut buf[..take]);
        done += take;
        frames.push((v.clock, narrowest(&v)));
    }
    (plan, frames)
}

fn area_at(frames: &[(f64, f64)], t: f64) -> f64 {
    frames.iter().min_by(|a, b| (a.0 - t).abs().total_cmp(&(b.0 - t).abs())).unwrap().1
}

#[test]
fn an_s_after_a_homorganic_stop_is_already_a_groove() {
    for (body, f0) in [("male", 112.0), ("female", 205.0)] {
        let (plan, frames) = speak("A fast window paints the sweet stone.", body, f0);
        let segs = &plan.segments;
        let stone = segs.iter().enumerate().find(|(i, s)| {
            s.ipa == "s" && *i + 1 < segs.len() && segs[*i + 1].ipa == "t" && *i > 0 && segs[*i - 1].ipa == "t"
        });
        let (i, s) = stone.unwrap_or_else(|| panic!("{body}: no /t s t/ for stone"));
        // The groove gesture is the release, not a closure that arrives with the /s/.
        let groove = plan.gestures.iter().find(|g| {
            g.label_str() == "s" && g.targets.get(ArticKey::TtY).is_some() && g.t0 < s.t0 && g.t1 >= s.t0
        });
        let groove = groove.unwrap_or_else(|| panic!("{body}: /s/ has no early groove gesture"));
        assert!(s.t0 - groove.t0 >= 0.025, "{body}: groove starts only {:.0} ms before /s/", 1000.0 * (s.t0 - groove.t0));
        let open = area_at(&frames, s.t0 + 0.008);
        assert!(open > 0.05, "{body}: /s/ of stone is sealed at +8 ms ({open:.3} cm²)");
        let stop = &segs[i - 1];
        let sealed = frames.iter().filter(|(t, _)| *t >= stop.t0 && *t < stop.t1).map(|(_, a)| *a).fold(f64::INFINITY, f64::min);
        assert!(sealed < 0.02, "{body}: the /t/ before stone never seals ({sealed:.3} cm²)");
        // An /s/ that does not follow a stop keeps the same groove (fast).
        let fast = segs.iter().find(|s| s.ipa == "s" && s.t0 < 1.0).unwrap();
        let mid = area_at(&frames, (fast.t0 + fast.t1) / 2.0);
        assert!((0.05..0.15).contains(&mid), "{body}: fast /s/ groove left the sibilant range ({mid:.3} cm²)");
    }
}
