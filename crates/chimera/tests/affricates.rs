//! A voiceless affricate is a closure, then a release straight into frication that lasts until the
//! voicing starts (experiment 22). Its constriction used to let go 40 ms before the folds closed: a
//! short /ʃ/ and then an [h], heard as a stop and an [h] ("chain" as "king"). A voiced one is the same with
//! a closure that starts voiced (experiment 29).
use chimera::anatomy::human::{BODY_FEMALE, BODY_MALE, HumanBody};
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::voice::human_voice::{HumanVoice, SourcePatch};

const FS: f64 = 48000.0;
const FRAME: usize = 480;

/// Per 10 ms frame: the level (dB), and the share (dB) left by two one-pole low-passes at 1 kHz.
/// /ʃ/, with its peak above 2 kHz, loses most of its energy to them; an [h] and a vowel don't.
fn frames(x: &[f32]) -> Vec<(f64, f64)> {
    let a = 1.0 - (-2.0 * std::f64::consts::PI * 1000.0 / FS).exp();
    let (mut y1, mut y2) = (0.0f64, 0.0f64);
    x.chunks_exact(FRAME)
        .map(|f| {
            let (mut all, mut low) = (1e-20f64, 1e-20f64);
            for s in f {
                let s = f64::from(*s);
                y1 += a * (s - y1);
                y2 += a * (y1 - y2);
                all += s * s;
                low += y2 * y2;
            }
            (10.0 * (all / FRAME as f64).log10(), 10.0 * (low / all).log10())
        })
        .collect()
}

/// A VCV's frames, with where its affricate's span falls, in frames.
fn say(ipa: &str, affricate: &str, body: HumanBody, name: &str, f0: f64) -> (Vec<(f64, f64)>, f64, f64) {
    let plan = plan_utterance(&tokenize_ipa(ipa), &PlanOptions { body: name.into(), t0: 0.05, f0: Some(f0), ..Default::default() });
    let span = plan.segments.iter().find(|s| s.ipa == affricate).unwrap();
    let (t0, t1) = (span.t0, span.t1);
    let mut v = HumanVoice::new(FS, body, 2);
    v.set_source(&SourcePatch::f0(f0));
    v.schedule(&plan.gestures);
    let mut out = vec![0.0f32; (FS * (plan.end + 0.3)).round() as usize];
    for chunk in out.chunks_mut(128) {
        v.render(chunk);
    }
    (frames(&out), t0, t1)
}

/// How long the frication lasts (ms), and how long after it the voice arrives (ms).
fn frication(fr: &[(f64, f64)], t0: f64, t1: f64, name: &str) -> (usize, usize) {
    let at = |t: f64| (t * FS / FRAME as f64) as usize;
    let vowel = fr[at(t1 + 0.1)..at(t1 + 0.14)].iter().map(|f| f.0).fold(f64::MIN, f64::max);
    let fric: Vec<usize> = (at(t0)..at(t1 + 0.1)).filter(|&i| fr[i].1 < -10.0 && fr[i].0 > vowel - 30.0).collect();
    let (first, last) = (*fric.first().unwrap_or_else(|| panic!("{name}: no frication")), *fric.last().unwrap());
    // the voice: as loud as the vowel, and with its energy below 1 kHz. Level alone would take a
    // loud frication for the vowel, and report no gap whatever follows it.
    let voiced = (last + 1..fr.len()).find(|&i| fr[i].0 > vowel - 8.0 && fr[i].1 >= -10.0).unwrap();
    ((last - first + 1) * 10, (voiced - last - 1) * 10)
}

/// The detector itself: a frication as loud as the vowel, then a quiet [h], then the vowel.
#[test]
fn the_gap_measure_sees_an_h_after_a_loud_frication() {
    let at = |t: f64| (t * FS / FRAME as f64) as usize;
    let (t0, t1) = (0.1, 0.2);
    let mut fr = vec![(-60.0, 0.0); at(0.6)];
    fr[at(t0)..at(t1)].fill((-16.0, -20.0)); // frication, with little below 1 kHz
    fr[at(t1)..at(t1 + 0.12)].fill((-35.0, -3.0)); // 120 ms of a quiet [h]
    fr[at(t1 + 0.12)..].fill((-15.0, -1.0)); // the vowel
    let (length, gap) = frication(&fr, t0, t1, "made up");
    assert_eq!((length, gap), (100, 120), "frication {length} ms, then {gap} ms to the voice");
}

const VOICES: [(HumanBody, &str, f64); 2] = [(BODY_MALE, "male", 112.0), (BODY_FEMALE, "female", 205.0)];

#[test]
fn a_voiceless_affricates_frication_runs_into_the_vowel_with_no_h_after_it() {
    for (body, name, f0) in VOICES {
        let (fr, t0, t1) = say("ˈɑtʃɑ", "tʃ", body, name, f0);
        let (length, gap) = frication(&fr, t0, t1, name);
        println!("{name}: frication {length} ms, then {gap} ms to the voice");
        assert!(length >= 50, "{name}: frication lasts {length} ms (real /tʃ/: 50-80)");
        assert!(gap <= 20, "{name}: {gap} ms between the frication and the voice");
    }
}

/// A voiced affricate has frication too (experiment 29). Its folds stayed together, so voicing ran through
/// a release with no audible frication, MFA called that the vowel, and /dʒ/ read half its length. What sets
/// it apart from /tʃ/ is that the voice carries into its closure and fades there, where /tʃ/'s folds have
/// parted and its closure starts with a breath. The closing's frames: their least share below 1 kHz.
#[test]
fn a_voiced_affricate_closes_on_the_voice_and_releases_into_frication() {
    let at = |t: f64| (t * FS / FRAME as f64) as usize;
    let closing = |f: &[(f64, f64)], t: f64| f[at(t - 0.01)..at(t + 0.03)].iter().map(|x| x.1).fold(f64::MAX, f64::min);
    for (body, name, f0) in VOICES {
        let (fr, t0, t1) = say("ˈɑdʒɑ", "dʒ", body, name, f0);
        let (length, gap) = frication(&fr, t0, t1, name);
        let (tsh, s0, _) = say("ˈɑtʃɑ", "tʃ", body, name, f0);
        let (voiced, breathy) = (closing(&fr, t0), closing(&tsh, s0));
        println!("{name}: frication {length} ms, then {gap} ms to the voice; closing's share below 1 kHz {voiced:.1} dB, /tʃ/ {breathy:.1} dB");
        assert!(length >= 30, "{name}: frication lasts {length} ms (the speakers' /dʒ/: about 45-60)");
        assert!(gap <= 20, "{name}: {gap} ms between the frication and the voice");
        assert!(voiced > breathy + 3.0, "{name}: closing's share below 1 kHz {voiced:.1} dB, /tʃ/ {breathy:.1} dB");
    }
}

/// Postalveolar affricates and fricatives carry a domed anterior tongue-body gesture so following
/// back vowels (/u/) do not pull the dorsum back through the frication (experiment 203).
#[test]
fn postalveolar_affricate_domes_tongue_body() {
    let plan = plan_utterance(
        &tokenize_ipa("ˈdʒus"),
        &PlanOptions { body: "female".into(), t0: 0.05, rate: Some(0.88), english_speech: true, ..Default::default() },
    );
    assert!(plan.gestures.iter().any(|g| g.label_str() == "postalv-dome"), "missing postalv-dome gesture on /dʒ/");
}

#[test]
fn english_reading_opens_the_lips_on_sh_and_the_jh_release() {
    use chimera::anatomy::human::ArticKey;

    let phones = tokenize_ipa("aʃaʒatʃadʒa");
    for (english_speech, ipa_input, sung, width) in [
        (true, false, false, 0.50),
        (true, true, false, 0.20),
        (true, false, true, 0.20),
        (false, false, false, 0.20),
    ] {
        let plan = plan_utterance(&phones, &PlanOptions { english_speech, ipa_input, sung: Some(sung), ..Default::default() });
        for (phone, expected) in [
            ("ʃ", &[width][..]),
            ("ʒ", &[0.20][..]),
            ("tʃ", &[0.20, 0.20][..]),
            ("dʒ", &[0.20, width][..]),
        ] {
            let actual: Vec<_> = plan.gestures.iter()
                .filter(|g| g.label_str() == phone)
                .filter_map(|g| g.targets.get(ArticKey::LipWidth))
                .collect();
            assert_eq!(actual, expected, "{phone} (english={english_speech}, ipa={ipa_input}, sung={sung})");
        }
    }
}

/// *green chair* and *fed chopped* lost the stop in /tʃ/: after /n/ the velum was still ~0.33 cm²
/// open through the first 20 ms of the closure, and after /d/ the tip was still sliding, so both
/// hissed and read as /ʃ/ (experiment 206). The nasal stays nasal; the release is untouched.
#[test]
fn an_affricate_closure_is_silent_after_a_nasal_and_after_a_stop() {
    use chimera::phonetics::english::EnglishG2P;
    use chimera::phonetics::planner::{PhraseInput, plan_phrases};

    let mut g = EnglishG2P::new();
    g.load_dict("the\tDH AH0\ngreen\tG R IY1 N\nchair\tCH EH1 R\nfed\tF EH1 D\nchopped\tCH AA1 P T\ncorn\tK AO1 R N\n");
    let say = |text: &str, body: HumanBody, name: &str, f0: f64| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        let plan = plan_phrases(
            &inputs,
            &PlanOptions { body: name.into(), t0: 0.05, f0: Some(f0), rate: Some(0.88), english_speech: true, ..Default::default() },
        );
        let mut v = HumanVoice::new(FS, body, 2);
        v.set_source(&SourcePatch::f0(f0));
        v.schedule(&plan.gestures);
        let n = (FS * (plan.end + 0.2)).round() as usize;
        let mut out = vec![0.0f32; n];
        let mut port = Vec::with_capacity(n / 64 + 1);
        let mut i = 0;
        while i < n {
            let m = 64.min(n - i);
            v.render(&mut out[i..i + m]);
            port.push(v.airway.frame.as_ref().map_or(0.0, |f| f.velum_port));
            i += m;
        }
        (plan, out, port)
    };
    // 2–8 kHz, two one-poles each side, so a hiss in the closure shows up and a voice bar does not.
    let band = |x: &[f32]| {
        let ah = (-2.0 * std::f64::consts::PI * 2000.0 / FS).exp();
        let al = 1.0 - (-2.0 * std::f64::consts::PI * 8000.0 / FS).exp();
        let (mut h1, mut h2, mut x1, mut x2, mut l1, mut l2) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
        x.iter()
            .map(|s| {
                let s = f64::from(*s);
                h1 = ah * (h1 + s - x1);
                x1 = s;
                h2 = ah * (h2 + h1 - x2);
                x2 = h1;
                l1 += al * (h2 - l1);
                l2 += al * (l1 - l2);
                l2
            })
            .collect::<Vec<_>>()
    };
    let rms = |x: &[f64], a: f64, b: f64| {
        let (i0, i1) = ((a * FS) as usize, (b * FS) as usize);
        let w = &x[i0.min(x.len())..i1.min(x.len())];
        (w.iter().map(|v| v * v).sum::<f64>() / w.len().max(1) as f64).sqrt()
    };
    let port_at = |port: &[f64], a: f64, b: f64| {
        let (i0, i1) = ((a * FS / 64.0) as usize, (b * FS / 64.0) as usize);
        let w = &port[i0.min(port.len())..i1.max(i0 + 1).min(port.len())];
        w.iter().sum::<f64>() / w.len().max(1) as f64
    };
    for (body, name, f0) in VOICES {
        let (plan, out, port) = say("The green chair.", body, name, f0);
        let n = plan.segments.iter().find(|s| s.ipa == "n").unwrap();
        let ch = plan.segments.iter().find(|s| s.ipa == "tʃ").unwrap();
        let velum = plan.gestures.iter().find(|g| g.label_str() == "velum").unwrap();
        assert!((velum.t1 - (n.t1 - 0.060)).abs() < 1e-9, "{name}: velum lets go at {}, nasal ends {}", velum.t1, n.t1);
        let mid = port_at(&port, (n.t0 + n.t1) * 0.5 - 0.01, (n.t0 + n.t1) * 0.5 + 0.01);
        let into = port_at(&port, ch.t0, ch.t0 + 0.02);
        assert!(mid > 0.2, "{name}: /n/ port {mid:.3} cm², the nasal is gone");
        assert!(into < 0.05, "{name}: velum port {into:.3} cm² in the first 20 ms of /tʃ/ (was ~0.33)");
        let hf = band(&out);
        let clo = ch.t0 + 0.45 * (ch.t1 - ch.t0);
        let gap = 20.0 * (rms(&hf, clo - 0.02, clo) / rms(&hf, ch.t0, ch.t0 + 0.02)).log10();
        assert!(gap > 35.0, "{name} chair: closure start is only {gap:.0} dB under its release");
        let vowel = plan.segments.iter().find(|s| s.kind == "vowel" && s.t0 >= ch.t1 - 0.01).unwrap();
        let peak = |a: f64, b: f64| {
            let (i0, i1) = ((a * FS) as usize, (b * FS) as usize);
            out[i0..i1.min(out.len())].iter().fold(0.0f32, |m, s| m.max(s.abs()))
        };
        assert!(peak(ch.t0 - 0.02, ch.t0 + 0.01) < peak(vowel.t0, vowel.t1), "{name}: the velum closure pops louder than the vowel");

        let (plan, out, _) = say("Fed chopped corn.", body, name, f0);
        let d = plan.segments.iter().find(|s| s.ipa == "d").unwrap();
        let ch = plan.segments.iter().find(|s| s.ipa == "tʃ").unwrap();
        let stop = plan.gestures.iter().find(|g| g.label_str() == "d" && g.strength >= 30.0).unwrap();
        // Default tip hold ends 20 ms before the segment (the release lead). Handing the tip to
        // /tʃ/ pulls that earlier; a short /d/ is floored by the closure's own 10 ms hold.
        let early = d.t1 - stop.t1;
        assert!(early > 0.035 && early < 0.075, "{name}: /d/ tip hold ends {:.0} ms before the affricate", early * 1000.0);
        let hf = band(&out);
        let clo = ch.t0 + 0.45 * (ch.t1 - ch.t0);
        let gap = 20.0 * (rms(&hf, clo - 0.02, clo) / rms(&hf, ch.t0, ch.t0 + 0.02)).log10();
        println!("{name}: chair-style chopped closure is {gap:.0} dB under its release");
        assert!(gap > 35.0, "{name} chopped: closure start is only {gap:.0} dB under its release");
    }
}
