use chimera::anatomy::human::ArticKey;
use chimera::phonetics::english::{EnglishG2P, base_of};
use chimera::phonetics::planner::{PhraseInput, PlanOptions, plan_phrases};
use flate2::read::GzDecoder;
use std::io::Read;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_dict_g2p() -> EnglishG2P {
    let gz = std::fs::read(repo_root().join("web/public/data/cmudict.txt.gz")).expect("cmudict.txt.gz");
    let mut text = String::new();
    GzDecoder::new(&gz[..]).read_to_string(&mut text).unwrap();
    let mut g = EnglishG2P::new();
    g.load_dict(&text);
    g
}

fn load_neural_g2p() -> EnglishG2P {
    let mut g = load_dict_g2p();
    let gz = std::fs::read(repo_root().join("web/public/data/g2p-en.chgp.gz")).expect("g2p-en.chgp.gz");
    let mut raw = Vec::new();
    GzDecoder::new(&gz[..]).read_to_end(&mut raw).unwrap();
    g.load_neural_g2p(&raw).expect("load CHGP0001");
    g
}

fn base_ipa(segs: &[chimera::phonetics::Segment]) -> String {
    segs.iter().map(|s| base_of(&s.ipa)).collect()
}

#[test]
fn neural_g2p_loads_and_pronounces_oov_words_and_possessives_cleanly() {
    let g = load_neural_g2p();

    // OOV Latinate, Japanese, and foreign names get accurate stress and phoneme sequences
    // instead of degenerate LTS outputs (no geminate `ɫl`/`pp`/`tt`, accurate vowel reduction).
    let collegium = g.word("collegium", false);
    assert_eq!(base_ipa(&collegium), "kəlidʒəm");
    assert_eq!(collegium.iter().find(|s| base_of(&s.ipa) == "i").and_then(|s| s.stress), Some(1));

    let mabuchi = g.word("mabuchi", false);
    assert_eq!(base_ipa(&mabuchi), "məbutʃi");

    let copperopolis = g.word("copperopolis", false);
    assert!(base_ipa(&copperopolis).ends_with("ɑpəlɪs"), "got {}", base_ipa(&copperopolis));

    // OOV sibilant possessive ("Surtees's") uses append_s -> /ɪz/, not raw LTS over "surteess".
    let surtees_poss = g.word("surtees's", false);
    assert!(base_ipa(&surtees_poss).ends_with("ɪz"), "surtees's: {}", base_ipa(&surtees_poss));

    // In-vocabulary words remain 100% dictionary-driven (unchanged by neural fallback).
    let base_g = load_dict_g2p();
    for w in ["computer", "university", "water", "silicon's", "slithered", "tetrahydrate", "solarisation"] {
        assert_eq!(g.word(w, false), base_g.word(w, false), "IV/morph word differed: {w}");
    }
}

#[test]
fn english_g2p_universal_oov_initials_stranded_to_and_for_guards() {
    let g = load_dict_g2p();
    let ng = load_neural_g2p();

    // 1. Neural G2P avoids degenerate LTS geminates and gets accurate foreign/Latinate endings
    assert!(!base_ipa(&ng.word("wallett", false)).contains("ll"), "no geminate ll");
    assert!(!base_ipa(&ng.word("wallett", false)).contains("tt"), "no geminate tt");
    assert!(base_ipa(&ng.word("capranica", false)).ends_with('ə'), "final -a -> ə");
    assert!(base_ipa(&ng.word("vitellius", false)).ends_with("əs"), "final -us -> əs");

    // 2. Productive scientific combining-prefix compounds & British -isation
    assert_eq!(base_ipa(&g.word("tetrahydrate", false)), "tɛtɹəhaɪdɹeɪt");
    assert!(base_ipa(&g.word("solarisation", false)).ends_with("zeɪʃən"));

    // 3. Dotted name initials share a single phrase and "A." reads as letter /eɪ/, not article /ɐ/;
    //    sentence-final pronoun "I." keeps its sentence boundary.
    let handy = g.to_phrases("He played with W. C. Handy's Orchestra.");
    assert_eq!(handy.len(), 1, "W. C. Handy's should not split on initial periods");
    let schmied = g.to_phrases("Kenneth A. Schmied entered business.");
    assert_eq!(schmied.len(), 1, "Kenneth A. Schmied should share one phrase");
    let a_word: Vec<_> = schmied[0]
        .segments
        .split_inclusive(|s| s.word_end == Some(true))
        .nth(1)
        .unwrap()
        .to_vec();
    assert_eq!(base_ipa(&a_word), "eɪ", "middle initial A. must read as letter EY1");
    let pronoun_i = g.to_phrases("Neither did I. Next came rain.");
    assert!(pronoun_i.len() >= 2, "sentence-final pronoun I. must keep sentence break");

    // 4. Sentence-final stranded "to?" and copula-contraction particle ("they're up to?") keep stress.
    let up_to = g.to_phrases("Do you know what they're up to?");
    let words_segs: Vec<(&str, Vec<_>)> = up_to[0]
        .words
        .iter()
        .zip(up_to[0].segments.split_inclusive(|s| s.word_end == Some(true)))
        .map(|(w, s)| (w.as_str(), s.to_vec()))
        .collect();
    let (_, up_segs) = words_segs.iter().find(|(w, _)| *w == "up").unwrap();
    let (_, to_segs) = words_segs.iter().find(|(w, _)| *w == "to").unwrap();
    assert_eq!(up_segs.iter().find(|s| base_of(&s.ipa) == "ʌ").and_then(|s| s.stress), Some(1));
    assert_eq!(base_ipa(to_segs), "tu");
    assert_eq!(to_segs.iter().find(|s| base_of(&s.ipa) == "u").and_then(|s| s.stress), Some(1));

    // 5. Stranded "can" before non-predicate comma keeps full /kæn/, while "If you can, bring" stays weak.
    let can_comma = g.to_phrases("The heart does what it can, the alchemist said.");
    let can_segs = can_comma[0]
        .segments
        .split_inclusive(|s| s.word_end == Some(true))
        .last()
        .unwrap();
    assert_eq!(base_ipa(can_segs), "kæn");

    // 6. Utterance-initial "For" and pre-/ɹ/ "for rain" keep full [f, ə, ɹ] rather than 0.68 [f, ɚ].
    let init_for = g.to_phrases("For her Friday nights were gone.");
    let first_word = init_for[0].segments.split_inclusive(|s| s.word_end == Some(true)).next().unwrap();
    assert_eq!(first_word.len(), 3, "utterance-initial For should not compress to 2-seg fɚ");
    let for_rain = g.to_phrases("Forecast for rain.");
    let for_seg = for_rain
        .iter()
        .flat_map(|p| {
            p.words
                .iter()
                .zip(p.segments.split_inclusive(|s| s.word_end == Some(true)))
        })
        .find(|(w, _)| w.as_str() == "for")
        .unwrap()
        .1;
    assert_eq!(for_seg.len(), 3, "for before /ɹ/ should not compress to 2-seg fɚ");
}

#[test]
fn post_consonantal_sibilant_resists_cross_word_fricative_coalescence() {
    let g = load_dict_g2p();
    let plan_for = |text: &str| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(&inputs, &PlanOptions { t0: 0.08, f0: Some(100.0), rate: Some(0.86), english_speech: true, ..Default::default() })
    };

    // "skunk's spray" (/k s # s/): coda /s/ after /k/ must stay audible (> 55 ms) rather than collapsing to 0.45x (~30 ms).
    let p = plan_for("A skunk's spray is strong.");
    let ss: Vec<_> = p.segments.windows(2).find(|w| w[0].ipa == "s" && w[1].ipa == "s").expect("s#s pair").to_vec();
    let coda_s_ms = (ss[0].t1 - ss[0].t0) * 1000.0;
    assert!(coda_s_ms > 55.0, "post-stop coda /s/ in skunk's spray collapsed to {coda_s_ms:.1} ms");

    // Post-consonantal word-final voiced /d/ ("returned to") keeps audible closure (> 70 ms),
    // while post-stop word-final /z/ ("shepherds know") stays audible (> 65 ms).
    let p_ret = plan_for("May returned to work.");
    let d_ret = p_ret
        .segments
        .windows(3)
        .find(|w| w[0].ipa == "n" && w[1].ipa == "d" && w[2].ipa == "t")
        .expect("n d t in returned to");
    let d_ms = (d_ret[1].t1 - d_ret[1].t0) * 1000.0;
    assert!(d_ms > 70.0, "post-nasal coda /d/ in returned to collapsed to {d_ms:.1} ms");

    let p_shep = plan_for("Shepherds know all.");
    let z_shep = p_shep
        .segments
        .windows(2)
        .find(|w| w[0].ipa == "d" && w[1].ipa == "z")
        .expect("d z in shepherds");
    let z_ms = (z_shep[1].t1 - z_shep[1].t0) * 1000.0;
    assert!(z_ms > 65.0, "post-stop coda /z/ in shepherds collapsed to {z_ms:.1} ms");
}

#[test]
fn front_velar_sealing_and_post_rhotic_tap_uncurl() {
    let g = load_dict_g2p();
    let plan_for = |text: &str, ipa_input: bool| {
        let inputs: Vec<PhraseInput> = g
            .to_phrases(text)
            .into_iter()
            .map(|p| PhraseInput { segments: p.segments, intonation: Some(p.intonation), pause: Some(p.pause) })
            .collect();
        plan_phrases(
            &inputs,
            &PlanOptions {
                t0: 0.08,
                f0: Some(100.0),
                rate: Some(0.86),
                english_speech: true,
                ipa_input,
                ..Default::default()
            },
        )
    };

    // Velar stop adjacent to a front vowel (/æ g/ in "wagon") raises TbY to 8.65 cm;
    // velar stop in a back/central context (/g ɑ/ in "got") uses 8.48 cm.
    let p_front = plan_for("A red wagon rolls.", false);
    let g_front = p_front
        .gestures
        .iter()
        .find(|ges| ges.label.as_ref().map(|l| l.as_str()) == Some("g") && ges.targets.has(ArticKey::TbY))
        .expect("velar /g/ gesture in wagon");
    assert!(
        (g_front.targets.get(ArticKey::TbY).unwrap() - 8.65).abs() < 1e-6,
        "front-vowel velar /g/ TbY should be 8.65, got {:?}",
        g_front.targets.get(ArticKey::TbY)
    );

    let p_back = plan_for("Bob got a box.", false);
    let g_back = p_back
        .gestures
        .iter()
        .find(|ges| ges.label.as_ref().map(|l| l.as_str()) == Some("g") && ges.targets.has(ArticKey::TbY))
        .expect("velar /g/ gesture in got");
    assert!(
        (g_back.targets.get(ArticKey::TbY).unwrap() - 8.48).abs() < 1e-6,
        "back-vowel velar /g/ TbY should be 8.48, got {:?}",
        g_back.targets.get(ArticKey::TbY)
    );

    // Typed IPA stays on the calibrated consonant default (not 8.65 / 8.48).
    let p_ipa = plan_for("A red wagon rolls.", true);
    let g_ipa = p_ipa
        .gestures
        .iter()
        .find(|ges| ges.label.as_ref().map(|l| l.as_str()) == Some("g") && ges.targets.has(ArticKey::TbY))
        .expect("typed IPA /g/ gesture");
    assert!(
        (g_ipa.targets.get(ArticKey::TbY).unwrap() - 8.65).abs() > 0.05,
        "typed IPA /g/ must keep its default TbY"
    );

    // Post-rhotic alveolar tap ("compared its") uncurls tongue tip (TtCurl = 0.0) and aims at
    // full alveolar contact without pushing tap-jaw; open-vowel tap ("water") keeps tap-jaw.
    let p_rhotic = plan_for("He compared its weight.", false);
    let tap_r = p_rhotic
        .gestures
        .iter()
        .find(|ges| ges.label.as_ref().map(|l| l.as_str()) == Some("ɾ"))
        .expect("post-rhotic /ɾ/ in compared its");
    assert_eq!(tap_r.targets.get(ArticKey::TtCurl), Some(0.0), "post-rhotic /ɾ/ must uncurl TtCurl");
    assert!(
        tap_r.targets.get(ArticKey::TtY).unwrap_or(0.0) > 9.45,
        "post-rhotic /ɾ/ must target full contact TtY (> 9.45), got {:?}",
        tap_r.targets.get(ArticKey::TtY)
    );
    assert!(
        !p_rhotic.gestures.iter().any(|ges| ges.label.as_ref().map(|l| l.as_str()) == Some("tap-jaw")),
        "post-rhotic /ɾ/ should not emit tap-jaw"
    );

    let p_open = plan_for("Cold water helps.", false);
    assert!(
        p_open.gestures.iter().any(|ges| ges.label.as_ref().map(|l| l.as_str()) == Some("tap-jaw")),
        "open-vowel /ɾ/ in water must keep tap-jaw"
    );
}
