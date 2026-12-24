//! The `chimera` binary end to end: a render writes a sound of the planned length, and the
//! calibrations reproduce the tables the engine embeds.

use chimera::math::js_round;
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use std::process::Command;

const PHONETICS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../chimera/src/phonetics");

fn chimera(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_chimera"))
        .args(args)
        .output()
        .expect("run chimera");
    assert!(
        out.status.success(),
        "chimera {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn tmp(name: &str) -> String {
    format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"))
}

#[test]
fn render_speech_writes_a_sounding_wav_of_the_planned_length() {
    let stem = tmp("hello");
    let stdout = chimera(&["render", "speech", &stem, "ˈhɛloʊ"]);
    assert!(
        stdout.starts_with(&format!("wrote {stem}.wav  1.10 s  peak ")),
        "{stdout}"
    );

    let b = std::fs::read(format!("{stem}.wav")).unwrap();
    assert_eq!(&b[0..4], b"RIFF");
    assert_eq!(&b[8..16], b"WAVEfmt ");
    let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    assert_eq!(
        (u16_at(20), u16_at(22), u32_at(24), u16_at(34)),
        (1, 1, 48000, 16),
        "16-bit PCM mono 48 kHz"
    );
    let samples: Vec<i16> = b[44..]
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(u32_at(40) as usize, samples.len() * 2);

    // the tool renders until 0.35 s + 0.2 s after the plan's end (TS wrote 52 692 samples)
    let plan = plan_utterance(
        &tokenize_ipa("ˈhɛloʊ"),
        &PlanOptions {
            body: "male".into(),
            t0: 0.05,
            f0: Some(110.0),
            ..Default::default()
        },
    );
    let expected = js_round(48000.0 * (plan.end + 0.35 + 0.2)) as usize;
    assert_eq!(samples.len(), expected);
    assert_eq!(samples.len(), 52692);

    let peak = samples.iter().map(|s| s.unsigned_abs()).max().unwrap();
    assert!(peak > 3000, "peak {peak}");
    let loud = samples.iter().filter(|s| s.unsigned_abs() > 300).count();
    assert!(
        loud > samples.len() / 10,
        "only {loud} of {} samples above −40 dB",
        samples.len()
    );
}

#[test]
fn calibrate_consonants_reproduces_the_committed_table() {
    let out = tmp("consonantTargets.json");
    chimera(&["calibrate", "consonants", "--out", &out]);
    let got = std::fs::read_to_string(&out).unwrap();
    let want =
        std::fs::read_to_string(format!("{PHONETICS}/consonantTargets.generated.json")).unwrap();
    assert!(
        got == want,
        "calibrate consonants differs from the committed table"
    );
}

/// `--missing` fits only the vowels the table lacks and leaves every other entry as it was, byte
/// for byte: with nothing missing it rewrites the file unchanged.
#[test]
fn calibrate_vowels_missing_changes_nothing_when_nothing_is_missing() {
    let committed = std::fs::read_to_string(format!("{PHONETICS}/vowelTargets.generated.json")).unwrap();
    let out = tmp("vowelTargets-missing.json");
    std::fs::write(&out, &committed).unwrap();
    chimera(&["calibrate", "vowels", "all", "--missing", "--out", &out]);
    assert!(std::fs::read_to_string(&out).unwrap() == committed, "nothing missing: the file must not change");
}

/// `--missing` fits a vowel the file lacks and leaves every other entry as it was. An apical vowel
/// is fitted with its tip and lips pinned even though [i], whose lips it takes, is not refitted
/// (it came out unpinned, lips narrowed, with no word of it).
#[test]
fn calibrate_vowels_missing_fits_only_the_missing_vowel_and_pins_an_apical_one() {
    let committed = std::fs::read_to_string(format!("{PHONETICS}/vowelTargets.generated.json")).unwrap();
    // the first ɿ entry is the male body's: cut it out of the text
    let key = "\"ɿ\": {";
    let a = committed[..committed.find(key).unwrap()].rfind('\n').unwrap();
    let b = a + 1 + committed[a + 1..].find("\n  },\n").unwrap() + "\n  },".len();
    let without = format!("{}{}", &committed[..a], &committed[b..]);
    let json = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
    assert!(json(&without)["male"].get("ɿ").is_none() && json(&without)["female"].get("ɿ").is_some());
    let out = tmp("vowelTargets-missing-apical.json");
    std::fs::write(&out, &without).unwrap();
    chimera(&["calibrate", "vowels", "male", "--missing", "--out", &out]);
    let (was, now) = (json(&committed), json(&std::fs::read_to_string(&out).unwrap()));
    for body in ["male", "female", "child"] {
        for (ipa, entry) in was[body].as_object().unwrap() {
            if (body, ipa.as_str()) != ("male", "ɿ") {
                assert_eq!(&now[body][ipa], entry, "{body} {ipa} changed");
            }
        }
    }
    let (fit, i, old) = (&now["male"]["ɿ"]["artic"], &now["male"]["i"]["artic"], &was["male"]["ɿ"]["artic"]);
    for k in ["lipAp", "lipProt", "lipWidth"] {
        assert_eq!(fit[k], i[k], "ɿ's {k} is [i]'s");
    }
    for k in ["ttX", "ttY", "ttCurl"] {
        assert_eq!(fit[k], old[k], "ɿ's {k} is pinned");
    }
}

/// About 100 s in release. Not byte-identical: the Nelder–Mead fit runs 1 800 + 2 × 1 000
/// iterations on a flat minimum, which amplifies last-ulp differences between V8's libm and Rust's
/// (in the airway geometry and the transfer function) into ~1e-4 changes of the fitted posture.
/// Three entries round the other way at the third decimal: male /ə/ root, child /u/ lipAp (the TS
/// tool gives the committed values), and female /a/ (the TS tool at the port's base commit does
/// not reproduce its committed values either; Rust gives what TS gives today). Everything else,
/// layout and key order included, is identical.
#[test]
#[ignore = "slow (~100 s): cargo test -p chimera-cli --release -- --ignored"]
fn calibrate_vowels_reproduces_the_committed_table() {
    let out = tmp("vowelTargets.json");
    let _ = std::fs::remove_file(&out);
    chimera(&["calibrate", "vowels", "all", "--out", &out]);
    let got = std::fs::read_to_string(&out).unwrap();
    let want = std::fs::read_to_string(format!("{PHONETICS}/vowelTargets.generated.json")).unwrap();
    let (g, w): (Vec<&str>, Vec<&str>) = (got.lines().collect(), want.lines().collect());
    assert_eq!(g.len(), w.len(), "line count");
    let mut differing = Vec::new();
    for (i, (a, b)) in g.iter().zip(&w).enumerate() {
        if a == b {
            continue;
        }
        // only a posture value may differ, and only in the last digit or two
        let split = |l: &str| -> (String, f64) {
            let (k, v) = l
                .trim()
                .trim_end_matches(',')
                .split_once(": ")
                .unwrap_or_else(|| panic!("line {}: {a:?} vs {b:?}", i + 1));
            (
                k.to_string(),
                v.parse()
                    .unwrap_or_else(|_| panic!("line {}: {a:?} vs {b:?}", i + 1)),
            )
        };
        let ((ka, va), (kb, vb)) = (split(a), split(b));
        assert_eq!(ka, kb, "line {}", i + 1);
        assert!(
            [
                "\"tbX\"",
                "\"tbY\"",
                "\"jaw\"",
                "\"lipAp\"",
                "\"lipProt\"",
                "\"lipWidth\"",
                "\"root\"",
                "\"larynx\"",
                "\"ttX\"",
                "\"ttY\"",
                "\"ttCurl\""
            ]
            .contains(&ka.as_str()),
            "line {}: {a:?} vs {b:?}",
            i + 1
        );
        assert!((va - vb).abs() <= 0.0025, "line {}: {a:?} vs {b:?}", i + 1);
        differing.push(i + 1);
    }
    assert!(
        differing.len() <= 8,
        "{} posture values differ (lines {differing:?})",
        differing.len()
    );
}

/// A tiny dataset in CSD's layout: two phrases (a gap between) and a melisma, with a stereo
/// 16-bit 44.1 kHz "singer" that is a pure tone at each note's pitch.
fn mini_csd(dir: &str, syllables: [&str; 4]) {
    mini_song(dir, "x01a", syllables, 0.0);
}

/// One song of the tiny dataset; the singer's second harmonic has amplitude `h2` (re the first).
fn mini_song(dir: &str, id: &str, syllables: [&str; 4], h2: f64) {
    let notes = [
        (0.3, 0.8, 69.0),
        (0.8, 1.3, 69.0),
        (1.3, 1.8, 71.0),
        (2.1, 2.7, 72.0),
    ];
    std::fs::create_dir_all(format!("{dir}/english/csv")).unwrap();
    std::fs::create_dir_all(format!("{dir}/english/wav")).unwrap();
    let mut csv = String::from("start,end,pitch,syllable\r\n");
    for ((a, b, m), s) in notes.iter().zip(syllables) {
        csv += &format!("{a:.4},{b:.4},{m},{s}\r\n");
    }
    std::fs::write(format!("{dir}/english/csv/{id}.csv"), csv).unwrap();
    let fs = 44100.0;
    let n = (3.0 * fs) as usize;
    let mut data = Vec::with_capacity(n * 4);
    for i in 0..n {
        let t = i as f64 / fs;
        let v = notes
            .iter()
            .find(|(a, b, _)| t >= *a && t < *b)
            .map_or(0.0, |(_, _, m)| {
                let ph = 2.0 * std::f64::consts::PI * 440.0 * 2f64.powf((m - 69.0) / 12.0) * t;
                0.3 * (ph.sin() + h2 * (2.0 * ph).sin())
            });
        let s = ((v * 32767.0).round() as i16).to_le_bytes();
        data.extend_from_slice(&s);
        data.extend_from_slice(&s);
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    for v in [1u16, 2] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&44100u32.to_le_bytes());
    b.extend_from_slice(&(44100u32 * 4).to_le_bytes());
    for v in [4u16, 16] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data.len() as u32).to_le_bytes());
    b.extend_from_slice(&data);
    std::fs::write(format!("{dir}/english/wav/{id}.wav"), b).unwrap();
}

#[test]
fn compare_csd_sings_the_annotation_on_the_recordings_timeline() {
    let dir = tmp("csd-mini");
    let out = tmp("csd-mini-out");
    mini_csd(&dir, ["l_ii", "ii", "d_ou", "m_ai_n"]);
    let stdout = chimera(&[
        "compare", "csd", &dir, &out, "--songs", "x01a", "--jobs", "1",
    ]);
    assert!(stdout.contains("x01a    4 notes"), "{stdout}");

    // the render has the recording's length (3 s at 48 kHz, 16-bit mono)
    let synth = std::fs::metadata(format!("{out}/x01a-synth.wav"))
        .unwrap()
        .len();
    assert_eq!(synth, 44 + 3 * 48000 * 2);

    let report: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{out}/report.json")).unwrap())
            .unwrap();
    let notes = report["songs"][0]["notes"].as_array().unwrap();
    let ipa: Vec<&str> = notes.iter().map(|n| n["ipa"].as_str().unwrap()).collect();
    assert_eq!(ipa, ["li", "i", "doʊ", "maɪn"]);
    let flag = |k: &str| {
        notes
            .iter()
            .map(|n| n[k].as_bool().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(flag("melisma"), [false, true, false, false]);
    assert_eq!(flag("phraseStart"), [true, false, false, true]);
    // the "singer" is a pure tone on the score, so its pitch error is ~0
    for n in notes {
        let c = n["human"]["cents"].as_f64().unwrap();
        assert!(c.abs() < 3.0, "{n}");
    }
    // the synth sings every note near its pitch
    for n in notes {
        let c = n["synth"]["cents"].as_f64().unwrap();
        assert!(c.abs() < 60.0, "{n}");
    }
    assert!(
        std::fs::read_to_string(format!("{out}/report.md"))
            .unwrap()
            .contains("| measure |")
    );
}

#[test]
fn compare_csd_scores_training_and_held_out_songs_and_judges_a_rerun() {
    // six songs whose singer differs in H1−H2, so that term has a spread; x05a is held out
    let dir = tmp("csd-score");
    let ids = ["x01a", "x02a", "x03a", "x04a", "x05a", "x06a"];
    for (i, id) in ids.iter().enumerate() {
        mini_song(
            &dir,
            id,
            ["l_ii", "ii", "d_ou", "m_ai_n"],
            0.1 + 0.15 * i as f64,
        );
    }
    let songs = ids.join(",");
    let (first, second) = (tmp("csd-score-1"), tmp("csd-score-2"));
    chimera(&[
        "compare", "csd", &dir, &first, "--songs", &songs, "--jobs", "3",
    ]);
    let score: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{first}/score.json")).unwrap())
            .unwrap();
    let names = |v: &serde_json::Value| -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(
        names(&score["train"]["songs"]),
        ["x01a", "x02a", "x03a", "x04a", "x06a"]
    );
    assert_eq!(names(&score["heldout"]["songs"]), ["x05a"]);
    let h1h2 = &score["train"]["terms"][5];
    assert_eq!(h1h2["name"], "H1-H2");
    assert!(h1h2["spread"].as_f64().unwrap() > 0.0, "{h1h2}");
    assert!(score["train"]["score"].is_number(), "{score}");
    assert_eq!(score["train"]["guards"]["notes"], 20);

    // the engine is deterministic: the same build scored again is no change
    let stdout = chimera(&[
        "compare",
        "csd",
        &dir,
        &second,
        "--songs",
        &songs,
        "--jobs",
        "3",
        "--against",
        &format!("{first}/score.json"),
    ]);
    assert!(stdout.contains("NO CLEAR CHANGE"), "{stdout}");
    // a run over other songs can't be judged against it
    let other = Command::new(env!("CARGO_BIN_EXE_chimera"))
        .args([
            "compare",
            "csd",
            &dir,
            &tmp("csd-score-3"),
            "--songs",
            "x01a,x02a,x03a,x04a,x05a",
            "--against",
            &format!("{first}/score.json"),
        ])
        .output()
        .unwrap();
    assert!(!other.status.success());
    assert!(String::from_utf8_lossy(&other.stderr).contains("other songs"));
}

#[test]
fn compare_csd_refuses_an_unmapped_phoneme() {
    let dir = tmp("csd-bad");
    mini_csd(&dir, ["l_ii", "ii", "d_qq", "m_ai_n"]);
    let out = Command::new(env!("CARGO_BIN_EXE_chimera"))
        .args([
            "compare",
            "csd",
            &dir,
            &tmp("csd-bad-out"),
            "--songs",
            "x01a",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unmapped CSD phonemes: qq"));
}

#[test]
fn render_notes_artic_tracks_follow_the_sound_without_changing_it() {
    let melody = tmp("melody.json");
    std::fs::write(
        &melody,
        r#"{"bpm": 120, "t0": 0, "lyrics": "Take my hand", "notes": [[0, 1], [67, 1], [63, 0.5], [60, 1.5]]}"#,
    )
    .unwrap();
    let (plain, tracked, tracks) = (tmp("notes-plain"), tmp("notes-tracked"), tmp("notes-artic.json"));
    chimera(&["render", "notes", &melody, &plain, "female"]);
    let stdout = chimera(&["render", "notes", &melody, &tracked, "female", "--artic", &tracks]);
    let a = std::fs::read(format!("{plain}.wav")).unwrap();
    let b = std::fs::read(format!("{tracked}.wav")).unwrap();
    assert!(a == b, "--artic changed the sound");

    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tracks).unwrap()).unwrap();
    assert_eq!(j["rate"], 100);
    let keys: Vec<&str> = j["keys"].as_array().unwrap().iter().map(|k| k.as_str().unwrap()).collect();
    assert_eq!(keys.len(), 17);
    let frames = j["frames"].as_array().unwrap();
    // one frame at t = 0 and one per 480 samples rendered
    let samples = (a.len() - 44) / 2;
    assert_eq!(frames.len(), 1 + samples.div_ceil(480), "{stdout}");
    assert!(frames.iter().all(|f| f.as_array().unwrap().len() == 17));
    // the lips close for the /m/ of "my" (its note starts at 1 s) and open for its vowel
    let lip = keys.iter().position(|k| *k == "lipAp").unwrap();
    let ap = |i: usize| frames[i][lip].as_f64().unwrap();
    let closed = (85..105).map(ap).fold(f64::MAX, f64::min);
    let open = (105..125).map(ap).fold(f64::MIN, f64::max);
    assert!(closed < 0.1 && open > 0.5, "lipAp closed {closed}, open {open}");
}

#[test]
fn render_notes_sings_a_front_ends_syllables_without_lyrics() {
    // a language front end writes IPA syllables; no lyrics, no pronouncing dictionary
    let melody = tmp("melody-syllables.json");
    let syl = |onset: &[&str], v: &str, coda: &[&str]| {
        let segs = |xs: &[&str]| xs.iter().map(|x| serde_json::json!({ "ipa": x })).collect::<Vec<_>>();
        serde_json::json!({ "text": v, "onset": segs(onset), "nucleus": { "ipa": v }, "coda": segs(coda), "wordEnd": true, "phraseEnd": false })
    };
    let j = serde_json::json!({
        "bpm": 120, "t0": 0, "notes": [[0, 1], [67, 1], [63, 0.5], [60, 1.5]],
        "syllables": [syl(&["t"], "eɪ", &["k"]), syl(&["m"], "aɪ", &[]), syl(&["h"], "æ", &["n", "d"])],
    });
    std::fs::write(&melody, j.to_string()).unwrap();
    let (stem, tracks) = (tmp("notes-syllables"), tmp("notes-syllables-artic.json"));
    let stdout = chimera(&["render", "notes", &melody, &stem, "female", "--artic", &tracks]);
    assert!(stdout.contains("3 notes"), "{stdout}");
    let t: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tracks).unwrap()).unwrap();
    let keys: Vec<&str> = t["keys"].as_array().unwrap().iter().map(|k| k.as_str().unwrap()).collect();
    let lip = keys.iter().position(|k| *k == "lipAp").unwrap();
    let ap = |i: usize| t["frames"][i][lip].as_f64().unwrap();
    // the /m/ of the second syllable (its note starts at 1 s) closes the lips, its vowel opens them
    let closed = (85..105).map(ap).fold(f64::MAX, f64::min);
    let open = (105..125).map(ap).fold(f64::MIN, f64::max);
    assert!(closed < 0.1 && open > 0.5, "lipAp closed {closed}, open {open}");
}

#[test]
fn the_cli_reads_russian_lyrics() {
    // The CLI reads lyrics through its own call into the router (on #85, a list of its own): a
    // language missing there is skipped, and the cargo tests on lyrics_to_syllables still pass
    let syl: serde_json::Value = serde_json::from_str(&chimera(&["syllables", "в лесу́ молоко́"])).unwrap();
    let texts: Vec<&str> = syl.as_array().unwrap().iter().map(|s| s["text"].as_str().unwrap()).collect();
    assert_eq!(texts, ["в ле", "су\u{301}", "мо", "ло", "ко\u{301}"]);
    // and a melody with Russian lyrics renders one syllable per note
    let melody = tmp("melody-russian.json");
    let j = serde_json::json!({ "bpm": 120, "lyrics": "молоко́", "notes": [[60, 1], [62, 1], [64, 2]] });
    std::fs::write(&melody, j.to_string()).unwrap();
    let stdout = chimera(&["render", "notes", &melody, &tmp("notes-russian"), "male"]);
    assert!(stdout.contains("3 notes"), "{stdout}");
}

#[test]
fn render_notes_reads_chinese_lyrics_through_the_mandarin_front_end() {
    // the bundled lexicon (public/data/mandarin.txt.gz): one note per character, 银行 as yin2 hang2
    let melody = tmp("melody-zh.json");
    std::fs::write(&melody, r#"{"bpm": 120, "t0": 0, "lyrics": "我爱银行，你好", "notes": [[60,1],[62,1],[64,1],[65,1],[64,1],[62,2]]}"#).unwrap();
    let stdout = chimera(&["render", "notes", &melody, &tmp("notes-zh"), "male"]);
    assert!(stdout.contains("6 notes"), "{stdout}");
}

#[test]
fn render_notes_tele_records_the_live_telemetry_without_changing_the_sound() {
    let melody = tmp("tele-melody.json");
    std::fs::write(
        &melody,
        r#"{"bpm": 120, "t0": 0, "lyrics": "Take my hand", "notes": [[0, 1], [67, 1], [63, 0.5], [60, 1.5]]}"#,
    )
    .unwrap();
    let (plain, tracked, tele, tracks) = (tmp("tele-plain"), tmp("tele-tracked"), tmp("voice.tele"), tmp("tele-artic.json"));
    chimera(&["render", "notes", &melody, &plain, "female"]);
    // both recordings at once: each keeps its own cadence
    let stdout = chimera(&["render", "notes", &melody, &tracked, "female", "--tele", &tele, "--artic", &tracks]);
    let a = std::fs::read(format!("{plain}.wav")).unwrap();
    let b = std::fs::read(format!("{tracked}.wav")).unwrap();
    assert!(a == b, "--tele changed the sound");
    let samples = (a.len() - 44) / 2;
    let artic: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tracks).unwrap()).unwrap();
    assert_eq!(artic["frames"].as_array().unwrap().len(), 1 + samples.div_ceil(480));

    let t = std::fs::read(&tele).unwrap();
    assert_eq!(&t[..4], b"CHTL");
    let u = |i: usize| u32::from_le_bytes(t[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
    let f = |o: usize| f32::from_le_bytes(t[o..o + 4].try_into().unwrap());
    let (version, rate, hop, frames, len, n_artic, n_ph, n_or, n_scope) = (u(0), u(1), u(2), u(3), u(4), u(5), u(6), u(7), u(8));
    assert_eq!((version, rate, hop, n_artic, n_scope), (1, 48000, 768, 17, 32));
    assert_eq!((f(40), f(44)), (1.0, 0.0), "body mix: female");
    // the female airway at 48 kHz, two times oversampled
    assert_eq!((n_ph, n_or), (15, 16));
    assert_eq!(len, 11 + n_artic + 3 * (n_ph + n_or) + 2 * n_scope);
    // frame 0 before any sound, then one per whole hop
    assert_eq!(frames, 1 + samples / hop, "{stdout}");
    assert_eq!(t.len(), 48 + 4 * frames * len);
    let at = |i: usize, k: usize| f(48 + 4 * (i * len + k));
    // the clock (field 10) is the frame's time
    for i in [0, 1, frames / 2, frames - 1] {
        assert!((at(i, 10) as f64 - (i * hop) as f64 / 48000.0).abs() < 1e-4, "frame {i} clock {}", at(i, 10));
    }
    // silent before the first note (a beat's rest: it starts at 0.5 s), then "Take" voiced on
    // G4 (392 Hz): frames 38-53 are 0.61-0.85 s
    let out_rms = |i: usize| at(i, 6);
    assert!((1..20).all(|i| out_rms(i) < 1e-4), "noise before the first note");
    let sung = 38..54;
    assert!(sung.clone().all(|i| out_rms(i) > 1e-2 && at(i, 4) > 0.5), "not voiced while singing");
    let f0 = sung.map(|i| at(i, 3)).sum::<f32>() / 16.0;
    assert!((f0 - 392.0).abs() < 12.0, "f0 {f0}");
    // the articulators agree with --artic's (lipAp at 1.0 s: artic frame 100, tele frame 62.5)
    let keys: Vec<&str> = artic["keys"].as_array().unwrap().iter().map(|k| k.as_str().unwrap()).collect();
    let lip = keys.iter().position(|k| *k == "lipAp").unwrap();
    let a_lip = artic["frames"][96][lip].as_f64().unwrap(); // 0.96 s = 60 tele hops
    assert!((at(60, 11 + lip) as f64 - a_lip).abs() < 1e-3, "lipAp {} vs {a_lip}", at(60, 11 + lip));
}

#[test]
fn render_daemon_skips_english_cavity_for_non_english_and_supports_float_wav() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;

    let conformer = concat!(env!("CARGO_MANIFEST_DIR"), "/../../web/public/data/prosody-en.chcf.gz");
    let out_dir = tmp("daemon-cavity-gate");
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_chimera"))
        .args(["render", "daemon", "--jobs", "1", "--fs", "24000", "--conformer", conformer])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn chimera render daemon");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("\"ready\":true"), "daemon ready: {line}");

    let mut rpc = |payload: &serde_json::Value| -> serde_json::Value {
        writeln!(stdin, "{payload}").unwrap();
        stdin.flush().unwrap();
        let mut resp = String::new();
        reader.read_line(&mut resp).unwrap();
        serde_json::from_str(&resp).unwrap_or_else(|e| panic!("bad json {resp:?}: {e}"))
    };

    // Plan one non-English utterance (e.g. Mandarin/Japanese with spoken_voice=true, english_speech=false)
    // and one English utterance (english_speech=true).
    let plan_resp = rpc(&serde_json::json!({
        "cmd": "plan",
        "plans": [
            {
                "id": "non_en",
                "text": "ni hao",
                "body": {"female": 1.0, "child": 0.0},
                "f0_hz": 168.0,
                "rate": 1.0,
                "english_speech": false,
                "spoken_voice": true,
                "phrases": [{
                    "segments": [
                        {"ipa": "n", "dur": 0.06},
                        {"ipa": "i", "dur": 0.14, "stress": 1, "wordEnd": true},
                        {"ipa": "h", "dur": 0.07},
                        {"ipa": "aʊ̠", "dur": 0.18, "stress": 1, "wordEnd": true}
                    ],
                    "intonation": "statement",
                    "pause": 0.12,
                    "words": ["你", "好"]
                }]
            },
            {
                "id": "en",
                "text": "Hello world.",
                "body": {"female": 0.0, "child": 0.0}
            }
        ]
    }));
    assert_eq!(plan_resp["ok"], true, "{plan_resp}");

    // Render both with default cavity flag and with disable_cavity=true, plus float WAV on non_en.
    for (stem, plan_id, disable_cavity, float_wav) in [
        ("non_en_default", "non_en", false, false),
        ("non_en_nocav", "non_en", true, false),
        ("non_en_float", "non_en", false, true),
        ("en_default", "en", false, false),
        ("en_nocav", "en", true, false),
    ] {
        let r = rpc(&serde_json::json!({
            "cmd": "render",
            "out_dir": out_dir,
            "disable_cavity": disable_cavity,
            "float": float_wav,
            "jobs": [{"stem": stem, "plan_id": plan_id}]
        }));
        assert_eq!(r["ok"], true, "{stem}: {r}");
    }

    let q = rpc(&serde_json::json!({"cmd": "quit"}));
    assert_eq!(q["ok"], true, "{q}");
    let status = child.wait().unwrap();
    assert!(status.success(), "daemon exit: {status}");

    // Non-English must ignore English CHCV0002 cavity weights and match disable_cavity=true bit-for-bit.
    let non_en_def = std::fs::read(format!("{out_dir}/non_en_default.wav")).unwrap();
    let non_en_nocav = std::fs::read(format!("{out_dir}/non_en_nocav.wav")).unwrap();
    assert_eq!(non_en_def, non_en_nocav, "English CHCV0002 cavity leaked into non-English render");

    // English must still apply CHCV0002 cavity weights by default.
    let en_def = std::fs::read(format!("{out_dir}/en_default.wav")).unwrap();
    let en_nocav = std::fs::read(format!("{out_dir}/en_nocav.wav")).unwrap();
    assert_ne!(en_def, en_nocav, "English render unexpectedly skipped CHCV0002 cavity");

    // float=true writes an IEEE float WAV (format tag 3, 32-bit).
    let fwav = std::fs::read(format!("{out_dir}/non_en_float.wav")).unwrap();
    let fmt_tag = u16::from_le_bytes([fwav[20], fwav[21]]);
    let bits = u16::from_le_bytes([fwav[34], fwav[35]]);
    assert_eq!((fmt_tag, bits), (3, 32), "expected 32-bit IEEE float WAV");
}

#[test]
fn render_daemon_flushes_cavity_latency_at_48k() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;

    let conformer = concat!(env!("CARGO_MANIFEST_DIR"), "/../../web/public/data/prosody-en.chcf.gz");
    let out_dir = tmp("daemon-cavity-latency-48k");
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_chimera"))
        .args(["render", "daemon", "--jobs", "1", "--fs", "48000", "--conformer", conformer])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn chimera render daemon");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("\"ready\":true"), "daemon ready: {line}");

    let mut rpc = |payload: &serde_json::Value| -> serde_json::Value {
        writeln!(stdin, "{payload}").unwrap();
        stdin.flush().unwrap();
        let mut resp = String::new();
        reader.read_line(&mut resp).unwrap();
        serde_json::from_str(&resp).unwrap_or_else(|e| panic!("bad json {resp:?}: {e}"))
    };

    let plan_resp = rpc(&serde_json::json!({
        "cmd": "plan",
        "plans": [{
            "id": "en48",
            "text": "The birch canoe slid on the smooth planks.",
            "body": {"female": 1.0, "child": 0.0}
        }]
    }));
    assert_eq!(plan_resp["ok"], true, "{plan_resp}");

    for (stem, disable_cavity) in [("with_cav", false), ("no_cav", true)] {
        let r = rpc(&serde_json::json!({
            "cmd": "render",
            "out_dir": out_dir,
            "disable_cavity": disable_cavity,
            "jobs": [{"stem": stem, "plan_id": "en48"}]
        }));
        assert_eq!(r["ok"], true, "{stem}: {r}");
    }

    let q = rpc(&serde_json::json!({"cmd": "quit"}));
    assert_eq!(q["ok"], true, "{q}");
    assert!(child.wait().unwrap().success());

    let wav_i16 = |name: &str| -> Vec<i16> {
        let b = std::fs::read(format!("{out_dir}/{name}.wav")).unwrap();
        let data_bytes = u32::from_le_bytes([b[40], b[41], b[42], b[43]]) as usize;
        b[44..44 + data_bytes]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    };
    let s_with = wav_i16("with_cav");
    let s_no = wav_i16("no_cav");
    let n_with = s_with.len();
    let n_no = s_no.len();

    let raw_gz = std::fs::read(conformer).unwrap();
    let mut dec = flate2::read::GzDecoder::new(&raw_gz[..]);
    let mut raw = Vec::new();
    std::io::Read::read_to_end(&mut dec, &mut raw).expect("gunzip conformer");
    let model = chimera::phonetics::conformer::ConformerModel::from_bytes(&raw)
        .expect("load shipped conformer");
    let is_noncausal_v8 = model
        .cavity()
        .is_some_and(|c| c.raw_magic() == chimera::voice::cavity::CAVITY_MAGIC_V8);
    if is_noncausal_v8 {
        // CHCV0008 is whole-phrase sample-0 aligned (`cavity_latency_samples() == 0`):
        // output length matches `no_cav` with zero leading silence or utterance-final truncation,
        // while the cavity waveform differs clearly from raw FDTD.
        assert_eq!(
            n_with, n_no,
            "daemon CHCV0008 non-causal render must stay sample-0 aligned: with_cav={n_with}, no_cav={n_no}"
        );
        let max_diff = s_with
            .iter()
            .zip(s_no.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_diff > 500,
            "daemon CHCV0008 render must apply non-causal cavity (max_diff={max_diff})"
        );
    } else {
        // Streaming CHCV0002..CHCV0007 lookahead at 48 kHz adds > 15,000 samples (~312+ ms)
        // that must be flushed by `render daemon` just like `render text`, never truncating final words.
        assert!(
            n_with >= n_no + 15_000,
            "daemon must flush streaming cavity latency: with_cav={n_with}, no_cav={n_no}"
        );
    }
}
