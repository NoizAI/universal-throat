//! `chimera calibrate …`: ports of `tools/calibrate-vowels.ts` and `tools/calibrate-consonants.ts`.
//! They regenerate the tables the engine embeds (`crates/chimera/src/phonetics/*.generated.json`),
//! written as `JSON.stringify(table, null, 1)` wrote them.

use crate::js::{Json, fixed, pad_end, pad_start};
use crate::repo_path;
use chimera::airway::frequency::{find_peaks, transfer_function};
use chimera::anatomy::human::{
    ArticKey, BODY_CHILD, BODY_FEMALE, BODY_MALE, BodyMix, HumanArtic, HumanBody, NEUTRAL, rest_tip,
};
use chimera::math::{clamp, js_max, js_min, js_round, ln, pow};
use chimera::phonetics::inventory::consonants as inventory;
use chimera::phonetics::planner::{VowelTable, apply_vowel_affine, apply_vowel_space, vowel_artic};
use chimera::phonetics::vowel_data::VOWELS;
use chimera::util::optimize::{NelderMeadOpts, nelder_mead};
use chimera::voice::human_airway::HumanAirway;
use chimera::voice::human_voice::HumanVoice;
use chimera::voice::profile::VoiceProfile;
use std::collections::BTreeMap;

const VOWEL_TABLE: &str = "crates/chimera/src/phonetics/vowelTargets.generated.json";
const CONSONANT_TABLE: &str = "crates/chimera/src/phonetics/consonantTargets.generated.json";
const BODIES: [(&str, HumanBody); 3] = [
    ("male", BODY_MALE),
    ("female", BODY_FEMALE),
    ("child", BODY_CHILD),
];

/// Split `--out <file>` from the positional arguments.
fn out_option(a: &[String], default: &str) -> Result<(Vec<String>, String), String> {
    let mut rest = Vec::new();
    let mut out = repo_path(default);
    let mut it = a.iter();
    while let Some(x) = it.next() {
        if x == "--out" {
            out = it.next().ok_or("--out needs a file")?.clone();
        } else {
            rest.push(x.clone());
        }
    }
    Ok((rest, out))
}

fn round3(x: f64) -> f64 {
    js_round(x * 1000.0) / 1000.0
}

/// tbX tbY jaw lipAp lipProt lipWidth root larynx curl
const LO: [f64; 9] = [1.2, 5.0, 0.05, 0.12, 0.0, 0.0, -0.9, -1.3, 0.0];
const HI: [f64; 9] = [4.6, 8.8, 2.3, 2.0, 1.4, 1.0, 0.9, 1.3, 1.0];

/// What an apical vowel (ɿ after z c s, ʅ after zh ch sh r) fixes by construction instead of
/// leaving to the formant fit: the lips (spread and open as for [i], never narrowed or protruded, which
/// is how the fit once hit the formants without the tongue tip) and the tongue tip, held at the
/// place of the consonant before it, opened just enough to be a vowel's constriction. The tongue
/// body, jaw, root and larynx are fitted around that.
struct Apical {
    lip_ap: f64,
    lip_prot: f64,
    lip_width: f64,
    tt_x: f64,
    tt_y: f64,
    curl: f64,
}

/// How far below its sibilant's calibrated constriction an apical vowel's tongue tip sits (the same
/// coordinate as `calibrate consonants` sets, TtY). That constriction is ~0.15 cm² (the fricative's
/// hiss); 0.11 lower it is ~0.3 cm², a vowel's (the fit's own floor is 0.22).
const APICAL_OPENING: f64 = 0.11;

/// The apical vowel `ipa`'s tip, curl and lips for a body: the tip is the place of the sibilant
/// before it (s for ɿ, ʂ for ʅ), from the inventory with its calibrated TtY, and the lips are
/// those of the body's [i] (its already-calibrated entry).
fn apical(ipa: &str, bname: &str, i_lips: Option<[f64; 3]>) -> Option<Apical> {
    let consonant = match ipa {
        "ɿ" => "s",
        "ʅ" => "ʂ",
        _ => return None,
    };
    let c = chimera::phonetics::inventory::phoneme(consonant, bname.into())?.targets;
    let [lip_ap, lip_prot, lip_width] = i_lips?;
    Some(Apical { lip_ap, lip_prot, lip_width, tt_x: c.get(ArticKey::TtX)?, tt_y: c.get(ArticKey::TtY)? - APICAL_OPENING, curl: c.get(ArticKey::TtCurl).unwrap_or(0.0) })
}

/// Where a vowel's Nelder-Mead search starts, when the generic height/back guess is not enough:
/// the (body, vowel) entry whose solved posture is the start. Only the female [u̠] has one, the
/// male's. [u̠] is a corner of the tube (tbX, jaw, lip width at their lower bounds, protrusion at
/// its upper), and from the generic guess the female fit settled in another basin (jaw 1.8,
/// F2 +11 %), as did every start from the English [u] (jaw 1.6, F2 +10 % for male and female).
/// Deterministic: the male body is fitted before the female one, in a full run and, with
/// `--missing`, from the file. The start also centres the cost's priors, as the generic guess does.
fn start_from(ipa: &str, body: &str) -> Option<(&'static str, &'static str)> {
    match (ipa, body) {
        ("u̠", "female") => Some(("male", "u̠")),
        _ => None,
    }
}

/// The 9 fitted coordinates (`VOWEL_KEYS` order) of the entry `ipa` in a body's table.
fn solved_posture(table: &[(String, Json)], ipa: &str) -> Option<Vec<f64>> {
    let Json::Obj(entry) = &table.iter().find(|(k, _)| k == ipa)?.1 else { return None };
    let Json::Obj(artic) = &entry.iter().find(|(k, _)| k == "artic")?.1 else { return None };
    ["tbX", "tbY", "jaw", "lipAp", "lipProt", "lipWidth", "root", "larynx", "ttCurl"]
        .iter()
        .map(|key| match artic.iter().find(|(k, _)| k == key)?.1 {
            Json::Num(x) => Some(x),
            _ => None,
        })
        .collect()
}

fn to_artic(p: &[f64], fixed: Option<&Apical>) -> HumanArtic {
    let (tb_x, tb_y, jaw, mut lip_ap, mut lip_prot, mut lip_width, root, larynx, mut curl) =
        (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
    if let Some(f) = fixed {
        (lip_ap, lip_prot, lip_width, curl) = (f.lip_ap, f.lip_prot, f.lip_width, f.curl);
    }
    let tip = rest_tip(jaw, tb_x, tb_y);
    // rhotic curl raises the tip toward the post-alveolar region
    let (mut tt_x, mut tt_y) = (tip.x - 0.4 * curl, tip.y + 2.0 * curl);
    if let Some(f) = fixed {
        (tt_x, tt_y) = (f.tt_x, f.tt_y);
    }
    HumanArtic {
        tb_x,
        tb_y,
        jaw,
        lip_ap,
        lip_prot,
        lip_width,
        root,
        larynx,
        tt_x,
        tt_y,
        tt_curl: curl,
        ..NEUTRAL
    }
}

/// Resonance peaks of the airway in posture `a` (frequency-domain model), and its narrowest area.
fn formants(air: &mut HumanAirway, freqs: &[f64], a: &HumanArtic) -> (Vec<f64>, f64) {
    air.apply(a, 0.0);
    let el = air.net.linear_elements();
    let h = transfer_function(&el, air.pharynx.first_node(), freqs, &[air.glottis_port]);
    let pk: Vec<f64> = find_peaks(freqs, &h.mag, 150.0)
        .iter()
        .map(|p| p.freq)
        .collect();
    let mut min_area = f64::INFINITY;
    for &x in air.ph_areas.iter().chain(air.or_areas.iter()) {
        min_area = js_min(min_area, x);
    }
    (pk, min_area)
}

/// Articulatory vowel targets fitted to reference formants with the frequency-domain airway
/// model. `calibrate vowels [male|female|child|all] [--missing] [--out file]`
///
/// `--missing` fits only the vowels of `VOWELS` that the table lacks, and keeps every entry it
/// already has byte for byte (the fit isn't bit-reproducible, so a full rerun moves old entries
/// by ±0.001–0.002). New entries are appended after the old ones.
pub fn vowels(a: &[String]) -> Result<(), String> {
    let (mut rest, out) = out_option(a, VOWEL_TABLE)?;
    let missing_only = match rest.iter().position(|x| x == "--missing") {
        Some(i) => {
            rest.remove(i);
            true
        }
        None => false,
    };
    let which = rest.first().map(String::as_str).unwrap_or("all");
    let n = 700;
    let freqs: Vec<f64> = (0..n)
        .map(|i| 120.0 * pow(4600.0 / 120.0, i as f64 / (n - 1) as f64))
        .collect();
    let mut results = match std::fs::read_to_string(&out) {
        Ok(text) => Json::parse(&text).map_err(|e| format!("{out}: {e}"))?,
        Err(_) => Json::Obj(Vec::new()),
    };

    for (bname, body) in BODIES {
        if which != "all" && which != bname {
            continue;
        }
        let mut air = HumanAirway::new(96000.0, body);
        let k = body.scale;
        // `--missing`: start from the entries already in the file and skip those vowels
        let mut table: Vec<(String, Json)> = match (&results, missing_only) {
            (Json::Obj(m), true) => match m.iter().find(|(k, _)| k == bname) {
                Some((_, Json::Obj(old))) => old.clone(),
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        // [i]'s lips (aperture, protrusion, width) once calibrated, for the apical vowels
        let mut i_lips: Option<[f64; 3]> = None;
        for vw in VOWELS {
            if missing_only && table.iter().any(|(k, _)| k == vw.ipa) {
                // an [i] kept from the file still gives the apical vowels its lips: without them
                // a missing ɿ or ʅ was fitted unpinned, with no word of it
                if vw.ipa == "i" {
                    i_lips = solved_posture(&table, "i").map(|p| [p[3], p[4], p[5]]);
                }
                continue;
            }
            let t = match bname {
                "male" => vw.male,
                "female" => vw.female,
                _ => vw.child,
            };
            // initial guess from vowel-space position
            let mut x0 = vec![
                3.5 - 1.3 * vw.back + 0.2 * vw.height * (1.0 - vw.back),
                8.0 - 2.0 * vw.height - 0.25 * vw.back,
                0.25 + 1.4 * vw.height,
                if vw.round {
                    0.35 + 0.6 * vw.height
                } else {
                    0.6 + 1.0 * vw.height
                },
                if vw.round { 0.9 } else { 0.1 },
                if vw.round { 0.12 } else { 0.85 },
                0.4 * (1.0 - vw.back) - 0.5 * vw.height * vw.back,
                0.4 * (1.0 - vw.height) * (1.0 - vw.back) - if vw.round { 0.4 } else { 0.0 },
                if vw.ipa == "ɝ" { 0.6 } else if vw.ipa == "ʅ" { 0.9 } else { 0.0 },
            ];
            if vw.ipa == "ɯ" {
                x0 = vec![2.6, 7.35, 0.25, 0.5, 0.1, 0.65, 0.4, 0.2, 0.0];
            }
            // a declared start replaces the generic guess, and the priors below centre on it too
            if let Some(start) = start_from(vw.ipa, bname)
                .and_then(|(b, e)| match &results {
                    Json::Obj(m) => match &m.iter().find(|(k, _)| k == b)?.1 {
                        Json::Obj(t) => solved_posture(t, e),
                        _ => None,
                    },
                    _ => None,
                })
            {
                x0 = start;
            }
            let jaw_prior = 0.2 + 1.5 * vw.height;
            let pinned = apical(vw.ipa, bname, i_lips);
            // the apical vowels' tongue body and jaw are held a little nearer the vowel-space guess
            // (a close vowel, the tongue hardly leaving the consonant): with the tip and lips
            // pinned the fit otherwise spent the jaw (1.4) and the body on the formants. 0.05 held
            // them best but cost F2 +10% and F3 -10%; 0.01 keeps the formants within 11%.
            let (w_body, w_jaw) = if pinned.is_some() { (0.01, 0.01) } else { (0.006, 0.004) };
            let mut cost = |p: &[f64]| -> f64 {
                let a = to_artic(p, pinned.as_ref());
                // the apical vowels' fixed lips and curl, in the priors below too
                let mut q = p.to_vec();
                if let Some(f) = &pinned {
                    (q[3], q[4], q[5], q[8]) = (f.lip_ap, f.lip_prot, f.lip_width, f.curl);
                }
                let p = &q[..];
                let (f, min_area) = formants(&mut air, &freqs, &a);
                if f.len() < 3 {
                    return 50.0;
                }
                let mut c = 0.0;
                let w = [1.0, 1.0, if matches!(vw.ipa, "ɝ" | "ʅ") { 1.2 } else { 0.45 }];
                for i in 0..3 {
                    c += w[i] * pow(ln(f[i] / t[i]), 2.0);
                }
                // physiology priors (soft)
                let min_ok = 0.22 * k * k;
                if min_area < min_ok {
                    c += 0.4 * pow((min_ok - min_area) / min_ok, 2.0);
                }
                c += w_jaw * pow(p[2] - jaw_prior, 2.0);
                let open = vw.height > 0.6;
                if vw.round {
                    let (w_max, p_min, ap_max) = (
                        if open { 0.45 } else { 0.3 },
                        if open { 0.35 } else { 0.6 },
                        0.3 + 0.7 * vw.height,
                    );
                    c += 0.05 * pow(js_max(0.0, p[5] - w_max), 2.0)
                        + 0.05 * pow(js_max(0.0, p_min - p[4]), 2.0)
                        + 0.05 * pow(js_max(0.0, p[3] - ap_max), 2.0);
                } else {
                    let ap_prior = 0.35 + 0.75 * p[2];
                    c += 0.05 * pow(js_max(0.0, 0.55 - p[5]), 2.0)
                        + 0.05 * pow(js_max(0.0, p[4] - 0.35), 2.0)
                        + 0.03 * pow(js_max(0.0, (p[3] - ap_prior).abs() - 0.35), 2.0);
                }
                c += 0.002 * p[6] * p[6] + 0.006 * p[7] * p[7];
                // the tongue body near where the vowel's height and backness put it: many postures
                // give the same formants, and without this the fit wandered (a schwa with the
                // tongue as low as /ɑ/), making every transition through it needlessly long
                c += w_body * (pow(p[0] - x0[0], 2.0) + pow(p[1] - x0[1], 2.0));
                if !matches!(vw.ipa, "ɝ" | "ʅ") {
                    c += 0.5 * p[8] * p[8];
                }
                c
            };
            let opts = |step: [f64; 9], max_iter: usize| NelderMeadOpts {
                lo: Some(LO.to_vec()),
                hi: Some(HI.to_vec()),
                step: Some(step.to_vec()),
                max_iter: Some(max_iter),
                tol: None,
            };
            let mut best = nelder_mead(
                &mut cost,
                &x0,
                opts([0.4, 0.4, 0.3, 0.25, 0.3, 0.25, 0.3, 0.3, 0.2], 1800),
            );
            // restart from the best point to escape shallow minima
            for _ in 0..2 {
                let nb = nelder_mead(
                    &mut cost,
                    &best.x,
                    opts([0.2, 0.2, 0.15, 0.12, 0.15, 0.12, 0.15, 0.15, 0.1], 1000),
                );
                if nb.fx < best.fx {
                    best = nb;
                }
            }
            let a = to_artic(&best.x, pinned.as_ref());
            if vw.ipa == "i" {
                i_lips = Some([a.lip_ap, a.lip_prot, a.lip_width]);
            }
            let (f, _) = formants(&mut air, &freqs, &a);
            let err: Vec<f64> = (0..3)
                .map(|i| match f.get(i) {
                    Some(&fi) if fi != 0.0 && !fi.is_nan() => (100.0 * (fi - t[i])) / t[i],
                    _ => f64::NAN,
                })
                .collect();
            let nums = |xs: &mut dyn Iterator<Item = f64>| Json::Arr(xs.map(Json::Num).collect());
            let artic = [
                ("tbX", a.tb_x),
                ("tbY", a.tb_y),
                ("jaw", a.jaw),
                ("lipAp", a.lip_ap),
                ("lipProt", a.lip_prot),
                ("lipWidth", a.lip_width),
                ("root", a.root),
                ("larynx", a.larynx),
                ("ttX", a.tt_x),
                ("ttY", a.tt_y),
                ("ttCurl", a.tt_curl),
            ];
            table.push((
                vw.ipa.to_string(),
                Json::Obj(vec![
                    (
                        "artic".into(),
                        Json::Obj(
                            artic
                                .iter()
                                .map(|(k, x)| (k.to_string(), Json::Num(round3(*x))))
                                .collect(),
                        ),
                    ),
                    (
                        "formants".into(),
                        nums(&mut f.iter().take(4).map(|&x| js_round(x))),
                    ),
                    ("target".into(), nums(&mut t.iter().map(|&x| js_round(x)))),
                    (
                        "err".into(),
                        nums(&mut err.iter().map(|&e| js_round(e * 10.0) / 10.0)),
                    ),
                ]),
            ));
            println!(
                "{} {} F={}  T={}  err%={}  tb=({},{}) jaw={} lip={}/{}/{} root={} lx={} curl={}",
                pad_end(bname, 6),
                pad_end(vw.ipa, 2),
                f.iter()
                    .take(3)
                    .map(|x| pad_start(&fixed(*x, 0), 5))
                    .collect::<String>(),
                t.iter()
                    .map(|x| pad_start(&fixed(*x, 0), 5))
                    .collect::<String>(),
                err.iter()
                    .map(|e| pad_start(&fixed(*e, 1), 6))
                    .collect::<String>(),
                fixed(a.tb_x, 2),
                fixed(a.tb_y, 2),
                fixed(a.jaw, 2),
                fixed(a.lip_ap, 2),
                fixed(a.lip_prot, 2),
                fixed(a.lip_width, 2),
                fixed(a.root, 2),
                fixed(a.larynx, 2),
                fixed(a.tt_curl, 2)
            );
        }
        results.set(bname, Json::Obj(table));
    }
    std::fs::write(&out, results.stringify(1)).map_err(|e| format!("{out}: {e}"))?;
    println!("wrote {out}");
    Ok(())
}

/// The main coordinate of each fricative set so the constriction area matches its target
/// (adult-male target × body scale²) in an /a/-like context: bisection on the monotonic contact
/// model. Reads the vowel table (its /ɑ/) from disk. `calibrate consonants [--out file]`
pub fn consonants(a: &[String]) -> Result<(), String> {
    let (_, out) = out_option(a, CONSONANT_TABLE)?;
    let vpath = repo_path(VOWEL_TABLE);
    let vtext = std::fs::read_to_string(&vpath).map_err(|e| format!("{vpath}: {e}"))?;
    let vtable: VowelTable = serde_json::from_str(&vtext).map_err(|e| format!("{vpath}: {e}"))?;
    let mut result: Vec<(String, Json)> = Vec::new();
    for (name, body) in BODIES {
        let mut air = HumanAirway::new(96000.0, body);
        let mut ctx = vtable[name]["ɑ"].artic.apply_to(&NEUTRAL);
        ctx.set(ArticKey::Jaw, 0.55);
        let mut table: Vec<(String, Json)> = Vec::new();
        for p in inventory() {
            let (Some(area), Some(key)) = (p.area, p.cal_key) else {
                continue;
            };
            if area == 0.0 || area.is_nan() {
                continue;
            }
            let target = area * body.scale * body.scale;
            let mut min_area = |v: f64| -> f64 {
                let mut a = p.targets.apply_to(&ctx);
                a.set(key, v);
                air.apply(&a, 0.0);
                let mut m = f64::INFINITY;
                for &x in air.ph_min.iter().chain(air.or_min.iter()) {
                    if x < m {
                        m = x;
                    }
                }
                m
            };
            // search direction: area decreases as the coordinate moves toward closure
            let base = p.targets.get(key).unwrap_or(f64::NAN);
            let (mut lo, mut hi) = (base - 1.2, base + 1.2);
            let decreasing = min_area(hi) < min_area(lo); // area falls as value rises?
            for _ in 0..40 {
                let mid = (lo + hi) / 2.0;
                let area_mid = min_area(mid);
                if (area_mid > target) == decreasing {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let v = (lo + hi) / 2.0;
            let got = min_area(v);
            table.push((
                p.ipa.to_string(),
                Json::Obj(vec![(key.name().to_string(), Json::Num(round3(v)))]),
            ));
            println!(
                "{} {} {}={} area {} (target {})",
                pad_end(name, 6),
                pad_end(p.ipa, 3),
                key.name(),
                fixed(v, 3),
                fixed(got, 3),
                fixed(target, 3)
            );
        }
        result.push((name.to_string(), Json::Obj(table)));
    }
    std::fs::write(&out, Json::Obj(result).stringify(1)).map_err(|e| format!("{out}: {e}"))?;
    Ok(())
}

/// Speaker-specific per-vowel articulatory calibration on a voice profile's actual sculpted
/// vocal tract using CHIMERA's frequency-domain transfer-function solver (< 1 s for all vowels).
///
/// Usage: `chimera calibrate speaker <profile.json> <targets.json> [--body male|female|child] [--reg 0.004] [--out file]`
///
/// `<targets.json>` maps IPA vowel keys (e.g. `"i"`, `"æ"`, `"ɑ̘"`, `"u̟"`, `"ɝ"`) to either
/// `[f1, f2, f3]` / `[f1, f2, f3, f4]` (Hz, `<= 0` omits a formant) or `{"f": [...], "w": 1.0}`.
/// Emits a `phoneShift` JSON map (`ipa -> {articKey: delta}`) relative to stock + `vowelAffine`.
pub fn speaker(a: &[String]) -> Result<(), String> {
    let mut pos: Vec<String> = Vec::new();
    let mut out_path: Option<String> = None;
    let mut body_override: Option<String> = None;
    let mut reg_weight: f64 = 0.004;
    let mut relative = false;
    let mut it = a.iter();
    while let Some(x) = it.next() {
        match x.as_str() {
            "--out" => out_path = Some(it.next().ok_or("--out needs a file")?.clone()),
            "--body" => body_override = Some(it.next().ok_or("--body needs male|female|child")?.clone()),
            "--reg" => {
                let s = it.next().ok_or("--reg needs a number")?;
                reg_weight = s.parse::<f64>().map_err(|e| format!("--reg {s:?}: {e}"))?;
            }
            "--relative" => relative = true,
            _ => pos.push(x.clone()),
        }
    }
    if pos.len() < 2 {
        return Err("usage: chimera calibrate speaker <profile.json> <targets.json> [--body male|female|child] [--reg 0.004] [--out file]".into());
    }
    let prof_text = std::fs::read_to_string(&pos[0]).map_err(|e| format!("{}: {e}", pos[0]))?;
    let mut profile: VoiceProfile = serde_json::from_str(&prof_text).map_err(|e| format!("{}: {e}", pos[0]))?;
    profile.phone_shift = None; // solve fresh deltas relative to stock + vowelAffine
    let clamped = profile.clamped();
    let mix: BodyMix = match body_override.as_deref() {
        Some(b) => crate::body_mix(b)?,
        None => clamped.base.unwrap_or_else(|| BodyMix::new(0.0, 0.0)),
    };
    let tgt_text = std::fs::read_to_string(&pos[1]).map_err(|e| format!("{}: {e}", pos[1]))?;
    let tgt_val: serde_json::Value = serde_json::from_str(&tgt_text).map_err(|e| format!("{}: {e}", pos[1]))?;
    let tgt_obj = tgt_val.as_object().ok_or("targets.json must be a JSON object")?;

    let mut items: Vec<(String, Vec<f64>, f64)> = Vec::new();
    for (ipa, v) in tgt_obj {
        let (fs, w) = if let Some(arr) = v.as_array() {
            (arr.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<_>>(), 1.0)
        } else if let Some(obj) = v.as_object() {
            let fs = obj
                .get("f")
                .and_then(|x| x.as_array())
                .map(|arr| arr.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<_>>())
                .unwrap_or_default();
            let w = obj.get("w").and_then(|x| x.as_f64()).unwrap_or(1.0);
            (fs, clamp(w, 0.1, 3.0))
        } else {
            continue;
        };
        if fs.len() >= 2 {
            items.push((ipa.clone(), fs, w));
        }
    }

    let n_freq = 400;
    let freqs: Vec<f64> = (0..n_freq)
        .map(|i| 120.0 * pow(5400.0 / 120.0, i as f64 / (n_freq - 1) as f64))
        .collect();
    let schwa = vowel_artic("ə", mix);
    let affine = clamped.vowel_affine();
    let epilarynx = clamped.epilarynx.unwrap_or(NEUTRAL.epilarynx);

    const KEYS: [&str; 9] = ["tbX", "tbY", "jaw", "lipAp", "lipProt", "lipWidth", "root", "larynx", "ttCurl"];
    const ARTIC_KEYS: [ArticKey; 9] = [
        ArticKey::TbX,
        ArticKey::TbY,
        ArticKey::Jaw,
        ArticKey::LipAp,
        ArticKey::LipProt,
        ArticKey::LipWidth,
        ArticKey::Root,
        ArticKey::Larynx,
        ArticKey::TtCurl,
    ];
    const MAX_D: [f64; 9] = [0.85, 0.80, 0.65, 0.55, 0.55, 0.40, 0.55, 0.55, 0.45];
    const REG_SC: [f64; 9] = [0.60, 0.60, 0.50, 0.45, 0.45, 0.35, 0.50, 0.50, 0.35];
    const SPK_LO: [f64; 9] = [1.2, 4.6, 0.05, 0.12, -0.05, 0.04, -1.30, -1.35, 0.0];
    const SPK_HI: [f64; 9] = [5.3, 8.7, 2.4, 2.1, 1.45, 1.0, 1.30, 1.35, 1.2];

    let solved: Vec<(String, BTreeMap<String, f64>, String)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(items.len());
        for (ipa, tgt, conf) in &items {
            let freqs = &freqs;
            let clamped = &clamped;
            let schwa = &schwa;
            let affine = &affine;
            handles.push(s.spawn(move || {
                let mut voice = HumanVoice::new(crate::FS, mix.body(), 2);
                voice.set_spoken_english(true);
                voice.apply_voice_profile(clamped);
                voice.airway.set_glottal_drive(1.0, 0.0);
                let k = voice.airway.body.scale;

                if let Some(mut base_patch) = vowel_artic(ipa, mix) {
                    if let (Some(sp), Some(sch)) = (clamped.vowel_space, schwa.as_ref()) {
                        apply_vowel_space(&mut base_patch, sch, sp);
                    }
                    if let (Some(af), Some(sch)) = (affine.as_ref(), schwa.as_ref()) {
                        apply_vowel_affine(&mut base_patch, sch, ipa, af);
                    }
                    let rhotic = ipa.starts_with('ɝ') || ipa.starts_with('ɚ');
                    let has_explicit_tip = base_patch.get(ArticKey::TtX).is_some() && base_patch.get(ArticKey::TtY).is_some();

                    let dim = if rhotic { 9 } else { 8 };
                    let x0_full: [f64; 9] = std::array::from_fn(|idx| {
                        base_patch.get(ARTIC_KEYS[idx]).unwrap_or(NEUTRAL.get(ARTIC_KEYS[idx])).clamp(SPK_LO[idx], SPK_HI[idx])
                    });
                    let x0: Vec<f64> = x0_full[..dim].to_vec();
                    let lo: Vec<f64> = (0..dim).map(|i| js_max(SPK_LO[i], x0_full[i] - MAX_D[i])).collect();
                    let hi: Vec<f64> = (0..dim).map(|i| js_min(SPK_HI[i], x0_full[i] + MAX_D[i])).collect();

                    let to_full = |p: &[f64]| -> [f64; 9] {
                        let mut full = x0_full;
                        full[..dim].copy_from_slice(&p[..dim]);
                        full
                    };
                    let eval_artic = |p: &[f64], v: &HumanVoice| -> HumanArtic {
                        let full = to_full(p);
                        let mut a = to_artic(&full, None);
                        a.epilarynx = epilarynx;
                        v.apply_setting_bias(a, 1.0)
                    };

                    let a0 = eval_artic(&x0, &voice);
                    let (f_before, _) = formants(&mut voice.airway, freqs, &a0);
                    let tgt_hz: Vec<f64> = if relative {
                        (0..tgt.len().min(f_before.len()))
                            .map(|i| if tgt[i] > 0.4 && tgt[i] < 2.2 { f_before[i] * tgt[i] } else { 0.0 })
                            .collect()
                    } else {
                        tgt.clone()
                    };

                    let fw = [1.0, 1.35, if rhotic { 1.35 } else { 0.85 }, 0.25];
                    let min_ok = 0.22 * k * k;
                    let mut cost = |p: &[f64]| -> f64 {
                        let a = eval_artic(p, &voice);
                        let (f, min_area) = formants(&mut voice.airway, freqs, &a);
                        if f.len() < 3 {
                            return 50.0;
                        }
                        let mut c = 0.0;
                        for i in 0..tgt_hz.len().min(4).min(f.len()) {
                            if tgt_hz[i] > 50.0 && f[i] > 50.0 {
                                c += conf * fw[i] * pow(ln(f[i] / tgt_hz[i]), 2.0);
                            }
                        }
                        if min_area < min_ok {
                            c += 0.6 * pow((min_ok - min_area) / min_ok, 2.0);
                        }
                        let mut reg = 0.0;
                        for i in 0..dim {
                            let d = (p[i] - x0[i]) / REG_SC[i];
                            reg += d * d;
                        }
                        c + reg_weight * reg
                    };

                    let base_steps = [0.28, 0.28, 0.22, 0.18, 0.22, 0.16, 0.22, 0.22, 0.15];
                    let mk_opts = |scale: f64, max_iter: usize| NelderMeadOpts {
                        lo: Some(lo.clone()),
                        hi: Some(hi.clone()),
                        step: Some(base_steps[..dim].iter().map(|s| s * scale).collect()),
                        max_iter: Some(max_iter),
                        tol: None,
                    };
                    let mut best = nelder_mead(&mut cost, &x0, mk_opts(1.0, 650));
                    let nb = nelder_mead(&mut cost, &best.x, mk_opts(0.45, 350));
                    if nb.fx < best.fx {
                        best = nb;
                    }

                    let a1 = eval_artic(&best.x, &voice);
                    let (f_after, _) = formants(&mut voice.airway, freqs, &a1);

                    let mut deltas: BTreeMap<String, f64> = BTreeMap::new();
                    for i in 0..dim {
                        let d = best.x[i] - x0[i];
                        if d.abs() >= 0.005 {
                            deltas.insert(KEYS[i].to_string(), js_round(d * 10000.0) / 10000.0);
                        }
                    }
                    if has_explicit_tip {
                        let full1 = to_full(&best.x);
                        let raw1 = to_artic(&full1, None);
                        if let Some(bx) = base_patch.get(ArticKey::TtX) {
                            let d = raw1.tt_x - bx;
                            if d.abs() >= 0.005 {
                                deltas.insert("ttX".to_string(), js_round(d * 10000.0) / 10000.0);
                            }
                        }
                        if let Some(by) = base_patch.get(ArticKey::TtY) {
                            let d = raw1.tt_y - by;
                            if d.abs() >= 0.005 {
                                deltas.insert("ttY".to_string(), js_round(d * 10000.0) / 10000.0);
                            }
                        }
                    }
                    let fmt3 = |v: &[f64]| -> String {
                        format!(
                            "{:4.0}/{:4.0}/{:4.0}",
                            v.first().copied().unwrap_or(0.0),
                            v.get(1).copied().unwrap_or(0.0),
                            v.get(2).copied().unwrap_or(0.0)
                        )
                    };
                    let line = format!(
                        "  {:4} (w={:.2}): {} -> {}  [tgt {}]",
                        ipa,
                        conf,
                        fmt3(&f_before),
                        fmt3(&f_after),
                        fmt3(&tgt_hz),
                    );
                    return Some((ipa.clone(), deltas, line));
                }

                // Voiced sonorant calibration (/ɫ l ɹ w j/): optimize non-closure posture keys only
                // (tbX, tbY, jaw, lipProt, root, larynx), leaving consonant tip/lateral/lipAp locked!
                let mut son = chimera::phonetics::inventory::phoneme(ipa, mix)?;
                if son.voicing != chimera::phonetics::inventory::Voicing::Voiced
                    || !matches!(
                        son.manner,
                        chimera::phonetics::inventory::Manner::Approximant | chimera::phonetics::inventory::Manner::Lateral
                    )
                {
                    return None;
                }
                if ipa == "ɹ" {
                    son.targets.set(ArticKey::Larynx, -0.8);
                    son.targets.set(ArticKey::Root, -0.9);
                }
                let base_a = son.targets.apply_to(&NEUTRAL);
                const SON_KEYS: [&str; 6] = ["tbX", "tbY", "jaw", "lipProt", "root", "larynx"];
                const SON_AK: [ArticKey; 6] = [
                    ArticKey::TbX,
                    ArticKey::TbY,
                    ArticKey::Jaw,
                    ArticKey::LipProt,
                    ArticKey::Root,
                    ArticKey::Larynx,
                ];
                const SON_LO: [f64; 6] = [1.2, 4.8, 0.05, -0.05, -1.30, -1.35];
                const SON_HI: [f64; 6] = [5.1, 8.1, 2.2, 1.45, 1.30, 1.35];
                const SON_MAX_D: [f64; 6] = [0.60, 0.55, 0.45, 0.45, 0.50, 0.50];
                let x0: Vec<f64> = SON_AK.iter().enumerate().map(|(i, &ak)| base_a.get(ak).clamp(SON_LO[i], SON_HI[i])).collect();
                let lo: Vec<f64> = (0..6).map(|i| js_max(SON_LO[i], x0[i] - SON_MAX_D[i])).collect();
                let hi: Vec<f64> = (0..6).map(|i| js_min(SON_HI[i], x0[i] + SON_MAX_D[i])).collect();

                let eval_son = |p: &[f64], v: &HumanVoice| -> HumanArtic {
                    let mut a = base_a;
                    for i in 0..6 {
                        a.set(SON_AK[i], p[i]);
                    }
                    a.epilarynx = epilarynx;
                    v.apply_setting_bias(a, 1.0)
                };
                let a0 = eval_son(&x0, &voice);
                let (f_before, _) = formants(&mut voice.airway, freqs, &a0);
                let tgt_hz: Vec<f64> = if relative {
                    (0..tgt.len().min(f_before.len()))
                        .map(|i| if tgt[i] > 0.4 && tgt[i] < 2.2 { f_before[i] * tgt[i] } else { 0.0 })
                        .collect()
                } else {
                    tgt.clone()
                };
                let fw = [0.8, 1.4, 1.1, 0.2];
                let mut cost = |p: &[f64]| -> f64 {
                    let a = eval_son(p, &voice);
                    let (f, _) = formants(&mut voice.airway, freqs, &a);
                    if f.len() < 3 {
                        return 50.0;
                    }
                    let mut c = 0.0;
                    for i in 0..tgt_hz.len().min(4).min(f.len()) {
                        if tgt_hz[i] > 50.0 && f[i] > 50.0 {
                            c += conf * fw[i] * pow(ln(f[i] / tgt_hz[i]), 2.0);
                        }
                    }
                    let mut reg = 0.0;
                    for i in 0..6 {
                        let d = (p[i] - x0[i]) / 0.45;
                        reg += d * d;
                    }
                    c + (reg_weight * 1.5) * reg
                };
                let best = nelder_mead(
                    &mut cost,
                    &x0,
                    NelderMeadOpts {
                        lo: Some(lo),
                        hi: Some(hi),
                        step: Some(vec![0.22; 6]),
                        max_iter: Some(500),
                        tol: None,
                    },
                );
                let a1 = eval_son(&best.x, &voice);
                let (f_after, _) = formants(&mut voice.airway, freqs, &a1);
                let mut deltas: BTreeMap<String, f64> = BTreeMap::new();
                for i in 0..6 {
                    let d = best.x[i] - x0[i];
                    if d.abs() >= 0.005 {
                        deltas.insert(SON_KEYS[i].to_string(), js_round(d * 10000.0) / 10000.0);
                    }
                }
                let fmt3 = |v: &[f64]| -> String {
                    format!(
                        "{:4.0}/{:4.0}/{:4.0}",
                        v.first().copied().unwrap_or(0.0),
                        v.get(1).copied().unwrap_or(0.0),
                        v.get(2).copied().unwrap_or(0.0)
                    )
                };
                let line = format!(
                    "  {:4} (son w={:.2}): {} -> {}  [tgt {}]",
                    ipa,
                    conf,
                    fmt3(&f_before),
                    fmt3(&f_after),
                    fmt3(&tgt_hz),
                );
                Some((ipa.clone(), deltas, line))
            }));
        }
        handles.into_iter().filter_map(|h| h.join().ok().flatten()).collect()
    });

    let mut shift_map: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for (ipa, deltas, line) in solved {
        eprintln!("{line}");
        if !deltas.is_empty() {
            shift_map.insert(ipa, deltas);
        }
    }
    let json_out = serde_json::to_string_pretty(&shift_map).map_err(|e| e.to_string())?;
    match out_path {
        Some(path) => std::fs::write(&path, format!("{json_out}\n")).map_err(|e| format!("{path}: {e}"))?,
        None => println!("{json_out}"),
    }
    Ok(())
}
