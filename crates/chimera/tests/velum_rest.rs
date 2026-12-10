//! A lowered velum rests above the tongue: it does not pass through it (issue #203).
//!
//! The velum is a flap that turns about the hard palate's edge as its port opens. Turning freely it
//! passes through a back vowel's tongue body, sealing the mouth at the planner's own ports (0.3
//! and 0.45 cm²) and the pharynx behind it at wider ports.
use chimera::anatomy::human::{BODY_CHILD, BODY_FEMALE, BODY_MALE, HumanBody, HumanFrame, HumanVocalTract, NEUTRAL};
use chimera::phonetics::planner::vowel_table;

const BODIES: [(&str, HumanBody); 3] = [("male", BODY_MALE), ("female", BODY_FEMALE), ("child", BODY_CHILD)];

fn narrowest(tract: &mut HumanVocalTract, frame: &mut HumanFrame, a: &chimera::anatomy::human::HumanArtic) -> (f64, f64) {
    let (mut ph, mut or) = (vec![0.0; 20], vec![0.0; 24]);
    tract.compute(a, frame);
    tract.resample(a, frame, &mut ph, &mut or, None, None);
    (ph.iter().copied().fold(f64::MAX, f64::min), or.iter().copied().fold(f64::MAX, f64::min))
}

#[test]
fn lowering_the_velum_closes_neither_the_mouth_nor_the_pharynx_of_any_vowel() {
    let mut bad = Vec::new();
    for (name, body) in BODIES {
        let mut tract = HumanVocalTract::new(body);
        let mut frame = HumanFrame::default();
        let mut vowels: Vec<&String> = vowel_table()[name].keys().collect();
        vowels.sort();
        for vw in vowels {
            let mut a = vowel_table()[name][vw].artic.apply_to(&NEUTRAL);
            a.velum = 0.0;
            let (ph0, or0) = narrowest(&mut tract, &mut frame, &a);
            for port in [0.3, 0.45, 0.8, 1.2] {
                a.velum = port;
                let (ph, or) = narrowest(&mut tract, &mut frame, &a);
                if ph < f64::min(0.2, 0.8 * ph0) || or < f64::min(0.1, 0.8 * or0) {
                    bad.push(format!("{name} {vw} port {port}: pharynx {ph:.3} (raised {ph0:.3}), mouth {or:.3} (raised {or0:.3})"));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} postures close as the velum lowers:\n{}", bad.len(), bad.join("\n"));
}
