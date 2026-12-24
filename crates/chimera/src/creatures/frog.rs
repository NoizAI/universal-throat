//! American bullfrog: deep pulsed self-oscillating bilateral vocal folds feeding a buccal cavity
//! branched into a thin, compliant inflatable gular vocal sac whose stretched membrane radiates
//! the resonant two-peak "jug-o-rum" croak (~200 Hz sac resonance + ~1.1 kHz buccal resonance)
//! even with the mouth completely sealed.

use super::asym_glottis::AsymTwoMassGlottis;
use super::build::{CMH2O, TubeArea, TubeOpts, fill_areas, lungs, tube};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, NoiseSpec, PortSpec, Tube, tiny};
use crate::math::{PI, Rng, clamp, exp, js_max, js_min, sin, sqrt};
use crate::physics::{WALL_TRACHEA, WallParams};

const PITCH: usize = 0;
const SAC: usize = 1;
const CROAK: usize = 2;
const MOUTH: usize = 3;
const PRESSURE: usize = 4;

/// Ultra-thin, taut elastic gular vocal-sac balloon skin: natural membrane resonance ~250 Hz
/// with efficient coupling so both the ~250 Hz sac boom and ~1.1-1.5 kHz buccal buzz radiate vividly!
const WALL_SAC: WallParams = WallParams {
    mass: 0.085,
    resistance: 360.0,
    stiffness: 2.1e5,
};

/// Thin, compliant frog buccal-floor membrane transmitting the bright ~1.1-1.6 kHz banjo-buzz formant.
const WALL_BUCCAL: WallParams = WallParams {
    mass: 0.22,
    resistance: 520.0,
    stiffness: 3.4e5,
};

pub struct Frog {
    net: AirwayNetwork,
    folds: AsymTwoMassGlottis,
    tubes: Vec<(&'static str, Tube)>,
    trachea: Tube,
    buccal: Tube,
    sac: Tube,
    lungs: usize,
    glottis: usize,
    sac_slit: usize,
    buccal_area: Vec<f64>,
    sac_area: Vec<f64>,
    rng: Rng,
    pulse_wob_sm: f64,
    mouth_sm: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut net = AirwayNetwork::new(fs);
    let trachea = tube(&mut net, "trachea", fs, 4.5, TubeArea::Uniform(1.4), TubeOpts { wall: Some(WALL_TRACHEA), ..Default::default() });
    let buccal = tube(&mut net, "buccal", fs, 6.2, TubeArea::Uniform(3.6), TubeOpts { wall: Some(WALL_BUCCAL), wall_radiation: Some(0.95), perimeter_factor: Some(1.65), ..Default::default() });
    let sac = tube(&mut net, "sac", fs, 7.6, TubeArea::Uniform(11.0), TubeOpts { wall: Some(WALL_SAC), wall_radiation: Some(1.0), perimeter_factor: Some(2.6), ..Default::default() });

    let lung_node = lungs(&mut net, trachea.first_node(), 1.4);
    let glottis = net.add_port(trachea.last_node(), buccal.first_node(), PortSpec::new(0.0, 0.35).kinetic(0.37, 1.0).slit(sqrt(1.4) * 0.9));
    // Floor-of-mouth vocal slit coupling buccal cavity into the inflatable gular vocal sac
    let sac_slit = net.add_port(buccal.node(buccal.n / 2), sac.first_node(), PortSpec::new(2.0, 0.40).kinetic(0.20, 0.60));
    let lip_rad = net.add_radiation(buccal.last_node());
    net.set_flanagan_rad_out(true);
    net.set_lip_radiation(lip_rad, 1.15);
    net.set_lip_radiation_baffle(1.20);
    net.finalize();

    let mut folds = AsymTwoMassGlottis::new(fs, 0xF806_2026);
    folds.params.p_ref_cmh2o = 11.0;
    folds.params.conv_ratio = 0.58;
    folds.params.a0_rest = 0.24;
    folds.params.zipper_frac = 0.015;
    folds.params.return_frac = 0.012;
    folds.params.fillet = 0.005;
    folds.params.dp_pitch_couple = 0.16;

    let tubes = vec![("trachea", trachea), ("buccal", buccal), ("sac", sac)];
    Box::new(Frog {
        net,
        folds,
        tubes,
        trachea,
        buccal,
        sac,
        lungs: lung_node,
        glottis,
        sac_slit,
        buccal_area: vec![0.0; buccal.n],
        sac_area: vec![0.0; sac.n],
        rng: Rng::new(0xF806_9001),
        pulse_wob_sm: 0.0,
        mouth_sm: 0.02,
    })
}

impl CreatureSim for Frog {
    fn net(&self) -> Option<&AirwayNetwork> {
        Some(&self.net)
    }
    fn net_mut(&mut self) -> Option<&mut AirwayNetwork> {
        Some(&mut self.net)
    }
    fn tubes(&self) -> &[(&'static str, Tube)] {
        &self.tubes
    }
    fn gain(&self) -> f64 {
        5.6e-7
    }
    fn dc_block_hz(&self) -> f64 {
        8.0
    }
    fn control(&mut self, p: &[f64], gate: f64, dt: f64) {
        let croak = clamp(p[CROAK], 0.0, 1.0);
        let mouth = clamp(p[MOUTH], 0.0, 1.0);
        let infl = clamp(p[SAC], 0.0, 1.0);
        self.mouth_sm = mouth;

        // Organic pulmonary push wobble (~9 Hz) gives lifelike vibrating bullfrog belly pressure
        let a_w = 1.0 - exp(-dt * 55.0);
        let g_w = sqrt(js_max(1.0 / js_max(a_w, 1e-4), 1.0));
        self.pulse_wob_sm += a_w * (self.rng.bipolar() * g_w - self.pulse_wob_sm);
        let p_wob = 1.0 + 0.09 * clamp(self.pulse_wob_sm, -1.8, 1.8);
        self.net.set_fixed_pressure(self.lungs, p[PRESSURE] * CMH2O * gate * clamp(p_wob, 0.72, 1.32));

        let f = &mut self.folds.params;
        f.f0 = p[PITCH] * (1.0 + 0.015 * clamp(self.pulse_wob_sm, -1.8, 1.8));
        // Scale glottal excursion down when mouth snaps wide open (distress scream) so scream & croak stay balanced
        f.area_scale = (0.52 - 0.26 * mouth) * (0.88 + 0.26 * croak);
        f.abduction = 0.008;
        f.chink = 0.008;
        // Crisp banjo-string bullfrog arytenoid pulses: strong ~250 Hz sac peak + ~1.1-1.5 kHz buzzing twang!
        f.asymmetry = clamp(0.08 + 0.24 * croak + 0.18 * mouth, 0.0, 0.65);
        f.ventricular = 0.12 * croak * (1.0 - mouth);
        f.damp = 0.62 - 0.16 * croak + 0.24 * mouth;
        f.a0_rest = 0.21 + 0.07 * (1.0 - croak);
        f.conv_ratio = 0.57 + 0.08 * mouth;
        f.zipper_frac = 0.014 + 0.025 * (1.0 - croak);
        f.return_frac = 0.010 + 0.025 * (1.0 - croak);
        f.fillet = 0.004 + 0.010 * (1.0 - croak);
        f.flutter = 0.055 + 0.05 * croak;
        f.drift_depth = 0.014 + 0.015 * mouth;
        f.turb_jitter = 0.022 + 0.035 * croak;

        let b_areas = fill_areas(
            self.buccal,
            |u| {
                if u > 0.82 {
                    if mouth < 0.02 {
                        // Subtle nostril/lip-rim acoustic coupling lets the 1.2-1.5 kHz buccal buzz radiate vividly alongside the taut gular sac!
                        0.048
                    } else {
                        0.06 + 5.2 * mouth
                    }
                } else {
                    2.8 + 1.8 * sin(PI * u)
                }
            },
            &mut self.buccal_area,
        );
        self.net.set_tube_targets(self.buccal, b_areas, None, None);

        // Classic bullfrog "jug-o-rum" calls: booming resonant two-peak banjo-bass phrasing
        let s_areas = fill_areas(
            self.sac,
            |u| (2.5 + 14.5 * infl) * (0.30 + 0.70 * sin(PI * u)),
            &mut self.sac_area,
        );
        self.net.set_tube_targets(self.sac, s_areas, None, None);
        self.net.set_port_target(self.sac_slit, 0.40 + 3.0 * infl);

        let list = [NoiseSpec::new(
            self.glottis,
            self.buccal.branch(1.min(self.buccal.n - 2)),
            self.trachea.branch(self.trachea.n - 2),
            1.6e-6 + 3.4e-6 * mouth,
        )
        .band(2800.0 + 1400.0 * mouth, 220.0)];
        self.net.set_noise_sources(&list);
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        let dp = self.net.p[self.trachea.last_node()] - self.net.p[self.buccal.first_node()];
        let area = self.folds.next(dp);
        self.net.set_port_area(self.glottis, area);
        let y = self.net.step();
        let norm = 1.0 / (1.0 + 3.8 * self.mouth_sm);
        y * norm
    }
    fn flush_tiny(&mut self) {
        self.folds.flush_tiny();
        tiny(&mut self.pulse_wob_sm);
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("glottis", js_min(1.0, self.folds.area / 0.5)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "frog",
        name: "American bullfrog",
        latin: "Lithobates catesbeianus",
        group: CreatureGroup::Amphibian,
        blurb: "A low buzzing larynx inflating a compliant gular vocal sac whose stretched skin radiates a deep croak with the mouth shut.",
        role: "Resonant bass croaks, organic vocal-sac pulses, percussive ribs",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.015, release: 0.042 }),
        params: vec![
            ParamDef::new("pitch", "Pitch", 45.0, 420.0, 96.0).unit("Hz").log().smooth(0.015).pitch(),
            ParamDef::new("sac", "Vocal sac inflation", 0.0, 1.0, 0.8).smooth(0.03),
            ParamDef::new("croak", "Pulse sharpness", 0.0, 1.0, 0.65).smooth(0.02),
            ParamDef::new("mouth", "Mouth opening", 0.0, 1.0, 0.02).smooth(0.03),
            ParamDef::new("pressure", "Breath pressure", 2.0, 26.0, 14.0).unit("cmH₂O").smooth(0.015),
        ],
        calls: vec![
            CallDef::new(
                "jugorum",
                "Jug-o-rum",
                "Classic 3-syllable American bullfrog 'jug-o-ruuum' with booming sac and buzzing buccal resonance",
                Some(98.0),
                vec![
                    // Syllable 1: "JUG"
                    k(0.0, &[("gate", 0.0), ("pitch", 104.0), ("sac", 0.58), ("croak", 0.92), ("mouth", 0.0), ("pressure", 16.0)]),
                    k(0.04, &[("gate", 1.0), ("pitch", 110.0), ("sac", 0.90), ("pressure", 22.0)]).curve(Curve::Exp),
                    k(0.24, &[("gate", 0.88), ("pitch", 98.0), ("sac", 0.92), ("pressure", 19.0)]).curve(Curve::Exp),
                    k(0.30, &[("gate", 0.0), ("sac", 0.65)]),
                    // Syllable 2: "O"
                    k(0.38, &[("gate", 0.96), ("pitch", 106.0), ("sac", 0.92), ("pressure", 21.0)]),
                    k(0.56, &[("gate", 0.86), ("pitch", 94.0), ("sac", 0.90), ("pressure", 18.0)]).curve(Curve::Exp),
                    k(0.62, &[("gate", 0.0), ("sac", 0.68)]),
                    // Syllable 3: long booming "RUUUUUUM"
                    k(0.74, &[("gate", 1.0), ("pitch", 102.0), ("sac", 0.98), ("croak", 0.95), ("pressure", 23.0)]),
                    k(1.38, &[("gate", 0.92), ("pitch", 84.0), ("sac", 0.98), ("pressure", 20.0)]).curve(Curve::Exp),
                    k(1.56, &[("gate", 0.35), ("pitch", 76.0), ("sac", 0.65), ("pressure", 10.0)]).curve(Curve::Exp),
                    k(1.70, &[("gate", 0.0)]),
                ],
            ),
            CallDef::new(
                "croak",
                "Croak",
                "Single deep resonant throat-sac croak",
                Some(102.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 100.0), ("sac", 0.65), ("croak", 0.82), ("mouth", 0.0), ("pressure", 16.0)]),
                    k(0.055, &[("gate", 1.0), ("pitch", 114.0), ("sac", 0.94), ("pressure", 22.0)]).curve(Curve::Exp),
                    k(0.38, &[("gate", 0.90), ("pitch", 88.0), ("sac", 0.96), ("pressure", 17.0)]).curve(Curve::Exp),
                    k(0.52, &[("gate", 0.0), ("pitch", 78.0), ("sac", 0.68), ("pressure", 9.0)]).curve(Curve::Exp),
                ],
            ),
            CallDef::new(
                "scream",
                "Distress call",
                "Open-mouth high alarm scream",
                Some(300.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 265.0), ("sac", 0.12), ("croak", 0.55), ("mouth", 0.82), ("pressure", 13.0)]),
                    k(0.07, &[("gate", 0.95), ("pitch", 365.0), ("mouth", 0.92), ("pressure", 19.0)]).curve(Curve::Exp),
                    k(0.48, &[("gate", 0.85), ("pitch", 250.0), ("mouth", 0.78), ("pressure", 15.0)]).curve(Curve::Exp),
                    k(0.65, &[("gate", 0.0), ("pitch", 205.0), ("pressure", 7.0)]).curve(Curve::Exp),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
