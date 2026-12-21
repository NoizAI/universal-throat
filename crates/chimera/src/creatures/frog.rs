//! American bullfrog: deep pulsed laryngeal vocal folds feeding a buccal cavity branched into a
//! large inflatable gular vocal sac whose thin compliant skin radiates the resonant "jug-o-rum"
//! croak even with the mouth completely closed.

use super::build::{CMH2O, TubeArea, TubeOpts, fill_areas, lungs, tube};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, NoiseSpec, PortSpec, Tube};
use crate::math::{PI, js_min, sin, sqrt};
use crate::physics::{WALL_SOFT, WALL_TRACHEA};
use crate::sources::glottis::ParametricGlottis;

const PITCH: usize = 0;
const SAC: usize = 1;
const CROAK: usize = 2;
const MOUTH: usize = 3;
const PRESSURE: usize = 4;

pub struct Frog {
    net: AirwayNetwork,
    tubes: Vec<(&'static str, Tube)>,
    trachea: Tube,
    buccal: Tube,
    sac: Tube,
    lungs: usize,
    glottis: usize,
    sac_slit: usize,
    glottis_src: ParametricGlottis,
    buccal_area: Vec<f64>,
    sac_area: Vec<f64>,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut net = AirwayNetwork::new(fs);
    let trachea = tube(&mut net, "trachea", fs, 4.5, TubeArea::Uniform(1.4), TubeOpts { wall: Some(WALL_TRACHEA), ..Default::default() });
    let buccal = tube(&mut net, "buccal", fs, 5.2, TubeArea::Uniform(3.2), TubeOpts { wall: Some(WALL_SOFT), wall_radiation: Some(0.55), perimeter_factor: Some(1.4), ..Default::default() });
    let sac = tube(&mut net, "sac", fs, 6.5, TubeArea::Uniform(8.5), TubeOpts { wall: Some(WALL_SOFT), wall_radiation: Some(1.0), perimeter_factor: Some(1.9), ..Default::default() });

    let lung_node = lungs(&mut net, trachea.first_node(), 1.4);
    let glottis = net.add_port(trachea.last_node(), buccal.first_node(), PortSpec::new(0.0, 0.35).kinetic(0.37, 1.0).slit(sqrt(1.4) * 0.9));
    // Floor-of-mouth vocal slit coupling the buccal cavity into the inflatable gular vocal sac
    let sac_slit = net.add_port(buccal.node(buccal.n / 2), sac.first_node(), PortSpec::new(1.4, 0.5).kinetic(0.25, 0.7));
    net.add_radiation(buccal.last_node());
    net.finalize();

    let mut glottis_src = ParametricGlottis::new(fs);
    glottis_src.threshold = 1.0 * CMH2O;
    let tubes = vec![("trachea", trachea), ("buccal", buccal), ("sac", sac)];
    Box::new(Frog {
        net,
        tubes,
        trachea,
        buccal,
        sac,
        lungs: lung_node,
        glottis,
        sac_slit,
        glottis_src,
        buccal_area: vec![0.0; buccal.n],
        sac_area: vec![0.0; sac.n],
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
        1.2e-7
    }
    fn control(&mut self, p: &[f64], gate: f64, _dt: f64) {
        self.net.set_fixed_pressure(self.lungs, p[PRESSURE] * CMH2O * gate);

        let croak = p[CROAK];
        let g = &mut self.glottis_src.params;
        g.f0 = p[PITCH];
        g.amplitude = 0.42;
        g.abduction = 0.015;
        g.open_quotient = 0.44 - 0.14 * croak;
        g.closure_sharpness = 0.72 + 0.25 * croak;
        g.effort = 0.9;
        g.chink = 0.008;
        g.chaos = 0.35 * croak;
        g.jitter = 0.006 + 0.02 * croak;
        g.shimmer = 0.02 + 0.09 * croak;
        g.drift = 2.5;

        let mouth = p[MOUTH];
        let b_areas = fill_areas(self.buccal, |u| if u > 0.82 { 0.04 + 4.8 * mouth } else { 2.8 + 1.4 * sin(PI * u) }, &mut self.buccal_area);
        self.net.set_tube_targets(self.buccal, b_areas, None, None);

        // Vocal sac inflates into a balloon-shaped acoustic radiator tuned by inflation volume
        let infl = p[SAC];
        let s_areas = fill_areas(self.sac, |u| (2.0 + 11.5 * infl) * (0.35 + 0.65 * sin(PI * u)), &mut self.sac_area);
        self.net.set_tube_targets(self.sac, s_areas, None, None);
        self.net.set_port_target(self.sac_slit, 0.3 + 2.2 * infl);

        let list = [NoiseSpec::new(self.glottis, self.buccal.branch(1.min(self.buccal.n - 2)), self.trachea.branch(self.trachea.n - 2), 2.5e-6).band(3000.0, 200.0)];
        self.net.set_noise_sources(&list);
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        let dp = self.net.p[self.trachea.last_node()] - self.net.p[self.buccal.first_node()];
        let area = self.glottis_src.next(dp);
        self.net.set_port_area(self.glottis, area);
        self.net.step()
    }
    fn flush_tiny(&mut self) {
        self.glottis_src.flush_tiny();
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("glottis", js_min(1.0, self.glottis_src.area / 0.5)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "frog",
        name: "American bullfrog",
        latin: "Lithobates catesbeianus",
        group: CreatureGroup::Amphibian,
        blurb: "A low buzzing larynx inflating a resonant gular vocal sac whose thin skin radiates a deep croak with the mouth shut.",
        role: "Resonant bass croaks, organic vocal-sac pulses, percussive ribs",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.012, release: 0.03 }),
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
                "Classic deep two-pulse bullfrog resonance call",
                Some(96.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 92.0), ("sac", 0.85), ("croak", 0.65), ("mouth", 0.02), ("pressure", 15.0)]),
                    k(0.08, &[("gate", 1.0), ("pitch", 104.0)]).curve(Curve::Exp),
                    k(0.55, &[("gate", 1.0), ("pitch", 86.0), ("sac", 0.95)]).curve(Curve::Exp),
                    k(0.68, &[("gate", 0.0)]),
                    k(0.92, &[("gate", 1.0), ("pitch", 98.0), ("sac", 0.9)]),
                    k(1.55, &[("gate", 1.0), ("pitch", 80.0), ("sac", 0.7)]).curve(Curve::Exp),
                    k(1.7, &[("gate", 0.0)]),
                ],
            ),
            CallDef::new(
                "croak",
                "Croak",
                "Single resonant throat-sac croak",
                Some(105.0),
                vec![
                    k(0.0, &[("gate", 1.0), ("pitch", 112.0), ("sac", 0.75), ("croak", 0.8), ("mouth", 0.02)]),
                    k(0.32, &[("pitch", 88.0), ("sac", 0.95)]).curve(Curve::Exp),
                    k(0.42, &[("gate", 0.0)]),
                ],
            ),
            CallDef::new(
                "scream",
                "Distress call",
                "Open-mouth high nasal alarm scream",
                Some(310.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 280.0), ("sac", 0.15), ("croak", 0.4), ("mouth", 0.92), ("pressure", 20.0)]),
                    k(0.07, &[("gate", 1.0), ("pitch", 360.0)]).curve(Curve::Exp),
                    k(0.52, &[("pitch", 240.0)]).curve(Curve::Exp),
                    k(0.65, &[("gate", 0.0), ("mouth", 0.02), ("sac", 0.8)]),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
