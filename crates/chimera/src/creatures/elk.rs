//! Rocky Mountain elk (wapiti): bull bugles pair two simultaneous sound sources in a large
//! stretchable airway — a low laryngeal roar (60–160 Hz) and a high supraglottal aerodynamic
//! whistle (1.2–3.4 kHz, van der Pol oscillator) coupled to local tract pressure so the whistle
//! locks onto and hops across formants as the larynx descends.

use super::build::{CMH2O, fill_areas};
use super::mammal::{MammalAirway, MammalSpec, mammal_airway, mammal_noise, step_glottis};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, PortSpec, Tube};
use crate::math::{PI, js_min, sin};
use crate::sources::valves::Whistle;

const WHISTLE_PITCH: usize = 0;
const ROAR_PITCH: usize = 1;
const WHISTLE_MIX: usize = 2;
const STRETCH: usize = 3;
const MOUTH: usize = 4;
const PRESSURE: usize = 5;

const PHARYNX_BASE_LEN: f64 = 24.0;

pub struct Elk {
    a: MammalAirway,
    tubes: Vec<(&'static str, Tube)>,
    velum: usize,
    whistle_node: usize,
    whistle: Whistle,
    whistle_drive: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut whistle_node = 0usize;
    let mut a = mammal_airway(
        fs,
        MammalSpec {
            trachea: (38.0, 8.5),
            // Initialised at shortest length so CFL holds across all larynx-stretch positions
            pharynx: (PHARYNX_BASE_LEN, 8.0),
            oral: (24.0, 7.0),
            nasal: Some((22.0, 2.8)),
            wall: None,
            wall_radiation: Some(0.35),
            coarse: Some(1.3),
            nasal_radiates: None,
        },
        |net, parts| {
            // Supraglottal whistle pressure source coupled near the pharynx–oral junction
            whistle_node = net.add_pressure_node("whistle");
            net.add_port(whistle_node, parts.pharynx.last_node(), PortSpec::new(0.75, 0.7).kinetic(0.2, 0.5));
        },
    );
    a.glottis_src.threshold = 1.4 * CMH2O;
    let nasal = a.nasal.expect("elk has a nasal tube");
    let velum = a.velum.expect("elk has a velum");
    let tubes = vec![("trachea", a.trachea), ("pharynx", a.pharynx), ("oral", a.oral), ("nasal", nasal)];
    let mut whistle = Whistle::new(fs);
    whistle.coupling = 0.55;
    Box::new(Elk { a, tubes, velum, whistle_node, whistle, whistle_drive: 0.0 })
}

impl CreatureSim for Elk {
    fn net(&self) -> Option<&AirwayNetwork> {
        Some(&self.a.net)
    }
    fn net_mut(&mut self) -> Option<&mut AirwayNetwork> {
        Some(&mut self.a.net)
    }
    fn tubes(&self) -> &[(&'static str, Tube)] {
        &self.tubes
    }
    fn gain(&self) -> f64 {
        8.5e-8
    }
    fn control(&mut self, p: &[f64], gate: f64, _dt: f64) {
        let a = &mut self.a;
        let mix = p[WHISTLE_MIX];
        a.net.set_fixed_pressure(a.lungs, p[PRESSURE] * CMH2O * gate);

        let g = &mut a.glottis_src.params;
        g.f0 = p[ROAR_PITCH];
        g.amplitude = 0.85 * (1.0 - 0.55 * mix);
        g.abduction = 0.03 + 0.12 * mix;
        g.open_quotient = 0.52;
        g.closure_sharpness = 0.78;
        g.effort = 0.95;
        g.chaos = 0.25 * (1.0 - 0.5 * mix);
        g.jitter = 0.008;
        g.shimmer = 0.04;
        g.drift = 4.0;

        self.whistle.f = p[WHISTLE_PITCH];
        self.whistle_drive = gate * mix * js_min(1.0, p[PRESSURE] / 16.0);

        // Descend the larynx: stretch pharynx strictly longer than PHARYNX_BASE_LEN (CFL-safe)
        let ph_len = PHARYNX_BASE_LEN + 16.0 * p[STRETCH];
        let ph_areas = fill_areas(a.pharynx, |u| 7.5 + 1.8 * sin(PI * u), &mut a.phar_area);
        a.net.set_tube_targets(a.pharynx, ph_areas, Some(ph_len), None);

        let mouth = p[MOUTH];
        let or_areas = fill_areas(a.oral, |u| if u > 0.82 { 0.4 + 9.5 * mouth } else { 6.8 }, &mut a.oral_area);
        a.net.set_tube_targets(a.oral, or_areas, None, None);
        a.net.set_port_target(self.velum, 0.2 + 1.4 * (1.0 - mouth));
        mammal_noise(a, 4e-6, Some(2e-6));
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        step_glottis(&mut self.a);
        let p_local = self.a.net.p[self.a.pharynx.last_node()];
        let pw = self.whistle.next(self.whistle_drive, p_local, 4200.0);
        self.a.net.set_fixed_pressure(self.whistle_node, pw);
        self.a.net.step()
    }
    fn flush_tiny(&mut self) {
        self.a.glottis_src.flush_tiny();
        self.whistle.flush_tiny();
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("glottis", js_min(1.0, self.a.glottis_src.area / 0.9)));
        out.push(("whistle", js_min(1.0, self.whistle.out.abs() / 3500.0)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "elk",
        name: "Rocky Mountain elk",
        latin: "Cervus canadensis",
        group: CreatureGroup::Mammal,
        blurb: "Dual-source bugle: a low laryngeal roar layered with a piercing supraglottal whistle coupled to a descending pharynx.",
        role: "Biphonic brass-whistle leads, dramatic risers, roaring grunts",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.015, release: 0.045 }),
        params: vec![
            ParamDef::new("whistlePitch", "Whistle pitch", 900.0, 3600.0, 2200.0).unit("Hz").log().smooth(0.02).pitch(),
            ParamDef::new("roarPitch", "Roar pitch", 55.0, 220.0, 110.0).unit("Hz").log().smooth(0.025),
            ParamDef::new("whistleMix", "Whistle blend", 0.0, 1.0, 0.8).smooth(0.02),
            ParamDef::new("stretch", "Larynx descent", 0.0, 1.0, 0.5).smooth(0.04),
            ParamDef::new("mouth", "Mouth opening", 0.0, 1.0, 0.65).smooth(0.03),
            ParamDef::new("pressure", "Breath pressure", 3.0, 34.0, 18.0).unit("cmH₂O").smooth(0.02),
        ],
        calls: vec![
            CallDef::new(
                "bugle",
                "Bugle",
                "Classic sweeping rut bugle: rises into a piercing whistle then drops into a roar",
                Some(2400.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("whistlePitch", 1250.0), ("roarPitch", 120.0), ("whistleMix", 0.55), ("stretch", 0.15), ("mouth", 0.5), ("pressure", 16.0)]),
                    k(0.25, &[("gate", 1.0), ("whistlePitch", 2550.0), ("whistleMix", 0.92), ("stretch", 0.45), ("mouth", 0.85), ("pressure", 26.0)]).curve(Curve::Exp),
                    k(1.35, &[("whistlePitch", 2250.0), ("stretch", 0.9), ("roarPitch", 95.0)]).curve(Curve::Exp),
                    k(1.85, &[("whistlePitch", 1350.0), ("whistleMix", 0.15), ("roarPitch", 78.0), ("mouth", 0.45)]).curve(Curve::Exp),
                    k(2.25, &[("gate", 0.0), ("whistleMix", 0.8), ("stretch", 0.5)]),
                ],
            ),
            CallDef::new(
                "chuckle",
                "Chuckles",
                "Rhythmic post-bugle glottal grunts",
                Some(95.0),
                vec![
                    k(0.0, &[("gate", 1.0), ("whistleMix", 0.0), ("roarPitch", 92.0), ("stretch", 0.8), ("mouth", 0.4), ("pressure", 22.0)]),
                    k(0.14, &[("gate", 0.0)]),
                    k(0.26, &[("gate", 1.0), ("roarPitch", 86.0)]),
                    k(0.40, &[("gate", 0.0)]),
                    k(0.52, &[("gate", 1.0), ("roarPitch", 80.0)]),
                    k(0.68, &[("gate", 0.0), ("whistleMix", 0.8)]),
                ],
            ),
            CallDef::new(
                "mew",
                "Cow mew",
                "Soft high contact call",
                Some(1650.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("whistlePitch", 1400.0), ("roarPitch", 170.0), ("whistleMix", 0.7), ("stretch", 0.1), ("mouth", 0.35), ("pressure", 12.0)]),
                    k(0.12, &[("gate", 1.0), ("whistlePitch", 1850.0)]).curve(Curve::Exp),
                    k(0.5, &[("whistlePitch", 1450.0)]).curve(Curve::Exp),
                    k(0.65, &[("gate", 0.0)]),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
