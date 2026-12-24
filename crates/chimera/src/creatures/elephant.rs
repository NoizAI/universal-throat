//! African elephant: infrasonic rumbles from massive self-oscillating bilateral vocal folds
//! coupled to a pharyngeal pouch side-cavity and a two-metre flared trunk; trumpets from a
//! high-pressure brass-lip valve at the trunk entrance with turbulent air blast; squeaks from
//! tightly tensed trunk lips.

use super::asym_glottis::AsymTwoMassGlottis;
use super::build::{CMH2O, TubeArea, TubeOpts, fill_areas, tube};
use super::mammal::{MammalAirway, MammalSpec, mammal_airway};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, NoiseSpec, PortSpec, Tube, tiny};
use crate::math::{PI, Rng, clamp, exp, js_max, js_min, sin, smoothstep, sqrt};
use crate::physics::{WALL_NASAL, WallParams};

const MODE: usize = 0;
const PITCH: usize = 1;
const LIP_PITCH: usize = 2;
const PRESSURE: usize = 3;
const TRUNK: usize = 4;
const CHAOS: usize = 5;

/// Massive pachyderm pharyngeal/oral wall loading for warm deep body & trunk resonance.
const WALL_ELEPHANT: WallParams = WallParams {
    mass: 3.6,
    resistance: 2300.0,
    stiffness: 2.0e5,
};

pub struct Elephant {
    a: MammalAirway,
    folds: AsymTwoMassGlottis,
    /// Self-oscillating high-pressure brass-horn trunk lip-valve for explosive African elephant trumpets
    trunk_valve: AsymTwoMassGlottis,
    tubes: Vec<(&'static str, Tube)>,
    nasal: Tube,
    trunk: Tube,
    valve: usize,
    velum: usize,
    trunk_rad: usize,
    mode: f64,
    rumble_lp: f64,
    rumble_lp_coef: f64,
    rng: Rng,
    breath_sm: f64,
    lip_fl_sm: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut trunk: Option<Tube> = None;
    let mut valve = 0usize;
    let mut trunk_rad = 0usize;
    let mut a = mammal_airway(
        fs,
        MammalSpec {
            trachea: (46.0, 14.5),
            pharynx: (32.0, 14.5),
            oral: (28.0, 10.5),
            nasal: Some((14.0, 6.2)),
            wall: Some(WALL_ELEPHANT),
            wall_radiation: Some(0.85),
            coarse: Some(1.4),
            nasal_radiates: Some(false),
        },
        |net, parts| {
            // Elephant-specific pharyngeal pouch side-cavity: deepens infrasonic rumble resonance
            let pouch = net.add_cavity("pouch", 140.0, Some(WALL_ELEPHANT));
            net.add_port(parts.pharynx.node(parts.pharynx.n / 2), pouch, PortSpec::new(6.5, 2.2).kinetic(0.25, 0.7));
            // Two-metre tapering trunk with flared bell at the tip for brassy trumpet radiation
            let t = tube(
                net,
                "trunk",
                fs,
                185.0,
                TubeArea::Profile(&|u| {
                    let taper = 4.6 - 2.9 * u;
                    let flare = if u > 0.86 { 3.2 * ((u - 0.86) / 0.14) * ((u - 0.86) / 0.14) } else { 0.0 };
                    taper + flare
                }),
                TubeOpts { wall: Some(WALL_NASAL), coarse: Some(2.6), max: Some(110.0), perimeter_factor: Some(1.35), ..Default::default() },
            );
            valve = net.add_port(parts.nasal.expect("elephant has a trunk base").last_node(), t.first_node(), PortSpec::new(0.0, 0.6).kinetic(0.3, 1.0));
            trunk_rad = net.add_radiation(t.last_node());
            trunk = Some(t);
        },
    );
    let trunk = trunk.expect("trunk built");
    let nasal = a.nasal.expect("elephant has a trunk base");
    let velum = a.velum.expect("elephant has a velum");
    a.net.set_flanagan_rad_out(true);
    a.net.set_lip_radiation(a.oral_rad, 1.35);
    a.net.set_lip_radiation_baffle(2.0);
    a.net.set_nose_radiation(trunk_rad, 1.30, 0.0);

    // Massive fleshy elephant vocal folds: smooth, heavy closure for velvety infrasonic rumble (zero diesel clicks!)
    let mut folds = AsymTwoMassGlottis::new(fs, 0xE1EF_2026);
    folds.params.p_ref_cmh2o = 14.0;
    folds.params.conv_ratio = 0.72;
    folds.params.a0_rest = 0.38;
    folds.params.zipper_frac = 0.15;
    folds.params.return_frac = 0.18;
    folds.params.fillet = 0.070;
    folds.params.dp_pitch_couple = 0.14;

    // High-pressure self-oscillating brass-horn trunk valve (p_ref = 46 cmH2O keeps dp_norm ~0.75-0.95 at peak blast!)
    let mut trunk_valve = AsymTwoMassGlottis::new(fs, 0xE1EF_7890);
    trunk_valve.params.p_ref_cmh2o = 46.0;
    trunk_valve.params.conv_ratio = 0.58;
    trunk_valve.params.a0_rest = 0.24;
    trunk_valve.params.zipper_frac = 0.030;
    trunk_valve.params.return_frac = 0.030;
    trunk_valve.params.fillet = 0.012;
    trunk_valve.params.dp_pitch_couple = 0.16;

    let tubes = vec![("trachea", a.trachea), ("pharynx", a.pharynx), ("oral", a.oral), ("trunk", trunk)];
    Box::new(Elephant {
        a,
        folds,
        trunk_valve,
        tubes,
        nasal,
        trunk,
        valve,
        velum,
        trunk_rad,
        mode: 0.0,
        rumble_lp: 0.0,
        rumble_lp_coef: 1.0 - exp((-2.0 * PI * 210.0) / fs),
        rng: Rng::new(0xE1EF_9001),
        breath_sm: 0.0,
        lip_fl_sm: 0.0,
    })
}

impl CreatureSim for Elephant {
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
        4.6e-7
    }
    fn dc_block_hz(&self) -> f64 {
        4.0
    }
    fn control(&mut self, p: &[f64], gate: f64, dt: f64) {
        let mode = clamp(p[MODE], 0.0, 1.0);
        let chaos = clamp(p[CHAOS], 0.0, 1.0);
        let to_trunk = clamp(p[TRUNK], 0.0, 1.0);
        self.mode = mode;

        // Organic breath swell wobble (~4.5 Hz) & brassy lip-valve flutter (~24 Hz)
        let a_br = 1.0 - exp(-dt * 28.0);
        let g_br = sqrt(js_max(1.0 / js_max(a_br, 1e-4), 1.0));
        self.breath_sm += a_br * (self.rng.bipolar() * g_br - self.breath_sm);

        let a_fl = 1.0 - exp(-dt * 150.0);
        let g_fl = sqrt(js_max(1.0 / js_max(a_fl, 1e-4), 1.0));
        self.lip_fl_sm += a_fl * (self.rng.bipolar() * g_fl - self.lip_fl_sm);

        let p_wob = 1.0 + (0.08 + 0.06 * chaos) * clamp(self.breath_sm, -1.8, 1.8);
        let a = &mut self.a;
        a.net.set_fixed_pressure(a.lungs, p[PRESSURE] * CMH2O * gate * clamp(p_wob, 0.68, 1.36));

        // Rumble: massive soft fleshy folds with smooth sinusoidal-rounded closure (deep velvety chest bass, zero diesel clatter!);
        // Trumpet: larynx wide open, self-oscillating brass-horn trunk valve blares down the 185 cm flared trunk!
        let rumble_w = 1.0 - smoothstep(0.20, 0.70, mode);
        let f = &mut self.folds.params;
        f.f0 = p[PITCH] * (1.0 + 0.020 * clamp(self.breath_sm, -1.8, 1.8));
        f.area_scale = 2.6 * rumble_w;
        f.abduction = 0.04 + 5.4 * mode;
        f.chink = 0.06 * rumble_w;
        f.asymmetry = clamp(0.05 + 0.14 * chaos, 0.0, 0.25);
        f.ventricular = 0.0;
        f.damp = 1.25;
        f.a0_rest = 0.48;
        f.conv_ratio = 0.76;
        f.zipper_frac = 0.20;
        f.return_frac = 0.22;
        f.fillet = 0.10;
        f.flutter = 0.05 + 0.04 * chaos;
        f.drift_depth = 0.022;
        f.turb_jitter = 0.02;

        // Sweet-spot high-pressure brass-horn African elephant trunk valve (never blows open / pins!)
        let tv = &mut self.trunk_valve.params;
        let lip_jitter = 1.0 + (0.016 + 0.030 * chaos) * clamp(self.lip_fl_sm, -1.8, 1.8) + 0.018 * clamp(self.breath_sm, -1.8, 1.8);
        tv.f0 = clamp(p[LIP_PITCH] * lip_jitter, 120.0, 1200.0);
        tv.area_scale = 0.95 * mode;
        tv.abduction = 4.8 * (1.0 - mode);
        tv.chink = 0.03 * mode;
        tv.asymmetry = clamp(0.14 + 0.34 * chaos, 0.0, 0.52);
        tv.ventricular = 0.12 * chaos * mode;
        tv.damp = 0.68 - 0.10 * chaos;
        tv.a0_rest = 0.24;
        tv.conv_ratio = 0.58;
        tv.zipper_frac = 0.030;
        tv.return_frac = 0.030;
        tv.fillet = 0.012;
        tv.flutter = 0.080 + 0.055 * chaos;
        tv.drift_depth = 0.018;
        tv.turb_jitter = 0.040 + 0.045 * chaos;

        a.net.set_port_target(self.velum, 0.25 + 6.4 * to_trunk);
        let ph_areas = fill_areas(a.pharynx, |u| 14.0 + 2.2 * sin(PI * u), &mut a.phar_area);
        a.net.set_tube_targets(a.pharynx, ph_areas, None, None);
        let or_areas = fill_areas(
            a.oral,
            |u| {
                if u > 0.85 {
                    if to_trunk > 0.96 { 0.005 } else { 0.06 + 10.5 * (1.0 - to_trunk) }
                } else {
                    10.2
                }
            },
            &mut a.oral_area,
        );
        a.net.set_tube_targets(a.oral, or_areas, None, None);

        // Keep trunk radiation filter unconditionally wide-open (zero mode 1->0 filter-switch pop!);
        // smooth rumble LP is applied continuously in sample() via rumble_lp.
        a.net.set_nose_radiation(self.trunk_rad, 1.35, 0.0);

        // Turbulence: cavernous rumble breath + fierce roaring brass-horn air blast through the trunk on trumpet!
        let glot_n = 7.5e-7 * rumble_w * (0.5 + 0.6 * chaos);
        let mut list = [NoiseSpec::new(
            a.glottis,
            a.pharynx.branch(1.min(a.pharynx.n - 2)),
            a.trachea.branch(a.trachea.n - 2),
            glot_n,
        )
        .band(480.0, 60.0); 2];
        let mut len = 1;
        if mode > 0.05 {
            list[1] = NoiseSpec::new(
                self.valve,
                self.trunk.branch(1.min(self.trunk.n - 2)),
                self.nasal.branch(self.nasal.n - 2),
                8.0e-6 * mode * (0.75 + 0.85 * chaos),
            )
            .band(6400.0, 420.0);
            len = 2;
        }
        a.net.set_noise_sources(&list[..len]);
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        let dp_g = self.a.net.p[self.a.trachea.last_node()] - self.a.net.p[self.a.pharynx.first_node()];
        let g_area = self.folds.next(dp_g);
        self.a.net.set_port_area(self.a.glottis, g_area);

        let mode = self.mode;
        let p = &self.a.net.p;
        let dp = p[self.nasal.last_node()] - p[self.trunk.first_node()];
        // Always step trunk_valve continuously so mode 1->0 transitions smoothly with zero step-pop!
        let open = self.trunk_valve.next(dp);
        self.a.net.set_port_area(self.valve, open);
        let y = self.a.net.step();
        // Smooth chest/skin radiation LP (~210 Hz) on infrasonic rumble eliminates wall-radiated engine clicks;
        // full flared brass horn shines cleanly on trumpet without clipping!
        self.rumble_lp += self.rumble_lp_coef * (y - self.rumble_lp);
        let rumble_w = 1.0 - mode;
        let y_r = self.rumble_lp * 2.4;
        let y_t = y * 0.24;
        y_r * rumble_w + y_t * mode
    }
    fn flush_tiny(&mut self) {
        self.folds.flush_tiny();
        self.trunk_valve.flush_tiny();
        tiny(&mut self.rumble_lp);
        tiny(&mut self.breath_sm);
        tiny(&mut self.lip_fl_sm);
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("glottis", js_min(1.0, self.folds.area / 1.8)));
        out.push(("lips", js_min(1.0, (self.trunk_valve.area * self.mode) / 2.2)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "elephant",
        name: "African elephant",
        latin: "Loxodonta africana",
        group: CreatureGroup::Mammal,
        blurb: "Infrasonic rumbles from huge bilateral folds + pharyngeal pouch through a two-metre trunk; trumpets from a brassy trunk valve.",
        role: "Sub-bass rumbles, distorted brass leads",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.022, release: 0.070 }),
        params: vec![
            ParamDef::new("mode", "Rumble ↔ trumpet", 0.0, 1.0, 0.0).smooth(0.03),
            ParamDef::new("pitch", "Rumble pitch", 8.0, 45.0, 18.0).unit("Hz").log().smooth(0.05).pitch(),
            ParamDef::new("lipPitch", "Trumpet valve pitch", 150.0, 900.0, 470.0).unit("Hz").log().smooth(0.02),
            ParamDef::new("pressure", "Breath pressure", 3.0, 45.0, 16.0).unit("cmH₂O").smooth(0.02),
            ParamDef::new("trunk", "Mouth ↔ trunk", 0.0, 1.0, 1.0).smooth(0.04),
            ParamDef::new("chaos", "Chaos", 0.0, 1.0, 0.25).smooth(0.05),
        ],
        calls: vec![
            CallDef::new(
                "rumble",
                "Rumble",
                "Deep chest-and-trunk infrasonic rumble with pharyngeal pouch warmth",
                Some(18.0),
                vec![
                    k(0.0, &[("mode", 0.0), ("gate", 0.0), ("pitch", 18.0), ("trunk", 0.92), ("chaos", 0.28), ("pressure", 12.0)]),
                    k(0.35, &[("gate", 0.92), ("pitch", 22.0), ("pressure", 22.0)]).curve(Curve::Exp),
                    k(1.55, &[("gate", 1.0), ("pitch", 19.0), ("chaos", 0.36), ("pressure", 24.0)]).curve(Curve::Exp),
                    k(2.60, &[("gate", 0.80), ("pitch", 14.5), ("chaos", 0.22), ("pressure", 16.0)]).curve(Curve::Exp),
                    k(3.05, &[("gate", 0.0), ("pitch", 12.5), ("pressure", 8.0)]).curve(Curve::Exp),
                ],
            ),
            CallDef::new(
                "trumpet",
                "Trumpet",
                "Explosive brassy trunk blast rising to a chaotic screech and falling breath tail",
                Some(470.0),
                vec![
                    // Keep mode=1.0 constant until gate has fully decayed (no glottal rumble pop!)
                    k(0.0, &[("mode", 1.0), ("gate", 0.0), ("lipPitch", 295.0), ("trunk", 1.0), ("pressure", 18.0), ("chaos", 0.14)]),
                    k(0.04, &[("mode", 1.0), ("gate", 0.0), ("lipPitch", 320.0), ("pressure", 28.0)]),
                    k(0.09, &[("mode", 1.0), ("gate", 1.0), ("lipPitch", 440.0), ("pressure", 33.0), ("chaos", 0.24)]).curve(Curve::Exp),
                    k(0.45, &[("mode", 1.0), ("gate", 1.0), ("lipPitch", 585.0), ("pressure", 36.0), ("chaos", 0.52)]).curve(Curve::Exp),
                    k(0.92, &[("mode", 1.0), ("gate", 0.88), ("lipPitch", 460.0), ("pressure", 30.0), ("chaos", 0.58)]).curve(Curve::Exp),
                    k(1.22, &[("mode", 1.0), ("gate", 0.34), ("lipPitch", 355.0), ("pressure", 16.0), ("chaos", 0.35)]).curve(Curve::Exp),
                    k(1.36, &[("mode", 1.0), ("gate", 0.0), ("pressure", 10.0)]),
                    k(1.56, &[("mode", 1.0), ("gate", 0.0)]),
                ],
            ),
            CallDef::new(
                "squeak",
                "Squeak",
                "Tensed, high excited trunk-valve squeak",
                Some(820.0),
                vec![
                    k(0.0, &[("mode", 1.0), ("gate", 0.0), ("lipPitch", 720.0), ("trunk", 1.0), ("pressure", 16.0), ("chaos", 0.20)]),
                    k(0.06, &[("mode", 1.0), ("gate", 0.0), ("lipPitch", 740.0), ("pressure", 26.0)]),
                    k(0.11, &[("mode", 1.0), ("gate", 1.0), ("lipPitch", 870.0), ("pressure", 30.0), ("chaos", 0.35)]).curve(Curve::Exp),
                    k(0.42, &[("mode", 1.0), ("gate", 0.85), ("lipPitch", 810.0), ("pressure", 24.0), ("chaos", 0.25)]).curve(Curve::Exp),
                    k(0.55, &[("mode", 1.0), ("gate", 0.0), ("pressure", 10.0)]),
                    k(0.75, &[("mode", 1.0), ("gate", 0.0)]),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
