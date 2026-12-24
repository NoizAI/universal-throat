//! Rocky Mountain elk (wapiti): bull bugles pair two aerodynamically coupled sources in a large
//! stretchable airway — a low asymmetric bilateral laryngeal roar (65–160 Hz) and a piercing
//! supraglottal aerodynamic whistle (1.2–3.0 kHz) whose drive and frequency-pulling couple directly
//! to pharyngeal airflow and acoustic pressure as the larynx descends.

use super::asym_glottis::AsymTwoMassGlottis;
use super::build::{CMH2O, fill_areas};
use super::mammal::{MammalAirway, MammalSpec, mammal_airway};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, NoiseSpec, PortSpec, Tube, tiny};
use crate::math::{PI, Rng, clamp, exp, js_max, js_min, sin, smoothstep, sqrt};
use crate::physics::WallParams;
use crate::sources::valves::Whistle;

const WHISTLE_PITCH: usize = 0;
const ROAR_PITCH: usize = 1;
const WHISTLE_MIX: usize = 2;
const STRETCH: usize = 3;
const MOUTH: usize = 4;
const PRESSURE: usize = 5;

const PHARYNX_BASE_LEN: f64 = 24.0;

const WALL_CERVID: WallParams = WallParams {
    mass: 2.35,
    resistance: 1750.0,
    stiffness: 2.5e5,
};

pub struct Elk {
    a: MammalAirway,
    folds: AsymTwoMassGlottis,
    tubes: Vec<(&'static str, Tube)>,
    velum: usize,
    nasal_rad: usize,
    whistle_node: usize,
    whistle: Whistle,
    whistle_mix: f64,
    whistle_base_f: f64,
    flow_sm: f64,
    rng: Rng,
    breath_sm: f64,
    whistle_fl_sm: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut whistle_node = 0usize;
    let mut a = mammal_airway(
        fs,
        MammalSpec {
            trachea: (38.0, 8.5),
            pharynx: (PHARYNX_BASE_LEN, 8.0),
            oral: (24.0, 7.0),
            nasal: Some((22.0, 2.8)),
            wall: Some(WALL_CERVID),
            wall_radiation: Some(0.45),
            coarse: Some(1.3),
            nasal_radiates: None,
        },
        |net, parts| {
            // Supraglottal whistle pressure source coupled at the pharynx–oral junction
            whistle_node = net.add_pressure_node("whistle");
            net.add_port(whistle_node, parts.pharynx.last_node(), PortSpec::new(0.75, 0.7).kinetic(0.2, 0.5));
        },
    );
    let nasal = a.nasal.expect("elk has a nasal tube");
    let velum = a.velum.expect("elk has a velum");
    let nasal_rad = a.nasal_rad.expect("elk has nasal radiation");
    a.net.set_flanagan_rad_out(true);
    a.net.set_lip_radiation(a.oral_rad, 1.20);
    a.net.set_lip_radiation_baffle(1.50);
    a.net.set_nose_radiation(nasal_rad, 1.0, 2100.0);

    let mut folds = AsymTwoMassGlottis::new(fs, 0xE1C0_2026);
    folds.params.p_ref_cmh2o = 13.0;
    folds.params.conv_ratio = 0.65;
    folds.params.a0_rest = 0.33;
    folds.params.zipper_frac = 0.08;
    folds.params.return_frac = 0.065;
    folds.params.fillet = 0.025;
    folds.params.dp_pitch_couple = 0.14;

    let tubes = vec![("trachea", a.trachea), ("pharynx", a.pharynx), ("oral", a.oral), ("nasal", nasal)];
    let mut whistle = Whistle::new(fs);
    whistle.coupling = 0.68;
    Box::new(Elk {
        a,
        folds,
        tubes,
        velum,
        nasal_rad,
        whistle_node,
        whistle,
        whistle_mix: 0.0,
        whistle_base_f: 2200.0,
        flow_sm: 0.0,
        rng: Rng::new(0xE1C0_7711),
        breath_sm: 0.0,
        whistle_fl_sm: 0.0,
    })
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
        2.5e-7
    }
    fn dc_block_hz(&self) -> f64 {
        9.0
    }
    fn control(&mut self, p: &[f64], gate: f64, dt: f64) {
        let a = &mut self.a;
        let mix = clamp(p[WHISTLE_MIX], 0.0, 1.0);
        let mouth = clamp(p[MOUTH], 0.0, 1.0);
        let stretch = clamp(p[STRETCH], 0.0, 1.0);

        // Organic lung-pressure swell (~5 Hz) and supraglottal jet flutter (~28 Hz)
        let a_br = 1.0 - exp(-dt * 32.0);
        let g_br = sqrt(js_max(1.0 / js_max(a_br, 1e-4), 1.0));
        self.breath_sm += a_br * (self.rng.bipolar() * g_br - self.breath_sm);

        let a_fl = 1.0 - exp(-dt * 175.0);
        let g_fl = sqrt(js_max(1.0 / js_max(a_fl, 1e-4), 1.0));
        self.whistle_fl_sm += a_fl * (self.rng.bipolar() * g_fl - self.whistle_fl_sm);

        let p_wob = 1.0 + 0.085 * clamp(self.breath_sm, -1.8, 1.8);
        a.net.set_fixed_pressure(a.lungs, p[PRESSURE] * CMH2O * gate * clamp(p_wob, 0.65, 1.35));

        let f = &mut self.folds.params;
        f.f0 = p[ROAR_PITCH] * (1.0 + 0.020 * clamp(self.breath_sm, -1.8, 1.8));
        // Larynx keeps active roaring presence beneath the bugle, relaxing slightly at pure high whistle
        f.area_scale = 0.92 * (1.0 - 0.42 * mix);
        f.abduction = 0.025 + 0.22 * mix;
        f.chink = 0.022;
        f.asymmetry = clamp(0.55 - 0.22 * mix + 0.12 * stretch, 0.12, 0.88);
        f.ventricular = 0.55 * (1.0 - 0.55 * mix);
        f.damp = 0.85 + 0.18 * mix;
        f.a0_rest = 0.32 + 0.06 * mix;
        f.zipper_frac = 0.08 + 0.05 * mix;
        f.return_frac = 0.06 + 0.06 * mix;
        f.fillet = 0.024 + 0.02 * mix;
        f.flutter = 0.09 + 0.05 * (1.0 - mix);
        f.drift_depth = 0.022;
        f.turb_jitter = 0.045;

        self.whistle_mix = mix * gate;
        self.whistle_base_f = p[WHISTLE_PITCH] * (1.0 + 0.016 * clamp(self.breath_sm, -1.8, 1.8) + 0.008 * clamp(self.whistle_fl_sm, -2.0, 2.0));

        // Descend the larynx strictly longer than PHARYNX_BASE_LEN (CFL-safe)
        let ph_len = PHARYNX_BASE_LEN + 16.0 * stretch;
        let ph_areas = fill_areas(a.pharynx, |u| 7.5 + 1.8 * sin(PI * u), &mut a.phar_area);
        a.net.set_tube_targets(a.pharynx, ph_areas, Some(ph_len), None);

        let or_areas = fill_areas(a.oral, |u| if u > 0.82 { 0.35 + 10.0 * mouth } else { 6.8 }, &mut a.oral_area);
        a.net.set_tube_targets(a.oral, or_areas, None, None);
        a.net.set_nose_radiation(self.nasal_rad, 1.0, 2100.0);
        a.net.set_port_target(self.velum, 0.15 + 1.5 * (1.0 - mouth));

        // 4-pole Kolmogorov turbulence: guttural throat breath + airy aerodynamic jet whisper on bugle whistle!
        let glot_n = 5.2e-6 * (1.0 - 0.35 * mix) + 2.8e-6 * mix;
        let mut list = [NoiseSpec::new(
            a.glottis,
            a.pharynx.branch(1.min(a.pharynx.n - 2)),
            a.trachea.branch(a.trachea.n - 2),
            glot_n,
        )
        .band(3400.0, 220.0); 2];
        let mut len = 1;
        if mix > 0.08 {
            list[1] = NoiseSpec::new(
                a.oral.branch(0),
                a.oral.branch(1.min(a.oral.n - 2)),
                a.pharynx.branch(a.pharynx.n - 2),
                7.2e-6 * mix,
            )
            .band(5200.0, 1250.0);
            len = 2;
        }
        a.net.set_noise_sources(&list[..len]);
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        let dp = self.a.net.p[self.a.trachea.last_node()] - self.a.net.p[self.a.pharynx.first_node()];
        let g_area = self.folds.next(dp);
        self.a.net.set_port_area(self.a.glottis, g_area);

        // Smooth aerodynamic flow coupling (no 110 Hz ring-modulation buzzsaw!):
        // whistle stays a pure, eerie, piercing mountain bugle tone riding cleanly above the low throat roar,
        // while pulling naturally toward pharynx resonances via p_local.
        let p_local = self.a.net.p[self.a.pharynx.last_node()];
        let dp_norm = clamp(dp / (14.0 * CMH2O), 0.0, 2.2);
        self.flow_sm += 0.0018 * (dp_norm - self.flow_sm);
        let jet_gate = smoothstep(0.10, 0.50, self.flow_sm);
        let drive = clamp(self.whistle_mix * jet_gate * js_min(1.18, self.flow_sm), 0.0, 1.18);
        self.whistle.f = clamp(self.whistle_base_f, 700.0, 4000.0);
        let pw = self.whistle.next(drive, p_local, 3150.0);
        self.a.net.set_fixed_pressure(self.whistle_node, pw);
        self.a.net.step()
    }
    fn flush_tiny(&mut self) {
        self.folds.flush_tiny();
        self.whistle.flush_tiny();
        tiny(&mut self.flow_sm);
        tiny(&mut self.breath_sm);
        tiny(&mut self.whistle_fl_sm);
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("glottis", js_min(1.0, self.folds.area / 0.9)));
        out.push(("whistle", js_min(1.0, self.whistle.out.abs() / 2400.0)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "elk",
        name: "Rocky Mountain elk",
        latin: "Cervus canadensis",
        group: CreatureGroup::Mammal,
        blurb: "Dual-source bugle: a low bilateral laryngeal roar aerodynamically coupled to a piercing supraglottal whistle in a descending pharynx.",
        role: "Biphonic brass-whistle leads, dramatic risers, roaring grunts",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.018, release: 0.055 }),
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
                "Classic rut bugle: starts in a low roar, breaks sharply up into a piercing high whistle, then drops into guttural grunts",
                Some(2350.0),
                vec![
                    // Brief guttural low roar onset before the eerie piercing whistle breaks upward
                    k(0.0, &[("gate", 0.0), ("whistlePitch", 1180.0), ("roarPitch", 120.0), ("whistleMix", 0.05), ("stretch", 0.10), ("mouth", 0.45), ("pressure", 15.0)]),
                    k(0.16, &[("gate", 0.88), ("whistlePitch", 1450.0), ("roarPitch", 128.0), ("whistleMix", 0.35), ("stretch", 0.24), ("mouth", 0.64), ("pressure", 22.0)]).curve(Curve::Exp),
                    // Dramatic break into eerie piercing high wapiti bugle whistle while larynx descends
                    k(0.38, &[("gate", 1.0), ("whistlePitch", 2550.0), ("roarPitch", 112.0), ("whistleMix", 0.96), ("stretch", 0.50), ("mouth", 0.95), ("pressure", 29.0)]).curve(Curve::Exp),
                    k(1.42, &[("gate", 0.96), ("whistlePitch", 2260.0), ("roarPitch", 95.0), ("whistleMix", 0.92), ("stretch", 0.96), ("mouth", 0.86), ("pressure", 26.0)]).curve(Curve::Exp),
                    // Breaks sharply back down into deep guttural bull roar + closing grunt
                    k(1.78, &[("gate", 0.86), ("whistlePitch", 1320.0), ("roarPitch", 84.0), ("whistleMix", 0.0), ("stretch", 0.84), ("mouth", 0.56), ("pressure", 22.0)]).curve(Curve::Exp),
                    k(2.06, &[("gate", 0.0), ("roarPitch", 70.0), ("whistleMix", 0.0), ("pressure", 10.0)]).curve(Curve::Exp),
                    k(2.22, &[("gate", 0.92), ("roarPitch", 96.0), ("whistleMix", 0.0), ("mouth", 0.62), ("pressure", 23.0)]),
                    k(2.38, &[("gate", 0.0), ("roarPitch", 72.0), ("whistleMix", 0.0), ("pressure", 8.0)]).curve(Curve::Exp),
                    k(2.50, &[("gate", 0.0), ("whistleMix", 0.0)]),
                ],
            ),
            CallDef::new(
                "chuckle",
                "Chuckles",
                "Rhythmic post-bugle guttural bull grunts (deep breathy chest roar, zero whistle leak)",
                Some(98.0),
                vec![
                    // Fuller, deeper, breathier bull-elk chest grunts ("HUH! ... HUH! ... HUH!")
                    k(0.0, &[("gate", 0.0), ("whistleMix", 0.0), ("roarPitch", 122.0), ("stretch", 0.78), ("mouth", 0.62), ("pressure", 20.0)]),
                    k(0.035, &[("gate", 1.0), ("whistleMix", 0.0), ("roarPitch", 116.0), ("mouth", 0.76), ("pressure", 26.0)]),
                    k(0.19, &[("gate", 0.75), ("whistleMix", 0.0), ("roarPitch", 82.0), ("mouth", 0.52), ("pressure", 18.0)]).curve(Curve::Exp),
                    k(0.24, &[("gate", 0.0), ("whistleMix", 0.0), ("roarPitch", 76.0)]),
                    k(0.38, &[("gate", 1.0), ("whistleMix", 0.0), ("roarPitch", 112.0), ("mouth", 0.74), ("pressure", 25.0)]),
                    k(0.55, &[("gate", 0.72), ("whistleMix", 0.0), ("roarPitch", 78.0), ("mouth", 0.48), ("pressure", 17.0)]).curve(Curve::Exp),
                    k(0.61, &[("gate", 0.0), ("whistleMix", 0.0), ("roarPitch", 72.0)]),
                    k(0.75, &[("gate", 0.96), ("whistleMix", 0.0), ("roarPitch", 104.0), ("mouth", 0.68), ("pressure", 23.0)]),
                    k(0.94, &[("gate", 0.58), ("whistleMix", 0.0), ("roarPitch", 72.0), ("mouth", 0.42), ("pressure", 14.0)]).curve(Curve::Exp),
                    k(1.02, &[("gate", 0.0), ("whistleMix", 0.0)]),
                    k(1.16, &[("gate", 0.0), ("whistleMix", 0.0)]),
                ],
            ),
            CallDef::new(
                "mew",
                "Cow mew",
                "Soft nasal contact call",
                Some(1550.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("whistlePitch", 1320.0), ("roarPitch", 165.0), ("whistleMix", 0.58), ("stretch", 0.12), ("mouth", 0.30), ("pressure", 11.0)]),
                    k(0.12, &[("gate", 0.90), ("whistlePitch", 1740.0), ("whistleMix", 0.68), ("pressure", 14.5)]).curve(Curve::Exp),
                    k(0.48, &[("gate", 0.72), ("whistlePitch", 1380.0), ("whistleMix", 0.45), ("pressure", 11.0)]).curve(Curve::Exp),
                    k(0.66, &[("gate", 0.0), ("pressure", 6.0)]),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
