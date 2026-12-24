//! Grey wolf: long canine airway driven by an asymmetric four-mass Steinecke–Herzel larynx
//! with flexible lip rounding, pharyngeal resonance, and 4-pole Kolmogorov turbulence. Tightly
//! rounded lips shape soft breathy folds into mournful, flute-warm howls; open-jaw pressure bursts
//! yield percussive barks; strong bilateral fold asymmetry and ventricular rattle produce menacing
//! low-frequency growls; high nasal coupling yields plaintive whines.

use super::asym_glottis::AsymTwoMassGlottis;
use super::build::{CMH2O, fill_areas};
use super::mammal::{MammalAirway, MammalSpec, mammal_airway};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, NoiseSpec, Tube, tiny};
use crate::math::{PI, Rng, clamp, exp, js_max, js_min, sin, sqrt};
use crate::physics::WallParams;

const PITCH: usize = 0;
const MOUTH: usize = 1;
const TONGUE: usize = 2;
const ROUGH: usize = 3;
const NASAL: usize = 4;
const PRESSURE: usize = 5;

/// Canine cervical/muzzle soft-tissue walls: warm chest presence with crisp upper canine harmonics.
const WALL_CANINE: WallParams = WallParams {
    mass: 1.85,
    resistance: 1400.0,
    stiffness: 2.8e5,
};

pub struct Wolf {
    a: MammalAirway,
    folds: AsymTwoMassGlottis,
    tubes: Vec<(&'static str, Tube)>,
    velum: usize,
    nasal_rad: usize,
    rng: Rng,
    breath_sm: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut a = mammal_airway(
        fs,
        MammalSpec {
            trachea: (21.0, 3.3),
            pharynx: (11.5, 3.1),
            oral: (15.5, 3.6),
            nasal: Some((14.5, 1.45)),
            wall: Some(WALL_CANINE),
            wall_radiation: Some(0.45),
            coarse: None,
            nasal_radiates: None,
        },
        |_, _| {},
    );
    let nasal = a.nasal.expect("wolf has a nasal tube");
    let velum = a.velum.expect("wolf has a velum");
    let nasal_rad = a.nasal_rad.expect("wolf has nasal radiation");
    a.net.set_flanagan_rad_out(true);
    a.net.set_lip_radiation(a.oral_rad, 1.15);
    a.net.set_lip_radiation_baffle(1.25);
    a.net.set_nose_radiation(nasal_rad, 1.0, 2200.0);

    let mut folds = AsymTwoMassGlottis::new(fs, 0xA01F_2026);
    folds.params.p_ref_cmh2o = 11.0;
    folds.params.conv_ratio = 0.70;
    folds.params.a0_rest = 0.38;
    folds.params.zipper_frac = 0.14;
    folds.params.return_frac = 0.15;
    folds.params.fillet = 0.055;
    folds.params.dp_pitch_couple = 0.14;

    let tubes = vec![("trachea", a.trachea), ("pharynx", a.pharynx), ("oral", a.oral), ("nasal", nasal)];
    Box::new(Wolf { a, folds, tubes, velum, nasal_rad, rng: Rng::new(0xA01F_7711), breath_sm: 0.0 })
}

impl CreatureSim for Wolf {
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
        9.0e-8
    }
    fn dc_block_hz(&self) -> f64 {
        10.0
    }
    fn control(&mut self, p: &[f64], gate: f64, dt: f64) {
        let a = &mut self.a;
        let rough = clamp(p[ROUGH], 0.0, 1.0);
        let mouth = clamp(p[MOUTH], 0.0, 1.0);
        let tongue = clamp(p[TONGUE], 0.0, 1.0);

        // Slow respiratory pressure wobble (~5.5 Hz) gives living phrasing on long howls & growls
        let a_br = 1.0 - exp(-dt * 34.0);
        let g_br = sqrt(js_max(1.0 / js_max(a_br, 1e-4), 1.0));
        self.breath_sm += a_br * (self.rng.bipolar() * g_br - self.breath_sm);
        let p_wob = 1.0 + (0.06 + 0.09 * rough) * clamp(self.breath_sm, -2.0, 2.0);
        a.net.set_fixed_pressure(a.lungs, p[PRESSURE] * CMH2O * gate * clamp(p_wob, 0.65, 1.38));

        let f = &mut self.folds.params;
        f.f0 = p[PITCH] * (1.0 + (0.010 + 0.020 * rough) * clamp(self.breath_sm, -1.8, 1.8));
        f.area_scale = 0.46 + 0.16 * rough;
        f.abduction = 0.010;
        f.chink = 0.015 * (1.0 - 0.5 * rough);
        // Rich, brassy-warm vocal harmonics on howl (1.5-4 kHz presence, never a dark ocarina!); fierce snapping bark & snarl!
        f.asymmetry = clamp(0.08 + 0.88 * rough + 0.07 * self.breath_sm, 0.0, 1.0);
        f.ventricular = 0.78 * rough * rough;
        f.damp = 0.80 - 0.24 * rough;
        f.a0_rest = 0.30 - 0.10 * rough;
        f.conv_ratio = 0.66 - 0.08 * rough;
        f.zipper_frac = 0.062 - 0.044 * rough;
        f.return_frac = 0.055 - 0.038 * rough;
        f.fillet = 0.022 - 0.015 * rough;
        f.flutter = 0.085 + 0.12 * rough;
        f.drift_depth = 0.022 + 0.022 * rough;
        f.turb_jitter = 0.035 + 0.085 * rough;

        // Pharyngeal cavity widens subtly on rounded "oo" howls & deep chest growls
        let ph_areas = fill_areas(
            a.pharynx,
            |u| 2.3 + (1.5 - 0.8 * tongue + 0.8 * rough) * sin(PI * u),
            &mut a.phar_area,
        );
        a.net.set_tube_targets(a.pharynx, ph_areas, None, None);

        // Long canine muzzle: resonant rounded lip trumpet on howl (warm harmonics up to 3.5 kHz);
        // wide explosive jaw flare on bark & snarl.
        let or_areas = fill_areas(
            a.oral,
            |u| {
                if u > 0.80 {
                    0.35 + 7.2 * mouth * mouth
                } else {
                    let hump = sin(PI * u);
                    let oo_bulb = 2.6 + 1.5 * hump; // resonant mid-muzzle behind rounded lips
                    let aa_open = 1.8 + 3.0 * u;
                    oo_bulb * (1.0 - tongue) + aa_open * tongue
                }
            },
            &mut a.oral_area,
        );
        a.net.set_tube_targets(a.oral, or_areas, None, None);

        // Increase throat/chest wall radiation during deep growls for menacing low-end presence
        a.net.set_tube_wall_radiation(a.pharynx, 0.42 + 0.42 * rough);
        a.net.set_tube_wall_radiation(a.oral, 0.32 + 0.32 * rough);
        a.net.set_nose_radiation(self.nasal_rad, 1.0, 2400.0 + 800.0 * p[NASAL]);
        a.net.set_port_target(self.velum, 0.03 + 1.45 * p[NASAL]);

        // 4-pole Kolmogorov turbulence: airy breath on howl/whine, explosive snarl/bark air on bark & growl
        let glot_n = 4.6e-6 + 1.35e-5 * rough;
        let mut list = [NoiseSpec::new(
            a.glottis,
            a.pharynx.branch(1.min(a.pharynx.n - 2)),
            a.trachea.branch(a.trachea.n - 2),
            glot_n,
        )
        .band(3800.0 + 1200.0 * rough, 240.0); 2];
        let mut len = 1;
        let oral_n = 1.5e-5 * rough * (0.35 + 0.65 * mouth);
        if oral_n > 1e-8 {
            let mut mi = 0usize;
            let mut mv = f64::INFINITY;
            for i in 0..a.oral.n - 1 {
                let v = a.oral_area[i];
                if v > 0.0 && v < mv {
                    mv = v;
                    mi = i;
                }
            }
            if mv < 4.5 {
                list[1] = NoiseSpec::new(
                    a.oral.branch(mi),
                    a.oral.branch((a.oral.n - 2).min(mi + 1)),
                    a.oral.branch(mi.saturating_sub(1)),
                    oral_n,
                )
                .band(4600.0, 480.0);
                len = 2;
            }
        }
        a.net.set_noise_sources(&list[..len]);
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        let dp = self.a.net.p[self.a.trachea.last_node()] - self.a.net.p[self.a.pharynx.first_node()];
        let area = self.folds.next(dp);
        self.a.net.set_port_area(self.a.glottis, area);
        self.a.net.step()
    }
    fn flush_tiny(&mut self) {
        self.folds.flush_tiny();
        tiny(&mut self.breath_sm);
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        out.push(("glottis", js_min(1.0, self.folds.area / 0.50)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "wolf",
        name: "Grey wolf",
        latin: "Canis lupus",
        group: CreatureGroup::Mammal,
        blurb: "A long canine muzzle with rounded lips for sweeping howls, wide jaw barks, and rough subharmonic growls.",
        role: "Haunting pads, expressive leads, percussive barks & snarls",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.011, release: 0.058 }),
        params: vec![
            ParamDef::new("pitch", "Pitch", 65.0, 1200.0, 380.0).unit("Hz").log().smooth(0.025).pitch(),
            ParamDef::new("mouth", "Lip opening", 0.0, 1.0, 0.22).smooth(0.03),
            ParamDef::new("tongue", "Vowel shape (oo ↔ aa)", 0.0, 1.0, 0.2).smooth(0.03),
            ParamDef::new("rough", "Growl chaos", 0.0, 1.0, 0.08).smooth(0.03),
            ParamDef::new("nasal", "Nasal coupling", 0.0, 1.0, 0.15).smooth(0.03),
            ParamDef::new("pressure", "Breath pressure", 2.0, 28.0, 13.0).unit("cmH₂O").smooth(0.02),
        ],
        calls: vec![
            CallDef::new(
                "howl",
                "Howl",
                "Mournful scooping howl rising into a resonant open-muzzle sustain and falling into a breathy sigh",
                Some(460.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 195.0), ("mouth", 0.24), ("tongue", 0.14), ("rough", 0.12), ("nasal", 0.16), ("pressure", 9.0)]),
                    k(0.32, &[("gate", 0.90), ("pitch", 435.0), ("mouth", 0.44), ("tongue", 0.24), ("rough", 0.06), ("pressure", 16.5)]).curve(Curve::Exp),
                    k(0.80, &[("gate", 1.0), ("pitch", 505.0), ("mouth", 0.54), ("tongue", 0.30), ("rough", 0.05), ("pressure", 18.5)]).curve(Curve::Exp),
                    k(1.45, &[("gate", 0.94), ("pitch", 470.0), ("mouth", 0.46), ("tongue", 0.22), ("rough", 0.08), ("pressure", 16.0)]).curve(Curve::Exp),
                    k(2.05, &[("gate", 0.84), ("pitch", 422.0), ("mouth", 0.36), ("rough", 0.10), ("pressure", 13.2)]).curve(Curve::Exp),
                    k(2.58, &[("gate", 0.42), ("pitch", 252.0), ("mouth", 0.20), ("rough", 0.14), ("pressure", 7.2)]).curve(Curve::Exp),
                    k(2.85, &[("gate", 0.0), ("pitch", 185.0), ("pressure", 4.2)]).curve(Curve::Exp),
                ],
            ),
            CallDef::new(
                "bark",
                "Bark",
                "Explosive double canine warning bark with wide jaw snap and breath burst",
                Some(230.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 295.0), ("mouth", 0.25), ("tongue", 0.82), ("rough", 0.65), ("nasal", 0.06), ("pressure", 24.0)]),
                    k(0.022, &[("gate", 1.0), ("pitch", 270.0), ("mouth", 0.98), ("rough", 0.68), ("pressure", 28.0)]),
                    k(0.14, &[("gate", 0.78), ("pitch", 145.0), ("mouth", 0.68), ("rough", 0.55), ("pressure", 20.0)]).curve(Curve::Exp),
                    k(0.21, &[("gate", 0.0), ("mouth", 0.28), ("pressure", 8.0)]),
                    k(0.36, &[("gate", 0.0), ("pitch", 280.0), ("mouth", 0.26), ("rough", 0.68), ("pressure", 24.0)]),
                    k(0.382, &[("gate", 1.0), ("pitch", 255.0), ("mouth", 0.98), ("rough", 0.70), ("pressure", 28.0)]),
                    k(0.51, &[("gate", 0.72), ("pitch", 138.0), ("mouth", 0.62), ("rough", 0.55), ("pressure", 18.0)]).curve(Curve::Exp),
                    k(0.59, &[("gate", 0.0), ("mouth", 0.24), ("pressure", 6.0)]),
                ],
            ),
            CallDef::new(
                "growl",
                "Growl",
                "Deep chaotic territorial chest snarl",
                Some(88.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 98.0), ("mouth", 0.46), ("tongue", 0.58), ("rough", 0.90), ("nasal", 0.12), ("pressure", 14.0)]),
                    k(0.18, &[("gate", 0.94), ("pitch", 92.0), ("mouth", 0.60), ("rough", 0.94), ("pressure", 21.0)]),
                    k(0.90, &[("gate", 1.0), ("pitch", 84.0), ("mouth", 0.68), ("rough", 0.98), ("pressure", 23.0)]).curve(Curve::Exp),
                    k(1.45, &[("gate", 0.72), ("pitch", 76.0), ("mouth", 0.46), ("rough", 0.90), ("pressure", 15.0)]).curve(Curve::Exp),
                    k(1.72, &[("gate", 0.0), ("pressure", 6.0)]),
                ],
            ),
            CallDef::new(
                "whine",
                "Whine",
                "High plaintive nasal whimper",
                Some(780.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 600.0), ("mouth", 0.06), ("tongue", 0.28), ("rough", 0.02), ("nasal", 0.88), ("pressure", 7.5)]),
                    k(0.11, &[("gate", 0.92), ("pitch", 860.0), ("pressure", 10.5)]).curve(Curve::Exp),
                    k(0.38, &[("gate", 0.82), ("pitch", 740.0), ("pressure", 9.0)]).curve(Curve::Exp),
                    k(0.62, &[("gate", 0.42), ("pitch", 540.0), ("pressure", 5.5)]).curve(Curve::Exp),
                    k(0.75, &[("gate", 0.0), ("pressure", 3.5)]),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
