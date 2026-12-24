//! Domestic cat: a compact feline airway driven by a soft-tilted self-oscillating bilateral
//! larynx for expressive vowel-gliding meows and greeting trill-chirps, a true organic
//! bidirectional inhale/exhale ~25 Hz velvety chest-radiated purr, and wide-abducted
//! dynamic palato-alveolar frication for sharp defensive hisses.

use super::asym_glottis::AsymTwoMassGlottis;
use super::build::{CMH2O, fill_areas};
use super::mammal::{MammalAirway, MammalSpec, mammal_airway};
use super::types::{CallDef, CallKey, CreatureDef, CreatureGroup, CreatureSim, Curve, GateTimes, ParamDef};
use crate::airway::network::{AirwayNetwork, NoiseSpec, Tube, tiny};
use crate::math::{PI, Rng, clamp, cos, exp, js_max, js_min, pow, sin, smoothstep, sqrt};
use crate::physics::WallParams;

const PITCH: usize = 0;
const VOWEL: usize = 1;
const MOUTH: usize = 2;
const PURR: usize = 3;
const PURR_RATE: usize = 4;
const HISS: usize = 5;
const NASAL: usize = 6;
const PRESSURE: usize = 7;

/// Firm-yet-compliant feline cervical/oral walls so high feline formants (F1 800-1200, F2 2-3k, F3 4k)
/// stay vivid and expressive without harsh metallic ringing.
const WALL_FELINE: WallParams = WallParams {
    mass: 1.35,
    resistance: 1150.0,
    stiffness: 3.1e5,
};

pub struct Cat {
    a: MammalAirway,
    folds: AsymTwoMassGlottis,
    tubes: Vec<(&'static str, Tube)>,
    velum: usize,
    nasal_rad: usize,
    purr_phase: f64,
    breath_phase: f64,
    pure_purr_blend: f64,
    trill_amt: f64,
    purr_rate_hz: f64,
    purr_breath_amp: f64,
    purr_cyc_rate: f64,
    purr_cyc_amp: f64,
    /// Single-pole fur/chest radiation LP active ONLY during closed-mouth pure purr (~1.4 kHz keeps tactile grain!)
    purr_lp1: f64,
    purr_lp_coef: f64,
    /// Subtle throat/tongue turbulence flutter during hiss (eliminates aerosol-can uniformity)
    hiss_fl_sm: f64,
    rng: Rng,
    fs: f64,
}

fn create(fs: f64) -> Box<dyn CreatureSim> {
    let mut a = mammal_airway(
        fs,
        MammalSpec {
            trachea: (9.2, 0.82),
            pharynx: (3.6, 0.90),
            oral: (4.6, 1.12),
            nasal: Some((4.4, 0.50)),
            wall: Some(WALL_FELINE),
            wall_radiation: Some(0.35),
            coarse: None,
            nasal_radiates: None,
        },
        |_, _| {},
    );
    let nasal = a.nasal.expect("cat has a nasal tube");
    let velum = a.velum.expect("cat has a velum");
    let nasal_rad = a.nasal_rad.expect("cat has nasal radiation");
    a.net.set_flanagan_rad_out(true);
    a.net.set_lip_radiation(a.oral_rad, 1.15);
    a.net.set_lip_radiation_baffle(0.76);
    a.net.set_nose_radiation(nasal_rad, 1.0, 2900.0);

    let mut folds = AsymTwoMassGlottis::new(fs, 0xCA70_2026);
    folds.params.p_ref_cmh2o = 8.5;
    folds.params.conv_ratio = 0.65;
    folds.params.a0_rest = 0.28;
    folds.params.zipper_frac = 0.055;
    folds.params.return_frac = 0.052;
    folds.params.fillet = 0.018;
    folds.params.dp_pitch_couple = 0.14;

    let tubes = vec![("trachea", a.trachea), ("pharynx", a.pharynx), ("oral", a.oral), ("nasal", nasal)];
    Box::new(Cat {
        a,
        folds,
        tubes,
        velum,
        nasal_rad,
        purr_phase: 0.0,
        breath_phase: 0.0,
        pure_purr_blend: 0.0,
        trill_amt: 0.0,
        purr_rate_hz: 26.0,
        purr_breath_amp: 1.0,
        purr_cyc_rate: 1.0,
        purr_cyc_amp: 1.0,
        purr_lp1: 0.0,
        purr_lp_coef: 1.0 - exp((-2.0 * PI * 1400.0) / fs),
        hiss_fl_sm: 0.0,
        rng: Rng::new(0xCA70_7711),
        fs,
    })
}

impl CreatureSim for Cat {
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
        3.4e-7
    }
    fn dc_block_hz(&self) -> f64 {
        9.0
    }
    fn control(&mut self, p: &[f64], gate: f64, dt: f64) {
        let a = &mut self.a;
        let purr = clamp(p[PURR], 0.0, 1.0);
        let hiss = clamp(p[HISS], 0.0, 1.0);
        let vowel = clamp(p[VOWEL], 0.0, 1.0);
        let mouth = clamp(p[MOUTH], 0.0, 1.0);

        // Two distinct feline purr regimes:
        // - Blended purr (0.05..0.65): pitched trill-chirp ("prrr-mrrp!")
        // - Pure purr (>= 0.75): true bidirectional inhale/exhale ~25 Hz velvety chest purr
        let pure_purr = smoothstep(0.62, 0.88, purr);
        let trill_amt = purr * (1.0 - pure_purr);
        self.pure_purr_blend = pure_purr;
        self.trill_amt = trill_amt;

        // Organic ~2.25 s respiratory cycle (clear timbral contrast between airy faster inhale & deeper slower exhale!)
        self.breath_phase += 0.445 * dt;
        self.breath_phase -= self.breath_phase.floor();
        let (breath_env, rate_scale, inhale_air) = if self.breath_phase < 0.40 {
            // Inhale: noticeably faster (~28 Hz), lighter & airier nasal whisper
            let u = self.breath_phase / 0.40;
            (0.18 + 0.62 * pow(sin(PI * u), 0.72), 1.09, 1.0)
        } else if self.breath_phase < 0.48 {
            // Distinct relaxed breath-turn pause
            (0.10, 0.99, 0.18)
        } else if self.breath_phase < 0.92 {
            // Exhale: noticeably slower (~22.8 Hz), deeper woodier chest rumble
            let u = (self.breath_phase - 0.48) / 0.44;
            (0.28 + 0.92 * pow(sin(PI * u), 0.66), 0.88, 0.28)
        } else {
            (0.12, 1.00, 0.18)
        };
        self.purr_rate_hz = p[PURR_RATE] * rate_scale;
        self.purr_breath_amp = breath_env;

        // Throat/tongue turbulence flutter (~24 Hz) for fierce organic non-uniform feline hiss
        let a_fl = 1.0 - exp(-dt * 155.0);
        let g_fl = sqrt(js_max(1.0 / js_max(a_fl, 1e-4), 1.0));
        self.hiss_fl_sm += a_fl * (self.rng.bipolar() * g_fl - self.hiss_fl_sm);

        let hiss_mod = 1.0 + 0.16 * hiss * clamp(self.hiss_fl_sm, -1.8, 1.8);
        let p_breath = ((1.0 - pure_purr) + pure_purr * breath_env) * hiss_mod;
        a.net.set_fixed_pressure(a.lungs, p[PRESSURE] * CMH2O * gate * p_breath);

        let voice_w = (1.0 - smoothstep(0.18, 0.58, hiss)) * (1.0 - pure_purr);

        let f = &mut self.folds.params;
        f.f0 = p[PITCH];
        f.area_scale = 0.155 * voice_w;
        f.abduction = 0.005 + 0.68 * hiss;
        f.chink = 0.012 * voice_w;
        // Authentic feline voice: bright rich upper harmonics (2-5.5 kHz) with silky sweet feline closure (never harsh/baby-cry!)
        f.damp = 0.88 - 0.14 * gate;
        f.a0_rest = 0.32 - 0.04 * gate;
        f.conv_ratio = 0.67;
        f.zipper_frac = 0.072;
        f.return_frac = 0.072;
        f.fillet = 0.028;
        f.asymmetry = 0.10 + 0.15 * trill_amt + 0.13 * gate;
        f.ventricular = 0.0;
        f.flutter = 0.088 + 0.05 * trill_amt;
        f.drift_depth = 0.024;
        f.turb_jitter = 0.040;

        // Dynamic vocal-tract vowel shaping (0 = bright "ee", 0.48 = open feline "ae/aa", 1.0 = rounded "oo/ow")
        let open_mid = sin(PI * vowel); // peaks at vowel = 0.5 ("aa/ae")
        let ph_areas = fill_areas(
            a.pharynx,
            |u| {
                // Smooth feline pharynx: avoids overly pinched human-baby "waah" while keeping crisp F1/F2 glide
                let base = 1.25 - 0.55 * open_mid - 0.22 * vowel;
                let prof = js_max(0.48, base + 0.32 * sin(PI * u));
                if pure_purr > 0.3 { prof * (1.0 + 0.50 * pure_purr) } else { prof }
            },
            &mut a.phar_area,
        );
        a.net.set_tube_targets(a.pharynx, ph_areas, None, None);

        // Dynamic palato-velar hiss constriction (hiss_u ≈ 0.30 -> ~3.2 cm front oral horn resonates at 2.4-4.8 kHz!)
        let hw = smoothstep(0.05, 0.85, hiss);
        let hiss_u = 0.30 + 0.05 * gate + 0.03 * clamp(self.hiss_fl_sm, -1.5, 1.5);
        let hiss_a = 0.110 + 0.030 * (1.0 - gate) + 0.015 * clamp(self.hiss_fl_sm, -1.5, 1.5);
        let or_areas = fill_areas(
            a.oral,
            |u| {
                if u > 0.78 {
                    if pure_purr > 0.5 && mouth < 0.15 {
                        0.012 // softly closed relaxed lips on purr; tactile grain radiates via nostrils & throat
                    } else {
                        let lip_round = 1.0 - 0.80 * vowel * vowel;
                        0.035 + 2.6 * mouth * lip_round
                    }
                } else {
                    let ee_w = (1.0 - vowel) * (1.0 - vowel);
                    let oo_w = vowel * vowel;
                    let aa_w = open_mid;
                    let voice_a = js_max(
                        0.28,
                        ee_w * (0.34 + 0.35 * (1.0 - u))
                            + aa_w * (0.82 + 1.45 * u)
                            + oo_w * (1.20 + 0.50 * sin(PI * u)),
                    );
                    let d = u - hiss_u;
                    let h_area = js_max(0.065, hiss_a) + 2.8 * d * d;
                    voice_a * (1.0 - hw) + h_area * hw
                }
            },
            &mut a.oral_area,
        );
        a.net.set_tube_targets(a.oral, or_areas, None, None);

        // Pure purr radiates warmly through throat/chest walls + nostrils (1.6-2.4 kHz keeps dry velvet purr grain!)
        a.net.set_tube_wall_radiation(a.pharynx, 0.32 + 0.68 * pure_purr);
        a.net.set_tube_wall_radiation(a.oral, 0.28 + 0.65 * pure_purr);
        let nose_lp = 2900.0 * (1.0 - pure_purr) + (1750.0 + 750.0 * inhale_air) * pure_purr;
        a.net.set_nose_radiation(self.nasal_rad, 1.0, nose_lp);
        a.net.set_port_target(self.velum, (0.02 + 0.75 * p[NASAL]) * (1.0 - 0.92 * hiss));

        // Turbulence:
        // - Delicate warm breathiness on meow/chirp
        // - Soft dry fuzzy air-rush & inhale/exhale nasal whisper on purr (eliminates hollow boxy thumping!)
        // - Fierce loud guttural throat rasp (500-2900 Hz) + explosive palatal hiss (1.3-5.2 kHz -> peaks 2.2-5.5 kHz!)
        let glot_n = 2.8e-6 * voice_w + 5.8e-6 * pure_purr * (0.45 + 0.90 * inhale_air) + 4.4e-5 * hiss;
        let glot_lp = if pure_purr > 0.5 { 2400.0 + 900.0 * inhale_air } else if hiss > 0.3 { 2800.0 + 950.0 * gate } else { 4400.0 };
        let glot_hp = if hiss > 0.3 { 480.0 } else if pure_purr > 0.5 { 180.0 } else { 260.0 };
        let mut list = [NoiseSpec::new(
            a.glottis,
            a.pharynx.branch(1.min(a.pharynx.n - 2)),
            a.trachea.branch(a.trachea.n - 2),
            glot_n,
        )
        .band(glot_lp, glot_hp); 2];
        let mut len = 1;
        if hiss > 0.08 {
            let mut mi = 0usize;
            let mut mv = f64::INFINITY;
            for i in 0..a.oral.n - 1 {
                let v = a.oral_area[i];
                if v > 0.0 && v < mv {
                    mv = v;
                    mi = i;
                }
            }
            if mv < 1.8 {
                let hiss_hi = 4700.0 + 1300.0 * gate;
                let hiss_lo = 1300.0 + 450.0 * gate;
                list[1] = NoiseSpec::new(
                    a.oral.branch(mi),
                    a.oral.branch((a.oral.n - 2).min(mi + 1)),
                    a.oral.branch(mi.saturating_sub(1)),
                    1.35e-4 * hiss,
                )
                .band(hiss_hi, hiss_lo);
                len = 2;
            }
        }
        a.net.set_noise_sources(&list[..len]);
    }
    #[inline]
    fn sample(&mut self) -> f64 {
        let dp = self.a.net.p[self.a.trachea.last_node()] - self.a.net.p[self.a.pharynx.first_node()];
        let fold_area = self.folds.next(dp);
        // Advance purr/trill oscillator at sample rate whenever pure purr OR greeting trill-chirp is active
        if self.pure_purr_blend > 0.001 || self.trill_amt > 0.01 {
            self.purr_phase += (self.purr_rate_hz * self.purr_cyc_rate) / self.fs;
            if self.purr_phase >= 1.0 {
                self.purr_phase -= 1.0;
                self.purr_cyc_rate = clamp(1.0 + 0.13 * self.rng.bipolar(), 0.78, 1.24);
                self.purr_cyc_amp = clamp(1.0 + 0.28 * self.rng.bipolar(), 0.56, 1.38);
            }
        }
        // Deep rolled soft-palate/glottal trill (~29 Hz) directly gates the vocal fold opening during greeting chirp ("brrrr-mrrp!")
        let trill_gate = if self.trill_amt > 0.01 {
            let ph = self.purr_phase;
            let dip = 0.5 * (1.0 - cos(2.0 * PI * ph));
            1.0 - 0.86 * self.trill_amt * dip
        } else {
            1.0
        };
        let voiced_area = fold_area * trill_gate;
        let area = if self.pure_purr_blend > 0.001 {
            // Soft, fuzzy, continuous ~26 Hz feline purr motor:
            // gentler primary + wider secondary viscoelastic ripple so it hums like a warm furry cat chest
            // instead of boxy hollow wood-taps!
            let ph = self.purr_phase;
            let main_tap = if ph < 0.14 {
                let u = ph / 0.14;
                0.5 * (1.0 - cos(PI * u))
            } else if ph < 0.36 {
                let u = (ph - 0.14) / 0.22;
                0.5 * (1.0 + cos(PI * u))
            } else if ph > 0.44 && ph < 0.72 {
                let c = 0.5 * (1.0 - cos((2.0 * PI * (ph - 0.44)) / 0.28));
                0.38 * c
            } else {
                0.0
            };
            let soft_pulse = 0.025 + 0.24 * main_tap * self.purr_breath_amp * self.purr_cyc_amp;
            voiced_area * (1.0 - self.pure_purr_blend) + soft_pulse * self.pure_purr_blend
        } else {
            voiced_area
        };
        self.a.net.set_port_area(self.a.glottis, area);
        let y = self.a.net.step();
        // Single-pole ~1.4 kHz chest/fur LP during pure purr: warm furry motor + audible nasal breathing
        self.purr_lp1 += self.purr_lp_coef * (y - self.purr_lp1);
        if self.pure_purr_blend > 0.001 {
            let purr_y = self.purr_lp1 * 4.8;
            y * (1.0 - self.pure_purr_blend) + purr_y * self.pure_purr_blend
        } else {
            y
        }
    }
    fn flush_tiny(&mut self) {
        self.folds.flush_tiny();
        tiny(&mut self.purr_lp1);
        tiny(&mut self.hiss_fl_sm);
    }
    fn source_state(&self, out: &mut Vec<(&'static str, f64)>) {
        out.clear();
        let a = if self.pure_purr_blend > 0.5 {
            0.16 * 0.5 * (1.0 - cos(2.0 * PI * self.purr_phase)) * self.purr_breath_amp
        } else {
            self.folds.area
        };
        out.push(("glottis", js_min(1.0, a / 0.16)));
    }
}

pub fn def() -> CreatureDef {
    let k = CallKey::new;
    CreatureDef {
        id: "cat",
        name: "Domestic cat",
        latin: "Felis catus",
        group: CreatureGroup::Mammal,
        blurb: "A compact feline tract that glides through vowels for meows, pulses bidirectionally at 25 Hz to purr, and constricts to hiss.",
        role: "Expressive high leads, purring sub-textures, sharp hiss risers",
        oversample: 2,
        gate_times: Some(GateTimes { attack: 0.015, release: 0.055 }),
        params: vec![
            ParamDef::new("pitch", "Pitch", 180.0, 1600.0, 620.0).unit("Hz").log().smooth(0.018).pitch(),
            ParamDef::new("vowel", "Vowel (ee → aa → oo)", 0.0, 1.0, 0.45).smooth(0.025),
            ParamDef::new("mouth", "Mouth opening", 0.0, 1.0, 0.5).smooth(0.025),
            ParamDef::new("purr", "Purr blend", 0.0, 1.0, 0.0).smooth(0.03),
            ParamDef::new("purrRate", "Purr rate", 18.0, 36.0, 26.0).unit("Hz").smooth(0.04),
            ParamDef::new("hiss", "Hiss (open glottis)", 0.0, 1.0, 0.0).smooth(0.02),
            ParamDef::new("nasal", "Nasal coupling", 0.0, 1.0, 0.2).smooth(0.025),
            ParamDef::new("pressure", "Breath pressure", 2.0, 22.0, 9.5).unit("cmH₂O").smooth(0.02),
        ],
        calls: vec![
            CallDef::new(
                "meow",
                "Meow",
                "Expressive feline glide from closed nasal 'm' through bright open 'ee-ae-aa' into a falling 'ow'",
                Some(680.0),
                vec![
                    k(0.0, &[("gate", 0.0), ("pitch", 425.0), ("vowel", 0.06), ("mouth", 0.02), ("nasal", 0.94), ("purr", 0.0), ("hiss", 0.0), ("pressure", 6.2)]),
                    k(0.11, &[("gate", 0.72), ("pitch", 520.0), ("vowel", 0.14), ("mouth", 0.14), ("nasal", 0.72), ("pressure", 8.8)]).curve(Curve::Exp),
                    k(0.28, &[("gate", 1.0), ("pitch", 735.0), ("vowel", 0.45), ("mouth", 0.88), ("nasal", 0.10), ("pressure", 12.8)]).curve(Curve::Exp),
                    k(0.56, &[("gate", 0.90), ("pitch", 630.0), ("vowel", 0.70), ("mouth", 0.62), ("nasal", 0.16), ("pressure", 10.6)]).curve(Curve::Exp),
                    k(0.80, &[("gate", 0.44), ("pitch", 455.0), ("vowel", 0.94), ("mouth", 0.12), ("nasal", 0.48), ("pressure", 5.8)]).curve(Curve::Exp),
                    k(0.96, &[("gate", 0.0), ("pitch", 390.0), ("pressure", 3.0)]).curve(Curve::Exp),
                ],
            ),
            CallDef::new(
                "purr",
                "Purr",
                "Bidirectional inhale/exhale ~25 Hz tactile feline purr through a relaxed closed mouth",
                None,
                vec![
                    // Keep purr=1.0 constant until gate has fully decayed so end_call never chirps
                    k(0.0, &[("gate", 0.0), ("purr", 1.0), ("purrRate", 26.0), ("mouth", 0.0), ("nasal", 0.88), ("hiss", 0.0), ("pressure", 8.5)]),
                    k(0.22, &[("gate", 1.0), ("purr", 1.0), ("purrRate", 26.2), ("pressure", 11.8)]),
                    k(2.35, &[("gate", 1.0), ("purr", 1.0), ("purrRate", 25.4), ("pressure", 11.2)]),
                    k(2.60, &[("gate", 0.0), ("purr", 1.0), ("pressure", 5.5)]),
                    k(2.80, &[("gate", 0.0), ("purr", 1.0)]),
                ],
            ),
            CallDef::new(
                "chirp",
                "Trill-chirp",
                "Friendly rolled 'brrrr-mrrp!' greeting chirp opening upward",
                Some(820.0),
                vec![
                    // Clear closed-mouth rolled "brrrrr-" trill (0.00-0.24s) then pops open into bright inquisitive "-mrrp?"
                    k(0.0, &[("gate", 0.0), ("pitch", 380.0), ("purr", 0.60), ("purrRate", 29.0), ("mouth", 0.03), ("vowel", 0.12), ("nasal", 0.88), ("hiss", 0.0), ("pressure", 9.0)]),
                    k(0.06, &[("gate", 0.88), ("pitch", 435.0), ("purr", 0.60), ("mouth", 0.05), ("nasal", 0.84), ("pressure", 11.0)]).curve(Curve::Exp),
                    k(0.22, &[("gate", 0.96), ("pitch", 540.0), ("purr", 0.56), ("mouth", 0.14), ("vowel", 0.22), ("nasal", 0.65), ("pressure", 12.2)]).curve(Curve::Exp),
                    k(0.36, &[("gate", 1.0), ("pitch", 865.0), ("purr", 0.12), ("mouth", 0.78), ("vowel", 0.42), ("nasal", 0.12), ("pressure", 12.8)]).curve(Curve::Exp),
                    k(0.46, &[("gate", 0.82), ("pitch", 955.0), ("purr", 0.0), ("mouth", 0.84), ("vowel", 0.44), ("nasal", 0.10), ("pressure", 10.2)]).curve(Curve::Exp),
                    k(0.56, &[("gate", 0.0), ("pitch", 840.0), ("purr", 0.0), ("mouth", 0.30), ("pressure", 4.0)]).curve(Curve::Exp),
                ],
            ),
            CallDef::new(
                "hiss",
                "Hiss",
                "Explosive defensive spitting open-mouth feline hiss",
                None,
                vec![
                    // Pre-abduct glottis, then snap mouth wide open into explosive palatal spit + sustained hiss!
                    k(0.0, &[("gate", 0.0), ("hiss", 1.0), ("purr", 0.0), ("mouth", 0.28), ("nasal", 0.0), ("pressure", 12.0)]),
                    k(0.05, &[("gate", 0.0), ("hiss", 1.0), ("mouth", 0.98), ("pressure", 22.0)]),
                    k(0.075, &[("gate", 1.0), ("hiss", 1.0), ("mouth", 0.98), ("pressure", 22.0)]),
                    k(0.24, &[("gate", 0.94), ("hiss", 1.0), ("mouth", 0.92), ("pressure", 19.5)]),
                    k(0.54, &[("gate", 0.52), ("hiss", 1.0), ("mouth", 0.74), ("pressure", 11.5)]),
                    k(0.72, &[("gate", 0.0), ("hiss", 1.0), ("mouth", 0.56), ("pressure", 5.5)]),
                    k(0.90, &[("gate", 0.0), ("hiss", 1.0)]),
                ],
            ),
        ],
        events: vec![],
        create,
    }
    .resolved()
}
