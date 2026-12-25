//! Branched airway acoustics: staggered-grid FDTD transmission-line network.
//!
//! Nodes carry pressure p (dyn/cm²) and a volume V = A·Δ; branches carry volume velocity
//! U (cm³/s) between two nodes. Leapfrog in time: branches update U(n+½) from p(n), then
//! nodes update p(n+1) from U(n+½).
//!
//! Branch momentum: the state is Φ = L·U (∝ particle velocity), so as a branch closes
//! (L → ∞) its volume flow goes to zero without remembering stale momentum. Update solves
//!   (L/T)·U' + R·U' + k·|U'|·U' = Δp + Φ/T      (exact quadratic, k = kinetic loss)
//! with Borda–Carnot expansion loss k = ρ/2·(1/A_up − 1/A_down)² chosen by flow direction.
//!
//! Node continuity (moving walls included):
//!   (V/ρc²)·dp/dt = ΣU_in − ΣU_out − U_wall − dV/dt
//! Yielding walls: per-node mass–spring–damper per unit area, times wall area (perimeter·Δ).
//! Radiation: Flanagan parallel R–L load at open ends; output is d/dt of radiated flow.
//!
//! Real time: `step()` and the control-rate setters allocate nothing.

use crate::math::{PI, Rng, cbrt, clamp, exp, js_max, js_min, smoothstep, sqrt};
use crate::physics::{C_SOUND, MU, NU, RE_CRIT, RHO, RHO_C2, WallParams};

/// Initial cross-sectional area(s) of a tube.
#[derive(Clone, Debug)]
pub enum Area {
    Uniform(f64),
    Profile(Vec<f64>),
}

#[derive(Clone, Debug)]
pub struct TubeSpec {
    pub name: String,
    /// number of sections (pressure nodes)
    pub n: usize,
    /// total length (cm); may change at control rate
    pub length: f64,
    pub area: Area,
    /// yielding wall parameters, or None for rigid
    pub wall: Option<WallParams>,
    /// cross-section perimeter relative to a circle of equal area (≥1)
    pub perimeter_factor: f64,
    /// multiplier on viscous resistance
    pub viscous_factor: f64,
    /// fraction of wall volume velocity radiated as sound (skin radiation)
    pub wall_radiation: f64,
}

impl TubeSpec {
    pub fn new(name: &str, n: usize, length: f64, area: Area) -> Self {
        TubeSpec { name: name.to_string(), n, length, area, wall: None, perimeter_factor: 1.0, viscous_factor: 1.0, wall_radiation: 0.0 }
    }
    pub fn wall(mut self, w: Option<WallParams>) -> Self {
        self.wall = w;
        self
    }
    pub fn perimeter(mut self, f: f64) -> Self {
        self.perimeter_factor = f;
        self
    }
    pub fn viscous(mut self, f: f64) -> Self {
        self.viscous_factor = f;
        self
    }
    pub fn radiating(mut self, f: f64) -> Self {
        self.wall_radiation = f;
        self
    }
}

/// A tube's place in the network (its nodes are `first..first + n`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tube {
    pub index: usize,
    pub n: usize,
    pub first: usize,
    /// index of the internal branch between node 0 and 1
    pub branch_base: usize,
}

impl Tube {
    #[inline]
    pub fn node(&self, i: usize) -> usize {
        self.first + i
    }
    #[inline]
    pub fn first_node(&self) -> usize {
        self.first
    }
    #[inline]
    pub fn last_node(&self) -> usize {
        self.first + self.n - 1
    }
    #[inline]
    pub fn branch(&self, i: usize) -> usize {
        self.branch_base + i
    }
}

const KIND_SERIES: u8 = 0; // inertance from adjacent half-sections
const KIND_PORT: u8 = 1; // own duct (area, length) in series with adjacent half-sections

#[derive(Clone, Copy, Debug)]
pub struct PortSpec {
    /// duct area (cm²)
    pub area: f64,
    /// duct length (cm)
    pub length: f64,
    /// kinetic loss coefficient for flow entering the duct (contraction)
    pub k_entrance: f64,
    /// kinetic loss coefficient for flow leaving the duct (jet expansion)
    pub k_exit: f64,
    /// slit-viscous width factor: if >0, viscous R = 12μ·len·w²/A³ (glottis-like slit of length w)
    pub slit_width: f64,
    /// include the adjacent half-section inertances
    pub include_half_sections: bool,
    /// additional constant series resistance (CGS acoustic ohms)
    pub extra_resistance: f64,
}

impl PortSpec {
    pub fn new(area: f64, length: f64) -> Self {
        PortSpec { area, length, k_entrance: 0.4, k_exit: 1.0, slit_width: 0.0, include_half_sections: true, extra_resistance: 0.0 }
    }
    pub fn kinetic(mut self, k_entrance: f64, k_exit: f64) -> Self {
        self.k_entrance = k_entrance;
        self.k_exit = k_exit;
        self
    }
    pub fn slit(mut self, w: f64) -> Self {
        self.slit_width = w;
        self
    }
    pub fn no_half_sections(mut self) -> Self {
        self.include_half_sections = false;
        self
    }
    pub fn resistance(mut self, r: f64) -> Self {
        self.extra_resistance = r;
        self
    }
}

/// Linearised element values for frequency-domain analysis.
#[derive(Clone, Debug)]
pub struct LinearElements {
    pub n_nodes: usize,
    pub n_branches: usize,
    pub a: Vec<usize>,
    pub b: Vec<usize>,
    pub l: Vec<f64>,
    pub r: Vec<f64>,
    pub open: Vec<bool>,
    pub c: Vec<f64>,
    pub wall_area: Vec<f64>,
    pub wall_m: Vec<f64>,
    pub wall_r: Vec<f64>,
    pub wall_k: Vec<f64>,
    pub wall_rad: Vec<f64>,
    pub fixed: Vec<bool>,
    pub rad_nodes: Vec<usize>,
    pub rad_area: Vec<f64>,
}

/// Below this a state is nothing (the network's own silence is 1e-9): see `flush_tiny`.
pub const TINY: f64 = 1e-30;
#[inline]
pub fn tiny(x: &mut f64) {
    if x.abs() < TINY {
        *x = 0.0;
    }
}
/// A number too small to be held at full precision, which a processor computes with slowly.
#[inline]
pub fn is_denormal(x: f64) -> bool {
    x != 0.0 && x.abs() < f64::MIN_POSITIVE
}

/// Passage area (cm²) a node will have this sample, the narrower of the section and its
/// sub-section minimum. A seal is a near-zero passage; the section average alone can hide one.
#[inline]
fn passage_area(area: &[f64], amin: &[f64], area_step: &[f64], amin_step: &[f64], k: usize) -> f64 {
    let mut a = area[k] + area_step[k];
    if a < 0.0 {
        a = 0.0;
    }
    let mut am = amin[k] + amin_step[k];
    if am < 0.0 {
        am = 0.0;
    }
    if am < a { am } else { a }
}

/// A turbulence noise source request (control rate).
#[derive(Clone, Copy, Debug)]
pub struct NoiseSpec {
    /// branch whose Reynolds number drives the source
    pub src: usize,
    /// branch to inject into when flow is positive (a→b)
    pub fwd: usize,
    /// branch to inject into when flow is negative
    pub bwd: usize,
    pub gain: f64,
    pub lowpass_hz: f64,
    pub highpass_hz: f64,
}

impl NoiseSpec {
    pub fn new(src: usize, fwd: usize, bwd: usize, gain: f64) -> Self {
        NoiseSpec { src, fwd, bwd, gain, lowpass_hz: 7000.0, highpass_hz: 400.0 }
    }
    pub fn band(mut self, lowpass_hz: f64, highpass_hz: f64) -> Self {
        self.lowpass_hz = lowpass_hz;
        self.highpass_hz = highpass_hz;
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NoiseSource {
    pub src: usize,
    pub fwd: usize,
    pub bwd: usize,
    pub gain: f64,
    /// Band corners requested for this source (Hz). The filter state below follows them.
    pub lowpass_hz: f64,
    pub highpass_hz: f64,
    // band-shaping filter state
    hp: f64,
    lp1: f64,
    lp2: f64,
    lp3: f64,
    lp4: f64,
    lp_coef: f64,
    lp4_coef: f64,
    hp_coef: f64,
    /// P1-C: power-bounded vortex envelope state (0 when jet_vortex == 0).
    vortex_env: f64,
    /// Latched jet flow direction sign (+1 fwd, -1 bwd) when jet_vortex is active.
    vortex_dir: f64,
    /// Separation energy still available to this dipole (erg).
    energy_res: f64,
    /// last amplitude (telemetry)
    pub level: f64,
}

impl NoiseSource {
    /// The pressure squared divided by the duct impedance is power in erg/s.
    /// Budget for the full envelope, including any larger filtered sample.
    #[inline]
    fn limit_jet(&mut self, amp: f64, filt: f64, a: f64, p_sep: f64, dt: f64) -> f64 {
        let p_avail = 0.08 * p_sep;
        let p_decay = self.energy_res / 0.0025;
        let budget = js_max(0.0, self.energy_res + dt * (p_avail - p_decay));
        let z_ref = js_max(1.0, RHO * C_SOUND / js_max(a, 1e-2));
        let peak = js_max(1.0, filt.abs());
        let request = amp * peak;
        let req_pow = request * request / z_ref;
        // An overflowing cubic loss or squared request cannot fund a jet.
        // Never carry non-finite energy over to a later, valid sample.
        if !budget.is_finite() || !req_pow.is_finite() {
            self.energy_res = if budget.is_finite() { budget } else { 0.0 };
            return 0.0;
        }
        let scale = js_min(1.0, sqrt((budget / dt) / js_max(req_pow, 1e-18)));
        let amp_eff = amp * scale;
        let pressure = amp_eff * peak;
        let p_inj = pressure * pressure / z_ref;
        self.energy_res = js_max(0.0, budget - p_inj * dt);
        amp_eff
    }
}

#[derive(Clone, Debug)]
pub struct AirwayNetwork {
    pub fs: f64,
    pub t: f64,
    inv_t: f64,

    pub tubes: Vec<Tube>,
    pub tube_names: Vec<String>,
    /// current total length of each tube (cm)
    pub tube_length: Vec<f64>,
    tube_specs: Vec<TubeSpec>,
    finalized: bool,

    // --- nodes ---
    pub n_nodes: usize,
    pub p: Vec<f64>,
    /// current node area (cm²)
    pub area: Vec<f64>,
    area_target: Vec<f64>,
    area_step: Vec<f64>,
    /// Keep series inertance on the harmonic area. Only compliance, wall
    /// surface and the moving boundary use the arithmetic area.
    dual_area: bool,
    vol_area: Vec<f64>,
    vol_area_target: Vec<f64>,
    vol_area_step: Vec<f64>,
    node_raw_inj: Vec<f64>,
    /// Signed displaced volume (cm³) awaiting an open path.
    trapped_vol: Vec<f64>,
    /// (donor node, flow per open neighbour), at most one entry per node.
    spill_donors: Vec<(usize, f64)>,
    /// current minimum (sub-section) area per node: drives kinetic losses and Reynolds numbers
    pub amin: Vec<f64>,
    amin_target: Vec<f64>,
    amin_step: Vec<f64>,
    /// nodes with ≥3 connections get a compliance floor for leapfrog stability
    is_junction: Vec<bool>,
    inv_lsum: Vec<f64>,
    /// per-sample reciprocal minimum area (jet losses)
    inv_amin: Vec<f64>,
    /// neighbour lists (CSR) for redistributing squeezed volume of nearly closed nodes
    nbr_start: Vec<usize>,
    nbr_list: Vec<usize>,
    spill: Vec<f64>,
    /// band-limited moving-wall volume source (2-pole low-pass state per node)
    vol_src1: Vec<f64>,
    vol_src2: Vec<f64>,
    vol_lp_coef: f64,
    /// cut-off of the moving-wall volume source (Hz): articulator-driven flow is sub-audio
    pub volume_source_hz: f64,
    /// below this node area (cm²) displaced volume is pushed into the neighbours
    pub squeeze_area: f64,
    /// model switches (diagnostics / ablation)
    pub enable_volume_source: bool,
    /// Open-tract wall-monopole gate. 0 = off, every scale stays 1 (a sealed cavity with no lips
    /// is bit-identical). 1 = one scale from the minimum oral area, applied to every node on the
    /// path to the lips. 2 = each node on that path uses the minimum area from itself to the lips,
    /// so a tongue or lip seal keeps full −dV/dt in the cavity behind it.
    vol_gate_mode: u8,
    vol_path_lo: usize,
    vol_path_hi: usize,
    vol_oral_lo: usize,
    vol_oral_hi: usize,
    vol_open_lo: f64,
    vol_open_hi: f64,
    /// Residual fraction of −dV/dt once the downstream path is wider than `vol_open_hi`.
    vol_open_floor: f64,
    /// Per-node multiplier on the moving-wall source. Allocated in `finalize`; 1 outside the path.
    vol_scale: Vec<f64>,
    pub enable_junction_floor: bool,
    pub energy_safe: bool,
    /// diagnostics: use the larger kinetic coefficient for both flow directions
    pub symmetric_kinetic: bool,
    /// current section length (cm)
    pub dx: Vec<f64>,
    dx_target: Vec<f64>,
    dx_step: Vec<f64>,
    vol: Vec<f64>,
    inv_a: Vec<f64>,
    /// per-sample half-section terms of each node, shared by its branches (same operations, in
    /// the same order, as computing them per branch): Δ/A, and S·Δ·√A/A²·visc factor
    half_l: Vec<f64>,
    half_r: Vec<f64>,
    sqrt_a: Vec<f64>,
    flow_sum: Vec<f64>,
    /// external volume-velocity injection per node for the next step (cleared after use)
    pub ext_flow: Vec<f64>,
    fixed: Vec<bool>,
    wall_m: Vec<f64>,
    wall_r: Vec<f64>,
    wall_k: Vec<f64>,
    /// perimeter factor·2√π (multiply by √A·Δ for wall area)
    wall_perim: Vec<f64>,
    wall_rad: Vec<f64>,
    has_wall: Vec<bool>,
    pub wall_y: Vec<f64>,
    wall_v: Vec<f64>,
    /// per-node wall volume velocity (telemetry)
    pub wall_u: Vec<f64>,
    node_tube: Vec<usize>,
    visc_f: Vec<f64>,
    rad_of: Vec<i32>,

    // --- branches ---
    pub n_branches: usize,
    b_a: Vec<usize>,
    b_b: Vec<usize>,
    b_kind: Vec<u8>,
    branch_active: Vec<bool>,
    port_specs: Vec<Option<PortSpec>>,
    pub u: Vec<f64>,
    mom: Vec<f64>,
    l_prev: Vec<f64>,
    /// extra series pressure sources (noise, driven sources), cleared each sample
    pub psrc: Vec<f64>,
    /// port branch area (cm²), current
    pub port_area: Vec<f64>,
    port_area_target: Vec<f64>,
    port_area_step: Vec<f64>,
    port_len: Vec<f64>,
    port_kin: Vec<f64>,
    port_kex: Vec<f64>,
    port_slit: Vec<f64>,
    port_half: Vec<bool>,
    port_extra_r: Vec<f64>,
    /// branch "effective" area used for telemetry and Reynolds numbers
    pub branch_area: Vec<f64>,
    /// Directional loss coefficient from the solve that produced `u`.
    branch_k_sep: Vec<f64>,

    // --- radiation ---
    rad_nodes: Vec<usize>,
    rad_ul: Vec<f64>,
    rad_l_prev: Vec<f64>,
    /// radiated volume velocity of each radiator (telemetry)
    pub rad_u: Vec<f64>,
    rad_prev_total: f64,
    rad_align: bool,
    rad_closed_decay: f64,
    /// Radiator index whose aperture is scaled in the Flanagan load (-1 = geometric).
    lip_rad: i32,
    /// Area scale of that aperture inside L and R only (1 = section area).
    lip_rad_scale: f64,
    /// Flanagan lip-baffle inertance multiplier (`1.0` = geometric default, bit-identical).
    lip_rad_baffle: f64,
    /// When true, radiate physical Flanagan far-field pressure `dU_L/dt = p_lip / L_r`
    /// (`jω/(1 + jω/ω_r) · U_rad`) instead of unbounded `d(U_L + U_R)/dt` on the lip radiator.
    flanagan_rad_out: bool,
    /// Nostril radiator (-1 until spoken English names it). Scale 1 and a zero
    /// low-pass coefficient leave that radiator on the geometric, unfiltered path.
    nose_rad: i32,
    nose_rad_scale: f64,
    /// One-pole coefficient on nasal radiated flow. 0 skips the filter, so the
    /// sample is bit-identical to the unfiltered sum.
    nose_lp_coef: f64,
    nose_lp: f64,

    // --- passive RC thermal boundary-layer wall loss (0 extra nodes, zero DC leak) ---
    th_g: f64,
    th_alpha: f64,
    th_node: Vec<bool>,
    th_p: Vec<f64>,
    // --- 2nd passive RC branch approximating Kirchhoff-Benade sqrt(f) viscothermal wall loss ---
    th2_g: f64,
    th2_alpha: f64,
    th2_p: Vec<f64>,
    // --- physical 1-pole high-pass on skin/wall radiation ONLY (0 = bypass) ---
    wall_rad_hp_alpha: f64,
    wall_rad_hp_lp: f64,
    // --- P0 lip radiation fix (0 = legacy bit-identical) ---
    lip_rad_fix: f64,
    // --- P1-A passive Foster RL series viscothermal damping (0 = off, bit-identical) ---
    visc_hi_scale: f64,
    visc_hi_alpha: f64,
    visc_hi_u: Vec<f64>,
    // --- P1-C power-bounded unsteady jet/burst vortex state (0 = off, bit-identical) ---
    jet_vortex: f64,
    jet_continuous: bool,
    sheen_vortex_env: f64,
    jet_att_coef: f64,
    jet_rel_coef: f64,
    // --- Opt-in closed-node/open-port mass conservation fix (false = legacy bit-identical) ---
    closed_port_fix: bool,

    // --- sources/boundaries ---
    noise: Vec<NoiseSource>,
    noise_next: Vec<NoiseSource>,
    rng: Rng,
    pending_fixed: Vec<usize>,
    /// closure threshold (cm²): below this a branch passes no flow
    pub closed_area: f64,
    /// node area floor for volume/compliance (cm²)
    pub min_node_area: f64,
    /// global viscous loss scale
    pub viscous_scale: f64,
    /// reference angular frequency for frequency-independent viscous loss
    pub viscous_omega: f64,
    /// scale on turbulence noise gain
    pub noise_scale: f64,
    /// Spoken-English closed-phase sheen (0 = off, and the shared turbulence RNG is not touched).
    sheen_gain: f64,
    /// Optional open-phase pitch-synchronous glottal jet aspiration (0 = off, bit-identical).
    sheen_open_gain: f64,
    /// Pharynx branch that receives the sheen (−1 until configured).
    sheen_fwd: i32,
    /// Glottal port whose area gates the closed phase (−1 until configured).
    sheen_glottis: i32,
    sheen_hp: f64,
    sheen_lp1: f64,
    sheen_lp2: f64,
    sheen_lp3: f64,
    sheen_lp4: f64,
    sheen_lp_coef: f64,
    sheen_lp4_coef: f64,
    sheen_hp_coef: f64,
    sheen_rng: Rng,
    /// Optional sub-2 kHz flow-modulated open-phase glottal jet aspiration (0 = off, bit-identical).
    asp_low_gain: f64,
    /// Shared V6 aspiration envelope, in units of sqrt(glottal pressure drop × flow).
    v6_asp_diss: f64,
    asp_diss_env: f64,
    asp_diss_att_coef: f64,
    asp_diss_rel_coef: f64,
    asp_hp: f64,
    asp_lp1: f64,
    asp_lp2: f64,
    asp_hp_coef: f64,
    asp_lp_coef: f64,
    asp_rng: Rng,
    /// Parallel non-radiated mucosal resonator on selected nodes (off = skipped in step).
    /// Bypasses the cheek wall's 1/(2ωm) inertance cap to selectively damp 500–1000 Hz F1.
    muc_on: bool,
    muc_m: f64,
    muc_r: f64,
    muc_k: f64,
    muc_weight: Vec<f64>,
    muc_y: Vec<f64>,
    muc_v: Vec<f64>,
    /// Phase 3 Module 0: passive positive-real parallel RLC frequency-selective tract admittances.
    rlc_on: [bool; 3],
    rlc_area_gated: [bool; 3],
    rlc_m: [f64; 3],
    rlc_r: [f64; 3],
    rlc_k: [f64; 3],
    rlc_scale: [f64; 3],
    rlc_g: [f64; 3],
    rlc_cv: [f64; 3],
    rlc_area_lo: f64,
    rlc_area_hi: f64,
    rlc_w: [Vec<f64>; 3],
    rlc_v: [Vec<f64>; 3],
    rlc_y: [Vec<f64>; 3],
    /// Pre-allocated per-node caches (populated in `finalize`, updated in place — zero render alloc).
    geom_dirty: Vec<u8>,
    cached_min_a: f64,
    sqrt_min_a: f64,
    cached_visc_omega: f64,
    cached_visc_scale: f64,
    cached_visc: f64,
    cached_closed: f64,
    sqrt_fs_96k: f64,
    two_sqrt_pi: f64,
    wall_nodes: Vec<usize>,
    wall_num_v: Vec<f64>,
    wall_den: Vec<f64>,
    wall_surface: Vec<f64>,
    muc_nodes: Vec<usize>,
    rlc_node_mask: Vec<u8>,
    node_changed: Vec<u8>,
    node_c: Vec<f64>,
    node_t_over_c: Vec<f64>,
    br_dirty: Vec<u8>,
    ser_open: Vec<u8>,
    ser_aeff: Vec<f64>,
    ser_l: Vec<f64>,
    ser_r: Vec<f64>,
    ser_kf: Vec<f64>,
    ser_kb: Vec<f64>,
    /// last output sample (radiated pressure derivative)
    pub out: f64,
}

impl AirwayNetwork {
    pub fn new(fs: f64) -> Self {
        AirwayNetwork {
            fs,
            t: 1.0 / fs,
            inv_t: fs,
            tubes: Vec::new(),
            tube_names: Vec::new(),
            tube_length: Vec::new(),
            tube_specs: Vec::new(),
            finalized: false,
            n_nodes: 0,
            p: Vec::new(),
            area: Vec::new(),
            area_target: Vec::new(),
            area_step: Vec::new(),
            dual_area: false,
            vol_area: Vec::new(),
            vol_area_target: Vec::new(),
            vol_area_step: Vec::new(),
            node_raw_inj: Vec::new(),
            trapped_vol: Vec::new(),
            spill_donors: Vec::new(),
            amin: Vec::new(),
            amin_target: Vec::new(),
            amin_step: Vec::new(),
            is_junction: Vec::new(),
            inv_lsum: Vec::new(),
            inv_amin: Vec::new(),
            nbr_start: Vec::new(),
            nbr_list: Vec::new(),
            spill: Vec::new(),
            vol_src1: Vec::new(),
            vol_src2: Vec::new(),
            vol_lp_coef: 0.0,
            volume_source_hz: 60.0,
            squeeze_area: 0.12,
            enable_volume_source: true,
            vol_gate_mode: 0,
            vol_path_lo: 0,
            vol_path_hi: 0,
            vol_oral_lo: 0,
            vol_oral_hi: 0,
            vol_open_lo: 0.12,
            vol_open_hi: 0.50,
            vol_open_floor: 1.0,
            vol_scale: Vec::new(),
            enable_junction_floor: true,
            energy_safe: true,
            symmetric_kinetic: false,
            dx: Vec::new(),
            dx_target: Vec::new(),
            dx_step: Vec::new(),
            vol: Vec::new(),
            inv_a: Vec::new(),
            half_l: Vec::new(),
            half_r: Vec::new(),
            sqrt_a: Vec::new(),
            flow_sum: Vec::new(),
            ext_flow: Vec::new(),
            fixed: Vec::new(),
            wall_m: Vec::new(),
            wall_r: Vec::new(),
            wall_k: Vec::new(),
            wall_perim: Vec::new(),
            wall_rad: Vec::new(),
            has_wall: Vec::new(),
            wall_y: Vec::new(),
            wall_v: Vec::new(),
            wall_u: Vec::new(),
            node_tube: Vec::new(),
            visc_f: Vec::new(),
            rad_of: Vec::new(),
            n_branches: 0,
            b_a: Vec::new(),
            b_b: Vec::new(),
            b_kind: Vec::new(),
            branch_active: Vec::new(),
            port_specs: Vec::new(),
            u: Vec::new(),
            mom: Vec::new(),
            l_prev: Vec::new(),
            psrc: Vec::new(),
            port_area: Vec::new(),
            port_area_target: Vec::new(),
            port_area_step: Vec::new(),
            port_len: Vec::new(),
            port_kin: Vec::new(),
            port_kex: Vec::new(),
            port_slit: Vec::new(),
            port_half: Vec::new(),
            port_extra_r: Vec::new(),
            branch_area: Vec::new(),
            branch_k_sep: Vec::new(),
            rad_nodes: Vec::new(),
            rad_ul: Vec::new(),
            rad_l_prev: Vec::new(),
            rad_u: Vec::new(),
            rad_prev_total: 0.0,
            rad_align: false,
            rad_closed_decay: exp(-1.0 / (0.00208 * fs)),
            lip_rad: -1,
            lip_rad_scale: 1.0,
            lip_rad_baffle: 1.0,
            flanagan_rad_out: false,
            nose_rad: -1,
            nose_rad_scale: 1.0,
            nose_lp_coef: 0.0,
            nose_lp: 0.0,
            th_g: 0.0,
            th_alpha: 0.0,
            th_node: Vec::new(),
            th_p: Vec::new(),
            th2_g: 0.0,
            th2_alpha: 0.0,
            th2_p: Vec::new(),
            wall_rad_hp_alpha: 0.0,
            wall_rad_hp_lp: 0.0,
            lip_rad_fix: 0.0,
            visc_hi_scale: 0.0,
            visc_hi_alpha: 0.0,
            visc_hi_u: Vec::new(),
            jet_vortex: 0.0,
            jet_continuous: false,
            sheen_vortex_env: 0.0,
            jet_att_coef: 1.0 - exp(-1.0 / (0.00035 * fs)),
            jet_rel_coef: 1.0 - exp(-1.0 / (0.0014 * fs)),
            closed_port_fix: false,
            noise: Vec::with_capacity(16),
            noise_next: Vec::with_capacity(16),
            rng: Rng::new(12345),
            pending_fixed: Vec::new(),
            closed_area: 2e-4,
            min_node_area: 0.02,
            viscous_scale: 1.0,
            viscous_omega: 2.0 * PI * 700.0,
            noise_scale: 1.0,
            sheen_gain: 0.0,
            sheen_open_gain: 0.0,
            sheen_fwd: -1,
            sheen_glottis: -1,
            sheen_hp: 0.0,
            sheen_lp1: 0.0,
            sheen_lp2: 0.0,
            sheen_lp3: 0.0,
            sheen_lp4: 0.0,
            sheen_lp_coef: 0.0,
            sheen_lp4_coef: 0.0,
            sheen_hp_coef: 0.0,
            sheen_rng: Rng::new(0x5eed_2342),
            asp_low_gain: 0.0,
            v6_asp_diss: 0.0,
            asp_diss_env: 0.0,
            asp_diss_att_coef: 1.0 - exp(-1.0 / (0.0003 * fs)),
            asp_diss_rel_coef: 1.0 - exp(-1.0 / (0.004 * fs)),
            asp_hp: 0.0,
            asp_lp1: 0.0,
            asp_lp2: 0.0,
            asp_hp_coef: 0.0,
            asp_lp_coef: 0.0,
            asp_rng: Rng::new(0x6b3d_1e29),
            muc_on: false,
            muc_m: 0.0,
            muc_r: 0.0,
            muc_k: 0.0,
            muc_weight: Vec::new(),
            muc_y: Vec::new(),
            muc_v: Vec::new(),
            rlc_on: [false; 3],
            rlc_area_gated: [true, true, false],
            rlc_m: [0.0; 3],
            rlc_r: [0.0; 3],
            rlc_k: [0.0; 3],
            rlc_scale: [1.0; 3],
            rlc_g: [0.0; 3],
            rlc_cv: [0.0; 3],
            rlc_area_lo: 0.22,
            rlc_area_hi: 0.58,
            rlc_w: [Vec::new(), Vec::new(), Vec::new()],
            rlc_v: [Vec::new(), Vec::new(), Vec::new()],
            rlc_y: [Vec::new(), Vec::new(), Vec::new()],
            geom_dirty: Vec::new(),
            cached_min_a: -1.0,
            sqrt_min_a: 0.0,
            cached_visc_omega: -1.0,
            cached_visc_scale: -1.0,
            cached_visc: 0.0,
            cached_closed: -1.0,
            sqrt_fs_96k: sqrt(fs / 96000.0),
            two_sqrt_pi: 2.0 * sqrt(PI),
            wall_nodes: Vec::new(),
            wall_num_v: Vec::new(),
            wall_den: Vec::new(),
            wall_surface: Vec::new(),
            muc_nodes: Vec::new(),
            rlc_node_mask: Vec::new(),
            node_changed: Vec::new(),
            node_c: Vec::new(),
            node_t_over_c: Vec::new(),
            br_dirty: Vec::new(),
            ser_open: Vec::new(),
            ser_aeff: Vec::new(),
            ser_l: Vec::new(),
            ser_r: Vec::new(),
            ser_kf: Vec::new(),
            ser_kb: Vec::new(),
            out: 0.0,
        }
    }

    /// Where the spoken-English closed-phase sheen is injected, and which port's area gates it.
    /// Gain stays 0 until [`Self::set_sheen_gain`], so singing and other languages are unchanged.
    pub fn configure_sheen(&mut self, fwd: usize, glottis: usize) {
        self.sheen_fwd = fwd as i32;
        self.sheen_glottis = glottis as i32;
        // Mid band 1.5–4.5 kHz (legacy 2-pole) or smooth 4-pole Kolmogorov air (~4.5 kHz spoken).
        self.sheen_lp_coef = 1.0 - exp((-2.0 * PI * 4500.0) / self.fs);
        self.sheen_lp4_coef = 1.0 - exp((-2.0 * PI * js_min(4500.0 * 1.48, 0.44 * self.fs)) / self.fs);
        self.sheen_hp_coef = exp((-2.0 * PI * 1500.0) / self.fs);
        // Sub-2 kHz glottal jet aspiration (320–1650 Hz): modulates low-mid HNR naturally.
        self.asp_hp_coef = exp((-2.0 * PI * 320.0) / self.fs);
        self.asp_lp_coef = 1.0 - exp((-2.0 * PI * 1650.0) / self.fs);
    }

    /// Closed-phase sheen amplitude. 0 clears the filter when open-phase aspiration is also 0.
    pub fn set_sheen_gain(&mut self, gain: f64) {
        if gain > 0.0 {
            self.sheen_gain = gain;
        } else {
            self.sheen_gain = 0.0;
            if !(self.sheen_open_gain > 0.0) {
                self.sheen_hp = 0.0;
                self.sheen_lp1 = 0.0;
                self.sheen_lp2 = 0.0;
                self.sheen_lp3 = 0.0;
                self.sheen_lp4 = 0.0;
            }
        }
    }

    /// Open-phase pitch-synchronous glottal jet aspiration gain (0 = off, bit-identical).
    pub fn set_sheen_open_gain(&mut self, gain: f64) {
        let g = js_max(0.0, gain);
        self.sheen_open_gain = g;
        if g == 0.0 && self.asp_low_gain == 0.0 {
            self.asp_diss_env = 0.0;
        }
        if !(self.sheen_gain > 0.0 || g > 0.0) {
            self.sheen_hp = 0.0;
            self.sheen_lp1 = 0.0;
            self.sheen_lp2 = 0.0;
            self.sheen_lp3 = 0.0;
            self.sheen_lp4 = 0.0;
        }
    }

    /// Scale the glottal turbulence bandpass center (`1.5–4.5 kHz * scale`); `1.0` matches `configure_sheen` bit-for-bit.
    pub fn set_sheen_band_scale(&mut self, scale: f64) {
        let s = clamp(scale, 0.40, 1.80);
        let hp_hz = 1500.0 * s;
        let lp_hz = clamp(4500.0 * s, hp_hz + 600.0, 0.42 * self.fs);
        self.sheen_lp_coef = 1.0 - exp((-2.0 * PI * lp_hz) / self.fs);
        self.sheen_lp4_coef = 1.0 - exp((-2.0 * PI * js_min(lp_hz * 1.48, 0.44 * self.fs)) / self.fs);
        self.sheen_hp_coef = exp((-2.0 * PI * hp_hz) / self.fs);
        let s_lo = clamp(s, 0.70, 1.45);
        let hp_lo = 320.0 * s_lo;
        let lp_lo = clamp(1650.0 * s_lo, hp_lo + 400.0, 0.42 * self.fs);
        self.asp_hp_coef = exp((-2.0 * PI * hp_lo) / self.fs);
        self.asp_lp_coef = 1.0 - exp((-2.0 * PI * lp_lo) / self.fs);
    }

    /// Sub-2 kHz flow-modulated open-phase glottal jet aspiration gain (0 = off, bit-identical).
    pub fn set_open_asp_low_gain(&mut self, gain: f64) {
        let g = js_max(0.0, gain);
        self.asp_low_gain = g;
        if !(g > 0.0) {
            if self.sheen_open_gain == 0.0 {
                self.asp_diss_env = 0.0;
            }
            self.asp_hp = 0.0;
            self.asp_lp1 = 0.0;
            self.asp_lp2 = 0.0;
        }
    }

    /// Blend the two open-phase bands toward a common glottal dissipation gate.
    pub fn set_v6_asp_diss(&mut self, blend: f64) {
        self.v6_asp_diss = clamp(blend, 0.0, 1.5);
        if self.v6_asp_diss == 0.0 {
            self.asp_diss_env = 0.0;
        }
    }

    pub fn sheen_gain(&self) -> f64 {
        self.sheen_gain
    }

    pub fn dual_area_enabled(&self) -> bool {
        self.dual_area
    }

    pub fn set_dual_area(&mut self, on: bool) {
        if self.dual_area != on {
            self.dual_area = on;
            self.sync_volume_geometry(true);
        }
    }

    // Rebase both V and its area together so the switch itself displaces no air.
    fn sync_volume_geometry(&mut self, rebase: bool) {
        self.vol_area.copy_from_slice(&self.area);
        self.vol_area_target.copy_from_slice(&self.area_target);
        self.vol_area_step.copy_from_slice(&self.area_step);
        self.node_raw_inj.fill(0.0);
        self.trapped_vol.fill(0.0);
        if rebase {
            for k in 0..self.vol.len() {
                self.vol[k] = js_max(self.area[k], self.min_node_area) * self.dx[k];
            }
            self.geom_dirty.fill(1);
        }
    }

    pub fn set_jet_continuous(&mut self, on: bool) {
        if self.jet_continuous != on {
            self.jet_continuous = on;
            for s in &mut self.noise {
                s.energy_res = 0.0;
            }
            if !self.dual_area {
                self.branch_k_sep.fill(0.0);
            }
        }
    }

    pub fn set_rad_align(&mut self, on: bool) {
        self.rad_align = on;
    }

    pub fn add_tube(&mut self, spec: TubeSpec) -> Tube {
        assert!(!self.finalized, "network finalized");
        let t = Tube { index: self.tubes.len(), n: spec.n, first: self.n_nodes, branch_base: self.b_a.len() };
        self.tubes.push(t);
        self.tube_names.push(spec.name.clone());
        self.tube_length.push(spec.length);
        self.n_nodes += spec.n;
        // internal branches
        for i in 0..spec.n.saturating_sub(1) {
            self.push_branch(t.node(i), t.node(i + 1), KIND_SERIES, None);
        }
        self.tube_specs.push(spec);
        t
    }

    /// Connect two nodes with series half-section inertance (e.g. tube end to tube end).
    pub fn connect(&mut self, a: usize, b: usize) -> usize {
        self.push_branch(a, b, KIND_SERIES, None)
    }

    /// Connect two nodes through a duct with its own (time-varying) area: glottis, velum port, valves, necks.
    pub fn add_port(&mut self, a: usize, b: usize, spec: PortSpec) -> usize {
        self.push_branch(a, b, KIND_PORT, Some(spec))
    }

    /// Add a lumped cavity node (Helmholtz resonator volume) — returns node index.
    pub fn add_cavity(&mut self, name: &str, volume: f64, wall: Option<WallParams>) -> usize {
        // cavity = 1-node tube with area·length = volume (use a cube-ish proportion)
        let len = cbrt(volume);
        let t = self.add_tube(TubeSpec::new(name, 1, len, Area::Uniform(volume / len)).wall(wall).perimeter(1.2));
        t.first_node()
    }

    /// Prescribed-pressure boundary node (lungs, air sacs). Returns node index.
    pub fn add_pressure_node(&mut self, name: &str) -> usize {
        let t = self.add_tube(TubeSpec::new(name, 1, 1.0, Area::Uniform(100.0)));
        self.pending_fixed.push(t.first_node());
        t.first_node()
    }

    /// Attach a radiation load at an open end node. Returns radiator index.
    pub fn add_radiation(&mut self, node: usize) -> usize {
        self.rad_nodes.push(node);
        self.rad_nodes.len() - 1
    }

    fn push_branch(&mut self, a: usize, b: usize, kind: u8, spec: Option<PortSpec>) -> usize {
        self.b_a.push(a);
        self.b_b.push(b);
        self.b_kind.push(kind);
        self.port_specs.push(spec);
        self.b_a.len() - 1
    }

    pub fn finalize(&mut self) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        let n = self.n_nodes;
        let b = self.b_a.len();
        self.n_branches = b;
        let zf = |len: usize| vec![0.0f64; len];
        self.p = zf(n);
        self.area = zf(n);
        self.area_target = zf(n);
        self.area_step = zf(n);
        self.vol_area = zf(n);
        self.vol_area_target = zf(n);
        self.vol_area_step = zf(n);
        self.node_raw_inj = zf(n);
        self.trapped_vol = zf(n);
        self.spill_donors = vec![(0, 0.0); n];
        self.amin = zf(n);
        self.amin_target = zf(n);
        self.amin_step = zf(n);
        self.is_junction = vec![false; n];
        self.inv_lsum = zf(n);
        self.inv_amin = zf(n);
        self.dx = zf(n);
        self.dx_target = zf(n);
        self.dx_step = zf(n);
        self.vol = zf(n);
        self.inv_a = zf(n);
        self.half_l = zf(n);
        self.half_r = zf(n);
        self.sqrt_a = zf(n);
        self.flow_sum = zf(n);
        self.ext_flow = zf(n);
        self.fixed = vec![false; n];
        self.wall_m = zf(n);
        self.wall_r = zf(n);
        self.wall_k = zf(n);
        self.wall_perim = zf(n);
        self.wall_rad = zf(n);
        self.has_wall = vec![false; n];
        self.wall_y = zf(n);
        self.wall_v = zf(n);
        self.wall_u = zf(n);
        self.node_tube = vec![0; n];
        self.visc_f = zf(n);
        self.rad_of = vec![-1; n];
        for ti in 0..self.tubes.len() {
            let t = self.tubes[ti];
            let spec = &self.tube_specs[ti];
            let dx = spec.length / spec.n as f64;
            for i in 0..t.n {
                let k = t.node(i);
                let a = match &spec.area {
                    Area::Uniform(a) => *a,
                    Area::Profile(v) => v[i],
                };
                self.area[k] = a;
                self.area_target[k] = a;
                self.vol_area[k] = a;
                self.vol_area_target[k] = a;
                self.amin[k] = a;
                self.amin_target[k] = a;
                self.dx[k] = dx;
                self.dx_target[k] = dx;
                self.node_tube[k] = t.index;
                self.visc_f[k] = spec.viscous_factor;
                if let Some(w) = spec.wall {
                    self.has_wall[k] = true;
                    self.wall_m[k] = w.mass;
                    self.wall_r[k] = w.resistance;
                    self.wall_k[k] = w.stiffness;
                }
                self.wall_perim[k] = spec.perimeter_factor * 2.0 * sqrt(PI);
                self.wall_rad[k] = spec.wall_radiation;
            }
        }
        for &k in &self.pending_fixed {
            self.fixed[k] = true;
        }
        self.u = zf(b);
        self.mom = zf(b);
        self.l_prev = zf(b);
        self.visc_hi_u = zf(b);
        self.branch_active = vec![true; b];
        self.th_node = vec![false; n];
        self.th_p = zf(n);
        self.th2_p = zf(n);
        self.muc_weight = zf(n);
        self.muc_y = zf(n);
        self.muc_v = zf(n);
        for s in 0..3 {
            self.rlc_w[s] = zf(n);
            self.rlc_v[s] = zf(n);
            self.rlc_y[s] = zf(n);
        }
        let mut degree = vec![0usize; n];
        for j in 0..b {
            degree[self.b_a[j]] += 1;
            degree[self.b_b[j]] += 1;
        }
        for k in 0..n {
            self.is_junction[k] = degree[k] >= 3;
        }
        self.nbr_start = vec![0; n + 1];
        for k in 0..n {
            self.nbr_start[k + 1] = self.nbr_start[k] + degree[k];
        }
        self.nbr_list = vec![0; self.nbr_start[n]];
        let mut fill_n: Vec<usize> = self.nbr_start[..n].to_vec();
        for j in 0..b {
            let (a, bb) = (self.b_a[j], self.b_b[j]);
            self.nbr_list[fill_n[a]] = bb;
            fill_n[a] += 1;
            self.nbr_list[fill_n[bb]] = a;
            fill_n[bb] += 1;
        }
        self.spill = zf(n);
        self.vol_src1 = zf(n);
        self.vol_src2 = zf(n);
        self.vol_scale = vec![1.0; n];
        self.vol_lp_coef = 1.0 - exp((-2.0 * PI * self.volume_source_hz) / self.fs);
        self.psrc = zf(b);
        self.port_area = zf(b);
        self.port_area_target = zf(b);
        self.port_area_step = zf(b);
        self.port_len = zf(b);
        self.port_kin = zf(b);
        self.port_kex = zf(b);
        self.port_slit = zf(b);
        self.port_half = vec![false; b];
        self.port_extra_r = zf(b);
        self.branch_area = zf(b);
        self.branch_k_sep = zf(b);
        for j in 0..b {
            if let Some(s) = self.port_specs[j] {
                self.port_area[j] = s.area;
                self.port_area_target[j] = s.area;
                self.port_len[j] = s.length;
                self.port_kin[j] = s.k_entrance;
                self.port_kex[j] = s.k_exit;
                self.port_slit[j] = s.slit_width;
                self.port_half[j] = s.include_half_sections;
                self.port_extra_r[j] = s.extra_resistance;
            }
        }
        let nr = self.rad_nodes.len();
        self.rad_ul = zf(nr);
        self.rad_l_prev = zf(nr);
        self.rad_u = zf(nr);
        for r in 0..nr {
            self.rad_of[self.rad_nodes[r]] = r as i32;
        }
        for k in 0..n {
            let a = js_max(self.area[k], self.min_node_area);
            self.vol[k] = a * self.dx[k];
            self.inv_a[k] = 1.0 / js_max(self.area[k], 1e-6);
        }
        self.geom_dirty = vec![1u8; n];
        self.cached_min_a = self.min_node_area;
        self.sqrt_min_a = sqrt(self.min_node_area);
        self.cached_visc_omega = self.viscous_omega;
        self.cached_visc_scale = self.viscous_scale;
        self.cached_visc = sqrt((RHO * MU * self.viscous_omega) / 2.0) * self.viscous_scale;
        self.wall_nodes = Vec::with_capacity(n);
        self.wall_num_v = zf(n);
        self.wall_den = zf(n);
        self.wall_surface = zf(n);
        for k in 0..n {
            let sa = if self.area[k] > self.min_node_area { sqrt(self.area[k]) } else { self.sqrt_min_a };
            self.wall_surface[k] = self.wall_perim[k] * sa * self.dx[k];
            if self.has_wall[k] {
                self.wall_nodes.push(k);
                self.wall_num_v[k] = self.wall_m[k] * self.inv_t - 0.5 * self.wall_r[k];
                self.wall_den[k] = self.wall_m[k] * self.inv_t + 0.5 * self.wall_r[k];
            }
        }
        self.muc_nodes = Vec::with_capacity(n);
        self.rlc_node_mask = vec![0u8; n];
        self.node_changed = vec![1u8; n];
        self.node_c = zf(n);
        self.node_t_over_c = zf(n);
        self.br_dirty = vec![1u8; b];
        self.ser_open = vec![0u8; b];
        self.ser_aeff = zf(b);
        self.ser_l = zf(b);
        self.ser_r = zf(b);
        self.ser_kf = zf(b);
        self.ser_kb = zf(b);
        self.check_cfl();
    }

    /// Courant number of the shortest non-fixed section (informational).
    pub fn check_cfl(&self) -> f64 {
        let mut min_dx = f64::INFINITY;
        for k in 0..self.n_nodes {
            if !self.fixed[k] {
                min_dx = js_min(min_dx, self.dx_target[k]);
            }
        }
        (C_SOUND * self.t) / min_dx
    }

    // ---------------------------------------------------------------- control-rate API

    /// Gate the moving-wall monopole by how open the path to the lips is.
    ///
    /// `path_lo..path_hi` is contiguous and ordered from the glottis toward the lips (pharynx then
    /// oral). `oral_lo..oral_hi` is the oral sub-range, used by mode 1. Edges and the residual
    /// `open_scale` are in cm² and a fraction: `scale = 1 - (1 - open_scale) * smoothstep(lo, hi, A)`.
    /// Mode 0 leaves every scale at 1. A network that never calls this (no lips) stays bit-identical.
    pub fn set_volume_gate(&mut self, path_lo: usize, path_hi: usize, oral_lo: usize, oral_hi: usize, lo: f64, hi: f64, open_scale: f64, mode: u8) {
        assert!(self.finalized, "network not finalized");
        assert!(path_lo <= oral_lo && oral_hi <= path_hi && path_hi <= self.n_nodes, "volume gate range");
        assert!(hi > lo, "volume gate edges");
        self.vol_path_lo = path_lo;
        self.vol_path_hi = path_hi;
        self.vol_oral_lo = oral_lo;
        self.vol_oral_hi = oral_hi;
        self.vol_open_lo = lo;
        self.vol_open_hi = hi;
        self.vol_open_floor = open_scale;
        self.vol_gate_mode = mode;
    }

    /// Flanagan parallel R–L at one radiator sees `scale` times the aperture area.
    pub fn set_lip_radiation(&mut self, rad: usize, scale: f64) {
        self.lip_rad = rad as i32;
        self.lip_rad_scale = scale;
    }

    /// Flanagan lip-baffle inertance multiplier (`1.0` = unmodified Flanagan radiation).
    pub fn set_lip_radiation_baffle(&mut self, baffle: f64) {
        self.lip_rad_baffle = clamp(baffle, 0.20, 2.20);
    }

    /// Enable physical Flanagan far-field pressure `p_lip / L_r = dU_L/dt` on the lip radiator.
    pub fn set_flanagan_rad_out(&mut self, on: bool) {
        self.flanagan_rad_out = on;
    }

    /// Nostril aperture and a one-pole on that radiator's flow.
    ///
    /// `scale` 1 and `lp_hz` 0 leave the geometric, unfiltered load: the step
    /// does not touch the sample. `lp_hz` is the extra high-frequency loss the
    /// constant-resistance viscous term (referenced at 700 Hz) does not provide.
    /// The coefficient is computed once here. No allocation.
    pub fn set_nose_radiation(&mut self, rad: usize, scale: f64, lp_hz: f64) {
        self.nose_rad = rad as i32;
        self.nose_rad_scale = scale;
        if lp_hz > 0.0 {
            self.nose_lp_coef = 1.0 - exp((-2.0 * PI * lp_hz) / self.fs);
        } else {
            self.nose_lp_coef = 0.0;
            self.nose_lp = 0.0;
        }
    }

    /// Enable or disable an optional side-branch port without allocating.
    /// Recomputes `is_junction` from active branches so inactive optional ports leave the
    /// main tract's junction floor and wave solver bit-identical.
    pub fn set_branch_active(&mut self, branch: usize, active: bool) {
        assert!(self.finalized, "network not finalized");
        if self.branch_active[branch] == active {
            return;
        }
        self.branch_active[branch] = active;
        if !active {
            self.u[branch] = 0.0;
            self.mom[branch] = 0.0;
            self.port_area[branch] = 0.0;
            self.port_area_target[branch] = 0.0;
            self.port_area_step[branch] = 0.0;
        }
        let mut off = 0usize;
        self.nbr_start[0] = 0;
        for k in 0..self.n_nodes {
            let mut deg = 0usize;
            for j in 0..self.n_branches {
                if self.branch_active[j] {
                    if self.b_a[j] == k {
                        self.nbr_list[off] = self.b_b[j];
                        off += 1;
                        deg += 1;
                    } else if self.b_b[j] == k {
                        self.nbr_list[off] = self.b_a[j];
                        off += 1;
                        deg += 1;
                    }
                }
            }
            self.nbr_start[k + 1] = off;
            self.is_junction[k] = deg >= 3;
        }
    }

    /// Whether a branch is currently active in the wave solver.
    pub fn branch_active(&self, branch: usize) -> bool {
        self.branch_active[branch]
    }

    /// Configure passive RC thermal/viscothermal boundary-layer wall loss on selected tubes.
    /// `g_per_cm2 <= 0` disables completely (zero overhead, bit-identical off-path).
    pub fn set_thermal_loss(&mut self, g_per_cm2: f64, corner_hz: f64, tubes: &[Tube]) {
        assert!(self.finalized, "network not finalized");
        if g_per_cm2 > 0.0 && corner_hz > 0.0 {
            self.th_g = g_per_cm2;
            let tw = self.t * 2.0 * PI * corner_hz;
            self.th_alpha = tw / (1.0 + tw);
            self.th_node.fill(false);
            for t in tubes {
                for i in 0..t.n {
                    let k = t.node(i);
                    // Interior tract walls only: keep radiating aperture nodes (lips/nostrils)
                    // on their pure Flanagan radiation load so anterior labiodental /f/ stays crisp.
                    if self.rad_of[k] < 0 {
                        self.th_node[k] = true;
                    }
                }
            }
        } else {
            self.th_g = 0.0;
            self.th_alpha = 0.0;
            self.th_node.fill(false);
            self.th_p.fill(0.0);
        self.th2_p.fill(0.0);
        self.wall_rad_hp_lp = 0.0;
        }
    }

    /// Configure optional 2nd passive RC branch (low-corner pole) approximating Kirchhoff-Benade
    /// sqrt(f) viscothermal wall loss across 0.4–6 kHz on `th_node` (0 = disabled, bit-identical).
    pub fn set_thermal_loss_lo(&mut self, g_per_cm2: f64, corner_hz: f64) {
        assert!(self.finalized, "network not finalized");
        if g_per_cm2 > 0.0 && corner_hz > 0.0 {
            self.th2_g = g_per_cm2;
            let tw = self.t * 2.0 * PI * corner_hz;
            self.th2_alpha = tw / (1.0 + tw);
        } else {
            self.th2_g = 0.0;
            self.th2_alpha = 0.0;
            self.th2_p.fill(0.0);
        }
    }

    /// Configure optional 1-pole high-pass on skin/wall radiation ONLY (cuts sub-F0 neck/chest
    /// thump without attenuating lip-radiated fundamental). `hz <= 0` bypasses bit-identically.
    pub fn set_wall_rad_hp(&mut self, hz: f64) {
        if hz > 0.0 {
            self.wall_rad_hp_alpha = 1.0 - exp((-2.0 * PI * hz) / self.fs);
        } else {
            self.wall_rad_hp_alpha = 0.0;
            self.wall_rad_hp_lp = 0.0;
        }
    }

    /// Blend `0.0` (legacy `p_mean / L_r`) .. `1.0` (momentum-consistent `(ul - ul_raw_prev) / dt`) on lip radiation.
    pub fn set_lip_rad_fix(&mut self, mix: f64) {
        self.lip_rad_fix = if mix < 0.0 { 0.0 } else if mix > 1.0 { 1.0 } else { mix };
    }

    /// P1-A: Passive Foster RL series viscothermal damping `Z_hf(s) = scale * r * s / (s + omega_v)`.
    /// `scale <= 0` disables completely (zero overhead, bit-identical off-path).
    pub fn set_visc_hi(&mut self, scale: f64, corner_hz: f64) {
        if scale > 0.0 && corner_hz > 0.0 {
            self.visc_hi_scale = scale;
            let tw = self.t * 2.0 * PI * corner_hz;
            self.visc_hi_alpha = tw / (1.0 + tw);
        } else {
            self.visc_hi_scale = 0.0;
            self.visc_hi_alpha = 0.0;
            self.visc_hi_u.fill(0.0);
        }
    }

    /// P1-C: Power-bounded `max(0, Δp·U)` unsteady jet/burst vortex state blend (`0.0` = off, bit-identical).
    pub fn set_jet_vortex(&mut self, mix: f64) {
        let m = clamp(mix, 0.0, 1.0);
        self.jet_vortex = m;
        if m <= 0.0 {
            self.sheen_vortex_env = 0.0;
            for s in self.noise.iter_mut() {
                s.vortex_env = 0.0;
            }
        }
    }

    /// Replace one tube's skin/wall radiation fraction without allocating.
    pub fn set_tube_wall_radiation(&mut self, tube: Tube, rad: f64) {
        assert!(self.finalized, "network not finalized");
        for i in 0..tube.n {
            self.wall_rad[tube.node(i)] = rad;
        }
    }

    /// Current passive thermal wall conductance per cm² (0 = disabled).
    pub fn thermal_loss(&self) -> f64 {
        self.th_g
    }

    /// Second yielding-wall mucosal resonator on `tubes` (mass, resistance, stiffness per unit
    /// area). Not added to skin radiation; only draws acoustic volume velocity out of the tract.
    /// Non-positive parameters disable it and clear state. No allocation after `finalize`.
    pub fn set_mucosa(&mut self, tubes: &[Tube], m: f64, r: f64, k: f64) {
        assert!(self.finalized, "network not finalized");
        self.muc_weight.fill(0.0);
        self.muc_y.fill(0.0);
        self.muc_v.fill(0.0);
        self.muc_nodes.clear();
        if m > 0.0 && r > 0.0 && k > 0.0 {
            for t in tubes {
                for i in 0..t.n {
                    let node = t.node(i);
                    if node < self.muc_weight.len() {
                        if self.muc_weight[node] <= 0.0 {
                            self.muc_nodes.push(node);
                        }
                        self.muc_weight[node] = 1.0;
                    }
                }
            }
            self.muc_m = m;
            self.muc_r = r;
            self.muc_k = k;
            self.muc_on = true;
        } else {
            self.muc_on = false;
            self.muc_m = 0.0;
            self.muc_r = 0.0;
            self.muc_k = 0.0;
        }
    }

    /// Weighted variant of [`Self::set_mucosa`] allowing smooth `0..=1` oral mucosa admittance.
    pub fn set_mucosa_weighted(&mut self, tubes: &[(Tube, f64)], m: f64, r: f64, k: f64) {
        assert!(self.finalized, "network not finalized");
        self.muc_weight.fill(0.0);
        self.muc_y.fill(0.0);
        self.muc_v.fill(0.0);
        self.muc_nodes.clear();
        if m > 0.0 && r > 0.0 && k > 0.0 {
            for &(t, w) in tubes {
                let w = w.clamp(0.0, 1.0);
                if w <= 0.0 {
                    continue;
                }
                for i in 0..t.n {
                    let node = t.node(i);
                    if node < self.muc_weight.len() {
                        if self.muc_weight[node] <= 0.0 {
                            self.muc_nodes.push(node);
                        }
                        self.muc_weight[node] = w;
                    }
                }
            }
            self.muc_m = m;
            self.muc_r = r;
            self.muc_k = k;
            self.muc_on = true;
        } else {
            self.muc_on = false;
            self.muc_m = 0.0;
            self.muc_r = 0.0;
            self.muc_k = 0.0;
        }
    }

    /// Whether the secondary mucosal wall resonator is active.
    pub fn mucosa_active(&self) -> bool {
        self.muc_on
    }

    /// Configure a passive positive-real series RLC shunt admittance slot (`0..3`) with per-node weights.
    pub fn set_rlc_branch(&mut self, slot: usize, node_weights: &[f64], m: f64, r: f64, k: f64, area_gated: bool) {
        assert!(self.finalized, "network not finalized");
        if slot >= 3 {
            return;
        }
        self.rlc_w[slot].fill(0.0);
        self.rlc_v[slot].fill(0.0);
        self.rlc_y[slot].fill(0.0);
        self.rlc_area_gated[slot] = area_gated;
        if m > 0.0 && r > 0.0 && k > 0.0 {
            let n = self.rlc_w[slot].len().min(node_weights.len());
            for i in 0..n {
                self.rlc_w[slot][i] = clamp(node_weights[i], 0.0, 1.0);
            }
            self.rlc_m[slot] = m;
            self.rlc_r[slot] = r;
            self.rlc_k[slot] = k;
            let two_m_it = 2.0 * m * self.inv_t;
            let half_kt = 0.5 * k * self.t;
            self.rlc_g[slot] = 1.0 / (r + two_m_it + half_kt);
            self.rlc_cv[slot] = r - two_m_it + half_kt;
            self.rlc_on[slot] = true;
        } else {
            self.rlc_on[slot] = false;
            self.rlc_m[slot] = 0.0;
            self.rlc_r[slot] = 0.0;
            self.rlc_k[slot] = 0.0;
            self.rlc_g[slot] = 0.0;
            self.rlc_cv[slot] = 0.0;
        }
        let bit = 1u8 << slot;
        for i in 0..self.n_nodes {
            if self.rlc_on[slot] && self.rlc_w[slot][i] > 0.0 {
                self.rlc_node_mask[i] |= bit;
            } else {
                self.rlc_node_mask[i] &= !bit;
            }
        }
    }

    /// Control-rate dynamic selectivity multiplier (`0..=1.5`) for an RLC admittance slot.
    pub fn set_rlc_scale(&mut self, slot: usize, scale: f64) {
        if slot < 3 {
            self.rlc_scale[slot] = clamp(scale, 0.0, 1.5);
        }
    }

    /// Enable or disable closed-node gating for independent ports (mass conservation fix).
    pub fn set_closed_port_fix(&mut self, on: bool) {
        self.closed_port_fix = on;
    }

    /// Set open-tract area smoothstep thresholds (`cm²`) for area-gated RLC slots.
    pub fn set_rlc_area_gate(&mut self, lo: f64, hi: f64) {
        self.rlc_area_lo = js_max(0.02, lo);
        self.rlc_area_hi = js_max(self.rlc_area_lo + 0.05, hi);
    }

    /// Viscous-loss multiplier of one tube. Every section, or `None` if they differ.
    pub fn tube_viscous(&self, tube: Tube) -> Option<f64> {
        if tube.n == 0 || tube.first + tube.n > self.visc_f.len() {
            return None;
        }
        let f = self.visc_f[tube.first];
        for i in 1..tube.n {
            if self.visc_f[tube.first + i] != f {
                return None;
            }
        }
        Some(f)
    }

    /// Replace one tube's viscous-loss multiplier. `half_r` is rebuilt from this
    /// on the next sample, so a live change does not allocate and does not click
    /// through a geometry step. Nodes built with the tube keep the new factor.
    pub fn set_tube_viscous(&mut self, tube: Tube, factor: f64) {
        assert!(self.finalized, "network not finalized");
        let end = tube.first + tube.n;
        assert!(end <= self.visc_f.len(), "tube is outside the network");
        for k in tube.first..end {
            self.visc_f[k] = factor;
            self.geom_dirty[k] = 1;
        }
    }

    /// Perimeter relative to a circle of the same area. Wall area and the
    /// viscous term both read this, and both are rebuilt on the next sample.
    pub fn set_tube_perimeter(&mut self, tube: Tube, factor: f64) {
        assert!(self.finalized, "network not finalized");
        let end = tube.first + tube.n;
        assert!(end <= self.wall_perim.len(), "tube is outside the network");
        let p = factor * 2.0 * sqrt(PI);
        for k in tube.first..end {
            self.wall_perim[k] = p;
            self.geom_dirty[k] = 1;
        }
    }

    /// Perimeter factor of one tube, or `None` if the sections differ.
    pub fn tube_perimeter(&self, tube: Tube) -> Option<f64> {
        if tube.n == 0 || tube.first + tube.n > self.wall_perim.len() {
            return None;
        }
        let p = self.wall_perim[tube.first];
        for i in 1..tube.n {
            if self.wall_perim[tube.first + i] != p {
                return None;
            }
        }
        Some(p / (2.0 * sqrt(PI)))
    }

    /// Area scale of the nostril load (1 = the nasal section's own area).
    pub fn nose_aperture(&self) -> f64 {
        self.nose_rad_scale
    }

    /// One-pole coefficient on nasal radiated flow (0 = filter bypassed).
    pub fn nose_lp_coef(&self) -> f64 {
        self.nose_lp_coef
    }

    /// Nasal radiated flow, low-passed when spoken English has asked for it.
    /// Coefficient 0 returns `flow` unchanged.
    #[inline]
    fn nasal_radiated(&mut self, rad_i: i32, flow: f64) -> f64 {
        if rad_i == self.nose_rad && self.nose_lp_coef > 0.0 {
            self.nose_lp += self.nose_lp_coef * (flow - self.nose_lp);
            tiny(&mut self.nose_lp);
            self.nose_lp
        } else {
            flow
        }
    }

    #[inline]
    fn wall_radiated(&mut self, flow: f64) -> f64 {
        if self.wall_rad_hp_alpha > 0.0 {
            self.wall_rad_hp_lp += self.wall_rad_hp_alpha * (flow - self.wall_rad_hp_lp);
            flow - self.wall_rad_hp_lp
        } else {
            flow
        }
    }

    /// Wall velocity lives at n+½. Interpolate to n+1 using the next
    /// half-step implied by the updated pressure, without advancing the wall.
    fn wall_flow_at_endpoint(&self) -> f64 {
        let mut flow = 0.0;
        for &k in &self.wall_nodes {
            if self.wall_rad[k] != 0.0 {
                let v = self.wall_v[k];
                let next = (self.wall_num_v[k] * v + self.p[k] - self.wall_k[k] * self.wall_y[k]) / self.wall_den[k];
                flow += self.wall_surface[k] * (0.5 * (v + next)) * self.wall_rad[k];
            }
        }
        flow
    }

    /// Replace the yielding-wall mass, resistance and stiffness of one tube.
    ///
    /// Nodes built rigid stay rigid. Displacement and velocity are left as they are, so a live
    /// toggle does not click. The spec is updated in place. No allocation.
    pub fn set_tube_wall(&mut self, tube: Tube, wall: WallParams) {
        assert!(self.finalized, "network not finalized");
        let end = tube.first + tube.n;
        assert!(end <= self.n_nodes, "tube is outside the network");
        for k in tube.first..end {
            if self.has_wall[k] {
                self.wall_m[k] = wall.mass;
                self.wall_r[k] = wall.resistance;
                self.wall_k[k] = wall.stiffness;
                self.wall_num_v[k] = wall.mass * self.inv_t - 0.5 * wall.resistance;
                self.wall_den[k] = wall.mass * self.inv_t + 0.5 * wall.resistance;
            }
        }
        if let Some(spec) = self.tube_specs.get_mut(tube.index) {
            if spec.wall.is_some() {
                spec.wall = Some(wall);
            }
        }
    }

    /// The tube's wall, if every section carries the same yielding wall.
    pub fn tube_wall(&self, tube: Tube) -> Option<WallParams> {
        if tube.n == 0 || tube.first + tube.n > self.has_wall.len() || !self.has_wall[tube.first] {
            return None;
        }
        let wall = WallParams { mass: self.wall_m[tube.first], resistance: self.wall_r[tube.first], stiffness: self.wall_k[tube.first] };
        for i in 1..tube.n {
            let k = tube.first + i;
            if !self.has_wall[k] || self.wall_m[k] != wall.mass || self.wall_r[k] != wall.resistance || self.wall_k[k] != wall.stiffness {
                return None;
            }
        }
        Some(wall)
    }

    /// Per-sample scales from the areas this sample is about to take. No allocation.
    fn refresh_volume_gate(&mut self) {
        let mode = self.vol_gate_mode;
        let lo = self.vol_open_lo;
        let hi = self.vol_open_hi;
        let floor = self.vol_open_floor;
        let path_lo = self.vol_path_lo;
        let path_hi = self.vol_path_hi;
        let oral_lo = self.vol_oral_lo;
        let oral_hi = self.vol_oral_hi;
        let scale_of = |a: f64| -> f64 {
            let open = smoothstep(lo, hi, a);
            1.0 - (1.0 - floor) * open
        };
        let area = &self.area;
        let amin = &self.amin;
        let area_step = &self.area_step;
        let amin_step = &self.amin_step;
        if mode == 1 {
            let mut m = f64::INFINITY;
            for k in oral_lo..oral_hi {
                let p = passage_area(area, amin, area_step, amin_step, k);
                if p < m {
                    m = p;
                }
            }
            let sc = if m.is_finite() { scale_of(m) } else { 1.0 };
            for k in path_lo..path_hi {
                self.vol_scale[k] = sc;
            }
        } else {
            let vol_scale = &mut self.vol_scale;
            let mut m = f64::INFINITY;
            for k in (path_lo..path_hi).rev() {
                let p = passage_area(area, amin, area_step, amin_step, k);
                if p < m {
                    m = p;
                }
                vol_scale[k] = scale_of(m);
            }
        }
    }

    /// Set target areas (and optionally total length) of a tube, reached at the end of the next block.
    pub fn set_tube_targets(&mut self, t: Tube, areas: &[f64], length: Option<f64>, min_areas: Option<&[f64]>) {
        for i in 0..t.n {
            let a = js_max(0.0, areas[i]);
            self.area_target[t.node(i)] = a;
            if self.dual_area {
                self.vol_area_target[t.node(i)] = a;
            }
            self.amin_target[t.node(i)] = match min_areas {
                Some(m) => js_max(0.0, js_min(a, m[i])),
                None => a,
            };
        }
        if let Some(length) = length {
            self.tube_length[t.index] = length;
            let d = length / t.n as f64;
            for i in 0..t.n {
                self.dx_target[t.node(i)] = d;
            }
        }
    }

    /// Set target total length of one tube without altering its areas (zero allocation).
    pub fn set_tube_length(&mut self, t: Tube, length: f64) {
        self.tube_length[t.index] = length;
        let d = length / t.n as f64;
        for i in 0..t.n {
            self.dx_target[t.node(i)] = d;
        }
    }

    pub fn set_node_area_target(&mut self, node: usize, area: f64) {
        self.area_target[node] = js_max(0.0, area);
        self.amin_target[node] = self.area_target[node];
        if self.dual_area {
            self.vol_area_target[node] = self.area_target[node];
        }
    }

    /// Override the single-area default after setting a tube or node target.
    pub fn set_node_vol_area(&mut self, node: usize, area: f64) {
        self.vol_area_target[node] = js_max(0.0, area);
    }

    pub(crate) fn node_vol_area(&self, node: usize) -> f64 {
        self.vol_area[node]
    }

    pub fn set_port_target(&mut self, branch: usize, area: f64) {
        self.port_area_target[branch] = js_max(0.0, area);
    }

    /// Glottal (or other port) duct length in cm. Read every sample; no allocation.
    pub fn set_port_length(&mut self, branch: usize, len: f64) {
        self.port_len[branch] = if len > 1e-4 { len } else { 1e-4 };
    }

    /// Current port duct length in cm.
    pub fn port_length(&self, branch: usize) -> f64 {
        self.port_len[branch]
    }

    /// Glottal (or other port) membranous slit width in cm. Read every sample; no allocation.
    pub fn set_port_slit(&mut self, branch: usize, width: f64) {
        self.port_slit[branch] = js_max(0.0, width);
    }

    /// Current port membranous slit width in cm.
    pub fn port_slit(&self, branch: usize) -> f64 {
        self.port_slit[branch]
    }

    /// Immediately set a port area (per-sample sources such as the glottis call this every sample).
    #[inline]
    pub fn set_port_area(&mut self, branch: usize, area: f64) {
        self.port_area[branch] = if area < 0.0 { 0.0 } else { area };
        self.port_area_target[branch] = self.port_area[branch];
        self.port_area_step[branch] = 0.0;
    }

    #[inline]
    pub fn set_fixed_pressure(&mut self, node: usize, p: f64) {
        self.p[node] = p;
    }

    /// Jump the geometry to the current targets immediately (initialisation; no dV/dt transient).
    pub fn snap_to_targets(&mut self) {
        for k in 0..self.n_nodes {
            self.area[k] = self.area_target[k];
            self.amin[k] = self.amin_target[k];
            self.dx[k] = self.dx_target[k];
            self.vol_area[k] = if self.dual_area { self.vol_area_target[k] } else { self.area[k] };
            self.vol_area_step[k] = 0.0;
            self.vol[k] = js_max(self.vol_area[k], self.min_node_area) * self.dx[k];
            self.inv_a[k] = 1.0 / js_max(self.area[k], 1e-6);
            self.area_step[k] = 0.0;
            self.amin_step[k] = 0.0;
            self.dx_step[k] = 0.0;
            self.geom_dirty[k] = 1;
        }
        for j in 0..self.n_branches {
            if self.b_kind[j] == KIND_PORT {
                self.port_area[j] = self.port_area_target[j];
                self.port_area_step[j] = 0.0;
            }
        }
    }

    /// Prepare per-sample linear ramps toward the targets over `samples` internal samples.
    pub fn begin_block(&mut self, samples: usize) {
        let inv = 1.0 / js_max(1.0, samples as f64);
        let mut max_p = 0.0;
        for k in 0..self.n_nodes {
            self.area_step[k] = (self.area_target[k] - self.area[k]) * inv;
            if self.dual_area {
                self.vol_area_step[k] = (self.vol_area_target[k] - self.vol_area[k]) * inv;
            }
            self.amin_step[k] = (self.amin_target[k] - self.amin[k]) * inv;
            self.dx_step[k] = (self.dx_target[k] - self.dx[k]) * inv;
            if !self.fixed[k] {
                let ap = self.p[k].abs();
                if ap > max_p {
                    max_p = ap;
                }
            }
        }
        // flush decayed state to zero (avoids denormal slowdowns in silent tails)
        if max_p < 1e-9 {
            let mut max_u = 0.0;
            for j in 0..self.n_branches {
                max_u = js_max(max_u, self.u[j].abs());
            }
            if max_u < 1e-9 {
                self.flush_state();
            }
        }
        for j in 0..self.n_branches {
            if self.b_kind[j] == KIND_PORT {
                self.port_area_step[j] = (self.port_area_target[j] - self.port_area[j]) * inv;
            }
        }
        self.flush_tiny();
    }

    /// How many of the states `flush_tiny` looks after are denormal (for tests: none should be).
    pub fn denormal_states(&self) -> usize {
        let per_node = [
            &self.p, &self.wall_v, &self.wall_y, &self.vol_src1, &self.vol_src2,
            &self.th_p, &self.th2_p, &self.muc_y, &self.muc_v, &self.vol_area,
            &self.vol_area_target, &self.vol_area_step, &self.node_raw_inj, &self.trapped_vol,
        ];
        let per_branch = [&self.u, &self.mom, &self.visc_hi_u, &self.rad_ul, &self.rad_u, &self.branch_k_sep];
        let arrays = per_node.iter().chain(per_branch.iter()).map(|a| a.iter().filter(|x| is_denormal(**x)).count()).sum::<usize>();
        let noise = self.noise.iter().map(|s| {
            [s.hp, s.lp1, s.lp2, s.lp3, s.lp4, s.vortex_env, s.energy_res, s.level]
                .iter().filter(|x| is_denormal(**x)).count()
        }).sum::<usize>();
        let sheen = [
            self.sheen_hp, self.sheen_lp1, self.sheen_lp2, self.sheen_lp3, self.sheen_lp4,
            self.sheen_vortex_env, self.asp_diss_env, self.asp_hp, self.asp_lp1, self.asp_lp2,
        ].iter().filter(|x| is_denormal(**x)).count();
        let rlc_d: usize = (0..3)
            .map(|s| {
                self.rlc_v[s].iter().filter(|x| is_denormal(**x)).count()
                    + self.rlc_y[s].iter().filter(|x| is_denormal(**x)).count()
            })
            .sum();
        arrays + noise + sheen + rlc_d + is_denormal(self.rad_prev_total) as usize + is_denormal(self.nose_lp) as usize + is_denormal(self.wall_rad_hp_lp) as usize
    }

    /// Zero whatever has decayed to nothing, each on its own. The flush above waits for the whole
    /// network to fall silent, but one part can die away while another sounds: a nasal tract shut
    /// off by the velum, a sealed cell, the wall-movement source once the mouth has stopped moving.
    /// Their states then shrink into the denormal range and stay there (a one-pole decay rounds a
    /// small enough denormal back to itself), and arithmetic on denormals is several times slower:
    /// measured, a block took four times as long after the velum had been lowered and raised.
    /// WebAssembly has no flush-to-zero mode, so it is done here, once a control block.
    fn flush_tiny(&mut self) {
        for k in 0..self.n_nodes {
            if !self.fixed[k] {
                tiny(&mut self.p[k]);
            }
            tiny(&mut self.wall_v[k]);
            tiny(&mut self.wall_y[k]);
            tiny(&mut self.vol_src1[k]);
            tiny(&mut self.vol_src2[k]);
            if self.dual_area {
                tiny(&mut self.vol_area[k]);
                tiny(&mut self.vol_area_target[k]);
                tiny(&mut self.vol_area_step[k]);
                tiny(&mut self.node_raw_inj[k]);
                tiny(&mut self.trapped_vol[k]);
            }
            tiny(&mut self.th_p[k]);
            tiny(&mut self.th2_p[k]);
            tiny(&mut self.muc_y[k]);
            tiny(&mut self.muc_v[k]);
            for s in 0..3 {
                tiny(&mut self.rlc_v[s][k]);
                tiny(&mut self.rlc_y[s][k]);
            }
        }
        for j in 0..self.n_branches {
            tiny(&mut self.u[j]);
            tiny(&mut self.mom[j]);
            tiny(&mut self.visc_hi_u[j]);
            tiny(&mut self.branch_k_sep[j]);
        }
        for r in 0..self.rad_ul.len() {
            tiny(&mut self.rad_ul[r]);
            tiny(&mut self.rad_u[r]);
        }
        tiny(&mut self.rad_prev_total);
        for s in self.noise.iter_mut() {
            tiny(&mut s.hp);
            tiny(&mut s.lp1);
            tiny(&mut s.lp2);
            tiny(&mut s.lp3);
            tiny(&mut s.lp4);
            tiny(&mut s.vortex_env);
            tiny(&mut s.energy_res);
            tiny(&mut s.level);
        }
        tiny(&mut self.sheen_hp);
        tiny(&mut self.sheen_lp1);
        tiny(&mut self.sheen_lp2);
        tiny(&mut self.sheen_lp3);
        tiny(&mut self.sheen_lp4);
        tiny(&mut self.sheen_vortex_env);
        tiny(&mut self.asp_diss_env);
        tiny(&mut self.asp_hp);
        tiny(&mut self.asp_lp1);
        tiny(&mut self.asp_lp2);
        tiny(&mut self.wall_rad_hp_lp);
        tiny(&mut self.nose_lp);
    }

    /// Consume each old jet at most once. Do not let an earlier moving jet take
    /// the exact match of a later stationary one (e.g. the two incisor sites).
    fn take_jet_state(&mut self, s: &NoiseSpec, pending: &[NoiseSpec]) -> Option<NoiseSource> {
        let same_band = |old: &NoiseSource, new: &NoiseSpec| {
            (old.highpass_hz >= 3000.0) == (new.highpass_hz >= 3000.0)
        };
        let exact = |old: &NoiseSource, new: &NoiseSpec| {
            old.src == new.src && old.fwd == new.fwd && same_band(old, new)
        };
        let index = self.noise.iter().position(|old| exact(old, s)).or_else(|| {
            self.noise.iter().position(|old| {
                same_band(old, s)
                    && (old.fwd == s.fwd || (old.src.abs_diff(s.src) <= 1 && old.fwd.abs_diff(s.fwd) <= 1))
                    && !pending.iter().any(|new| exact(old, new))
            })
        })?;
        Some(self.noise.swap_remove(index))
    }

    /// Replace the set of turbulence noise sources (called at control rate). Filter states of
    /// sources whose (src, fwd) pair persists are kept, to avoid clicks.
    pub fn set_noise_sources(&mut self, list: &[NoiseSpec]) {
        self.noise_next.clear();
        for (i, s) in list.iter().enumerate() {
            let prev = if self.jet_continuous {
                self.take_jet_state(s, &list[i + 1..])
            } else {
                self.noise.iter().find(|o| o.src == s.src && o.fwd == s.fwd).copied()
            };
            self.noise_next.push(NoiseSource {
                src: s.src,
                fwd: s.fwd,
                bwd: s.bwd,
                gain: s.gain,
                lowpass_hz: s.lowpass_hz,
                highpass_hz: s.highpass_hz,
                hp: prev.map_or(0.0, |p| p.hp),
                lp1: prev.map_or(0.0, |p| p.lp1),
                lp2: prev.map_or(0.0, |p| p.lp2),
                lp3: prev.map_or(0.0, |p| p.lp3),
                lp4: prev.map_or(0.0, |p| p.lp4),
                lp_coef: 1.0 - exp((-2.0 * PI * s.lowpass_hz) / self.fs),
                lp4_coef: 1.0 - exp((-2.0 * PI * js_min(s.lowpass_hz * 1.48, 0.44 * self.fs)) / self.fs),
                hp_coef: exp((-2.0 * PI * s.highpass_hz) / self.fs),
                vortex_env: prev.map_or(0.0, |p| p.vortex_env),
                vortex_dir: prev.map_or(1.0, |p| p.vortex_dir),
                energy_res: prev.map_or(0.0, |p| p.energy_res),
                level: 0.0,
            });
        }
        core::mem::swap(&mut self.noise, &mut self.noise_next);
    }

    fn flush_state(&mut self) {
        for k in 0..self.n_nodes {
            if !self.fixed[k] {
                self.p[k] = 0.0;
            }
            self.wall_v[k] = 0.0;
            if self.wall_y[k].abs() < 1e-12 {
                self.wall_y[k] = 0.0;
            }
            self.muc_v[k] = 0.0;
            if self.muc_y[k].abs() < 1e-12 {
                self.muc_y[k] = 0.0;
            }
        }
        self.u.fill(0.0);
        self.mom.fill(0.0);
        self.visc_hi_u.fill(0.0);
        self.sheen_vortex_env = 0.0;
        self.asp_diss_env = 0.0;
        for s in self.noise.iter_mut() {
            s.vortex_env = 0.0;
            s.energy_res = 0.0;
        }
        // The aperture's exterior flow can still be relaxing after the
        // interior is silent. Keep the physical tail across block boundaries.
        if !self.rad_align {
            self.rad_ul.fill(0.0);
        }
    }

    pub fn noise_sources(&self) -> &[NoiseSource] {
        &self.noise
    }

    /// Pass 1. Finish every ramp before consulting any neighbouring passage.
    fn advance_dual_geometry(&mut self) {
        for k in 0..self.n_nodes {
            let da = self.area_step[k];
            let dam = self.amin_step[k];
            let dv = self.vol_area_step[k];
            let ddx = self.dx_step[k];
            if da != 0.0 || dam != 0.0 || dv != 0.0 || ddx != 0.0 || self.geom_dirty[k] != 0 {
                self.geom_dirty[k] = 0;
                self.node_changed[k] = 1;
                let a = js_max(0.0, self.area[k] + da);
                let am = js_min(a, js_max(0.0, self.amin[k] + dam));
                let d = self.dx[k] + ddx;
                self.area[k] = a;
                self.amin[k] = am;
                self.dx[k] = d;
                let ia = 1.0 / js_max(a, 1e-6);
                let sa = sqrt(a);
                self.inv_a[k] = ia;
                self.inv_amin[k] = 1.0 / js_max(am, 1e-6);
                self.sqrt_a[k] = sa;
                self.half_l[k] = d * ia;
                self.half_r[k] = self.wall_perim[k] * d * sa * ia * ia * self.visc_f[k];

                self.vol_area[k] = js_max(0.0, self.vol_area[k] + dv);
                let va = js_max(self.vol_area[k], self.min_node_area);
                let v = va * d;
                self.wall_surface[k] = self.wall_perim[k] * sqrt(va) * d;
                self.node_c[k] = v / RHO_C2;
                self.node_t_over_c[k] = self.t / self.node_c[k];
                self.node_raw_inj[k] = -(v - self.vol[k]) * self.inv_t * self.vol_scale[k];
                self.vol[k] = v;
            } else {
                self.node_changed[k] = 0;
                self.node_raw_inj[k] = 0.0;
            }
            self.inv_lsum[k] = 0.0;
            self.flow_sum[k] = self.ext_flow[k];
            self.ext_flow[k] = 0.0;
        }
    }

    /// Pass 2. Split displaced flow on the final geometry. Compression stores
    /// positive cm³, expansion negative. At unit gate, ΔV + Δtrapped + Σspill·dt = 0.
    fn redistribute_dual_volume(&mut self) {
        let sq = self.squeeze_area;
        let release_frac = js_min(1.0, self.t / 0.0005);
        let max_release = (0.5 * f64::MAX) * self.t;
        let mut donors = 0;
        for k in 0..self.n_nodes {
            let raw = self.node_raw_inj[k];
            let trapped = self.trapped_vol[k];
            if raw == 0.0 && trapped == 0.0 {
                continue;
            }
            let rel = clamp(trapped * release_frac, -max_release, max_release);
            let ae = js_min(self.area[k], self.amin[k]);
            if ae >= sq {
                self.spill[k] = raw + rel * self.inv_t;
                self.trapped_vol[k] -= rel;
                continue;
            }
            let tt = ae / sq;
            let keep = tt * tt * (3.0 - 2.0 * tt);
            self.spill[k] = raw * keep;
            let sp = raw * (1.0 - keep);
            let mut open = 0;
            for &m in &self.nbr_list[self.nbr_start[k]..self.nbr_start[k + 1]] {
                if js_min(self.area[m], self.amin[m]) >= sq {
                    open += 1;
                }
            }
            if open == 0 {
                self.trapped_vol[k] += sp * self.t;
            } else {
                self.trapped_vol[k] -= rel;
                self.spill_donors[donors] = (k, (sp + rel * self.inv_t) / open as f64);
                donors += 1;
            }
        }
        // Even rounding at multi-donor junctions must be independent of node
        // numbering. Sort just the active shares in place, without a heap buffer.
        let shares = &mut self.spill_donors[..donors];
        shares.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        for &(k, share) in shares.iter() {
            for &m in &self.nbr_list[self.nbr_start[k]..self.nbr_start[k + 1]] {
                if js_min(self.area[m], self.amin[m]) >= sq {
                    self.spill[m] += share;
                }
            }
        }
    }

    // ---------------------------------------------------------------- per-sample step

    /// Advance one internal sample. Returns radiated pressure (arbitrary units ∝ dU_rad/dt).
    pub fn step(&mut self) -> f64 {
        let n = self.n_nodes;
        let nb = self.n_branches;
        let t = self.t;
        let inv_t = self.inv_t;
        let min_a = self.min_node_area;

        // 1) geometry ramps and the moving-wall volume source. The raw −dV/dt of each node is first
        //    split between the node and its open neighbours (a nearly closed cell cannot hold the air
        //    its walls displace), THEN each node's total injection is low-passed: dV/dt is piecewise
        //    constant across control blocks and the split switches as cells close, and the output is a
        //    derivative of flow, so unfiltered steps would radiate as clicks. Linear filtering after
        //    the split keeps mass conserved.
        let sq = self.squeeze_area;
        let vol_on = self.enable_volume_source;
        if min_a != self.cached_min_a {
            self.cached_min_a = min_a;
            self.sqrt_min_a = sqrt(min_a);
            self.geom_dirty.fill(1);
        }
        let sqrt_min_a = self.sqrt_min_a;
        if vol_on {
            self.spill.fill(0.0);
            if self.vol_gate_mode != 0 {
                self.refresh_volume_gate();
            }
        }
        if self.dual_area {
            self.advance_dual_geometry();
            if vol_on {
                self.redistribute_dual_volume();
            }
        } else {
            let area = &mut self.area[..n];
            let area_step = &self.area_step[..n];
            let amin = &mut self.amin[..n];
            let amin_step = &self.amin_step[..n];
            let dx = &mut self.dx[..n];
            let dx_step = &self.dx_step[..n];
            let inv_a = &mut self.inv_a[..n];
            let inv_amin = &mut self.inv_amin[..n];
            let sqrt_a = &mut self.sqrt_a[..n];
            let half_l = &mut self.half_l[..n];
            let half_r = &mut self.half_r[..n];
            let wall_perim = &self.wall_perim[..n];
            let wall_surface = &mut self.wall_surface[..n];
            let visc_f = &self.visc_f[..n];
            let vol = &mut self.vol[..n];
            let vol_scale = &self.vol_scale[..n];
            let inv_lsum = &mut self.inv_lsum[..n];
            let flow_sum = &mut self.flow_sum[..n];
            let ext_flow = &mut self.ext_flow[..n];
            let geom_dirty = &mut self.geom_dirty[..n];
            let node_changed = &mut self.node_changed[..n];
            let node_c = &mut self.node_c[..n];
            let node_t_over_c = &mut self.node_t_over_c[..n];
            let inj = &mut self.spill[..n]; // the per-node raw injection accumulator
            for k in 0..n {
                let da = area_step[k];
                let dam = amin_step[k];
                let ddx = dx_step[k];
                if da != 0.0 || dam != 0.0 || ddx != 0.0 || geom_dirty[k] != 0 {
                    geom_dirty[k] = 0;
                    node_changed[k] = 1;
                    let mut a = area[k] + da;
                    if a < 0.0 {
                        a = 0.0;
                    }
                    area[k] = a;
                    let mut am = amin[k] + dam;
                    if am < 0.0 {
                        am = 0.0;
                    }
                    let amk = if am > a { a } else { am };
                    amin[k] = amk;
                    let d = dx[k] + ddx;
                    dx[k] = d;
                    let ia = 1.0 / (if a > 1e-6 { a } else { 1e-6 });
                    inv_a[k] = ia;
                    inv_amin[k] = 1.0 / (if amk > 1e-6 { amk } else { 1e-6 });
                    let sa = sqrt(a);
                    sqrt_a[k] = sa;
                    let sa_floor = if a > min_a { sa } else { sqrt_min_a };
                    wall_surface[k] = wall_perim[k] * sa_floor * d;
                    half_l[k] = d * ia;
                    half_r[k] = wall_perim[k] * d * sa * ia * ia * visc_f[k];
                    let v = (if a > min_a { a } else { min_a }) * d;
                    if vol_on {
                        let mut raw = -(v - vol[k]) * inv_t;
                        let g = vol_scale[k];
                        if g != 1.0 {
                            raw *= g;
                        }
                        let ae = if amk < a { amk } else { a };
                        if raw != 0.0 && ae < sq {
                            let tt = ae / sq;
                            let keep = tt * tt * (3.0 - 2.0 * tt);
                            inj[k] += raw * keep;
                            let sp = raw * (1.0 - keep);
                            let (s0, s1) = (self.nbr_start[k], self.nbr_start[k + 1]);
                            let mut n_open = 0usize;
                            for e in s0..s1 {
                                let m = self.nbr_list[e];
                                if js_min(area[m], amin[m]) >= sq || self.amin_target[m] >= sq {
                                    n_open += 1;
                                }
                            }
                            if n_open > 0 {
                                let share = sp / n_open as f64;
                                for e in s0..s1 {
                                    let m = self.nbr_list[e];
                                    if js_min(area[m], amin[m]) >= sq || self.amin_target[m] >= sq {
                                        inj[m] += share;
                                    }
                                }
                            }
                        } else {
                            inj[k] += raw;
                        }
                    }
                    vol[k] = v;
                    let ck = v / RHO_C2;
                    node_c[k] = ck;
                    node_t_over_c[k] = t / ck;
                } else {
                    node_changed[k] = 0;
                }
                inv_lsum[k] = 0.0;
                flow_sum[k] = ext_flow[k];
                ext_flow[k] = 0.0;
            }
        }
        if vol_on {
            let c = self.vol_lp_coef;
            let spill = &self.spill[..n];
            let vol_src1 = &mut self.vol_src1[..n];
            let vol_src2 = &mut self.vol_src2[..n];
            let flow_sum = &mut self.flow_sum[..n];
            for k in 0..n {
                let s1 = vol_src1[k] + c * (spill[k] - vol_src1[k]);
                vol_src1[k] = s1;
                let s2 = vol_src2[k] + c * (s1 - vol_src2[k]);
                vol_src2[k] = s2;
                flow_sum[k] += s2;
            }
        }

        // 2) turbulence noise → series pressure sources
        self.psrc.fill(0.0);
        if !self.noise.is_empty() {
            self.compute_noise();
        }
        self.inject_sheen();

        // 3) branches
        let mut visc_changed = false;
        if self.viscous_omega != self.cached_visc_omega || self.viscous_scale != self.cached_visc_scale {
            self.cached_visc_omega = self.viscous_omega;
            self.cached_visc_scale = self.viscous_scale;
            self.cached_visc = sqrt((RHO * MU * self.viscous_omega) / 2.0) * self.viscous_scale;
            visc_changed = true;
        }
        let visc = self.cached_visc;
        let two_sqrt_pi = self.two_sqrt_pi;
        let closed = self.closed_area;
        if closed != self.cached_closed {
            self.cached_closed = closed;
            visc_changed = true;
        }
        let half_rho = 0.5 * RHO;
        let enable_energy_safe = self.energy_safe;
        let symmetric = self.symmetric_kinetic;
        let track_separation = self.dual_area || self.jet_continuous;
        if track_separation {
            self.branch_k_sep.fill(0.0); // includes inactive and closed branches
        }
        {
            let area = &self.area[..n];
            let amin = &self.amin[..n];
            let inv_a = &self.inv_a[..n];
            let inv_amin = &self.inv_amin[..n];
            let half_l = &self.half_l[..n];
            let half_r = &self.half_r[..n];
            let node_changed = &self.node_changed[..n];
            let is_j = &self.is_junction[..n];
            let p = &self.p[..n];
            let fixed = &self.fixed[..n];
            let flow_sum = &mut self.flow_sum[..n];
            let inv_lsum = &mut self.inv_lsum[..n];
            let closed_port_fix = self.closed_port_fix;
            let (b_a, b_b, b_kind, b_act) = (&self.b_a[..nb], &self.b_b[..nb], &self.b_kind[..nb], &self.branch_active[..nb]);
            let (u_arr, mom, l_prev, psrc) = (&mut self.u[..nb], &mut self.mom[..nb], &mut self.l_prev[..nb], &self.psrc[..nb]);
            let branch_area = &mut self.branch_area[..nb];
            let port_area = &mut self.port_area[..nb];
            let (port_area_step, port_len, port_half, port_slit, port_extra_r, port_kin, port_kex) = (&self.port_area_step[..nb], &self.port_len[..nb], &self.port_half[..nb], &self.port_slit[..nb], &self.port_extra_r[..nb], &self.port_kin[..nb], &self.port_kex[..nb]);
            let (br_dirty, ser_open, ser_aeff) = (&mut self.br_dirty[..nb], &mut self.ser_open[..nb], &mut self.ser_aeff[..nb]);
            let (ser_l, ser_r, ser_kf, ser_kb) = (&mut self.ser_l[..nb], &mut self.ser_r[..nb], &mut self.ser_kf[..nb], &mut self.ser_kb[..nb]);
            let visc_hi_scale = self.visc_hi_scale;
            let visc_hi_alpha = self.visc_hi_alpha;
            let visc_hi_on = visc_hi_scale > 0.0;
            let visc_hi_u = &mut self.visc_hi_u[..nb];
            for j in 0..nb {
                if !b_act[j] {
                    u_arr[j] = 0.0;
                    mom[j] = 0.0;
                    branch_area[j] = 0.0;
                    if visc_hi_on {
                        visc_hi_u[j] = 0.0;
                    }
                    continue;
                }
                let a = b_a[j];
                let b = b_b[j];
                let l: f64;
                let r: f64;
                let mut kf: f64;
                let mut kb: f64;
                let a_eff: f64;
                if b_kind[j] == KIND_SERIES {
                    if visc_changed || (node_changed[a] | node_changed[b] | br_dirty[j]) != 0 {
                        br_dirty[j] = 0;
                        let aa = area[a];
                        let ab = area[b];
                        let ma = amin[a];
                        let mb = amin[b];
                        a_eff = if ma < mb { ma } else { mb };
                        ser_aeff[j] = a_eff;
                        if (if aa < ab { aa } else { ab }) < closed || a_eff < closed {
                            ser_open[j] = 0;
                            u_arr[j] = 0.0;
                            mom[j] = 0.0;
                            branch_area[j] = a_eff;
                            if visc_hi_on {
                                visc_hi_u[j] = 0.0;
                            }
                            continue;
                        }
                        ser_open[j] = 1;
                        let ia = inv_a[a];
                        let ib = inv_a[b];
                        l = half_rho * (half_l[a] + half_l[b]);
                        r = 0.5 * visc * (half_r[a] + half_r[b]);
                        let ima = inv_amin[a];
                        let imb = inv_amin[b];
                        let ef = ima - ib;
                        let eb = imb - ia;
                        kf = if ef > 0.0 { half_rho * ef * ef } else { 0.0 };
                        kb = if eb > 0.0 { half_rho * eb * eb } else { 0.0 };
                        let cf = imb - ia;
                        let cb = ima - ib;
                        if cf > 0.0 {
                            kf += 0.1 * half_rho * cf * cf;
                        }
                        if cb > 0.0 {
                            kb += 0.1 * half_rho * cb * cb;
                        }
                        ser_l[j] = l;
                        ser_r[j] = r;
                        ser_kf[j] = kf;
                        ser_kb[j] = kb;
                    } else if ser_open[j] == 0 {
                        u_arr[j] = 0.0;
                        mom[j] = 0.0;
                        branch_area[j] = ser_aeff[j];
                        if visc_hi_on {
                            visc_hi_u[j] = 0.0;
                        }
                        continue;
                    } else {
                        a_eff = ser_aeff[j];
                        l = ser_l[j];
                        r = ser_r[j];
                        kf = ser_kf[j];
                        kb = ser_kb[j];
                    }
                } else {
                    port_area[j] += port_area_step[j];
                    let mut ap = port_area[j];
                    if ap < 0.0 {
                        port_area[j] = 0.0;
                        ap = 0.0;
                    }
                    a_eff = ap;
                    if ap < closed {
                        u_arr[j] = 0.0;
                        mom[j] = 0.0;
                        branch_area[j] = ap;
                        continue;
                    }
                    if closed_port_fix
                        && ((!fixed[a] && (area[a] < closed || amin[a] < closed))
                            || (!fixed[b] && (area[b] < closed || amin[b] < closed)))
                    {
                        u_arr[j] = 0.0;
                        mom[j] = 0.0;
                        branch_area[j] = ap;
                        continue;
                    }
                    let ip = 1.0 / ap;
                    let len = port_len[j];
                    let mut ll = RHO * len * ip;
                    if port_half[j] {
                        ll += half_rho * (half_l[a] + half_l[b]);
                    }
                    l = ll;
                    let w = port_slit[j];
                    let mut rr = if w > 0.0 { (12.0 * MU * len * w * w) * ip * ip * ip } else { visc * two_sqrt_pi * len * sqrt(ap) * ip * ip };
                    rr += port_extra_r[j];
                    r = rr;
                    // kinetic: entrance (contraction) + exit (jet expansion into the downstream node)
                    let ex_f = ip - inv_a[b]; // flow a→b exits into b
                    let ex_b = ip - inv_a[a]; // flow b→a exits into a
                    let kin = port_kin[j] * half_rho * ip * ip;
                    kf = kin + port_kex[j] * half_rho * (if ex_f > 0.0 { ex_f * ex_f } else { 0.0 });
                    kb = kin + port_kex[j] * half_rho * (if ex_b > 0.0 { ex_b * ex_b } else { 0.0 });
                }
                branch_area[j] = a_eff;
                // energy-safe momentum transfer when the inertance changes: closing (L↑) conserves
                // momentum (flow drops), opening (L↓) conserves flow — never injects kinetic energy
                if symmetric {
                    let km = if kf > kb { kf } else { kb };
                    kf = km;
                    kb = km;
                }
                let lp = l_prev[j];
                let m0 = if enable_energy_safe && l < lp { l * u_arr[j] } else { mom[j] };
                let mut c = p[a] - p[b] + psrc[j] + m0 * inv_t;
                let mut bq = l * inv_t + r;
                let series_vh = visc_hi_on && b_kind[j] == KIND_SERIES;
                if series_vh {
                    let r_hf = visc_hi_scale * r * (1.0 - visc_hi_alpha);
                    c += r_hf * visc_hi_u[j];
                    bq += r_hf;
                }
                let u = if c >= 0.0 {
                    if kf > 0.0 { (2.0 * c) / (bq + sqrt(bq * bq + 4.0 * kf * c)) } else { c / bq }
                } else if kb > 0.0 {
                    (2.0 * c) / (bq + sqrt(bq * bq - 4.0 * kb * c))
                } else {
                    c / bq
                };
                u_arr[j] = u;
                if track_separation {
                    self.branch_k_sep[j] = if u >= 0.0 { kf } else { kb };
                }
                if series_vh {
                    visc_hi_u[j] += visc_hi_alpha * (u - visc_hi_u[j]);
                }
                mom[j] = l * u;
                l_prev[j] = l;
                flow_sum[a] -= u;
                flow_sum[b] += u;
                if is_j[a] | is_j[b] {
                    let il = 1.0 / l;
                    inv_lsum[a] += il;
                    inv_lsum[b] += il;
                }
            }
        }

        // 4) walls (velocity at half step from p(n), displacement integrates)
        let mut wall_rad_sum = 0.0;
        {
            let wall_nodes = &self.wall_nodes;
            let wall_num_v = &self.wall_num_v[..n];
            let wall_den = &self.wall_den[..n];
            let wall_k = &self.wall_k[..n];
            let wall_surface = &self.wall_surface[..n];
            let wall_rad = &self.wall_rad[..n];
            let wall_v = &mut self.wall_v[..n];
            let wall_y = &mut self.wall_y[..n];
            let wall_u = &mut self.wall_u[..n];
            let p = &self.p[..n];
            let flow_sum = &mut self.flow_sum[..n];
            for &k in wall_nodes {
                let v = (wall_num_v[k] * wall_v[k] + p[k] - wall_k[k] * wall_y[k]) / wall_den[k];
                wall_v[k] = v;
                wall_y[k] += t * v;
                let uw = wall_surface[k] * v;
                wall_u[k] = uw;
                flow_sum[k] -= uw;
                if !self.rad_align {
                    wall_rad_sum += uw * wall_rad[k];
                }
            }
        }

        // Non-radiated secondary pharyngeal mucosal resonator (damps 500–1000 Hz F1 boom).
        if self.muc_on && !self.muc_nodes.is_empty() {
            let m = self.muc_m;
            let r = self.muc_r;
            let kk = self.muc_k;
            let den = m * inv_t + 0.5 * r;
            let num_v = m * inv_t - 0.5 * r;
            let muc_nodes = &self.muc_nodes;
            let muc_weight = &self.muc_weight[..n];
            let muc_v = &mut self.muc_v[..n];
            let muc_y = &mut self.muc_y[..n];
            let p = &self.p[..n];
            let wall_surface = &self.wall_surface[..n];
            let flow_sum = &mut self.flow_sum[..n];
            for &k in muc_nodes {
                let w = muc_weight[k];
                let v = (num_v * muc_v[k] + p[k] - kk * muc_y[k]) / den;
                muc_v[k] = v;
                muc_y[k] += t * v;
                let uw = wall_surface[k] * v * w;
                flow_sum[k] -= uw;
            }
        }

        // 5) nodes (radiation loads handled semi-implicitly)
        let t2 = t * t;
        let mut rad_total = if self.rad_align { 0.0 } else { self.wall_radiated(wall_rad_sum) };
        let mut rad_direct = 0.0;
        let cl = self.closed_area;
        let rlc_g = self.rlc_g;
        let rlc_cv = self.rlc_cv;
        let rlc_active = [
            self.rlc_on[0] && self.rlc_scale[0] > 1e-6,
            self.rlc_on[1] && self.rlc_scale[1] > 1e-6,
            self.rlc_on[2] && self.rlc_scale[2] > 1e-6,
        ];
        let rlc_any = rlc_active[0] || rlc_active[1] || rlc_active[2];
        for k in 0..n {
            if self.fixed[k] {
                continue;
            }
            // sealed if the cell itself, or its narrowest point, is closed (then all its series
            // branches are closed too, and compressing its remaining volume would trap pressure)
            if self.area[k] < cl || self.amin[k] < cl {
                if rlc_any {
                    let mask = self.rlc_node_mask[k];
                    if mask != 0 {
                        for s in 0..3 {
                            if (mask & (1u8 << s)) != 0 && rlc_active[s] {
                                self.rlc_v[s][k] *= 0.96;
                                self.rlc_y[s][k] *= 0.96;
                            }
                        }
                    }
                }
                let rr = self.rad_of[k];
                if rr >= 0 {
                    // sealed aperture: its outer face is the atmosphere, so it relaxes to 0 (tracking the
                    // pressurised cavity behind would discharge as a radiated spike on reopening)
                    self.p[k] *= 0.98;
                } else {
                    // sealed interior cell (tissue contact): no air of its own; follow open neighbours
                    let mut sum = 0.0;
                    let mut cnt = 0usize;
                    for e in self.nbr_start[k]..self.nbr_start[k + 1] {
                        let m = self.nbr_list[e];
                        if self.area[m] >= cl && self.amin[m] >= cl {
                            sum += self.p[m];
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        self.p[k] += 0.02 * (sum / cnt as f64 - self.p[k]);
                    }
                }
                if rr >= 0 {
                    let idx = rr as usize;
                    // sealed aperture: let the radiated flow die away smoothly (no derivative step)
                    let ul_old = self.rad_ul[idx];
                    self.rad_ul[idx] = ul_old * if self.rad_align { self.rad_closed_decay } else { 0.995 };
                    self.rad_u[idx] = self.rad_ul[idx];
                    let flow = self.rad_ul[idx];
                    if (self.flanagan_rad_out || self.rad_align) && rr == self.lip_rad {
                        rad_direct += (flow - ul_old) * inv_t;
                    } else {
                        rad_total += self.nasal_radiated(rr, flow);
                    }
                }
                continue;
            }
            let mut c = self.node_c[k];
            let mut c_clamped = false;
            // junction stability: local breathing mode ω² ≈ ΣL⁻¹/C must satisfy T²ω² ≤ 2.4
            if self.is_junction[k] && self.enable_junction_floor {
                let c_min = (t2 * self.inv_lsum[k]) / 2.4;
                if c < c_min {
                    c = c_min;
                    c_clamped = true;
                }
            }
            let r = self.rad_of[k];
            let th_active = self.th_g > 0.0 && self.th_node[k];
            let th2_active = self.th2_g > 0.0 && self.th_node[k];
            if r < 0 && !th_active && !th2_active && (!rlc_any || self.rlc_node_mask[k] == 0) {
                self.p[k] += (if c_clamped { t / c } else { self.node_t_over_c[k] }) * self.flow_sum[k];
                continue;
            }
            let sa_th = if th_active || th2_active {
                self.wall_surface[k]
            } else {
                0.0
            };
            let g_th = if th_active { self.th_g * sa_th * (1.0 - self.th_alpha) } else { 0.0 };
            let g_th2 = if th2_active { self.th2_g * sa_th * (1.0 - self.th2_alpha) } else { 0.0 };
            let mut g_rlc_tot = 0.0;
            let mut i_eq_tot = 0.0;
            let mut sk_slot = [0.0f64; 3];
            let mut veq_slot = [0.0f64; 3];
            let rlc_mask = self.rlc_node_mask[k];
            if rlc_any && rlc_mask != 0 {
                let p_old_k = self.p[k];
                let vol_w = self.vol[k];
                let gate = smoothstep(self.rlc_area_lo, self.rlc_area_hi, self.area[k]);
                for s in 0..3 {
                    if (rlc_mask & (1u8 << s)) == 0 || !rlc_active[s] {
                        continue;
                    }
                    let g_i = rlc_g[s];
                    let w = self.rlc_w[s][k];
                    let sc = vol_w * w * self.rlc_scale[s] * if self.rlc_area_gated[s] { gate } else { 1.0 };
                    if sc <= 0.0 {
                        self.rlc_v[s][k] *= 0.96;
                        self.rlc_y[s][k] *= 0.96;
                        continue;
                    }
                    let v_eq = g_i * (p_old_k - rlc_cv[s] * self.rlc_v[s][k] - 2.0 * self.rlc_k[s] * self.rlc_y[s][k]);
                    sk_slot[s] = sc;
                    veq_slot[s] = v_eq;
                    g_rlc_tot += sc * g_i;
                    i_eq_tot += sc * v_eq;
                }
            }
            if r < 0 {
                if th_active || th2_active || g_rlc_tot > 0.0 {
                    let ci = c * inv_t;
                    let th_num = (if th_active { g_th * self.th_p[k] } else { 0.0 })
                        + (if th2_active { g_th2 * self.th2_p[k] } else { 0.0 });
                    let p_new = (ci * self.p[k] + self.flow_sum[k] + th_num - i_eq_tot) / (ci + g_th + g_th2 + g_rlc_tot);
                    self.p[k] = p_new;
                    if th_active {
                        self.th_p[k] += self.th_alpha * (p_new - self.th_p[k]);
                    }
                    if th2_active {
                        self.th2_p[k] += self.th2_alpha * (p_new - self.th2_p[k]);
                    }
                } else {
                    self.p[k] += (t / c) * self.flow_sum[k];
                }
            } else {
                let rad_i = r;
                let r = r as usize;
                let mut a = if self.area[k] > 1e-4 { self.area[k] } else { 1e-4 };
                if rad_i == self.lip_rad && self.lip_rad_scale != 1.0 {
                    a *= self.lip_rad_scale;
                    if a < 1e-4 {
                        a = 1e-4;
                    }
                }
                if rad_i == self.nose_rad && self.nose_rad_scale != 1.0 {
                    a *= self.nose_rad_scale;
                    if a < 1e-4 {
                        a = 1e-4;
                    }
                }
                let mut lr = (8.0 * RHO) / (3.0 * PI * sqrt(PI * a));
                if rad_i == self.lip_rad && self.lip_rad_baffle != 1.0 {
                    lr *= self.lip_rad_baffle;
                }
                let rr = (128.0 * RHO * C_SOUND) / (9.0 * PI * PI * a);
                let p_old = self.p[k];
                // energy-safe: when the radiation inertance grows (aperture closing) conserve momentum
                let lp = self.rad_l_prev[r];
                let ul_raw_prev = self.rad_ul[r];
                let mut ul_prev = ul_raw_prev;
                if lp > 0.0 && lr > lp {
                    ul_prev *= lp / lr;
                }
                self.rad_l_prev[r] = lr;
                // Crank–Nicolson coupling of the node and its parallel R–L load (A-stable, energy-
                // conserving for the reactive part): Lr ∝ A^-½ against C ∝ A makes the explicit form
                // unstable at small apertures. U_L lives at integer steps; the node sees its mean.
                let h = t / (2.0 * lr);
                let g = 0.5 / rr;
                let p_new = if th_active || th2_active || g_rlc_tot > 0.0 {
                    let th_num = (if th_active { g_th * self.th_p[k] } else { 0.0 })
                        + (if th2_active { g_th2 * self.th2_p[k] } else { 0.0 });
                    (p_old * (c * inv_t - 0.5 * h - g) + self.flow_sum[k] - ul_prev + th_num - i_eq_tot) / (c * inv_t + 0.5 * h + g + g_th + g_th2 + g_rlc_tot)
                } else {
                    (p_old * (c * inv_t - 0.5 * h - g) + self.flow_sum[k] - ul_prev) / (c * inv_t + 0.5 * h + g)
                };
                self.p[k] = p_new;
                if th_active {
                    self.th_p[k] += self.th_alpha * (p_new - self.th_p[k]);
                }
                if th2_active {
                    self.th2_p[k] += self.th2_alpha * (p_new - self.th2_p[k]);
                }
                let ul = ul_prev + h * (p_old + p_new);
                self.rad_ul[r] = ul;
                // The load used its midpoint flow. For aligned radiation take
                // both parallel components at n+1 before the single difference.
                let ur = if self.rad_align {
                    ul + p_new / rr
                } else {
                    0.5 * (ul_prev + ul) + g * (p_new + p_old)
                };
                self.rad_u[r] = ur;
                if self.rad_align && rad_i == self.lip_rad {
                    rad_direct += (ul - ul_raw_prev) * inv_t;
                } else if self.flanagan_rad_out && rad_i == self.lip_rad {
                    let du_old = (0.5 * (p_old + p_new)) / lr;
                    if self.lip_rad_fix > 0.0 {
                        let du_cons = (ul - ul_raw_prev) * inv_t;
                        rad_direct += du_old + self.lip_rad_fix * (du_cons - du_old);
                    } else {
                        rad_direct += du_old;
                    }
                } else {
                    rad_total += self.nasal_radiated(rad_i, ur);
                }
            }
            if g_rlc_tot > 0.0 {
                let p_new_k = self.p[k];
                for s in 0..3 {
                    if sk_slot[s] > 0.0 {
                        let v_old = self.rlc_v[s][k];
                        let v_new = rlc_g[s] * p_new_k + veq_slot[s];
                        self.rlc_y[s][k] += 0.5 * t * (v_new + v_old);
                        self.rlc_v[s][k] = v_new;
                    }
                }
            }
        }
        if self.rad_align {
            let wall_flow = self.wall_flow_at_endpoint();
            rad_total += self.wall_radiated(wall_flow);
        }
        // Keep flow, never a derivative, in the history. The direct lip term
        // already spans [n, n+1] and must bypass this difference.
        let rad_total_deriv = (rad_total - self.rad_prev_total) * inv_t;
        let out = rad_total_deriv + rad_direct;
        self.rad_prev_total = rad_total;
        self.out = out;
        out
    }

    /// Advance once per sample, even when both aspiration bands are active.
    #[inline]
    fn aspiration_gate(&mut self, sqrt_diss: f64, legacy: f64) -> f64 {
        let target = clamp(sqrt_diss, 0.0, 1.6 * 1400.0);
        let coef = if target > self.asp_diss_env { self.asp_diss_att_coef } else { self.asp_diss_rel_coef };
        self.asp_diss_env += coef * (target - self.asp_diss_env);
        let diss_gate = smoothstep(0.12, 0.95, self.asp_diss_env / 1400.0);
        let mixed = legacy + self.v6_asp_diss * (diss_gate - legacy);
        // Above unity the blend extrapolates. Keep the gate nonnegative and ease toward 1.4.
        if mixed > 1.0 {
            let excess = mixed - 1.0;
            1.0 + 0.4 * excess / (0.4 + excess)
        } else {
            js_max(0.0, mixed)
        }
    }

    /// Mid-band noise on the epilarynx. Spoken jet noise follows the flow,
    /// while the legacy source favours the closed phase. Its own generator
    /// leaves the turbulence sequence unchanged at zero gain.
    fn inject_sheen(&mut self) {
        if !(self.sheen_gain > 0.0 || self.sheen_open_gain > 0.0 || self.asp_low_gain > 0.0) || self.sheen_fwd < 0 || self.sheen_glottis < 0 {
            return;
        }
        // Before the branch solve, port_area is already the next opening.
        // Pair the jet's flow with the area that produced it, as in compute_noise.
        let glottis = self.sheen_glottis as usize;
        let area = if self.flanagan_rad_out { self.branch_area[glottis] } else { self.port_area[glottis] };
        let scale = self.sqrt_fs_96k;
        let sheen = self.sheen_gain > 0.0 || self.sheen_open_gain > 0.0;
        let aspiration = self.sheen_open_gain > 0.0 || self.asp_low_gain > 0.0;
        let use_diss = aspiration && self.v6_asp_diss > 0.0;
        let sqrt_diss = if use_diss || (sheen && self.jet_vortex > 0.0) {
            let dp_g = self.p[self.b_a[glottis]] - self.p[self.b_b[glottis]];
            let p_diss = js_max(0.0, dp_g * self.u[glottis]);
            sqrt(p_diss)
        } else {
            0.0
        };
        let (open, flow_w) = if aspiration {
            let open = smoothstep(0.008, 0.055, area);
            let flow_w = smoothstep(15.0, 140.0, self.u[glottis].abs());
            if use_diss {
                (self.aspiration_gate(sqrt_diss, open * flow_w), 1.0)
            } else {
                // Keep gain * open * flow_w left-associated on the legacy path.
                (open, flow_w)
            }
        } else {
            (0.0, 0.0)
        };
        if sheen {
            let mut gate = if self.flanagan_rad_out {
                // Physical pitch-synchronous glottal-jet shear aspiration (Re^2 ∝ (|U|/√A)^2):
                // peaks during high-velocity open & closing phases instead of filling the closed-phase valley.
                let u_abs = self.u[glottis].abs();
                let re_proxy = u_abs / sqrt(js_max(area, 0.006));
                let jet = smoothstep(140.0, 820.0, re_proxy);
                0.06 + 1.25 * jet * jet
            } else {
                let closed = 1.0 - smoothstep(0.004, 0.030, area);
                // A small open-phase floor fills the gaps between harmonics; the closed phase carries the rest.
                0.20 + 0.80 * closed
            };
            if self.jet_vortex > 0.0 {
                let p_gate = smoothstep(250.0, 1600.0, sqrt_diss);
                let target_g = 0.04 + 1.30 * p_gate * p_gate;
                let coef = if target_g > self.sheen_vortex_env { self.jet_att_coef } else { self.jet_rel_coef };
                self.sheen_vortex_env += coef * (target_g - self.sheen_vortex_env);
                gate = gate + self.jet_vortex * (self.sheen_vortex_env - gate);
            }
            let w = self.sheen_rng.bipolar() * 1.732;
            self.sheen_hp += (1.0 - self.sheen_hp_coef) * (w - self.sheen_hp);
            let hp_out = w - self.sheen_hp;
            let sheen_filt = if self.flanagan_rad_out {
                let c = self.sheen_lp4_coef;
                self.sheen_lp1 += c * (hp_out - self.sheen_lp1);
                self.sheen_lp2 += c * (self.sheen_lp1 - self.sheen_lp2);
                self.sheen_lp3 += c * (self.sheen_lp2 - self.sheen_lp3);
                self.sheen_lp4 += c * (self.sheen_lp3 - self.sheen_lp4);
                self.sheen_lp4
            } else {
                self.sheen_lp1 += self.sheen_lp_coef * (hp_out - self.sheen_lp1);
                self.sheen_lp2 += self.sheen_lp_coef * (self.sheen_lp1 - self.sheen_lp2);
                self.sheen_lp2
            };
            if self.sheen_open_gain > 0.0 {
                let amp = self.sheen_gain * gate + self.sheen_open_gain * open * flow_w;
                self.psrc[self.sheen_fwd as usize] += amp * scale * sheen_filt;
            } else {
                self.psrc[self.sheen_fwd as usize] += self.sheen_gain * scale * gate * sheen_filt;
            }
        }
        if self.asp_low_gain > 0.0 {
            let w = self.asp_rng.bipolar() * 1.732;
            self.asp_hp += (1.0 - self.asp_hp_coef) * (w - self.asp_hp);
            let hp_out = w - self.asp_hp;
            self.asp_lp1 += self.asp_lp_coef * (hp_out - self.asp_lp1);
            self.asp_lp2 += self.asp_lp_coef * (self.asp_lp1 - self.asp_lp2);
            self.psrc[self.sheen_fwd as usize] += self.asp_low_gain * open * flow_w * scale * self.asp_lp2;
        }
    }

    fn compute_noise(&mut self) {
        // white noise power per Hz scales inversely with fs: amplitude grows as √(fs/96000) to hold
        // the spectrum constant across sample rates (96 kHz is unchanged to the bit)
        let scale = self.noise_scale * self.sqrt_fs_96k;
        let sat = 12000.0 * 12000.0 - RE_CRIT * RE_CRIT;
        // Conservative lower bound on (2|U|)^2 = (RE_CRIT * NU)^2 * PI * A to skip sqrt+div
        // bit-identically whenever Re is strictly below RE_CRIT (~85% of substeps).
        const RE_LO_SQ: f64 = 0.999 * RE_CRIT * RE_CRIT * NU * NU * PI;
        for i in 0..self.noise.len() {
            let s = &mut self.noise[i];
            let a = self.branch_area[s.src];
            let u = self.u[s.src];
            let mut amp = 0.0;
            if a > self.closed_area && (u * u * 4.0) > RE_LO_SQ * a {
                // Re = v·d_h/ν with d_h = 2√(A/π) → Re = |U|·2/(ν·√(πA))
                let re = (u.abs() * 2.0) / (NU * sqrt(PI * a));
                if re > RE_CRIT {
                    let x = re * re - RE_CRIT * RE_CRIT;
                    amp = (s.gain * scale * x) / (1.0 + x / sat); // bounded growth at very high Re
                }
            }
            if self.jet_vortex > 0.0 {
                let dp = self.p[self.b_a[s.src]] - self.p[self.b_b[s.src]];
                let p_diss = js_max(0.0, dp * u);
                let p_ok = smoothstep(30.0, 260.0, sqrt(p_diss));
                let amp_p = amp * p_ok;
                if amp_p > 1e-9 {
                    s.vortex_dir = if u >= 0.0 { 1.0 } else { -1.0 };
                }
                let coef = if amp_p > s.vortex_env { self.jet_att_coef } else { self.jet_rel_coef };
                s.vortex_env += coef * (amp_p - s.vortex_env);
                amp = amp + self.jet_vortex * (s.vortex_env - amp);
            }
            // white → high-pass (1st order) → low-pass (2-pole for female alveolar /s/ teeth jet ≥3 kHz
            // so 6.5-10 kHz sibilance is preserved; 4-pole Kolmogorov elsewhere).
            let w = self.rng.bipolar() * 1.732;
            s.hp += (1.0 - s.hp_coef) * (w - s.hp); // s.hp holds a low-passed copy
            let hp_out = w - s.hp;
            let filt = if self.flanagan_rad_out && s.highpass_hz >= 3000.0 {
                s.lp1 += s.lp_coef * (hp_out - s.lp1);
                s.lp2 += s.lp_coef * (s.lp1 - s.lp2);
                s.lp2
            } else if self.flanagan_rad_out {
                // 4th-order Kolmogorov turbulent viscous-dissipation rolloff (-24 dB/oct above cutoff,
                // -3 dB corner matched to legacy 2-pole via 1.48x pole scaling, smooth natural rolloff).
                let c = s.lp4_coef;
                s.lp1 += c * (hp_out - s.lp1);
                s.lp2 += c * (s.lp1 - s.lp2);
                s.lp3 += c * (s.lp2 - s.lp3);
                s.lp4 += c * (s.lp3 - s.lp4);
                s.lp4
            } else {
                s.lp1 += s.lp_coef * (hp_out - s.lp1);
                s.lp2 += s.lp_coef * (s.lp1 - s.lp2);
                s.lp2
            };
            if self.jet_continuous {
                // Noise precedes this step's momentum solve. All three inputs
                // (U, area and directional loss) belong to the last solve.
                let p_sep = js_max(0.0, self.branch_k_sep[s.src] * u.abs() * u * u);
                amp = s.limit_jet(amp, filt, a, p_sep, self.t);
            }
            s.level = amp;
            if amp == 0.0 {
                continue;
            }
            let v = amp * filt;
            let pos_dir = if self.jet_vortex > 0.0 { s.vortex_dir >= 0.0 } else { u >= 0.0 };
            if pos_dir {
                self.psrc[s.fwd] += v;
            } else {
                self.psrc[s.bwd] -= v;
            }
        }
    }

    /// Total radiated volume velocity of radiator r.
    pub fn radiated_flow(&self, r: usize) -> f64 {
        self.rad_u[r]
    }

    /// Linearised element values at the *target* geometry (what the next block ramps to), for
    /// frequency-domain analysis. Same formulas as step(); kinetic losses are omitted (they
    /// vanish for small signals about zero mean flow).
    pub fn linear_elements(&self) -> LinearElements {
        let n = self.n_nodes;
        let nb = self.n_branches;
        let visc = sqrt((RHO * MU * self.viscous_omega) / 2.0) * self.viscous_scale;
        let a_t = &self.area_target;
        let dx = &self.dx_target;
        let mut l = vec![0.0; nb];
        let mut r = vec![0.0; nb];
        let mut open = vec![false; nb];
        for j in 0..nb {
            if !self.branch_active[j] {
                continue;
            }
            let a = self.b_a[j];
            let b = self.b_b[j];
            let ia = 1.0 / js_max(a_t[a], 1e-6);
            let ib = 1.0 / js_max(a_t[b], 1e-6);
            if self.b_kind[j] == KIND_SERIES {
                if js_min(a_t[a], a_t[b]) < self.closed_area {
                    continue;
                }
                open[j] = true;
                l[j] = 0.5 * RHO * (dx[a] * ia + dx[b] * ib);
                r[j] = 0.5 * visc * (self.wall_perim[a] * dx[a] * sqrt(a_t[a]) * ia * ia * self.visc_f[a] + self.wall_perim[b] * dx[b] * sqrt(a_t[b]) * ib * ib * self.visc_f[b]);
            } else {
                let ap = self.port_area_target[j];
                if ap < self.closed_area {
                    continue;
                }
                open[j] = true;
                let ip = 1.0 / ap;
                let len = self.port_len[j];
                l[j] = RHO * len * ip + if self.port_half[j] { 0.5 * RHO * (dx[a] * ia + dx[b] * ib) } else { 0.0 };
                let w = self.port_slit[j];
                r[j] = (if w > 0.0 { 12.0 * MU * len * w * w * ip * ip * ip } else { visc * 2.0 * sqrt(PI) * len * sqrt(ap) * ip * ip }) + self.port_extra_r[j];
            }
        }
        let mut c = vec![0.0; n];
        let mut wall_area = vec![0.0; n];
        let volume_areas = if self.dual_area { &self.vol_area_target } else { a_t };
        for k in 0..n {
            let a = js_max(volume_areas[k], self.min_node_area);
            c[k] = (a * dx[k]) / RHO_C2;
            wall_area[k] = if self.has_wall[k] { self.wall_perim[k] * sqrt(a) * dx[k] } else { 0.0 };
        }
        LinearElements {
            n_nodes: n,
            n_branches: nb,
            a: self.b_a.clone(),
            b: self.b_b.clone(),
            l,
            r,
            open,
            c,
            wall_area,
            wall_m: self.wall_m.clone(),
            wall_r: self.wall_r.clone(),
            wall_k: self.wall_k.clone(),
            wall_rad: self.wall_rad.clone(),
            fixed: self.fixed.clone(),
            rad_nodes: self.rad_nodes.clone(),
            rad_area: self.rad_nodes.iter().map(|&k| js_max(a_t[k], 1e-4)).collect(),
        }
    }

    /// Tube index of a node.
    pub fn tube_of_node(&self, node: usize) -> usize {
        self.node_tube[node]
    }

    /// Reset all acoustic state.
    pub fn reset(&mut self) {
        self.sync_volume_geometry(self.dual_area);
        self.branch_k_sep.fill(0.0);
        self.p.fill(0.0);
        self.u.fill(0.0);
        self.mom.fill(0.0);
        self.l_prev.fill(0.0);
        self.visc_hi_u.fill(0.0);
        self.sheen_vortex_env = 0.0;
        self.asp_diss_env = 0.0;
        self.sheen_hp = 0.0;
        self.sheen_lp1 = 0.0;
        self.sheen_lp2 = 0.0;
        self.sheen_lp3 = 0.0;
        self.sheen_lp4 = 0.0;
        self.asp_hp = 0.0;
        self.asp_lp1 = 0.0;
        self.asp_lp2 = 0.0;
        for s in self.noise.iter_mut() {
            s.hp = 0.0;
            s.lp1 = 0.0;
            s.lp2 = 0.0;
            s.lp3 = 0.0;
            s.lp4 = 0.0;
            s.vortex_env = 0.0;
            s.energy_res = 0.0;
            s.vortex_dir = 1.0;
            s.level = 0.0;
        }
        self.wall_y.fill(0.0);
        self.wall_v.fill(0.0);
        self.vol_src1.fill(0.0);
        self.vol_src2.fill(0.0);
        self.rad_ul.fill(0.0);
        self.rad_u.fill(0.0);
        self.rad_l_prev.fill(0.0);
        self.rad_prev_total = 0.0;
        self.nose_lp = 0.0;
        self.th_p.fill(0.0);
        self.th2_p.fill(0.0);
        self.wall_rad_hp_lp = 0.0;
        self.muc_y.fill(0.0);
        self.muc_v.fill(0.0);
        for s in 0..3 {
            self.rlc_v[s].fill(0.0);
            self.rlc_y[s].fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice::human_voice::{HumanVoice, SpokenV2Tuning};

    #[test]
    fn p2_off_preserves_legacy_spill_jet_and_radiation_bits() {
        // Independent single-step reference from the P1 equations. The first
        // cell seals before its neighbour crosses the squeeze threshold.
        let mut net = AirwayNetwork::new(96_000.0);
        net.add_tube(TubeSpec::new("pair", 2, 2.0, Area::Profile(vec![0.08, 1.0])));
        let lip = net.add_radiation(0);
        net.add_radiation(1);
        net.finalize();
        net.set_lip_radiation(lip, 1.0);
        net.set_flanagan_rad_out(true);
        net.set_noise_sources(&[NoiseSpec::new(0, 0, 0, 1e-6)]);
        net.set_node_area_target(0, 0.0);
        net.set_node_area_target(1, 0.1);
        net.begin_block(1);
        net.vol_lp_coef = 1.0;
        net.branch_area[0] = 0.08;
        net.u[0] = 250.0;
        net.rad_ul[lip] = 1.0;
        let out = net.step();
        assert_eq!(net.spill[1].to_bits(), 0x40f4_efff_ffff_ffff);
        assert_eq!(net.noise[0].level.to_bits(), 0x403b_77a1_6d78_9eea);
        assert_eq!(out.to_bits(), 0x41df_87ff_c0fe_ae76);
    }

    #[test]
    fn p2_disabled_bit_identical_to_p1() {
        use crate::anatomy::human::BodyMix;
        use crate::phonetics::ipa::tokenize_ipa;
        use crate::phonetics::planner::{PlanOptions, plan_utterance};

        let body = BodyMix::FEMALE;
        let plan = plan_utterance(&tokenize_ipa("sˈɑt"), &PlanOptions {
            body, t0: 0.02, f0: Some(175.0), english_speech: true, ipa_input: true, ..Default::default()
        });
        // Phase 1 female source settings, without any P2 keys.
        let p1 = serde_json::json!({
            "glottisV6": 1, "v6Perturb": 0, "v6SliceAsym": 0.00688, "v6OqCap": 0.86248,
            "v6AspDiss": 1.25, "jetVortex": 0.48722, "wallRadHpHz": 33.8784, "closedPortFix": 1
        });
        let make = |json| {
            let mut v = HumanVoice::new(48_000.0, body.body(), 2);
            v.set_spoken_english(true);
            v.set_cavity_enabled(false);
            v.set_v2_tuning(serde_json::from_value(json).unwrap());
            v.schedule(&plan.gestures);
            v
        };
        let mut baseline = make(p1.clone());
        let mut explicit = p1;
        for key in ["v6DualArea", "v6JetContinuous", "v6RadAlign"] {
            explicit[key] = serde_json::json!(0.0);
        }
        let mut candidate = make(explicit);
        let (mut a, mut b) = ([0.0f32; 128], [0.0f32; 128]);
        let mut audible = false;
        for _ in 0..128 {
            baseline.render(&mut a);
            candidate.render(&mut b);
            for (x, y) in a.iter().zip(&b) {
                assert!(x.is_finite());
                assert_eq!(x.to_bits(), y.to_bits());
                audible |= *x != 0.0;
            }
        }
        assert!(audible);
    }

    #[test]
    fn p2_json_defaults_clamp_and_clear() {
        let t: SpokenV2Tuning = serde_json::from_str("{}").unwrap();
        assert_eq!((t.v6_dual_area, t.v6_jet_continuous, t.v6_rad_align), (0.0, 0.0, 0.0));
        let mut v = HumanVoice::with_defaults(48_000.0);
        v.set_spoken_english(true);
        let flags = |v: &HumanVoice| {
            let net = &v.airway.net;
            (net.dual_area, net.jet_continuous, net.rad_align)
        };
        for (json, expected) in [
            (r#"{"v6DualArea":2,"v6JetContinuous":-1,"v6RadAlign":0.5}"#, (true, false, false)),
            (r#"{"v6JetContinuous":0.51}"#, (false, true, false)),
            (r#"{"v6RadAlign":1}"#, (false, false, true)),
            (r#"{"v6DualArea":1,"v6JetContinuous":1,"v6RadAlign":1}"#, (true, true, true)),
        ] {
            v.set_v2_tuning(serde_json::from_str(json).unwrap());
            assert_eq!(flags(&v), expected);
            assert!(!v.glottis.params.glottis_v6);
        }
        v.set_spoken_english(false);
        assert_eq!(flags(&v), (false, false, false));
    }

    fn dual_tube(areas: &[f64]) -> AirwayNetwork {
        let mut net = AirwayNetwork::new(96_000.0);
        net.add_tube(TubeSpec::new("tube", areas.len(), areas.len() as f64, Area::Profile(areas.to_vec())));
        net.finalize();
        net.set_dual_area(true);
        net
    }

    #[test]
    fn dual_area_constant_volume_constriction() {
        let mut net = dual_tube(&[1.0, 0.06, 1.0, 1.0]);
        net.set_node_vol_area(1, 0.625);
        net.snap_to_targets();
        let volume = net.vol.iter().sum::<f64>();
        // Change the harmonic depth as the slit translates, conserving only A_V.
        net.set_node_area_target(1, 1.0);
        net.set_node_area_target(2, 0.04);
        net.set_node_vol_area(2, 0.625);
        net.begin_block(32);
        for _ in 0..32 {
            net.step();
            let residual = net.spill.iter().sum::<f64>().abs() * net.t;
            assert!(residual / volume <= 1e-6);
            assert!((net.vol.iter().sum::<f64>() - volume).abs() / volume <= 1e-6);
            assert!(net.node_raw_inj[2] > 0.0);
        }
        assert_eq!(net.node_c[2], 0.625 / RHO_C2);
        assert!((net.half_l[2] - 25.0).abs() < 1e-10);
        assert_eq!(net.wall_surface[2], net.wall_perim[2] * sqrt(0.625));
    }

    #[test]
    fn dual_area_sealed_pocket_conservation() {
        let mut net = dual_tube(&[0.0; 3]);
        for k in 0..3 {
            net.set_node_vol_area(k, 1.0);
        }
        net.snap_to_targets();
        net.set_node_vol_area(1, 0.25);
        net.begin_block(8);
        for _ in 0..8 {
            net.step();
            assert_eq!(net.spill, [0.0; 3]);
        }
        assert!((net.trapped_vol[1] - 0.75).abs() < 1e-12);
        // Reopen a neighbour without changing its volume. The pocket stays sealed.
        net.set_node_area_target(0, 1.0);
        net.begin_block(1);
        net.step();
        let mut released = net.spill[0] * net.t;
        assert!(released > 0.0 && released < 0.75);
        net.begin_block(1600);
        for _ in 0..1600 {
            net.step();
            released += net.spill[0] * net.t;
            let balance = net.vol.iter().sum::<f64>() + net.trapped_vol[1] + released;
            assert!((balance - 3.0).abs() < 1e-12);
        }
        assert!((released - 0.75).abs() < 1e-12);
        assert!(net.trapped_vol[1].abs() < 1e-12);
    }

    #[test]
    fn dual_area_order_invariance() {
        let run = |reverse: bool| {
            let mut net = dual_tube(&[1.0, 0.1, 0.0, 0.1, 1.0]);
            let mut target = [0.0, 0.03, 0.75, 0.0, 1.0];
            let mut volumes = [1.0, 0.07, 0.83, 0.31, 1.0];
            if reverse {
                target.reverse();
                volumes.reverse();
            }
            for k in 0..5 {
                net.set_node_area_target(k, target[k]);
                net.set_node_vol_area(k, volumes[k]);
            }
            net.begin_block(1);
            net.step();
            if reverse {
                net.spill.reverse();
            }
            net.spill
        };
        let forward = run(false);
        assert_eq!(forward, run(true));
        assert_eq!(forward[0], 0.0);
        assert!(forward[2] < 0.0 && forward[4] < 0.0);
    }

    #[test]
    fn dual_area_source_free_no_energy_growth() {
        let mut net = dual_tube(&[0.5, 0.5]);
        net.set_node_vol_area(0, 0.8);
        net.set_node_vol_area(1, 0.8);
        net.snap_to_targets();
        net.step(); // cache L, R and C on the fixed geometry
        net.p[0] = 300.0;
        net.p[1] = -300.0;
        // Leapfrog energy at (p_n, U_{n-½}). Centering the implicit R·U'
        // gives L_eff = L + R·dt/2. The cross term accounts for staggering.
        let energy = |net: &AirwayNetwork| {
            let u = net.u[0];
            let l = net.ser_l[0] + 0.5 * net.t * net.ser_r[0];
            let potential = net.node_c.iter().zip(&net.p).map(|(c, p)| c * p * p).sum::<f64>();
            0.5 * (potential + l * u * u + net.t * (net.p[0] - net.p[1]) * u)
        };
        let initial = energy(&net);
        let mut last = initial;
        for _ in 0..256 {
            net.step();
            let now = energy(&net);
            assert!(now >= 0.0 && now <= last + initial * 1e-13);
            last = now;
        }
        assert!(last < initial);
    }

    #[test]
    fn jet_reservoir_nonneg_and_bounded() {
        let mut net = AirwayNetwork::new(96_000.0);
        net.add_tube(TubeSpec::new("jet", 2, 2.0, Area::Profile(vec![0.08, 1.0])));
        net.finalize();
        net.set_jet_continuous(true);
        for sign in [1.0, -1.0] {
            net.reset();
            net.p[0] = sign * 200_000.0;
            net.step();
            let k = if sign > 0.0 { net.ser_kf[0] } else { net.ser_kb[0] };
            assert!(k > 0.0 && net.u[0] * sign > 0.0);
            assert_eq!(net.branch_k_sep[0], k);
            let u = net.u[0].abs();
            let available = 0.08 * k * u * u * u;
            let z = RHO * C_SOUND / net.branch_area[0];
            net.set_noise_sources(&[NoiseSpec::new(0, 0, 0, 1e-9)]);
            net.compute_noise();
            let stored = net.noise[0].energy_res;
            assert!(stored > 0.0 && stored <= available * net.t);
            // Saturate the source, testing both the envelope and the actual injection.
            net.noise[0].gain = 1e6;
            net.psrc[0] = 0.0;
            net.compute_noise();
            let budget = stored + net.t * (available - stored / 0.0025);
            let s = &net.noise[0];
            assert!(s.level > 0.0 && s.energy_res >= 0.0 && s.energy_res.is_finite());
            for p in [s.level, net.psrc[0]] {
                assert!(p * p / z * net.t + s.energy_res <= budget * (1.0 + 1e-12));
            }
            assert!(s.energy_res < budget * 1e-12);
        }
        net.reset();
        assert_eq!(net.noise[0].energy_res, 0.0);
    }

    #[test]
    fn jet_state_preserved_on_1cell_move() {
        let mut net = AirwayNetwork::new(96_000.0);
        net.add_tube(TubeSpec::new("jet", 7, 7.0, Area::Uniform(0.08)));
        net.finalize();
        net.set_jet_continuous(true);
        let jet = |src, fwd| NoiseSpec::new(src, fwd, 0, 1.0).band(9800.0, 3400.0);
        net.set_noise_sources(&[jet(1, 2), jet(3, 4)]);
        let s = &mut net.noise[0];
        s.hp = 1.0;
        s.lp1 = 2.0;
        s.lp2 = 3.0;
        s.lp3 = 4.0;
        s.lp4 = 5.0;
        s.vortex_env = 6.0;
        s.energy_res = 7.0;
        net.noise[1].energy_res = 8.0;
        // The first request could claim either entry. Reserve (1,2) for its exact match.
        net.set_noise_sources(&[jet(2, 3), jet(1, 2), jet(1, 3)]);
        assert_eq!(net.noise[0].energy_res, 8.0);
        assert_eq!(net.noise[2].energy_res, 0.0);
        net.set_noise_sources(&[jet(2, 3), jet(2, 1)]);
        let s = &net.noise[1];
        assert_eq!([s.hp, s.lp1, s.lp2, s.lp3, s.lp4, s.vortex_env, s.energy_res], [1., 2., 3., 4., 5., 6., 7.]);
        net.set_noise_sources(&[NoiseSpec::new(3, 2, 0, 1.0)]);
        assert_eq!(net.noise[0].energy_res, 0.0);
    }

    #[test]
    fn rad_align_sample_rate_invariant_closed_decay() {
        for fs in [48_000.0, 96_000.0] {
            let mut net = AirwayNetwork::new(fs);
            net.add_tube(TubeSpec::new("sealed", 1, 1.0, Area::Uniform(0.0)));
            let lip = net.add_radiation(0);
            net.finalize();
            net.set_lip_radiation(lip, 1.0);
            net.set_rad_align(true);
            net.rad_ul[lip] = 1.0;
            for _ in 0..10 {
                let samples = (fs / 1000.0) as usize;
                net.begin_block(samples);
                for _ in 0..samples {
                    net.step();
                }
            }
            assert!((net.rad_ul[lip] - exp(-0.010 / 0.00208)).abs() < 1e-12);
        }
    }

    #[test]
    fn rad_align_no_double_diff() {
        let mut net = AirwayNetwork::new(96_000.0);
        net.add_tube(TubeSpec::new("lips", 1, 1.0, Area::Uniform(1.0)));
        net.add_tube(TubeSpec::new("nose", 1, 1.0, Area::Uniform(1.0))
            .wall(Some(crate::physics::WALL_NASAL)).radiating(0.5));
        let lip = net.add_radiation(0);
        let nose = net.add_radiation(1);
        net.finalize();
        net.set_lip_radiation(lip, 1.0);
        net.set_flanagan_rad_out(true);
        net.set_nose_radiation(nose, 1.0, 0.0);
        net.set_rad_align(true);
        net.p[0] = 250.0;
        net.p[1] = 150.0;
        let rr = 128.0 * RHO * C_SOUND / (9.0 * PI * PI);
        let mut lip_prev = 0.0;
        let mut total_prev = 0.0;
        let mut out = net.step();
        for i in 0..8 {
            let ul = net.rad_ul[lip];
            let un = net.rad_ul[nose] + net.p[1] / rr;
            let wall = net.wall_u[1];
            if i == 0 {
                // Closing raises L_r. The lip derivative includes the momentum correction.
                net.set_node_area_target(0, 0.5);
                net.begin_block(4);
            } else if i == 4 {
                net.begin_block(4);
            }
            let next = net.step();
            let total = un + 0.5 * (0.5 * (wall + net.wall_u[1]));
            let expected = ((ul - lip_prev) + (total - total_prev)) * net.fs;
            assert!((out - expected).abs() < 1e-9 * (1.0 + expected.abs()));
            lip_prev = ul;
            total_prev = total;
            out = next;
        }
        net.reset();
        assert_eq!(net.rad_prev_total, 0.0);
    }

    #[test]
    fn v6_json_defaults_clamp_and_clear() {
        let defaults: SpokenV2Tuning = serde_json::from_str("{}").unwrap();
        assert_eq!(defaults, SpokenV2Tuning::default());
        assert_eq!(defaults.glottis_v6, 0.0);
        assert_eq!(
            (defaults.v6_perturb, defaults.v6_slice_asym, defaults.v6_oq_cap, defaults.v6_asp_diss),
            (1.0, 0.6, 0.80, 1.0),
        );
        let mut voice = HumanVoice::with_defaults(48_000.0);
        voice.set_spoken_english(true);
        let mut t: SpokenV2Tuning = serde_json::from_str(
            r#"{"glottisV6":1, "v6Perturb":3, "v6SliceAsym":-1, "v6OqCap":0.99, "v6AspDiss":2}"#,
        ).unwrap();
        voice.set_v2_tuning(t);
        let p = voice.glottis.params;
        assert!(p.glottis_v6);
        assert_eq!((p.v6_perturb, p.v6_slice_asym, p.v6_oq_cap), (2.0, 0.0, 0.88));
        assert_eq!(voice.airway.net.v6_asp_diss, 1.5);
        t.glottis_v6 = 0.5;
        voice.set_v2_tuning(t);
        assert!(!voice.glottis.params.glottis_v6);
        assert_eq!(voice.airway.net.v6_asp_diss, 0.0);
        voice.set_v2_tuning(serde_json::from_str(r#"{"glottisV6":1}"#).unwrap());
        assert_eq!(voice.airway.net.v6_asp_diss, 1.0);
        voice.set_spoken_english(false);
        let p = voice.glottis.params;
        assert!(!p.glottis_v6);
        assert_eq!((p.v6_perturb, p.v6_slice_asym, p.v6_oq_cap), (1.0, 0.6, 0.80));
        assert_eq!(voice.airway.net.v6_asp_diss, 0.0);
    }

    #[test]
    fn v6_aspiration_shares_one_envelope_across_bands() {
        let mut voice = HumanVoice::with_defaults(48_000.0);
        voice.set_spoken_english(true);
        let port = voice.airway.glottis_port;
        for (high, low) in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let mut net = voice.airway.net.clone();
            net.set_sheen_gain(0.0);
            net.set_sheen_open_gain(high);
            net.set_open_asp_low_gain(low);
            net.set_v6_asp_diss(1.0);
            let (a, b) = (net.b_a[port], net.b_b[port]);
            let fwd = net.sheen_fwd as usize;
            net.branch_area[port] = 0.1;
            net.port_area[port] = 0.1;
            net.u[port] = 225.0;
            net.p[a] = -10_000.0;
            net.p[b] = 0.0;
            net.psrc[fwd] = 0.0;
            net.inject_sheen();
            assert_eq!(net.asp_diss_env, 0.0);
            assert_eq!(net.psrc[fwd], 0.0);
            net.p[a] = 10_000.0;
            net.inject_sheen();
            assert_eq!(net.asp_diss_env, net.asp_diss_att_coef * 1500.0);
            for _ in 0..128 {
                net.inject_sheen();
            }
            assert!(net.psrc[fwd].abs() > 0.0);
            let peak = net.asp_diss_env;
            net.u[port] = 0.0;
            net.inject_sheen();
            assert!((net.asp_diss_env - peak * (1.0 - net.asp_diss_rel_coef)).abs() < 1e-10);
            net.reset();
            assert_eq!(net.asp_diss_env, 0.0);
        }
    }

    #[test]
    fn jet_aspiration_uses_the_aperture_that_produced_the_flow() {
        let mut voice = HumanVoice::with_defaults(48_000.0);
        voice.set_spoken_english(true);
        let port = voice.airway.glottis_port;
        let pressure = |solved_area, pending_area| {
            let mut net = voice.airway.net.clone();
            net.set_sheen_gain(1.0);
            net.branch_area[port] = solved_area;
            net.u[port] = 100.0;
            net.set_port_area(port, pending_area);
            net.inject_sheen();
            net.psrc[net.sheen_fwd as usize]
        };
        let open = pressure(0.1, 0.1);
        let narrow = pressure(0.01, 0.01);
        assert!(narrow.abs() > open.abs());
        assert_eq!(pressure(0.1, 0.01), open, "closing one sample early");
        assert_eq!(pressure(0.01, 0.1), narrow, "opening one sample early");
    }
}
