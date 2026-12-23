//! C-ABI bindings of the CHIMERA engine for the browser. No wasm-bindgen and no imports: the
//! AudioWorkletGlobalScope has no TextEncoder/TextDecoder or fetch, so everything crosses as
//! numbers and pointers into this module's linear memory.
//!
//! Ownership: every object is a handle (`*mut T` from `Box::into_raw`) freed by its `*_free`.
//! Buffers an object owns (output, gesture scratch, telemetry arrays) keep their address for the
//! object's lifetime; JavaScript must still re-create its typed-array views whenever
//! `memory.buffer` changes (memory growth detaches them), and copy telemetry before the next call.
//!
//! # Gesture records (layout version 1, [`GESTURE_RECORD`] = 272 bytes, little-endian)
//! | offset | type        | field |
//! |-------:|-------------|-------|
//! | 0      | f64         | t0 |
//! | 8      | f64         | t1 |
//! | 16     | f64         | rampIn |
//! | 24     | f64         | rampOut |
//! | 32     | f64         | strength |
//! | 40     | f64         | speed (NaN: absent) |
//! | 48     | f64         | releaseHold (NaN: absent) |
//! | 56     | f64         | tag (NaN: absent) |
//! | 64     | 22 × f64    | targets in ControlKey order: the 17 articulators (ArticKey order), then abduction, closure, breath, f0, vibrato (NaN: absent) |
//! | 240    | u8          | label length in bytes (255: no label) |
//! | 241    | 24 × u8     | label, UTF-8, cut at a character boundary |
//! | 265    | 7 × u8      | padding |
//!
//! # Beat-step records ([`STEP_RECORD`] = 48 bytes, in the same record area)
//! | offset | type     | field |
//! |-------:|----------|-------|
//! | 0      | u8       | id length in bytes (255: a rest) |
//! | 1      | 24 × u8  | sound id, UTF-8 |
//! | 25     | 7 × u8   | padding |
//! | 32     | f64      | note (MIDI; NaN: absent) |
//! | 40     | f64      | accent (NaN: absent) |

pub mod api;

use chimera::anatomy::human::{ArticPatch, BodyMix, N_ARTIC};
use chimera::control::score::{Gesture, Label, N_CONTROL, Targets};
use chimera::engine::{Engine, MAX_SCHEDULE};
use chimera::phonetics::beatbox::{BeatStep, MAX_BEAT_STEPS};
use chimera::voice::human_voice::{SourcePatch, SpeechTuningPatch, TELE_LABELS, VoiceTelemetry};
use chimera::voice::profile::{VOICE_PROFILE_WASM_LEN, VoiceProfile};

pub const GESTURE_RECORD: usize = 272;
pub const STEP_RECORD: usize = 48;
pub const LAYOUT_VERSION: u32 = 2;
/// Largest `engine_render` request (frames).
pub const MAX_RENDER: usize = 4096;

#[unsafe(no_mangle)]
pub extern "C" fn chimera_layout_version() -> u32 {
    LAYOUT_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn chimera_gesture_record_size() -> u32 {
    GESTURE_RECORD as u32
}

// ------------------------------------------------------------------ memory for JS-owned buffers

/// Allocate `n` bytes (8-aligned) for JavaScript; free with `chimera_free(ptr, n)`.
#[unsafe(no_mangle)]
pub extern "C" fn chimera_alloc(n: usize) -> *mut u8 {
    let v: Vec<u64> = vec![0; n.div_ceil(8).max(1)];
    Box::into_raw(v.into_boxed_slice()) as *mut u8
}

/// # Safety
/// `p` and `n` must come from one `chimera_alloc` call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chimera_free(p: *mut u8, n: usize) {
    if p.is_null() {
        return;
    }
    let words = n.div_ceil(8).max(1);
    drop(unsafe { Box::from_raw(core::ptr::slice_from_raw_parts_mut(p as *mut u64, words)) });
}

// ------------------------------------------------------------------ gesture records

fn opt(x: f64) -> Option<f64> {
    if x.is_nan() { None } else { Some(x) }
}

/// Decode one record (see the module docs).
pub fn read_gesture(b: &[u8]) -> Gesture {
    let f = |i: usize| f64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
    let mut targets = Targets::default();
    for k in 0..N_CONTROL {
        targets.0[k] = f(8 + k);
    }
    let len = b[240];
    let label = if len == 255 { None } else { Some(Label::from_bytes(&b[241..241 + (len as usize).min(Label::CAP)])) };
    Gesture { t0: f(0), t1: f(1), ramp_in: f(2), ramp_out: f(3), strength: f(4), speed: opt(f(5)), release_hold: opt(f(6)), tag: opt(f(7)), targets, label }
}

/// Encode one record (the inverse of [`read_gesture`]).
pub fn write_gesture(g: &Gesture, b: &mut [u8]) {
    let mut put = |i: usize, x: f64| b[i * 8..i * 8 + 8].copy_from_slice(&x.to_le_bytes());
    for (i, x) in [g.t0, g.t1, g.ramp_in, g.ramp_out, g.strength, g.speed.unwrap_or(f64::NAN), g.release_hold.unwrap_or(f64::NAN), g.tag.unwrap_or(f64::NAN)].into_iter().enumerate() {
        put(i, x);
    }
    for k in 0..N_CONTROL {
        put(8 + k, g.targets.0[k]);
    }
    match &g.label {
        None => b[240] = 255,
        Some(l) => {
            let bytes = l.as_bytes();
            b[240] = bytes.len() as u8;
            b[241..241 + bytes.len()].copy_from_slice(bytes);
        }
    }
}

// ------------------------------------------------------------------ the engine (audio thread)

/// An engine and the buffers JavaScript reads and writes.
pub struct Handle {
    engine: Engine,
    out: Vec<f32>,
    /// MAX_SCHEDULE gesture records written by JS before `engine_schedule`
    records: Vec<u8>,
    gestures: Vec<Gesture>,
    /// N_ARTIC values (NaN: absent) for `engine_set_artic`; also source values for `engine_set_source`
    values: Vec<f64>,
    tele: VoiceTelemetry,
    /// the flat telemetry block (see `engine_telemetry`)
    tele_block: Vec<f64>,
    /// active gesture labels: up to 4 × (length byte + 24 bytes)
    tele_labels: Vec<u8>,
    /// the creature's telemetry (sized when it is chosen) and its flat block
    ctele: Option<chimera::creatures::voice::CreatureTelemetry>,
    ctele_block: Vec<f64>,
    /// Active hybrid WASM-DSP + WebGPU-Neural `CHCV0008` phrase session.
    chcv8_gpu: Option<chimera::voice::cavity::Chcv8GpuSession>,
}

#[unsafe(no_mangle)]
pub extern "C" fn engine_new(sample_rate: f64) -> *mut Handle {
    let mut h = Box::new(Handle {
        engine: Engine::new(sample_rate),
        out: vec![0.0; MAX_RENDER],
        records: vec![0u8; MAX_SCHEDULE * GESTURE_RECORD],
        gestures: Vec::with_capacity(MAX_SCHEDULE),
        values: vec![f64::NAN; 128],
        tele: VoiceTelemetry::default(),
        tele_block: Vec::with_capacity(TELE_HEADER + 1024),
        tele_labels: vec![0u8; TELE_LABELS],
        ctele: None,
        ctele_block: Vec::new(),
        chcv8_gpu: None,
    });
    // size every telemetry buffer once, so later snapshots reuse them
    h.engine.telemetry(&mut h.tele);
    Box::into_raw(h)
}

/// # Safety
/// `h` must come from `engine_new` and not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_free(h: *mut Handle) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

macro_rules! handle {
    ($h:expr) => {
        unsafe { &mut *$h }
    };
}

/// Render `n` (≤ MAX_RENDER) frames; returns the output buffer's address.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_render(h: *mut Handle, n: usize) -> *const f32 {
    let h = handle!(h);
    let n = n.min(MAX_RENDER);
    h.engine.render(&mut h.out[..n]);
    h.out.as_ptr()
}

/// The record area JavaScript fills before `engine_schedule` (MAX_SCHEDULE records).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_records(h: *mut Handle) -> *mut u8 {
    handle!(h).records.as_mut_ptr()
}

/// Schedule `count` records from the record area, times relative to now + `lead`. Returns the
/// offset added (the plan's time 0 on the voice clock).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_schedule(h: *mut Handle, count: usize, lead: f64, replace: u32) -> f64 {
    let h = handle!(h);
    let count = count.min(MAX_SCHEDULE);
    h.gestures.clear();
    for i in 0..count {
        h.gestures.push(read_gesture(&h.records[i * GESTURE_RECORD..(i + 1) * GESTURE_RECORD]));
    }
    h.engine.schedule(&h.gestures, lead, replace != 0)
}

/// A scratch array of 64 f64 for value-carrying calls (artic patches, source patches, voice profiles).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_values(h: *mut Handle) -> *mut f64 {
    handle!(h).values.as_mut_ptr()
}

/// Apply the articulation in the value area (N_ARTIC values in ArticKey order, NaN: unchanged).
/// `tip_free`: 0 false, 1 true, anything else unchanged.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_artic(h: *mut Handle, tip_free: u32) {
    let h = handle!(h);
    let mut p = ArticPatch::default();
    for k in 0..N_ARTIC {
        p.values[k] = opt(h.values[k]);
    }
    let tf = match tip_free {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    h.engine.set_artic(&p, tf);
}

/// Source values in the value area, in this order (NaN: unchanged): f0, glide, pressure,
/// breathiness, tension, fry, roughness, vibratoDepth, vibratoRate, drift, voiced (0/1), brightness.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_source(h: *mut Handle) {
    let h = handle!(h);
    let v = &h.values;
    let p = SourcePatch {
        f0: opt(v[0]),
        glide: opt(v[1]),
        pressure: opt(v[2]),
        breathiness: opt(v[3]),
        tension: opt(v[4]),
        fry: opt(v[5]),
        roughness: opt(v[6]),
        vibrato_depth: opt(v[7]),
        vibrato_rate: opt(v[8]),
        drift: opt(v[9]),
        voiced: opt(v[10]).map(|x| x != 0.0),
        brightness: opt(v[11]),
    };
    h.engine.set_source(&p);
}

/// Spoken-English profile on the live human voice (`HumanVoice::set_spoken_english`).
/// `on`: 0 off (constructor defaults), anything else on. Not a gesture-record change.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_spoken_english(h: *mut Handle, on: u32) {
    handle!(h).engine.set_spoken_english(on != 0);
}

/// Load or clear spoken-English `CHCV0002`..`CHCV0008` acoustic cavity weights.
/// Pass `ptr = null` or `len = 0` to clear. Returns 1 on success, 0 on parse failure.
///
/// # Safety
/// `h` must be a live handle and `ptr[..len]` must be valid for reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_weights(h: *mut Handle, ptr: *const u8, len: usize) -> u32 {
    let h = handle!(h);
    if ptr.is_null() || len == 0 {
        h.engine.set_cavity_weights(None);
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    match chimera::voice::cavity::CavityWeights::from_bytes(slice) {
        Ok(w) => {
            h.engine.set_cavity_weights(Some(w));
            1
        }
        Err(_) => 0,
    }
}

/// Load `CHCV0008` in DSP-only mode (embedded `CHCV0004` + ~207 KB DSP tables and spectral stem,
/// skipping ~165 MB of CPU neural weights when WebGPU executes `S1 + RFM + SymVocosW`).
/// Non-`CHCV0008` blobs load normally. Returns 1 on success, 0 on parse failure.
///
/// # Safety
/// `h` must be a live handle and `ptr[..len]` must be valid for reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_weights_dsp_only(h: *mut Handle, ptr: *const u8, len: usize) -> u32 {
    let h = handle!(h);
    if ptr.is_null() || len == 0 {
        h.engine.set_cavity_weights(None);
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    match chimera::voice::cavity::CavityWeights::from_bytes_dsp_only(slice) {
        Ok(w) => {
            h.engine.set_cavity_weights(Some(w));
            1
        }
        Err(_) => 0,
    }
}

/// Enable (`on != 0`) or bypass (`on == 0`) the loaded acoustic cavity without dropping weights.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_enabled(h: *mut Handle, on: u32) {
    handle!(h).engine.set_cavity_enabled(on != 0);
}

/// Load or clear optional `CHCL0003` CJK LoRA acoustic cavity adapter weights (gunzipped bytes).
/// Returns 1 on success, 0 on parse failure.
///
/// # Safety
/// `h` must be a live handle and `ptr[..len]` must be valid for reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_cjk_lora(h: *mut Handle, ptr: *const u8, len: usize) -> u32 {
    let h = handle!(h);
    if ptr.is_null() || len == 0 {
        h.engine.set_cjk_lora_weights(None);
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    match chimera::voice::cavity::ChclWeights::from_bytes(slice) {
        Ok(w) => {
            h.engine.set_cjk_lora_weights(Some(std::sync::Arc::new(w)));
            1
        }
        Err(_) => 0,
    }
}

/// Load or clear optional dedicated native Mandarin `CHCV0008` cavity weights (`cavity-zh.chcv.gz` gunzipped).
/// Returns 1 on success, 0 on parse failure.
///
/// # Safety
/// `h` must be a live handle and `ptr[..len]` must be valid for reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_zh(h: *mut Handle, ptr: *const u8, len: usize) -> u32 {
    let h = handle!(h);
    if ptr.is_null() || len == 0 {
        h.engine.set_zh_cavity_weights(None);
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    match chimera::voice::cavity::CavityWeights::from_bytes(slice) {
        Ok(w) => {
            h.engine.set_zh_cavity_weights(Some(w));
            1
        }
        Err(_) => 0,
    }
}

/// Load dedicated native Mandarin `CHCV0008` in DSP-only mode (for WebGPU execution).
///
/// # Safety
/// `h` must be a live handle and `ptr[..len]` must be valid for reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_zh_dsp_only(h: *mut Handle, ptr: *const u8, len: usize) -> u32 {
    let h = handle!(h);
    if ptr.is_null() || len == 0 {
        h.engine.set_zh_cavity_weights(None);
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    match chimera::voice::cavity::CavityWeights::from_bytes_dsp_only(slice) {
        Ok(w) => {
            h.engine.set_zh_cavity_weights(Some(w));
            1
        }
        Err(_) => 0,
    }
}

/// Load or clear optional dedicated native Japanese `CHCV0008` cavity weights (`cavity-ja.chcv.gz` gunzipped).
/// Returns 1 on success, 0 on parse failure.
///
/// # Safety
/// `h` must be a live handle and `ptr[..len]` must be valid for reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_ja(h: *mut Handle, ptr: *const u8, len: usize) -> u32 {
    let h = handle!(h);
    if ptr.is_null() || len == 0 {
        h.engine.set_ja_cavity_weights(None);
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    match chimera::voice::cavity::CavityWeights::from_bytes(slice) {
        Ok(w) => {
            h.engine.set_ja_cavity_weights(Some(w));
            1
        }
        Err(_) => 0,
    }
}

/// Load dedicated native Japanese `CHCV0008` in DSP-only mode (for WebGPU execution).
///
/// # Safety
/// `h` must be a live handle and `ptr[..len]` must be valid for reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_ja_dsp_only(h: *mut Handle, ptr: *const u8, len: usize) -> u32 {
    let h = handle!(h);
    if ptr.is_null() || len == 0 {
        h.engine.set_ja_cavity_weights(None);
        return 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    match chimera::voice::cavity::CavityWeights::from_bytes_dsp_only(slice) {
        Ok(w) => {
            h.engine.set_ja_cavity_weights(Some(w));
            1
        }
        Err(_) => 0,
    }
}

/// Select active cavity language (`0` = English bit-identical, `1` = Mandarin, `2` = Japanese).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_lang(h: *mut Handle, lang: u32) {
    handle!(h).engine.set_cavity_lang((lang.min(2)) as u8);
}

/// Algorithmic lookahead latency (samples at the engine's output rate) of the active acoustic
/// cavity (0 when inactive). Used by the Speak Web Worker to trim pre-roll silence and align
/// telemetry/lip-sync to acoustic playback sample 0.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_cavity_latency_samples(h: *mut Handle) -> u32 {
    handle!(h).engine.voice().cavity_latency_samples() as u32
}

/// Returns 1 when the loaded acoustic cavity expects whole-phrase non-causal rendering
/// (`CHCV0008` active at 48 kHz in spoken-English mode), or 0 for streaming rendering.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_has_noncausal_cavity(h: *mut Handle) -> u32 {
    u32::from(handle!(h).engine.voice().has_noncausal_cavity())
}

/// Apply whole-phrase non-causal `CHCV0008` processing in-place to a raw 48 kHz FDTD buffer
/// `ptr[..len]` (`sample-0` aligned starting at engine clock `t0_sec`).
/// Returns 1 if `CHCV0008` processed the buffer, or 0 if inactive (buffer left untouched).
///
/// # Safety
/// `h` must be a live handle and `ptr[..len]` must be valid mutable `f32` memory when `len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_process_noncausal_phrase(
    h: *mut Handle,
    ptr: *mut f32,
    len: usize,
    t0_sec: f64,
    seed: u32,
) -> u32 {
    if ptr.is_null() || len == 0 {
        return 0;
    }
    let slice = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
    if let Some(out) = handle!(h).engine.voice().process_noncausal_phrase(slice, t0_sec, seed) {
        let n = out.len().min(len);
        slice[..n].copy_from_slice(&out[..n]);
        if n < len {
            slice[n..].fill(0.0);
        }
        1
    } else {
        0
    }
}

/// Begin hybrid WASM-DSP + WebGPU-Neural `CHCV0008` processing on raw 48 kHz FDTD audio `ptr[..len]`.
/// Returns `t_len` (> 0) when ready for WebGPU, or 0 if `CHCV0008` is inactive / NSF-only.
///
/// # Safety
/// `h` must be a live handle and `ptr[..len]` must be valid readable `f32` memory when `len > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_chcv8_gpu_begin(
    h: *mut Handle,
    ptr: *const f32,
    len: usize,
    t0_sec: f64,
    seed: u32,
    skip_s1: u32,
) -> u32 {
    let h = handle!(h);
    h.chcv8_gpu = None;
    if ptr.is_null() || len == 0 {
        return 0;
    }
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    if let Some(sess) = h.engine.voice().chcv8_gpu_stage1(slice, t0_sec, seed, skip_s1 != 0) {
        let t_len = sess.t_len() as u32;
        h.chcv8_gpu = Some(sess);
        t_len
    } else {
        0
    }
}

/// Returns 1 if the active `CHCV0008` GPU session includes an RFM stage.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_chcv8_gpu_has_rfm(h: *mut Handle) -> u32 {
    u32::from(handle!(h).chcv8_gpu.as_ref().is_some_and(|s| s.has_rfm()))
}

fn chcv8_gpu_slice(h: &Handle, which: u32) -> &[f32] {
    let Some(s) = h.chcv8_gpu.as_ref() else {
        return &[];
    };
    match which {
        0 => s.m_s1_sh(),
        1 => s.env_mel(),
        2 => s.r0(),
        3 => s.cond_in(),
        4 => s.harm3(),
        5 => s.u_padded(),
        6 => s.mel_raw(),
        7 => s.f0_vec(),
        _ => &[],
    }
}

/// Pointer to staged `CHCV0008` `f32` buffer (`0=m_s1_sh, 1=env_mel, 2=r0, 3=cond_in, 4=harm3`).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_chcv8_gpu_buf_ptr(h: *mut Handle, which: u32) -> *const f32 {
    chcv8_gpu_slice(handle!(h), which).as_ptr()
}

/// Length (in `f32` elements) of staged `CHCV0008` buffer `which`.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_chcv8_gpu_buf_len(h: *mut Handle, which: u32) -> u32 {
    chcv8_gpu_slice(handle!(h), which).len() as u32
}

/// Feed WebGPU draft Vocos head `[t_len, 1026]` into Stage 2 (`istft + viterbi_yin + harm3 + cond_in`).
/// Returns 1 on success, 0 on failure.
///
/// # Safety
/// `h` must be a live handle and `head_ptr[..head_len]` must be valid readable `f32` memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_chcv8_gpu_after_draft(
    h: *mut Handle,
    head_ptr: *const f32,
    head_len: usize,
) -> u32 {
    let h = handle!(h);
    if head_ptr.is_null() || head_len == 0 {
        return 0;
    }
    let Some(mut sess) = h.chcv8_gpu.take() else {
        return 0;
    };
    let slice = unsafe { core::slice::from_raw_parts(head_ptr, head_len) };
    let ok = h.engine.voice().chcv8_gpu_stage2(&mut sess, slice).is_ok();
    h.chcv8_gpu = Some(sess);
    u32::from(ok)
}

/// Feed WebGPU final Vocos head `[t_len, 1026]` into Stage 3 (`istft + Kaiser merge + gain`) and
/// write the 48 kHz PCM result into `out_ptr[..out_len]`. Clears the active session.
/// Returns 1 on success, 0 on failure.
///
/// # Safety
/// `h` must be a live handle; `head_ptr` and `out_ptr` must be valid for their respective lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_chcv8_gpu_finish(
    h: *mut Handle,
    head_ptr: *const f32,
    head_len: usize,
    out_ptr: *mut f32,
    out_len: usize,
) -> u32 {
    let h = handle!(h);
    let Some(sess) = h.chcv8_gpu.take() else {
        return 0;
    };
    if head_ptr.is_null() || out_ptr.is_null() || head_len == 0 || out_len == 0 {
        return 0;
    }
    let head = unsafe { core::slice::from_raw_parts(head_ptr, head_len) };
    let Ok(pcm) = h.engine.voice().chcv8_gpu_stage3(&sess, head) else {
        return 0;
    };
    let out = unsafe { core::slice::from_raw_parts_mut(out_ptr, out_len) };
    let n = pcm.len().min(out_len);
    out[..n].copy_from_slice(&pcm[..n]);
    if n < out_len {
        out[n..].fill(0.0);
    }
    1
}

/// Clear any in-flight `CHCV0008` GPU session.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_chcv8_gpu_clear(h: *mut Handle) {
    handle!(h).chcv8_gpu = None;
}

/// Upload per-syllable glottal source dynamics spans (`count` rows of 5 f64: `[t0, t1, d_oq, d_asym, d_asp]`)
/// shifted by `t0_offset` (from `engine_schedule`). Pass `ptr = null` or `count = 0` to clear.
///
/// # Safety
/// `h` must be a live handle and `ptr[..count * 5]` must be valid aligned f64 reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_src_spans(h: *mut Handle, ptr: *const f64, count: usize, t0_offset: f64) {
    let h = handle!(h);
    if ptr.is_null() || count == 0 {
        h.engine.set_src_spans(&[], 0.0);
        return;
    }
    let raw = unsafe { core::slice::from_raw_parts(ptr, count * 5) };
    let mut spans = Vec::with_capacity(count);
    for i in 0..count {
        let b = i * 5;
        spans.push([raw[b], raw[b + 1], raw[b + 2], raw[b + 3], raw[b + 4]]);
    }
    h.engine.set_src_spans(&spans, t0_offset);
}

/// Upload per-segment causal text spans (`count` rows of 17 f64: `[t0, t1, f0..f14]`) for `CHCV0002`,
/// shifted by `t0_offset` (from `engine_schedule`). Pass `ptr = null` or `count = 0` to clear.
///
/// # Safety
/// `h` must be a live handle and `ptr[..count * 17]` must be valid aligned f64 reads when non-empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_spans(h: *mut Handle, ptr: *const f64, count: usize, t0_offset: f64) {
    let h = handle!(h);
    if ptr.is_null() || count == 0 {
        h.engine.set_cavity_spans(&[], 0.0);
        return;
    }
    let raw = unsafe { core::slice::from_raw_parts(ptr, count * 17) };
    let mut spans = Vec::with_capacity(count);
    for i in 0..count {
        let b = i * 17;
        let mut row = [0.0f64; 17];
        row.copy_from_slice(&raw[b..b + 17]);
        spans.push(row);
    }
    h.engine.set_cavity_spans(&spans, t0_offset);
}

/// Set spoken-English `CHCV0002`..`CHCV0008` cavity emotion id (`0=neutral, 1=happy, 2=angry, 3=sad, 4=surprise`).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_emotion(h: *mut Handle, emo_id: u32) {
    use chimera::voice::profile::Emotion;
    let emo = match emo_id {
        1 => Emotion::Happy,
        2 => Emotion::Angry,
        3 => Emotion::Sad,
        4 => Emotion::Surprise,
        _ => Emotion::Neutral,
    };
    handle!(h).engine.set_cavity_emotion(emo);
}

/// Set continuous spoken-English cavity emotion intensity (`0.0`..=`1.5`, default `1.0`).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_cavity_emotion_intensity(h: *mut Handle, intensity: f32) {
    handle!(h).engine.set_cavity_emotion_intensity(intensity);
}

/// Spoken-English live tuning overrides in the value area (NaN: unchanged):
/// chinkScale, oqOffset, f0PerCm, effortSharp, sheenScale, phraseRough, articZeta, lipRad, wallDamping, turbScale, nasalOpen.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_speech_tuning(h: *mut Handle) {
    let h = handle!(h);
    let v = &h.values;
    let p = SpeechTuningPatch {
        chink_scale: opt(v[0]),
        oq_offset: opt(v[1]),
        f0_per_cm: opt(v[2]),
        effort_sharp: opt(v[3]),
        sheen_scale: opt(v[4]),
        phrase_rough: opt(v[5]),
        artic_zeta: opt(v[6]),
        lip_rad: opt(v[7]),
        wall_damping: opt(v[8]),
        turb_scale: opt(v[9]),
        nasal_open: opt(v[10]),
    };
    h.engine.set_speech_tuning(&p);
}

/// Physical speaker identity profile overrides in the value area (67 f64s, NaN: unchanged; see
/// [`VoiceProfile::from_wasm_slice`]). Zero allocation; body switches still use `engine_set_body`.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_voice_profile(h: *mut Handle) {
    let h = handle!(h);
    let p = VoiceProfile::from_wasm_slice(&h.values[..VOICE_PROFILE_WASM_LEN]);
    h.engine.set_voice_profile(&p);
}

/// Clear active speaker-profile overrides back to the current body's baseline.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_clear_voice_profile(h: *mut Handle) {
    handle!(h).engine.clear_voice_profile();
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_gate(h: *mut Handle, level: f64) {
    handle!(h).engine.set_gate(level);
}

/// Switch body: `female` 0 (male) … 1 (female), `child` 0 (adult) … 1 (child); see `BodyMix`.
/// Allocates. The new voice's node counts can be read with `engine_n_ph`/`engine_n_or`.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_body(h: *mut Handle, female: f64, child: f64) {
    let h = handle!(h);
    h.engine.set_body(BodyMix::new(female, child));
    h.engine.telemetry(&mut h.tele); // resize the telemetry buffers for the new voice
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_stop_speech(h: *mut Handle) {
    handle!(h).engine.stop_speech();
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_release(h: *mut Handle, tag: f64) {
    handle!(h).engine.release(tag);
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_clock(h: *mut Handle) -> f64 {
    handle!(h).engine.clock()
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_n_ph(h: *mut Handle) -> u32 {
    handle!(h).engine.info().n_ph as u32
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_n_or(h: *mut Handle) -> u32 {
    handle!(h).engine.info().n_or as u32
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_body_female(h: *mut Handle) -> f64 {
    handle!(h).engine.info().body.female
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_body_child(h: *mut Handle) -> f64 {
    handle!(h).engine.info().body.child
}

/// Evaluate one of the engine's math functions (diagnostics: native and wasm must agree bit for
/// bit). 0 sin 1 cos 2 tan 3 exp 4 ln 5 log10 6 log2 7 pow 8 tanh 9 atan2 10 acos 11 cbrt 12 hypot 13 sqrt.
#[unsafe(no_mangle)]
pub extern "C" fn chimera_probe(f: u32, x: f64, y: f64) -> f64 {
    use chimera::math as m;
    match f {
        0 => m::sin(x),
        1 => m::cos(x),
        2 => m::tan(x),
        3 => m::exp(x),
        4 => m::ln(x),
        5 => m::log10(x),
        6 => m::log2(x),
        7 => m::pow(x, y),
        8 => m::tanh(x),
        9 => m::atan2(x, y),
        10 => m::acos(x),
        11 => m::cbrt(x),
        12 => m::hypot(x, y),
        13 => m::sqrt(x),
        _ => f64::NAN,
    }
}

pub use chimera::voice::human_voice::TELE_HEADER;

/// Take a human-voice telemetry snapshot (resets its interval measurements: RMS levels) into the
/// flat f64 block whose address it returns; active gesture labels go to `engine_tele_labels`.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_telemetry(h: *mut Handle) -> *const f64 {
    let h = handle!(h);
    h.engine.telemetry(&mut h.tele);
    h.tele.write_flat(&mut h.tele_block, &mut h.tele_labels);
    h.tele_block.as_ptr()
}

/// The active-label area of the last telemetry snapshot: up to 4 × (length byte, 24 bytes).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_tele_labels(h: *mut Handle) -> *const u8 {
    handle!(h).tele_labels.as_ptr()
}

/// Decode a beat-step record (see the module docs).
pub fn read_step(b: &[u8]) -> Option<BeatStep> {
    let len = b[0];
    if len == 255 {
        return None;
    }
    let f = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    Some(BeatStep { id: Label::from_bytes(&b[1..1 + (len as usize).min(Label::CAP)]), note: opt(f(32)), accent: opt(f(40)) })
}

/// The sequencer. `count` step records in the record area replace the pattern if `has_steps`;
/// `bpm`/`swing` NaN keep the current value; `playing` 0 stop, 1 start, other: unchanged.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_beat(h: *mut Handle, has_steps: u32, count: usize, bpm: f64, swing: f64, playing: u32) {
    let h = handle!(h);
    if has_steps != 0 {
        let count = count.min(MAX_BEAT_STEPS);
        let mut steps = [None; MAX_BEAT_STEPS];
        for (i, s) in steps.iter_mut().enumerate().take(count) {
            *s = read_step(&h.records[i * STEP_RECORD..(i + 1) * STEP_RECORD]);
        }
        h.engine.set_beat_steps(&steps[..count]);
    }
    if !bpm.is_nan() || !swing.is_nan() {
        h.engine.set_beat_tempo(opt(bpm), opt(swing));
    }
    match playing {
        0 => h.engine.set_beat_playing(false),
        1 => h.engine.set_beat_playing(true),
        _ => {}
    }
}

/// Play the sound of the first step record of the record area as soon as the mouth can.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_beat_hit(h: *mut Handle) {
    let h = handle!(h);
    if let Some(step) = read_step(&h.records[..STEP_RECORD]) {
        h.engine.beat_hit(&step);
    }
}

/// The beat step under the playhead (−1: stopped).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_beat_step(h: *mut Handle) -> f64 {
    handle!(h).engine.beat_step() as f64
}

// ------------------------------------------------------------------ creatures

/// Switch to a creature: `{"id": …, "params": {name: value}}` as UTF-8 JSON at `ptr..ptr+len`.
/// Allocates (not real-time). The result buffer (`chimera_result_ptr`) receives what the worklet
/// needs to address it by index: `{id, params: [key], calls: [id], tubes: [{name, n}], sources: [key]}`.
/// Returns 0, or 1 with `{error}` (unknown creature: the human voice keeps playing).
///
/// # Safety
/// `h` must be a live handle; `ptr..ptr+len` readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_creature(h: *mut Handle, ptr: *const u8, len: usize) -> u32 {
    let h = handle!(h);
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    let req: serde_json::Value = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(e) => return api::set_result(Err(format!("bad request: {e}"))),
    };
    let id = req.get("id").and_then(|v| v.as_str()).unwrap_or("");
    let Some(def) = chimera::creatures::creature_by_id(id) else {
        return api::set_result(Err(format!("no creature {id}")));
    };
    let mut initial = Vec::new();
    if let Some(m) = req.get("params").and_then(|v| v.as_object()) {
        for (k, v) in m {
            if let (Some(i), Some(x)) = (def.param_index(k), v.as_f64()) {
                initial.push((i, x));
            }
        }
    }
    h.engine.set_creature(Some(def), &initial);
    // a filled snapshot (taken now, while switching allocates anyway) gives the layout the
    // worklet decodes and the block's capacity; `new_telemetry` alone only reserves room
    let mut t = h.engine.creature().unwrap().new_telemetry();
    h.engine.creature_telemetry(&mut t);
    let info = serde_json::json!({
        "id": def.id,
        "params": def.params.iter().map(|p| p.key).collect::<Vec<_>>(),
        "calls": def.calls.iter().map(|c| c.id).collect::<Vec<_>>(),
        "tubes": t.tubes.iter().map(|tb| serde_json::json!({ "name": tb.name, "n": tb.areas.len() })).collect::<Vec<_>>(),
        "sources": t.source.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
    });
    let n = 4 + t.params.len() + t.tubes.iter().map(|tb| 2 * tb.areas.len()).sum::<usize>() + t.source.len();
    h.ctele_block = Vec::with_capacity(n);
    h.ctele = Some(t);
    api::set_result(Ok(info))
}

/// Back to the human voice (its clock resumes where it stopped).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_set_human(h: *mut Handle) {
    let h = handle!(h);
    h.engine.set_creature(None, &[]);
    h.ctele = None;
}

/// Set one of the creature's params (its index in the def).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_creature_param(h: *mut Handle, index: usize, value: f64) {
    handle!(h).engine.set_creature_params(&[(index, value)]);
}

/// Play the creature's call `index`; `pitch`/`amp` NaN: the call's own.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_play_call(h: *mut Handle, index: usize, pitch: f64, amp: f64) {
    handle!(h).engine.play_call(index, opt(pitch), opt(amp));
}

/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_stop_call(h: *mut Handle) {
    handle!(h).engine.stop_call();
}

/// Take the creature's telemetry (resets its RMS measurements) into a flat f64 block: gate,
/// outRms, clock, the active call's index (−1: none), the params in def order, then per tube (in
/// the switch's `tubes` order) its areas then its RMS, then the source values. Null when the human
/// voice is playing.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_creature_telemetry(h: *mut Handle) -> *const f64 {
    let h = handle!(h);
    let Some(t) = h.ctele.as_mut() else { return core::ptr::null() };
    if !h.engine.creature_telemetry(t) {
        return core::ptr::null();
    }
    let b = &mut h.ctele_block;
    b.clear();
    let call = match (t.call, h.engine.creature()) {
        (Some(id), Some(c)) => c.def.call_index(id).map_or(-1.0, |i| i as f64),
        _ => -1.0,
    };
    b.extend_from_slice(&[t.gate, t.out_rms, t.clock, call]);
    b.extend(t.params.iter().map(|(_, v)| *v));
    for tb in &t.tubes {
        b.extend(tb.areas.iter().map(|x| *x as f64));
        b.extend(tb.rms.iter().map(|x| *x as f64));
    }
    b.extend(t.source.iter().map(|(_, v)| *v));
    b.as_ptr()
}

/// The human voice's gesture score as JSON in the result buffer (diagnostics and tests; allocates).
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn engine_score_json(h: *mut Handle) -> u32 {
    let h = handle!(h);
    api::set_result(serde_json::to_value(h.engine.score().gestures()).map_err(|e| e.to_string()))
}
