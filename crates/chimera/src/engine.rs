//! The instrument: one human voice (any body), the creatures, and the beatbox sequencer, driven by
//! commands. This is what the browser's AudioWorklet runs and what a DAW wraps as a source module.
//!
//! Contract (see docs/rust-engine.md):
//! - Commands take effect at once, between `render` calls. A host that needs sample accuracy
//!   splits its block at the event.
//! - `render` advances in 128-sample sub-blocks on an absolute sample count. The sequencer ticks at
//!   each sub-block boundary, so the output does not depend on the host's block size.
//! - Rendering, gestures, releases, artic/source/gate changes and beat edits allocate nothing once
//!   warm. A body or creature switch builds a new airway network (it allocates).

use crate::anatomy::human::{ArticPatch, BodyMix, BodyName};
use crate::control::beat_player::BeatPlayer;
use crate::control::score::{Gesture, GestureScore};
use crate::creatures::types::CreatureDef;
use crate::creatures::voice::{CreatureTelemetry, CreatureVoice};
use crate::phonetics::beatbox::{BeatStep, MAX_SOUND_GESTURES};
use crate::voice::cavity::CavityWeights;
use crate::voice::human_voice::{HumanVoice, SourcePatch, SpeechTuningPatch, VoiceTelemetry, oversample_for};
use crate::voice::profile::{Emotion, VoiceProfile};
use std::sync::Arc;

/// Samples per sub-block: the browser's render quantum, kept for every host.
pub const SUB_BLOCK: usize = 128;
/// Gestures taken from one schedule command (as the TypeScript worklet did).
pub const MAX_SCHEDULE: usize = 4000;

/// Default pitch per body (Hz): the presets', blended geometrically in between.
pub fn default_f0(body: impl Into<BodyMix>) -> f64 {
    let body = body.into();
    let f = |b: BodyName| match b {
        BodyName::Male => 110.0,
        BodyName::Female => 205.0,
        BodyName::Child => 260.0,
    };
    match body.preset() {
        Some(b) => f(b),
        None => crate::math::exp(body.blend(|b| crate::math::ln(f(b)))),
    }
}

/// Identity of the voice the engine is playing (the browser's "ready" message).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceInfo {
    pub body: BodyMix,
    pub n_ph: usize,
    pub n_or: usize,
}

pub struct Engine {
    pub sample_rate: f64,
    body: BodyMix,
    voice: HumanVoice,
    /// the performer's breath (the voice's own gate also follows the score)
    gate_level: f64,
    /// samples rendered so far (sub-block phase)
    pos: u64,
    scratch: Vec<Gesture>,
    beat: BeatPlayer,
    /// a creature playing instead of the human voice (whose clock then stands still)
    creature: Option<CreatureVoice>,
    /// optional spoken-English causal WOLA acoustic cavity weights (carried across body switches)
    cavity_weights: Option<Arc<CavityWeights>>,
    /// optional `CHCL0003` CJK LoRA acoustic cavity adapter weights (carried across body switches)
    cjk_lora_weights: Option<Arc<crate::voice::cavity::ChclWeights>>,
    /// optional dedicated native Mandarin `CHCV0008` cavity weights (carried across body switches)
    zh_cavity_weights: Option<Arc<CavityWeights>>,
    /// optional dedicated native Japanese `CHCV0008` cavity weights (carried across body switches)
    ja_cavity_weights: Option<Arc<CavityWeights>>,
    /// active cavity language (`0` = English bit-identical, `1` = Mandarin, `2` = Japanese)
    cavity_lang: u8,
    /// fast bypass switch for `cavity_weights` (default `true`; carried across body switches)
    cavity_enabled: bool,
}

impl Engine {
    pub fn new(sample_rate: f64) -> Engine {
        crate::init();
        let body = BodyMix::MALE;
        Engine { sample_rate, body, voice: Self::make_voice(sample_rate, body), gate_level: 0.0, pos: 0, scratch: Vec::with_capacity(MAX_SCHEDULE), beat: BeatPlayer::new(), creature: None, cavity_weights: None, cjk_lora_weights: None, zh_cavity_weights: None, ja_cavity_weights: None, cavity_lang: 0, cavity_enabled: true }
    }

    fn make_voice(fs: f64, body: BodyMix) -> HumanVoice {
        let mut v = HumanVoice::new(fs, body.body(), oversample_for(fs));
        v.set_source(&SourcePatch::f0(default_f0(body)));
        v
    }

    pub fn info(&self) -> VoiceInfo {
        VoiceInfo { body: self.body, n_ph: self.voice.airway.n_ph, n_or: self.voice.airway.n_or }
    }

    pub fn voice(&self) -> &HumanVoice {
        &self.voice
    }

    pub fn voice_mut(&mut self) -> &mut HumanVoice {
        &mut self.voice
    }

    /// Switch the human body. The performer's settings carry over: source (pitch reset to the
    /// new body's default), posture, breath. Allocates (a new airway network).
    pub fn set_body(&mut self, body: impl Into<BodyMix>) -> VoiceInfo {
        let body: BodyMix = body.into();
        let mut next = Self::make_voice(self.sample_rate, BodyMix::new(body.female, body.child));
        next.set_cavity_enabled(self.cavity_enabled);
        next.set_cavity_lang(self.cavity_lang);
        if let Some(l) = self.cjk_lora_weights.clone() {
            next.set_cjk_lora_weights(Some(l));
        }
        if let Some(z) = self.zh_cavity_weights.clone() {
            next.set_zh_cavity_weights(Some(z));
        }
        if let Some(j) = self.ja_cavity_weights.clone() {
            next.set_ja_cavity_weights(Some(j));
        }
        if let Some(w) = self.cavity_weights.clone() {
            next.set_cavity_weights(Some(w));
        }
        self.install_voice(&mut next, body)
    }

    /// Load or clear spoken-English causal WOLA acoustic cavity weights on the live human voice.
    pub fn set_cavity_weights(&mut self, weights: Option<Arc<CavityWeights>>) {
        self.cavity_weights = weights.clone();
        self.voice.set_cavity_weights(weights);
    }

    /// Enable or bypass the loaded acoustic cavity without dropping weights.
    pub fn set_cavity_enabled(&mut self, on: bool) {
        self.cavity_enabled = on;
        self.voice.set_cavity_enabled(on);
    }

    /// Attach or clear optional `CHCL0003` CJK LoRA acoustic cavity adapter weights.
    pub fn set_cjk_lora_weights(&mut self, lora: Option<Arc<crate::voice::cavity::ChclWeights>>) {
        self.cjk_lora_weights = lora.clone();
        self.voice.set_cjk_lora_weights(lora);
    }

    /// Attach or clear optional dedicated native Mandarin `CHCV0008` acoustic cavity weights.
    pub fn set_zh_cavity_weights(&mut self, zh: Option<Arc<CavityWeights>>) {
        self.zh_cavity_weights = zh.clone();
        self.voice.set_zh_cavity_weights(zh);
    }

    /// Attach or clear optional dedicated native Japanese `CHCV0008` acoustic cavity weights.
    pub fn set_ja_cavity_weights(&mut self, ja: Option<Arc<CavityWeights>>) {
        self.ja_cavity_weights = ja.clone();
        self.voice.set_ja_cavity_weights(ja);
    }

    /// Select active cavity language (`0` = English bit-identical, `1` = Mandarin, `2` = Japanese).
    pub fn set_cavity_lang(&mut self, lang: u8) {
        self.cavity_lang = lang.min(2);
        self.voice.set_cavity_lang(self.cavity_lang);
    }

    /// A voice ready for [`Engine::install_voice`] on an audio thread. Allocates, so build it
    /// elsewhere. It has rendered a moment of silence, because a voice's first control step sizes
    /// some of its buffers.
    pub fn prepare_voice(sample_rate: f64, body: impl Into<BodyMix>) -> Box<HumanVoice> {
        let body: BodyMix = body.into();
        let mut voice = Box::new(Self::make_voice(sample_rate, BodyMix::new(body.female, body.child)));
        voice.render(&mut [0.0; SUB_BLOCK]);
        voice
    }

    /// Switch to a voice built for this `body` and sample rate, as [`Engine::set_body`] does.
    /// Allocates and frees nothing: `voice` holds the old voice afterwards, for the caller to free
    /// where it may.
    pub fn install_voice(&mut self, voice: &mut HumanVoice, body: impl Into<BodyMix>) -> VoiceInfo {
        let body: BodyMix = body.into();
        let body = BodyMix::new(body.female, body.child);
        core::mem::swap(&mut self.voice, voice);
        let prev = voice;
        self.body = body;
        let mut src = SourcePatch::from_source(&prev.source);
        src.f0 = Some(default_f0(body));
        self.voice.set_source(&src);
        let mut target = ArticPatch::default();
        for (k, x) in prev.artic.target.to_array().iter().enumerate() {
            target.values[k] = Some(*x);
        }
        self.voice.set_articulation(&target, Some(prev.artic.tip_free));
        // the performer's breath, not the voice's (which includes breath from the score)
        self.voice.set_gate(self.gate_level);
        self.voice.bend = prev.bend;
        // the new voice's clock starts at zero: keep the beat's phase across the switch, and
        // queue again the hits the old voice's score was holding (built for the new body)
        self.beat.body = body;
        self.beat.rebase(self.voice.clock - prev.clock);
        self.beat.rewind(self.voice.clock);
        self.info()
    }

    pub fn set_artic(&mut self, values: &ArticPatch, tip_free: Option<bool>) {
        self.voice.set_articulation(values, tip_free);
    }

    pub fn set_source(&mut self, values: &SourcePatch) {
        self.voice.set_source(values);
    }

    /// Spoken-English voice profile on the live human voice, or the constructor defaults.
    /// See [`HumanVoice::set_spoken_english`].
    pub fn set_spoken_english(&mut self, on: bool) {
        self.voice.set_spoken_english(on);
    }

    /// Apply live spoken-English tuning overrides without allocating.
    pub fn set_speech_tuning(&mut self, values: &SpeechTuningPatch) {
        self.voice.set_speech_tuning(values);
    }

    /// Apply a physical speaker identity profile without allocating (body switches still go
    /// through [`Self::set_body`] / [`Self::install_voice`]).
    pub fn set_voice_profile(&mut self, profile: &VoiceProfile) {
        self.voice.apply_voice_profile(profile);
    }

    /// Reset speaker-profile overrides back to the current body's baseline.
    pub fn clear_voice_profile(&mut self) {
        self.voice.clear_voice_profile();
    }

    /// Bend the voice's pitch by this ratio (1: none), on top of whatever it is singing.
    pub fn set_bend(&mut self, ratio: f64) {
        self.voice.bend = ratio;
    }

    pub fn set_gate(&mut self, level: f64) {
        self.gate_level = level;
        self.voice.set_gate(level);
        if let Some(c) = self.creature.as_mut() {
            c.set_gate(level);
        }
    }

    // ---------------------------------------------------------------- creatures

    /// Play a creature instead of the human voice (`None`: back to the human), starting from
    /// these settings (param index, value). Returns its definition. Allocates (a new airway).
    pub fn set_creature(&mut self, def: Option<&'static CreatureDef>, initial: &[(usize, f64)]) -> Option<&'static CreatureDef> {
        self.creature = def.map(|d| {
            let mut c = CreatureVoice::new(d, self.sample_rate, initial);
            c.set_gate(self.gate_level);
            c
        });
        def
    }

    pub fn creature(&self) -> Option<&CreatureVoice> {
        self.creature.as_ref()
    }

    /// The performer's settings for the creature (param index, value).
    pub fn set_creature_params(&mut self, values: &[(usize, f64)]) {
        if let Some(c) = self.creature.as_mut() {
            c.set_params(values);
        }
    }

    /// Play a call of the creature (its index in the def); `pitch` scales its pitch params.
    pub fn play_call(&mut self, call: usize, pitch: Option<f64>, amp: Option<f64>) {
        if let Some(c) = self.creature.as_mut() {
            c.play_call(call, pitch, amp.unwrap_or(1.0));
        }
    }

    pub fn stop_call(&mut self) {
        if let Some(c) = self.creature.as_mut() {
            c.stop_call();
        }
    }

    /// The creature's telemetry (see [`CreatureVoice::telemetry`]); false when the human plays.
    pub fn creature_telemetry(&mut self, out: &mut CreatureTelemetry) -> bool {
        match self.creature.as_mut() {
            Some(c) => {
                c.telemetry(out);
                true
            }
            None => false,
        }
    }

    /// Schedule gestures planned with times relative to "now": they are shifted onto the voice
    /// clock by `clock + lead`. Returns that offset (the plan's time 0 on the voice clock).
    pub fn schedule(&mut self, gestures: &[Gesture], lead: f64, replace: bool) -> f64 {
        let off = self.voice.clock + lead;
        self.scratch.clear();
        for g in gestures.iter().take(MAX_SCHEDULE) {
            let mut g = *g;
            g.t0 += off;
            g.t1 += off;
            self.scratch.push(g);
        }
        if replace {
            self.voice.cancel_score();
        }
        self.voice.schedule(&self.scratch);
        off
    }

    /// Shift per-syllable glottal source spans onto the voice clock by `t0_offset`
    /// (the value [`Self::schedule`] returns) and upload them.
    pub fn set_src_spans(&mut self, spans: &[[f64; 5]], t0_offset: f64) {
        let shifted: Vec<[f64; 5]> = spans
            .iter()
            .map(|sp| {
                let mut s = *sp;
                s[0] += t0_offset;
                s[1] += t0_offset;
                s
            })
            .collect();
        self.voice.set_src_spans(&shifted);
    }

    /// Shift `CHCV0002` text spans onto the voice clock by `t0_offset` and upload them.
    /// Call after [`Self::schedule`] with `replace = true`, which clears spans via `cancel_score`.
    pub fn set_cavity_spans(&mut self, spans: &[[f64; 17]], t0_offset: f64) {
        let shifted: Vec<[f64; 17]> = spans
            .iter()
            .map(|sp| {
                let mut s = *sp;
                s[0] += t0_offset;
                s[1] += t0_offset;
                s
            })
            .collect();
        self.voice.set_cavity_spans(&shifted);
    }

    /// Spoken emotion one-hot for the live cavity (`Neutral` = 0 … `Surprise` = 4).
    pub fn set_cavity_emotion(&mut self, emotion: Emotion) {
        self.voice.set_cavity_emotion(emotion);
    }

    /// Continuous intensity (`0.0`..=`1.5`) for the live cavity emotion.
    pub fn set_cavity_emotion_intensity(&mut self, intensity: f32) {
        self.voice.set_cavity_emotion_intensity(intensity);
    }

    pub fn stop_speech(&mut self) {
        self.voice.cancel_score();
    }

    /// End the open-ended gestures with this tag now (a sung note released).
    pub fn release(&mut self, tag: f64) {
        self.voice.release(tag);
    }

    pub fn score(&self) -> &GestureScore {
        &self.voice.score
    }

    /// How many of the human voice's decaying states are denormal numbers (for tests: none should
    /// be; see `AirwayNetwork::flush_tiny`).
    pub fn denormal_states(&self) -> usize {
        self.voice.denormal_states()
    }

    /// The voice clock (s): the time base of scheduled gestures.
    pub fn clock(&self) -> f64 {
        self.voice.clock
    }

    /// Render `out.len()` samples.
    pub fn render(&mut self, out: &mut [f32]) {
        let mut i = 0;
        while i < out.len() {
            let phase = (self.pos % SUB_BLOCK as u64) as usize;
            if phase == 0 {
                self.sub_block_start();
            }
            let n = (SUB_BLOCK - phase).min(out.len() - i);
            match self.creature.as_mut() {
                Some(c) => c.render(&mut out[i..i + n]),
                None => self.voice.render(&mut out[i..i + n]),
            }
            i += n;
            self.pos += n as u64;
        }
    }

    /// Per-sub-block bookkeeping: the sequencer schedules the hits within its horizon.
    fn sub_block_start(&mut self) {
        if self.creature.is_some() {
            return; // the human voice (and its sequencer) waits while a creature plays
        }
        let voice = &mut self.voice;
        let clock = voice.clock;
        self.beat.tick(clock, &mut |gs| voice.schedule(gs));
    }

    // ---------------------------------------------------------------- beatbox sequencer

    /// Replace the pattern (at most 128 steps; `None` is a rest).
    pub fn set_beat_steps(&mut self, steps: &[Option<BeatStep>]) {
        self.beat.set_steps(steps);
    }

    /// Change tempo/swing (`None`: keep). The next unscheduled step keeps its time.
    pub fn set_beat_tempo(&mut self, bpm: Option<f64>, swing: Option<f64>) {
        let b = &mut self.beat;
        b.set_tempo(bpm.unwrap_or(b.bpm), swing.unwrap_or(b.swing));
    }

    /// Start or stop the sequencer. Stopping also silences hits already scheduled.
    pub fn set_beat_playing(&mut self, playing: bool) {
        if playing && !self.beat.playing {
            self.beat.start(self.voice.clock);
        }
        if !playing && self.beat.playing {
            self.beat.stop();
            // hits already scheduled within the horizon would still sound
            self.voice.cancel_score();
        }
    }

    pub fn beat(&self) -> &BeatPlayer {
        &self.beat
    }

    /// Run the sequencer from a host's transport for this block: see [`BeatPlayer::follow`].
    pub fn beat_follow(&mut self, beats: f64, beats_end: f64, bpm: f64, delay: f64) {
        let voice = &mut self.voice;
        let clock = voice.clock;
        self.beat.follow(clock, beats, beats_end, bpm, delay, &mut |gs| voice.schedule(gs));
    }

    /// Stop following the host. Hits already scheduled would still sound, so they go too.
    pub fn beat_stop_following(&mut self) {
        if self.beat.following() {
            self.beat.stop_following();
            self.voice.cancel_score();
        }
    }

    /// Set-up time this sound needs before its hit (s). No allocation.
    pub fn beat_lead(&mut self, id: &str) -> f64 {
        BeatPlayer::lead_in_with(id, self.body, &mut self.scratch)
    }

    /// Play one sound with its acoustic hit at `hit` on the voice clock, lasting `len` unless it's
    /// released earlier by `tag`. No allocation.
    pub fn beat_hit_at(&mut self, step: &BeatStep, hit: f64, len: f64, tag: Option<f64>) {
        self.scratch.clear();
        self.beat.gestures(step, hit, len, &mut self.scratch);
        if tag.is_some() {
            for g in self.scratch.iter_mut() {
                g.tag = tag;
            }
        }
        self.voice.schedule(&self.scratch);
    }

    /// End the gestures with this tag at this time on the voice clock.
    pub fn release_at(&mut self, tag: f64, t: f64) {
        self.voice.score.release(tag, t);
    }

    /// Play one beatbox sound as soon as the mouth can make it.
    pub fn beat_hit(&mut self, step: &BeatStep) {
        self.scratch.clear();
        let hit = self.voice.clock + BeatPlayer::lead_in_with(step.id.as_str(), self.body, &mut self.scratch);
        self.scratch.clear();
        self.beat.gestures(step, hit, 0.18, &mut self.scratch);
        debug_assert!(self.scratch.len() <= MAX_SOUND_GESTURES);
        self.voice.schedule(&self.scratch);
    }

    /// The beat step under the playhead (−1 when the sequencer is stopped).
    pub fn beat_step(&self) -> i64 {
        self.beat.step_at(self.voice.clock)
    }

    pub fn telemetry(&mut self, out: &mut VoiceTelemetry) {
        self.voice.telemetry(out);
    }
}
