//! The main thread's JSON calls: `chimera_call` takes `{"fn": name, ...args}` as UTF-8 JSON in a
//! buffer from `chimera_alloc`, and leaves the JSON result (or `{"error": message}`) in a buffer
//! read with `chimera_result_ptr`/`chimera_result_len`, valid until the next call. Nothing here
//! runs on the audio thread: these calls allocate.

use chimera::airway::frequency::{find_peaks, transfer_function};
use chimera::anatomy::human::{BodyMix, HumanArtic, HumanFrame};
use chimera::control::beat_player::BeatPlayer;
use chimera::creatures::voice::CreatureVoice;
use chimera::math;
use chimera::phonetics::beatbox::{self, BeatStep};
use chimera::phonetics::cjk_prosody::{JaLexicon, JaProsodyModel, ZhProsodyModel};
use chimera::phonetics::conformer::{
    CavitySpanProbe, ConformerModel, EmotionProsodyConfig, ExternalProsodyOverride, ProsodyConfig,
    apply_emotion_prosody, apply_external_override, build_cavity_text_spans, sample_plan_f0_frames,
};
use chimera::phonetics::planner::{self, PhraseInput, PlanOptions};
use chimera::phonetics::sing::{self, MelismaOptions, NoteOnOptions, SongOptions, SungNote};
use chimera::phonetics::english::{EnglishG2P, Phrase};
use chimera::phonetics::linear_tagger::LinearModel;
use chimera::phonetics::mandarin::MandarinLexicon;
use chimera::phonetics::syllables::{Lang, lyrics_in};
use chimera::phonetics::{Segment, Syllable, finnish, ipa, songs, turkish, vowel_data};
use chimera::voice::human_airway::HumanAirway;
use chimera::voice::profile::{Emotion, VoiceProfile};
use serde_json::{Value, json};
use std::cell::RefCell;

struct Model {
    id: usize,
    body: BodyMix,
    fs: f64,
    airway: HumanAirway,
}

#[derive(Default)]
struct State {
    result: Vec<u8>,
    /// the page's models; a body is continuous, so the page drops the ones it no longer keeps
    /// (`dropModel`, from `useModel.ts`)
    models: Vec<Model>,
    next_model: usize,
    /// the page's English G2P (one dictionary, loaded once)
    g2p: EnglishG2P,
    /// the Mandarin front end's lexicon (loaded once, when lyrics first need it)
    mandarin: MandarinLexicon,
    /// spoken-Japanese segmentation (`public/data/nlp-ja.bin.gz`), loaded with the lexicon's twin
    ja: Option<LinearModel>,
    /// spoken-English neural prosody & coarticulation (`public/data/prosody-en.chcf.gz`), loaded
    /// alongside CMUdict when the page prepares English reading
    en_prosody: Option<ConformerModel>,
    /// spoken-English distilled neural semantic encoder (`public/data/sem-en.chsm.gz`, `CHSM0001`)
    en_semantic: Option<std::sync::Arc<chimera::phonetics::semantic::SemanticModel>>,
    /// spoken-Mandarin pure-Rust neural prosody (`public/data/prosody-zh.chcz.gz`)
    zh_prosody: Option<ZhProsodyModel>,
    /// spoken-Japanese pure-Rust MeCab-lite kanji/accent lexicon (`public/data/ja-lexicon.bin.gz`)
    ja_lex: Option<JaLexicon>,
    /// spoken-Japanese pure-Rust neural prosody (`public/data/prosody-ja.chcj.gz`)
    ja_prosody: Option<JaProsodyModel>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

type Res = Result<Value, String>;

fn arg<T: serde::de::DeserializeOwned>(req: &Value, key: &str) -> Result<T, String> {
    serde_json::from_value(req.get(key).cloned().unwrap_or(Value::Null)).map_err(|e| format!("{key}: {e}"))
}

fn to_json<T: serde::Serialize>(v: &T) -> Res {
    serde_json::to_value(v).map_err(|e| e.to_string())
}

fn b64_val(c: u8) -> Result<u8, String> {
    Ok(match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => return Err("segmenter: bad base64".into()),
    })
}

fn decode_b64(s: &str) -> Result<Vec<u8>, String> {
    let bytes: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    if bytes.len() % 4 != 0 {
        return Err("segmenter: bad base64 length".into());
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks(4) {
        let (a, b, c, d) = (chunk[0], chunk[1], chunk[2], chunk[3]);
        let av = b64_val(a)?;
        let bv = b64_val(b)?;
        out.push((av << 2) | (bv >> 4));
        if c != b'=' {
            let cv = b64_val(c)?;
            out.push((bv << 4) | (cv >> 2));
            if d != b'=' {
                let dv = b64_val(d)?;
                out.push((cv << 6) | dv);
            }
        }
    }
    Ok(out)
}

fn model<'a>(st: &'a mut State, req: &Value) -> Result<&'a mut Model, String> {
    let id: usize = arg(req, "model")?;
    st.models.iter_mut().find(|m| m.id == id).ok_or_else(|| format!("no model {id}"))
}

fn dispatch(st: &mut State, req: &Value) -> Res {
    let name = req.get("fn").and_then(Value::as_str).ok_or("missing fn")?;
    match name {
        "version" => Ok(json!({ "layout": crate::LAYOUT_VERSION, "crate": env!("CARGO_PKG_VERSION") })),
        "catalog" => catalog(),
        // ---------------------------------------------------------------- the anatomy model
        "model" => {
            // the main-thread mirror of the worklet's airway: same topology and node counts
            let body: BodyMix = arg(req, "body")?;
            let fs: f64 = arg(req, "sampleRate")?;
            let m = chimera::voice::human_voice::oversample_for(fs) as f64;
            let i = match st.models.iter().position(|x| x.body == body && x.fs == fs * m) {
                Some(i) => i,
                None => {
                    st.models.push(Model { id: st.next_model, body, fs: fs * m, airway: HumanAirway::new(fs * m, body.body()) });
                    st.next_model += 1;
                    st.models.len() - 1
                }
            };
            let (id, a) = (st.models[i].id, &st.models[i].airway);
            Ok(json!({
                "model": id,
                "body": a.body,
                "nPh": a.n_ph,
                "nOr": a.n_or,
                "pharynxBranches": { "base": a.pharynx.branch_base, "n": a.pharynx.n },
                "oralBranches": { "base": a.oral.branch_base, "n": a.oral.n },
                "glottisPort": a.glottis_port,
            }))
        }
        "dropModel" => {
            let id: usize = arg(req, "model")?;
            st.models.retain(|m| m.id != id);
            Ok(Value::Null)
        }
        "restTip" => to_json(&chimera::anatomy::human::rest_tip(arg(req, "jaw")?, arg(req, "tbX")?, arg(req, "tbY")?)),
        "frame" => {
            let a: HumanArtic = arg(req, "artic")?;
            let m = model(st, req)?;
            let f: HumanFrame = m.airway.tract.compute_new(&a);
            serde_json::to_value(&f).map_err(|e| e.to_string())
        }
        "apply" => {
            let a: HumanArtic = arg(req, "artic")?;
            let m = model(st, req)?;
            m.airway.apply(&a, 0.0);
            let air = &m.airway;
            Ok(json!({ "phAreas": air.ph_areas, "orAreas": air.or_areas, "phLen": air.ph_len, "orLen": air.or_len }))
        }
        "transfer" => {
            // the vocal-tract transfer function the UI draws, and its formants: 360 log-spaced
            // frequencies 60 Hz–8 kHz, injected at the first pharynx node, the glottis port cut
            let a: HumanArtic = arg(req, "artic")?;
            let m = model(st, req)?;
            m.airway.apply(&a, 0.0);
            let el = m.airway.net.linear_elements();
            let freqs: Vec<f64> = (0..360).map(|i| 60.0 * math::pow(8000.0 / 60.0, i as f64 / 359.0)).collect();
            let h = transfer_function(&el, m.airway.pharynx.first_node(), &freqs, &[m.airway.glottis_port]);
            let db: Vec<f64> = h.mag.iter().map(|x| 20.0 * math::log10(x + 1e-12)).collect();
            let formants: Vec<f64> = find_peaks(&freqs, &h.mag, 150.0).iter().map(|p| p.freq).take(5).collect();
            Ok(json!({ "freqs": freqs, "db": db, "formants": formants }))
        }
        // ---------------------------------------------------------------- text → phonemes
        "tokenizeIpa" => to_json(&ipa::tokenize_ipa(&arg::<String>(req, "text")?)),
        // what tokenizeIpa leaves out of the text without a word: { unknown, noSound, ignoredMarks }
        "skippedIpa" => to_json(&ipa::skipped_ipa(&arg::<String>(req, "text")?)),
        "g2pLoad" => {
            st.g2p.load_dict(&arg::<String>(req, "text")?);
            Ok(json!(true))
        }
        // raw CHGP0001 bytes, base64, already decompressed by the page (g2p-en.chgp.gz)
        "g2pNeuralLoad" => {
            let raw = decode_b64(&arg::<String>(req, "b64")?)?;
            st.g2p.load_neural_g2p(&raw)?;
            Ok(json!(true))
        }
        // raw CHCF0001/CHCF0002 bytes, base64, already decompressed by the page (prosody-en.chcf.gz)
        "enProsodyLoad" => {
            let raw = decode_b64(&arg::<String>(req, "b64")?)?;
            let mut model = ConformerModel::from_bytes_without_cavity(&raw)?;
            model.set_semantic_model(st.en_semantic.clone());
            st.en_prosody = Some(model);
            Ok(json!(true))
        }
        "enProsodyClear" => {
            st.en_prosody = None;
            Ok(json!(true))
        }
        "enSemanticClear" => {
            st.en_semantic = None;
            if let Some(ref mut m) = st.en_prosody {
                m.set_semantic_model(None);
            }
            Ok(json!(true))
        }
        "enCavityLen" => {
            let n = st.en_prosody.as_ref().map(|m| m.cavity_len()).unwrap_or(0);
            Ok(json!(n))
        }
        "enCavityOffset" => {
            let off = st.en_prosody.as_ref().map(|m| m.cavity_offset()).unwrap_or(0);
            Ok(json!(off))
        }
        // Pure-Rust CHCF0002 zero-auto-cut neural phrasing (returns null if HeadPause isn't loaded)
        "enRephraseRaw" => {
            let Some(ref model) = st.en_prosody else { return Ok(json!(null)); };
            if !model.has_pause() {
                return Ok(json!(null));
            }
            let phrases: Vec<chimera::phonetics::english::Phrase> = arg(req, "phrases")?;
            let female: bool = arg::<Option<bool>>(req, "female")?.unwrap_or(false);
            to_json(&model.rephrase_english_raw(&phrases, female))
        }
        "enRefinePhrases" => {
            let phrases: Vec<chimera::phonetics::english::Phrase> = arg(req, "phrases")?;
            to_json(&chimera::phonetics::conformer::refine_english_phrases_for_neural(&phrases))
        }
        "g2pPhrases" => to_json(&st.g2p.to_phrases(&arg::<String>(req, "text")?)),
        "g2pPhrasesRaw" => to_json(&st.g2p.to_phrases_raw(&arg::<String>(req, "text")?)),
        "g2pWord" => to_json(&st.g2p.word(&arg::<String>(req, "word")?, arg::<Option<bool>>(req, "reduce")?.unwrap_or(true))),
        "zhLoad" => {
            st.mandarin.load(&arg::<String>(req, "text")?);
            Ok(json!(true))
        }
        // raw LTAG bytes, base64, already decompressed by the page (nlp-zh.bin.gz)
        "zhSegLoad" => {
            let raw = decode_b64(&arg::<String>(req, "b64")?)?;
            st.mandarin.load_segmenter(&raw)?;
            Ok(json!(true))
        }
        "zhProsodyLoad" => {
            let raw = decode_b64(&arg::<String>(req, "b64")?)?;
            st.zh_prosody = Some(ZhProsodyModel::from_bytes(&raw)?);
            Ok(json!(true))
        }
        "zhProsodyClear" => {
            st.zh_prosody = None;
            Ok(json!(true))
        }
        "planMandarinNeural" => {
            let Some(ref model) = st.zh_prosody else { return Ok(json!(null)); };
            if !st.mandarin.is_loaded() {
                return Ok(json!(null));
            }
            let text = arg::<String>(req, "text")?;
            let options: PlanOptions = arg(req, "options")?;
            let use_default_body = arg::<Option<bool>>(req, "useDefaultBody")?.unwrap_or(true);
            to_json(&model.plan_text(&st.mandarin, &text, &options, use_default_body))
        }
        "jaSegLoad" => {
            let raw = decode_b64(&arg::<String>(req, "b64")?)?;
            let model = LinearModel::parse(raw)?;
            if model.n_tags() != 4 {
                return Err(format!("Japanese segmenter has {} tags, want 4", model.n_tags()));
            }
            st.ja = Some(model);
            Ok(json!(true))
        }
        "jaLexiconLoad" => {
            let raw = decode_b64(&arg::<String>(req, "b64")?)?;
            st.ja_lex = Some(JaLexicon::from_bytes(&raw)?);
            Ok(json!(true))
        }
        "jaProsodyLoad" => {
            let raw = decode_b64(&arg::<String>(req, "b64")?)?;
            st.ja_prosody = Some(JaProsodyModel::from_bytes(&raw)?);
            Ok(json!(true))
        }
        "jaProsodyClear" => {
            st.ja_prosody = None;
            Ok(json!(true))
        }
        "planJapaneseNeural" => {
            let Some(ref model) = st.ja_prosody else { return Ok(json!(null)); };
            let text = arg::<String>(req, "text")?;
            let options: PlanOptions = arg(req, "options")?;
            to_json(&model.plan_text(st.ja_lex.as_ref(), &text, &options))
        }
        "jaPhrases" => {
            let text = arg::<String>(req, "text")?;
            let f0 = arg::<Option<f64>>(req, "f0")?.unwrap_or(168.0);
            to_json(&chimera::phonetics::japanese::speech_phrases(&text, st.ja.as_ref(), f0))
        }
        // every built-in front end: pinyin, English or Turkish (`lang`, the language of
        // Latin-script words; unset: English), Korean, Russian, and Mandarin once its lexicon is loaded
        "lyricsToSyllables" => to_json(&lyrics_in(&arg::<String>(req, "text")?, &st.g2p, &st.mandarin, arg::<Option<Lang>>(req, "lang")?.unwrap_or_default())),
        // Turkish and Finnish need no dictionary: their spelling rules are the G2P
        "trPhrases" => to_json(&turkish::to_phrases(&arg::<String>(req, "text")?)),
        "fiPhrases" => to_json(&finnish::to_phrases(&arg::<String>(req, "text")?)),
        // Han characters and toned pinyin, spoken: tones are pitch around `f0`, not a melody
        "zhPhrases" => {
            let text = arg::<String>(req, "text")?;
            let f0 = arg::<Option<f64>>(req, "f0")?.unwrap_or(168.0);
            let syls = lyrics_in(&text, &st.g2p, &st.mandarin, Lang::En);
            to_json(&chimera::phonetics::mandarin::speech_phrases(&text, &syls, f0))
        }
        // ---------------------------------------------------------------- creatures
        "creaturePreview" => {
            let id: String = arg(req, "id")?;
            let def = chimera::creatures::creature_by_id(&id).ok_or_else(|| format!("no creature {id}"))?;
            let params: std::collections::BTreeMap<String, f64> = arg::<Option<_>>(req, "params")?.unwrap_or_default();
            let initial: Vec<(usize, f64)> = params.iter().filter_map(|(k, v)| def.param_index(k).map(|i| (i, *v))).collect();
            let mut c = CreatureVoice::new(def, 48000.0, &initial);
            let mut t = c.new_telemetry();
            c.telemetry(&mut t);
            to_json(&t)
        }
        // ---------------------------------------------------------------- planning (speech, song)
        "planUtterance" => to_json(&planner::plan_utterance(&arg::<Vec<Segment>>(req, "segments")?, &arg::<PlanOptions>(req, "options")?)),
        // how many planned segments each segment becomes (a diphthong plans as its two vowels),
        // so the UI can find a word's span in a plan's timeline
        "plannedCounts" => to_json(&arg::<Vec<String>>(req, "ipa")?.iter().map(|s| planner::expand(s).map_or(1, |p| p.len())).collect::<Vec<_>>()),
        "planPhrasesBase" => {
            let phrases: Vec<PhraseInput> = arg(req, "phrases")?;
            let options: PlanOptions = arg(req, "options")?;
            let plan = planner::plan_phrases(&phrases, &options);
            let is_female = options.body.female >= 0.5 || options.f0.is_some_and(|f| f > 145.0);
            let base_f0 = options.f0.unwrap_or(if is_female { 168.0 } else { 84.5 });
            let f0_frames = sample_plan_f0_frames(&plan, base_f0);
            Ok(json!({ "plan": plan, "f0Frames": f0_frames }))
        }
        "planPhrasesWithOverride" => {
            let phrases: Vec<PhraseInput> = arg(req, "phrases")?;
            let options: PlanOptions = arg(req, "options")?;
            let ov: ExternalProsodyOverride = arg(req, "override")?;
            let mut plan = planner::plan_phrases(&phrases, &options);
            apply_external_override(&mut plan, &ov);
            if let Some(emo_s) = arg::<Option<String>>(req, "emotion")? {
                let emo_int = arg::<Option<f64>>(req, "emotionIntensity")?.unwrap_or(1.0);
                if let Some(ep) = Emotion::parse(&emo_s)
                    .and_then(|e| EmotionProsodyConfig::for_emotion_with_intensity(e, emo_int))
                {
                    let is_female = options.body.female >= 0.5 || options.f0.is_some_and(|f| f > 145.0);
                    let base_f0 = options.f0.unwrap_or(if is_female { 168.0 } else { 84.5 });
                    let full_phrases: Vec<Phrase> = phrases
                        .iter()
                        .map(|p| Phrase {
                            segments: p.segments.clone(),
                            intonation: p.intonation.unwrap_or(chimera::phonetics::Intonation::Statement),
                            pause: p.pause.unwrap_or(0.3),
                            words: Vec::new(),
                        })
                        .collect();
                    apply_emotion_prosody(&mut plan, &full_phrases, base_f0, &ep);
                }
            }
            if options.english_speech
                && !options.ipa_input
                && !options.sung.unwrap_or(false)
                && !options.open_end.unwrap_or(false)
            {
                plan.cavity_spans = cavity_spans_for_inputs(&phrases, &plan);
            }
            to_json(&plan)
        }
        "planPhrases" => {
            let phrases: Vec<PhraseInput> = arg(req, "phrases")?;
            let options: PlanOptions = arg(req, "options")?;
            let mut plan = planner::plan_phrases(&phrases, &options);
            if let Some(model) = st.en_prosody.as_ref() {
                if options.english_speech
                    && !options.ipa_input
                    && !options.sung.unwrap_or(false)
                    && !options.open_end.unwrap_or(false)
                {
                    let words_per_phrase: Vec<Vec<String>> = req
                        .get("phrases")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .map(|item| {
                                    item.get("words")
                                        .and_then(Value::as_array)
                                        .map(|ws| {
                                            ws.iter()
                                                .filter_map(|w| w.as_str().map(str::to_string))
                                                .collect()
                                        })
                                        .unwrap_or_default()
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let full_phrases: Vec<Phrase> = phrases
                        .iter()
                        .enumerate()
                        .map(|(i, p)| Phrase {
                            segments: p.segments.clone(),
                            intonation: p.intonation.unwrap_or(chimera::phonetics::Intonation::Statement),
                            pause: p.pause.unwrap_or(0.3),
                            words: words_per_phrase.get(i).cloned().unwrap_or_default(),
                        })
                        .collect();
                    let is_female = options.body.female >= 0.5 || options.f0.is_some_and(|f| f > 145.0);
                    let base_f0 = options.f0.unwrap_or(if is_female { 168.0 } else { 84.5 });
                    let mut cfg = ProsodyConfig::default();
                    if let Some(eb) = arg::<Option<f64>>(req, "endBreath")? {
                        if eb.is_finite() {
                            cfg.end_br = eb.clamp(0.62, 1.05);
                        }
                    }
                    if let Some(fg) = arg::<Option<f64>>(req, "f0Gain")? {
                        if fg.is_finite() {
                            cfg.post_ac_gain *= fg.clamp(0.55, 2.20);
                        }
                    }
                    model.apply_english_prosody(&full_phrases, &mut plan, is_female, base_f0, false, &cfg);
                }
            }
            if let Some(emo_s) = arg::<Option<String>>(req, "emotion")? {
                let emo_int = arg::<Option<f64>>(req, "emotionIntensity")?.unwrap_or(1.0);
                if let Some(ep) = Emotion::parse(&emo_s)
                    .and_then(|e| EmotionProsodyConfig::for_emotion_with_intensity(e, emo_int))
                {
                    let is_female = options.body.female >= 0.5 || options.f0.is_some_and(|f| f > 145.0);
                    let base_f0 = options.f0.unwrap_or(if is_female { 168.0 } else { 84.5 });
                    let full_phrases: Vec<Phrase> = phrases
                        .iter()
                        .map(|p| Phrase {
                            segments: p.segments.clone(),
                            intonation: p.intonation.unwrap_or(chimera::phonetics::Intonation::Statement),
                            pause: p.pause.unwrap_or(0.3),
                            words: Vec::new(),
                        })
                        .collect();
                    apply_emotion_prosody(&mut plan, &full_phrases, base_f0, &ep);
                }
            }
            if options.english_speech
                && !options.ipa_input
                && !options.sung.unwrap_or(false)
                && !options.open_end.unwrap_or(false)
            {
                plan.cavity_spans = cavity_spans_for_inputs(&phrases, &plan);
            }
            to_json(&plan)
        }
        "applyEmotion" => {
            let prof = arg::<Option<VoiceProfile>>(req, "profile")?.unwrap_or_default();
            let emo_str = arg::<String>(req, "emotion")?;
            let emo = Emotion::parse(&emo_str).ok_or_else(|| {
                format!("unknown emotion {emo_str:?}; available: {}", Emotion::NAMES.join(", "))
            })?;
            let is_female = arg::<Option<bool>>(req, "isFemale")?.unwrap_or(false);
            let intensity = arg::<Option<f64>>(req, "intensity")?.unwrap_or(1.0);
            to_json(&prof.apply_emotion_with_intensity(emo, is_female, intensity))
        }
        "planSong" => to_json(&sing::plan_song(&arg::<Vec<SungNote>>(req, "notes")?, &arg::<SongOptions>(req, "options")?)),
        "planNoteOn" => to_json(&sing::plan_note_on(&arg::<Syllable>(req, "syl")?, arg(req, "midi")?, &arg::<NoteOnOptions>(req, "options")?)),
        "planNoteOff" => to_json(&sing::plan_note_off(&arg::<Syllable>(req, "syl")?, arg(req, "midi")?, arg::<BodyMix>(req, "body")?)),
        "planMelisma" => to_json(&sing::plan_melisma(arg(req, "midi")?, &arg::<MelismaOptions>(req, "options")?)),
        // ---------------------------------------------------------------- beatbox
        "parseBeat" => to_json(&beatbox::parse_beat(&arg::<String>(req, "text")?)),
        "formatBeat" => Ok(Value::String(beatbox::format_beat(&arg::<Vec<Option<BeatStep>>>(req, "steps")?))),
        "beatReady" => to_json(&beatbox::beat_ready(arg::<BodyMix>(req, "body")?)),
        "leadIn" => Ok(json!(BeatPlayer::lead_in(&arg::<String>(req, "id")?, arg::<BodyMix>(req, "body")?))),
        _ => Err(format!("unknown fn {name}")),
    }
}

fn cavity_spans_for_inputs(phrases: &[PhraseInput], plan: &chimera::phonetics::Plan) -> Vec<[f64; 17]> {
    let span_phrases: Vec<Phrase> = phrases
        .iter()
        .map(|p| Phrase {
            segments: p.segments.clone(),
            intonation: p.intonation.unwrap_or(chimera::phonetics::Intonation::Statement),
            pause: p.pause.unwrap_or(0.3),
            words: Vec::new(),
        })
        .collect();
    build_cavity_text_spans(&span_phrases, plan)
}

/// Everything constant the UI needs: articulators, bodies, defaults, sound catalogues.
fn catalog() -> Res {
    use chimera::anatomy::human::{ArticKey, BODY_CHILD, BODY_FEMALE, BODY_MALE, NEUTRAL};
    use chimera::control::articulators::ARTIC_SPECS;
    use chimera::voice::human_voice::DEFAULT_SOURCE;
    let specs: serde_json::Map<String, Value> = ArticKey::ALL.iter().map(|k| (k.name().to_string(), serde_json::to_value(ARTIC_SPECS[k.index()]).unwrap())).collect();
    let vowels: serde_json::Map<String, Value> = planner::vowel_table()
        .iter()
        .map(|(body, t)| (body.clone(), Value::Object(t.iter().map(|(ipa, v)| (ipa.clone(), json!({ "artic": v.artic, "formants": v.formants }))).collect())))
        .collect();
    Ok(json!({
        "neutral": NEUTRAL,
        "bodies": { "male": BODY_MALE, "female": BODY_FEMALE, "child": BODY_CHILD },
        "articKeys": ArticKey::NAMES,
        "articSpecs": specs,
        "defaultSource": DEFAULT_SOURCE,
        "exhaleLabel": planner::EXHALE_LABEL,
        "bassNote": beatbox::BASS_NOTE,
        "beatSounds": &beatbox::BEAT_SOUNDS[..],
        "beatPresets": &beatbox::BEAT_PRESETS[..],
        "vowelTargets": vowels,
        "consonantSymbols": chimera::phonetics::inventory::consonant_symbols(),
        "demoSongs": songs::DEMO_SONGS,
        "vowels": vowel_data::VOWELS,
        "creatures": &chimera::creatures::CREATURES[..],
    }))
}

/// Put a call's result (or error) in the result buffer; 0 on success, 1 on error.
pub(crate) fn set_result(out: Res) -> u32 {
    let (code, v) = match out {
        Ok(v) => (0, v),
        Err(e) => (1, json!({ "error": e })),
    };
    STATE.with(|s| s.borrow_mut().result = serde_json::to_vec(&v).unwrap_or_else(|_| b"{\"error\":\"unserialisable result\"}".to_vec()));
    code
}

/// Run one JSON call (see the module docs). Returns 0 on success, 1 if the result is an error.
///
/// # Safety
/// `ptr..ptr+len` must be readable (a buffer from `chimera_alloc`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chimera_call(ptr: *const u8, len: usize) -> u32 {
    let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let out = match serde_json::from_slice::<Value>(bytes) {
            Err(e) => Err(format!("bad request: {e}")),
            Ok(req) => dispatch(&mut st, &req),
        };
        let (code, v) = match out {
            Ok(v) => (0, v),
            Err(e) => (1, json!({ "error": e })),
        };
        st.result = serde_json::to_vec(&v).unwrap_or_else(|_| b"{\"error\":\"unserialisable result\"}".to_vec());
        code
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn chimera_result_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().result.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn chimera_result_len() -> usize {
    STATE.with(|s| s.borrow().result.len())
}

/// Probe a leading slice of a `CHCF0001`/`CHCF0002` prosody blob to locate the embedded cavity
/// block without allocating or decoding any weights. Leaves JSON in the result buffer:
/// `{"status":"cavity","offset":N,"len":M}`, `{"status":"none"}`, or `{"status":"more"}`.
/// Returns 0 on success, 1 on invalid header.
///
/// # Safety
/// `ptr..ptr+len` must be readable (a buffer from `chimera_alloc`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chimera_en_prosody_probe(ptr: *const u8, len: usize) -> u32 {
    if ptr.is_null() || len == 0 {
        return set_result(Ok(json!({ "status": "more" })));
    }
    let prefix = unsafe { core::slice::from_raw_parts(ptr, len) };
    match ConformerModel::probe_cavity_span(prefix) {
        CavitySpanProbe::NeedMore => set_result(Ok(json!({ "status": "more" }))),
        CavitySpanProbe::NoCavity => set_result(Ok(json!({ "status": "none" }))),
        CavitySpanProbe::Cavity { offset, len } => set_result(Ok(json!({ "status": "cavity", "offset": offset, "len": len }))),
        CavitySpanProbe::Invalid(e) => set_result(Err(e)),
    }
}

/// Load `CHCF0001`/`CHCF0002` prosody weights directly from raw WASM memory without base64/JSON
/// encoding and without copying or parsing the embedded `CHCV*` cavity payload.
/// - When `cav_len > 0`, `head_ptr[..head_len]` is `bytes[..cavity_offset]` and
///   `tail_ptr[..tail_len]` is `bytes[cavity_offset + cav_len..]` (may be empty if no trailing V5).
/// - When `cav_len == 0`, `head_ptr[..head_len]` is the entire `CHCF*` blob.
/// Returns 0 on success, 1 on error (detail in result buffer).
///
/// # Safety
/// `head_ptr..head_ptr+head_len` and (when `tail_len > 0`) `tail_ptr..tail_ptr+tail_len` must be readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chimera_en_prosody_load_split(
    head_ptr: *const u8,
    head_len: usize,
    cav_len: usize,
    tail_ptr: *const u8,
    tail_len: usize,
) -> u32 {
    if head_ptr.is_null() || head_len == 0 {
        return set_result(Err("empty prosody head buffer".into()));
    }
    let head = unsafe { core::slice::from_raw_parts(head_ptr, head_len) };
    let tail = if tail_ptr.is_null() || tail_len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(tail_ptr, tail_len) }
    };
    let parsed = if cav_len > 0 {
        ConformerModel::from_bytes_split(head, cav_len, tail)
    } else {
        ConformerModel::from_bytes_without_cavity(head)
    };
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let (code, v) = match parsed {
            Ok(mut m) => {
                let off = m.cavity_offset();
                let len = m.cavity_len();
                m.set_semantic_model(st.en_semantic.clone());
                st.en_prosody = Some(m);
                (0, json!({ "offset": off, "len": len }))
            }
            Err(e) => (1, json!({ "error": e })),
        };
        st.result = serde_json::to_vec(&v).unwrap_or_else(|_| b"{\"error\":\"unserialisable result\"}".to_vec());
        code
    })
}

/// Load `CHSM0001` neural semantic encoder weights directly from raw WASM memory without base64/JSON
/// overhead, attaching it to `en_prosody` immediately if already loaded (or whenever it loads later).
/// Returns 0 on success, 1 on error (detail in result buffer).
///
/// # Safety
/// `ptr..ptr+len` must be readable (a buffer from `chimera_alloc`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chimera_en_semantic_load(ptr: *const u8, len: usize) -> u32 {
    if ptr.is_null() || len == 0 {
        return set_result(Err("empty semantic buffer".into()));
    }
    let raw = unsafe { core::slice::from_raw_parts(ptr, len) };
    match chimera::phonetics::semantic::SemanticModel::from_bytes(raw) {
        Ok(sm) => {
            let arc = std::sync::Arc::new(sm);
            STATE.with(|s| {
                let mut st = s.borrow_mut();
                if let Some(ref mut m) = st.en_prosody {
                    m.set_semantic_model(Some(arc.clone()));
                }
                st.en_semantic = Some(arc);
                st.result = b"{\"ok\":true}".to_vec();
            });
            0
        }
        Err(e) => set_result(Err(e)),
    }
}
