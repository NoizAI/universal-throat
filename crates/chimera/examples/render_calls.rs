//! Render each creature call in complete isolation (fresh `CreatureVoice` per call, no 1.2 s
//! test tone, no inter-call parameter bleed) plus a clean concatenated reel per creature.
//!
//! Usage: `cargo run --release -q -p chimera --example render_calls -- <outdir> [id ...]`

use chimera::creatures::{CREATURES, CreatureVoice, creature_by_id};
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const FS: f64 = 48000.0;

fn write_wav_pcm16(path: &Path, samples: &[f32], fs: u32) -> std::io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    let data_bytes = (samples.len() * 2) as u32;
    w.write_all(b"RIFF")?;
    w.write_all(&(36 + data_bytes).to_le_bytes())?;
    w.write_all(b"WAVEfmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&1u16.to_le_bytes())?; // mono
    w.write_all(&fs.to_le_bytes())?;
    w.write_all(&(fs * 2).to_le_bytes())?;
    w.write_all(&2u16.to_le_bytes())?;
    w.write_all(&16u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    for &s in samples {
        let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        let v = (clamped * 32767.0).round() as i16;
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()
}

fn main() {
    chimera::creatures::init();
    let args: Vec<String> = env::args().skip(1).collect();
    let out_dir = args.first().map(String::as_str).unwrap_or("out/creatures_isolated");
    fs::create_dir_all(out_dir).expect("create out_dir");

    let ids: Vec<&str> = if args.len() > 1 {
        args[1..].iter().map(String::as_str).collect()
    } else {
        CREATURES.iter().map(|c| c.id).collect()
    };

    let gap = vec![0.0f32; (0.55 * FS) as usize];
    for id in ids {
        let def = creature_by_id(id).unwrap_or_else(|| panic!("unknown creature {id}"));
        let mut reel: Vec<f32> = Vec::new();
        let t0 = Instant::now();
        for (ci, call) in def.calls.iter().enumerate() {
            let mut v = CreatureVoice::new(def, FS, &[]);
            // 40 ms clean preroll so initial target smoothing never clicks
            let mut pre = vec![0.0f32; (0.04 * FS) as usize];
            v.render(&mut pre);
            v.play_call(ci, None, 1.0);
            let dur = call.keys.last().map_or(1.0, |k| k.t) + 0.45;
            let n = (dur * FS).round() as usize;
            let mut buf = vec![0.0f32; n];
            for block in buf.chunks_mut(128) {
                v.render(block);
            }
            let bad = buf.iter().filter(|x| !x.is_finite()).count();
            let peak = buf.iter().fold(0.0f64, |m, &x| m.max((x as f64).abs()));
            let rms = (buf.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / buf.len().max(1) as f64).sqrt();
            let rms_db = 20.0 * (rms + 1e-12).log10();
            let p = Path::new(out_dir).join(format!("{id}_{}.wav", call.id));
            write_wav_pcm16(&p, &buf, FS as u32).expect("write call wav");
            println!("{id:<10} {:<10} dur={dur:4.2}s  rms={rms_db:5.1} dB  peak={peak:.3}  bad={bad}", call.id);
            if ci > 0 {
                reel.extend_from_slice(&gap);
            }
            reel.extend_from_slice(&buf);
        }
        let reel_path = Path::new(out_dir).join(format!("{id}_reel.wav"));
        write_wav_pcm16(&reel_path, &reel, FS as u32).expect("write reel wav");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rt = 100.0 * (ms / 1000.0) / (reel.len() as f64 / FS);
        println!("=> {id} reel: {:.2}s in {ms:.0} ms ({rt:.1}% RT)\n", reel.len() as f64 / FS);
    }
}

