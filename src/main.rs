use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{self, BufRead, Cursor, Write};
use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::Deserialize;
use serde_json::json;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use tinyasr::{DEFAULT_BEAM, Models, SAMPLE_RATE, Transcription, Vad, VadState, Word};

const VAD_CHUNK: usize = 512;
const LID_AUTODOWNLOAD_CONFIDENCE: f32 = 0.55;

struct TranscribeOutcome {
    text: String,
    language: String,
    missing_language: Option<String>,
}

struct Engine {
    models_dir: PathBuf,
    threads: usize,
    loaded_paths: HashSet<PathBuf>,
    packs: Vec<Models>,
    vad: Vad,
    lid: Option<tinyasr::lid::Model>,
    forced_lang: Option<String>,
}

impl Engine {
    fn load(
        models_dir: &Path,
        forced_lang: Option<String>,
        threads: usize,
    ) -> Result<Self, String> {
        let vad_path = models_dir.join("silero_vad.onnx");
        if !vad_path.is_file() {
            return Err(format!("missing VAD model: {}", vad_path.display()));
        }
        let vad_bytes = fs::read(&vad_path).map_err(|e| format!("read vad: {e}"))?;
        let vad = Vad::from_onnx(&vad_bytes).map_err(|e| format!("load vad: {e}"))?;

        let lid_path = models_dir.join("tinylid.bin");
        let lid = if lid_path.is_file() {
            let lid_bytes = fs::read(&lid_path).map_err(|e| format!("read tinylid: {e}"))?;
            let mut m = tinyasr::lid::Model::from_bytes(&lid_bytes)
                .map_err(|e| format!("load tinylid: {e}"))?;
            let _ = m.set_vad(&vad_bytes);
            if threads > 1 {
                m.set_threads(threads);
            }
            Some(m)
        } else {
            None
        };

        let mut eng = Self {
            models_dir: models_dir.to_path_buf(),
            threads,
            loaded_paths: HashSet::new(),
            packs: Vec::new(),
            vad,
            lid,
            forced_lang,
        };
        eng.reload_packs()?;
        Ok(eng)
    }

    fn reload_packs(&mut self) -> Result<usize, String> {
        let vad_path = self.models_dir.join("silero_vad.onnx");
        let para_path = self.models_dir.join("tinypar.tpar");
        let para_opt = para_path.is_file().then_some(para_path.as_path());

        let mut tzf_paths: Vec<PathBuf> = fs::read_dir(&self.models_dir)
            .map_err(|e| format!("read {}: {e}", self.models_dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("tzf"))
            .collect();
        tzf_paths.sort();

        let mut added = 0usize;
        for path in tzf_paths {
            if self.loaded_paths.contains(&path) {
                continue;
            }
            let mut m = Models::load_file(&path, &vad_path)
                .map_err(|e| format!("load {}: {e}", path.display()))?;
            if let Some(p) = para_opt {
                let _ = m.set_para_file(Some(p));
            }
            if self.threads > 1 {
                m.set_threads(self.threads);
            }
            self.packs.push(m);
            self.loaded_paths.insert(path);
            added += 1;
        }
        Ok(added)
    }

    fn has_lang(&self, lang: &str) -> bool {
        let want = lang.trim();
        self.packs.iter().any(|p| {
            p.langs().into_iter().any(|c| {
                c.eq_ignore_ascii_case(want)
                    || c.split(['-', '_'])
                        .next()
                        .is_some_and(|base| base.eq_ignore_ascii_case(want))
            })
        })
    }

    fn transcribe(
        &self,
        audio: &[u8],
        filename: &str,
        media_type: &str,
        lang_hint: Option<&str>,
    ) -> Result<TranscribeOutcome, String> {
        let pcm = decode_audio_16k_mono(audio, filename, media_type)?;
        if pcm.is_empty() {
            return Ok(TranscribeOutcome {
                text: String::new(),
                language: String::new(),
                missing_language: None,
            });
        }
        let detected = self.detect_lang(&pcm, lang_hint);
        if let Some(ref lang) = detected
            && !self.has_lang(lang)
        {
            return Ok(TranscribeOutcome {
                text: String::new(),
                language: lang.clone(),
                missing_language: Some(lang.clone()),
            });
        }
        if self.packs.is_empty() {
            let lang = detected.unwrap_or_else(|| "en".to_string());
            return Ok(TranscribeOutcome {
                text: String::new(),
                language: lang.clone(),
                missing_language: Some(lang),
            });
        }
        let (mut tr, used_lang) = self.open_transcription(detected.as_deref())?;
        tr.push(&pcm);
        tr.finish();
        let words: Vec<Word> = tr.flatten().collect();
        Ok(TranscribeOutcome {
            text: format_words(&words),
            language: used_lang,
            missing_language: None,
        })
    }

    fn detect_lang(&self, pcm: &[f32], req_lang: Option<&str>) -> Option<String> {
        if let Some(lang) = req_lang
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(self.forced_lang.as_deref())
        {
            return Some(lang.to_string());
        }
        let lid = self.lid.as_ref()?;
        let all_lid: Vec<&str> = lid
            .languages()
            .iter()
            .map(String::as_str)
            .filter(|&l| l != "other" && l != "nospeech")
            .collect();
        if let Some((lang, prob)) = lid.detect(pcm, &all_lid)
            && (self.has_lang(&lang)
                || self.packs.is_empty()
                || prob >= LID_AUTODOWNLOAD_CONFIDENCE)
        {
            return Some(lang);
        }
        let loaded_langs: Vec<&str> = self.packs.iter().flat_map(Models::langs).collect();
        if loaded_langs.len() > 1
            && let Some((lang, _)) = lid.detect(pcm, &loaded_langs)
        {
            return Some(lang);
        }
        None
    }

    fn open_transcription(
        &self,
        preferred: Option<&str>,
    ) -> Result<(Transcription<'_>, String), String> {
        for candidate in preferred.into_iter().chain(["en"]) {
            for pack in &self.packs {
                if let Ok(tr) = Transcription::new(pack, candidate, DEFAULT_BEAM) {
                    return Ok((tr, candidate.to_string()));
                }
            }
        }
        let fallback = self.packs[0].langs()[0];
        let tr = Transcription::new(&self.packs[0], fallback, DEFAULT_BEAM)?;
        Ok((tr, fallback.to_string()))
    }
}

fn format_words(words: &[Word]) -> String {
    let mut out = String::new();
    for w in words {
        let t = w.text.trim();
        if t.is_empty() {
            continue;
        }
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(t);
    }
    out
}

/// Decodes WAV, OGG/Opus, MP3, FLAC, or M4A/AAC bytes into mono 16 kHz f32 PCM.
fn decode_audio_16k_mono(
    audio: &[u8],
    filename: &str,
    media_type: &str,
) -> Result<Vec<f32>, String> {
    if audio.is_empty() {
        return Ok(Vec::new());
    }
    let mut hint = Hint::new();
    if let Some(ext) = Path::new(filename).extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    if let Some(mime) = media_type
        .split(';')
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        hint.mime_type(mime);
    }

    let mss = MediaSourceStream::new(Box::new(Cursor::new(audio.to_vec())), Default::default());
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("probe audio: {e}"))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| "no audio track found".to_string())?;
    let track_id = track.id;
    let codec_params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| "missing audio codec parameters".to_string())?
        .clone();
    let mut sample_rate = codec_params.sample_rate.unwrap_or(SAMPLE_RATE);

    let mut codecs = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut codecs);
    codecs.register_audio_decoder_at_tier::<symphonia_opus::OpusDecoder>(Tier::Fallback);
    let mut decoder = codecs
        .make_audio_decoder(&codec_params, &AudioDecoderOptions::default())
        .map_err(|e| format!("create decoder: {e}"))?;

    let mut mono = Vec::new();
    let mut interleaved = Vec::<f32>::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::IoError(e)) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(format!("read packet: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(format!("decode packet: {e}")),
        };
        let spec = decoded.spec();
        if spec.rate() > 0 {
            sample_rate = spec.rate();
        }
        let channels = spec.channels().count().max(1);
        let total = decoded.samples_interleaved();
        if total == 0 {
            continue;
        }
        interleaved.resize(total, 0.0);
        decoded.copy_to_slice_interleaved(&mut interleaved[..total]);
        for frame in interleaved[..total].chunks(channels) {
            mono.push(frame.iter().copied().sum::<f32>() / channels as f32);
        }
    }

    Ok(resample_linear(&mono, sample_rate, SAMPLE_RATE))
}

fn resample_linear(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if input.is_empty() || from_rate == 0 || from_rate == to_rate {
        return input.to_vec();
    }
    let out_len = ((input.len() as u64 * to_rate as u64) / from_rate as u64) as usize;
    let ratio = from_rate as f64 / to_rate as f64;
    (0..out_len)
        .map(|i| {
            let pos = i as f64 * ratio;
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            let s0 = input[idx.min(input.len() - 1)];
            let s1 = input[(idx + 1).min(input.len() - 1)];
            s0 + (s1 - s0) * frac
        })
        .collect()
}

#[derive(Deserialize)]
struct HostMessage {
    #[serde(default)]
    id: String,
    kind: String,
    #[serde(default)]
    payload: serde_json::Value,
}

#[derive(Deserialize)]
struct TranscribePayload {
    #[serde(default)]
    audio: String,
    #[serde(default)]
    filename: String,
    #[serde(default)]
    media_type: String,
    #[serde(default)]
    language: String,
}

#[derive(Deserialize)]
struct VadPayload {
    #[serde(default)]
    session: String,
    #[serde(default)]
    audio: String,
    #[serde(default)]
    reset: bool,
}

#[derive(Default)]
struct VadSession {
    state: VadState,
    pending: Vec<f32>,
    last_prob: f32,
}

fn pcm16_le_to_f32(pcm: &[u8], out: &mut Vec<f32>) {
    let (pairs, _) = pcm.as_chunks::<2>();
    out.reserve(pairs.len());
    for &pair in pairs {
        out.push(f32::from(i16::from_le_bytes(pair)) / 32768.0);
    }
}

fn score_vad(vad: &Vad, sess: &mut VadSession, pcm16: &[u8]) -> f32 {
    pcm16_le_to_f32(pcm16, &mut sess.pending);
    let mut ran = false;
    let mut max_prob = 0.0f32;
    let (chunks, _) = sess.pending.as_chunks::<VAD_CHUNK>();
    let complete = chunks.len() * VAD_CHUNK;
    for chunk in chunks {
        let p = vad.chunk(&mut sess.state, chunk);
        if p > max_prob {
            max_prob = p;
        }
        ran = true;
    }
    if complete > 0 {
        sess.pending.drain(..complete);
    }
    if ran {
        sess.last_prob = max_prob;
    }
    sess.last_prob
}

fn run_extension(engine: &mut Engine) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut vad_sessions: HashMap<String, VadSession> = HashMap::new();

    writeln!(
        out,
        "{}",
        json!({
            "kind": "hello",
            "payload": {
                "name": "tinyasr",
                "vad": true,
                "stt": [{"id": "tinyasr", "name": "TinyASR", "description": "Offline multilingual speech-to-text"}]
            }
        })
    )
    .and_then(|()| out.flush())
    .map_err(|e| format!("write hello: {e}"))?;

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("read stdin: {e}"))?;
        let Ok(msg) = serde_json::from_str::<HostMessage>(line.trim()) else {
            continue;
        };
        let reply = match msg.kind.as_str() {
            "transcribe" => match serde_json::from_value::<TranscribePayload>(msg.payload)
                .map_err(|e| format!("invalid payload: {e}"))
                .and_then(|req| {
                    let audio = BASE64
                        .decode(req.audio.trim())
                        .map_err(|e| format!("invalid base64: {e}"))?;
                    let lang = (!req.language.trim().is_empty()).then_some(req.language.as_str());
                    engine.transcribe(&audio, &req.filename, &req.media_type, lang)
                }) {
                Ok(out) => json!({
                    "id": msg.id,
                    "kind": "reply",
                    "payload": {
                        "text": out.text,
                        "language": out.language,
                        "missing_language": out.missing_language.unwrap_or_default(),
                    }
                }),
                Err(err) => json!({"id": msg.id, "kind": "reply", "error": err}),
            },
            "reload" => match engine.reload_packs() {
                Ok(added) => json!({"id": msg.id, "kind": "reply", "payload": {"added": added}}),
                Err(err) => json!({"id": msg.id, "kind": "reply", "error": err}),
            },
            "vad" => match serde_json::from_value::<VadPayload>(msg.payload)
                .map_err(|e| format!("invalid payload: {e}"))
                .and_then(|req| {
                    let key = if req.session.trim().is_empty() {
                        "default".to_string()
                    } else {
                        req.session.trim().to_string()
                    };
                    if req.reset {
                        vad_sessions.remove(&key);
                        return Ok(0.0f32);
                    }
                    let pcm = BASE64
                        .decode(req.audio.trim())
                        .map_err(|e| format!("invalid base64: {e}"))?;
                    if vad_sessions.len() >= 32 && !vad_sessions.contains_key(&key) {
                        vad_sessions.clear();
                    }
                    let sess = vad_sessions.entry(key).or_default();
                    Ok(score_vad(&engine.vad, sess, &pcm))
                }) {
                Ok(prob) => json!({"id": msg.id, "kind": "reply", "payload": {"prob": prob}}),
                Err(err) => json!({"id": msg.id, "kind": "reply", "error": err}),
            },
            _ => continue,
        };
        writeln!(out, "{reply}")
            .and_then(|()| out.flush())
            .map_err(|e| format!("write reply: {e}"))?;
    }
    Ok(())
}

fn default_models_dir() -> PathBuf {
    if let Ok(v) = env::var("TINYASR_MODELS_DIR")
        && !v.trim().is_empty()
    {
        return PathBuf::from(v.trim());
    }
    if let Ok(exe) = env::current_exe()
        && let Some(voice_dir) = exe.parent().and_then(Path::parent)
    {
        let candidate = voice_dir.join("models").join("tinyasr");
        if candidate.is_dir() {
            return candidate;
        }
    }
    PathBuf::from("models")
}

fn main() {
    let lang = env::var("TINYASR_LANG")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let threads = env::var("TINYASR_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 4))
                .unwrap_or(2)
        });

    let audio_file = env::args().nth(1);
    let mut engine =
        Engine::load(&default_models_dir(), lang.clone(), threads).unwrap_or_else(|e| {
            eprintln!("tinyasr-cli: {e}");
            std::process::exit(1);
        });

    if let Some(path) = audio_file {
        let data = fs::read(&path).unwrap_or_else(|e| {
            eprintln!("tinyasr-cli: read {path}: {e}");
            std::process::exit(1);
        });
        match engine.transcribe(&data, &path, "", lang.as_deref()) {
            Ok(out) if out.missing_language.is_some() => {
                eprintln!(
                    "tinyasr-cli: no .tzf model installed for language {}",
                    out.missing_language.unwrap_or_default()
                );
                std::process::exit(1);
            }
            Ok(out) => println!("{}", out.text),
            Err(e) => {
                eprintln!("tinyasr-cli: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if let Err(e) = run_extension(&mut engine) {
        eprintln!("tinyasr-cli: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm16_wav(samples: &[i16], rate: u32, channels: u16) -> Vec<u8> {
        let data_size = (samples.len() * 2) as u32;
        let block_align = channels * 2;
        let byte_rate = rate * block_align as u32;
        let mut out = Vec::with_capacity(44 + data_size as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_size).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_size.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn decodes_stereo_48k_wav_to_mono_16k() {
        let mut stereo = Vec::with_capacity(96);
        for _ in 0..48 {
            stereo.push(16384i16);
            stereo.push(0i16);
        }
        let wav = make_pcm16_wav(&stereo, 48_000, 2);
        let pcm = decode_audio_16k_mono(&wav, "clip.wav", "audio/wav").unwrap();
        assert_eq!(pcm.len(), 16);
        for s in pcm {
            assert!((s - 0.25).abs() < 1e-3, "got {s}");
        }
    }

    #[test]
    fn formats_joined_and_spaced_words() {
        let words = vec![
            Word {
                text: "Hello".into(),
                start: 0.0,
                end: 0.4,
                join: false,
            },
            Word {
                text: "world!".into(),
                start: 0.4,
                end: 0.8,
                join: false,
            },
            Word {
                text: "你".into(),
                start: 0.9,
                end: 1.0,
                join: false,
            },
            Word {
                text: "好".into(),
                start: 1.0,
                end: 1.1,
                join: true,
            },
        ];
        assert_eq!(format_words(&words), "Hello world! 你好");
    }

    #[test]
    fn converts_pcm16_le_to_f32() {
        let mut pcm = Vec::new();
        for s in [0i16, 16384, -16384, 32767] {
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        let mut out = Vec::new();
        pcm16_le_to_f32(&pcm, &mut out);
        assert_eq!(out.len(), 4);
        assert!((out[0] - 0.0).abs() < 1e-5);
        assert!((out[1] - 0.5).abs() < 1e-5);
        assert!((out[2] + 0.5).abs() < 1e-5);
        assert!((out[3] - (32767.0 / 32768.0)).abs() < 1e-5);
    }
}
