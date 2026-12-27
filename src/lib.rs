//! Native CPU inference for the OpenMOSS MOSS-SoundEffect-v2.0 checkpoint.

use std::{collections::BTreeSet, fs, path::{Path, PathBuf}};

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Tensor};
#[cfg(test)]
use candle_core::Device;
use mage_inference::candle09::device;
use candle_nn::VarBuilder;
use candle_transformers::models::qwen3;
use mage_inference::noise::Noise;
use tokenizers::Tokenizer;

mod dac;
mod dit;

pub const SAMPLE_RATE: usize = 48_000;
const TEXT_LEN: usize = 512;
const WINDOW_SECONDS: usize = 30;

#[derive(Debug)]
pub struct Request<'a> {
    pub prompt: &'a str,
    pub seconds: f64,
    pub seed: u32,
    pub steps: usize,
    pub guidance: f64,
    pub shift: f64,
}

fn duration_prompt(prompt: &str, seconds: f64) -> String {
    let text = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    format!("{text} duration: {seconds:.1}s")
}

fn encode(
    tokenizer: &Tokenizer,
    mut model: qwen3::Model,
    prompt: &str,
) -> Result<Tensor> {
    let tokens = tokenizer.encode(prompt, true).map_err(anyhow::Error::msg)?;
    let len = tokens.len().min(TEXT_LEN);
    ensure!(len > 0, "empty token sequence");
    let ids = Tensor::new(&tokens.get_ids()[..len], &device()?)?.unsqueeze(0)?;
    // Qwen3 is causal: trailing padding cannot affect any real token.
    Ok(model.forward(&ids, 0)?.pad_with_zeros(1, 0, TEXT_LEN - len)?)
}

fn denoise(model: &dit::Dit, text: &Tensor, mut z: Tensor, sigmas: &[f64], guidance: f64) -> Result<Tensor> {
    let positive = model.context(text)?;
    // The default negative prompt is empty: all 512 hidden states are
    // masked to zero *before* applying the text MLP (which has biases).
    let negative = if guidance == 1. { None } else { Some(model.context(&text.zeros_like()?)?) };
    for pair in sigmas.windows(2) {
        let mut v = model.velocity(&z, pair[0], &positive)?;
        if let Some(ctx) = &negative {
            let uncond = model.velocity(&z, pair[0], ctx)?;
            v = (&uncond + ((v - &uncond)? * guidance)?)?;
        }
        z = (z + (v * (pair[1] - pair[0]))?)?;
    }
    Ok(z)
}

fn config<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

fn text_shards(directory: &Path) -> Result<Vec<PathBuf>> {
    #[derive(serde::Deserialize)]
    struct Index {
        weight_map: std::collections::HashMap<String, String>,
    }
    let single = directory.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let index: Index = config(&directory.join("model.safetensors.index.json"))?;
    let names = index.weight_map.into_values().collect::<BTreeSet<_>>();
    ensure!(!names.is_empty(), "empty text encoder shard index");
    names.into_iter().map(|name| {
        ensure!(Path::new(&name).file_name() == Some(name.as_ref()) && name.ends_with(".safetensors"),
            "invalid text encoder shard name: {name}");
        let path = directory.join(name);
        ensure!(path.is_file(), "missing {}", path.display());
        Ok(path)
    }).collect()
}

fn text_model(config: &qwen3::Config, shards: &[PathBuf]) -> Result<qwen3::Model> {
    // SAFETY: the caller keeps the mapped local weights immutable during inference.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(shards, DType::F32, &device()?)? };
    text_model_from_builder(config, vb)
}

fn text_model_from_builder(config: &qwen3::Config, vb: VarBuilder) -> Result<qwen3::Model> {
    // Candle already prepends "model." for Qwen3ForCausalLM. Only bare
    // Qwen3Model checkpoints need a name translation.
    let vb = if vb.contains_tensor("model.embed_tokens.weight") {
        vb
    } else {
        vb.rename_f(|name| name.strip_prefix("model.").unwrap_or(name).to_owned())
    };
    Ok(qwen3::Model::new(config, vb)?)
}

fn validate_transformer(cfg: &dit::Config) -> Result<()> {
    let architecture = (cfg.dim, cfg.ffn_dim, cfg.num_heads, cfg.num_layers);
    ensure!(
        cfg.in_dim == 128 && cfg.text_dim == 2048 && cfg.freq_dim == 256 && cfg.eps > 0.
            && matches!(architecture, (1408, 7168, 11, 28) | (1536, 8960, 12, 30)),
        "expected a supported MOSS-SoundEffect-v2.0 transformer"
    );
    Ok(())
}

/// Generate a mono waveform using the official v2.0 files. Keep the files
/// immutable for the lifetime of this call (safetensors are memory mapped).
pub fn generate(weights: &Path, r: &Request<'_>) -> Result<Vec<f32>> {
    ensure!(!r.prompt.trim().is_empty(), "prompt cannot be empty");
    let seconds = r.seconds;
    ensure!((0.1..=30.).contains(&seconds), "seconds must be in 0.1..=30");
    ensure!(r.guidance.is_finite(), "guidance must be finite");
    let sigmas = schedule(r.steps, r.shift)?;
    let cfg: dit::Config = config(&weights.join("transformer/config.json"))?;
    validate_transformer(&cfg)?;
    let mut text_cfg: qwen3::Config = config(&weights.join("text_encoder/config.json"))?;
    ensure!(text_cfg.hidden_size == cfg.text_dim && text_cfg.max_position_embeddings >= TEXT_LEN,
        "incompatible Qwen3 config");
    text_cfg.max_position_embeddings = TEXT_LEN;
    let shards = text_shards(&weights.join("text_encoder"))?;
    let transformer = weights.join("transformer/diffusion_pytorch_model.safetensors");
    let vae = weights.join("vae/vae_128d_48k.pth");
    for path in [&transformer, &vae] {
        ensure!(path.is_file(), "missing {}", path.display());
    }
    let decoder = VarBuilder::from_pth_with_state(&vae, DType::F32, "state_dict", &device()?)
        .context("read DAC archive")?;
    ensure!(decoder.contains_tensor("post_quant_conv.weight"), "missing DAC state_dict");
    let text = {
        let mut tokenizer = Tokenizer::from_file(weights.join("tokenizer/tokenizer.json"))
            .map_err(anyhow::Error::msg).context("load tokenizer")?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(anyhow::Error::msg)?;
        let model = text_model(&text_cfg, &shards).context("load Qwen3")?;
        encode(&tokenizer, model, &duration_prompt(r.prompt, seconds))?
    };
    // Upstream conditions the full 30 s window, then crops *after* decoding.
    let frames = WINDOW_SECONDS * SAMPLE_RATE / dac::HOP;
    let z = {
        // SAFETY: same immutable checkpoint requirement as the text encoder.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[transformer], DType::F32, &device()?)? };
        let model = dit::Dit::load(vb, &cfg, frames)?;
        denoise(&model, &text, noise(cfg.in_dim, frames, r.seed)?, &sigmas, r.guidance)?
    };
    let samples = (seconds * SAMPLE_RATE as f64) as usize;
    let wav = dac::decode(&z, decoder, 2048)?.flatten_all()?.narrow(0, 0, samples)?.to_vec1::<f32>()?;
    ensure!(wav.iter().all(|v| v.is_finite()), "decoder produced non-finite audio");
    Ok(wav)
}

pub fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for sample in samples {
        writer.write_sample((sample.clamp(-1., 1.) * 32767.).round() as i16)?;
    }
    Ok(writer.finalize()?)
}

/// Shift the linear flow schedule, including the final, exactly clean endpoint.
fn schedule(steps: usize, shift: f64) -> Result<Vec<f64>> {
    ensure!(steps > 0 && steps <= 10_000, "steps must be in 1..=10000");
    ensure!(shift.is_finite() && shift > 0., "shift must be finite and positive");
    Ok((0..=steps).map(|i| {
        let t = (steps - i) as f64 / steps as f64;
        shift * t / (1. + (shift - 1.) * t)
    }).collect())
}

fn noise(channels: usize, frames: usize, seed: u32) -> Result<Tensor> {
    Ok(Tensor::from_vec(Noise::new(seed).latent(channels * frames), (1, channels, frames), &device()?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::{Activation, VarMap};
    use tokenizers::models::wordlevel::WordLevel;

    #[test]
    fn transformer_architectures() {
        let mut cfg = dit::Config {
            dim: 1536, in_dim: 128, ffn_dim: 8960, freq_dim: 256, text_dim: 2048,
            num_heads: 12, num_layers: 30, eps: 1e-6,
        };
        assert!(validate_transformer(&cfg).is_ok());
        cfg.num_layers = 28;
        assert!(validate_transformer(&cfg).is_err());
        let mut legacy = dit::Config { dim: 1408, ffn_dim: 7168, num_heads: 11, ..cfg };
        assert!(validate_transformer(&legacy).is_ok());
        legacy.in_dim = 64;
        assert!(validate_transformer(&legacy).is_err());
    }

    #[test]
    fn duration_suffix() {
        assert_eq!(duration_prompt("car   horn ", 3.), "car horn duration: 3.0s");
        assert_eq!(duration_prompt("bell", 0.2), "bell duration: 0.2s");
    }

    #[test]
    fn small_network_prompt_to_wav() -> Result<()> {
        let vocab = [("bell".to_owned(), 0), ("horn".to_owned(), 1)].into_iter().collect();
        let tokenizer = Tokenizer::new(WordLevel::builder().vocab(vocab).build().map_err(anyhow::Error::msg)?);
        let cfg = qwen3::Config {
            vocab_size: 2, hidden_size: 8, intermediate_size: 16,
            num_hidden_layers: 1, num_attention_heads: 2, head_dim: 4,
            attention_bias: false, num_key_value_heads: 1,
            max_position_embeddings: TEXT_LEN, sliding_window: None,
            max_window_layers: 1, tie_word_embeddings: true,
            rope_theta: 1_000_000., rms_norm_eps: 1e-6,
            use_sliding_window: false, hidden_act: Activation::Silu,
        };
        let dit_cfg = dit::Config {
            dim: 8, in_dim: 2, ffn_dim: 16, freq_dim: 4, text_dim: 8,
            num_heads: 2, num_layers: 1, eps: 1e-6,
        };
        let vars = VarMap::new();
        let vb = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
        let qwen = qwen3::Model::new(&cfg, vb.pp("text"))?;
        for prefix in ["text.", "text.model."] {
            let tensors = vars.data().lock().unwrap().iter().map(|(name, var)| {
                (name.strip_prefix(prefix).unwrap().to_owned(), var.as_tensor().clone())
            }).collect();
            text_model_from_builder(&cfg, VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu))?;
        }
        let dit = dit::Dit::load(vb.pp("dit"), &dit_cfg, 3)?;
        let z = noise(2, 3, 123)?;
        // Register decoder parameters for deterministic initialization.
        let _ = dac::decode(&z, vb.pp("dac"), 32)?;
        for (name, var) in vars.data().lock().unwrap().iter() {
            let t = var.as_tensor();
            let data = if name.ends_with("alpha") || name.contains("norm") && name.ends_with("weight") {
                t.ones_like()?
            } else {
                let seed = name.bytes().fold(0u32, |s, b| s.wrapping_mul(31).wrapping_add(b.into()));
                let values = Noise::new(seed).latent(t.elem_count());
                (Tensor::from_vec(values, t.shape(), t.device())? * 0.2)?
            };
            var.set(&data)?;
        }
        let text = encode(&tokenizer, qwen.clone(), "bell")?;
        assert_eq!(text.dims(), [1, 512, 8]);
        assert_eq!(text.narrow(1, 1, 511)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
        let other = encode(&tokenizer, qwen, "horn")?;
        let sigmas = schedule(2, 5.)?;
        let a = denoise(&dit, &text, z.clone(), &sigmas, 4.)?;
        let b = denoise(&dit, &other, z, &sigmas, 4.)?;
        assert!((&a - b)?.abs()?.max_all()?.to_scalar::<f32>()? > 0.);
        let samples = dac::decode(&a, vb.pp("dac"), 32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(samples.len(), 3 * dac::HOP);
        assert!(samples.iter().all(|x| x.is_finite()));
        let path = std::env::temp_dir().join(format!("moss-test-{}.wav", std::process::id()));
        write_wav(&path, &samples)?;
        let reader = hound::WavReader::open(&path)?;
        assert_eq!(reader.duration(), samples.len() as u32);
        assert_eq!(reader.spec().sample_rate, SAMPLE_RATE as u32);
        assert_eq!(reader.spec().channels, 1);
        drop(reader);
        fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn flow_endpoints() -> Result<()> {
        assert_eq!(schedule(2, 5.)?, vec![1., 5./6., 0.]);
        assert!(schedule(0, 5.).is_err());
        assert!(schedule(1, f64::NAN).is_err());
        Ok(())
    }

    #[test]
    fn seed_repeats() -> Result<()> {
        let values = |seed| noise(2, 8, seed)?.flatten_all()?.to_vec1::<f32>().map_err(anyhow::Error::from);
        assert_eq!(values(123)?, values(123)?);
        assert_ne!(values(123)?, values(124)?);
        Ok(())
    }
}
