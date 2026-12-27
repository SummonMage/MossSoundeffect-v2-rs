//! WanAudioDiT using the released diffusers safetensors names.
use candle_core::{D, Device, Result, Tensor};
use candle_nn::{LayerNorm, Linear, RmsNorm, VarBuilder, layer_norm, linear, ops, rms_norm, rotary_emb};
use mage_inference::candle09::{Linear as Projection, linear as projection};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Config {
    pub dim: usize,
    pub in_dim: usize,
    pub ffn_dim: usize,
    pub freq_dim: usize,
    pub text_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub eps: f64,
}

fn frequencies(width: usize, positions: impl Iterator<Item = f64>) -> Result<(Tensor, Tensor)> {
    let mut cos = Vec::new();
    let mut sin = Vec::new();
    for pos in positions {
        for i in 0..width/2 {
            let theta = pos * 10000f64.powf(-2. * i as f64 / width as f64);
            cos.push(theta.cos() as f32);
            sin.push(theta.sin() as f32);
        }
    }
    let shape = (cos.len() / (width/2), width / 2);
    Ok((Tensor::from_vec(cos, shape, &Device::Cpu)?, Tensor::from_vec(sin, shape, &Device::Cpu)?))
}

struct Attention {
    q: Projection,
    k: Projection,
    v: Projection,
    out: Projection,
    norm_q: RmsNorm,
    norm_k: RmsNorm,
    heads: usize,
}

impl Attention {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let d = cfg.dim;
        Ok(Self {
            q: projection(d, d, vb.pp("to_q"))?,
            k: projection(d, d, vb.pp("to_k"))?,
            v: projection(d, d, vb.pp("to_v"))?,
            out: projection(d, d, vb.pp("to_out.0"))?,
            norm_q: rms_norm(d, cfg.eps, vb.pp("norm_q"))?,
            norm_k: rms_norm(d, cfg.eps, vb.pp("norm_k"))?,
            heads: cfg.num_heads,
        })
    }

    fn forward(&self, x: &Tensor, ctx: &Tensor, rope: Option<&(Tensor, Tensor)>) -> Result<Tensor> {
        let (b, n, d) = x.dims3()?;
        let width = d / self.heads;
        let split = |t: Tensor| t.reshape((b, (), self.heads, width))?.transpose(1, 2)?.contiguous();
        let mut q = split(x.apply(&self.q)?.apply(&self.norm_q)?)?;
        let mut k = split(ctx.apply(&self.k)?.apply(&self.norm_k)?)?;
        let v = split(ctx.apply(&self.v)?)?;
        if let Some((cos, sin)) = rope {
            q = rotary_emb::rope_i(&q, cos, sin)?;
            k = rotary_emb::rope_i(&k, cos, sin)?;
        }
        let scores = (q.matmul(&k.t()?)? / (width as f64).sqrt())?;
        ops::softmax_last_dim(&scores)?.matmul(&v)?.transpose(1, 2)?
            .reshape((b, n, d))?.apply(&self.out)
    }
}

fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
    x.broadcast_mul(&(scale + 1.)?)?.broadcast_add(shift)
}

struct Block {
    self_attn: Attention,
    cross_attn: Attention,
    cross_norm: LayerNorm,
    ff_in: Projection,
    ff_out: Projection,
    table: Tensor,
}

impl Block {
    fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let d = cfg.dim;
        Ok(Self {
            self_attn: Attention::load(vb.pp("attn1"), cfg)?,
            cross_attn: Attention::load(vb.pp("attn2"), cfg)?,
            cross_norm: layer_norm(d, cfg.eps, vb.pp("norm2"))?,
            ff_in: projection(d, cfg.ffn_dim, vb.pp("ffn.net.0.proj"))?,
            ff_out: projection(cfg.ffn_dim, d, vb.pp("ffn.net.2"))?,
            table: vb.get((1, 6, d), "scale_shift_table")?,
        })
    }

    fn forward(&self, x: &Tensor, ctx: &Tensor, time: &Tensor, norm: &LayerNorm, rope: &(Tensor, Tensor)) -> Result<Tensor> {
        let p = (&self.table + time)?.chunk(6, 1)?;
        let u = modulate(&x.apply(norm)?, &p[0], &p[1])?;
        let x = (x + self.self_attn.forward(&u, &u, Some(rope))?.broadcast_mul(&p[2])?)?;
        let x = (&x + self.cross_attn.forward(&x.apply(&self.cross_norm)?, ctx, None)?)?;
        let u = modulate(&x.apply(norm)?, &p[3], &p[4])?;
        let u = u.apply(&self.ff_in)?.gelu()?.apply(&self.ff_out)?;
        x + u.broadcast_mul(&p[5])?
    }
}

pub struct Dit {
    patch: Linear,
    text: [Linear; 2],
    time: [Linear; 2],
    time_proj: Linear,
    blocks: Vec<Block>,
    table: Tensor,
    out: Linear,
    norm: LayerNorm,
    rope: (Tensor, Tensor),
    freq_dim: usize,
}

impl Dit {
    pub fn load(vb: VarBuilder, cfg: &Config, frames: usize) -> Result<Self> {
        let d = cfg.dim;
        let c = vb.pp("condition_embedder");
        let w = vb.get((d, cfg.in_dim, 1), "patch_embedding.weight")?.squeeze(2)?;
        let b = vb.get(d, "patch_embedding.bias")?;
        let norm = LayerNorm::new_no_bias(Tensor::ones_like(&b)?, cfg.eps);
        let embed = |name, input| -> Result<_> {
            let v = c.pp(name);
            Ok([linear(input, d, v.pp("linear_1"))?, linear(d, d, v.pp("linear_2"))?])
        };
        Ok(Self {
            patch: Linear::new(w, Some(b)),
            text: embed("text_embedder", cfg.text_dim)?,
            time: embed("time_embedder", cfg.freq_dim)?,
            time_proj: linear(d, d * 6, c.pp("time_proj"))?,
            blocks: (0..cfg.num_layers).map(|i| Block::load(vb.pp("blocks").pp(i), cfg)).collect::<Result<_>>()?,
            table: vb.get((1, 2, d), "scale_shift_table")?,
            out: linear(d, cfg.in_dim, vb.pp("proj_out"))?,
            norm,
            rope: frequencies(d / cfg.num_heads, (0..frames).map(|i| i as f64))?,
            freq_dim: cfg.freq_dim,
        })
    }

    pub fn context(&self, hidden: &Tensor) -> Result<Tensor> {
        hidden.apply(&self.text[0])?.gelu()?.apply(&self.text[1])
    }

    pub fn velocity(&self, z: &Tensor, sigma: f64, context: &Tensor) -> Result<Tensor> {
        let (cos, sin) = frequencies(self.freq_dim, std::iter::once(sigma * 1000.))?;
        let t = Tensor::cat(&[cos, sin], D::Minus1)?.apply(&self.time[0])?.silu()?.apply(&self.time[1])?;
        let time = t.silu()?.apply(&self.time_proj)?.reshape((1, 6, ()))?;
        let mut x = z.t()?.contiguous()?.apply(&self.patch)?;
        for block in &self.blocks {
            x = block.forward(&x, context, &time, &self.norm, &self.rope)?;
        }
        let p = self.table.broadcast_add(&t.unsqueeze(1)?)?.chunk(2, 1)?;
        modulate(&x.apply(&self.norm)?, &p[0], &p[1])?.apply(&self.out)?.t()?.contiguous()
    }
}
