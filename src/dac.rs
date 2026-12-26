//! The 128-channel DAC VAE decoder. Load one layer at a time from the
//! original PyTorch archive; no need to instantiate the encoder.
use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

const STRIDES: [usize; 5] = [8, 5, 4, 3, 2];
pub const HOP: usize = 960;

fn snake(x: &Tensor, vb: VarBuilder) -> Result<Tensor> {
    let alpha = vb.get((1, x.dim(1)?, 1), "alpha")?;
    x + x.broadcast_mul(&alpha)?.sin()?.sqr()?.broadcast_div(&(alpha + 1e-9)?)?
}

// PyTorch weight_norm defaults to dim=0, including for transposed convolutions.
fn weight(vb: &VarBuilder, shape: (usize, usize, usize)) -> Result<Tensor> {
    let g = vb.get((shape.0, 1, 1), "weight_g")?;
    let v = vb.get(shape, "weight_v")?;
    let norm = v.sqr()?.sum_keepdim((1, 2))?.sqrt()?;
    v.broadcast_mul(&(g / norm)?)
}

fn conv(x: &Tensor, vb: VarBuilder, out: usize, kernel: usize, dilation: usize) -> Result<Tensor> {
    let w = weight(&vb, (out, x.dim(1)?, kernel))?;
    x.conv1d(&w, dilation * (kernel / 2), 1, dilation, 1)?
        .broadcast_add(&vb.get(out, "bias")?.reshape((1, out, 1))?)
}

fn upsample(x: &Tensor, vb: VarBuilder, stride: usize) -> Result<Tensor> {
    let channels = x.dim(1)?;
    let out = channels / 2;
    let w = weight(&vb, (channels, out, stride * 2))?;
    // Leave padding at zero to use Candle's col2im path. Crop the result
    // asymmetrically for odd strides (PyTorch output_padding = stride % 2).
    x.conv_transpose1d(&w, 0, 0, stride, 1, 1)?
        .narrow(2, stride.div_ceil(2), x.dim(2)? * stride)?
        .broadcast_add(&vb.get(out, "bias")?.reshape((1, out, 1))?)
}

pub fn decode(z: &Tensor, vb: VarBuilder, width: usize) -> Result<Tensor> {
    let channels = z.dim(1)?;
    let post = vb.pp("post_quant_conv");
    let w = post.get((channels, channels, 1), "weight")?;
    let x = z.contiguous()?.conv1d(&w, 0, 1, 1, 1)?
        .broadcast_add(&post.get(channels, "bias")?.reshape((1, channels, 1))?)?;
    let model = vb.pp("decoder.model");
    let mut x = conv(&x, model.pp("0"), width, 7, 1)?;
    for (i, stride) in STRIDES.into_iter().enumerate() {
        let block = model.pp(i + 1).pp("block");
        x = upsample(&snake(&x, block.pp("0"))?, block.pp("1"), stride)?;
        let out = x.dim(1)?;
        for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
            let res = block.pp(j + 2).pp("block");
            let h = conv(&snake(&x, res.pp("0"))?, res.pp("1"), out, 7, dilation)?;
            let h = conv(&snake(&h, res.pp("2"))?, res.pp("3"), out, 1, 1)?;
            x = (x + h)?;
        }
    }
    conv(&snake(&x, model.pp("6"))?, model.pp("7"), 1, 7, 1)?.tanh()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    #[test]
    fn odd_stride_matches_transpose_conv() -> Result<()> {
        let vars = VarMap::new();
        let vb = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
        let x = Tensor::new(&[[[1f32, 2., 3.], [3., 4., 5.]]], &Device::Cpu)?;
        let _ = upsample(&x, vb.clone(), 3)?;
        for (name, var) in vars.data().lock().unwrap().iter() {
            if name.starts_with("weight_") {
                var.set(&var.as_tensor().ones_like()?)?;
            }
        }
        let got = upsample(&x, vb.clone(), 3)?;
        let expected = x.conv_transpose1d(&weight(&vb, (2, 1, 6))?, 2, 1, 3, 1, 1)?;
        let delta = (got - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(delta < 1e-5);
        Ok(())
    }

    #[test]
    fn all_five_stages() -> Result<()> {
        let vars = VarMap::new();
        let vb = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
        let z = Tensor::ones((1, 2, 2), DType::F32, &Device::Cpu)?;
        let _ = decode(&z, vb.clone(), 32)?;
        for (name, var) in vars.data().lock().unwrap().iter() {
            let t = var.as_tensor();
            let value = if name.ends_with("weight_v") || name.ends_with("alpha") { 1. } else { 0.01 };
            var.set(&(t.ones_like()? * value)?)?;
        }
        let out = decode(&z, vb, 32)?;
        assert_eq!(out.dims(), [1, 1, 2 * HOP]);
        assert!(out.flatten_all()?.to_vec1::<f32>()?.iter().all(|x| x.is_finite() && *x > 0.));
        Ok(())
    }
}
