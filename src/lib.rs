//! Native CPU inference for the OpenMOSS MOSS-SoundEffect-v2.0 checkpoint.

use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};
use mage_inference::noise::Noise;

mod dac;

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
    Ok(Tensor::from_vec(Noise::new(seed).latent(channels * frames), (1, channels, frames), &Device::Cpu)?)
}

#[cfg(test)]
mod tests {
    use super::*;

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
