use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use moss_soundeffect::{Request, generate, write_wav};

#[derive(Parser)]
#[command(version, about = "Generate 48 kHz mono effects from local MOSS-SoundEffect-v2.0 weights")]
struct Args {
    #[arg(long)]
    weights: PathBuf,
    #[arg(long)]
    prompt: String,
    #[arg(long, default_value_t = 0)]
    seed: u32,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 10.)]
    seconds: f64,
    #[arg(long, default_value_t = 100)]
    steps: usize,
    #[arg(long, default_value_t = 4.)]
    guidance: f64,
    #[arg(long, default_value_t = 5.)]
    shift: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    let request = Request {
        prompt: &args.prompt,
        seed: args.seed,
        seconds: args.seconds,
        steps: args.steps,
        guidance: args.guidance,
        shift: args.shift,
    };
    let samples = generate(&args.weights, &request)?;
    write_wav(&args.output, &samples)
}
