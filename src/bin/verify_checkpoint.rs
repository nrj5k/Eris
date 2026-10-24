//! Verify a MetisV2 checkpoint artifact.
//!
//! Reads model.mpk, target_model.mpk and metadata.json from the supplied
//! checkpoint directory, reports architecture/param count and the maximum
//! absolute difference between the policy and target weights.

use std::path::PathBuf;

use burn::backend::NdArray;
use burn::module::{Module, ModuleVisitor, Param};
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use burn::tensor::Tensor;
use burnme_rly::models::metis_v2_model::MetisV2Model;
use clap::Parser;

type Backend = NdArray;

#[derive(Parser)]
#[command(name = "verify_checkpoint")]
#[command(about = "Verify a MetisV2 checkpoint artifact")]
struct Args {
    /// Checkpoint directory containing model.mpk, target_model.mpk, metadata.json
    #[arg(short, long)]
    path: PathBuf,
}

struct ShapeVisitor {
    lines: Vec<String>,
}

impl ModuleVisitor<Backend> for ShapeVisitor {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<Backend, D>>) {
        let shape = param.shape();
        self.lines
            .push(format!("{}: {:?}", param.id, shape.dims::<D>()));
    }
}

struct ParamCollector {
    params: Vec<Vec<f32>>,
    error: Option<String>,
}

impl ModuleVisitor<Backend> for ParamCollector {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<Backend, D>>) {
        if self.error.is_some() {
            return;
        }
        let data = param.val().into_data();
        match data.into_vec::<f32>() {
            Ok(vec) => self.params.push(vec),
            Err(err) => self.error = Some(format!("failed to read f32 parameter data: {err}")),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let model_path = args.path.join("model.mpk");
    let target_path = args.path.join("target_model.mpk");
    let meta_path = args.path.join("metadata.json");

    for path in [&model_path, &target_path, &meta_path] {
        if !path.exists() {
            eprintln!("ERROR: missing checkpoint file: {}", path.display());
            std::process::exit(1);
        }
    }

    println!("=== metadata.json ===");
    println!("{}", std::fs::read_to_string(&meta_path)?);

    let device = burn::backend::ndarray::NdArrayDevice::Cpu;
    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();

    let model = MetisV2Model::<Backend>::new(32, 20, 10, &device);
    let model = model.clone().load_file(&model_path, &recorder, &device)?;

    let target = MetisV2Model::<Backend>::new(32, 20, 10, &device);
    let target = target.clone().load_file(&target_path, &recorder, &device)?;

    let num_params = model.num_params();
    println!("MODEL=MetisV2 PARAMS={}", num_params);

    let mut shape_visitor = ShapeVisitor { lines: Vec::new() };
    model.visit(&mut shape_visitor);
    println!("LAYER_SHAPES:");
    for line in shape_visitor.lines {
        println!("  {}", line);
    }

    let mut model_collector = ParamCollector {
        params: Vec::new(),
        error: None,
    };
    let mut target_collector = ParamCollector {
        params: Vec::new(),
        error: None,
    };
    model.visit(&mut model_collector);
    target.visit(&mut target_collector);

    if let Some(err) = model_collector.error {
        return Err(err.into());
    }
    if let Some(err) = target_collector.error {
        return Err(err.into());
    }

    let mut max_diff: f32 = 0.0;
    for (m, t) in model_collector.params.iter().zip(&target_collector.params) {
        for (&a, &b) in m.iter().zip(t) {
            let diff = (a - b).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
    }

    println!("MAX_ABS_MODEL_TARGET_DIFF={:.6e}", max_diff);

    if max_diff > 1e-6 {
        println!("VERDICT=TRAINED (policy and target weights differ — the model trained after the last hard target clone)");
    } else {
        println!("VERDICT=AMBIGUOUS (policy == target — consistent with an untrained model saved at init, OR a trained model saved exactly at a target-update step; treat provenance as unproven)");
    }

    Ok(())
}
