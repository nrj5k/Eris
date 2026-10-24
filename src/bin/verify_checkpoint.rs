//! Verify a checkpoint artifact for MetisV2 or standalone DQN.
//!
//! Reads model/target weights and metadata.json from the supplied checkpoint
//! directory, reports architecture/param count and the maximum absolute
//! difference between the policy and target weights.

use std::path::PathBuf;

use burn::backend::NdArray;
use burn::module::{Module, ModuleVisitor, Param};
use burn::record::{FullPrecisionSettings, NamedMpkFileRecorder};
use burn::tensor::Tensor;
use burnme_rly::models::metis_v2_model::MetisV2Model;
use clap::{Parser, ValueEnum};

use eris::config::DQNConfig;
use eris::models::QNetwork;

type Backend = NdArray;

#[derive(Parser)]
#[command(name = "verify_checkpoint")]
#[command(about = "Verify a MetisV2 or DQN checkpoint artifact")]
struct Args {
    /// Checkpoint directory containing model/target weights and metadata.json
    #[arg(short, long)]
    path: PathBuf,

    /// Policy type of the checkpoint artifact
    #[arg(long, value_enum, default_value_t = Policy::MetisV2)]
    policy: Policy,
}

#[derive(Clone, Debug, ValueEnum)]
enum Policy {
    MetisV2,
    Dqn,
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

fn print_metadata(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    println!("=== metadata.json ===");
    println!("{}", std::fs::read_to_string(path)?);
    Ok(())
}

fn print_model_report<M: Module<Backend>>(
    model: &M,
    target: &M,
    model_name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let num_params = model.num_params();
    println!("MODEL={} PARAMS={}", model_name, num_params);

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

fn verify_metis_v2(
    path: &std::path::Path,
    device: &burn::backend::ndarray::NdArrayDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let model_path = path.join("model.mpk");
    let target_path = path.join("target_model.mpk");
    let meta_path = path.join("metadata.json");

    for p in [&model_path, &target_path, &meta_path] {
        if !p.exists() {
            eprintln!("ERROR: missing checkpoint file: {}", p.display());
            std::process::exit(1);
        }
    }

    print_metadata(&meta_path)?;

    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();

    let model = MetisV2Model::<Backend>::new(32, 20, 10, device);
    let model = model.clone().load_file(&model_path, &recorder, device)?;

    let target = MetisV2Model::<Backend>::new(32, 20, 10, device);
    let target = target.clone().load_file(&target_path, &recorder, device)?;

    print_model_report(&model, &target, "MetisV2")
}

fn verify_dqn(
    path: &std::path::Path,
    device: &burn::backend::ndarray::NdArrayDevice,
) -> Result<(), Box<dyn std::error::Error>> {
    let model_path = path.join("q_network.mpk");
    let target_path = path.join("target_network.mpk");
    let meta_path = path.join("metadata.json");

    for p in [&model_path, &target_path, &meta_path] {
        if !p.exists() {
            eprintln!("ERROR: missing checkpoint file: {}", p.display());
            std::process::exit(1);
        }
    }

    print_metadata(&meta_path)?;

    let recorder = NamedMpkFileRecorder::<FullPrecisionSettings>::new();

    let dqn_config = DQNConfig::builder()
        .input_dim(32)
        .hidden_layers(vec![128, 128])
        .action_dim(10)
        .dueling(true)
        .build()?;

    let model: QNetwork<Backend> = dqn_config.init(device);
    let model = model.clone().load_file(&model_path, &recorder, device);

    let target: QNetwork<Backend> = dqn_config.init(device);
    let target = target.clone().load_file(&target_path, &recorder, device);

    match (model, target) {
        (Ok(model), Ok(target)) => print_model_report(&model, &target, "DQN"),
        (Err(err), _) => {
            eprintln!("ERROR: failed to load q_network.mpk into current QNetwork");
            Err(format!("{err}").into())
        }
        (_, Err(err)) => {
            eprintln!("ERROR: failed to load target_network.mpk into current QNetwork");
            Err(format!("{err}").into())
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let device = burn::backend::ndarray::NdArrayDevice::Cpu;

    match args.policy {
        Policy::MetisV2 => verify_metis_v2(&args.path, &device),
        Policy::Dqn => verify_dqn(&args.path, &device),
    }
}
