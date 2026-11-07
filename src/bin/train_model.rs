#![recursion_limit = "256"]

//! Generic model training binary with checkpoint support.
//!
//! Usage:
//!   train_model --model dqn --episodes 100 --max-steps 100
//!
//! Backend selection is done via --backend flag (runtime):
//!   train_model --model dqn --backend cpu
//!   train_model --model dqn --backend wgpu
//!   train_model --model dqn --backend cuda
//!   train_model --model dqn --backend rocm

use burn::tensor::TensorData;
use clap::{Parser, ValueEnum};
use eris::device::{available_backends, Device};
use eris::dispatch_training;
#[cfg(feature = "cuda")]
use eris::utils::is_gpu_backend;
use eris::utils::log_backend_info;
use tracing::Level;
use tracing_subscriber::FmtSubscriber;

use burnme_rly::traits::GpuTrainable;
use eris::training::CombinedAgent;
use std::path::PathBuf;

#[derive(Clone, Debug, ValueEnum)]
enum ModelType {
    /// Metis: Combined DQN + Bandit (legacy)
    Metis,
    /// MetisV2: Fused Bandit + Dueling DQN policy
    MetisV2,
    /// Cacheus: CACHEUS-inspired expert-competition light-loop baseline
    Cacheus,
    /// Catcher: DDPG Actor-Critic
    Catcher,
    /// DQN: Pure Deep Q-Network
    Dqn,
    /// Bandit: Standalone Contextual Bandit
    Bandit,
    /// Tiered-LRU: zero-parameter recency heuristic baseline
    Lru,
    /// Rlcm: tabular Q-learning light-loop baseline
    Rlcm,
}

/// Exploration strategy for action selection
#[derive(Clone, Debug, ValueEnum)]
enum ExplorationStrategy {
    /// Epsilon-greedy: random with probability epsilon
    EpsilonGreedy,
    /// Thompson Sampling: Bayesian posterior sampling
    ThompsonSampling,
    /// Upper Confidence Bound: theoretically optimal exploration
    Ucb,
}

/// Logging verbosity level
#[derive(Clone, Debug, ValueEnum)]
enum LogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

/// Trace file format
#[derive(Clone, Debug, ValueEnum)]
enum TraceFormat {
    /// Auto-detect from file extension
    Autodetect,
    /// Recorder CSV format
    Recorder,
    /// DFTracer .pfw.gz format
    Dftracer,
}

/// Validate batch size is a multiple of 32 and within reasonable bounds
fn validate_batch_size(s: &str) -> Result<usize, String> {
    let size: usize = s.parse().map_err(|_| "Invalid number")?;
    if !size.is_multiple_of(32) {
        return Err(format!(
            "Batch size must be multiple of 32 for GPU warp alignment (got {})",
            size
        ));
    }
    // Allow smaller sizes for warmup_batch_size
    if size < 32 {
        return Err(format!("Batch size must be at least 32 (got {})", size));
    }
    // Increase max for large batch training
    if size > 65536 {
        return Err(format!("Batch size should not exceed 65536 (got {})", size));
    }
    Ok(size)
}

/// Validate an experiment label: non-empty, no path separators (WP-4.1).
fn validate_label(s: &str) -> Result<String, String> {
    if s.is_empty() {
        return Err("Label must not be empty".to_string());
    }
    if s.contains('/') || s.contains('\\') || s.contains("..") {
        return Err(format!("Label must be a plain directory name (got {s:?})"));
    }
    Ok(s.to_string())
}

/// Validate cache fraction: must be in (0.0, 1.0]
fn validate_cache_fraction(s: &str) -> Result<f64, String> {
    let f: f64 = s.parse().map_err(|_| "Invalid number".to_string())?;
    if f <= 0.0 || f > 1.0 {
        return Err(format!("Cache fraction must be in (0.0, 1.0] (got {})", f));
    }
    Ok(f)
}

#[derive(Parser, Clone)]
#[command(name = "train_model")]
#[command(about = "Train cache policy: metis, cacheus, or catcher")]
struct Args {
    /// Which policy to train
    #[arg(short, long, value_enum, default_value = "metis")]
    model: ModelType,

    /// Number of episodes
    #[arg(short, long, default_value = "100")]
    episodes: usize,

    /// Max steps per episode
    #[arg(short = 's', long, default_value = "100")]
    max_steps: usize,

    /// Batch size for training (must be multiple of 32 for GPU warp alignment)
    #[arg(short = 'B', long, default_value = "2048", value_parser = validate_batch_size)]
    batch_size: usize,

    /// Warmup batch size for training (smaller batches during initial steps)
    /// During warmup, uses this smaller batch size to stabilize training.
    /// After warmup_steps, switches to full batch_size.
    /// Must be <= batch_size and multiple of 32.
    #[arg(long, default_value = "256", value_parser = validate_batch_size)]
    warmup_batch_size: usize,

    /// Number of warmup steps before using full batch size
    /// During warmup, training uses warmup_batch_size and runs every step.
    /// After warmup, uses full batch_size and runs every train_freq steps.
    #[arg(long, default_value = "1000")]
    warmup_steps: usize,

    /// Learning rate
    #[arg(short, long, default_value = "0.0001")]
    learning_rate: f64,

    /// Backend selection at runtime: cpu, wgpu, cuda, rocm
    #[arg(long, default_value = "cpu")]
    backend: String,

    /// Path to configuration file
    #[arg(short, long, default_value = "config/tiers.toml")]
    config: PathBuf,

    /// Path to trace file (CSV or .pfw.gz)
    #[arg(long, default_value = "recorder-csv/NWChem-64_combined.csv")]
    trace_file: PathBuf,

    /// Trace format: recorder (CSV), dftracer (pfw.gz), or autodetect (by extension)
    #[arg(long, value_enum, default_value = "autodetect")]
    trace_format: TraceFormat,

    /// Number of parallel environments
    #[arg(long, default_value = "16")]
    num_envs: usize,

    /// Replay buffer capacity
    ///
    /// For large batch sizes with gradient accumulation, ensure buffer_capacity >= batch_size * accumulation_steps.
    /// Example: batch_size=4096 with 4x accumulation requires buffer_capacity >= 16,384
    /// Default (100,000) accommodates most use cases safely
    #[arg(long, default_value = "100000")]
    buffer_capacity: usize,

    /// Random seed for reproducibility (affects environment RNG and exploration)
    #[arg(long, default_value = "42")]
    seed: u64,

    /// Standard deviation of Gaussian noise added to latency measurements (0.0 = no noise)
    /// Used for accuracy degradation experiments. Value is relative to tier latency.
    #[arg(long, default_value = "0.0")]
    noise_std: f64,

    /// Cache capacity as a fraction of dataset size (0.0 < f <= 1.0).
    /// Scales cache tiers T0..T2 so their total equals fraction * dataset_size; HDD and tape are fixed backend, never scaled
    /// Default 1.0 = no scaling (backward compatible).
    #[arg(long, default_value = "1.0", value_parser = validate_cache_fraction)]
    cache_fraction: f64,

    /// Log live cache metrics (hit rates) in the coordinator's progress lines
    /// during training. Default false: full metrics only appear at the end.
    #[arg(long, default_value = "false")]
    live_metrics: bool,

    /// How often to print [STAGE:STATS] progress lines (in total steps across all envs).
    /// Default 1000. Set lower for short smoke runs, higher for less noise.
    #[arg(long, default_value = "1000")]
    progress_interval: usize,

    /// Exploration strategy for DQN and Bandit policies
    #[arg(long, value_enum, default_value = "epsilon-greedy")]
    exploration: ExplorationStrategy,

    /// Epsilon start (for epsilon-greedy)
    #[arg(long, default_value = "1.0")]
    epsilon_start: f32,

    /// Epsilon end (for epsilon-greedy)
    #[arg(long, default_value = "0.01")]
    epsilon_end: f32,

    /// Epsilon decay (for epsilon-greedy)
    #[arg(long, default_value = "0.995")]
    epsilon_decay: f32,

    /// UCB coefficient (for UCB)
    #[arg(long, default_value = "2.0")]
    ucb_c: f32,

    /// Thompson sampling prior std (for Thompson sampling)
    #[arg(long, default_value = "1.0")]
    thompson_std: f32,

    /// Thompson sampling prior mean (for Thompson sampling)
    #[arg(long, default_value = "0.0")]
    thompson_mean: f32,

    /// Number of DataLoader worker threads (0 = single-threaded)
    ///
    /// For GPU training with VecEnv (16 parallel environments), the optimal
    /// value is 2 workers to minimize threading contention while maintaining
    /// some batching parallelism. Data is already GPU-resident via TensorRingBuffer.
    ///
    /// CPU-only training or single-env training may benefit from more workers.
    /// Use CLI override: --num_workers 4 for CPU-heavy preprocessing.
    #[arg(long, default_value = "2")]
    num_workers: usize,

    /// Logging verbosity level
    #[arg(long, value_enum, default_value = "info")]
    log_level: LogLevel,

    /// Path to a checkpoint directory to load (with --frozen: frozen evaluation; without: resume/online-adapt from the loaded weights)
    #[arg(long, value_parser)]
    load_checkpoint: Option<PathBuf>,

    /// Frozen evaluation mode: disable all online updates and evaluate a loaded pretrained model
    #[arg(long, default_value = "false")]
    frozen: bool,

    /// Experiment-group label for the results JSON (review WP-4.1).
    ///
    /// When set, the results JSON is written into
    /// `results/experiments/{label}/` instead of the flat
    /// `results/experiments/` root. The runner script
    /// (scripts/run_experiments.sh) passes the sweep-group label (seed,
    /// noise, hitrates, multitrace, baseline_lru) so the groups' JSONs can
    /// no longer overwrite each other — the flat root previously made all
    /// four groups write the same seed-42/noise-0.0 filename per identity.
    /// Must not contain path separators.
    #[arg(long, value_parser = validate_label)]
    label: Option<String>,
}

/// Validate exploration-strategy compatibility (review R2/WP-2.3).
///
/// The coordinator paths (metis-v2, dqn, bandit, catcher) select actions via
/// `select_actions_batched(..., agent.epsilon())` — a uniform epsilon-greedy
/// mask. A UCB explorer's `epsilon()` returns its exploration constant
/// (default 2.0), which made `rand < 2.0` ALWAYS true (100% random actions,
/// never below 50% after c-decay); Thompson's returned its posterior std,
/// silently turning it into epsilon-greedy with a different schedule. The
/// strategies were accepted silently and produced different algorithms than
/// requested. Per ruling R2 they are now refused loudly on coordinator
/// paths; wiring them in is out of scope for the remediation.
fn validate_exploration_flags(args: &Args) -> Result<(), String> {
    let coordinator_policy = matches!(
        args.model,
        ModelType::MetisV2 | ModelType::Dqn | ModelType::Bandit | ModelType::Catcher
    );
    if coordinator_policy && !matches!(args.exploration, ExplorationStrategy::EpsilonGreedy) {
        return Err(format!(
            "ERROR: --exploration {:?} is not supported for --model {:?}: coordinator-path \
             action selection is epsilon-greedy only (thompson/ucb strategies would silently \
             degrade to a different algorithm). Use epsilon-greedy (default), or see \
             docs/REVIEW_REMEDIATION_PLAN.md ruling R2.",
            args.exploration, args.model
        ));
    }
    Ok(())
}

/// Results directory for this run: `results/experiments/{label}/` when a
/// label is given (review WP-4.1), else the flat legacy root.
fn results_dir_for(args: &Args) -> std::path::PathBuf {
    match &args.label {
        Some(label) => std::path::Path::new("results/experiments").join(label),
        None => std::path::Path::new("results/experiments").to_path_buf(),
    }
}

/// Convert CLI TraceFormat to library TraceFormat
fn to_trace_format(format: &TraceFormat) -> eris::TraceFormat {
    match format {
        TraceFormat::Autodetect => eris::TraceFormat::Autodetect,
        TraceFormat::Recorder => eris::TraceFormat::Recorder,
        TraceFormat::Dftracer => eris::TraceFormat::Dftracer,
    }
}

/// Validate frozen-evaluation flag combinations.
fn validate_frozen_flags(args: &Args) -> Result<(), String> {
    if args.frozen && args.load_checkpoint.is_none() {
        return Err(
            "ERROR: --frozen requires --load-checkpoint (a frozen run evaluates a loaded pretrained model)"
                .to_string(),
        );
    }
    if (args.frozen || args.load_checkpoint.is_some()) && !matches!(args.model, ModelType::MetisV2)
    {
        return Err(
            "ERROR: frozen evaluation is currently supported for --model metis-v2 only".to_string(),
        );
    }
    Ok(())
}

// ============================================================================
// EXPLORATION CONFIG HELPER
// ============================================================================

/// Convert CLI exploration args to ExplorationConfig
fn create_exploration_config(args: &Args) -> eris::policies::ExplorationConfig {
    use eris::policies::ExplorationConfig;

    match args.exploration {
        ExplorationStrategy::EpsilonGreedy => ExplorationConfig::EpsilonGreedy {
            epsilon_start: args.epsilon_start,
            epsilon_end: args.epsilon_end,
            epsilon_decay: args.epsilon_decay,
        },
        ExplorationStrategy::ThompsonSampling => ExplorationConfig::ThompsonSampling {
            prior_mean: args.thompson_mean,
            prior_std: args.thompson_std,
        },
        ExplorationStrategy::Ucb => ExplorationConfig::UCB { c: args.ucb_c },
    }
}

// ============================================================================
// ENTRY POINT
// ============================================================================

fn main() {
    let args = Args::parse();

    // Initialize logging with user-specified level
    let level = match args.log_level {
        LogLevel::Trace => Level::TRACE,
        LogLevel::Debug => Level::DEBUG,
        LogLevel::Info => Level::INFO,
        LogLevel::Warn => Level::WARN,
        LogLevel::Error => Level::ERROR,
    };
    let subscriber = FmtSubscriber::builder().with_max_level(level).finish();
    tracing::subscriber::set_global_default(subscriber).expect("Failed to set tracing subscriber");

    // Initialize env_logger for burnme-rly (log::info!) lines: [STAGE:WARMUP],
    // [STAGE:STATS] progress, checkpoint saves. Must be called before training.
    burnme_rly::init_logging();

    // Validate config file exists
    if !args.config.exists() {
        eprintln!(
            "Error: Configuration file not found: {}",
            args.config.display()
        );
        eprintln!(
            "Create it with: mkdir -p config && touch {}",
            args.config.display()
        );
        std::process::exit(1);
    }

    // Validate config is a file (not a directory)
    if !args.config.is_file() {
        eprintln!(
            "Error: Config path is not a file: {}",
            args.config.display()
        );
        std::process::exit(1);
    }

    // Validate frozen-evaluation flag combinations before dispatch
    if let Err(e) = validate_frozen_flags(&args) {
        eprintln!("{}", e);
        std::process::exit(1);
    }

    // Validate exploration-strategy compatibility before the build+run
    if let Err(e) = validate_exploration_flags(&args) {
        eprintln!("{}", e);
        std::process::exit(1);
    }

    // Parse backend selection at runtime
    let device = match Device::from_str(&args.backend) {
        Some(d) => d,
        None => {
            eprintln!("Error: Unknown backend '{}'", args.backend);
            eprintln!("Available backends: {}", available_backends().join(", "));
            std::process::exit(1);
        }
    };
    println!("Using backend: {}", device.name());

    // GPU DIAGNOSTIC: Verify compiled backend features
    tracing::debug!("GPU DIAGNOSTIC: Compiled features:");
    #[cfg(feature = "cuda")]
    tracing::debug!("  cuda feature: ENABLED");
    #[cfg(not(feature = "cuda"))]
    tracing::warn!("CUDA feature disabled (binary compiled without CUDA support)");
    #[cfg(feature = "wgpu")]
    tracing::debug!("  wgpu feature: ENABLED");
    #[cfg(not(feature = "wgpu"))]
    tracing::info!("  wgpu feature: DISABLED");
    #[cfg(feature = "cpu")]
    tracing::debug!("  cpu feature: ENABLED");
    #[cfg(not(feature = "cpu"))]
    tracing::info!("  cpu feature: DISABLED");

    // GPU DIAGNOSTIC: Show which Device variant was selected at runtime
    match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(ref dev) => tracing::debug!(
            "GPU DIAGNOSTIC: Device::Cuda variant selected - CUDA device: {:?}",
            dev
        ),
        #[cfg(feature = "wgpu")]
        Device::Wgpu(ref dev) => tracing::debug!(
            "GPU DIAGNOSTIC: Device::Wgpu variant selected - WGPU device: {:?}",
            dev
        ),
        #[cfg(feature = "cpu")]
        Device::Cpu(ref dev) => tracing::debug!(
            "GPU DIAGNOSTIC: Device::Cpu variant selected - CPU device: {:?}",
            dev
        ),
        #[cfg(feature = "rocm")]
        Device::Rocm(ref dev) => tracing::debug!(
            "GPU DIAGNOSTIC: Device::Rocm variant selected - ROCm device: {:?}",
            dev
        ),
    }

    let model_name = format!("{:?}", args.model).to_lowercase();
    tracing::debug!("Training Model: {}", model_name);
    tracing::debug!("Episodes: {}", args.episodes);
    tracing::debug!("Max steps: {}", args.max_steps);
    tracing::debug!("Batch size: {}", args.batch_size);
    tracing::debug!("Learning rate: {}", args.learning_rate);
    tracing::debug!("Backend: {} ✓", device.name());
    // tracing::debug!();

    // Spawn training in a thread with increased stack size (512MB for Burn)
    use std::thread;
    let stack_size: usize = 512 * 1024 * 1024; // 512MB

    let result = thread::Builder::new()
        .stack_size(stack_size)
        .spawn(move || train_model_generic(&args, device))
        .expect("Failed to spawn thread")
        .join();

    if let Err(e) = result {
        eprintln!("Training thread panicked: {:?}", e);
        std::process::exit(1);
    }
}

// ============================================================================
// BACKEND SELECTION
// ============================================================================

/// Generic training function that dispatches to the correct backend.
fn train_model_generic(args: &Args, device: Device) -> Result<(), String> {
    let model_name = format!("{:?}", args.model).to_lowercase();
    println!("Initializing {} training...", model_name);
    #[cfg(debug_assertions)]
    eprintln!("DEBUG: Starting train_model_generic for {}", model_name);

    // Check if using Cacheus (tabular, no backend needed)
    if matches!(args.model, ModelType::Cacheus) {
        return run_cacheus_training(args);
    }

    // Check if using Tiered-LRU (deterministic heuristic, no backend needed)
    if matches!(args.model, ModelType::Lru) {
        return run_lru_training(args);
    }

    // Check if using RLCM (tabular Q light-loop, no backend needed)
    if matches!(args.model, ModelType::Rlcm) {
        return run_rlcm_training(args);
    }

    // Check if using MetisV2 (fused model via burnme-rly)
    if matches!(args.model, ModelType::MetisV2) {
        return dispatch_training!(device, args.seed, |B, dev| {
            run_metis_v2_training::<B>(args, dev, create_exploration_config(args))
        });
    }

    // Create exploration config for DQN and Bandit
    let exploration = create_exploration_config(args);

    // Check if using Catcher (DDPG - requires backend)
    if matches!(args.model, ModelType::Catcher) {
        // Dispatch to Catcher training with appropriate backend
        return dispatch_training!(device, args.seed, |B, dev| run_catcher_training::<B>(
            args, dev
        ));
    }

    // Check if using DQN (requires backend)
    if matches!(args.model, ModelType::Dqn) {
        return dispatch_training!(device, args.seed, |B, dev| {
            #[cfg(feature = "cuda")]
            if is_gpu_backend::<B>() {
                tracing::trace!("DQN CUDA PATH ACTIVE");
            }
            run_dqn_training::<B>(args, dev, exploration.clone())
        });
    }

    // Check if using Bandit (requires backend)
    if matches!(args.model, ModelType::Bandit) {
        return dispatch_training!(device, args.seed, |B, dev| {
            run_bandit_coordinator_training::<B>(args, dev, exploration.clone())
        });
    }

    // Use VecEnv for parallel environments if num_envs > 1
    if args.num_envs > 1 {
        println!("Using parallel environments: {}", args.num_envs);
        // Dispatch to VecEnv training with appropriate backend
        dispatch_training!(device, args.seed, |B, dev| run_training_vecenv::<B>(
            args, dev
        ))
    } else {
        // Use original single-env training
        dispatch_training!(device, args.seed, |B, dev| run_training::<B>(args, dev))
    }
}

// ============================================================================
// VECENV TRAINING (PARALLEL ENVIRONMENTS)
// ============================================================================

/// Train Metis using vectorized environments for parallel experience collection.
///
/// MultiThreadDataLoader Integration:
/// This function uses Burn's MultiThreadDataLoader for efficient batch processing.
/// Burn automatically handles prefetching in background threads, maximizing GPU utilization.
fn run_training_vecenv<B: burn::tensor::backend::AutodiffBackend>(
    args: &Args,
    device: B::Device,
) -> Result<(), String> {
    eris::training::set_sampling_seed_for_run(args.seed);
    // Validate num_envs to prevent division by zero
    if args.num_envs == 0 {
        return Err("num_envs must be greater than 0".to_string());
    }

    // Validate buffer capacity for training stability
    if args.buffer_capacity < args.batch_size * 4 {
        return Err(format!(
            "buffer_capacity ({}) must be >= batch_size * 4 ({})",
            args.buffer_capacity,
            args.batch_size * 4
        ));
    }

    use eris::env::VecEnv;
    use eris::training::Transition;

    let config_path = &args.config;
    let trace_path = &args.trace_file;

    // Create vectorized environment
    println!("Creating {} parallel environments...", args.num_envs);
    let mut vec_env = VecEnv::new(
        args.num_envs,
        config_path,
        trace_path,
        to_trace_format(&args.trace_format),
        args.max_steps,
        args.seed,
        args.noise_std,
        args.cache_fraction,
        args.live_metrics,
    )
    .map_err(|e| format!("Failed to create VecEnv: {}", e))?;

    // Reset all environments
    let mut observations = vec_env
        .reset_all()
        .map_err(|e| format!("Failed to reset envs: {}", e))?;

    let state_dim = vec_env.observation_dim();
    let action_dim = vec_env.action_space().n;

    // Setup Metis agent (single agent controls all envs)
    let mut agent = setup_combined_agent::<B>(args, state_dim, action_dim, &device)
        .map_err(|e| format!("Agent setup failed: {}", e))?;

    println!("Training with {} parallel environments", args.num_envs);
    println!(
        "GPU-native training: batch_size={}, device={:?}",
        args.batch_size, device
    );

    // Collect experience from all envs
    let mut total_steps = 0;
    let mut episode_count = 0;
    let mut episode_rewards: Vec<f64> = Vec::new();
    let mut env_cumulative_rewards: Vec<f64> = vec![0.0; args.num_envs];
    let mut env_steps: Vec<usize> = vec![0; args.num_envs];

    while episode_count < args.episodes {
        // Step all environments with batched action selection (SINGLE forward pass)
        // GPU-native: avoids GPU→CPU→GPU transfer for better performance
        let actions: Vec<usize> =
            select_actions_batched_gpu(&agent, &observations, &device, action_dim, agent.epsilon);

        #[cfg(feature = "parallel")]
        let step_results = vec_env
            .step_all_parallel(actions.clone())
            .map_err(|e| format!("Step failed: {}", e))?;

        #[cfg(not(feature = "parallel"))]
        let step_results = vec_env
            .step_all(actions.clone())
            .map_err(|e| format!("Step failed: {}", e))?;

        // Reset environments that are done and get new observations
        let reset_obs = vec_env.reset_done_environments(&step_results);

        // Store all transitions in both agent buffer and async buffer
        let mut done_count = 0;
        for (i, result) in step_results.iter().enumerate() {
            // Use reset observation if environment was reset
            let next_obs = reset_obs[i].as_ref().unwrap_or(&result.observation);

            // Accumulate rewards for this environment
            env_cumulative_rewards[i] += result.reward;
            env_steps[i] += 1;

            // Clip reward to prevent extreme values (standard DQN: ±1.0)
            let clipped_reward = result.reward.clamp(-1.0, 1.0) as f32;

            let transition = Transition {
                state: observations[i].iter().map(|&x| x as f32).collect(),
                action: actions[i],
                reward: clipped_reward,
                next_state: next_obs.iter().map(|&x| x as f32).collect(),
                done: result.done,
            };

            // Store in agent's GPU-native buffer
            agent.buffer.push(
                transition.state.clone(),
                transition.action,
                transition.reward,
                transition.next_state.clone(),
                transition.done,
            );

            if result.done {
                // Print episode completion with reward
                println!(
                    "Episode {} completed: reward={:.2}, steps={}, env={}",
                    episode_count + 1,
                    env_cumulative_rewards[i],
                    env_steps[i],
                    i
                );

                episode_rewards.push(env_cumulative_rewards[i]);
                env_cumulative_rewards[i] = 0.0;
                env_steps[i] = 0;
                episode_count += 1;
                done_count += 1;
            }
        }

        if done_count > 0 {
            println!(
                "  → {} episode(s) completed (total: {}/{})",
                done_count, episode_count, args.episodes
            );
        }

        // Use reset observations for next step
        observations = VecEnv::get_current_observations(&step_results, &reset_obs);

        total_steps += args.num_envs;

        // Show buffer fill progress during warmup
        let buffer_len = agent.buffer.len();
        let warmup_threshold = agent.warmup_batch_size;
        if !agent.warmup_complete && buffer_len < warmup_threshold {
            if total_steps % 100 == 0 {
                tracing::info!(
                    "[STAGE:TIME] Warming up: {}/{} samples ({:.1}%) - training starts at {}",
                    buffer_len,
                    warmup_threshold,
                    100.0 * buffer_len as f32 / warmup_threshold as f32,
                    warmup_threshold
                );
            }
            continue; // Skip training until we have enough for warmup batch
        }

        // Train using GPU-native sampling with warmup batch sizing
        // During warmup: train every step with small batch (256)
        // After warmup: train every 4 steps with full batch (4096)
        let steps_since_last_train = if agent.warmup_complete { 4 } else { 1 };
        let mut total_loss = 0.0;
        let mut train_steps = 0;

        // Sample directly from GPU buffer and train
        if let Some(loss) = agent.train_step_gpu_native(steps_since_last_train) {
            total_loss += loss;
            train_steps += 1;
        }

        if train_steps > 0 && total_steps % 1000 == 0 {
            let avg_loss = total_loss / train_steps as f32;
            let avg_reward =
                episode_rewards.iter().sum::<f64>() / episode_rewards.len().max(1) as f64;
            tracing::info!(
                "[STAGE:STATS] Training: avg_loss={:.4}, avg_reward={:.2}, epsilon={:.3}",
                avg_loss,
                avg_reward,
                agent.epsilon
            );
        }

        // Progress display
        if total_steps % 1000 == 0 {
            let steps_per_env = total_steps / args.num_envs;
            let avg_reward = if !episode_rewards.is_empty() {
                episode_rewards.iter().sum::<f64>() / episode_rewards.len() as f64
            } else {
                0.0
            };

            tracing::info!(
                "[STAGE:TIME]  Steps: {} total ({} per env) | Episodes: {}/{} | Avg Reward: {:.2} | ε: {:.3} | Buffer: {}/{}",
                total_steps,
                steps_per_env,
                episode_count,
                args.episodes,
                avg_reward,
                agent.epsilon,
                agent.buffer.len(),
                args.buffer_capacity
            );
        }
    }

    Ok(())
}

// ============================================================================
// METISV2 TRAINING (FUSED BANDIT + DUELING DQN)
// ============================================================================

/// Train MetisV2 policy (fused model via burnme-rly)
fn run_metis_v2_training<B: burn::tensor::backend::AutodiffBackend>(
    args: &Args,
    device: B::Device,
    _exploration: eris::policies::ExplorationConfig,
) -> Result<(), String> {
    eris::training::set_sampling_seed_for_run(args.seed);
    use burnme_rly::models::metis_v2_model::MetisV2Model;
    use burnme_rly::models::metis_v2_policy::{MetisV2Config, MetisV2Policy};
    use eris::env::VecEnv;

    println!("=== Training MetisV2 Policy (burnme-rly) ===");
    println!("Episodes: {}", args.episodes);
    println!("Max steps: {}", args.max_steps);
    println!("Batch size: {}", args.batch_size);
    println!("Learning rate: {}", args.learning_rate);
    println!("Parallel environments: {}", args.num_envs);
    println!("[TRAIN-METHOD] coordinator");

    // Create vectorized environment
    let trace_path = &args.trace_file;
    let config_path = &args.config;

    if args.num_envs == 0 {
        return Err("num_envs must be greater than 0".to_string());
    }

    println!("Creating {} parallel environments...", args.num_envs);
    let mut vec_env = VecEnv::new(
        args.num_envs,
        config_path,
        trace_path,
        to_trace_format(&args.trace_format),
        args.max_steps,
        args.seed,
        args.noise_std,
        args.cache_fraction,
        args.live_metrics,
    )
    .map_err(|e| format!("Failed to create VecEnv: {}", e))?;

    let state_dim = vec_env.observation_dim();
    let action_dim = vec_env.action_space().n;
    println!("State dim: {}, Action dim: {}", state_dim, action_dim);

    // ADJUST BUFFER CAPACITY FOR LARGE STATE DIMENSIONS
    // For large state dimensions, we need a bigger buffer for training,
    // but we cap it to avoid OOM. The minimum ensures enough samples for batching.
    let effective_buffer_capacity = if state_dim > 20 {
        // Use at least 1000 samples for training, but cap at the user's setting
        // to avoid GPU memory issues.
        let minimum = 1000;
        let adjusted = args.buffer_capacity.max(minimum);
        if adjusted > args.buffer_capacity {
            println!(
                "[STAGE:WARMUP] Increasing buffer capacity for state_dim={}: {} → {} (minimum for training)",
                state_dim, args.buffer_capacity, adjusted
            );
        }
        adjusted
    } else {
        args.buffer_capacity
    };

    // HybridRingBuffer stores on CPU; GPU allocs only during sample_batch
    let batch_mem_mb = (args.batch_size * state_dim * 4 * 5) / (1024 * 1024); // per batch
    let buffer_mem_mb = (effective_buffer_capacity * state_dim * 4 * 2) / (1024 * 1024); // CPU storage
    println!(
        "[STAGE:STATS] Estimated memory: CPU ~{} MB (buffer), GPU ~{} MB (per batch) (capacity={}, state_dim={})",
        buffer_mem_mb, batch_mem_mb, effective_buffer_capacity, state_dim
    );

    // Fused MetisV2 model: bandit (state->64->128->feature 20 + score) + dueling DQN (20->128s->V/A)
    // 66,784 parameters at (state_dim=32, feature_dim=20, action_dim=10)
    const METIS_FEATURE_DIM: usize = 20;
    let model = MetisV2Model::<B>::new(state_dim, METIS_FEATURE_DIM, action_dim, &device);

    let metis_config = MetisV2Config::default()
        .with_bandit_loss_weight(0.5)
        .with_max_gradient_norm(1.0)
        .with_batch_size(args.batch_size)
        .with_warmup_batch_size(args.warmup_batch_size)
        .with_buffer_capacity(effective_buffer_capacity);

    let mut policy = MetisV2Policy::new(model, metis_config, device.clone())
        .map_err(|e| format!("Failed to create MetisV2Policy: {}", e))?;

    println!("MetisV2 policy initialized!");

    if let Some(ref path) = args.load_checkpoint {
        let path_str = path.to_str().unwrap_or("checkpoints/metis_v2_final");
        burnme_rly::traits::GpuTrainable::load_checkpoint(&mut policy, path_str)
            .map_err(|e| format!("Failed to load checkpoint: {}", e))?;
    }

    if args.frozen {
        policy.epsilon = 0.0;
        let path = args
            .load_checkpoint
            .as_ref()
            .expect("frozen requires --load-checkpoint");
        println!(
            "[FROZEN-EVAL] loaded checkpoint {}, epsilon forced to 0.0, ALL online updates disabled (no training, no buffer pushes, no target updates, no checkpoint saves)",
            path.display()
        );
    } else if args.load_checkpoint.is_some() {
        let path = args
            .load_checkpoint
            .as_ref()
            .expect("load_checkpoint checked above");
        println!(
            "[RESUME] loaded checkpoint {} — continuing ONLINE training from loaded weights (optimizer state re-initialized; epsilon restored from checkpoint metadata)",
            path.display()
        );
    }

    // Create coordinator using burnme-rly GpuTrainingCoordinator
    // Note: VecEnv implements burnme_rly::VecEnvironment via re-export
    let training_config = burnme_rly::coordinator::TrainingConfig::new(
        args.episodes,
        args.max_steps * args.num_envs * args.episodes,
        args.batch_size,
    )
    .with_warmup_batch_size(args.warmup_batch_size)
    .with_checkpoint_interval(50_000)
    .with_train_frequency(4)
    .with_progress_interval(args.progress_interval)
    .with_seed(Some(args.seed))
    .with_frozen(args.frozen);

    let coordinator = burnme_rly::coordinator::GpuTrainingCoordinator::new(training_config);

    // Run training with timing (matches DQN/Catcher path)
    let start_time = std::time::Instant::now();
    let metrics = coordinator
        .run_training_timed(&mut policy, &mut vec_env, &device, "checkpoints/metis_v2")
        .map_err(|e| format!("Training failed: {}", e))?;
    let elapsed = start_time.elapsed();

    // Final checkpoint (unconditional): mid-run step-keyed saves exist, but
    // CleanRL-style final save guarantees a model artifact for every run
    if args.frozen {
        println!("[FROZEN-EVAL] final checkpoint save skipped (frozen run)");
    } else {
        match policy.save_checkpoint("checkpoints/metis_v2_final") {
            Ok(_) => println!("[CHECKPOINT] Final model saved to checkpoints/metis_v2_final"),
            Err(e) => eprintln!("[WARN] Final checkpoint save failed: {}", e),
        }
    }

    // Paper-correct cache hit/miss metrics (R1 experiment)
    // HIT = read from T0/T1/T2 (cache); MISS = read from T3/T4 (backend) or not found
    let metrics_cache = vec_env.cache_metrics();
    let cache_info = vec_env.cache_capacity_info();
    println!(
        "[CACHE-CONFIG] dataset_size={:.0} bytes, cache_capacity={:.0} bytes ({:.1}% working set), cache_fraction={:.2}",
        cache_info.dataset_size_bytes,
        cache_info.cache_capacity_bytes,
        cache_info.working_set_fraction * 100.0,
        cache_info.cache_fraction
    );
    println!("[TIER-STATS] total_reads: {}", metrics_cache.total_reads);
    println!(
        "[TIER-STATS] cache_hit_rate (T0-T2): {:.4}",
        metrics_cache.cache_hit_rate
    );
    for (tier_idx, share) in metrics_cache.per_tier_hit_shares.iter().enumerate() {
        println!("[TIER-STATS] Tier {} hit share: {:.4}", tier_idx, share);
    }
    println!(
        "[TIER-STATS] backend_fraction (T3-T4 + not_found): {:.4}",
        metrics_cache.backend_fraction
    );
    println!(
        "[TIER-STATS] not_found_reads: {}",
        metrics_cache.not_found_reads
    );

    // Per-tier usage logging: cumulative writes only (post-reset util/items are misleading)
    let tier_write_counts = vec_env.aggregate_tier_write_counts();
    for tier_idx in 0..tier_write_counts.len() {
        println!(
            "[TIER-USAGE] Tier {}: writes={} (cumulative)",
            tier_idx, tier_write_counts[tier_idx]
        );
    }

    println!(
        "Training complete! Episodes: {}, Avg reward: {:.2}",
        metrics.total_episodes, metrics.avg_reward
    );

    // Write structured JSON results for experiment analysis
    let mut results_json = serde_json::json!({
        "policy": "metis-v2",
        "training_method": "coordinator",
        "label": args.label,
        "trace_file": trace_path.to_str().unwrap_or("unknown"),
        "seed": args.seed,
        "noise_std": args.noise_std,
        "dataset_size_bytes": cache_info.dataset_size_bytes,
        "cache_capacity_bytes": cache_info.cache_capacity_bytes,
        "working_set_fraction": cache_info.working_set_fraction,
        "cache_fraction": cache_info.cache_fraction,
        "tier_capacities": cache_info.tier_capacities,
        "episodes": metrics.total_episodes,
        "total_steps": metrics.total_steps,
        "avg_reward": metrics.avg_reward,
        "final_loss": metrics.final_loss,
        "best_reward": metrics.best_reward,
        "elapsed_secs": metrics.training_time_secs.unwrap_or(elapsed.as_secs_f64()),
        "steps_per_second": metrics.steps_per_second.or(Some(metrics.total_steps as f64 / elapsed.as_secs_f64().max(0.001))),
        "total_reads": metrics_cache.total_reads,
        "cache_hit_rate": metrics_cache.cache_hit_rate,
        "per_tier_hit_shares": metrics_cache.per_tier_hit_shares,
        "backend_fraction": metrics_cache.backend_fraction,
        "not_found_reads": metrics_cache.not_found_reads,
        "tier_hit_counts": metrics_cache.tier_hit_counts,
        "num_cache_tiers": eris::env::NUM_CACHE_TIERS,
        "tier_write_counts": tier_write_counts,
        "config": {
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "warmup_batch_size": args.warmup_batch_size,
            "num_envs": args.num_envs,
            "buffer_capacity": args.buffer_capacity,
            "learning_rate": args.learning_rate,
            "backend": args.backend,
        }
    });
    if args.frozen {
        results_json["frozen"] = serde_json::json!(args.frozen);
        if let Some(ref path) = args.load_checkpoint {
            results_json["loaded_checkpoint"] =
                serde_json::json!(path.to_str().unwrap_or("unknown"));
        }
    } else if args.load_checkpoint.is_some() {
        if let Some(ref path) = args.load_checkpoint {
            results_json["resumed_from"] = serde_json::json!(path.to_str().unwrap_or("unknown"));
        }
    }

    let results_dir = results_dir_for(args);
    std::fs::create_dir_all(&results_dir)
        .map_err(|e| format!("Failed to create results dir: {}", e))?;
    let trace_name = trace_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("trace");
    let frozen_suffix = if args.frozen { "_frozen" } else { "" };
    let frac_suffix = if args.cache_fraction != 1.0 {
        format!("_frac{:.2}", args.cache_fraction)
    } else {
        String::new()
    };
    let results_path = results_dir.join(format!(
        "{}_{}_seed{}_noise{:.2}{}{}.json",
        "metis-v2", trace_name, args.seed, args.noise_std, frozen_suffix, frac_suffix
    ));
    std::fs::write(
        &results_path,
        serde_json::to_string_pretty(&results_json).unwrap(),
    )
    .map_err(|e| format!("Failed to write results: {}", e))?;
    println!("[RESULTS] Saved to: {:?}", results_path);

    Ok(())
}

/// Select actions for ALL environments in a single batched forward pass.
///
/// This is ~16x faster than calling forward() 16 times because:
/// - One GPU kernel launch vs 16 launches
/// - One memory transfer vs 16 transfers
/// - Better GPU utilization
///
/// The epsilon-greedy decision is made PER-ENVIRONMENT after getting all Q-values.
#[allow(dead_code)]
fn select_actions_batched<B: burn::tensor::backend::AutodiffBackend>(
    agent: &CombinedAgent<B>,
    observations: &[Vec<f64>],
    device: &B::Device,
    action_dim: usize,
    epsilon: f32,
) -> Vec<usize> {
    use burn::tensor::Tensor;

    use rand::RngExt;

    let batch_size = observations.len();
    if batch_size == 0 {
        return Vec::new();
    }

    // Step 1: Stack all observations into a single batch tensor
    let state_dim = observations[0].len();
    let states_flat: Vec<f32> = observations
        .iter()
        .flat_map(|obs| obs.iter().map(|&x| x as f32))
        .collect();

    let states_data = TensorData::new(states_flat, [batch_size, state_dim]);
    let states_tensor: Tensor<B, 2> = Tensor::from_data(states_data.convert::<f32>(), device);

    // Step 2: SINGLE forward pass for ALL environments
    let (_, _, q_values) = agent.model.forward(states_tensor);

    // Step 3: Get Q-values as slice for per-environment processing
    let q_data = q_values.into_data().convert::<f32>();
    let q_slice: &[f32] = q_data.as_slice().unwrap();

    // Step 4: For EACH environment, decide: random or greedy?
    // Use the global deterministic sampling seed so CPU-side exploration matches
    // the rest of the run's seed. Pre-generate all random values in one pass so
    // the mutable RNG is not borrowed across closures. Draw from the shared
    // advancing sequence so successive calls differ (no frozen-mask bug).
    let mut rng = eris::training::sampling_rng();
    let explore_values: Vec<f32> = (0..batch_size).map(|_| rng.random::<f32>()).collect();
    let random_actions: Vec<usize> = (0..batch_size)
        .map(|_| rng.random_range(0..action_dim))
        .collect();

    explore_values
        .into_iter()
        .zip(random_actions)
        .zip(0..batch_size)
        .map(|((rand_val, random_action), i)| {
            // Epsilon-greedy: per-environment exploration
            if rand_val < epsilon {
                // EXPLORE: random action for this specific environment
                random_action
            } else {
                // EXPLOIT: use the Q-values we computed
                let start = i * action_dim;
                let end = start + action_dim;
                let q_for_this_env = &q_slice[start..end];

                // Argmax: select action with highest Q-value
                q_for_this_env
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            }
        })
        .collect()
}

/// Select actions for ALL environments using GPU-native epsilon-greedy.
///
/// This version avoids GPU→CPU→GPU transfer by keeping all computation on GPU
/// until the final Vec<usize> result is needed.
///
/// All tensors are 1D [batch_size] for consistent shape handling.
fn select_actions_batched_gpu<B: burn::tensor::backend::AutodiffBackend>(
    agent: &CombinedAgent<B>,
    observations: &[Vec<f64>],
    device: &B::Device,
    action_dim: usize,
    epsilon: f32,
) -> Vec<usize> {
    use burn::tensor::{Distribution, Int, Tensor, TensorData};

    let batch_size = observations.len();
    if batch_size == 0 {
        return Vec::new();
    }

    // Step 1: Stack all observations into a single batch tensor (already GPU)
    let state_dim = observations[0].len();
    let states_flat: Vec<f32> = observations
        .iter()
        .flat_map(|obs| obs.iter().map(|&x| x as f32))
        .collect();

    let states_data = TensorData::new(states_flat, [batch_size, state_dim]);
    let states_tensor: Tensor<B, 2> = Tensor::from_data(states_data.convert::<f32>(), device);

    // Step 2: SINGLE forward pass for ALL environments (GPU)
    let (_, _, q_values) = agent.model.forward(states_tensor);

    // Step 3: Generate random actions on GPU [batch_size] with values in [0, action_dim)
    let random_float = Tensor::<B, 1>::random(
        [batch_size],
        Distribution::Uniform(0.0, action_dim as f64),
        device,
    );
    let random_actions: Tensor<B, 1, Int> = random_float.int(); // [batch_size]

    // Step 4: Get greedy actions on GPU using argmax, then reshape to 1D
    let greedy_actions_2d = q_values.clone().argmax(1); // [batch_size, 1]
    let greedy_actions: Tensor<B, 1, Int> = greedy_actions_2d.reshape([batch_size]); // [batch_size]

    // Step 5: Generate random values [0,1] for epsilon-greedy decision
    let random_vals = Tensor::<B, 1>::random([batch_size], Distribution::Uniform(0.0, 1.0), device);

    // Step 6: Create explore mask: random_vals < epsilon
    let explore_mask = random_vals.lower_elem(epsilon as f64); // Tensor<B, 1, Bool>
    let explore_int: Tensor<B, 1, Int> = explore_mask.int(); // 1 for explore, 0 for exploit [batch_size]

    // Step 7: Select actions using mask_where
    // mask_where: where condition == 0, use second arg; else use first arg
    // So: where explore_int == 0 (exploit), use greedy; else use random
    // Both tensors are [batch_size], no reshape needed
    let selected = random_actions.mask_where(explore_int.equal_elem(0), greedy_actions);

    // Step 8: Convert to Vec<usize> - only sync point
    let actions_data = selected.into_data().convert::<i64>();
    let actions_slice: &[i64] = actions_data.as_slice().unwrap();
    actions_slice.iter().map(|&x| x as usize).collect()
}

// ============================================================================
// GENERIC TRAIN FUNCTION
// ============================================================================

/// Train Metis (single environment).
fn run_training<B: burn::tensor::backend::AutodiffBackend>(
    args: &Args,
    device: B::Device,
) -> Result<(), String> {
    eris::training::set_sampling_seed_for_run(args.seed);
    use eris::env::Environment;
    use eris::env::IOBufferEnv;
    use eris::space::Space;

    // Create environment
    let config_path = &args.config;
    let trace_path = &args.trace_file;
    #[cfg(debug_assertions)]
    eprintln!("DEBUG: Creating environment");
    let mut env = IOBufferEnv::new(
        config_path,
        trace_path,
        to_trace_format(&args.trace_format),
        args.max_steps,
        None,
        None,
        Some(args.noise_std),
        Some(args.cache_fraction),
    )
    .map_err(|e| format!("Failed to create environment: {}", e))?;
    env.seed(args.seed);
    #[cfg(debug_assertions)]
    eprintln!("DEBUG: Environment created");

    // Get dimensions from environment
    let state_dim = env.observation_space().dim();
    let action_dim = env.action_space().n;
    #[cfg(debug_assertions)]
    eprintln!("DEBUG: state_dim={}, action_dim={}", state_dim, action_dim);

    // Setup Metis agent
    let mut agent = setup_combined_agent::<B>(args, state_dim, action_dim, &device)
        .map_err(|e| format!("Combined setup failed: {}", e))?;

    println!("Starting training for {} episodes...", args.episodes);
    println!("State dim: {}, Action dim: {}", state_dim, action_dim);
    println!("Model: metis");
    println!();

    // GENERIC TRAINING LOOP
    let mut episode_rewards = Vec::with_capacity(args.episodes);

    for episode in 0..args.episodes {
        let mut state = env.reset();
        let mut episode_reward = 0.0;
        let mut done = false;
        let mut step = 0;

        while !done && step < args.max_steps {
            // Select action using epsilon-greedy policy
            let action = select_action(&agent, &state, &env, agent.epsilon, &args.config);

            // Step environment
            let (next_state, reward, done_flag) = env.step(action);
            episode_reward += reward;

            // Clip reward to prevent extreme values (standard DQN: ±1.0)
            let clipped_reward = reward.clamp(-1.0, 1.0) as f32;

            // Store transition in GPU-native buffer
            agent.buffer.push(
                state.iter().map(|&x| x as f32).collect(),
                action,
                clipped_reward,
                next_state.iter().map(|&x| x as f32).collect(),
                done_flag,
            );

            // Train using GPU-native sampling with warmup batch sizing
            // During warmup: train every step with small batch (256)
            // After warmup: train every 4 steps with full batch (4096)
            let buffer_len = agent.buffer.len();
            let warmup_threshold = agent.warmup_batch_size;
            if buffer_len >= warmup_threshold {
                let steps_since_last_train = if agent.warmup_complete { 4 } else { 1 };
                if let Some(_loss) = agent.train_step_gpu_native(steps_since_last_train) {
                    // Loss reported asynchronously
                }
            }

            state = next_state;
            done = done_flag;
            step += 1;
        }

        // Decay epsilon
        agent.epsilon = (agent.epsilon * agent.config.epsilon_decay).max(agent.config.epsilon_end);

        episode_rewards.push(episode_reward);

        // Print progress
        println!(
            "Episode {}/{}: reward={:.2}, steps={}, epsilon={:.3}",
            episode + 1,
            args.episodes,
            episode_reward,
            step,
            agent.epsilon
        );

        // SAVE CHECKPOINT every 10 episodes
        if (episode + 1) % 10 == 0 || episode == args.episodes - 1 {
            let avg_reward = if !episode_rewards.is_empty() {
                episode_rewards.iter().sum::<f64>() / episode_rewards.len() as f64
            } else {
                0.0
            };
            let checkpoint_path = format!("checkpoints/metis_episode_{}", episode + 1);
            save_checkpoint(&agent, &checkpoint_path, episode + 1, avg_reward as f32)
                .map_err(|e| format!("Failed to save checkpoint: {}", e))?;
            tracing::info!("  [STAGE:SAVE] Saved checkpoint: {}.mpk", checkpoint_path);
        }
    }

    // FINAL SAVE
    let avg_reward = episode_rewards.iter().sum::<f64>() / episode_rewards.len() as f64;
    let final_path = "checkpoints/metis_final";
    save_checkpoint(&agent, final_path, args.episodes, avg_reward as f32)
        .map_err(|e| format!("Failed to save final checkpoint: {}", e))?;

    // PRINT SUMMARY
    println!("\nTraining complete!");
    println!("Model: metis");
    println!("Total episodes: {}", args.episodes);
    println!("Average reward: {:.2}", avg_reward);
    println!("Final epsilon: {:.3}", agent.epsilon);
    println!("Checkpoints saved to: checkpoints/metis_*.mpk");

    Ok(())
}

// ============================================================================
// ACTION SELECTION
// ============================================================================

/// Select action using epsilon-greedy policy.
fn select_action<B: burn::tensor::backend::AutodiffBackend>(
    agent: &CombinedAgent<B>,
    state: &[f64],
    env: &eris::env::IOBufferEnv,
    epsilon: f32,
    config_path: &PathBuf,
) -> usize {
    use burn::tensor::Tensor;
    use eris::config_old::Config;
    use eris::env::Environment;
    use eris::tier::{Tier, TierSelector};

    use rand::RngExt;

    // Epsilon-greedy: random action with probability epsilon. Draw from the
    // shared advancing sequence so repeated calls within the same run differ.
    let mut rng = eris::training::sampling_rng();
    if rng.random::<f32>() < epsilon {
        let action_space = env.action_space();
        return rng.random_range(0..action_space.n);
    }

    // Convert state to tensor and get Q-values from model
    let state_f32: Vec<f32> = state.iter().map(|&x| x as f32).collect();
    let state_data = TensorData::new(state_f32.clone(), [1, state_f32.len()]);
    let state_tensor: Tensor<B, 2> = Tensor::from_data(state_data.convert::<f32>(), &agent.device);

    // Create TierSelector for action mapping
    let tier_configs = match Config::from_file(config_path) {
        Ok(cfg) => cfg.tier,
        Err(_) => (0..5)
            .map(|i| eris::config_old::TierConfig {
                name: format!("tier_{}", i),
                tier_id: i as u32,
                capacity: 100.0,
                access_latency: 0.01,
                description: String::new(),
            })
            .collect(),
    };
    let tier_selector = TierSelector::new(tier_configs.into_iter().map(Tier::new).collect());

    // Forward pass through model
    agent
        .model
        .select_action(state_tensor, &tier_selector, epsilon)
}

// ============================================================================
// METIS AGENT SETUP
// ============================================================================

fn setup_combined_agent<B: burn::tensor::backend::AutodiffBackend>(
    args: &Args,
    state_dim: usize,
    action_dim: usize,
    device: &B::Device,
) -> Result<CombinedAgent<B>, Box<dyn std::error::Error>> {
    use eris::config::{BanditConfig, CombinedBanditDQNConfig, DQNConfig};
    use eris::training::TrainingConfig;

    println!("Setting up Combined Model (Bandit + DQN)...");

    let bandit_config = BanditConfig::builder()
        .input_dim(state_dim)
        .hidden_layers(vec![64, 128])
        .feature_dim(20)
        .build()?;

    let dqn_config = DQNConfig::builder()
        .input_dim(20)
        .action_dim(action_dim)
        .hidden_layers(vec![128, 128])
        .dueling(true)
        .build()?;

    let model_config = CombinedBanditDQNConfig::builder()
        .bandit(bandit_config)
        .dqn(dqn_config)
        .build()?;

    let training_config = TrainingConfig {
        learning_rate: args.learning_rate,
        gamma: 0.99,
        epsilon_start: args.epsilon_start,
        epsilon_end: args.epsilon_end,
        epsilon_decay: args.epsilon_decay,
        batch_size: args.batch_size,
        buffer_capacity: args.buffer_capacity,
        target_update_freq: 10,
        tau: 0.005,
        backend: "ndarray".to_string(),
        checkpoint_interval: 10,
        max_gradient_norm: 1.0,
        warmup_batch_size: args.warmup_batch_size,
    };

    let agent = CombinedAgent::<B>::new(training_config, model_config, device.clone());

    println!("Combined agent ready!");
    println!("  State dim: {}", state_dim);
    println!("  Bandit: {} -> [64,128] -> 20 features", state_dim);
    println!("  DQN: 20 -> [128,128] -> {} Q-values", action_dim);

    Ok(agent)
}

// ============================================================================
// CHECKPOINT SAVING
// ============================================================================

fn save_checkpoint<B: burn::tensor::backend::AutodiffBackend>(
    agent: &CombinedAgent<B>,
    path: &str,
    episode: usize,
    avg_reward: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::fs;

    fs::create_dir_all("checkpoints")?;
    agent.save_checkpoint(path, episode, avg_reward)?;

    Ok(())
}

// ============================================================================
// CATCHER TRAINING (DDPG ACTOR-CRITIC WITH COORDINATOR)
// ============================================================================

/// Train Catcher policy (DDPG Actor-Critic with continuous actions) using VecEnv and GpuTrainingCoordinator.
fn run_catcher_training<B: burn::tensor::backend::AutodiffBackend>(
    args: &Args,
    device: B::Device,
) -> Result<(), String> {
    eris::training::set_sampling_seed_for_run(args.seed);
    use burnme_rly::coordinator::GpuTrainingCoordinator;
    use eris::env::VecEnv;
    use eris::policies::CatcherPolicy;
    println!("=== Training Catcher (DDPG) with GpuTrainingCoordinator ===");
    println!("Episodes: {}", args.episodes);
    println!("Max steps: {}", args.max_steps);
    println!("Batch size: {}", args.batch_size);
    println!("Learning rate: {}", args.learning_rate);
    println!("Parallel environments: {}", args.num_envs);
    println!("[TRAIN-METHOD] coordinator");

    // Validate num_envs
    if args.num_envs == 0 {
        return Err("num_envs must be greater than 0".to_string());
    }

    // Validate buffer capacity
    if args.buffer_capacity < args.batch_size * 4 {
        return Err(format!(
            "buffer_capacity ({}) must be >= batch_size * 4 ({})",
            args.buffer_capacity,
            args.batch_size * 4
        ));
    }

    // Create vectorized environment
    let trace_path = &args.trace_file;
    let config_path = &args.config;

    println!("Creating {} parallel environments...", args.num_envs);
    let mut vec_env = VecEnv::new(
        args.num_envs,
        config_path,
        trace_path,
        to_trace_format(&args.trace_format),
        args.max_steps,
        args.seed,
        args.noise_std,
        args.cache_fraction,
        args.live_metrics,
    )
    .map_err(|e| format!("Failed to create VecEnv: {}", e))?;

    // Get dimensions from environment
    let state_dim = vec_env.observation_dim();
    let action_dim = vec_env.action_space().n;

    println!("State dim: {}", state_dim);
    println!("Action dim: {}", action_dim);

    // Create Catcher policy with custom buffer capacity and dimensions from environment
    let mut policy = CatcherPolicy::<B>::with_config(
        device.clone(),
        args.buffer_capacity,
        state_dim,              // from environment observation space
        action_dim,             // from environment action space
        100,                    // target_update_freq
        args.batch_size,        // NEW: wire from CLI
        args.warmup_batch_size, // NEW: wire from CLI
    );

    // Validate dimensions match environment
    assert_eq!(
        policy.state_dim(),
        state_dim,
        "Policy state_dim {} != environment observation_dim {}",
        policy.state_dim(),
        state_dim
    );

    println!("Catcher policy initialized!");
    println!(
        "GPU-native training: batch_size={}, warmup_batch_size={}, device={:?}",
        args.batch_size,
        eris::training::GpuTrainable::warmup_batch_size(&policy),
        device
    );

    // Create training coordinator with configuration
    let training_config = burnme_rly::coordinator::TrainingConfig::new(
        args.episodes,
        args.max_steps * args.num_envs * args.episodes,
        args.batch_size,
    )
    .with_warmup_batch_size(args.warmup_batch_size)
    .with_train_frequency(4)
    .with_checkpoint_interval(50_000)
    .with_progress_interval(args.progress_interval)
    .with_seed(Some(args.seed));

    let coordinator = GpuTrainingCoordinator::new(training_config);

    println!("\nStarting Catcher training with GpuTrainingCoordinator...");
    println!(
        "Warmup: {} samples → {} samples",
        coordinator.config.warmup_batch_size, coordinator.config.batch_size
    );
    // R4 (accepted design, review): the coordinator advances
    // steps_since_last_train by num_envs per lockstep step, so with
    // num_envs >= train_frequency the gate is true on EVERY lockstep
    // step — the effective cadence is one gradient step per lockstep
    // iteration, not every train_frequency env steps. Print the truth.
    println!(
        "Train cadence: one gradient step per lockstep step while the buffer can sample (train_frequency={}, num_envs={}; the {}-step gate is always true at this num_envs)",
        coordinator.config.train_frequency,
        args.num_envs,
        coordinator.config.train_frequency
    );

    // Run training using coordinator
    let start_time = std::time::Instant::now();
    let metrics = coordinator
        .run_training::<CatcherPolicy<B>, VecEnv, B, _>(
            &mut policy,
            &mut vec_env,
            &device,
            "checkpoints/catcher",
        )
        .map_err(|e| format!("Training failed: {}", e))?;
    let elapsed = start_time.elapsed();

    // Final checkpoint (unconditional): mid-run step-keyed saves exist, but
    // CleanRL-style final save guarantees a model artifact for every run
    match policy.save_checkpoint("checkpoints/catcher_final") {
        Ok(_) => println!("[CHECKPOINT] Final model saved to checkpoints/catcher_final"),
        Err(e) => eprintln!("[WARN] Final checkpoint save failed: {}", e),
    }

    // Paper-correct cache hit/miss metrics (R1 experiment)
    // HIT = read from T0/T1/T2 (cache); MISS = read from T3/T4 (backend) or not found
    let metrics_cache = vec_env.cache_metrics();
    let cache_info = vec_env.cache_capacity_info();
    println!(
        "[CACHE-CONFIG] dataset_size={:.0} bytes, cache_capacity={:.0} bytes ({:.1}% working set), cache_fraction={:.2}",
        cache_info.dataset_size_bytes,
        cache_info.cache_capacity_bytes,
        cache_info.working_set_fraction * 100.0,
        cache_info.cache_fraction
    );
    println!("[TIER-STATS] total_reads: {}", metrics_cache.total_reads);
    println!(
        "[TIER-STATS] cache_hit_rate (T0-T2): {:.4}",
        metrics_cache.cache_hit_rate
    );
    for (tier_idx, share) in metrics_cache.per_tier_hit_shares.iter().enumerate() {
        println!("[TIER-STATS] Tier {} hit share: {:.4}", tier_idx, share);
    }
    println!(
        "[TIER-STATS] backend_fraction (T3-T4 + not_found): {:.4}",
        metrics_cache.backend_fraction
    );
    println!(
        "[TIER-STATS] not_found_reads: {}",
        metrics_cache.not_found_reads
    );

    // Per-tier usage logging: cumulative writes only (post-reset util/items are misleading)
    let tier_write_counts = vec_env.aggregate_tier_write_counts();
    for tier_idx in 0..tier_write_counts.len() {
        println!(
            "[TIER-USAGE] Tier {}: writes={} (cumulative)",
            tier_idx, tier_write_counts[tier_idx]
        );
    }

    // Print final metrics
    println!("\n{}", "=".repeat(60));
    tracing::info!("[STAGE:DONE] Catcher Training Complete!");
    println!("{}", "=".repeat(60));
    println!("Total episodes: {}", metrics.total_episodes);
    println!(
        "Total steps: {} ({:.0} per env)",
        metrics.total_steps,
        metrics.total_steps as f64 / args.num_envs as f64
    );
    println!("Average reward: {:.2}", metrics.avg_reward);
    println!("Final loss: {:.4}", metrics.final_loss);
    println!(
        "Final noise_std: {:.3}",
        eris::training::GpuTrainable::epsilon(&policy)
    );
    println!("Elapsed time: {:.2}s", elapsed.as_secs_f64());
    println!(
        "Throughput: {:.0} steps/sec",
        metrics.total_steps as f64 / elapsed.as_secs_f64()
    );
    println!("\nCheckpoints saved to: checkpoints/catcher_episode_*.mpk");

    // Write structured JSON results for experiment analysis
    let results_json = serde_json::json!({
        "policy": "catcher",
        "training_method": "coordinator",
        "label": args.label,
        "trace_file": trace_path.to_str().unwrap_or("unknown"),
        "seed": args.seed,
        "noise_std": args.noise_std,
        "dataset_size_bytes": cache_info.dataset_size_bytes,
        "cache_capacity_bytes": cache_info.cache_capacity_bytes,
        "working_set_fraction": cache_info.working_set_fraction,
        "cache_fraction": cache_info.cache_fraction,
        "tier_capacities": cache_info.tier_capacities,
        "episodes": metrics.total_episodes,
        "total_steps": metrics.total_steps,
        "avg_reward": metrics.avg_reward,
        "final_loss": metrics.final_loss,
        "best_reward": metrics.best_reward,
        "elapsed_secs": metrics.training_time_secs.unwrap_or(elapsed.as_secs_f64()),
        "steps_per_second": metrics.steps_per_second.or(Some(metrics.total_steps as f64 / elapsed.as_secs_f64().max(0.001))),
        "total_reads": metrics_cache.total_reads,
        "cache_hit_rate": metrics_cache.cache_hit_rate,
        "per_tier_hit_shares": metrics_cache.per_tier_hit_shares,
        "backend_fraction": metrics_cache.backend_fraction,
        "not_found_reads": metrics_cache.not_found_reads,
        "tier_hit_counts": metrics_cache.tier_hit_counts,
        "num_cache_tiers": eris::env::NUM_CACHE_TIERS,
        "tier_write_counts": tier_write_counts,
        "config": {
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "warmup_batch_size": args.warmup_batch_size,
            "num_envs": args.num_envs,
            "buffer_capacity": args.buffer_capacity,
            "learning_rate": args.learning_rate,
            "backend": args.backend,
        }
    });

    let results_dir = results_dir_for(args);
    std::fs::create_dir_all(&results_dir)
        .map_err(|e| format!("Failed to create results dir: {}", e))?;
    let trace_name = trace_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("trace");
    let frac_suffix = if args.cache_fraction != 1.0 {
        format!("_frac{:.2}", args.cache_fraction)
    } else {
        String::new()
    };
    let results_path = results_dir.join(format!(
        "{}_{}_seed{}_noise{:.2}{}.json",
        "catcher", trace_name, args.seed, args.noise_std, frac_suffix
    ));
    std::fs::write(
        &results_path,
        serde_json::to_string_pretty(&results_json).unwrap(),
    )
    .map_err(|e| format!("Failed to write results: {}", e))?;
    println!("[RESULTS] Saved to: {:?}", results_path);

    Ok(())
}

// ============================================================================
// DQN TRAINING (PURE DQN WITH EXPLORATION)
// ============================================================================

/// Train DQN policy (standalone DQN without bandit) using VecEnv and GpuTrainingCoordinator.
fn run_dqn_training<B: burn::tensor::backend::AutodiffBackend>(
    args: &Args,
    device: B::Device,
    exploration: eris::policies::ExplorationConfig,
) -> Result<(), String> {
    eris::training::set_sampling_seed_for_run(args.seed);
    use burnme_rly::coordinator::GpuTrainingCoordinator;
    use eris::env::VecEnv;
    use eris::policies::{DQNExplorerConfig, DQNPolicy};
    println!("=== Training DQN Policy with VecEnv ===");
    println!("Episodes: {}", args.episodes);
    println!("Max steps: {}", args.max_steps);
    println!("Batch size: {}", args.batch_size);
    println!("Learning rate: {}", args.learning_rate);
    println!("Parallel environments: {}", args.num_envs);
    println!("Exploration: {:?}", exploration);
    println!("[TRAIN-METHOD] coordinator");

    // Validate num_envs
    if args.num_envs == 0 {
        return Err("num_envs must be greater than 0".to_string());
    }

    // Validate buffer capacity
    if args.buffer_capacity < args.batch_size * 4 {
        return Err(format!(
            "buffer_capacity ({}) must be >= batch_size * 4 ({})",
            args.buffer_capacity,
            args.batch_size * 4
        ));
    }

    // Create vectorized environment (like Metis)
    let trace_path = &args.trace_file;
    let config_path = &args.config;

    println!("Creating {} parallel environments...", args.num_envs);
    let mut vec_env = VecEnv::new(
        args.num_envs,
        config_path,
        trace_path,
        to_trace_format(&args.trace_format),
        args.max_steps,
        args.seed,
        args.noise_std,
        args.cache_fraction,
        args.live_metrics,
    )
    .map_err(|e| format!("Failed to create VecEnv: {}", e))?;

    // Get dimensions from environment
    let state_dim = vec_env.observation_dim();
    let action_dim = vec_env.action_space().n;

    println!("State dim: {}", state_dim);
    println!("Action dim: {}", action_dim);

    // ADJUST BUFFER CAPACITY FOR LARGE STATE DIMENSIONS
    // For large state dimensions, we need a bigger buffer for training,
    // but we cap it to avoid OOM. The minimum ensures enough samples for batching.
    let effective_buffer_capacity = if state_dim > 20 {
        // Use at least 1000 samples for training, but cap at the user's setting
        // to avoid GPU memory issues.
        let minimum = 1000;
        let adjusted = args.buffer_capacity.max(minimum);
        if adjusted > args.buffer_capacity {
            println!(
                "[STAGE:WARMUP] Increasing buffer capacity for state_dim={}: {} → {} (minimum for training)",
                state_dim, args.buffer_capacity, adjusted
            );
        }
        adjusted
    } else {
        args.buffer_capacity
    };

    // HybridRingBuffer stores on CPU; GPU allocs only during sample_batch
    let batch_mem_mb = (args.batch_size * state_dim * 4 * 5) / (1024 * 1024); // per batch
    let buffer_mem_mb = (effective_buffer_capacity * state_dim * 4 * 2) / (1024 * 1024); // CPU storage
    println!(
        "[STAGE:STATS] Estimated memory: CPU ~{} MB (buffer), GPU ~{} MB (per batch) (capacity={}, state_dim={})",
        buffer_mem_mb, batch_mem_mb, effective_buffer_capacity, state_dim
    );

    // Create DQN config
    let dqn_config = eris::config::DQNConfig::builder()
        .input_dim(state_dim)
        .hidden_layers(vec![128, 128])
        .action_dim(action_dim)
        .dueling(true)
        .build()
        .map_err(|e| format!("DQN config failed: {}", e))?;

    // Create DQN explorer config
    let dqn_explorer_config = DQNExplorerConfig::new(dqn_config, exploration)
        .with_learning_rate(args.learning_rate as f32)
        .with_gamma(0.99)
        .with_batch_size(args.batch_size)
        .with_buffer_capacity(effective_buffer_capacity)
        .with_warmup_batch_size(args.warmup_batch_size);

    // Create DQN policy
    let mut policy = DQNPolicy::<B>::new(dqn_explorer_config, device.clone());

    println!("DQN policy initialized!");
    println!(
        "GPU-native training: batch_size={}, warmup_batch_size={}, device={:?}",
        args.batch_size,
        eris::training::GpuTrainable::warmup_batch_size(&policy),
        device
    );

    // Log backend information using utility function
    log_backend_info::<B>("run_dqn_training", &device);

    // Create training coordinator with configuration
    let training_config = burnme_rly::coordinator::TrainingConfig::new(
        args.episodes,
        args.max_steps * args.num_envs * args.episodes,
        args.batch_size,
    )
    .with_warmup_batch_size(args.warmup_batch_size)
    .with_train_frequency(4)
    .with_checkpoint_interval(50_000)
    .with_progress_interval(args.progress_interval)
    .with_seed(Some(args.seed));

    let coordinator = GpuTrainingCoordinator::new(training_config);

    println!("\nStarting training with GpuTrainingCoordinator...");
    println!(
        "Warmup: {} samples → {} samples",
        coordinator.config.warmup_batch_size, coordinator.config.batch_size
    );
    // R4 (accepted design, review): the coordinator advances
    // steps_since_last_train by num_envs per lockstep step, so with
    // num_envs >= train_frequency the gate is true on EVERY lockstep
    // step — the effective cadence is one gradient step per lockstep
    // iteration, not every train_frequency env steps. Print the truth.
    println!(
        "Train cadence: one gradient step per lockstep step while the buffer can sample (train_frequency={}, num_envs={}; the {}-step gate is always true at this num_envs)",
        coordinator.config.train_frequency,
        args.num_envs,
        coordinator.config.train_frequency
    );

    // Run training using coordinator (like Metis)
    let start_time = std::time::Instant::now();
    let metrics = coordinator
        .run_training::<DQNPolicy<B>, VecEnv, B, _>(
            &mut policy,
            &mut vec_env,
            &device,
            "checkpoints/dqn",
        )
        .map_err(|e| format!("Training failed: {}", e))?;
    let elapsed = start_time.elapsed();

    // Final checkpoint (unconditional): mid-run step-keyed saves exist, but
    // CleanRL-style final save guarantees a model artifact for every run
    match policy.save_checkpoint("checkpoints/dqn_final") {
        Ok(_) => println!("[CHECKPOINT] Final model saved to checkpoints/dqn_final"),
        Err(e) => eprintln!("[WARN] Final checkpoint save failed: {}", e),
    }

    // Paper-correct cache hit/miss metrics (R1 experiment)
    // HIT = read from T0/T1/T2 (cache); MISS = read from T3/T4 (backend) or not found
    let metrics_cache = vec_env.cache_metrics();
    let cache_info = vec_env.cache_capacity_info();
    println!(
        "[CACHE-CONFIG] dataset_size={:.0} bytes, cache_capacity={:.0} bytes ({:.1}% working set), cache_fraction={:.2}",
        cache_info.dataset_size_bytes,
        cache_info.cache_capacity_bytes,
        cache_info.working_set_fraction * 100.0,
        cache_info.cache_fraction
    );
    println!("[TIER-STATS] total_reads: {}", metrics_cache.total_reads);
    println!(
        "[TIER-STATS] cache_hit_rate (T0-T2): {:.4}",
        metrics_cache.cache_hit_rate
    );
    for (tier_idx, share) in metrics_cache.per_tier_hit_shares.iter().enumerate() {
        println!("[TIER-STATS] Tier {} hit share: {:.4}", tier_idx, share);
    }
    println!(
        "[TIER-STATS] backend_fraction (T3-T4 + not_found): {:.4}",
        metrics_cache.backend_fraction
    );
    println!(
        "[TIER-STATS] not_found_reads: {}",
        metrics_cache.not_found_reads
    );

    // Per-tier usage logging: cumulative writes only (post-reset util/items are misleading)
    let tier_write_counts = vec_env.aggregate_tier_write_counts();
    for tier_idx in 0..tier_write_counts.len() {
        println!(
            "[TIER-USAGE] Tier {}: writes={} (cumulative)",
            tier_idx, tier_write_counts[tier_idx]
        );
    }

    // Print final metrics
    println!("\n{}", "=".repeat(60));
    tracing::info!("[STAGE:DONE] Training Complete!");
    println!("{}", "=".repeat(60));
    println!("Total episodes: {}", metrics.total_episodes);
    println!(
        "Total steps: {} ({:.0} per env)",
        metrics.total_steps,
        metrics.total_steps as f64 / args.num_envs as f64
    );
    println!("Average reward: {:.2}", metrics.avg_reward);
    println!("Final loss: {:.4}", metrics.final_loss);
    println!("Final epsilon: {:.3}", policy.get_exploration_param());
    println!("Elapsed time: {:.2}s", elapsed.as_secs_f64());
    println!(
        "Throughput: {:.0} steps/sec",
        metrics.total_steps as f64 / elapsed.as_secs_f64()
    );
    println!("\nCheckpoints saved to: checkpoints/dqn_episode_*.mpk");

    // Write structured JSON results for experiment analysis
    let results_json = serde_json::json!({
        "policy": "dqn",
        "training_method": "coordinator",
        "label": args.label,
        "trace_file": trace_path.to_str().unwrap_or("unknown"),
        "seed": args.seed,
        "noise_std": args.noise_std,
        "dataset_size_bytes": cache_info.dataset_size_bytes,
        "cache_capacity_bytes": cache_info.cache_capacity_bytes,
        "working_set_fraction": cache_info.working_set_fraction,
        "cache_fraction": cache_info.cache_fraction,
        "tier_capacities": cache_info.tier_capacities,
        "episodes": metrics.total_episodes,
        "total_steps": metrics.total_steps,
        "avg_reward": metrics.avg_reward,
        "final_loss": metrics.final_loss,
        "best_reward": metrics.best_reward,
        "elapsed_secs": metrics.training_time_secs.unwrap_or(elapsed.as_secs_f64()),
        "steps_per_second": metrics.steps_per_second.or(Some(metrics.total_steps as f64 / elapsed.as_secs_f64().max(0.001))),
        "total_reads": metrics_cache.total_reads,
        "cache_hit_rate": metrics_cache.cache_hit_rate,
        "per_tier_hit_shares": metrics_cache.per_tier_hit_shares,
        "backend_fraction": metrics_cache.backend_fraction,
        "not_found_reads": metrics_cache.not_found_reads,
        "tier_hit_counts": metrics_cache.tier_hit_counts,
        "num_cache_tiers": eris::env::NUM_CACHE_TIERS,
        "tier_write_counts": tier_write_counts,
        "config": {
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "warmup_batch_size": args.warmup_batch_size,
            "num_envs": args.num_envs,
            "buffer_capacity": args.buffer_capacity,
            "learning_rate": args.learning_rate,
            "backend": args.backend,
        }
    });

    let results_dir = results_dir_for(args);
    std::fs::create_dir_all(&results_dir)
        .map_err(|e| format!("Failed to create results dir: {}", e))?;
    let trace_name = trace_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("trace");
    let frac_suffix = if args.cache_fraction != 1.0 {
        format!("_frac{:.2}", args.cache_fraction)
    } else {
        String::new()
    };
    let results_path = results_dir.join(format!(
        "{}_{}_seed{}_noise{:.2}{}.json",
        "dqn", trace_name, args.seed, args.noise_std, frac_suffix
    ));
    std::fs::write(
        &results_path,
        serde_json::to_string_pretty(&results_json).unwrap(),
    )
    .map_err(|e| format!("Failed to write results: {}", e))?;
    println!("[RESULTS] Saved to: {:?}", results_path);

    Ok(())
}

// ============================================================================
// BANDIT TRAINING (STANDALONE CONTEXTUAL BANDIT)
// ============================================================================

/// Train Bandit policy (standalone contextual bandit without DQN) using VecEnv and GpuTrainingCoordinator.
fn run_bandit_coordinator_training<B: burn::tensor::backend::AutodiffBackend>(
    args: &Args,
    device: B::Device,
    exploration: eris::policies::ExplorationConfig,
) -> Result<(), String> {
    eris::training::set_sampling_seed_for_run(args.seed);
    use burnme_rly::coordinator::GpuTrainingCoordinator;
    use eris::env::VecEnv;
    use eris::policies::{BanditPolicy, BanditPolicyConfig};
    println!("=== Training Bandit Policy with GpuTrainingCoordinator ===");
    println!("Episodes: {}", args.episodes);
    println!("Max steps: {}", args.max_steps);
    println!("Batch size: {}", args.batch_size);
    println!("Learning rate: {}", args.learning_rate);
    println!("Parallel environments: {}", args.num_envs);
    println!("Exploration: {:?}", exploration);
    println!("[TRAIN-METHOD] coordinator");

    // Validate num_envs
    if args.num_envs == 0 {
        return Err("num_envs must be greater than 0".to_string());
    }

    // Validate buffer capacity
    if args.buffer_capacity < args.batch_size * 4 {
        return Err(format!(
            "buffer_capacity ({}) must be >= batch_size * 4 ({})",
            args.buffer_capacity,
            args.batch_size * 4
        ));
    }

    // Create vectorized environment (like DQN)
    let trace_path = &args.trace_file;
    let config_path = &args.config;

    println!("Creating {} parallel environments...", args.num_envs);
    let mut vec_env = VecEnv::new(
        args.num_envs,
        config_path,
        trace_path,
        to_trace_format(&args.trace_format),
        args.max_steps,
        args.seed,
        args.noise_std,
        args.cache_fraction,
        args.live_metrics,
    )
    .map_err(|e| format!("Failed to create VecEnv: {}", e))?;

    // Get dimensions from environment
    let state_dim = vec_env.observation_dim();
    let action_dim = vec_env.action_space().n;
    let num_tiers = action_dim / 2;

    println!("State dim: {}", state_dim);
    println!("Action dim: {}", action_dim);
    println!("Num tiers: {}", num_tiers);

    // ADJUST BUFFER CAPACITY FOR LARGE STATE DIMENSIONS
    // For large state dimensions, we need a bigger buffer for training,
    // but we cap it to avoid OOM. The minimum ensures enough samples for batching.
    let effective_buffer_capacity = if state_dim > 20 {
        // Use at least 1000 samples for training, but cap at the user's setting
        // to avoid GPU memory issues.
        let minimum = 1000;
        let adjusted = args.buffer_capacity.max(minimum);
        if adjusted > args.buffer_capacity {
            println!(
                "[STAGE:WARMUP] Increasing buffer capacity for state_dim={}: {} → {} (minimum for training)",
                state_dim, args.buffer_capacity, adjusted
            );
        }
        adjusted
    } else {
        args.buffer_capacity
    };

    // HybridRingBuffer stores on CPU; GPU allocs only during sample_batch
    let batch_mem_mb = (args.batch_size * state_dim * 4 * 5) / (1024 * 1024); // per batch
    let buffer_mem_mb = (effective_buffer_capacity * state_dim * 4 * 2) / (1024 * 1024); // CPU storage
    println!(
        "[STAGE:STATS] Estimated memory: CPU ~{} MB (buffer), GPU ~{} MB (per batch) (capacity={}, state_dim={})",
        buffer_mem_mb, batch_mem_mb, effective_buffer_capacity, state_dim
    );

    // Create bandit config
    let bandit_config = eris::config::BanditConfig::builder()
        .input_dim(state_dim)
        .hidden_layers(vec![64, 128])
        .feature_dim(20)
        .build()
        .map_err(|e| format!("Bandit config failed: {}", e))?;

    // Create bandit policy config
    let policy_config =
        BanditPolicyConfig::new(bandit_config, exploration, args.learning_rate, num_tiers)
            .with_buffer_capacity(effective_buffer_capacity)
            .with_batch_size(args.batch_size)
            .with_warmup_batch_size(args.warmup_batch_size);

    // Create bandit policy
    let mut policy = BanditPolicy::<B>::new(policy_config, &device);

    println!("Bandit policy initialized!");
    println!(
        "GPU-native training: batch_size={}, warmup_batch_size={}, device={:?}",
        args.batch_size,
        burnme_rly::traits::GpuTrainable::warmup_batch_size(&policy),
        device
    );

    // Log backend information using utility function
    log_backend_info::<B>("run_bandit_coordinator_training", &device);

    // Create training coordinator with configuration
    let training_config = burnme_rly::coordinator::TrainingConfig::new(
        args.episodes,
        args.max_steps * args.num_envs * args.episodes,
        args.batch_size,
    )
    .with_warmup_batch_size(args.warmup_batch_size)
    .with_train_frequency(4)
    .with_checkpoint_interval(50_000)
    .with_progress_interval(args.progress_interval)
    .with_seed(Some(args.seed));

    let coordinator = GpuTrainingCoordinator::new(training_config);

    println!("\nStarting training with GpuTrainingCoordinator...");
    println!(
        "Warmup: {} samples → {} samples",
        coordinator.config.warmup_batch_size, coordinator.config.batch_size
    );
    // R4 (accepted design, review): the coordinator advances
    // steps_since_last_train by num_envs per lockstep step, so with
    // num_envs >= train_frequency the gate is true on EVERY lockstep
    // step — the effective cadence is one gradient step per lockstep
    // iteration, not every train_frequency env steps. Print the truth.
    println!(
        "Train cadence: one gradient step per lockstep step while the buffer can sample (train_frequency={}, num_envs={}; the {}-step gate is always true at this num_envs)",
        coordinator.config.train_frequency,
        args.num_envs,
        coordinator.config.train_frequency
    );

    // Run training using coordinator (like DQN)
    let start_time = std::time::Instant::now();
    let metrics = coordinator
        .run_training::<BanditPolicy<B>, VecEnv, B, _>(
            &mut policy,
            &mut vec_env,
            &device,
            "checkpoints/bandit",
        )
        .map_err(|e| format!("Training failed: {}", e))?;
    let elapsed = start_time.elapsed();

    // Final checkpoint (unconditional): mid-run step-keyed saves exist, but
    // CleanRL-style final save guarantees a model artifact for every run
    match policy.save_checkpoint("checkpoints/bandit_final") {
        Ok(_) => println!("[CHECKPOINT] Final model saved to checkpoints/bandit_final"),
        Err(e) => eprintln!("[WARN] Final checkpoint save failed: {}", e),
    }

    // Paper-correct cache hit/miss metrics (R1 experiment)
    // HIT = read from T0/T1/T2 (cache); MISS = read from T3/T4 (backend) or not found
    let metrics_cache = vec_env.cache_metrics();
    let cache_info = vec_env.cache_capacity_info();
    println!(
        "[CACHE-CONFIG] dataset_size={:.0} bytes, cache_capacity={:.0} bytes ({:.1}% working set), cache_fraction={:.2}",
        cache_info.dataset_size_bytes,
        cache_info.cache_capacity_bytes,
        cache_info.working_set_fraction * 100.0,
        cache_info.cache_fraction
    );
    println!("[TIER-STATS] total_reads: {}", metrics_cache.total_reads);
    println!(
        "[TIER-STATS] cache_hit_rate (T0-T2): {:.4}",
        metrics_cache.cache_hit_rate
    );
    for (tier_idx, share) in metrics_cache.per_tier_hit_shares.iter().enumerate() {
        println!("[TIER-STATS] Tier {} hit share: {:.4}", tier_idx, share);
    }
    println!(
        "[TIER-STATS] backend_fraction (T3-T4 + not_found): {:.4}",
        metrics_cache.backend_fraction
    );
    println!(
        "[TIER-STATS] not_found_reads: {}",
        metrics_cache.not_found_reads
    );

    // Per-tier usage logging: cumulative writes only (post-reset util/items are misleading)
    let tier_write_counts = vec_env.aggregate_tier_write_counts();
    for tier_idx in 0..tier_write_counts.len() {
        println!(
            "[TIER-USAGE] Tier {}: writes={} (cumulative)",
            tier_idx, tier_write_counts[tier_idx]
        );
    }

    // Print final metrics
    println!("\n{}", "=".repeat(60));
    tracing::info!("[STAGE:DONE] Training Complete!");
    println!("{}", "=".repeat(60));
    println!("Total episodes: {}", metrics.total_episodes);
    println!(
        "Total steps: {} ({:.0} per env)",
        metrics.total_steps,
        metrics.total_steps as f64 / args.num_envs as f64
    );
    println!("Average reward: {:.2}", metrics.avg_reward);
    println!("Final loss: {:.4}", metrics.final_loss);
    println!(
        "Final epsilon: {:.3}",
        burnme_rly::traits::GpuTrainable::epsilon(&policy)
    );
    println!("Elapsed time: {:.2}s", elapsed.as_secs_f64());
    println!(
        "Throughput: {:.0} steps/sec",
        metrics.total_steps as f64 / elapsed.as_secs_f64()
    );
    println!("\nCheckpoints saved to: checkpoints/bandit_episode_*.mpk");

    // Write structured JSON results for experiment analysis
    let results_json = serde_json::json!({
        "policy": "bandit",
        "training_method": "coordinator",
        "label": args.label,
        "trace_file": trace_path.to_str().unwrap_or("unknown"),
        "seed": args.seed,
        "noise_std": args.noise_std,
        "dataset_size_bytes": cache_info.dataset_size_bytes,
        "cache_capacity_bytes": cache_info.cache_capacity_bytes,
        "working_set_fraction": cache_info.working_set_fraction,
        "cache_fraction": cache_info.cache_fraction,
        "tier_capacities": cache_info.tier_capacities,
        "episodes": metrics.total_episodes,
        "total_steps": metrics.total_steps,
        "avg_reward": metrics.avg_reward,
        "final_loss": metrics.final_loss,
        "best_reward": metrics.best_reward,
        "elapsed_secs": metrics.training_time_secs.unwrap_or(elapsed.as_secs_f64()),
        "steps_per_second": metrics.steps_per_second.or(Some(metrics.total_steps as f64 / elapsed.as_secs_f64().max(0.001))),
        "total_reads": metrics_cache.total_reads,
        "cache_hit_rate": metrics_cache.cache_hit_rate,
        "per_tier_hit_shares": metrics_cache.per_tier_hit_shares,
        "backend_fraction": metrics_cache.backend_fraction,
        "not_found_reads": metrics_cache.not_found_reads,
        "tier_hit_counts": metrics_cache.tier_hit_counts,
        "num_cache_tiers": eris::env::NUM_CACHE_TIERS,
        "tier_write_counts": tier_write_counts,
        "config": {
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "warmup_batch_size": args.warmup_batch_size,
            "num_envs": args.num_envs,
            "buffer_capacity": args.buffer_capacity,
            "learning_rate": args.learning_rate,
            "backend": args.backend,
        }
    });

    let results_dir = results_dir_for(args);
    std::fs::create_dir_all(&results_dir)
        .map_err(|e| format!("Failed to create results dir: {}", e))?;
    let trace_name = trace_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("trace");
    let frac_suffix = if args.cache_fraction != 1.0 {
        format!("_frac{:.2}", args.cache_fraction)
    } else {
        String::new()
    };
    let results_path = results_dir.join(format!(
        "bandit_{}_seed{}_noise{:.2}{}.json",
        trace_name, args.seed, args.noise_std, frac_suffix
    ));
    std::fs::write(
        &results_path,
        serde_json::to_string_pretty(&results_json).unwrap(),
    )
    .map_err(|e| format!("Failed to write results: {}", e))?;
    println!("[RESULTS] Saved to: {:?}", results_path);

    Ok(())
}

/// Generic single-env light-loop runner for non-NN policies (Tiered-LRU,
/// RLCM, CACHEUS-inspired). One IOBufferEnv, episodes × max_steps, the
/// D1 side channels threaded through the loop, results JSON with
/// "training_method": "light-loop".
#[allow(clippy::too_many_arguments)]
fn run_light_loop(
    args: &Args,
    banner: &str,
    policy_label: &str,
    checkpoint_stem: &str,
    make_policy: impl FnOnce(usize) -> Box<dyn eris::policies::CachePolicy>,
) -> Result<(), String> {
    use eris::env::Environment;
    use eris::env::IOBufferEnv;
    use eris::policies::{Action, State, Transition};
    use eris::space::Space;
    use std::path::Path;

    println!("=== Training {} Policy ===", banner);
    println!("Episodes: {}", args.episodes);
    println!("Max steps: {}", args.max_steps);
    println!("Cache fraction: {}", args.cache_fraction);
    println!("[TRAIN-METHOD] light-loop");

    // Create environment
    let trace_path = &args.trace_file;
    let config_path = &args.config;
    let mut env = IOBufferEnv::new(
        config_path,
        trace_path,
        to_trace_format(&args.trace_format),
        args.max_steps,
        None,
        None,
        Some(args.noise_std),
        Some(args.cache_fraction),
    )
    .map_err(|e| format!("Failed to create env: {}", e))?;
    env.seed(args.seed);

    // Get dimensions from environment
    let state_dim = env.observation_space().dim();
    let action_dim = env.action_space().n;

    // Number of tiers is action_dim / 2 (read/write per tier)
    let num_tiers = action_dim / 2;

    println!("State dim: {}", state_dim);
    println!("Action dim: {}", action_dim);
    println!("Num tiers: {}", num_tiers);

    // Create policy
    let mut policy = make_policy(action_dim);

    println!("{} policy initialized!", banner);

    // Training loop (deterministic rollouts)
    let mut episode_rewards = Vec::with_capacity(args.episodes);

    for episode in 0..args.episodes {
        let mut state_vec = env.reset();
        let mut episode_reward = 0.0;
        let mut done = false;
        let mut step = 0;

        policy.on_episode_start();

        while !done && step < args.max_steps {
            // D1 side-channel insertions before action selection
            let blob_id = env.current_blob_id().map(|s| s.to_string());
            policy.note_current_blob(blob_id.as_deref());
            env.set_evict_below_score(policy.eviction_threshold());

            // Convert state to State enum
            let state = State::Raw(state_vec.clone());

            // Select action
            let action = policy.select_action(&state);
            let action_idx = match action {
                Action::Discrete(idx) => idx,
                _ => 0,
            };

            // Step environment
            let (next_state_vec, reward, done_flag) = env.step(action_idx);

            // Feed transition to policy (no-op for Tiered-LRU)
            let transition = Transition {
                state: State::Raw(state_vec.clone()),
                action: Action::Discrete(action_idx),
                reward: reward as f32,
                next_state: State::Raw(next_state_vec.clone()),
                done: done_flag,
            };
            let _ = policy.update(&transition);

            state_vec = next_state_vec;
            // Metrics parity with the coordinator paths: clamp to [-1, 1]
            // so a -10000 total-write-failure reward cannot poison the
            // episode's reported sum (review WP-1.4). Note the policy's
            // own update() below still sees the raw reward — that is the
            // light-loop algorithms' documented contract.
            episode_reward += reward.clamp(-1.0, 1.0);
            done = done_flag;
            step += 1;
        }

        episode_rewards.push(episode_reward);

        // Print progress
        if (episode + 1) % 10 == 0 {
            let avg_reward = episode_rewards.iter().sum::<f64>() / episode_rewards.len() as f64;
            let diag = policy.training_diagnostics();
            let suffix = if diag.is_empty() {
                String::new()
            } else {
                format!(", {}", diag)
            };
            println!(
                "Episode {}/{}: reward={:.2}, steps={}, avg={:.2}{}",
                episode + 1,
                args.episodes,
                episode_reward,
                step,
                avg_reward,
                suffix
            );
        }
    }

    // Save final policy metadata (lightweight JSON)
    std::fs::create_dir_all("checkpoints")
        .map_err(|e| format!("Failed to create checkpoints dir: {}", e))?;
    let save_path = format!("checkpoints/{}_policy.json", checkpoint_stem);
    policy
        .save(Path::new(&save_path))
        .map_err(|e| format!("Failed to save: {}", e))?;
    println!("Policy metadata saved to {}", save_path);

    // Print summary
    let avg_reward = episode_rewards.iter().sum::<f64>() / episode_rewards.len().max(1) as f64;
    println!("\nTraining complete!");
    println!("Model: {}", banner);
    println!("Total episodes: {}", args.episodes);
    println!("Average reward: {:.2}", avg_reward);

    // Paper-correct cache metrics + usage for the baseline (single env)
    let metrics_cache = env.cache_metrics();
    println!("[TIER-STATS] total_reads: {}", metrics_cache.total_reads);
    println!(
        "[TIER-STATS] cache_hit_rate (T0-T2): {:.4}",
        metrics_cache.cache_hit_rate
    );
    for (tier_idx, share) in metrics_cache.per_tier_hit_shares.iter().enumerate() {
        println!("[TIER-STATS] Tier {} hit share: {:.4}", tier_idx, share);
    }
    println!(
        "[TIER-STATS] backend_fraction (T3-T4 + not_found): {:.4}",
        metrics_cache.backend_fraction
    );
    println!(
        "[TIER-STATS] not_found_reads: {}",
        metrics_cache.not_found_reads
    );

    let cache_info = env.cache_capacity_info().clone();
    println!(
        "[CACHE-CONFIG] dataset_size={:.0} bytes, cache_capacity={:.0} bytes ({:.1}% working set), cache_fraction={:.2}",
        cache_info.dataset_size_bytes,
        cache_info.cache_capacity_bytes,
        cache_info.working_set_fraction * 100.0,
        cache_info.cache_fraction
    );

    let tier_write_counts = env.tier_write_counts_total();
    for tier_idx in 0..tier_write_counts.len() {
        println!(
            "[TIER-USAGE] Tier {}: writes={} (cumulative)",
            tier_idx, tier_write_counts[tier_idx]
        );
    }

    // Write JSON results (same schema as the other policies)
    let trace_name = trace_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("trace");
    let results_json = serde_json::json!({
        "policy": policy_label,
        "training_method": "light-loop",
        "label": args.label,
        "trace_file": trace_path.to_str().unwrap_or("unknown"),
        "seed": args.seed,
        "noise_std": args.noise_std,
        "dataset_size_bytes": cache_info.dataset_size_bytes,
        "cache_capacity_bytes": cache_info.cache_capacity_bytes,
        "working_set_fraction": cache_info.working_set_fraction,
        "cache_fraction": cache_info.cache_fraction,
        "tier_capacities": cache_info.tier_capacities,
        "episodes": args.episodes,
        "avg_reward": avg_reward,
        "total_reads": metrics_cache.total_reads,
        "cache_hit_rate": metrics_cache.cache_hit_rate,
        "per_tier_hit_shares": metrics_cache.per_tier_hit_shares,
        "backend_fraction": metrics_cache.backend_fraction,
        "not_found_reads": metrics_cache.not_found_reads,
        "tier_hit_counts": metrics_cache.tier_hit_counts,
        "num_cache_tiers": eris::env::NUM_CACHE_TIERS,
        "tier_write_counts": tier_write_counts,
        "config": {
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "learning_rate": args.learning_rate,
            "backend": args.backend,
        }
    });

    let results_dir = results_dir_for(args);
    std::fs::create_dir_all(&results_dir)
        .map_err(|e| format!("Failed to create results dir: {}", e))?;
    let frac_suffix = if args.cache_fraction != 1.0 {
        format!("_frac{:.2}", args.cache_fraction)
    } else {
        String::new()
    };
    let results_path = results_dir.join(format!(
        "{}_{}_seed{}_noise{:.2}{}.json",
        policy_label, trace_name, args.seed, args.noise_std, frac_suffix
    ));
    std::fs::write(
        &results_path,
        serde_json::to_string_pretty(&results_json).unwrap(),
    )
    .map_err(|e| format!("Failed to write results: {}", e))?;
    println!("[RESULTS] Saved to: {:?}", results_path);

    Ok(())
}

/// Train Tiered-LRU deterministic heuristic baseline.
///
/// No backend, no neural network, no exploration. The policy maps each
/// observation to a tiered placement action: reads request tier 0 (the env
/// finds the blob wherever it actually lives), writes map blob hotness to a
/// cache tier. Evictions are handled by the environment's own recency-based
/// eviction scoring, so this path only adds adaptive tier selection.
fn run_lru_training(args: &Args) -> Result<(), String> {
    run_light_loop(
        args,
        "Tiered-LRU",
        "tiered-lru",
        "tiered_lru",
        |action_dim| Box::new(eris::policies::TieredLruPolicy::new(action_dim)),
    )
}

/// Train RLCM (tabular Q-learning tier placement) on the light loop.
///
/// Non-NN baseline: single env, ε-greedy over the 5 write tiers,
/// read-reward attribution to the placing decision (α=0.1, γ=0.7 —
/// the RLCM family's cited hyperparameters; see src/policies/rlcm.rs).
fn run_rlcm_training(args: &Args) -> Result<(), String> {
    run_light_loop(args, "RLCM", "rlcm", "rlcm", |action_dim| {
        Box::new(eris::policies::RlcmPolicy::new(action_dim, args.seed))
    })
}

/// Train CACHEUS-inspired (expert competition, Rodriguez et al. FAST '21
/// adapted) on the light loop. Non-NN baseline: SR-LRU vs CR-LFU experts,
/// hill-climbed stochastic partition (see src/policies/cacheus.rs).
fn run_cacheus_training(args: &Args) -> Result<(), String> {
    run_light_loop(
        args,
        "CACHEUS-inspired",
        "cacheus",
        "cacheus",
        |action_dim| Box::new(eris::policies::CacheusPolicy::new(action_dim, args.seed)),
    )
}

// ============================================================================
// TESTS
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_args_parsing() {
        let args = Args::try_parse_from(["train_model", "--model", "metis", "--episodes", "50"]);
        assert!(args.is_ok());
        let args = args.unwrap();
        assert!(matches!(args.model, ModelType::Metis));
        assert_eq!(args.episodes, 50);
    }

    #[test]
    fn test_args_defaults() {
        let args = Args::try_parse_from(["train_model"]);
        assert!(args.is_ok());
        let args = args.unwrap();
        assert!(matches!(args.model, ModelType::Metis));
        assert_eq!(args.episodes, 100);
        assert_eq!(args.max_steps, 100);
        assert_eq!(args.batch_size, 2048); // Updated default for GPU optimization
        assert_eq!(args.warmup_batch_size, 256);
        assert_eq!(args.warmup_steps, 1000);
        assert!(matches!(
            args.exploration,
            ExplorationStrategy::EpsilonGreedy
        ));
        assert_eq!(args.epsilon_start, 1.0);
        assert_eq!(args.epsilon_end, 0.01);
        assert_eq!(args.epsilon_decay, 0.995);
    }

    #[test]
    fn test_model_types() {
        // Test all model types compile and parse correctly
        assert!(matches!(
            Args::try_parse_from(["train_model", "--model", "metis"])
                .unwrap()
                .model,
            ModelType::Metis
        ));
        assert!(matches!(
            Args::try_parse_from(["train_model", "--model", "cacheus"])
                .unwrap()
                .model,
            ModelType::Cacheus
        ));
        assert!(matches!(
            Args::try_parse_from(["train_model", "--model", "catcher"])
                .unwrap()
                .model,
            ModelType::Catcher
        ));
        assert!(matches!(
            Args::try_parse_from(["train_model", "--model", "dqn"])
                .unwrap()
                .model,
            ModelType::Dqn
        ));
        assert!(matches!(
            Args::try_parse_from(["train_model", "--model", "bandit"])
                .unwrap()
                .model,
            ModelType::Bandit
        ));
        assert!(matches!(
            Args::try_parse_from(["train_model", "--model", "lru"])
                .unwrap()
                .model,
            ModelType::Lru
        ));
        assert!(matches!(
            Args::try_parse_from(["train_model", "--model", "rlcm"])
                .unwrap()
                .model,
            ModelType::Rlcm
        ));
    }

    #[test]
    fn test_exploration_strategies() {
        // Test epsilon-greedy
        let args = Args::try_parse_from([
            "train_model",
            "--exploration",
            "epsilon-greedy",
            "--epsilon-start",
            "0.9",
            "--epsilon-end",
            "0.05",
            "--epsilon-decay",
            "0.99",
        ])
        .unwrap();
        assert!(matches!(
            args.exploration,
            ExplorationStrategy::EpsilonGreedy
        ));
        assert_eq!(args.epsilon_start, 0.9);
        assert_eq!(args.epsilon_end, 0.05);
        assert_eq!(args.epsilon_decay, 0.99);

        // Test Thompson sampling
        let args =
            Args::try_parse_from(["train_model", "--exploration", "thompson-sampling"]).unwrap();
        assert!(matches!(
            args.exploration,
            ExplorationStrategy::ThompsonSampling
        ));

        // Test UCB
        let args = Args::try_parse_from(["train_model", "--exploration", "ucb", "--ucb-c", "1.5"])
            .unwrap();
        assert!(matches!(args.exploration, ExplorationStrategy::Ucb));
        assert_eq!(args.ucb_c, 1.5);
    }

    #[test]
    fn test_create_exploration_config() {
        // Test epsilon-greedy conversion
        let args = Args::try_parse_from([
            "train_model",
            "--exploration",
            "epsilon-greedy",
            "--epsilon-start",
            "0.8",
            "--epsilon-end",
            "0.02",
            "--epsilon-decay",
            "0.99",
        ])
        .unwrap();
        let config = create_exploration_config(&args);
        match config {
            eris::policies::ExplorationConfig::EpsilonGreedy {
                epsilon_start,
                epsilon_end,
                epsilon_decay,
            } => {
                assert!((epsilon_start - 0.8).abs() < 1e-6);
                assert!((epsilon_end - 0.02).abs() < 1e-6);
                assert!((epsilon_decay - 0.99).abs() < 1e-6);
            }
            _ => panic!("Expected EpsilonGreedy config"),
        }

        // Test Thompson sampling conversion
        let args = Args::try_parse_from([
            "train_model",
            "--exploration",
            "thompson-sampling",
            "--thompson-mean",
            "0.5",
            "--thompson-std",
            "0.3",
        ])
        .unwrap();
        let config = create_exploration_config(&args);
        match config {
            eris::policies::ExplorationConfig::ThompsonSampling {
                prior_mean,
                prior_std,
            } => {
                assert!((prior_mean - 0.5).abs() < 1e-6);
                assert!((prior_std - 0.3).abs() < 1e-6);
            }
            _ => panic!("Expected ThompsonSampling config"),
        }

        // Test UCB conversion
        let args = Args::try_parse_from(["train_model", "--exploration", "ucb", "--ucb-c", "2.5"])
            .unwrap();
        let config = create_exploration_config(&args);
        match config {
            eris::policies::ExplorationConfig::UCB { c } => {
                assert!((c - 2.5).abs() < 1e-6);
            }
            _ => panic!("Expected UCB config"),
        }
    }

    #[test]
    fn test_warmup_args() {
        // Test warmup args default values
        let args = Args::try_parse_from(["train_model"]).unwrap();
        assert_eq!(args.warmup_batch_size, 256);
        assert_eq!(args.warmup_steps, 1000);

        // Test warmup args with custom values
        let args = Args::try_parse_from([
            "train_model",
            "--warmup-batch-size",
            "4096",
            "--warmup-steps",
            "500",
        ])
        .unwrap();
        assert_eq!(args.warmup_batch_size, 4096);
        assert_eq!(args.warmup_steps, 500);
    }

    #[test]
    fn test_label_validation() {
        assert!(validate_label("seeds").is_ok());
        assert!(validate_label("noise").is_ok());
        assert!(validate_label("hitrates-2026").is_ok());
        assert!(validate_label("").is_err());
        assert!(validate_label("a/b").is_err());
        assert!(validate_label("..").is_err());

        // Labeled runs go into a per-label directory; unlabeled keep the
        // legacy flat root.
        let args = Args::try_parse_from(&["train_model", "--label", "seeds"]).unwrap();
        assert_eq!(
            results_dir_for(&args),
            std::path::PathBuf::from("results/experiments/seeds")
        );
        let args = Args::try_parse_from(&["train_model"]).unwrap();
        assert_eq!(
            results_dir_for(&args),
            std::path::PathBuf::from("results/experiments")
        );
    }

    #[test]
    fn test_frozen_flags_parse() {
        let args =
            Args::try_parse_from(["train_model", "--frozen", "--load-checkpoint", "foo"]).unwrap();
        assert!(args.frozen);
        assert_eq!(args.load_checkpoint, Some(std::path::PathBuf::from("foo")));
    }

    #[test]
    fn test_frozen_requires_checkpoint() {
        let args = Args::try_parse_from(["train_model", "--frozen"]).unwrap();
        assert_eq!(
            validate_frozen_flags(&args),
            Err(
                "ERROR: --frozen requires --load-checkpoint (a frozen run evaluates a loaded pretrained model)"
                    .to_string()
            )
        );
    }

    #[test]
    fn test_exploration_refused_on_coordinator_paths() {
        // DQN + thompson: refused (coordinator path)
        let args = Args::try_parse_from([
            "train_model",
            "--model",
            "dqn",
            "--exploration",
            "thompson-sampling",
        ])
        .unwrap();
        assert!(validate_exploration_flags(&args).is_err());

        // MetisV2 + ucb: refused
        let args =
            Args::try_parse_from(["train_model", "--model", "metis-v2", "--exploration", "ucb"])
                .unwrap();
        assert!(validate_exploration_flags(&args).is_err());

        // Bandit + ucb: refused
        let args =
            Args::try_parse_from(["train_model", "--model", "bandit", "--exploration", "ucb"])
                .unwrap();
        assert!(validate_exploration_flags(&args).is_err());

        // Catcher + thompson: refused
        let args = Args::try_parse_from([
            "train_model",
            "--model",
            "catcher",
            "--exploration",
            "thompson-sampling",
        ])
        .unwrap();
        assert!(validate_exploration_flags(&args).is_err());

        // Epsilon-greedy on every coordinator policy: accepted
        for model in ["metis-v2", "dqn", "bandit", "catcher"] {
            let args = Args::try_parse_from(["train_model", "--model", model]).unwrap();
            assert_eq!(
                validate_exploration_flags(&args),
                Ok(()),
                "epsilon-greedy must remain accepted for {model}"
            );
        }

        // Non-coordinator policies keep full strategy freedom
        let args =
            Args::try_parse_from(["train_model", "--model", "metis", "--exploration", "ucb"])
                .unwrap();
        assert_eq!(validate_exploration_flags(&args), Ok(()));
    }

    #[test]
    fn test_load_without_frozen_validates() {
        let args = Args::try_parse_from([
            "train_model",
            "--model",
            "metis-v2",
            "--load-checkpoint",
            "foo",
        ])
        .unwrap();
        assert_eq!(validate_frozen_flags(&args), Ok(()));
        assert!(!args.frozen);
        assert_eq!(args.load_checkpoint, Some(std::path::PathBuf::from("foo")));
    }

    #[test]
    fn test_validate_batch_size() {
        // Valid batch sizes (multiples of 32)
        assert!(validate_batch_size("32").is_ok());
        assert!(validate_batch_size("256").is_ok());
        assert!(validate_batch_size("4096").is_ok());
        assert!(validate_batch_size("65536").is_ok());

        // Invalid: not multiple of 32
        assert!(validate_batch_size("33").is_err());
        assert!(validate_batch_size("100").is_err());

        // Invalid: too small
        assert!(validate_batch_size("0").is_err());

        // Invalid: too large
        assert!(validate_batch_size("65568").is_err());
    }
}
