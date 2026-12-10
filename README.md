# Eris: HeirGym Enhanced Models - Multi-Tier Storage Optimization

Eris is a Rust-based reinforcement learning system for optimizing multi-tier storage hierarchies. It uses Deep Q-Network (DQN) with contextual bandits to make intelligent decisions about where to store and retrieve data across five storage tiers, from Memory to Tape archives.

## Purpose

Storage systems typically span multiple tiers with vastly different performance characteristics:

- **Memory**: Ultra-fast, expensive, limited capacity
- **NVMe SSD**: Fast, moderate cost, good capacity
- **SSD**: Moderate speed and cost
- **HDD**: Slow, high capacity, low cost
- **Tapes**: Very slow, archive-only, unlimited capacity

Eris learns to optimize data placement by:
1. Analyzing access patterns and data characteristics
2. Predicting future access probability for each blob
3. Selecting optimal storage tiers to minimize latency
4. Adapting to changing workloads over time

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      Eris Training System                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │ Trace Reader │───▶│ IOBufferEnv  │───▶│   Replay     │      │
│  │  (CSV Input) │    │   (RL Env)   │    │   Buffer     │      │
│  └──────────────┘    └──────────────┘    └──────┬───────┘      │
│                                                  │              │
│  ┌──────────────────────────────────────────────▼──────────┐   │
│  │               CombinedAgent (DQN + Bandit)              │   │
│  │  ┌─────────────────┐    ┌──────────────────────────┐    │   │
│  │  │ ContextualBandit│───▶│   DQN (Dueling Arch.)    │    │   │
│  │  │ - Feature extr  │    │   - Value stream V(s)    │    │   │
│  │  │ - Importance    │    │   - Advantage stream A(s)│    │   │
│  │  └─────────────────┘    └──────────────────────────┘    │   │
│  └─────────────────────────────────────────────────────────┘   │
│                           │                                       │
│                           ▼                                       │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    Training Loop                          │   │
│  │  - Adam optimizer                                         │   │
│  │  - Target network (hard updates every 1000 steps)        │   │
│  │  - Epsilon-greedy exploration (decay to 0.01)            │   │
│  │  - Gradient clipping (max_norm=1.0)                      │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Key Features

- **Dueling DQN Architecture**: Separates state value from action advantage for better value estimation
- **Contextual Bandit Pre-processing**: Extracts importance scores to inform action selection
- **10-Dimensional Feature Extraction**: Captures blob characteristics and tier states
- **5-Tier Storage Simulation**: Memory → NVMe → SSD → HDD → Tapes
- **Experience Replay**: Buffer capacity of 10,000 transitions
- **Target Network**: Stabilizes training with periodic hard updates
- **Checkpointing**: Save/load model weights and training state
- **Burn 0.22 Integration**: Modern Rust deep learning framework (runtime Device backends; burnpack .bpk checkpoints)

## Current Status

| Status | Details |
|--------|---------|
| **Phase** | ✅ COMPLETED - All 7 phases done |
| **Tests** | ✅ <!-- TODO(gate): replace with live cargo test totals --> |
| **Training** | ✅ End-to-end training working |
| **Bugs** | ✅ All 6 critical + 8 medium issues fixed; 2026-11 code-review remediation landed (see docs/REVIEW_REMEDIATION_PLAN.md) |
| **Mock Env** | ✅ Deterministic testing environment |
| **Checkpoints** | ✅ Save/load system implemented |
| **Framework** | ✅ Burn 0.22.1 fully integrated |

## Quick Start

### Prerequisites

- Rust 1.75+ (stable)
- cargo 1.75+
- ~2GB RAM for training
- Optional: GPU for wgpu backend (faster training)

### Installation

```bash
# Clone the repository
git clone https://github.com/<org>/eris.git
cd eris

# Build the project
cargo build --release

# Run tests to verify installation
cargo test --release
```

### Basic Usage Example

```rust
use eris::{
    IOBufferEnv, TrainingConfig, CombinedAgent, CombinedModelConfig,
    TraceReader, Config,
};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load configuration
    let config = Config::from_file(Path::new("config/tiers.toml"))?;
    
    // Create environment
    let mut env = IOBufferEnv::new(
        Path::new("config/tiers.toml"),
        Path::new("recorder-csv/NWChem-64_combined.csv"),
        1000,
    )?;
    
    // Initialize training configuration
    let training_config = TrainingConfig {
        learning_rate: 0.001,
        gamma: 0.99,
        epsilon_start: 1.0,
        epsilon_end: 0.01,
        epsilon_decay: 0.995,
        batch_size: 32,
        buffer_capacity: 10_000,
        target_update_freq: 1000,
        checkpoint_interval: 10,
        max_gradient_norm: 1.0,
        backend: "ndarray".to_string(),
        tau: 0.005,
    };
    
    // Create agent
    let model_config = CombinedModelConfig::new(15, 128, 10);
    let agent = CombinedAgent::new(training_config, model_config, &Default::default());
    
    // Training loop
    let num_episodes = 100;
    for episode in 0..num_episodes {
        let mut state = env.reset();
        let mut total_reward = 0.0;
        
        for _step in 0..100 {
            let action = agent.select_action(&state);
            let (next_state, reward, done) = env.step(action);
            
            // Store transition
            agent.buffer.push(state.clone(), action, reward, next_state, done);
            
            // Train if buffer has enough samples
            if agent.buffer.len() >= 32 {
                let batch = agent.buffer.sample(32);
                let _loss = agent.train_step(batch);
            }
            
            state = next_state;
            total_reward += reward;
            
            if done { break; }
        }
        
        println!("Episode {}: reward = {:.2}", episode, total_reward);
        
        // Save checkpoint periodically
        if episode % 10 == 0 {
            agent.save_checkpoint(format!("checkpoints/model_ep{}", episode), episode, total_reward as f32)?;
        }
    }
    
    Ok(())
}
```

> **Legacy example.** The snippet above uses the old 3-argument
> `IOBufferEnv::new` and the legacy `CombinedAgent` API. The current
> `IOBufferEnv::new` signature takes trace format, `max_steps`,
> normalization limits, `noise_std`, and `cache_fraction`; production
> training is driven by the `train_model` CLI (see below). A programmatic
> API refresh is tracked in the docs backlog.

### Running the Demo

```bash
# Full training
cargo run --bin train_model -- --episodes 128 --output results/
```

## Project Structure

```
eris/
├── Cargo.toml           # Workspace manifest (members: eris + burnme-rly)
├── src/
│   ├── lib.rs          # Library root with re-exports
│   ├── bin/
│   │   ├── train_model.rs       # Main training CLI (all 8 policies)
│   │   ├── verify_checkpoint.rs # Checkpoint artifact provenance tool
│   │   ├── online_inference.rs  # Online-adapt inference prototype
│   │   ├── train_inference.rs   # (disabled/retired 2026-11-10, decision #5)
│   │   ├── test_env_only.rs     # (disabled/retired 2026-11-10, decision #5)
│   │   └── ring_buffer_perf.rs  # (disabled/retired 2026-11-10, decision #5)
│   ├── config/         # Builder-pattern configs (bandit/dqn/combined/training)
│   ├── config_old.rs   # Legacy tier TOML config (live: env/tier/features)
│   ├── error.rs        # Error types
│   ├── env/            # IOBufferEnv (the RL env) + VecEnv lockstep wrapper
│   ├── features/       # Feature extraction + access tracking
│   ├── models/         # QNetwork / ContextualBandit / CombinedModel (legacy metis)
│   ├── policies/       # DQN, Bandit, Catcher (DDPG), RLCM, Cacheus, Tiered-LRU, exploration
│   ├── space/          # BoxSpace / DiscreteSpace
│   ├── tier/           # Tier storage + selector
│   ├── trace/          # Recorder CSV + dftracer (.pfw.gz) readers
│   ├── training/       # CombinedAgent (legacy), HybridRingBuffer, checkpoint re-exports from burnme-rly
│   ├── burnme-rly note: the production coordinator lives in the burnme-rly
│   │   workspace member (GpuTrainingCoordinator, MetisV2Policy, buffers)
│   └── utils/          # dispatch_training! macro, timing, backend diagnostics
├── tests/              # 13 integration suites (models, policies, env, features, dims, param counts)
├── benches/            # `batch_size_bench`: CPU tensor-staging / buffer-sampling micro-bench
├── config/
│   └── tiers.toml      # Tier configuration (physical 10x ladder)
├── recorder-csv/       # Trace files (untracked; large)
├── scripts/            # run_experiments.sh, run_frozen_evals.sh, parse_logs.py, figure pipeline
├── docs/               # Semantics/protocol/plan docs (this tree)
└── checkpoints/        # Saved models (untracked)
```

**Units retired/disabled by the 2026-11-10 decision-#5 sweep:** `gymnasia`
dependency; eris `src/rl/` husk; eris `src/trainers/` shim (the live
`TrainerConfigBase` is in `burnme-rly/src/trainers/base.rs`, consumed via
`burnme_rly::trainers::base`); `transition_batcher`;
`burn_metrics.rs`; test-only `BufferEnv`; profiling macros except `init_tracy`;
`device::is_backend_available`; burnme-rly stratified-warmup fillers plus their
test; burnme-rly bench-only trainers (`DQNTrainer`, `MetisTrainer`,
`PpoTrainer`, `PpoModel`) and `benches/rl_comparison.rs` (`burnme-rly/src/
trainers/base.rs` remains live). These files still appear in the tree while the
sweep is in flight; the listing above documents the intended live surface.

## Configuration

Create a `config/tiers.toml` file:

For policy-specific configuration examples, see:
- [`config/dqn_example.toml`](config/dqn_example.toml) - DQN configuration template
- [`config/bandit_example.toml`](config/bandit_example.toml) - Bandit configuration template
- [`config/comparison_example.toml`](config/comparison_example.toml) - Policy comparison setup

For training scripts, see:
- [`examples/train_dqn.sh`](examples/train_dqn.sh) - DQN training with multiple exploration strategies
- [`examples/train_bandit.sh`](examples/train_bandit.sh) - Bandit training
- [`examples/compare_policies.sh`](examples/compare_policies.sh) - Policy comparison

Create a `config/tiers.toml` file:

```toml
[[tier]]
name = "Memory"
tier_id = 0
capacity = 800000.0
access_latency = 0.01
description = "Fastest tier - RAM"

[[tier]]
name = "NVMe"
tier_id = 1
capacity = 2000000.0
access_latency = 1.0
description = "NVMe SSD tier"

[[tier]]
name = "SSD"
tier_id = 2
capacity = 4000000.0
access_latency = 10.0
description = "Standard SSD tier"

[[tier]]
name = "HDD"
tier_id = 3
capacity = 20000000.0
access_latency = 10000.0
description = "Hard disk drive tier"

[[tier]]
name = "Tapes"
tier_id = 4
capacity = 999999999999.0
access_latency = 1000000.0
description = "Cold storage - tape archive"
```

## Performance Targets

| Metric | Target | Status |
|--------|--------|--------|
| Training convergence | 500 episodes | ✅ Working |
| Memory usage | < 2GB | ✅ OK |
| Training speed | > 100 steps/sec | ✅ OK |
| Test suite | unit + integration + doctests | ✅ <!-- TODO(gate): replace with live cargo test totals --> |

## Documentation

| Document | Description |
|----------|-------------|
| [README.md](README.md) | This file - project overview |
| [SPEC.md](docs/SPEC.md) | System specification — canonical types, contracts, eras |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | System architecture deep dive |
| [TRAINING_REGIMES.md](docs/TRAINING_REGIMES.md) | Coordinator vs. light-loop training contract |
| [ENV_SEMANTICS.md](docs/ENV_SEMANTICS.md) | Environment, reward, and feature semantics |
| [REVIEW_REMEDIATION_PLAN.md](docs/REVIEW_REMEDIATION_PLAN.md) | v2 review rulings, work packages, and migration record |
| [TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) | Training usage guide |
| [MODEL_ARCHITECTURE.md](docs/MODEL_ARCHITECTURE.md) | Neural network details |
| [POLICY_CATALOGUE.md](docs/POLICY_CATALOGUE.md) | Per-paper-row policy reference |
| [TESTING.md](docs/TESTING.md) | Testing guide |
| [DEVELOPMENT.md](docs/DEVELOPMENT.md) | Developer guide |

Era-stale docs (`GPU_DIAGNOSIS_SUMMARY.md`, `GPU_DIAGNOSTIC_GUIDE.md`,
`AMD_780M_OPTIMIZATION.md`, `IMPLEMENTATION_SUMMARY.md`,
`IMPLEMENTATION_SUMMARY_v1.md`, `FINAL_SUMMARY.md`, `REFACTOR_SUMMARY.md`,
and the lower-case `architecture.md` twin) are moved to
[`docs/archive/`](docs/archive/index.md).

## Available Policies

Eris now supports multiple RL policies for cache tier optimization:

| Policy | Description | Use Case |
|--------|-------------|----------|
| **METIS** | Combined DQN + Bandit | Recommended for production - best overall performance |
| **DQN** | Standalone Deep Q-Network | Simple baseline, pure Q-learning without bandit features |
| **BANDIT** | Standalone Contextual Bandit | Fast decisions, online learning without replay buffer |
| **Catcher** | DDPG actor-critic baseline | Continuous-action actor-critic for comparison |
| **Cacheus** | Adaptive cache policy | Combines multiple heuristic strategies |

### Policy Overview

#### METIS (Combined)
- **Architecture**: Contextual bandit feature extraction → DQN Q-value estimation
- **Strengths**: Best learning efficiency, combines bandit feature extraction with Q-learning
- **Recommended for**: Production deployments requiring optimal tier placement

```rust
use burnme_rly::models::metis_v2_model::MetisV2Model;
use burnme_rly::models::metis_v2_policy::{MetisV2Config, MetisV2Policy};
use burn::tensor::Device;

let state_dim = 15;
let feature_dim = 20;
let action_dim = 10;
let device = Device::flex();
let model = MetisV2Model::new(state_dim, feature_dim, action_dim, &device);
let config = MetisV2Config::default()
    .with_batch_size(2048)
    .with_warmup_batch_size(256)
    .with_buffer_capacity(100_000);
let policy = MetisV2Policy::new(model, config, device)?;
```

#### Standalone DQN
- **Architecture**: Pure Q-network with dueling architecture
- **Strengths**: Simpler than METIS, good for understanding baseline Q-learning
- **Recommended for**: Research, debugging, or when you don't need bandit features

```rust
use eris::policies::{DQNPolicy, DQNExplorerConfig};
use eris::config::DQNConfig;
use eris::policies::exploration::ExplorationConfig;

let dqn_config = DQNConfig::builder()
    .input_dim(15)
    .hidden_layers(vec![128, 128])
    .action_dim(10)
    .build()?;

let exploration = ExplorationConfig::ThompsonSampling {
    prior_mean: 0.0,
    prior_std: 1.0,
};

let config = DQNExplorerConfig::new(dqn_config, exploration);
let policy = DQNPolicy::new(config, device);
```

#### Standalone Bandit
- **Architecture**: Neural contextual bandit with importance scoring
- **Strengths**: Fast online learning, no replay buffer needed
- **Recommended for**: Real-time adaptation, low-latency decisions

```rust
use eris::policies::{BanditPolicy, BanditPolicyConfig};
use eris::config::BanditConfig;
use eris::policies::exploration::ExplorationConfig;

let bandit_config = BanditConfig::builder()
    .input_dim(15)
    .hidden_layers(vec![64, 128])
    .feature_dim(20)
    .build()?;

let exploration = ExplorationConfig::UCB { c: 2.0 };

let config = BanditPolicyConfig::new(
    bandit_config,
    exploration,
    0.01,   // learning_rate
    5,      // num_tiers
);
let policy = BanditPolicy::new(config, &device);
```

### Comparison Table

| Feature | METIS | DQN | Bandit | Catcher | Cacheus |
|---------|-------|-----|--------|---------|---------|
| Neural Network | ✓ | ✓ | ✓ | ✓ | ✗ |
| Replay Buffer | ✓ | ✓ | ✗ | ✗ | ✗ |
| Target Network | ✓ | ✓ | ✗ | ✗ | ✗ |
| Feature Extraction | ✓ (Bandit) | ✗ | ✓ | ✗ | ✗ |
| Online Learning | ✗ | ✗ | ✓ | ✓ | ✓ |
| Exploration Strategies | 3 | 3 | 3 | N/A | N/A |
| Memory Usage | High | High | Low | Low | Low |
| Training Speed | Medium | Medium | Fast | N/A | N/A |

## Exploration Strategies

All neural policies support three pluggable exploration strategies:

### 1. Epsilon-Greedy

Classic exploration with probability ε of random action.

**When to use:**
- Simple baseline
- Known to work well for many problems
- Good for early training stages

**Trade-offs:**
- ✓ Simple and predictable
- ✓ Easy to tune (single parameter)
- ✗ Doesn't adapt to uncertainty
- ✗ Sub-optimal for multi-armed bandits

**Example:**
```rust
use eris::policies::exploration::{ExplorationConfig, EpsilonGreedy};

let config = ExplorationConfig::EpsilonGreedy {
    epsilon_start: 1.0,    // Explore fully at start
    epsilon_end: 0.01,     // End with 99% exploitation
    epsilon_decay: 0.995,  // Decay rate per step
};
```

### 2. Thompson Sampling

Bayesian posterior sampling for exploration.

**When to use:**
- When you want principled uncertainty handling
- Multi-armed bandit problems
- Non-stationary environments

**Trade-offs:**
- ✓ Theoretically optimal for bandits
- ✓ Naturally balances exploration/exploitation
- ✓ Adapts to uncertainty
- ✗ Requires maintaining posteriors
- ✗ More complex to implement

**Example:**
```rust
use eris::policies::exploration::ExplorationConfig;

let config = ExplorationConfig::ThompsonSampling {
    prior_mean: 0.0,
    prior_std: 1.0,    // Higher = more exploration initially
};
```

### 3. Upper Confidence Bound (UCB)

Uses UCB1 formula: Q(a) + c * sqrt(ln(N) / n(a))

**When to use:**
- Theoretically optimal regret bounds
- When you want guaranteed exploration
- Stochastic bandit environments

**Trade-offs:**
- ✓ Provable regret bounds
- ✓ Automatic exploration/exploitation balance
- ✓ No hyperparameters to decay
- ✗ Assumes stationary environment
- ✗ Can be aggressive

**Example:**
```rust
use eris::policies::exploration::ExplorationConfig;

let config = ExplorationConfig::UCB {
    c: 2.0,    // Exploration constant (higher = more exploration)
};
```

### Exploration Strategy Comparison

| Strategy | Convergence | Regret Bound | Adaptability | Complexity |
|----------|------------|-------------|--------------|------------|
| Epsilon-Greedy | Slow | O(1/ε) | Low | Low |
| Thompson Sampling | Fast | O(log T) | High | Medium |
| UCB | Medium | O(sqrt(T log T)) | Medium | Low |

**Recommendations:**
- **Start with**: EpsilonGreedy for simplicity
- **For bandits**: ThompsonSampling or UCB
- **For DQN**: EpsilonGreedy is standard
- **For research**: Try all three and compare

## Usage Examples

### Training DQN with Different Exploration

```bash
# DQN with epsilon-greedy (standard)
cargo run --release --bin train_model -- \
  --model dqn \
  --episodes 100 \
  --exploration epsilon-greedy \
  --epsilon-start 1.0 \
  --epsilon-end 0.01

# DQN with Thompson Sampling
cargo run --release --bin train_model -- \
  --model dqn \
  --episodes 100 \
  --exploration thompson-sampling \
  --thompson-std 1.0

# DQN with UCB
cargo run --release --bin train_model -- \
  --model dqn \
  --episodes 100 \
  --exploration ucb \
  --ucb-c 2.0
```

### Training Bandit Policy

```bash
# Bandit with Thompson Sampling (recommended)
cargo run --release --bin train_model -- \
  --model bandit \
  --episodes 100 \
  --exploration thompson-sampling

# Bandit with UCB
cargo run --release --bin train_model -- \
  --model bandit \
  --episodes 100 \
  --exploration ucb \
  --ucb-c 1.5
```

### Comparing Policies

```bash
# Create comparison script
cat > compare_policies.sh << 'EOF'
#!/bin/bash
# Compare all baseline policies

echo "=== Comparing RL Policies ==="
echo ""

echo "1. Training METIS (Combined)..."
cargo run --release --bin train_model -- \
  --model metis \
  --episodes 100 \
  --exploration epsilon-greedy

echo ""
echo "2. Training DQN (Standalone)..."
cargo run --release --bin train_model -- \
  --model dqn \
  --episodes 100 \
  --exploration epsilon-greedy

echo ""
echo "3. Training Bandit (Standalone)..."
cargo run --release --bin train_model -- \
  --model bandit \
  --episodes 100 \
  --exploration thompson-sampling

echo ""
echo "Done! Compare results in checkpoints/"
EOF

chmod +x compare_policies.sh
./compare_policies.sh
```

### Rust API Examples

#### Custom Exploration Configuration

```rust
use eris::policies::{
    DQNPolicy, DQNExplorerConfig,
    BanditPolicy, BanditPolicyConfig,
};
use eris::policies::exploration::ExplorationConfig;
use eris::config::{DQNConfig, BanditConfig};
use burn::tensor::Device;

// Create DQN with UCB exploration
let dqn_config = DQNConfig::builder()
    .input_dim(15)
    .hidden_layers(vec![128, 128])
    .action_dim(10)
    .build()?;

let exploration = ExplorationConfig::UCB { c: 2.0 };
let config = DQNExplorerConfig::new(dqn_config, exploration)
    .with_learning_rate(0.001)
    .with_gamma(0.99);

let device = Device::flex();
let policy = DQNPolicy::new(config, device);
```

#### Switching Exploration Strategies

```rust
// You can change exploration parameters at runtime
let mut policy = DQNPolicy::new(config, device);

// Get current exploration parameter
let epsilon = policy.get_exploration_param();
println!("Current epsilon: {}", epsilon);

// Adjust exploration
policy.set_exploration_param(0.5);  // Increase exploration

// Later in training
policy.set_exploration_param(0.1);  // Decrease exploration
```

#### Using Different Backends

```rust
use burn::tensor::Device;

// CPU backend (slower, but portable)
let device = Device::flex();
let policy = DQNPolicy::new(config.clone(), device);

// GPU backend (faster, requires GPU)
let device = Device::wgpu(Default::default());
let policy = DQNPolicy::new(config, device);
```

## License

GPL-3.0-or-later - see LICENSE file for details.

## Contributing

See [DEVELOPMENT.md](docs/DEVELOPMENT.md) for contribution guidelines.

## Acknowledgments

- Built with [Burn 0.22.1](https://burn.dev/) - Rust deep learning framework
- Inspired by DeepMind's DQN research
- Storage tier optimization based on real-world I/O patterns
---

## 🔥 Burn Ecosystem Integration — status

The planned migration to Burn's supervised `TrainStep`/`Learner` pipeline
was **resolved by removal** (2026-11 code review, ruling R6): the
`burn_trainer.rs` `TrainStep` implementation was a placeholder whose loss
regressed Q toward the immediate reward (no γ, no bootstrap, no target
network) — a silently-wrong learner. The dead module tree
(`burn_trainer`, `burn_dataloader`, `burn_callbacks`, eris's
`gpu_coordinator`, the `train_agent` family) is deleted; production
training runs on burnme-rly's `GpuTrainingCoordinator`, which implements
the RL loop directly. The 2026-11-10 F7 ruling refreshes the earlier
keep-ruling for `burn_metrics.rs`: the Burn `Learner`/`TrainStep` pipeline
it supported has been removed entirely, so `burn_metrics.rs` is also
retired/disabled by the decision-#5 sweep. Only `checkpoint.rs`
(`save_checkpoint`/`load_checkpoint` re-exported from burnme-rly) remains
live. See `docs/REVIEW_REMEDIATION_PLAN.md` for the full remediation record.

