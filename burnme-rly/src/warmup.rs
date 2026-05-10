//! Warmup and training frequency helpers
//!
//! This module provides utility functions for managing warmup phases
//! and training frequency in GPU-native reinforcement learning training.

use crate::buffer::{BufferOps, Transition};
use crate::traits::GpuTrainable;
use burn::tensor::backend::AutodiffBackend;
use rand::prelude::*;

// ==================== Stratum Configuration Enums ====================

/// Access pattern types for different warmup strata
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessPattern {
    /// Sequential access through actions
    Sequential,
    /// Pure random access
    Random,
    /// Bursty access with hot spots
    Bursty,
}

/// Configuration for a single stratum
#[derive(Debug, Clone)]
pub struct StratumConfig {
    /// Expected cache hit rate [0.0, 1.0]
    pub expected_hit_rate: f32,
    /// Cache fullness level [0.0, 1.0]
    pub cache_fullness: f32,
    /// Recency bias [0.0, 1.0] - fraction of state that is "recent"
    pub recency_bias: f32,
    /// Access pattern type
    pub pattern_type: AccessPattern,
}

/// Warmup strata with distinct characteristics
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WarmupStratum {
    /// Empty cache: very low hit rate, random access
    EmptyCache,
    /// Full cache: high hit rate, sequential access
    FullCache,
    /// Sequential pattern: predictable access
    SequentialPattern,
    /// Half full cache: moderate hit rate
    HalfFull,
    /// Cold start: low hit rate, empty cache, random access
    ColdStart,
    /// Filling: moderate hit rate, partial cache, mixed access
    Filling,
    /// SteadyState: high hit rate, full cache, sequential access
    SteadyState,
    /// BurstyLoad: variable hit rate, bursty access patterns
    BurstyLoad,
}

impl WarmupStratum {
    /// Get configuration for this stratum
    pub fn config(&self) -> StratumConfig {
        match self {
            WarmupStratum::EmptyCache => StratumConfig {
                expected_hit_rate: 0.05,
                cache_fullness: 0.1,
                recency_bias: 0.1,
                pattern_type: AccessPattern::Random,
            },
            WarmupStratum::FullCache => StratumConfig {
                expected_hit_rate: 0.85,
                cache_fullness: 0.95,
                recency_bias: 0.8,
                pattern_type: AccessPattern::Sequential,
            },
            WarmupStratum::SequentialPattern => StratumConfig {
                expected_hit_rate: 0.7,
                cache_fullness: 0.7,
                recency_bias: 0.6,
                pattern_type: AccessPattern::Sequential,
            },
            WarmupStratum::HalfFull => StratumConfig {
                expected_hit_rate: 0.5,
                cache_fullness: 0.5,
                recency_bias: 0.4,
                pattern_type: AccessPattern::Sequential,
            },
            WarmupStratum::ColdStart => StratumConfig {
                expected_hit_rate: 0.2,
                cache_fullness: 0.1,
                recency_bias: 0.1,
                pattern_type: AccessPattern::Random,
            },
            WarmupStratum::Filling => StratumConfig {
                expected_hit_rate: 0.5,
                cache_fullness: 0.5,
                recency_bias: 0.3,
                pattern_type: AccessPattern::Sequential,
            },
            WarmupStratum::SteadyState => StratumConfig {
                expected_hit_rate: 0.85,
                cache_fullness: 0.9,
                recency_bias: 0.7,
                pattern_type: AccessPattern::Sequential,
            },
            WarmupStratum::BurstyLoad => StratumConfig {
                expected_hit_rate: 0.6,
                cache_fullness: 0.6,
                recency_bias: 0.5,
                pattern_type: AccessPattern::Bursty,
            },
        }
    }

    /// Get the name of this stratum
    pub fn name(&self) -> &'static str {
        match self {
            WarmupStratum::EmptyCache => "empty_cache",
            WarmupStratum::FullCache => "full_cache",
            WarmupStratum::SequentialPattern => "sequential",
            WarmupStratum::HalfFull => "half_full",
            WarmupStratum::ColdStart => "cold_start",
            WarmupStratum::Filling => "filling",
            WarmupStratum::SteadyState => "steady_state",
            WarmupStratum::BurstyLoad => "bursty_load",
        }
    }

    /// Get all strata
    pub fn all() -> &'static [WarmupStratum] {
        &[
            WarmupStratum::EmptyCache,
            WarmupStratum::FullCache,
            WarmupStratum::SequentialPattern,
            WarmupStratum::HalfFull,
            WarmupStratum::ColdStart,
            WarmupStratum::Filling,
            WarmupStratum::SteadyState,
            WarmupStratum::BurstyLoad,
        ]
    }

    /// Count of all strata
    pub fn count() -> usize {
        8
    }
}

// ==================== Transition Generator Functions ====================

/// Generate a single transition for a specific stratum
pub fn generate_stratum_transition(
    stratum: &WarmupStratum,
    config: &WarmupConfig,
    rng: &mut impl Rng,
) -> Transition {
    let stratum_config = stratum.config();
    let state = generate_stratum_state(&stratum_config, config.state_dim, rng);
    let action = generate_stratum_action(&stratum_config, config.action_dim, rng);
    let reward = generate_stratum_reward(&stratum_config, rng);
    let next_state = perturb_state(&state, &stratum_config, rng);
    Transition::new(state, action, reward, next_state, false)
}

fn generate_stratum_state(
    config: &StratumConfig,
    state_dim: usize,
    rng: &mut impl Rng,
) -> Vec<f32> {
    let fullness = config.cache_fullness;
    let recency = config.recency_bias;
    (0..state_dim)
        .map(|i| {
            let base = fullness * 2.0 - 1.0;
            let recency_factor = if i < (state_dim as f32 * recency) as usize {
                0.3
            } else {
                -0.3
            };
            let noise: f32 = rng.random_range(-0.2..0.2);
            (base + recency_factor + noise).clamp(-1.0, 1.0)
        })
        .collect()
}

fn generate_stratum_action(config: &StratumConfig, action_dim: usize, rng: &mut impl Rng) -> usize {
    match config.pattern_type {
        AccessPattern::Sequential => {
            let start = rng.random_range(0..action_dim);
            (start + 1) % action_dim
        }
        AccessPattern::Random => rng.random_range(0..action_dim),
        AccessPattern::Bursty => {
            let hot_actions: Vec<usize> = (0..action_dim / 3).collect();
            if rng.random_bool(0.7) {
                hot_actions[rng.random_range(0..hot_actions.len())]
            } else {
                rng.random_range(0..action_dim)
            }
        }
    }
}

fn generate_stratum_reward(config: &StratumConfig, rng: &mut impl Rng) -> f32 {
    if rng.random_bool(config.expected_hit_rate as f64) {
        1.0
    } else {
        -1.0
    }
}

fn perturb_state(state: &[f32], _config: &StratumConfig, rng: &mut impl Rng) -> Vec<f32> {
    state
        .iter()
        .map(|&v| {
            let perturbation: f32 = rng.random_range(-0.1..0.1);
            (v + perturbation).clamp(-1.0, 1.0)
        })
        .collect()
}

/// Determine if training should occur based on warmup state.
pub fn should_train(
    warmup_complete: bool,
    steps_since_last_train: usize,
    train_frequency: usize,
) -> bool {
    if !warmup_complete {
        true
    } else {
        steps_since_last_train == 0 || steps_since_last_train >= train_frequency
    }
}

pub fn train_step_with_warmup<B: AutodiffBackend, Buf: BufferOps>(
    agent: &mut impl GpuTrainable<B, Buf>,
    steps_since_last_train: usize,
    device: &B::Device,
) -> Option<f32> {
    let warmup_batch_size = agent.warmup_batch_size();
    let full_batch_size = agent.full_batch_size();
    train_step_with_warmup_config(
        agent,
        full_batch_size,
        warmup_batch_size,
        steps_since_last_train,
        device,
    )
}

pub fn train_step_with_warmup_config<B: AutodiffBackend, Buf: BufferOps>(
    agent: &mut impl GpuTrainable<B, Buf>,
    full_batch_size: usize,
    warmup_batch_size: usize,
    steps_since_last_train: usize,
    device: &B::Device,
) -> Option<f32> {
    let batch_size = if agent.is_warmup_complete() {
        full_batch_size
    } else {
        let effective = warmup_batch_size.min(full_batch_size);
        let buffer_len: usize = agent.buffer().len();
        if buffer_len >= full_batch_size {
            agent.set_warmup_complete(true);
        }
        effective
    };

    if !agent.buffer().can_sample(batch_size) {
        return None;
    }

    agent.train_step_gpu_native(steps_since_last_train, device)
}

// ============================================================================
// Warmup Strategy Definitions
// ============================================================================

#[derive(Debug, Clone)]
pub enum WarmupStrategy {
    PureRandom,
    Stratified {
        samples_per_stratum: usize,
    },
    Zipfian {
        num_transitions: usize,
        exponent: f32,
    },
}

impl Default for WarmupStrategy {
    fn default() -> Self {
        WarmupStrategy::PureRandom
    }
}

impl WarmupStrategy {
    pub fn num_transitions(&self) -> usize {
        match self {
            WarmupStrategy::PureRandom => 0,
            WarmupStrategy::Stratified {
                samples_per_stratum,
            } => {
                samples_per_stratum * 8 // 8 strata
            }
            WarmupStrategy::Zipfian {
                num_transitions, ..
            } => *num_transitions,
        }
    }

    pub fn stratified(samples_per_stratum: usize) -> Self {
        WarmupStrategy::Stratified {
            samples_per_stratum,
        }
    }

    pub fn zipfian(num_transitions: usize) -> Self {
        WarmupStrategy::Zipfian {
            num_transitions,
            exponent: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WarmupConfig {
    pub strategy: WarmupStrategy,
    pub action_dim: usize,
    pub state_dim: usize,
    pub seed: Option<u64>,
}

impl WarmupConfig {
    pub fn new(action_dim: usize, state_dim: usize) -> Self {
        Self {
            strategy: WarmupStrategy::PureRandom,
            action_dim,
            state_dim,
            seed: None,
        }
    }

    pub fn with_strategy(mut self, strategy: WarmupStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
}

impl Default for WarmupConfig {
    fn default() -> Self {
        Self::new(10, 20)
    }
}

// ============================================================================
// Batch Transition Generators (Task 02b)
// ============================================================================

use rand::rngs::StdRng;
use rand::SeedableRng;

/// Generate multiple transitions for a specific stratum
pub fn generate_stratum_transitions(
    stratum: &WarmupStratum,
    count: usize,
    config: &WarmupConfig,
) -> Vec<Transition> {
    if let Some(seed) = config.seed {
        let mut rng = StdRng::seed_from_u64(seed + stratum_hash(stratum));
        (0..count)
            .map(|_| generate_stratum_transition(stratum, config, &mut rng))
            .collect()
    } else {
        let mut rng = rand::rng();
        (0..count)
            .map(|_| generate_stratum_transition(stratum, config, &mut rng))
            .collect()
    }
}

/// Generate transitions for all strata evenly
pub fn generate_all_stratified(config: &WarmupConfig) -> Vec<Transition> {
    match &config.strategy {
        WarmupStrategy::Stratified {
            samples_per_stratum,
        } => {
            let mut all_transitions = Vec::new();
            for stratum in WarmupStratum::all() {
                let stratum_transitions =
                    generate_stratum_transitions(stratum, *samples_per_stratum, config);
                all_transitions.extend(stratum_transitions);
            }
            all_transitions
        }
        _ => panic!("generate_all_stratified called with non-stratified strategy"),
    }
}

fn stratum_hash(stratum: &WarmupStratum) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    stratum.hash(&mut hasher);
    hasher.finish()
}

/// Generate Zipfian-distributed transitions
pub fn generate_zipfian_transitions(config: &WarmupConfig) -> Vec<Transition> {
    match &config.strategy {
        WarmupStrategy::Zipfian {
            num_transitions,
            exponent,
        } => {
            use rand_distr::{Distribution, Zipf};

            let zipf = Zipf::new(config.action_dim as f64, *exponent as f64)
                .expect("Invalid Zipf parameters");

            if let Some(seed) = config.seed {
                let mut rng = StdRng::seed_from_u64(seed);
                (0..*num_transitions)
                    .map(|_| {
                        let state: Vec<f32> = (0..config.state_dim)
                            .map(|_| {
                                let u: f64 = rng.random();
                                let value = u.powf(1.0 / (*exponent as f64)).clamp(0.0, 1.0);
                                (value * 2.0 - 1.0) as f32
                            })
                            .collect();

                        let action = (zipf.sample(&mut rng) as usize - 1) % config.action_dim;

                        let is_frequent = action < (config.action_dim / 5);
                        let reward = if is_frequent {
                            if rng.random_bool(0.8) {
                                1.0
                            } else {
                                -1.0
                            }
                        } else {
                            if rng.random_bool(0.2) {
                                1.0
                            } else {
                                -1.0
                            }
                        };

                        let next_state: Vec<f32> = state
                            .iter()
                            .map(|v| {
                                let perturbation: f32 = rng.random_range(-0.1..0.1);
                                (v + perturbation).clamp(-1.0, 1.0)
                            })
                            .collect();

                        Transition::new(state, action, reward, next_state, false)
                    })
                    .collect()
            } else {
                let mut rng = rand::rng();
                (0..*num_transitions)
                    .map(|_| {
                        let state: Vec<f32> = (0..config.state_dim)
                            .map(|_| {
                                let u: f64 = rng.random();
                                let value = u.powf(1.0 / (*exponent as f64)).clamp(0.0, 1.0);
                                (value * 2.0 - 1.0) as f32
                            })
                            .collect();

                        let action = (zipf.sample(&mut rng) as usize - 1) % config.action_dim;

                        let is_frequent = action < (config.action_dim / 5);
                        let reward = if is_frequent {
                            if rng.random_bool(0.8) {
                                1.0
                            } else {
                                -1.0
                            }
                        } else {
                            if rng.random_bool(0.2) {
                                1.0
                            } else {
                                -1.0
                            }
                        };

                        let next_state: Vec<f32> = state
                            .iter()
                            .map(|v| {
                                let perturbation: f32 = rng.random_range(-0.1..0.1);
                                (v + perturbation).clamp(-1.0, 1.0)
                            })
                            .collect();

                        Transition::new(state, action, reward, next_state, false)
                    })
                    .collect()
            }
        }
        _ => panic!("generate_zipfian_transitions called with non-Zipfian strategy"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn test_should_train_during_warmup() {
        assert!(should_train(false, 0, 4));
        assert!(should_train(false, 1, 4));
    }

    #[test]
    fn test_should_train_after_warmup() {
        assert!(should_train(true, 0, 4));
        assert!(!should_train(true, 3, 4));
        assert!(should_train(true, 4, 4));
    }

    #[test]
    fn test_all_strata_count() {
        let all = WarmupStratum::all();
        assert_eq!(all.len(), 8);
        assert_eq!(WarmupStratum::count(), 8);
    }

    #[test]
    fn test_stratum_names() {
        assert_eq!(WarmupStratum::EmptyCache.name(), "empty_cache");
        assert_eq!(WarmupStratum::FullCache.name(), "full_cache");
        assert_eq!(WarmupStratum::SequentialPattern.name(), "sequential");
    }

    #[test]
    fn test_stratum_config_values() {
        let empty = WarmupStratum::EmptyCache.config();
        assert!(empty.cache_fullness < 0.2);
        assert!(empty.expected_hit_rate < 0.1);

        let full = WarmupStratum::FullCache.config();
        assert!(full.cache_fullness > 0.9);
        assert!(full.expected_hit_rate > 0.8);
    }

    #[test]
    fn test_generate_stratum_transition() {
        let config = WarmupConfig::new(10, 20);
        let mut rng = StdRng::seed_from_u64(42);

        let transition = generate_stratum_transition(&WarmupStratum::HalfFull, &config, &mut rng);

        // Verify dimensions
        assert_eq!(transition.state.len(), 20);
        assert_eq!(transition.next_state.len(), 20);
        assert!(transition.action < 10);
        assert!(!transition.done);
    }

    #[test]
    fn test_different_strata_produce_different_states() {
        let config = WarmupConfig::new(10, 20).with_seed(42);
        let mut rng1 = StdRng::seed_from_u64(42);
        let mut rng2 = StdRng::seed_from_u64(42);

        let trans1 = generate_stratum_transition(&WarmupStratum::EmptyCache, &config, &mut rng1);
        let trans2 = generate_stratum_transition(&WarmupStratum::FullCache, &config, &mut rng2);

        // States should be different (different strata)
        let mean1: f32 = trans1.state.iter().sum::<f32>() / trans1.state.len() as f32;
        let mean2: f32 = trans2.state.iter().sum::<f32>() / trans2.state.len() as f32;

        // Empty cache should have lower values than full cache
        assert!(
            mean1 < mean2,
            "Empty cache should have lower values than full cache"
        );
    }

    #[test]
    fn test_generate_all_stratified() {
        let config = WarmupConfig::new(10, 20).with_strategy(WarmupStrategy::stratified(10));

        let transitions = generate_all_stratified(&config);

        // Should have 8 strata * 10 samples = 80 transitions
        assert_eq!(transitions.len(), 80);
    }

    #[test]
    fn test_warmup_strategy_default() {
        let strategy: WarmupStrategy = Default::default();
        match strategy {
            WarmupStrategy::PureRandom => (), // Expected
            _ => panic!("Default should be PureRandom"),
        }
    }

    #[test]
    fn test_warmup_config_builders() {
        let config = WarmupConfig::new(10, 20)
            .with_strategy(WarmupStrategy::stratified(50))
            .with_seed(123);

        assert_eq!(config.action_dim, 10);
        assert_eq!(config.state_dim, 20);
        assert_eq!(config.seed, Some(123));

        match config.strategy {
            WarmupStrategy::Stratified {
                samples_per_stratum,
            } => {
                assert_eq!(samples_per_stratum, 50);
            }
            _ => panic!("Expected Stratified strategy"),
        }
    }

    #[test]
    fn test_warmup_strategy_num_transitions_stratified() {
        let strategy = WarmupStrategy::stratified(10);
        assert_eq!(strategy.num_transitions(), 80); // 10 * 8 strata
    }

    #[test]
    fn test_warmup_config_default() {
        let config = WarmupConfig::default();
        assert!(matches!(config.strategy, WarmupStrategy::PureRandom));
        assert_eq!(config.action_dim, 10);
        assert_eq!(config.state_dim, 20);
    }

    #[test]
    fn test_generate_stratum_transitions() {
        let config = WarmupConfig::new(5, 10).with_seed(42);
        let stratum = WarmupStratum::ColdStart;
        let transitions = generate_stratum_transitions(&stratum, 10, &config);
        assert_eq!(transitions.len(), 10);
    }

    #[test]
    fn test_generate_zipfian_transitions() {
        let config = WarmupConfig::new(10, 20)
            .with_seed(42)
            .with_strategy(WarmupStrategy::zipfian(50));
        let transitions = generate_zipfian_transitions(&config);
        assert_eq!(transitions.len(), 50);
    }
}
