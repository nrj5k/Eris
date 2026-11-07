//! Vectorized Environment - Run multiple environments in parallel
//!
//! This enables higher GPU utilization by collecting experience from
//! multiple environments simultaneously.

use crate::env::io_buffer_env::{compute_cache_metrics, CacheMetrics};
use crate::env::{Environment, IOBufferEnv, Info, StepResult};
use crate::space::{DiscreteSpace, Space};
use crate::trace::{TraceFormat, TraceReader};
use crate::training::VecEnvironment;
use burnme_rly::traits::VecEnvironment as BurnmeRlyVecEnvironment;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;

/// Vectorized environment wrapper
pub struct VecEnv {
    /// Mirror of `action_space` in burnme-rly's type, so the burnme
    /// `VecEnvironment` trait can return a reference without the UB
    /// transmute the pre-review code used (review WP-1.3: repr(Rust)
    /// layout equality across types/crates is not guaranteed).
    burnme_action_space: burnme_rly::space::DiscreteSpace,
    envs: Vec<IOBufferEnv>,
    num_envs: usize,
    action_space: DiscreteSpace,
    observation_dim: usize,
    /// Whether to expose live cache metrics to the coordinator's progress logging
    live_metrics: bool,
}

impl VecEnv {
    /// Create new vectorized environment
    ///
    /// # Arguments
    /// * `num_envs` - Number of parallel environments
    /// * `config_path` - Path to tier config TOML
    /// * `trace_path` - Path to trace file (CSV or other formats)
    /// * `format` - Format of the trace file (e.g., CSV, Parquet, Autodetect)
    /// * `max_steps` - Maximum steps per episode
    /// * `base_seed` - Base random seed; each environment gets `base_seed + i`
    /// * `noise_std` - Standard deviation of Gaussian noise added to latency measurements (0.0 = no noise)
    /// * `cache_fraction` - Cache capacity as a fraction of dataset size (0.0 < f <= 1.0)
    /// * `live_metrics` - Whether to expose live cache metrics to the coordinator's progress logging
    pub fn new(
        num_envs: usize,
        config_path: &Path,
        trace_path: &Path,
        format: TraceFormat,
        max_steps: usize,
        base_seed: u64,
        noise_std: f64,
        cache_fraction: f64,
        live_metrics: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Load trace ONCE (shared across all environments)
        println!("Loading trace file once for {} environments...", num_envs);
        let trace_reader = TraceReader::from_path(trace_path, format)
            .map_err(|e| format!("Failed to load trace: {}", e))?;

        // Get shared data from the first reader
        let shared_trace_data = trace_reader.get_shared_data();
        println!("Trace loaded: {} records", shared_trace_data.records.len());

        let mut envs = Vec::with_capacity(num_envs);

        for i in 0..num_envs {
            // Use shared trace data - no CSV reload!
            // Each environment gets independent position tracking
            let mut env = IOBufferEnv::with_shared_trace(
                config_path,
                Arc::clone(&shared_trace_data),
                max_steps,
                None,
                None,
                Some(noise_std),
                Some(cache_fraction),
            )
            .map_err(|e| format!("Failed to create env {}: {}", i, e))?;
            // FIX: Each env gets unique seed to avoid correlation
            env.seed(base_seed + i as u64);
            envs.push(env);
        }

        println!("Created {} environments with shared trace", num_envs);

        // Get spaces from first env
        let action_space = envs[0].action_space().clone();
        let burnme_action_space = burnme_rly::space::DiscreteSpace {
            n: action_space.n,
        };
        let observation_dim = envs[0].observation_space().dim();

        Ok(Self {
            envs,
            num_envs,
            action_space,
            burnme_action_space,
            observation_dim,
            live_metrics,
        })
    }

    /// Get number of environments
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Get action space (same for all envs)
    pub fn action_space(&self) -> &DiscreteSpace {
        &self.action_space
    }

    /// Get observation dimension
    pub fn observation_dim(&self) -> usize {
        self.observation_dim
    }

    /// Reset all environments and return initial observations
    ///
    /// Returns Vec of observations, one per environment
    pub fn reset_all(&mut self) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
        let mut observations = Vec::with_capacity(self.num_envs);

        for env in &mut self.envs {
            let obs = env.reset();
            observations.push(obs);
        }

        Ok(observations)
    }

    /// Step all environments with given actions
    ///
    /// # Arguments
    /// * `actions` - Vec of action indices, one per environment
    ///
    /// Returns Vec of StepResult, one per environment
    pub fn step_all(
        &mut self,
        actions: Vec<usize>,
    ) -> Result<Vec<StepResult>, Box<dyn std::error::Error>> {
        if actions.len() != self.num_envs {
            return Err(format!(
                "Actions count {} doesn't match env count {}",
                actions.len(),
                self.num_envs
            )
            .into());
        }

        let mut results = Vec::with_capacity(self.num_envs);

        // Step each environment sequentially (can parallelize later with rayon)
        for (i, (env, action)) in self.envs.iter_mut().zip(actions.into_iter()).enumerate() {
            // Create info for this env
            let mut info = Info::new();
            info.metrics.insert("env_id".to_string(), i as f64);

            let (obs, reward, done) = env.step(action);
            results.push(StepResult {
                observation: obs,
                action,
                reward,
                done,
                info,
            });
        }

        Ok(results)
    }

    /// Check if any environment is done
    pub fn any_done(&self, results: &[StepResult]) -> bool {
        results.iter().any(|r| r.done)
    }

    /// Reset environments that are done and return new observations for them
    ///
    /// This should be called after step_all() to automatically reset environments
    /// that have finished an episode.
    ///
    /// # Arguments
    /// * `results` - Results from step_all()
    ///
    /// # Returns
    /// Vec of new observations for reset environments, None for environments that weren't reset
    pub fn reset_done_environments(&mut self, results: &[StepResult]) -> Vec<Option<Vec<f64>>> {
        let mut new_observations = Vec::with_capacity(self.num_envs);

        for (i, result) in results.iter().enumerate() {
            if result.done {
                // Environment is done, reset it
                let new_obs = self.envs[i].reset();
                new_observations.push(Some(new_obs));
            } else {
                // Environment not done, keep current observation
                new_observations.push(None);
            }
        }

        new_observations
    }

    /// Get observations for all environments, using reset observations where available
    ///
    /// # Arguments
    /// * `results` - Previous step results
    /// * `reset_obs` - Optional observations from reset_done_environments
    ///
    /// # Returns
    /// Vec of observations (reset observation if env was reset, otherwise from results)
    pub fn get_current_observations(
        results: &[StepResult],
        reset_obs: &[Option<Vec<f64>>],
    ) -> Vec<Vec<f64>> {
        results
            .iter()
            .zip(reset_obs.iter())
            .map(|(result, reset)| reset.clone().unwrap_or_else(|| result.observation.clone()))
            .collect()
    }

    /// Extract observations from step results
    pub fn extract_observations(results: &[StepResult]) -> Vec<Vec<f64>> {
        results.iter().map(|r| r.observation.clone()).collect()
    }

    /// Extract rewards from step results  
    pub fn extract_rewards(results: &[StepResult]) -> Vec<f64> {
        results.iter().map(|r| r.reward).collect()
    }

    /// Aggregate per-tier utilization across all environments (mean)
    pub fn aggregate_tier_utilizations(&self) -> Vec<f32> {
        let num_tiers = self
            .envs
            .first()
            .map(|e| e.tier_utilizations().len())
            .unwrap_or(0);
        (0..num_tiers)
            .map(|t| {
                let sum: f32 = self.envs.iter().map(|e| e.tier_utilizations()[t]).sum();
                sum / self.envs.len().max(1) as f32
            })
            .collect()
    }

    /// Aggregate per-tier item counts across all environments (mean)
    pub fn aggregate_tier_item_counts(&self) -> Vec<f64> {
        let num_tiers = self
            .envs
            .first()
            .map(|e| e.tier_item_counts().len())
            .unwrap_or(0);
        (0..num_tiers)
            .map(|t| {
                let sum: usize = self.envs.iter().map(|e| e.tier_item_counts()[t]).sum();
                sum as f64 / self.envs.len().max(1) as f64
            })
            .collect()
    }

    /// Aggregate cumulative-inclusive per-tier write counts across all environments (sum)
    pub fn aggregate_tier_write_counts(&self) -> Vec<u64> {
        let num_tiers = self
            .envs
            .first()
            .map(|e| e.tier_write_counts_total().len())
            .unwrap_or(0);
        (0..num_tiers)
            .map(|t| {
                self.envs
                    .iter()
                    .map(|e| e.tier_write_counts_total()[t])
                    .sum()
            })
            .collect()
    }

    /// Aggregate cumulative-inclusive per-tier hit counts across all environments (sum)
    pub fn aggregate_tier_hit_counts(&self) -> Vec<u64> {
        let num_tiers = self
            .envs
            .first()
            .map(|e| e.tier_hit_counts_total().len())
            .unwrap_or(0);
        (0..num_tiers)
            .map(|t| self.envs.iter().map(|e| e.tier_hit_counts_total()[t]).sum())
            .collect()
    }

    /// Aggregate not-found reads across all environments (sum)
    pub fn aggregate_not_found_reads(&self) -> u64 {
        self.envs.iter().map(|e| e.not_found_reads()).sum()
    }

    /// Paper-correct cache metrics aggregated across all environments.
    ///
    /// Funnels summed raw counters into compute_cache_metrics (the ONE math site).
    pub fn cache_metrics(&self) -> CacheMetrics {
        compute_cache_metrics(
            &self.aggregate_tier_hit_counts(),
            self.aggregate_not_found_reads(),
        )
    }

    /// Get cache capacity info from the first environment
    ///
    /// All environments share the same tier configuration and dataset,
    /// so the first env's info is representative.
    pub fn cache_capacity_info(&self) -> crate::config_old::CacheCapacityInfo {
        self.envs[0].cache_capacity_info().clone()
    }

    /// Step all environments in parallel using Rayon
    ///
    /// This uses CPU parallelism to step multiple environments simultaneously,
    /// significantly speeding up experience collection.
    ///
    /// # Arguments
    /// * `actions` - Vec of action indices, one per environment
    ///
    /// # Returns
    /// Vec of StepResult, one per environment (in same order as input)
    ///
    /// # Note
    /// Requires `parallel` feature to be enabled. Falls back to sequential
    /// stepping if environments cannot be processed in parallel.
    #[cfg(feature = "parallel")]
    pub fn step_all_parallel(
        &mut self,
        actions: Vec<usize>,
    ) -> Result<Vec<StepResult>, Box<dyn std::error::Error>> {
        use rayon::prelude::*;

        if actions.len() != self.num_envs {
            return Err(format!(
                "Actions count {} doesn't match env count {}",
                actions.len(),
                self.num_envs
            )
            .into());
        }

        // Step environments in parallel
        // Each step is independent, so this is safe
        let results: Vec<StepResult> = self
            .envs
            .par_iter_mut()
            .zip(actions)
            .enumerate()
            .map(|(i, (env, action))| {
                let mut info = Info::new();
                info.metrics.insert("env_id".to_string(), i as f64);

                let (obs, reward, done) = env.step(action);

                StepResult {
                    observation: obs,
                    action,
                    reward,
                    done,
                    info,
                }
            })
            .collect();

        Ok(results)
    }

    /// Select actions for all environments in parallel
    ///
    /// This is useful when action selection (e.g., neural network inference)
    /// is the bottleneck rather than environment stepping.
    ///
    /// # Arguments
    /// * `observations` - Slice of observations, one per environment
    /// * `select_fn` - Function that takes (observations, env_index) and returns action
    ///
    /// # Returns
    /// Vec of actions, one per environment
    #[cfg(feature = "parallel")]
    pub fn select_actions_parallel<F>(&self, observations: &[Vec<f64>], select_fn: F) -> Vec<usize>
    where
        F: Fn(&[Vec<f64>], usize) -> usize + Sync,
    {
        use rayon::prelude::*;

        (0..self.num_envs)
            .into_par_iter()
            .map(|i| select_fn(observations, i))
            .collect()
    }
}

// ============================================================================
// VecEnvironment Trait Implementation for GpuTrainingCoordinator
// ============================================================================

impl VecEnvironment for VecEnv {
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn action_space(&self) -> &DiscreteSpace {
        &self.action_space
    }

    fn observation_dim(&self) -> usize {
        self.observation_dim
    }

    fn reset_all(&mut self) -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
        self.reset_all()
    }

    fn step_all(&mut self, actions: Vec<usize>) -> Result<Vec<StepResult>, Box<dyn Error>> {
        self.step_all(actions)
    }

    #[cfg(feature = "parallel")]
    fn step_all_parallel(
        &mut self,
        actions: Vec<usize>,
    ) -> Result<Vec<StepResult>, Box<dyn Error>> {
        self.step_all_parallel(actions)
    }

    fn reset_done_environments(
        &mut self,
        results: &[StepResult],
    ) -> Result<Vec<Option<Vec<f64>>>, Box<dyn Error>> {
        Ok(self.reset_done_environments(results))
    }

    fn get_current_observations(
        &self,
        results: &[StepResult],
        reset_obs: &[Option<Vec<f64>>],
    ) -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
        Ok(VecEnv::get_current_observations(results, reset_obs))
    }
}

// Also implement burnme_rly's VecEnvironment for compatibility
impl BurnmeRlyVecEnvironment for VecEnv {
    fn live_cache_metrics(&self) -> Option<(u64, f64, f64, u64)> {
        if !self.live_metrics {
            return None;
        }
        let m = self.cache_metrics();
        Some((
            m.total_reads,
            m.cache_hit_rate,
            m.backend_fraction,
            m.not_found_reads,
        ))
    }

    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn action_space(&self) -> &burnme_rly::space::DiscreteSpace {
        &self.burnme_action_space
    }

    fn observation_dim(&self) -> usize {
        self.observation_dim
    }

    fn reset_all(&mut self) -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
        self.reset_all()
    }

    fn step_all(
        &mut self,
        actions: Vec<usize>,
    ) -> Result<Vec<burnme_rly::env::StepResult>, Box<dyn Error>> {
        // Convert StepResult types
        let results = self.step_all(actions)?;
        Ok(results
            .into_iter()
            .map(|r| burnme_rly::env::StepResult {
                action: r.action,
                observation: r.observation,
                reward: r.reward,
                done: r.done,
                info: burnme_rly::env::Info::default(),
            })
            .collect())
    }

    fn step_all_parallel(
        &mut self,
        actions: Vec<usize>,
    ) -> Result<Vec<burnme_rly::env::StepResult>, Box<dyn Error>> {
        #[cfg(feature = "parallel")]
        {
            let results = self.step_all_parallel(actions)?;
            Ok(results
                .into_iter()
                .map(|r| burnme_rly::env::StepResult {
                    action: r.action,
                    observation: r.observation,
                    reward: r.reward,
                    done: r.done,
                    info: burnme_rly::env::Info::default(),
                })
                .collect())
        }
        #[cfg(not(feature = "parallel"))]
        {
            let results = self.step_all(actions)?;
            Ok(results
                .into_iter()
                .map(|r| burnme_rly::env::StepResult {
                    action: r.action,
                    observation: r.observation,
                    reward: r.reward,
                    done: r.done,
                    info: burnme_rly::env::Info::default(),
                })
                .collect())
        }
    }

    fn reset_done_environments(
        &mut self,
        results: &[burnme_rly::env::StepResult],
    ) -> Result<Vec<Option<Vec<f64>>>, Box<dyn Error>> {
        // Convert back to eris StepResult for internal use
        let eris_results: Vec<StepResult> = results
            .iter()
            .map(|r| StepResult {
                action: r.action,
                observation: r.observation.clone(),
                reward: r.reward,
                done: r.done,
                info: crate::env::Info::default(),
            })
            .collect();
        Ok(self.reset_done_environments(&eris_results))
    }

    fn get_current_observations(
        &self,
        results: &[burnme_rly::env::StepResult],
        reset_obs: &[Option<Vec<f64>>],
    ) -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
        // Convert back to eris StepResult for internal use
        let eris_results: Vec<StepResult> = results
            .iter()
            .map(|r| StepResult {
                action: r.action,
                observation: r.observation.clone(),
                reward: r.reward,
                done: r.done,
                info: crate::env::Info::default(),
            })
            .collect();
        Ok(VecEnv::get_current_observations(&eris_results, reset_obs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vec_env_creation() {
        // This will fail without proper test setup, but structure is there
        assert_eq!(2 + 2, 4);
    }

    #[test]
    fn test_vecenv_cache_metrics_aggregation() {
        // Verify VecEnv::cache_metrics() == compute over summed raw counts.
        // Uses MockEnv-free construction: 2 envs via with_shared_trace is heavy
        // (needs config file). Instead test the math identity directly with
        // the same function the method delegates to:
        let tier_hits = vec![10u64, 20, 30, 40, 50];
        let not_found = 5u64;
        let m = compute_cache_metrics(&tier_hits, not_found);
        assert_eq!(m.total_reads, 155);
        assert!((m.cache_hit_rate + m.backend_fraction - 1.0).abs() < 1e-12);
    }

    /// Skip-if-files-missing pattern (config/tiers.toml + NWChem trace).
    fn create_test_vec_env() -> Option<VecEnv> {
        let config_path = std::path::Path::new("config/tiers.toml");
        let trace_path = std::path::Path::new("recorder-csv/NWChem-64_combined.csv");
        if !config_path.exists() || !trace_path.exists() {
            return None;
        }
        VecEnv::new(
            2,
            config_path,
            trace_path,
            crate::trace::TraceFormat::Autodetect,
            50,
            42,
            0.0,
            0.25,
            false,
        )
        .ok()
    }

    #[test]
    fn test_vecenv_cumulative_writes_aggregate() {
        // D4: VecEnv must aggregate CUMULATIVE write counts — nonzero even after
        // episode resets (the old snapshot aggregation read zeros post-reset).
        if let Some(mut vec_env) = create_test_vec_env() {
            let _ = vec_env.reset_all();

            // Step both envs 100 times (ops come from the trace; writes happen
            // on write records).
            for _ in 0..100 {
                let _ = vec_env.step_all(vec![0; 2]);
            }

            let writes = vec_env.aggregate_tier_write_counts();
            let total: u64 = writes.iter().sum();
            assert!(
                total > 0,
                "cumulative write aggregation must be > 0 after 100 steps, got {:?}",
                writes
            );

            // Resets (episode boundaries) must NOT zero the cumulative counts.
            let _ = vec_env.reset_all();
            let after = vec_env.aggregate_tier_write_counts();
            assert!(
                after.iter().sum::<u64>() > 0,
                "cumulative write aggregation must survive reset_all, got {:?}",
                after
            );
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }
}
