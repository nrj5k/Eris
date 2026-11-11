//! Environment types for step results

use std::collections::HashMap;

/// Result of a step in the environment.
///
/// Contains the outcome of taking an action in the environment,
/// similar to OpenAI Gym's step result format.
///
/// # Fields
///
/// * `observation` - The new state after taking the action
/// * `action` - The action taken in this step
/// * `reward` - The reward received for the transition
/// * `done` - Whether the episode has ended
/// * `info` - Additional diagnostic information
///
/// # Example
///
/// ```
/// use burnme_rly::env::{StepResult, Info};
///
/// let result = StepResult {
///     observation: vec![1.0, 2.0, 3.0],
///     action: 0,
///     reward: 10.0,
///     done: false,
///     info: Info::new().with_metric("step", 10.0),
/// };
///
/// assert_eq!(result.observation.len(), 3);
/// assert_eq!(result.reward, 10.0);
/// assert!(!result.done);
/// ```
#[derive(Debug, Clone)]
pub struct StepResult {
    /// The observation after taking the action
    pub observation: Vec<f64>,
    /// The action taken in this step
    pub action: usize,
    /// The reward for taking the action
    pub reward: f64,
    /// Whether the episode is done
    pub done: bool,
    /// Additional information (metrics, diagnostics, etc.)
    pub info: Info,
}

impl StepResult {
    /// Create new step result.
    ///
    /// Convenience constructor that populates `info` with [`Info::default()`].
    /// Parameter order is action-first for backward compatibility with
    /// existing burnme callers/tests.
    ///
    /// # Example
    ///
    /// ```
    /// use burnme_rly::env::StepResult;
    ///
    /// let result = StepResult::new(2, vec![1.0, 2.0], 1.5, false);
    /// assert_eq!(result.action, 2);
    /// assert_eq!(result.reward, 1.5);
    /// assert!(!result.done);
    /// ```
    pub fn new(action: usize, observation: Vec<f64>, reward: f64, done: bool) -> Self {
        Self {
            observation,
            action,
            reward,
            done,
            info: Info::default(),
        }
    }
}

/// Additional information returned by environment step.
///
/// Contains key-value pairs of metrics and diagnostic information
/// that don't fit in the standard observation/reward/done interface.
///
/// # Example
///
/// ```
/// use burnme_rly::env::Info;
///
/// // Create empty info
/// let info = Info::new();
///
/// // Add metrics using builder pattern
/// let info = Info::new()
///     .with_metric("latency_ms", 15.5)
///     .with_metric("throughput", 100.0);
///
/// assert_eq!(info.metrics.len(), 2);
/// ```
// Unification D3 (plan P05a, 2026-11-11): eris's richer Info shape adopted;
// burnme's current_step/current_time_ms/tier_utilization removed — verified
// never read anywhere (constructed-default only); coordinator reads only
// done/reward/observation/action.
#[derive(Debug, Clone, Default)]
pub struct Info {
    /// Key-value metrics from the environment
    pub metrics: HashMap<String, f64>,
}

impl Info {
    /// Create an empty Info struct
    ///
    /// # Example
    ///
    /// ```
    /// use burnme_rly::env::Info;
    /// let info = Info::new();
    /// assert!(info.metrics.is_empty());
    /// ```
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a metric to the info
    ///
    /// # Arguments
    ///
    /// * `key` - The metric name
    /// * `value` - The metric value
    ///
    /// # Returns
    ///
    /// Self for method chaining
    ///
    /// # Example
    ///
    /// ```
    /// use burnme_rly::env::Info;
    ///
    /// let info = Info::new()
    ///     .with_metric("latency", 10.5)
    ///     .with_metric("throughput", 100.0);
    ///
    /// assert!(info.metrics.contains_key("latency"));
    /// assert_eq!(info.metrics.get("throughput"), Some(&100.0));
    /// ```
    pub fn with_metric(mut self, key: impl Into<String>, value: f64) -> Self {
        self.metrics.insert(key.into(), value);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_step_result() {
        let result = StepResult::new(2, vec![1.0, 2.0], 1.5, false);
        assert_eq!(result.action, 2);
        assert_eq!(result.observation, vec![1.0, 2.0]);
        assert_eq!(result.reward, 1.5);
        assert!(!result.done);
    }

    #[test]
    fn test_info_metric_builder() {
        let info = Info::new()
            .with_metric("env_id", 0.0)
            .with_metric("latency", 12.5);
        assert_eq!(info.metrics.len(), 2);
        assert_eq!(info.metrics.get("latency"), Some(&12.5));
    }
}
