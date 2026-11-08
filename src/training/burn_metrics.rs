//! Burn-compatible metrics for DQN training.
//!
//! This module provides custom metrics that integrate with Burn's metric system
//! for automatic progress tracking and logging during training.

use burn::tensor::TensorReadError;
use burn::train::metric::{Metric, MetricMetadata, Numeric, NumericEntry, SerializedEntry};
use std::sync::Arc;

/// Input type for RewardMetric.
///
/// Contains the total reward for an episode.
#[derive(Debug, Clone)]
pub struct RewardInput {
    /// Total reward for the episode
    pub reward: f32,
}

/// Metric for tracking episode rewards.
///
/// Tracks the average reward over episodes during training.
///
/// # Example
///
/// ```
/// use eris::training::burn_metrics::{RewardMetric, RewardInput};
/// use burn::data::dataloader::Progress;
/// use burn::train::metric::{Metric, MetricMetadata, Numeric, NumericEntry};
///
/// let mut metric = RewardMetric::new();
/// let input = RewardInput { reward: 50.0 };
/// // Burn 0.21 MetricMetadata has no Default; build a minimal one.
/// // burn 0.22 MetricMetadata: single global progress (unit field added).
/// let metadata = MetricMetadata {
///     progress: Progress { items_processed: 1, items_total: 1, unit: Some("items".to_string()) },
///     iteration: Some(0),
///     lr: None,
/// };
///
/// metric.update(&input, &metadata).unwrap();
/// match metric.value() {
///     Some(NumericEntry::Value(avg)) => assert!(avg > 0.0),
///     _ => panic!("expected a numeric value"),
/// }
/// ```
#[derive(Debug, Clone)]
pub struct RewardMetric {
    /// Running sum of rewards
    sum: f32,
    /// Number of episodes tracked
    count: usize,
}

impl Default for RewardMetric {
    fn default() -> Self {
        Self::new()
    }
}

impl RewardMetric {
    /// Create a new reward metric.
    pub fn new() -> Self {
        Self { sum: 0.0, count: 0 }
    }
}

impl Metric for RewardMetric {
    type Input = RewardInput;

    fn name(&self) -> Arc<String> {
        Arc::new("Reward".to_string())
    }

    fn update(
        &mut self,
        input: &Self::Input,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        self.sum += input.reward;
        self.count += 1;

        let avg = if self.count > 0 {
            self.sum / self.count as f32
        } else {
            0.0
        };

        let formatted = format!("{:.2}", avg);
        Ok(SerializedEntry::new(formatted.clone(), formatted))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        // Epoch value: the current running average (these metrics are
        // defined continuously; there is no separate epoch aggregate).
        let avg = if self.count > 0 {
            self.sum / self.count as f32
        } else {
            0.0
        };
        let formatted = format!("{:.2}", avg);
        Ok(SerializedEntry::new(formatted.clone(), formatted))
    }

    fn clear(&mut self) {
        self.sum = 0.0;
        self.count = 0;
    }
}

impl Numeric for RewardMetric {
    fn value(&self) -> Option<NumericEntry> {
        let avg = if self.count > 0 {
            self.sum / self.count as f32
        } else {
            0.0
        };
        Some(NumericEntry::Value(avg as f64))
    }

    fn running_value(&self) -> Option<NumericEntry> {
        self.value()
    }

    fn final_value(&self) -> NumericEntry {
        self.value()
            .expect("value is always defined for this metric")
    }
}

/// Input type for EpsilonMetric.
///
/// Contains the current exploration rate.
#[derive(Debug, Clone)]
pub struct EpsilonInput {
    /// Current epsilon value (0.0 to 1.0)
    pub epsilon: f32,
}

/// Metric for tracking exploration rate (epsilon).
///
/// Tracks the exploration rate decay during epsilon-greedy training.
///
/// # Example
///
/// ```
/// use eris::training::burn_metrics::{EpsilonMetric, EpsilonInput};
/// use burn::data::dataloader::Progress;
/// use burn::train::metric::{Metric, MetricMetadata, Numeric, NumericEntry};
///
/// let mut metric = EpsilonMetric::new();
/// let input = EpsilonInput { epsilon: 0.95 };
/// // burn 0.22 MetricMetadata: single global progress (unit field added).
/// let metadata = MetricMetadata {
///     progress: Progress { items_processed: 1, items_total: 1, unit: Some("items".to_string()) },
///     iteration: Some(0),
///     lr: None,
/// };
///
/// metric.update(&input, &metadata);
/// match metric.value() {
///     Some(NumericEntry::Value(eps)) => assert!(eps > 0.9),
///     _ => panic!("expected a numeric value"),
/// }
/// ```
#[derive(Debug, Clone)]
pub struct EpsilonMetric {
    /// Current epsilon value
    current: f32,
}

impl Default for EpsilonMetric {
    fn default() -> Self {
        Self::new()
    }
}

impl EpsilonMetric {
    /// Create a new epsilon metric.
    pub fn new() -> Self {
        Self { current: 1.0 }
    }
}

impl Metric for EpsilonMetric {
    type Input = EpsilonInput;

    fn name(&self) -> Arc<String> {
        Arc::new("Epsilon".to_string())
    }

    fn update(
        &mut self,
        input: &Self::Input,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        self.current = input.epsilon;
        let formatted = format!("{:.3}", self.current);
        Ok(SerializedEntry::new(formatted.clone(), formatted))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        let formatted = format!("{:.3}", self.current);
        Ok(SerializedEntry::new(formatted.clone(), formatted))
    }

    fn clear(&mut self) {
        self.current = 1.0;
    }
}

impl Numeric for EpsilonMetric {
    fn value(&self) -> Option<NumericEntry> {
        Some(NumericEntry::Value(self.current as f64))
    }

    fn running_value(&self) -> Option<NumericEntry> {
        self.value()
    }

    fn final_value(&self) -> NumericEntry {
        self.value()
            .expect("value is always defined for this metric")
    }
}

/// Input type for TierUtilizationMetric.
///
/// Contains utilization ratios for each tier (0.0 to 1.0).
#[derive(Debug, Clone)]
pub struct TierUtilizationInput {
    /// Utilization ratio for each tier
    pub tier_utilizations: Vec<f32>,
}

/// Metric for tracking tier utilization.
///
/// Tracks the average utilization across all cache tiers.
///
/// # Example
///
/// ```
/// use eris::training::burn_metrics::{TierUtilizationMetric, TierUtilizationInput};
/// use burn::data::dataloader::Progress;
/// use burn::train::metric::{Metric, MetricMetadata, Numeric, NumericEntry};
///
/// let mut metric = TierUtilizationMetric::new();
/// let input = TierUtilizationInput {
///     tier_utilizations: vec![0.7, 0.9, 0.5],
/// };
/// // burn 0.22 MetricMetadata: single global progress (unit field added).
/// let metadata = MetricMetadata {
///     progress: Progress { items_processed: 1, items_total: 1, unit: Some("items".to_string()) },
///     iteration: Some(0),
///     lr: None,
/// };
///
/// metric.update(&input, &metadata).unwrap();
/// match metric.value() {
///     Some(NumericEntry::Value(avg)) => assert!(avg > 0.0),
///     _ => panic!("expected a numeric value"),
/// }
/// ```
#[derive(Debug, Clone)]
pub struct TierUtilizationMetric {
    /// Running sum of average tier utilization
    sum: f32,
    /// Number of updates
    count: usize,
}

impl Default for TierUtilizationMetric {
    fn default() -> Self {
        Self::new()
    }
}

impl TierUtilizationMetric {
    /// Create a new tier utilization metric.
    pub fn new() -> Self {
        Self { sum: 0.0, count: 0 }
    }
}

impl Metric for TierUtilizationMetric {
    type Input = TierUtilizationInput;

    fn name(&self) -> Arc<String> {
        Arc::new("TierUtilization".to_string())
    }

    fn update(
        &mut self,
        input: &Self::Input,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        if !input.tier_utilizations.is_empty() {
            let avg: f32 =
                input.tier_utilizations.iter().sum::<f32>() / input.tier_utilizations.len() as f32;
            self.sum += avg;
            self.count += 1;

            let running_avg = self.sum / self.count as f32;
            let formatted = format!("{:.2}%", running_avg * 100.0);
            Ok(SerializedEntry::new(formatted.clone(), formatted))
        } else {
            let formatted = "0.00%".to_string();
            Ok(SerializedEntry::new(formatted.clone(), formatted))
        }
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        let avg = if self.count > 0 {
            self.sum / self.count as f32
        } else {
            0.0
        };
        let formatted = format!("{:.2}%", avg * 100.0);
        Ok(SerializedEntry::new(formatted.clone(), formatted))
    }

    fn clear(&mut self) {
        self.sum = 0.0;
        self.count = 0;
    }
}

impl Numeric for TierUtilizationMetric {
    fn value(&self) -> Option<NumericEntry> {
        let avg = if self.count > 0 {
            self.sum / self.count as f32
        } else {
            0.0
        };
        Some(NumericEntry::Value(avg as f64))
    }

    fn running_value(&self) -> Option<NumericEntry> {
        self.value()
    }

    fn final_value(&self) -> NumericEntry {
        self.value()
            .expect("value is always defined for this metric")
    }
}

/// Input type for MeanQMetric.
///
/// Contains mean Q-value from training step.
#[derive(Debug, Clone)]
pub struct MeanQInput {
    /// Mean Q-value
    pub mean_q: f32,
}

impl MeanQInput {
    /// Create a new MeanQInput.
    pub fn new(mean_q: f32) -> Self {
        Self { mean_q }
    }
}

/// Metric for tracking mean Q-values during training.
///
/// Q-values represent the expected future rewards for actions.
/// Tracking their mean helps monitor training progress.
///
/// # Example
///
/// ```
/// use eris::training::burn_metrics::{MeanQMetric, MeanQInput};
/// use burn::data::dataloader::Progress;
/// use burn::train::metric::{Metric, MetricMetadata, Numeric, NumericEntry};
///
/// let mut metric = MeanQMetric::new();
/// let input = MeanQInput::new(15.5);
/// // burn 0.22 MetricMetadata: single global progress (unit field added).
/// let metadata = MetricMetadata {
///     progress: Progress { items_processed: 1, items_total: 1, unit: Some("items".to_string()) },
///     iteration: Some(0),
///     lr: None,
/// };
///
/// metric.update(&input, &metadata);
/// match metric.value() {
///     Some(NumericEntry::Value(mean_q)) => assert!(mean_q > 0.0),
///     _ => panic!("expected a numeric value"),
/// }
/// ```
#[derive(Debug, Clone)]
pub struct MeanQMetric {
    /// Running sum of mean Q-values
    sum: f32,
    /// Number of updates
    count: usize,
}

impl Default for MeanQMetric {
    fn default() -> Self {
        Self::new()
    }
}

impl MeanQMetric {
    /// Create a new mean Q-value metric.
    pub fn new() -> Self {
        Self { sum: 0.0, count: 0 }
    }
}

impl Metric for MeanQMetric {
    type Input = MeanQInput;

    fn name(&self) -> Arc<String> {
        Arc::new("MeanQ".to_string())
    }

    fn update(
        &mut self,
        input: &Self::Input,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        self.sum += input.mean_q;
        self.count += 1;

        let avg = if self.count > 0 {
            self.sum / self.count as f32
        } else {
            0.0
        };

        let formatted = format!("{:.2}", avg);
        Ok(SerializedEntry::new(formatted.clone(), formatted))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        // Epoch value: the current running average (these metrics are
        // defined continuously; there is no separate epoch aggregate).
        let avg = if self.count > 0 {
            self.sum / self.count as f32
        } else {
            0.0
        };
        let formatted = format!("{:.2}", avg);
        Ok(SerializedEntry::new(formatted.clone(), formatted))
    }

    fn clear(&mut self) {
        self.sum = 0.0;
        self.count = 0;
    }
}

impl Numeric for MeanQMetric {
    fn value(&self) -> Option<NumericEntry> {
        let avg = if self.count > 0 {
            self.sum / self.count as f32
        } else {
            0.0
        };
        Some(NumericEntry::Value(avg as f64))
    }

    fn running_value(&self) -> Option<NumericEntry> {
        self.value()
    }

    fn final_value(&self) -> NumericEntry {
        self.value()
            .expect("value is always defined for this metric")
    }
}

/// Input type for TierMetric.
///
/// Contains tier names and their utilization ratios.
#[derive(Debug, Clone)]
pub struct TierInput {
    /// Tier names (e.g., ["Memory", "NVMe", "SSD"])
    pub tier_names: Vec<String>,
    /// Utilization ratio for each tier (0.0 to 1.0)
    pub tier_utilizations: Vec<f32>,
}

/// Metric for tracking tier utilization with visual bars.
///
/// Shows progress bars for each tier's utilization:
/// ```text
/// Tiers:
/// Memory [████████░░] 80%
/// NVMe   [██████████] 100%
/// SSD    [░░░░░░░░░░] 0%
/// ```
///
/// This metric provides visual feedback on storage tier efficiency.
#[derive(Debug, Clone)]
pub struct TierMetric {
    /// Tier names
    tier_names: Vec<String>,
    /// Average utilization per tier
    tier_averages: Vec<f32>,
    /// Number of updates
    count: usize,
}

impl Default for TierMetric {
    fn default() -> Self {
        Self::new()
    }
}

impl TierMetric {
    /// Create a new tier metric.
    pub fn new() -> Self {
        Self {
            tier_names: Vec::new(),
            tier_averages: Vec::new(),
            count: 0,
        }
    }

    /// Create progress bar visualization
    fn create_bar(utilization: f32, width: usize) -> String {
        let filled = ((utilization * width as f32).ceil() as usize).min(width);
        let empty = width - filled;
        format!("[{}{}]", "█".repeat(filled), "░".repeat(empty))
    }
}

impl Metric for TierMetric {
    type Input = TierInput;

    fn name(&self) -> Arc<String> {
        Arc::new("TierUtilization".to_string())
    }

    fn update(
        &mut self,
        input: &Self::Input,
        _metadata: &MetricMetadata,
    ) -> Result<SerializedEntry, TensorReadError> {
        // Initialize tier names on first update
        if self.tier_names.is_empty() && !input.tier_names.is_empty() {
            self.tier_names = input.tier_names.clone();
            self.tier_averages = vec![0.0; input.tier_names.len()];
        }

        // Update running averages
        if !input.tier_utilizations.is_empty() {
            if self.tier_averages.len() != input.tier_utilizations.len() {
                self.tier_averages = vec![0.0; input.tier_utilizations.len()];
            }

            for (i, &util) in input.tier_utilizations.iter().enumerate() {
                self.tier_averages[i] =
                    (self.tier_averages[i] * self.count as f32 + util) / (self.count + 1) as f32;
            }
            self.count += 1;
        }

        // Create formatted output with bars
        let mut formatted = String::from("Tiers:\n");
        for (i, (name, &_avg)) in self
            .tier_names
            .iter()
            .zip(self.tier_averages.iter())
            .enumerate()
        {
            let utilization = if i < self.tier_averages.len() {
                self.tier_averages[i]
            } else {
                0.0
            };
            let bar = Self::create_bar(utilization, 10);
            formatted.push_str(&format!("{} {} {:.0}%\n", name, bar, utilization * 100.0));
        }

        Ok(SerializedEntry::new(formatted.clone(), formatted))
    }

    fn compute(&mut self) -> Result<SerializedEntry, TensorReadError> {
        let avg: f32 = if self.tier_averages.is_empty() {
            0.0
        } else {
            self.tier_averages.iter().sum::<f32>() / self.tier_averages.len() as f32
        };
        let formatted = format!("{:.0}%", avg * 100.0);
        Ok(SerializedEntry::new(formatted.clone(), formatted))
    }

    fn clear(&mut self) {
        self.tier_averages = vec![0.0; self.tier_names.len()];
        self.count = 0;
    }
}

impl Numeric for TierMetric {
    fn value(&self) -> Option<NumericEntry> {
        if self.tier_averages.is_empty() {
            return Some(NumericEntry::Value(0.0));
        }
        let avg: f32 = self.tier_averages.iter().sum::<f32>() / self.tier_averages.len() as f32;
        Some(NumericEntry::Value(avg as f64))
    }

    fn running_value(&self) -> Option<NumericEntry> {
        self.value()
    }

    fn final_value(&self) -> NumericEntry {
        self.value()
            .expect("value is always defined for this metric")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::data::dataloader::Progress;

    /// Helper to create a minimal metadata for tests
    fn dummy_metadata() -> MetricMetadata {
        // Burn 0.22: single global progress with a unit label.
        MetricMetadata {
            progress: Progress {
                items_processed: 1,
                items_total: 1,
                unit: Some("items".to_string()),
            },
            iteration: Some(0),
            lr: None,
        }
    }

    #[test]
    fn test_reward_metric() {
        let mut metric = RewardMetric::new();

        // Track some rewards
        let metadata = dummy_metadata();
        metric
            .update(&RewardInput { reward: 10.0 }, &metadata)
            .unwrap();
        metric
            .update(&RewardInput { reward: 20.0 }, &metadata)
            .unwrap();
        metric
            .update(&RewardInput { reward: 30.0 }, &metadata)
            .unwrap();

        // Average should be 20.0
        match metric.value() {
            Some(NumericEntry::Value(avg)) => assert!((avg - 20.0).abs() < 0.01),
            _ => panic!("Expected Value variant"),
        }
    }

    #[test]
    fn test_reward_metric_clear() {
        let mut metric = RewardMetric::new();

        let metadata = dummy_metadata();
        metric
            .update(&RewardInput { reward: 100.0 }, &metadata)
            .unwrap();

        metric.clear();

        // After clear, average should be 0.0
        match metric.value() {
            Some(NumericEntry::Value(avg)) => assert!((avg - 0.0).abs() < 0.01),
            _ => panic!("Expected Value variant"),
        }
    }

    #[test]
    fn test_epsilon_metric() {
        let mut metric = EpsilonMetric::new();

        let metadata = dummy_metadata();
        metric
            .update(&EpsilonInput { epsilon: 0.95 }, &metadata)
            .unwrap();

        match metric.value() {
            Some(NumericEntry::Value(eps)) => assert!((eps - 0.95).abs() < 0.01),
            _ => panic!("Expected Value variant"),
        }

        metric
            .update(&EpsilonInput { epsilon: 0.90 }, &metadata)
            .unwrap();

        match metric.value() {
            Some(NumericEntry::Value(eps)) => assert!((eps - 0.90).abs() < 0.01),
            _ => panic!("Expected Value variant"),
        }
    }

    #[test]
    fn test_tier_utilization_metric() {
        let mut metric = TierUtilizationMetric::new();

        let metadata = dummy_metadata();
        metric
            .update(
                &TierUtilizationInput {
                    tier_utilizations: vec![0.5, 1.0, 0.5],
                },
                &metadata,
            )
            .unwrap();

        // Average should be (0.5 + 1.0 + 0.5) / 3 = 0.667
        match metric.value() {
            Some(NumericEntry::Value(avg)) => assert!((avg - 0.667).abs() < 0.01),
            _ => panic!("Expected Value variant"),
        }
    }

    #[test]
    fn test_mean_q_metric() {
        let mut metric = MeanQMetric::new();

        let metadata = dummy_metadata();
        metric.update(&MeanQInput::new(15.0), &metadata).unwrap();
        metric.update(&MeanQInput::new(25.0), &metadata).unwrap();

        // Average should be 20.0
        match metric.value() {
            Some(NumericEntry::Value(avg)) => assert!((avg - 20.0).abs() < 0.01),
            _ => panic!("Expected Value variant"),
        }
    }

    #[test]
    fn test_metric_names() {
        let reward = RewardMetric::new();
        let epsilon = EpsilonMetric::new();
        let tier_util = TierUtilizationMetric::new();

        assert_eq!(*reward.name(), "Reward");
        assert_eq!(*epsilon.name(), "Epsilon");
        assert_eq!(*tier_util.name(), "TierUtilization");
    }
}
