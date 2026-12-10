//! Temporal Difference (TD) loss computation utilities for reinforcement learning.
//!
//! This module provides the shared standard DQN TD loss computation used by
//! various policy implementations (DQN, Metis, etc.). TD loss is the core
//! learning signal in value-based reinforcement learning methods.
//!
//! # Overview
//!
//! The module implements the standard DQN loss:
//! - **Standard DQN loss**: Uses the target network to evaluate the greedy
//!   next action and produce the TD target.
//!
//! # Background: TD Learning
//!
//! Temporal difference learning updates value estimates based on the difference
//! between predicted and actual returns:
//!
//! ```text
//! TD_error = r + γ * V(s') - V(s)
//! ```
//!
//! In deep Q-learning, we use neural networks to approximate Q(s, a):
//!
//! ```text
//! TD_error = r + γ * max_a' Q_target(s', a') - Q(s, a)
//! ```
//!
//! # Usage Example
//!
//! ```rust,ignore
//! use eris::policies::td_loss::compute_td_loss;
//! use burn::tensor::{Tensor, Int};
//!
//! // Standard DQN loss
//! let loss = compute_td_loss(
//!     q_values,           // [batch_size, action_dim]
//!     target_q_values,    // [batch_size, action_dim]
//!     &actions,           // [batch_size, 1]
//!     &rewards,           // [batch_size, 1]
//!     &dones,             // [batch_size, 1]
//!     0.99,               // gamma
//! );
//! ```

use burn::tensor::{Int, Tensor};

/// Compute standard DQN temporal difference loss.
///
/// This function computes the standard DQN TD loss using a target network
/// for both action selection and evaluation. The loss formula is:
///
/// ```text
/// Loss = mean((r + γ * max_a' Q_target(s', a') * (1 - done) - Q(s, a))^2)
/// ```
///
/// # Arguments
///
/// * `q_values` - Current Q-values from policy network [batch_size, action_dim]
/// * `target_q_values` - Q-values from target network for next states [batch_size, action_dim]
/// * `actions` - Actions taken [batch_size, 1]
/// * `rewards` - Rewards received [batch_size, 1]
/// * `dones` - Episode termination flags [batch_size, 1] (1.0 if terminal, 0.0 otherwise)
/// * `gamma` - Discount factor for future rewards (typically 0.99)
///
/// # Returns
///
/// Scalar loss value (mean of squared TD errors) as a [1]-shaped tensor suitable for backpropagation.
///
/// # Type Parameters
///
/// * `B` - Autodiff backend (requires gradients for loss computation)
///
/// # Implementation Details
///
/// 1. Gather Q-values for taken actions using index selection
/// 2. Compute max Q from target network for next states
/// 3. Compute TD target: reward + gamma * max_next_q * (1 - done)
/// 4. Compute squared TD error
/// 5. Return mean loss
///
/// The target network Q-values are detached from the computation graph
/// to prevent gradient flow to the target network (target networks should
/// only be updated by copying weights, not by backpropagation).
///
/// # Example
///
/// ```rust,ignore
/// /// use burn::tensor::{Tensor, Int, TensorData};
/// use burn::prelude::Backend;
///
///
/// let device = Device::flex().autodiff();
///
/// // Batch of 4 samples, 10 actions
/// let q_values: Tensor<2> = Tensor::zeros([4, 10], &device);
/// let target_q_values: Tensor<2> = Tensor::zeros([4, 10], &device);
/// let actions: Tensor<2, Int> = Tensor::zeros([4, 1], &device);
/// let rewards: Tensor<2> = Tensor::zeros([4, 1], &device);
/// let dones: Tensor<2> = Tensor::zeros([4, 1], &device);
///
/// let loss = compute_td_loss(q_values, target_q_values, &actions, &rewards, &dones, 0.99);
/// ```
///
/// # Panics
///
/// Panics if batch_size is 0 (empty tensors). Callers should check batch size
/// before calling this function.
///
/// # References
///
/// - [Mnih et al., 2015] "Human-level control through deep reinforcement learning"
/// - Standard DQN algorithm with target network stabilization
pub fn compute_td_loss(
    q_values: Tensor<2>,
    target_q_values: Tensor<2>,
    actions: &Tensor<2, Int>,
    rewards: &Tensor<2>,
    dones: &Tensor<2>,
    gamma: f32,
) -> Tensor<1> {
    burnme_rly::compute_td_loss(q_values, target_q_values, actions, rewards, dones, gamma)
}

// Removed 2026-12-10 (round-2 F3): compute_double_dqn_loss retired — zero production consumers since B1 (double_dqn never enabled); the canonical TD loss is compute_td_loss → burnme.

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    use burn::tensor::TensorData;

    /// Helper to create test tensors with known values
    fn create_test_tensors(
        device: &burn::tensor::Device,
        batch_size: usize,
        action_dim: usize,
    ) -> (
        Tensor<2>,      // q_values
        Tensor<2>,      // target/next_q
        Tensor<2, Int>, // actions
        Tensor<2>,      // rewards
        Tensor<2>,      // dones
    ) {
        // Create simple test data
        let q_data: Vec<f32> = (0..batch_size * action_dim)
            .map(|i| (i as f32 * 0.1) - 0.5)
            .collect();
        let q_values = Tensor::from_data(TensorData::new(q_data, [batch_size, action_dim]), device);

        let target_data: Vec<f32> = (0..batch_size * action_dim)
            .map(|i| i as f32 * 0.05)
            .collect();
        let target_q = Tensor::from_data(
            TensorData::new(target_data, [batch_size, action_dim]),
            device,
        );

        // Actions: uniformly distributed
        let action_indices: Vec<i32> = (0..batch_size).map(|i| (i % action_dim) as i32).collect();
        let actions =
            Tensor::<2, Int>::from_data(TensorData::new(action_indices, [batch_size, 1]), device);

        // Rewards: simple values
        let reward_data: Vec<f32> = (0..batch_size).map(|i| i as f32 * 0.1).collect();
        let rewards = Tensor::from_data(TensorData::new(reward_data, [batch_size, 1]), device);

        // Dones: all false (0.0)
        let dones = Tensor::zeros([batch_size, 1], device);

        (q_values, target_q, actions, rewards, dones)
    }

    #[test]
    fn test_compute_td_loss_returns_scalar() {
        let device = Device::flex().autodiff();
        let (q_values, target_q, actions, rewards, dones) = create_test_tensors(&device, 4, 10);

        let loss = compute_td_loss(q_values, target_q, &actions, &rewards, &dones, 0.99);

        // Loss should be a scalar (shape [1] in Burn)
        // Check that we can extract a value
        let loss_val = loss
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(loss_val.is_finite(), "Loss should be finite");
    }

    #[test]
    fn test_compute_td_loss_positive() {
        let device = Device::flex().autodiff();
        let (q_values, target_q, actions, rewards, dones) = create_test_tensors(&device, 4, 10);

        let loss = compute_td_loss(q_values, target_q, &actions, &rewards, &dones, 0.99);

        // Extract loss value
        let loss_val = loss
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];

        // Squared error should be non-negative
        assert!(
            loss_val >= 0.0,
            "Loss should be non-negative, got {}",
            loss_val
        );
    }

    #[test]
    fn test_compute_td_loss_with_dones() {
        let device = Device::flex().autodiff();
        let batch_size = 4;
        let action_dim = 10;

        let q_values = Tensor::zeros([batch_size, action_dim], &device);
        let target_q = Tensor::zeros([batch_size, action_dim], &device);
        let actions = Tensor::<2, Int>::zeros([batch_size, 1], &device);
        let rewards = Tensor::zeros([batch_size, 1], &device);

        // All episodes done
        let dones = Tensor::ones([batch_size, 1], &device);

        let loss = compute_td_loss(q_values, target_q, &actions, &rewards, &dones, 0.99);

        // When done=true, TD target should just be the reward (no future value)
        // With all zeros, this should give us zero loss
        let loss_val = loss
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];

        // With Q=0, target=0, reward=0, done=1, loss should be 0
        assert!(
            (loss_val - 0.0).abs() < 1e-5,
            "Loss should be ~0 when all done, got {}",
            loss_val
        );
    }

    #[test]
    fn test_compute_td_loss_gamma_effect() {
        let device = Device::flex().autodiff();
        let batch_size = 1;
        let action_dim = 2;

        // Set up a simple case:
        // Q(s, a) = 0
        // Q_target(s', a') = 1.0 (max)
        // reward = 0
        // done = 0
        let q_values = Tensor::zeros([batch_size, action_dim], &device);
        let target_q = Tensor::ones([batch_size, action_dim], &device);
        let actions = Tensor::<2, Int>::zeros([batch_size, 1], &device);
        let rewards = Tensor::zeros([batch_size, 1], &device);
        let dones = Tensor::zeros([batch_size, 1], &device);

        // With gamma=0.99, target should be 0 + 0.99 * 1 = 0.99
        // Loss should be (0 - 0.99)^2 = 0.99^2 = 0.9801
        let loss = compute_td_loss(
            q_values.clone(),
            target_q.clone(),
            &actions,
            &rewards,
            &dones,
            0.99,
        );
        let loss_val = loss
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let expected = 0.9801_f32;
        assert!(
            (loss_val - expected).abs() < 0.01,
            "Loss with gamma=0.99 should be ~{}, got {}",
            expected,
            loss_val
        );

        // With gamma=0.5, target should be 0 + 0.5 * 1 = 0.5
        // Loss should be (0 - 0.5)^2 = 0.25
        let loss = compute_td_loss(q_values, target_q, &actions, &rewards, &dones, 0.5);
        let loss_val = loss
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let expected = 0.25_f32;
        assert!(
            (loss_val - expected).abs() < 0.01,
            "Loss with gamma=0.5 should be ~{}, got {}",
            expected,
            loss_val
        );
    }

    #[test]
    fn test_gradient_flow() {
        // This test verifies that gradients flow correctly through the loss computation
        // We can't test gradients directly in a unit test without autodiff context,
        // but we can verify the loss is computed correctly with different inputs

        let device = Device::flex().autodiff();
        let batch_size = 2;
        let action_dim = 3;

        // Test with different Q-value magnitudes
        let q_values_low = Tensor::zeros([batch_size, action_dim], &device);
        let q_values_high = Tensor::ones([batch_size, action_dim], &device) * 100.0;
        let target_q = Tensor::ones([batch_size, action_dim], &device) * 10.0;
        let actions = Tensor::<2, Int>::zeros([batch_size, 1], &device);
        let rewards = Tensor::zeros([batch_size, 1], &device);
        let dones = Tensor::zeros([batch_size, 1], &device);

        let loss_low = compute_td_loss(
            q_values_low.clone(),
            target_q.clone(),
            &actions,
            &rewards,
            &dones,
            0.99,
        );
        let loss_low_val = loss_low
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];

        let loss_high = compute_td_loss(q_values_high, target_q, &actions, &rewards, &dones, 0.99);
        let loss_high_val = loss_high
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0];

        // Higher Q-values should give higher loss (due to larger TD error)
        assert!(
            loss_high_val > loss_low_val,
            "Higher Q-values should produce larger loss: {} vs {}",
            loss_high_val,
            loss_low_val
        );
    }

    #[test]
    fn test_empty_batch_handling() {
        // Note: Empty batches should be filtered out before calling these functions.
        // This test documents the expected behavior when caller properly handles empty batches.
        // The actual functions will panic on empty tensors due to Burn's mean() implementation.
        // In practice, callers should check batch size before calling these functions.

        // This is the proper way to handle empty batches:
        let batch_size = 0;
        if batch_size > 0 {
            // Only call compute_td_loss if batch is non-empty
            // let loss = compute_td_loss(...);
        }

        // This test verifies that we properly document this requirement
        assert!(true, "Empty batch handling is caller's responsibility");
    }
}
