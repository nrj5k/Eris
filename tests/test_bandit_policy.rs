//! Comprehensive tests for Bandit Policy
//!
//! Tests cover creation, action selection, online learning, and trait implementations

use burn::tensor::Tensor;
use eris::config::BanditConfig;
use eris::model::Activation;
use eris::policies::{
    Action, BanditPolicy, BanditPolicyConfig, CachePolicy, ExplorationConfig, OnlinePolicy,
    PolicyType, State, Transition,
};

fn create_test_bandit_config() -> BanditPolicyConfig {
    let bandit_config = BanditConfig::builder()
        .input_dim(15)
        .hidden_layers(vec![64, 128])
        .feature_dim(20)
        .activation(Activation::Sigmoid)
        .build()
        .expect("Valid bandit config");

    BanditPolicyConfig::new(
        bandit_config,
        ExplorationConfig::EpsilonGreedy {
            epsilon_start: 0.5,
            epsilon_end: 0.01,
            epsilon_decay: 0.995,
        },
        0.001,
        5, // num_tiers
    )
}

// ============================================================================
// Creation Tests
// ============================================================================

#[test]
fn test_bandit_creation() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let policy = BanditPolicy::new(config, &device);

    assert_eq!(
        policy.action_dim(),
        10,
        "Action dimension should be num_tiers * 2 = 10"
    );
    assert_eq!(
        policy.learning_rate(),
        0.001,
        "Learning rate should be 0.001"
    );
    assert_eq!(
        policy.policy_type(),
        PolicyType::Bandit,
        "Policy type should be Bandit"
    );
}

#[test]
fn test_bandit_with_different_tiers() {
    let device = burn::tensor::Device::flex().autodiff();

    // Test with 3 tiers
    let bandit_config = BanditConfig::builder()
        .input_dim(10)
        .hidden_layers(vec![64])
        .feature_dim(20)
        .activation(Activation::Sigmoid)
        .build()
        .expect("Valid config");

    let config_3 = BanditPolicyConfig::new(
        bandit_config.clone(),
        ExplorationConfig::EpsilonGreedy {
            epsilon_start: 0.5,
            epsilon_end: 0.01,
            epsilon_decay: 0.995,
        },
        0.001,
        3,
    );
    let policy_3 = BanditPolicy::new(config_3, &device);
    assert_eq!(policy_3.action_dim(), 6, "3 tiers should have 6 actions");

    // Test with 7 tiers
    let config_7 = BanditPolicyConfig::new(
        bandit_config,
        ExplorationConfig::EpsilonGreedy {
            epsilon_start: 0.5,
            epsilon_end: 0.01,
            epsilon_decay: 0.995,
        },
        0.001,
        7,
    );
    let policy_7 = BanditPolicy::new(config_7, &device);
    assert_eq!(policy_7.action_dim(), 14, "7 tiers should have 14 actions");
}

#[test]
fn test_importance_mapping() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let policy = BanditPolicy::new(config, &device);

    // Test importance to tier mapping
    assert_eq!(
        policy.importance_to_tier(0.0),
        0,
        "Importance 0.0 should map to tier 0"
    );
    assert_eq!(
        policy.importance_to_tier(0.1),
        0,
        "Importance 0.1 should map to tier 0"
    );
    assert_eq!(
        policy.importance_to_tier(0.2),
        1,
        "Importance 0.2 should map to tier 1"
    );
    assert_eq!(
        policy.importance_to_tier(0.5),
        2,
        "Importance 0.5 should map to tier 2"
    );
    assert_eq!(
        policy.importance_to_tier(0.8),
        4,
        "Importance 0.8 should map to tier 4"
    );
    assert_eq!(
        policy.importance_to_tier(1.0),
        4,
        "Importance 1.0 should map to tier 4"
    );

    // Test edge cases
    assert_eq!(
        policy.importance_to_tier(-0.5),
        0,
        "Negative importance should clamp to tier 0"
    );
    assert_eq!(
        policy.importance_to_tier(1.5),
        4,
        "Importance > 1 should clamp to last tier"
    );
}

// ============================================================================
// Action Selection Tests
// ============================================================================

#[test]
fn test_bandit_select_action() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let policy = BanditPolicy::new(config, &device);

    let state = State::Features(vec![1.0; 15]);
    let action = policy.select_action(&state);

    match action {
        Action::Discrete(idx) => {
            assert!(idx < 10, "Action {} should be < 10", idx);
        }
        _ => panic!("Expected discrete action from bandit policy"),
    }
}

#[test]
fn test_bandit_online_update_is_no_op() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let mut policy = BanditPolicy::new(config, &device);

    // Create transition
    let state = State::Features(vec![0.5; 15]);
    let importance_before = policy.get_importance(&state);
    let transition = Transition {
        state: state.clone(),
        action: Action::Discrete(0), // Tier 0 read operation
        reward: 1.0,
        next_state: state.clone(),
        done: false,
    };

    // update() is a no-op for BanditPolicy (A6): training happens only via
    // the coordinator batch path (train_step_gpu_impl).
    let loss = policy.update(&transition);
    assert_eq!(loss, 0.0, "Loss should be 0.0 (no-op contract)");
    assert_eq!(
        policy.get_importance(&state),
        importance_before,
        "update() must not modify bandit weights"
    );
}

#[test]
fn test_bandit_update_with_different_rewards_is_no_op() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let mut policy = BanditPolicy::new(config, &device);

    let state = State::Features(vec![0.5; 15]);
    let importance_before = policy.get_importance(&state);

    // update() must stay a no-op regardless of reward sign or magnitude.
    for reward in [1.0f32, -1.0, 0.0, f32::MAX, f32::MIN] {
        let transition = Transition {
            state: state.clone(),
            action: Action::Discrete(0),
            reward,
            next_state: state.clone(),
            done: false,
        };
        let loss = policy.update(&transition);
        assert_eq!(loss, 0.0, "update() must return 0.0 for reward {reward}");
    }

    assert_eq!(
        policy.get_importance(&state),
        importance_before,
        "update() must not modify bandit weights across reward values"
    );
}

#[test]
fn test_bandit_update_regression_canary() {
    // This test MUST break if anyone reintroduces a learning update().
    // We call update() with a large-magnitude reward and verify both the
    // returned loss and the network output remain exactly unchanged.
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let mut policy = BanditPolicy::new(config, &device);

    let state = State::Features(vec![0.7; 15]);
    let importance_before = policy.get_importance(&state);

    let transition = Transition {
        state: state.clone(),
        action: Action::Discrete(6), // tier 3, read operation
        reward: -0.75,
        next_state: state.clone(),
        done: false,
    };

    let loss = policy.update(&transition);
    assert_eq!(loss, 0.0, "bandit update() must return 0.0");
    assert_eq!(
        policy.get_importance(&state),
        importance_before,
        "bandit update() must not change network importance"
    );
}

// ============================================================================
// Trait Implementation Tests
// ============================================================================

#[test]
fn test_cache_policy_impl() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let mut policy = BanditPolicy::new(config, &device);

    // Test select_action
    let state = State::Features(vec![1.0; 15]);
    let action = policy.select_action(&state);
    match action {
        Action::Discrete(idx) => assert!(idx < 10),
        _ => panic!("Expected discrete action"),
    }

    // Test update (no-op contract: returns 0.0, no network change)
    let transition = Transition {
        state: State::Features(vec![1.0; 15]),
        action: Action::Discrete(0),
        reward: 1.0,
        next_state: State::Features(vec![2.0; 15]),
        done: false,
    };
    let loss = policy.update(&transition);
    assert_eq!(loss, 0.0, "CachePolicy::update must be a no-op for bandit");

    // Test policy_type
    assert_eq!(policy.policy_type(), PolicyType::Bandit);

    // Test action_dim
    assert_eq!(
        policy.action_dim(),
        10,
        "action_dim should be num_tiers * 2"
    );
}

#[test]
fn test_online_policy_impl() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let mut policy = BanditPolicy::new(config, &device);

    // Test learning_rate
    assert_eq!(
        policy.learning_rate(),
        0.001,
        "Initial learning rate should be 0.001"
    );

    // Test set_learning_rate
    policy.set_learning_rate(0.01);
    assert_eq!(
        policy.learning_rate(),
        0.01,
        "Learning rate should update to 0.01"
    );

    policy.set_learning_rate(0.0001);
    assert_eq!(
        policy.learning_rate(),
        0.0001,
        "Learning rate should update to 0.0001"
    );
}

#[test]
fn test_policy_type() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let policy = BanditPolicy::new(config, &device);

    assert_eq!(policy.policy_type(), PolicyType::Bandit);
}

// ============================================================================
// Importance Score Tests
// ============================================================================

#[test]
fn test_get_importance() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let policy = BanditPolicy::new(config, &device);

    let state = State::Features(vec![0.5; 15]);
    let importance = policy.get_importance(&state);

    // Importance should be in range [0, 1] due to Sigmoid activation
    assert!(
        (0.0..=1.0).contains(&importance),
        "Importance should be in [0, 1], got {}",
        importance
    );
}

#[test]
fn test_forward_pass() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let policy = BanditPolicy::new(config, &device);

    use burn::tensor::TensorData;

    // Create input tensor
    let state_data: Vec<f32> = vec![0.5; 15];
    let tensor_data = TensorData::new(state_data, [1, 15]);
    let state_tensor = Tensor::<2>::from_data(tensor_data.convert::<f32>(), &device);

    let importance = policy.forward_train(state_tensor);

    // Check output shape
    let dims = importance.dims();
    assert_eq!(dims, [1, 1], "Importance should have shape [1, 1]");

    // Check values are in [0, 1]
    let values: Vec<f32> = importance
        .into_data()
        .try_to_vec::<f32>()
        .unwrap_or_default();
    for v in &values {
        assert!(
            *v >= 0.0 && *v <= 1.0,
            "Importance value {} should be in [0, 1]",
            v
        );
    }
}

// ============================================================================
// Multiple Tier Configurations
// ============================================================================

#[test]
fn test_different_num_tiers() {
    let device = burn::tensor::Device::flex().autodiff();

    for num_tiers in [3, 5, 7].iter() {
        let bandit_config = BanditConfig::builder()
            .input_dim(15)
            .hidden_layers(vec![64])
            .feature_dim(20)
            .activation(Activation::Sigmoid)
            .build()
            .expect("Valid config");

        let config = BanditPolicyConfig::new(
            bandit_config,
            ExplorationConfig::EpsilonGreedy {
                epsilon_start: 0.5,
                epsilon_end: 0.01,
                epsilon_decay: 0.995,
            },
            0.001,
            *num_tiers,
        );

        let policy = BanditPolicy::new(config, &device);

        // Verify action dimension
        assert_eq!(
            policy.action_dim(),
            num_tiers * 2,
            "Action dim should be num_tiers * 2"
        );

        // Verify valid actions
        let state = State::Features(vec![1.0; 15]);
        let action = policy.select_action(&state);

        if let Action::Discrete(idx) = action {
            assert!(
                idx < num_tiers * 2,
                "Action {} should be < {}",
                idx,
                num_tiers * 2
            );
        }
    }
}

// ============================================================================
// Training Progression Tests
// ============================================================================

#[test]
fn test_light_loop_update_progression_is_no_op() {
    let config = create_test_bandit_config();
    let device = burn::tensor::Device::flex().autodiff();
    let mut policy = BanditPolicy::new(config, &device);

    let mut losses = Vec::new();

    // Simulate what the light loop would call: update() must stay a no-op.
    for episode in 0..10 {
        let state = State::Features(vec![episode as f32 / 10.0; 15]);
        let action = policy.select_action(&state);

        let transition = Transition {
            state: state.clone(),
            action,
            reward: 1.0 - (episode as f32 / 20.0), // Decreasing reward
            next_state: state,
            done: false,
        };

        let loss = policy.update(&transition);
        losses.push(loss);
    }

    // Every light-loop update() call must return 0.0.
    for (i, loss) in losses.iter().enumerate() {
        assert_eq!(*loss, 0.0, "Loss {} should be 0.0 (no-op): {}", i, loss);
    }
}
