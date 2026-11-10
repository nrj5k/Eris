use burn::tensor::Tensor;

use eris::models::{
    decode_action, encode_action, CombinedModelConfig, ContextualBanditConfig, QNetworkConfig,
};
use eris::tier::Tier;
use eris::TierConfig; // Old TierConfig from config_old

fn create_test_tier(id: u32, capacity: f64, name: &str) -> Tier {
    Tier::new(TierConfig {
        name: name.into(),
        tier_id: id,
        capacity,
        access_latency: 0.01,
        description: String::new(),
    })
}

#[test]
fn test_qnetwork_forward() {
    let device = burn::tensor::Device::flex().autodiff();
    let config = QNetworkConfig::new(20, vec![128, 128], 10);
    let qnetwork = config.init(&device);

    // Input: [batch_size=1, input_dim=20]
    let input = Tensor::<2>::zeros([1, 20], &device);

    let output = qnetwork.forward(input);

    // Output: [batch_size=1, action_dim=10]
    assert_eq!(output.dims(), [1, 10]);

    // Check values are finite
    let values: Vec<f32> = output
        .into_data()
        .try_to_vec::<f32>()
        .expect("Failed to convert to vec");
    for v in &values {
        assert!(v.is_finite(), "Value {} should be finite", v);
    }
}

#[test]
fn test_contextual_bandit_forward() {
    let device = burn::tensor::Device::flex().autodiff();
    let config = ContextualBanditConfig::new(10, vec![64, 128], 20);
    let bandit = config.init(&device);

    // Input: [batch_size=1, state_dim=10]
    let input = Tensor::<2>::zeros([1, 10], &device);

    let (features, importance) = bandit.forward(input);

    // Features: [batch_size=1, feature_dim=20]
    assert_eq!(features.dims(), [1, 20]);

    // Importance: [batch_size=1, 1]
    assert_eq!(importance.dims(), [1, 1]);

    // Importance should be in [0, 1] (sigmoid)
    let importance_vec: Vec<f32> = importance
        .into_data()
        .try_to_vec::<f32>()
        .expect("Failed to convert importance to vec");
    let importance_val = importance_vec[0];
    assert!(
        (0.0..=1.0).contains(&importance_val),
        "Importance {} should be in [0, 1]",
        importance_val
    );
}

#[test]
fn test_combined_model_forward() {
    let device = burn::tensor::Device::flex().autodiff();
    let config = CombinedModelConfig::new(10, 20, 128, 10);
    let combined = config.init(&device);

    // Input: [batch_size=1, state_dim=10]
    let input = Tensor::<2>::zeros([1, 10], &device);

    let (features, importance, q_values) = combined.forward(input);

    // Check shapes
    assert_eq!(features.dims(), [1, 20]);
    assert_eq!(importance.dims(), [1, 1]);
    assert_eq!(q_values.dims(), [1, 10]);
}

#[test]
fn test_action_encoding_decoding() {
    // Test all valid actions
    for tier_idx in 0..5 {
        for op_type in 0..2 {
            let action = encode_action(tier_idx, op_type);
            assert!(action < 10, "Action {} should be < 10", action);

            let (decoded_tier, decoded_op) = decode_action(action);
            assert_eq!(
                decoded_tier, tier_idx,
                "Decoded tier {} should match original {}",
                decoded_tier, tier_idx
            );
            assert_eq!(
                decoded_op, op_type,
                "Decoded op {} should match original {}",
                decoded_op, op_type
            );
        }
    }
}

#[test]
fn test_qnetwork_dueling_architecture() {
    let device = burn::tensor::Device::flex().autodiff();
    let config = QNetworkConfig::new(20, vec![128, 128], 10);
    let qnetwork = config.init(&device);

    // Same input should produce different Q-values for different actions
    let input = Tensor::<2>::ones([1, 20], &device);
    let q_values = qnetwork.forward(input);

    // Convert to vector
    let values: Vec<f32> = q_values
        .into_data()
        .try_to_vec::<f32>()
        .expect("Failed to convert to vec");

    // At least some values should be different (dueling architecture should create differences)
    let first = values[0];
    let has_different = values.iter().any(|&v| v != first);
    assert!(
        has_different,
        "All Q-values are identical, dueling architecture may not be working"
    );
}

#[test]
fn test_qnetwork_batch_processing() {
    let device = burn::tensor::Device::flex().autodiff();
    let config = QNetworkConfig::new(20, vec![128, 128], 10);
    let qnetwork = config.init(&device);

    // Test with batch size of 3
    let input = Tensor::<2>::zeros([3, 20], &device);
    let output = qnetwork.forward(input);

    // Output: [batch_size=3, action_dim=10]
    assert_eq!(output.dims(), [3, 10]);
}

#[test]
fn test_bandit_batch_processing() {
    let device = burn::tensor::Device::flex().autodiff();
    let config = ContextualBanditConfig::new(10, vec![64, 128], 20);
    let bandit = config.init(&device);

    // Test with batch size of 4
    let input = Tensor::<2>::zeros([4, 10], &device);
    let (features, importance) = bandit.forward(input);

    assert_eq!(features.dims(), [4, 20]);
    assert_eq!(importance.dims(), [4, 1]);
}

#[test]
fn test_combined_model_batch_processing() {
    let device = burn::tensor::Device::flex().autodiff();
    let config = CombinedModelConfig::new(10, 20, 128, 10);
    let combined = config.init(&device);

    // Test with batch size of 5
    let input = Tensor::<2>::zeros([5, 10], &device);
    let (features, importance, q_values) = combined.forward(input);

    assert_eq!(features.dims(), [5, 20]);
    assert_eq!(importance.dims(), [5, 1]);
    assert_eq!(q_values.dims(), [5, 10]);
}

#[test]
fn test_qnetwork_multi_layer_forward() {
    use eris::config::DQNConfig;

    let device = burn::tensor::Device::flex().autodiff();
    let config = DQNConfig::builder()
        .input_dim(16)
        .hidden_layers(vec![32, 64])
        .action_dim(4)
        .dueling(true)
        .build()
        .expect("valid multi-layer DQN config");

    let qnetwork = config.init(&device);

    // Input: [batch_size=2, input_dim=16]
    let input = Tensor::<2>::zeros([2, 16], &device);
    let output = qnetwork.forward(input);

    // Output: [batch_size=2, action_dim=4]
    assert_eq!(output.dims(), [2, 4]);

    let values: Vec<f32> = output
        .into_data()
        .try_to_vec::<f32>()
        .expect("Failed to convert to vec");
    for v in &values {
        assert!(v.is_finite(), "Value {} should be finite", v);
    }
}

#[test]
fn test_bandit_multi_layer_forward() {
    use eris::config::BanditConfig;
    use eris::model::Activation;

    let device = burn::tensor::Device::flex().autodiff();
    let config = BanditConfig::builder()
        .input_dim(12)
        .hidden_layers(vec![16, 32])
        .feature_dim(8)
        .activation(Activation::Sigmoid)
        .build()
        .expect("valid multi-layer bandit config");

    let bandit = config.init(&device);

    let input = Tensor::<2>::zeros([3, 12], &device);
    let (features, importance) = bandit.forward(input);

    assert_eq!(features.dims(), [3, 8]);
    assert_eq!(importance.dims(), [3, 1]);

    let importance_vec: Vec<f32> = importance
        .into_data()
        .try_to_vec::<f32>()
        .expect("Failed to convert importance to vec");
    for &v in &importance_vec {
        assert!(
            (0.0..=1.0).contains(&v),
            "Importance {} should be in [0, 1]",
            v
        );
    }
}

#[test]
fn test_qnetwork_checkpoint_roundtrip() {
    use eris::config::DQNConfig;
    use eris::models::QNetwork;
    use eris::training::checkpoint::{load_checkpoint, save_checkpoint, CheckpointMetadata};

    let device = burn::tensor::Device::flex().autodiff();
    let config = DQNConfig::builder()
        .input_dim(16)
        .hidden_layers(vec![32, 64])
        .action_dim(4)
        .dueling(true)
        .build()
        .expect("valid multi-layer DQN config");

    let model: QNetwork = config.init(&device);
    let input = Tensor::<2>::ones([1, 16], &device);
    let original_output = model.forward(input.clone());
    let original: Vec<f32> = original_output
        .into_data()
        .try_to_vec::<f32>()
        .expect("Failed to convert output to vec");

    let dir = std::path::PathBuf::from("/tmp/opencode").join(format!(
        "eris_qnetwork_roundtrip_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("valid system time")
            .as_nanos()
    ));
    let metadata = CheckpointMetadata::new("QNetwork".to_string(), 0, serde_json::json!({}));
    let _ = save_checkpoint(&model, &dir, "q_network", 0, &metadata)
        .expect("save_checkpoint should succeed");

    let (loaded, _loaded_metadata) = load_checkpoint(&dir, "q_network", 0, || config.init(&device))
        .expect("load_checkpoint should succeed");

    let loaded_output = loaded.forward(input);
    let loaded: Vec<f32> = loaded_output
        .into_data()
        .try_to_vec::<f32>()
        .expect("Failed to convert loaded output to vec");

    assert_eq!(
        original.len(),
        loaded.len(),
        "Loaded output length should match original"
    );
    for (a, b) in original.iter().zip(&loaded) {
        assert!(
            (a - b).abs() < 1e-6,
            "Checkpoint round-trip mismatch: original {} vs loaded {}",
            a,
            b
        );
    }
}
