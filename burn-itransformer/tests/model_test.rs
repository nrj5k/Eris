//! Integration tests for iTransformer model

use burn::backend::{Autodiff, NdArray};
use burn::tensor::{Distribution, Tensor};
use burn_itransformer::ITransformerConfig;

type TestBackend = NdArray;
type TestAutodiff = Autodiff<TestBackend>;

#[test]
fn test_itransformer_forward_pass() {
    let device = <TestBackend as burn::tensor::backend::Backend>::Device::default();
    
    let config = ITransformerConfig::new()
        .with_lookback_len(96)
        .with_pred_len(24)
        .with_num_variates(10)
        .with_d_model(64)
        .with_n_heads(4)
        .with_n_layers(2);
    
    let model = config.init::<TestBackend>(&device);
    
    // Create input [batch=2, lookback=96, variates=10]
    let input = Tensor::<TestBackend, 3>::random(
        [2, 96, 10],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    
    let output = model.forward(input);
    
    // Verify output shape [batch=2, pred_len=24, variates=10]
    assert_eq!(output.dims(), [2, 24, 10]);
}

#[test]
fn test_itransformer_gradient_flow() {
    let device = <TestAutodiff as burn::tensor::backend::Backend>::Device::default();
    
    let config = ITransformerConfig::new()
        .with_lookback_len(48)
        .with_pred_len(12)
        .with_num_variates(5)
        .with_d_model(32)
        .with_n_heads(4)
        .with_n_layers(2);
    
    let model = config.init::<TestAutodiff>(&device);
    
    // Forward pass
    let input = Tensor::<TestAutodiff, 3>::random(
        [1, 48, 5],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    let output = model.forward(input);
    
    // Compute loss (MSE against zeros)
    let target = Tensor::<TestAutodiff, 3>::zeros([1, 12, 5], &device);
    let loss = output.sub(target).powf_scalar(2.0).mean();
    
    // Backward pass - should not panic
    let _grads = loss.backward();
    
    // If we get here, gradients flowed through all layers
}

#[test]
fn test_itransformer_different_configs() {
    let device = <TestBackend as burn::tensor::backend::Backend>::Device::default();
    
    // Test with different prediction lengths
    for pred_len in [12, 24, 48, 96].iter() {
        let config = ITransformerConfig::new()
            .with_lookback_len(96)
            .with_pred_len(*pred_len)
            .with_num_variates(8)
            .with_d_model(32)
            .with_n_heads(4)
            .with_n_layers(1);
        
        let model = config.init::<TestBackend>(&device);
        let input = Tensor::<TestBackend, 3>::zeros([1, 96, 8], &device);
        let output = model.forward(input);
        
        assert_eq!(output.dims(), [1, *pred_len, 8]);
    }
}
