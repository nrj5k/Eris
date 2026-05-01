//! Simple forecasting example using iTransformer
//!
//! This example demonstrates basic usage of the iTransformer model
//! for multivariate time series forecasting.

use burn::backend::NdArray;
use burn::tensor::{Distribution, Tensor};
use burn_itransformer::ITransformerConfig;

fn main() {
    println!("iTransformer Simple Forecast Example");
    println!("=====================================\n");

    // Use CPU backend
    type Backend = NdArray;
    let device = <Backend as burn::tensor::backend::Backend>::Device::default();

    // Configure model
    println!("Creating iTransformer configuration...");
    let config = ITransformerConfig::new()
        .with_lookback_len(96) // Input: 96 timesteps
        .with_pred_len(24) // Output: predict next 24 timesteps
        .with_num_variates(8) // 8 features/channels
        .with_d_model(64) // Hidden dimension
        .with_d_ff(256) // Feed-forward dimension
        .with_n_heads(4) // 4 attention heads
        .with_n_layers(2) // 2 transformer layers
        .with_dropout(0.1)
        .with_use_revin(true); // Use Reversible Instance Normalization

    println!("  Lookback: {}", config.lookback_len);
    println!("  Prediction: {}", config.pred_len);
    println!("  Variates: {}", config.num_variates);
    println!("  Hidden dim: {}", config.d_model);
    println!("  Attention heads: {}", config.n_heads);
    println!("  Transformer layers: {}", config.n_layers);
    println!();

    // Initialize model
    println!("Initializing model...");
    let model = config.init::<Backend>(&device);
    println!("  Model initialized on {:?}\n", device);

    // Create synthetic time series data
    println!("Generating synthetic time series...");
    let batch_size = 2;
    let input = Tensor::<Backend, 3>::random(
        [batch_size, config.lookback_len, config.num_variates],
        Distribution::Normal(0.0, 1.0),
        &device,
    );
    println!("  Input shape: {:?}", input.dims());
    println!();

    // Run forward pass
    println!("Running forward pass...");
    let output = model.forward(input);
    println!("  Output shape: {:?}", output.dims());
    println!();

    // Verify shapes
    assert_eq!(output.dims()[0], batch_size);
    assert_eq!(output.dims()[1], config.pred_len);
    assert_eq!(output.dims()[2], config.num_variates);

    println!("Success! iTransformer forward pass complete.");
    println!("  Batch size: {}", output.dims()[0]);
    println!("  Prediction length: {}", output.dims()[1]);
    println!("  Number of variates: {}", output.dims()[2]);
}
