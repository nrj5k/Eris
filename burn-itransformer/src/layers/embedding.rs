//! Variate Embedding Layer
//!
//! Embeds each variate's full time series (all timesteps) as a single token.
//! This is the key "inverted" aspect of iTransformer - variates become tokens,
//! not time points.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;

/// Configuration for VariateEmbedding
#[derive(Config, Debug)]
pub struct VariateEmbeddingConfig {
    /// Input time series length (lookback)
    pub lookback_len: usize,

    /// Output embedding dimension (d_model)
    pub d_model: usize,
}

/// Embeds each variate as a token
#[derive(Module, Debug)]
pub struct VariateEmbedding<B: Backend> {
    /// Linear projection: lookback_len → d_model
    projection: Linear<B>,

    /// Configuration constants
    lookback_len: usize,
    d_model: usize,
}

impl VariateEmbeddingConfig {
    /// Initialize the embedding layer
    pub fn init<B: Backend>(&self, device: &B::Device) -> VariateEmbedding<B> {
        let projection = LinearConfig::new(self.lookback_len, self.d_model)
            .with_bias(true)
            .init(device);

        VariateEmbedding {
            projection,
            lookback_len: self.lookback_len,
            d_model: self.d_model,
        }
    }
}

impl<B: Backend> VariateEmbedding<B> {
    /// Forward pass
    /// Input: [batch, variates, lookback] - note the transpose! Each variate is a token
    /// Output: [batch, variates, d_model] - embedded tokens
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [_batch, _variates, lookback] = x.dims();

        // Verify input shape
        assert_eq!(
            lookback, self.lookback_len,
            "Input lookback {} doesn't match config {}",
            lookback, self.lookback_len
        );

        // Apply linear projection to each variate's time series
        // Linear operates on last dimension: [batch, variates, lookback] → [batch, variates, d_model]
        self.projection.forward(x)
    }

    /// Get output dimension
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    /// Get input dimension  
    pub fn lookback_len(&self) -> usize {
        self.lookback_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray;

    #[test]
    fn test_variate_embedding_shape() {
        let device = <TestBackend as Backend>::Device::default();
        let config = VariateEmbeddingConfig::new(96, 512);
        let embedding: VariateEmbedding<TestBackend> = config.init(&device);

        // Create input [batch=2, variates=137, lookback=96]
        let input = Tensor::<TestBackend, 3>::zeros([2, 137, 96], &device);
        let output = embedding.forward(input);

        // Check output shape
        assert_eq!(output.dims(), [2, 137, 512]);
    }

    #[test]
    fn test_variate_embedding_single_variate() {
        let device = <TestBackend as Backend>::Device::default();
        let config = VariateEmbeddingConfig::new(24, 64);
        let embedding: VariateEmbedding<TestBackend> = config.init(&device);

        let input = Tensor::<TestBackend, 3>::zeros([1, 1, 24], &device);
        let output = embedding.forward(input);

        assert_eq!(output.dims(), [1, 1, 64]);
    }
}
