//! iTransformer model implementation
//!
//! The iTransformer (Inverted Transformer) for multivariate time series forecasting.
//!
//! Key innovation: Treats each variate (feature) as a token across all timesteps,
//! then applies self-attention across variates (not time). This is the "inverted"
//! aspect - attention happens over variates, not time steps.

use burn::module::Module;
use burn::nn::transformer::{TransformerEncoder, TransformerEncoderInput};
use burn::nn::{Dropout, LayerNorm, Linear};
use burn::prelude::*;

use crate::layers::{RevIN, VariateEmbedding};

/// iTransformer model
///
/// Architecture:
/// 1. RevIN normalization (optional)
/// 2. Variate embedding: each variate's time series → token
/// 3. Transformer encoder: self-attention over variates
/// 4. Layer normalization
/// 5. Prediction head: project to prediction horizon
/// 6. RevIN denormalization (optional)
#[derive(Module, Debug)]
pub struct ITransformer<B: Backend> {
    /// Reversible Instance Normalization
    #[module]
    pub revin: RevIN<B>,

    /// Variate embedding layer
    #[module]
    pub embedding: VariateEmbedding<B>,

    /// Transformer encoder
    #[module]
    pub encoder: TransformerEncoder<B>,

    /// Layer normalization
    #[module]
    pub norm: LayerNorm<B>,

    /// Dropout
    pub dropout: Dropout,

    /// Prediction head: d_model → pred_len
    #[module]
    pub head: Linear<B>,

    /// Whether to use RevIN
    pub use_revin: bool,

    /// Configuration constants
    pub d_model: usize,
    pub pred_len: usize,
}

impl<B: Backend> ITransformer<B> {
    /// Forward pass through iTransformer
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch, lookback, num_variates]
    ///
    /// # Returns
    /// * Output tensor [batch, pred_len, num_variates]
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, _lookback, num_variates] = x.dims();

        // Step 1: RevIN normalize (store stats for denormalization)
        let (x_norm, mean, std) = if self.use_revin {
            self.revin.normalize(x.clone())
        } else {
            (
                x.clone(),
                Tensor::zeros([batch, num_variates], &x.device()),
                Tensor::ones([batch, num_variates], &x.device()),
            )
        };

        // Step 2: Transpose for variate embedding
        // [batch, lookback, num_variates] → [batch, num_variates, lookback]
        let x_transposed = x_norm.swap_dims(1, 2);

        // Step 3: Variate embedding
        // [batch, num_variates, lookback] → [batch, num_variates, d_model]
        let embedded = self.embedding.forward(x_transposed);

        // Step 4: Transformer encoder (attention over variates!)
        // Input: [batch, num_variates, d_model]
        // Output: [batch, num_variates, d_model]
        let encoder_input = TransformerEncoderInput::new(embedded);
        let encoded = self.encoder.forward(encoder_input);

        // Step 5: Layer normalization
        let normalized = self.norm.forward(encoded);

        // Step 6: Dropout
        let dropped = self.dropout.forward(normalized);

        // Step 7: Prediction head
        // [batch, num_variates, d_model] → [batch, num_variates, pred_len]
        let predictions = self.head.forward(dropped);

        // Step 8: Transpose back
        // [batch, num_variates, pred_len] → [batch, pred_len, num_variates]
        let output = predictions.swap_dims(1, 2);

        // Step 9: RevIN denormalize
        if self.use_revin {
            self.revin.denormalize(output, mean, std)
        } else {
            output
        }
    }
}

#[cfg(test)]
mod tests {
    // Tests will be added in Task 04c
}
