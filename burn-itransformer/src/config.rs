//! iTransformer configuration
//!
//! Configuration for the iTransformer (Inverted Transformer) model.
//! All hyperparameters follow the original paper with sensible defaults.

use burn::config::Config;
use burn::nn::transformer::TransformerEncoderConfig;
use burn::nn::{DropoutConfig, LayerNormConfig, LinearConfig};
use burn::tensor::backend::Backend;

use crate::layers::{RevIN, VariateEmbeddingConfig};
use crate::model::ITransformer;

/// Configuration for iTransformer model
#[derive(Config, Debug)]
pub struct ITransformerConfig {
    /// Number of input time steps (lookback window)
    #[config(default = 96)]
    pub lookback_len: usize,

    /// Number of steps to predict
    #[config(default = 24)]
    pub pred_len: usize,

    /// Number of variates (features/channels)
    #[config(default = 137)]
    pub num_variates: usize,

    /// Transformer hidden dimension
    #[config(default = 512)]
    pub d_model: usize,

    /// Feed-forward network dimension (typically 4x d_model)
    #[config(default = 2048)]
    pub d_ff: usize,

    /// Number of attention heads
    #[config(default = 8)]
    pub n_heads: usize,

    /// Number of transformer encoder layers
    #[config(default = 4)]
    pub n_layers: usize,

    /// Dropout rate
    #[config(default = 0.1)]
    pub dropout: f64,

    /// Use pre-normalization (norm first) - iTransformer default
    #[config(default = true)]
    pub norm_first: bool,

    /// Use Reversible Instance Normalization
    #[config(default = true)]
    pub use_revin: bool,

    /// RevIN affine parameter initialization
    #[config(default = 0.0)]
    pub revin_affine: f64,
}

impl ITransformerConfig {
    /// Initialize the iTransformer model
    pub fn init<B: Backend>(&self, device: &B::Device) -> ITransformer<B> {
        // Create RevIN layer
        let revin = RevIN::<B>::new(
            self.num_variates,
            self.use_revin && self.revin_affine != 0.0,
            1e-5,
            device,
        );

        // Create variate embedding
        let embedding_config = VariateEmbeddingConfig::new(self.lookback_len, self.d_model);
        let embedding = embedding_config.init::<B>(device);

        // Create transformer encoder
        let encoder_config =
            TransformerEncoderConfig::new(self.d_model, self.d_ff, self.n_heads, self.n_layers)
                .with_dropout(self.dropout)
                .with_norm_first(self.norm_first);
        let encoder = encoder_config.init(device);

        // Create layer normalization
        let norm = LayerNormConfig::new(self.d_model).init(device);

        // Create dropout
        let dropout = DropoutConfig::new(self.dropout).init();

        // Create prediction head: d_model → pred_len
        let head = LinearConfig::new(self.d_model, self.pred_len).init(device);

        ITransformer {
            revin,
            embedding,
            encoder,
            norm,
            dropout,
            head,
            use_revin: self.use_revin,
            d_model: self.d_model,
            pred_len: self.pred_len,
        }
    }
}
