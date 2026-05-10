#![deprecated(
    since = "0.1.0",
    note = "burn-itransformer is experimental and not currently integrated into eris. \
            It may be removed or significantly changed in future versions."
)]

//! burn-itransformer
//!
//! iTransformer (Inverted Transformer) implementation for the Burn deep learning framework.
//!
//! iTransformer is designed for multivariate time series forecasting by:
//! - Treating each variate (feature) as a token across all timesteps
//! - Applying self-attention across variates (not time) - hence "inverted"
//! - Using Reversible Instance Normalization (RevIN) for distribution shift handling
//!
//! # Example
//! ```rust,ignore
//! use burn_itransformer::{ITransformer, ITransformerConfig};
//! use burn::backend::NdArray;
//!
//! type Backend = NdArray;
//!
//! let config = ITransformerConfig::new()
//!     .with_lookback_len(96)
//!     .with_pred_len(24)
//!     .with_num_variates(137)
//!     .with_d_model(512)
//!     .with_n_heads(8)
//!     .with_n_layers(4);
//!
//! let device = <Backend as burn::tensor::backend::Backend>::Device::default();
//! let model = config.init::<Backend>(&device);
//! ```

pub mod config;
pub mod layers;
pub mod model;
pub mod utils;

// Re-exports for ergonomic usage
pub use config::ITransformerConfig;
pub use layers::{RevIN, VariateEmbedding};
pub use model::ITransformer;

// Re-export Burn items commonly needed
pub use burn::module::Module;
pub use burn::tensor::backend::Backend;
