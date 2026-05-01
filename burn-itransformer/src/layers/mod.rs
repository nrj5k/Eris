//! Custom layers for iTransformer
//!
//! This module contains specialized layers:
//! - RevIN: Reversible Instance Normalization for handling distribution shifts
//! - VariateEmbedding: Embeds each variate's time series as a token

pub mod embedding;
pub mod revin;

// Re-exports
pub use embedding::{VariateEmbedding, VariateEmbeddingConfig};
pub use revin::RevIN;
