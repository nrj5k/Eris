//! Reversible Instance Normalization (RevIN)
//!
//! Normalizes input per-instance (per-sample) across the time dimension,
//! storing statistics for exact reversal. Helps handle distribution shifts
//! in time series data.

use burn::module::{Module, Param};
use burn::nn::Initializer;
use burn::prelude::*;

/// Reversible Instance Normalization
#[derive(Module, Debug)]
pub struct RevIN<B: Backend> {
    /// Number of variates (channels)
    num_variates: usize,

    /// Whether to use learnable affine parameters
    affine: bool,

    /// Learnable scale parameter (γ)
    #[module]
    scale: Option<Param<Tensor<B, 2>>>, // [num_variates, 1]

    /// Learnable bias parameter (β)
    #[module]
    bias: Option<Param<Tensor<B, 2>>>, // [num_variates, 1]

    /// Epsilon for numerical stability
    eps: f64,
}

impl<B: Backend> RevIN<B> {
    /// Create new RevIN layer
    pub fn new(num_variates: usize, affine: bool, eps: f64, device: &B::Device) -> Self {
        let scale = if affine {
            let init = Initializer::Ones;
            Some(init.init([num_variates, 1], device))
        } else {
            None
        };

        let bias = if affine {
            let init = Initializer::Zeros;
            Some(init.init([num_variates, 1], device))
        } else {
            None
        };

        Self {
            num_variates,
            affine,
            scale,
            bias,
            eps,
        }
    }

    /// Normalize input: compute mean/std over time dim, normalize
    /// Input: [batch, time, variates]
    /// Output: (normalized, mean, std) - mean/std needed for denormalization
    pub fn normalize(&self, x: Tensor<B, 3>) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
        let [batch, time, variates] = x.dims();

        // Compute mean over time dimension (dim=1), then reshape to [batch, variates]
        let mean = x.clone().mean_dim(1).reshape([batch, variates]); // [batch, variates]

        // Compute std: sqrt(E[(x - mean)^2] + eps)
        let mean_expanded = mean.clone().reshape([batch, 1, variates]);
        let diff = x.clone().sub(mean_expanded);
        let variance = diff.clone().powi_scalar(2).mean_dim(1); // [batch, 1, variates]
        let std = variance
            .sqrt()
            .add_scalar(self.eps)
            .reshape([batch, variates]); // [batch, variates]

        // Normalize: (x - mean) / std
        let mean_expanded = mean.clone().reshape([batch, 1, variates]);
        let std_expanded = std.clone().reshape([batch, 1, variates]);

        let normalized = x.sub(mean_expanded).div(std_expanded);

        // Apply affine if enabled
        let normalized = if self.affine {
            if let (Some(scale), Some(bias)) = (&self.scale, &self.bias) {
                let scale_expanded = scale
                    .val()
                    .reshape([1, variates, 1])
                    .expand([batch, variates, time])
                    .permute([0, 2, 1]);
                let bias_expanded = bias
                    .val()
                    .reshape([1, variates, 1])
                    .expand([batch, variates, time])
                    .permute([0, 2, 1]);
                normalized.mul(scale_expanded).add(bias_expanded)
            } else {
                normalized
            }
        } else {
            normalized
        };

        (normalized, mean, std)
    }

    /// Denormalize: reverse the normalization using stored statistics
    /// Input: (normalized, mean, std)
    /// Output: [batch, time, variates]
    pub fn denormalize(
        &self,
        x: Tensor<B, 3>,
        mean: Tensor<B, 2>,
        std: Tensor<B, 2>,
    ) -> Tensor<B, 3> {
        let [batch, time, variates] = x.dims();

        // Reverse affine if enabled
        let x = if self.affine {
            if let (Some(scale), Some(bias)) = (&self.scale, &self.bias) {
                let scale_expanded = scale
                    .val()
                    .reshape([1, variates, 1])
                    .expand([batch, variates, time])
                    .permute([0, 2, 1]);
                let bias_expanded = bias
                    .val()
                    .reshape([1, variates, 1])
                    .expand([batch, variates, time])
                    .permute([0, 2, 1]);
                x.sub(bias_expanded)
                    .div(scale_expanded.add_scalar(self.eps))
            } else {
                x
            }
        } else {
            x
        };

        // Reverse normalization: x * std + mean
        let mean_expanded = mean.reshape([batch, 1, variates]);
        let std_expanded = std.reshape([batch, 1, variates]);

        x.mul(std_expanded).add(mean_expanded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray;

    #[test]
    fn test_revin_normalize_denormalize() {
        let device = <TestBackend as Backend>::Device::default();
        let revin = RevIN::<TestBackend>::new(3, false, 1e-5, &device);

        // Create test input [batch=1, time=4, variates=3]
        let input_data = TensorData::from([[
            [1.0f32, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [3.0, 6.0, 9.0],
            [4.0, 8.0, 12.0],
        ]]);
        let input = Tensor::from_data(input_data.convert::<f32>(), &device);

        let (normalized, mean, std) = revin.normalize(input.clone());
        let recovered = revin.denormalize(normalized, mean, std);

        // Check recovered ≈ input
        let diff = recovered
            .sub(input)
            .abs()
            .mean()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];
        assert!(diff < 1e-5, "RevIN roundtrip failed: diff = {}", diff);
    }
}
