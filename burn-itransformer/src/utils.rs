//! Utility functions for tensor manipulation
//!
//! Helper functions for common tensor operations in iTransformer.

use burn::prelude::*;

/// Transpose the last two dimensions of a 3D tensor
/// Input: [..., dim1, dim2]
/// Output: [..., dim2, dim1]
pub fn transpose_last_two<B: Backend>(x: Tensor<B, 3>) -> Tensor<B, 3> {
    x.swap_dims(1, 2)
}

/// Permute dimensions of a 3D tensor
/// Generic version for arbitrary permutations
pub fn permute_3d<B: Backend>(x: Tensor<B, 3>, dims: [usize; 3]) -> Tensor<B, 3> {
    x.permute(dims)
}

/// Normalize input for RevIN (compute mean/std over time dim)
/// Input: [batch, time, variates]
/// Returns: (normalized, mean, std)
pub fn normalize_per_instance<B: Backend>(
    x: Tensor<B, 3>,
    eps: f64,
) -> (Tensor<B, 3>, Tensor<B, 2>, Tensor<B, 2>) {
    let [batch, _time, variates] = x.dims();

    // Mean over time dimension (dim=1) - result is [batch, 1, variates]
    let mean_3d = x.clone().mean_dim(1);
    // Reshape to [batch, variates] for return value
    let mean = mean_3d.clone().reshape([batch, variates]);

    // Std over time dimension (dim=1) - compute as sqrt(variance)
    let variance = x.clone().sub(mean_3d.clone()).powf_scalar(2.0).mean_dim(1);
    let std_3d = variance.sqrt().add_scalar(eps);
    let std = std_3d.clone().reshape([batch, variates]);

    // Normalize
    let normalized = x.sub(mean_3d).div(std_3d);

    (normalized, mean, std)
}

/// Denormalize using stored statistics
/// Input: normalized [batch, time, variates], mean [batch, variates], std [batch, variates]
/// Output: [batch, time, variates]
pub fn denormalize_per_instance<B: Backend>(
    x: Tensor<B, 3>,
    mean: Tensor<B, 2>,
    std: Tensor<B, 2>,
) -> Tensor<B, 3> {
    let [batch, _time, variates] = x.dims();

    let mean_expanded = mean.reshape([batch, 1, variates]);
    let std_expanded = std.reshape([batch, 1, variates]);

    x.mul(std_expanded).add(mean_expanded)
}

/// Split predictions for multiple prediction horizons
/// Input: [batch, variates, total_pred_len]
/// Output: Vec of tensors [batch, variates, pred_len_i] for each horizon
pub fn split_predictions<B: Backend>(x: Tensor<B, 3>, pred_lengths: &[usize]) -> Vec<Tensor<B, 3>> {
    let total_len: usize = pred_lengths.iter().sum();
    let [batch, variates, actual_len] = x.dims();

    assert_eq!(
        actual_len, total_len,
        "Total prediction length {} doesn't match sum of horizons {}",
        actual_len, total_len
    );

    let mut results = Vec::with_capacity(pred_lengths.len());
    let mut start = 0usize;

    for &len in pred_lengths {
        // Slice: [batch, variates, start:start+len]
        let slice = x.clone().slice([0..batch, 0..variates, start..start + len]);
        results.push(slice);
        start += len;
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray;

    #[test]
    fn test_transpose_last_two() {
        let device = <TestBackend as Backend>::Device::default();
        let x = Tensor::<TestBackend, 3>::zeros([2, 3, 4], &device);
        let y = transpose_last_two(x);
        assert_eq!(y.dims(), [2, 4, 3]);
    }

    #[test]
    fn test_normalize_denormalize_roundtrip() {
        let device = <TestBackend as Backend>::Device::default();
        let x = Tensor::<TestBackend, 3>::random(
            [2, 10, 5],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );

        let (normalized, mean, std) = normalize_per_instance(x.clone(), 1e-5);
        let recovered = denormalize_per_instance(normalized, mean, std);

        let diff = recovered
            .sub(x)
            .abs()
            .mean()
            .into_data()
            .convert::<f32>()
            .as_slice::<f32>()
            .unwrap()[0];
        assert!(diff < 1e-5, "Roundtrip failed: diff = {}", diff);
    }

    #[test]
    fn test_split_predictions() {
        let device = <TestBackend as Backend>::Device::default();
        let x = Tensor::<TestBackend, 3>::zeros([2, 5, 12], &device);
        let splits = split_predictions(x, &[3, 4, 5]);

        assert_eq!(splits.len(), 3);
        assert_eq!(splits[0].dims(), [2, 5, 3]);
        assert_eq!(splits[1].dims(), [2, 5, 4]);
        assert_eq!(splits[2].dims(), [2, 5, 5]);
    }
}
