# burn-itransformer

[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.70%2B-orange.svg)](https://www.rust-lang.org/)

> iTransformer (Inverted Transformer) implementation for [Burn](https://burn.dev/) - a Rust deep learning framework.

## Overview

iTransformer is a novel architecture for **multivariate time series forecasting** that:
- Treats each variate (feature/channel) as a token across all timesteps
- Applies self-attention **across variates** (not time) - the "inverted" aspect
- Uses Reversible Instance Normalization (RevIN) for handling distribution shifts

### Architecture

```
Input:  [batch, lookback, num_variates]
           ↓
    RevIN Normalization
           ↓
    Transpose: [batch, num_variates, lookback]
           ↓
    Variate Embedding: lookback → d_model
           ↓
    Transformer Encoder (attention over variates!)
           ↓
    Layer Norm + Dropout
           ↓
    Prediction Head: d_model → pred_len
           ↓
    Transpose: [batch, pred_len, num_variates]
           ↓
    RevIN Denormalization
           ↓
Output: [batch, pred_len, num_variates]
```

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
burn-itransformer = "0.1.0"
```

Or from this workspace:

```toml
[dependencies]
burn-itransformer = { path = "../burn-itransformer" }
```

## Quick Start

```rust
use burn::backend::NdArray;
use burn_itransformer::{ITransformer, ITransformerConfig};

// Use CPU backend (or Cuda, Wgpu for GPU)
type Backend = NdArray;
let device = <Backend as burn::tensor::backend::Backend>::Device::default();

// Configure model
let config = ITransformerConfig::new()
    .with_lookback_len(96)    // Input window
    .with_pred_len(24)        // Prediction horizon
    .with_num_variates(137)   // Number of features
    .with_d_model(512)        // Hidden dimension
    .with_n_heads(8)          // Attention heads
    .with_n_layers(4);        // Encoder layers

// Initialize model
let model = config.init::<Backend>(&device);

// Create input [batch=2, lookback=96, variates=137]
let input = burn::tensor::Tensor::random(
    [2, 96, 137],
    burn::tensor::Distribution::Normal(0.0, 1.0),
    &device,
);

// Forward pass
let output = model.forward(input);
// Output: [batch=2, pred_len=24, variates=137]
```

## Features

- ✅ **GPU Support**: CUDA and WGPU backends via Burn
- ✅ **RevIN**: Reversible Instance Normalization for distribution shift handling
- ✅ **Configurable**: All hyperparameters from the original paper
- ✅ **Modular**: Clean separation of layers (RevIN, VariateEmbedding)
- ✅ **Burn Native**: Built on Burn's Module and Config system

## Examples

Run the simple forecast example:

```bash
cargo run --example simple_forecast
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lookback_len` | 96 | Input time steps |
| `pred_len` | 24 | Prediction horizon |
| `num_variates` | 137 | Number of features/channels |
| `d_model` | 512 | Transformer hidden dimension |
| `d_ff` | 2048 | Feed-forward dimension |
| `n_heads` | 8 | Attention heads |
| `n_layers` | 4 | Encoder layers |
| `dropout` | 0.1 | Dropout rate |
| `norm_first` | true | Pre-normalization |
| `use_revin` | true | Enable RevIN |

## Backend Support

| Backend | Feature | Status |
|---------|---------|--------|
| NdArray (CPU) | `cpu` | ✅ |
| CUDA (NVIDIA GPU) | `cuda` | ✅ |
| WGPU (WebGPU) | `wgpu` | ✅ |

## Paper Reference

**iTransformer: Inverted Transformers Are Effective for Time Series Forecasting**
- Authors: Yong Liu et al. (Tsinghua University)
- Venue: ICLR 2024 Spotlight
- Paper: [arXiv:2310.06625](https://arxiv.org/abs/2310.06625)
- Code: [github.com/thuml/iTransformer](https://github.com/thuml/iTransformer)

## License

MIT OR Apache-2.0

## Contributing

This crate is part of the [eris](https://github.com/yourusername/eris) project. See the main repository for contribution guidelines.
