# Logging Configuration Guide

This document explains how to configure logging levels for eris and burnme-rly.

## Overview

| Component | Logging Framework | Configuration Method |
|-----------|------------------|---------------------|
| eris binaries | `tracing` | `--log-level` CLI argument |
| burnme-rly | `log` + `env_logger` | `RUST_LOG` environment variable |

## eris Binaries

All eris binaries support the `--log-level` command-line argument:

### Available Levels

- `trace` - Very verbose, includes all debug information
- `debug` - Debug information useful for development
- `info` - General information (default)
- `warn` - Warnings only
- `error` - Errors only

### Usage Examples

```bash
# Default (info level)
cargo run --bin test_env_only
cargo run --bin train_inference
cargo run --bin train_model

# Debug level
cargo run --bin test_env_only -- --log-level debug
cargo run --bin train_inference -- --log-level debug
cargo run --bin train_model -- --log-level debug

# Trace level (most verbose)
cargo run --bin train_model -- --log-level trace

# Warnings only
cargo run --bin train_model -- --log-level warn
```

### Per-Module Filtering (Advanced)

For more granular control, use the `RUST_LOG` environment variable with eris binaries:

```bash
# Trace for eris::env module only
RUST_LOG=eris::env=trace cargo run --bin train_model -- --log-level info

# Debug for training module, info for everything else
RUST_LOG=eris::training=debug,info cargo run --bin train_model

# Error only for all modules
RUST_LOG=error cargo run --bin train_model
```

## burnme-rly Library

burnme-rly uses the standard `log` crate with `env_logger` backend.

### Initialization

Call `init_logging()` once at the start of your program:

```rust
fn main() {
    // Initialize logging
    burnme_rly::init_logging();

    // Now log macros work
    log::info!("Training started");
    log::debug!("Debug information: {:?}", config);
}
```

### Configuration via RUST_LOG

```bash
# Debug level for burnme-rly
RUST_LOG=burnme_rly=debug cargo run

# Trace level for all modules
RUST_LOG=trace cargo run

# Info for burnme-rly, debug for everything else
RUST_LOG=burnme_rly=info,debug cargo run
```

### Without Initialization

If you don't call `init_logging()`, `log::info!` and other macros are silent no-ops.
This is the default behavior of the `log` crate without a backend.

## Comparison Table

| Feature | eris Binaries | burnme-rly |
|---------|--------------|------------|
| Framework | `tracing` | `log` + `env_logger` |
| Default level | `info` | `error` (if env_logger not configured) |
| CLI argument | `--log-level` | N/A |
| Env variable | `RUST_LOG` | `RUST_LOG` |
| Initialization | Automatic | Call `burnme_rly::init_logging()` |
| Structured logging | Yes | Basic |

## Troubleshooting

### No log output

**eris binaries:**
- Check that you're using the correct `--log-level`
- Default is `info`, so `debug` messages won't show without `--log-level debug`

**burnme-rly:**
- Ensure you called `burnme_rly::init_logging()` at program start
- Check `RUST_LOG` environment variable is set

### Too much output

- Use `warn` or `error` level to reduce verbosity
- Use module-specific filtering: `RUST_LOG=eris::training=warn`

### Performance impact

- `trace` level can significantly impact performance
- Use `info` or `warn` for production runs
- Disable logging entirely with `RUST_LOG=off`