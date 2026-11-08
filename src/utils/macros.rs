//! Macro utilities for Eris
//!
//! burn 0.22 dispatches to backends at RUNTIME via `Device`, so the old
//! per-backend macro arms (each monomorphizing the body over a compile-time
//! `Autodiff<NdArray/Cuda/Wgpu/Rocm>` type) collapse into a single
//! runtime-Device operation: switch the device to its autodiff context,
//! seed it, and run the (now non-generic) body.

/// Dispatch a training function onto the runtime device.
///
/// The device is switched to autodiff (training context) and seeded before
/// the body runs — the same two operations the old per-backend arms
/// performed via `Autodiff<B>` and `B::seed`.
///
/// # Usage
///
/// ```text
/// dispatch_training!(device, seed, |dev| run_catcher_training(args, dev));
/// ```
///
/// # Example
///
/// ```
/// use eris::device::{self, Device};
/// use eris::dispatch_training;
///
/// fn run_training(device: &Device) {
///     let _ = device; // backend-specific training work
/// }
///
/// // The CLI backend string maps to a runtime Device; the corresponding
/// // cargo feature must be compiled in ("wgpu" is a default feature).
/// let device = device::device_from_backend("wgpu")
///     .expect("wgpu backend feature must be enabled for this example");
///
/// dispatch_training!(device, 42, |dev| {
///     run_training(&dev)
/// });
/// ```
#[macro_export]
macro_rules! dispatch_training {
    ($device:expr, |$dev:ident| $body:expr) => {
        $crate::dispatch_training!($device, 0u64, |$dev| $body)
    };
    ($device:expr, $seed:expr, |$dev:ident| $body:expr) => {{
        // Training context: autodiff on, seeded for reproducibility.
        let $dev = $device.autodiff();
        $dev.seed($seed as u64);
        $body
    }};
}

// Re-export at module level for convenience
pub use dispatch_training;
