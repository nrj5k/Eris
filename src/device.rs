//! Device creation module for GPU/CPU backend selection.
//!
//! burn 0.22 selects backends at RUNTIME through `burn::tensor::Device`
//! (the compile-time backend generics are gone), so this module is now a
//! thin CLI-mapping layer: `--backend cpu|wgpu|cuda|rocm` selects a
//! runtime `Device` constructor from the backends compiled in via the
//! cargo features.

pub use burn::tensor::Device;

#[cfg(not(any(feature = "cpu", feature = "wgpu", feature = "cuda", feature = "rocm")))]
compile_error!(
    "eris requires exactly one backend feature: build with --features cpu|wgpu|cuda|rocm \
     (default: wgpu). A zero-backend build is not supported — the burn compilation \
     would have no execution backend at all."
);

/// Create a runtime device from a CLI backend string.
pub fn device_from_backend(s: &str) -> Option<Device> {
    match s.to_lowercase().as_str() {
        #[cfg(feature = "cpu")]
        "cpu" => Some(Device::flex()),
        #[cfg(feature = "wgpu")]
        "wgpu" | "gpu" => Some(Device::wgpu(Default::default())),
        #[cfg(feature = "cuda")]
        "cuda" => Some(Device::cuda(0)),
        #[cfg(feature = "rocm")]
        "rocm" => Some(Device::rocm(0)),
        _ => None,
    }
}

/// Get the canonical backend name for a CLI backend string.
pub fn backend_name(s: &str) -> &'static str {
    match s.to_lowercase().as_str() {
        "cpu" | "ndarray" => "cpu",
        "gpu" | "wgpu" => "wgpu",
        "cuda" | "nvidia" => "cuda",
        "rocm" | "amd" => "rocm",
        _ => "unknown",
    }
}

/// Get list of available backends at compile time
pub fn available_backends() -> Vec<&'static str> {
    let mut backends = Vec::new();
    #[cfg(feature = "cpu")]
    backends.push("cpu");
    #[cfg(feature = "wgpu")]
    backends.push("wgpu");
    #[cfg(feature = "cuda")]
    backends.push("cuda");
    #[cfg(feature = "rocm")]
    backends.push("rocm");
    backends
}

// SWEEP (2026-11-10, decision #5): disabled — review finding F5 (zero callers)
// /// Check if a backend is available
// pub fn is_backend_available(backend: &str) -> bool {
//     match backend {
//         #[cfg(feature = "cpu")]
//         "cpu" | "ndarray" => true,
//
//         #[cfg(feature = "wgpu")]
//         "gpu" | "wgpu" => true,
//
//         #[cfg(feature = "cuda")]
//         "cuda" | "nvidia" => true,
//
//         #[cfg(feature = "rocm")]
//         "rocm" | "amd" => true,
//
//         _ => false,
//     }
// }
