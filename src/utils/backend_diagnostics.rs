//! Backend detection and diagnostics utilities.
//!
//! burn 0.22 removed compile-time backend types: the backend is a runtime
//! property of `Device`. Detection now inspects the runtime device (via its
//! Debug representation, which names the dispatch variant) instead of
//! `type_name::<B>()`.

use burn::tensor::Device;

/// Represents the detected backend kind
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Cuda,
    Wgpu,
    Rocm,
    Unknown,
}

/// Detect the backend kind from the runtime device.
pub fn detect_backend(device: &Device) -> BackendKind {
    // Device's Debug prints `Device<{dispatch variant ...}>`.
    let repr = format!("{:?}", device);
    if repr.contains("Cuda") {
        BackendKind::Cuda
    } else if repr.contains("Rocm") {
        BackendKind::Rocm
    } else if repr.contains("Wgpu") || repr.contains("Vulkan") || repr.contains("Metal") {
        BackendKind::Wgpu
    } else if repr.contains("Flex") || repr.contains("NdArray") || repr.contains("Cpu") {
        BackendKind::Cpu
    } else {
        BackendKind::Unknown
    }
}

/// Log backend information at appropriate levels.
pub fn log_backend_info(context: &str, device: &Device) {
    let kind = detect_backend(device);

    tracing::debug!("{} DIAGNOSTIC:", context);
    tracing::debug!("   Runtime device: {:?}", device);

    match kind {
        BackendKind::Cpu => {
            tracing::warn!("Backend is CPU - training will be slow");
        }
        BackendKind::Cuda => {
            tracing::debug!("  Backend is CUDA. Training should use GPU.");
        }
        BackendKind::Wgpu => {
            tracing::warn!("  Backend is WGPU (WebGPU).");
        }
        BackendKind::Rocm => {
            tracing::debug!("  Backend is ROCm. Training should use GPU.");
        }
        BackendKind::Unknown => {
            tracing::warn!("  Unknown backend device: {:?}", device);
        }
    }
}

/// Check if the current backend is a GPU backend
pub fn is_gpu_backend(device: &Device) -> bool {
    matches!(
        detect_backend(device),
        BackendKind::Cuda | BackendKind::Rocm | BackendKind::Wgpu
    )
}

/// Check if the current backend is CPU
pub fn is_cpu_backend(device: &Device) -> bool {
    detect_backend(device) == BackendKind::Cpu
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_backend_cpu() {
        let kind = detect_backend(&Device::flex());
        assert_eq!(kind, BackendKind::Cpu);
        assert!(is_cpu_backend(&Device::flex()));
        assert!(!is_gpu_backend(&Device::flex()));
    }
}
