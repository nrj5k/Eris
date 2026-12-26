//! Hybrid CPU/GPU ring-buffer re-export shim.
//!
//! KISS/DRY review finding B4 (plan P05b, 2026-11-11): the single canonical
//! [`HybridRingBuffer`] and sampling-seed machinery now live in
//! `burnme_rly::buffer`; eris re-exports them unchanged. The two-global lockstep
//! convention is retired — there is now one machinery for both crates.
//!
//! # Amendment A4 disclosure (corrected 2026-12-18)
//!
//! The unified machinery serves buffer sampling, fills, and the legacy metis
//! path's CPU-side exploration draws (`train_model.rs`
//! `select_actions_batched_gpu` / `select_action`); coordinator-path
//! exploration is Device-seeded via `dispatch_training!` → `Device::seed`
//! (`macros.rs:45-50`), so the retired two-global lockstep never interleaved
//! distinct consumers on the coordinator regime. Per-seed determinism is
//! preserved; the v6↔v7 seed-42 bit-identity confirmed no behavioral change
//! for the four coordinator policies (`docs/benchmark-v7-summary.md`). The
//! legacy path's draws predate the unification and are documented at the call
//! sites.

pub use burnme_rly::buffer::{sampling_rng, sampling_seed, set_sampling_seed, HybridRingBuffer};

/// Set the sampling seed for a training run with a seed-0 guard.
///
/// Only seed 0 can produce derived==0 (multiplication by the odd
/// golden-ratio constant is injective on u64), so guard just seed 0 —
/// all nonzero seeds keep their exact derived values.
pub fn set_sampling_seed_for_run(seed: u64) {
    let derived = seed.wrapping_mul(0x9E37_79B9);
    let derived = if derived == 0 { 0x9E37_79B9 } else { derived };
    set_sampling_seed(derived);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes tests mutating the process-global sampling seed. NOTE: burnme's
    /// seed-mutating tests run in a SEPARATE test binary (separate process) — they
    /// have their own mutex (burnme-rly/src/buffer.rs) and cannot race this one.
    /// This local guard serves future eris-side tests in THIS binary (M-3, round-2).
    static SEED_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Invariant (A1): the surviving eris-specific seed derivation maps
    /// run-seed 0 to the nonzero entropy sentinel, and nonzero run seeds to
    /// the golden-ratio-derived value, on the single (burnme) seed machinery.
    ///
    /// Documented quirk of the byte-identical derivation: the 0→C sentinel
    /// collides with run-seed 1's natural derivation (1·C == C), so distinct
    /// derivation is pinned against run-seed 2 (2·C != C) instead.
    #[test]
    fn test_seed_zero_guard() {
        let _guard = SEED_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        set_sampling_seed_for_run(0);
        assert_ne!(
            burnme_rly::buffer::sampling_seed(),
            0,
            "seed-0 guard must derive a nonzero seed"
        );

        set_sampling_seed_for_run(1);
        assert_eq!(
            burnme_rly::buffer::sampling_seed(),
            1u64.wrapping_mul(0x9E37_79B9),
            "run-seed 1 must flow through the golden-ratio derivation"
        );

        set_sampling_seed_for_run(2);
        assert_ne!(
            burnme_rly::buffer::sampling_seed(),
            1u64.wrapping_mul(0x9E37_79B9),
            "different nonzero run seeds must derive different seeds"
        );

        // Restore default for other tests.
        set_sampling_seed(0);
    }
}
