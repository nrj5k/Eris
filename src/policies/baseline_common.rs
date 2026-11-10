//! Shared helpers for the three comparability baseline policies.
//!
//! KISS/DRY review (2026-11) findings A4+A5: single obs-layout source;
//! cross-policy helpers consolidated (these three policies are the paper's
//! comparability baselines).

use crate::features::obs_layout::{FREQUENCY, LAST_ACCESS_TYPE, RECENCY};
use crate::policies::policy::Action;
use rand::SeedableRng;
use rand_pcg::Pcg64;
use std::cell::RefCell;

/// Is the current op a write? The op-bit lives at
/// [`crate::features::obs_layout::LAST_ACCESS_TYPE`]: `0.0` = read, `1.0` =
/// write. Missing observations default to read.
pub fn is_write(obs: &[f64]) -> bool {
    obs.get(LAST_ACCESS_TYPE).copied().unwrap_or(0.0) >= 0.5
}

/// Baseline hotness score from raw age and frequency values.
///
/// Identical to the historic formula scattered across LRU, RLCM, and
/// CACHEUS: recent + frequent blobs are hot, old + rare blobs are cold.
/// Values are clamped to `[0, 1]` before the score is computed.
pub fn hotness(age: f64, frequency: f64) -> f64 {
    ((1.0 - age.clamp(0.0, 1.0)) + frequency.clamp(0.0, 1.0)) * 0.5
}

/// Convenience wrapper that extracts age and frequency from an observation
/// vector using the canonical layout.
pub fn hotness_from_obs(obs: &[f64]) -> f64 {
    let age = obs.get(RECENCY).copied().unwrap_or(0.0);
    let frequency = obs.get(FREQUENCY).copied().unwrap_or(0.0);
    hotness(age, frequency)
}

/// Map a `[0, 1]` hotness score to a cache tier index.
///
/// The LAST tier (the overflow/tape tier, index `num_tiers - 1`) is excluded
/// from placement. Hot blobs (`hotness` near 1) land in fast tier 0; cold
/// blobs land in the slowest cache tier (`num_tiers - 2`).
pub fn hotness_to_tier(num_tiers: usize, hotness: f64) -> usize {
    let usable = num_tiers.saturating_sub(1); // cache tiers (tape excluded)
    if usable == 0 {
        return 0;
    }
    (((1.0 - hotness.clamp(0.0, 1.0)) * usable as f64) as usize).min(usable - 1)
}

/// The action the baseline policies emit for reads: request tier 0 and let
/// the environment search all tiers for the blob.
pub fn read_action() -> Action {
    Action::Discrete(0)
}

/// Construct a reproducible `Pcg64` RNG wrapped in a `RefCell`.
///
/// RLCM and CACHEUS both use this exact constructor for their exploration
/// RNGs. Their *save/load JSON shapes differ*, so only the seed/RNG
/// construction is unified here; the JSON plumbing is left per-policy.
pub fn seeded_pcg64(seed: u64) -> RefCell<Pcg64> {
    RefCell::new(Pcg64::seed_from_u64(seed))
}
