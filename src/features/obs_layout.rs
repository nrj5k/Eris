//! Single source of truth for the observation vector layout produced by
//! [`crate::features::extractor::encode_state`].
//!
//! The layout is:
//! - indices `[0..TIER_UTIL_COUNT]`: tier utilization values (normalized to
//!   `[0, 1]`);
//! - indices `[TIER_UTIL_COUNT .. TIER_UTIL_COUNT + BLOB_FEATURE_COUNT]`: the
//!   10 blob features in the exact order emitted by [`BlobFeatures::to_vec`];
//! - remaining entries up to [`STATE_DIM`] are zero padding.
//!
//! Any change to `encode_state` or `BlobFeatures::to_vec` must be reflected
//! here, and the consistency test below will catch simple drift.
//!
//! KISS/DRY review (2026-11) findings A4+A5: single obs-layout source;
//! cross-policy helpers consolidated (the three baseline policies are the
//! paper's comparability baselines).

pub const STATE_DIM: usize = super::WARP_SIZE;

/// Number of leading tier-utilization slots.
pub const TIER_UTIL_COUNT: usize = 5;

/// Number of blob features appended after the tier slots.
pub const BLOB_FEATURE_COUNT: usize = 10;

/// Historical minimum-length guard used by RLCM's context-key bucketing.
pub const MIN_OBS_LEN: usize = OVERWRITE_AMOUNT + 1;

/// Minimum observation length needed to compute the baseline hotness score
/// (age + frequency). Equivalent to the historic `< 7` guard in the LRU
/// baseline.
pub const HOTNESS_OBS_LEN: usize = FREQUENCY + 1;

// Tier utilization slots (indices 0..5).
pub const TIER_UTIL_0: usize = 0;
pub const TIER_UTIL_1: usize = 1;
pub const TIER_UTIL_2: usize = 2;
pub const TIER_UTIL_3: usize = 3;
pub const TIER_UTIL_4: usize = 4;

// Blob feature slots, in the exact order produced by BlobFeatures::to_vec().
pub const RECENCY: usize = TIER_UTIL_COUNT;
pub const FREQUENCY: usize = TIER_UTIL_COUNT + 1;
pub const MEAN_INTERVAL: usize = TIER_UTIL_COUNT + 2;
pub const STD_INTERVAL: usize = TIER_UTIL_COUNT + 3;
pub const IS_SEQUENTIAL: usize = TIER_UTIL_COUNT + 4;
pub const REUSE_DISTANCE: usize = TIER_UTIL_COUNT + 5;
pub const LAST_ACCESS_TYPE: usize = TIER_UTIL_COUNT + 6;
pub const SIZE: usize = TIER_UTIL_COUNT + 7;
pub const NEXT_ACCESS_PRED: usize = TIER_UTIL_COUNT + 8;
pub const OVERWRITE_AMOUNT: usize = TIER_UTIL_COUNT + 9;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config_old::TierConfig;
    use crate::features::extractor::{encode_state, BlobFeatures};
    use approx::assert_relative_eq;

    fn make_tier_configs() -> Vec<TierConfig> {
        vec![
            TierConfig {
                name: "T0".into(),
                tier_id: 0,
                capacity: 1000.0,
                access_latency: 0.01,
                description: String::new(),
            },
            TierConfig {
                name: "T1".into(),
                tier_id: 1,
                capacity: 2000.0,
                access_latency: 1.0,
                description: String::new(),
            },
            TierConfig {
                name: "T2".into(),
                tier_id: 2,
                capacity: 4000.0,
                access_latency: 10.0,
                description: String::new(),
            },
            TierConfig {
                name: "T3".into(),
                tier_id: 3,
                capacity: 20000.0,
                access_latency: 100.0,
                description: String::new(),
            },
            TierConfig {
                name: "T4".into(),
                tier_id: 4,
                capacity: 999999.0,
                access_latency: 1000.0,
                description: String::new(),
            },
        ]
    }

    #[test]
    fn layout_matches_extractor_encoding() {
        // Every meaningful slot gets a unique, non-zero value so the test
        // proves the slot order matches BlobFeatures::to_vec() + encode_state.
        let features = BlobFeatures {
            recency: 0.11,
            frequency: 0.22,
            mean_interval: 0.33,
            std_interval: 0.44,
            is_sequential: 0.55,
            reuse_distance: 0.66,
            last_access_type: 0.77,
            size: 0.88,
            next_access_pred: 0.99,
            overwrite_amount: 0.05,
        };
        let tier_sizes = vec![200.0, 600.0, 2000.0, 15000.0, 450000.0];
        let tier_configs = make_tier_configs();

        let state = encode_state(&tier_sizes, &features, &tier_configs);

        assert_eq!(state.len(), STATE_DIM);

        // Tier utilization slots (indices 0..5).
        let expected_utils: Vec<f32> = tier_sizes
            .iter()
            .zip(&tier_configs)
            .map(|(&size, cfg)| (size / cfg.capacity).min(1.0) as f32)
            .collect();
        assert_relative_eq!(state[TIER_UTIL_0], expected_utils[0], epsilon = 1e-6);
        assert_relative_eq!(state[TIER_UTIL_1], expected_utils[1], epsilon = 1e-6);
        assert_relative_eq!(state[TIER_UTIL_2], expected_utils[2], epsilon = 1e-6);
        assert_relative_eq!(state[TIER_UTIL_3], expected_utils[3], epsilon = 1e-6);
        assert_relative_eq!(state[TIER_UTIL_4], expected_utils[4], epsilon = 1e-6);

        // Blob feature slots in BlobFeatures::to_vec() order.
        assert_relative_eq!(state[RECENCY], features.recency, epsilon = 1e-6);
        assert_relative_eq!(state[FREQUENCY], features.frequency, epsilon = 1e-6);
        assert_relative_eq!(state[MEAN_INTERVAL], features.mean_interval, epsilon = 1e-6);
        assert_relative_eq!(state[STD_INTERVAL], features.std_interval, epsilon = 1e-6);
        assert_relative_eq!(state[IS_SEQUENTIAL], features.is_sequential, epsilon = 1e-6);
        assert_relative_eq!(
            state[REUSE_DISTANCE],
            features.reuse_distance,
            epsilon = 1e-6
        );
        assert_relative_eq!(
            state[LAST_ACCESS_TYPE],
            features.last_access_type,
            epsilon = 1e-6
        );
        assert_relative_eq!(state[SIZE], features.size, epsilon = 1e-6);
        assert_relative_eq!(
            state[NEXT_ACCESS_PRED],
            features.next_access_pred,
            epsilon = 1e-6
        );
        assert_relative_eq!(
            state[OVERWRITE_AMOUNT],
            features.overwrite_amount,
            epsilon = 1e-6
        );

        // Padding after the 15 meaningful dimensions must be zero.
        for &v in &state[TIER_UTIL_COUNT + BLOB_FEATURE_COUNT..STATE_DIM] {
            assert_relative_eq!(v, 0.0, epsilon = 1e-6);
        }
    }
}
