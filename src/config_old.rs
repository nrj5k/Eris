use crate::env::NUM_CACHE_TIERS;
use crate::error::{EnvError, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Configuration for a storage tier
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct TierConfig {
    /// Tier name (e.g., "Memory", "NVMe")
    pub name: String,
    /// Unique tier identifier
    pub tier_id: u32,
    /// Storage capacity in bytes
    pub capacity: f64,
    /// Access latency in milliseconds
    pub access_latency: f32,
    /// Human-readable description
    #[serde(default)]
    pub description: String,
}

/// Main configuration structure
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// List of tier configurations
    pub tier: Vec<TierConfig>,
}

impl Config {
    /// Load configuration from a TOML file
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path).map_err(|e| EnvError::ConfigError {
            message: format!("Failed to read config file: {}", e),
        })?;

        toml::from_str(&content).map_err(|e| EnvError::ConfigError {
            message: format!("Failed to parse TOML: {}", e),
        })
    }

    /// Create default 5-tier configuration
    pub fn default_tiers() -> Self {
        Self {
            tier: vec![
                TierConfig {
                    name: "Memory".into(),
                    tier_id: 0,
                    capacity: 800_000.0,
                    access_latency: 0.01,
                    description: "Fastest tier - RAM".into(),
                },
                TierConfig {
                    name: "NVMe".into(),
                    tier_id: 1,
                    capacity: 2_000_000.0,
                    access_latency: 1.0,
                    description: "NVMe SSD tier".into(),
                },
                TierConfig {
                    name: "SSD".into(),
                    tier_id: 2,
                    capacity: 4_000_000.0,
                    access_latency: 10.0,
                    description: "Standard SSD tier".into(),
                },
                TierConfig {
                    name: "HDD".into(),
                    tier_id: 3,
                    capacity: 20_000_000.0,
                    access_latency: 10_000.0,
                    description: "Hard disk drive tier".into(),
                },
                TierConfig {
                    name: "Tapes".into(),
                    tier_id: 4,
                    capacity: 999_999_999_999.0,
                    access_latency: 1_000_000.0,
                    description: "Cold storage - tape archive".into(),
                },
            ],
        }
    }
}

// ============================================================================
// Cache-Fraction Scaling
// ============================================================================

/// Cache capacity summary for logging and JSON results
#[derive(Debug, Clone)]
pub struct CacheCapacityInfo {
    /// Total dataset size in bytes (sum of unique blob sizes)
    pub dataset_size_bytes: f64,
    /// Total cache capacity in bytes (cache tiers T0-T2; HDD/tape are fixed backend, excluded)
    pub cache_capacity_bytes: f64,
    /// Actual working set fraction: cache_capacity / dataset_size
    pub working_set_fraction: f64,
    /// The cache_fraction that was applied
    pub cache_fraction: f64,
    /// Final tier capacities (all tiers, including unscaled tape)
    pub tier_capacities: Vec<f64>,
}

impl CacheCapacityInfo {
    /// Build info from tier configs, dataset size, and applied fraction
    pub fn new(tiers: &[TierConfig], dataset_size: f64, cache_fraction: f64) -> Self {
        let cache_capacity_bytes = total_cache_capacity(tiers);
        let working_set_fraction = if dataset_size > 0.0 {
            cache_capacity_bytes / dataset_size
        } else {
            0.0
        };
        Self {
            dataset_size_bytes: dataset_size,
            cache_capacity_bytes,
            working_set_fraction,
            cache_fraction,
            tier_capacities: tiers.iter().map(|t| t.capacity).collect(),
        }
    }
}

/// Validate a cache fraction: must satisfy 0.0 < fraction <= 1.0
pub fn validate_cache_fraction(fraction: f64) -> Result<()> {
    if fraction <= 0.0 || fraction > 1.0 {
        return Err(EnvError::ConfigError {
            message: format!("cache_fraction must be in (0.0, 1.0], got {}", fraction),
        });
    }
    Ok(())
}

/// Total cache capacity: sum of cache tiers 0..NUM_CACHE_TIERS-1 (HDD and
/// tape are fixed backend, excluded). Sums what exists when fewer than
/// NUM_CACHE_TIERS tiers are configured (empty -> 0.0).
pub fn total_cache_capacity(tiers: &[TierConfig]) -> f64 {
    let n = NUM_CACHE_TIERS.min(tiers.len());
    tiers[..n].iter().map(|t| t.capacity).sum()
}

/// Scale tier capacities so that cache tiers T0-T2 sum to `cache_fraction * dataset_size`.
///
/// Rules (locked, do not change):
/// 1. fraction == 1.0 → passthrough clone, NO validation error, no dataset requirement
/// 2. Otherwise validate fraction (0.0, 1.0]
/// 3. dataset_size <= 0.0 (with fraction != 1.0) → Err
/// 4. tiers.len() <= 1 → passthrough clone
/// 5. base = total_cache_capacity(tiers) = T0-T2 sum; base <= 0.0 → Err
/// 6. scale = dataset_size * fraction / base
/// 7. Clone all tiers; multiply capacity by scale for indices 0..NUM_CACHE_TIERS (cache tiers); T3 (HDD) and T4 (tape) UNCHANGED (fixed backend)
pub fn scale_tier_capacities(
    tiers: &[TierConfig],
    dataset_size: f64,
    cache_fraction: f64,
) -> Result<Vec<TierConfig>> {
    // Passthrough when fraction is 1.0 (backward compatible default)
    if cache_fraction == 1.0 {
        return Ok(tiers.to_vec());
    }

    validate_cache_fraction(cache_fraction)?;

    if dataset_size <= 0.0 {
        return Err(EnvError::ConfigError {
            message: format!(
                "dataset_size must be > 0 to scale cache capacities (got {})",
                dataset_size
            ),
        });
    }

    // Single tier: nothing to scale
    if tiers.len() <= 1 {
        return Ok(tiers.to_vec());
    }

    let base = total_cache_capacity(tiers);
    if base <= 0.0 {
        return Err(EnvError::ConfigError {
            message: "cannot scale: sum of cache tier (T0-T2) capacities is 0".to_string(),
        });
    }

    let scale = dataset_size * cache_fraction / base;

    let mut scaled = tiers.to_vec();
    let cache_tier_count = NUM_CACHE_TIERS.min(scaled.len());
    for tier in &mut scaled[..cache_tier_count] {
        tier.capacity *= scale;
    }
    // T3 (HDD) and T4 (tape) intentionally left unchanged (fixed backend)

    Ok(scaled)
}

#[cfg(test)]
mod cache_fraction_tests {
    use super::*;

    /// Helper: build tiers with given capacities (5 tiers by default)
    fn make_tiers(caps: &[f64]) -> Vec<TierConfig> {
        caps.iter()
            .enumerate()
            .map(|(i, &cap)| TierConfig {
                name: format!("Tier{}", i),
                tier_id: i as u32,
                capacity: cap,
                access_latency: 10.0_f32.powi(i as i32),
                description: String::new(),
            })
            .collect()
    }

    #[test]
    fn test_scale_exact_values() {
        // tiers [100, 10, 1000, 50, 999999999999], dataset 2000, fraction 0.5
        // base = T0+T1+T2 = 100+10+1000 = 1110 (T3's 50 EXCLUDED: HDD is backend)
        // target = 2000*0.5 = 1000, scale = 1000/1110 = 100/111 = 0.900900900...
        // T0 = 100 * 100/111  = 10000/111  = 90.090090...
        // T1 = 10  * 100/111  = 1000/111   = 9.009009...
        // T2 = 1000* 100/111  = 100000/111 = 900.900900...
        let tiers = make_tiers(&[100.0, 10.0, 1000.0, 50.0, 999_999_999_999.0]);
        let scaled = scale_tier_capacities(&tiers, 2000.0, 0.5).unwrap();

        assert!((scaled[0].capacity - 90.090_090).abs() < 1e-3);
        assert!((scaled[1].capacity - 9.009_009).abs() < 1e-3);
        assert!((scaled[2].capacity - 900.900_901).abs() < 1e-3);
        // HDD exactly unchanged — backend is never scaled
        assert_eq!(scaled[3].capacity, 50.0);
        // Tape exactly unchanged
        assert_eq!(scaled[4].capacity, 999_999_999_999.0);

        // Scaled cache tiers T0..T2 sum to target (fraction * dataset)
        let sum: f64 = scaled[..3].iter().map(|t| t.capacity).sum();
        assert!((sum - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn test_fraction_one_passthrough() {
        let tiers = make_tiers(&[100.0, 10.0, 1000.0, 50.0, 999.0]);
        let scaled = scale_tier_capacities(&tiers, 0.0, 1.0).unwrap();
        assert_eq!(scaled.len(), tiers.len());
        for (orig, new) in tiers.iter().zip(scaled.iter()) {
            assert_eq!(orig.capacity, new.capacity);
        }
    }

    #[test]
    fn test_invalid_fractions_rejected() {
        let tiers = make_tiers(&[100.0, 10.0, 1000.0, 50.0, 999.0]);
        assert!(scale_tier_capacities(&tiers, 2000.0, 0.0).is_err());
        assert!(scale_tier_capacities(&tiers, 2000.0, 1.5).is_err());
        assert!(scale_tier_capacities(&tiers, 2000.0, -0.1).is_err());
    }

    #[test]
    fn test_validate_cache_fraction_bounds() {
        assert!(validate_cache_fraction(0.5).is_ok());
        assert!(validate_cache_fraction(1.0).is_ok());
        assert!(validate_cache_fraction(0.0).is_err());
        assert!(validate_cache_fraction(-1.0).is_err());
        assert!(validate_cache_fraction(1.0001).is_err());
    }

    #[test]
    fn test_zero_dataset_with_fraction_errors() {
        let tiers = make_tiers(&[100.0, 10.0, 1000.0, 50.0, 999.0]);
        // fraction 1.0 + zero dataset → Ok (passthrough)
        assert!(scale_tier_capacities(&tiers, 0.0, 1.0).is_ok());
        // fraction 0.5 + zero dataset → Err
        assert!(scale_tier_capacities(&tiers, 0.0, 0.5).is_err());
    }

    #[test]
    fn test_zero_base_capacity_errors() {
        // All cache tiers zero capacity, fraction != 1.0 → Err (division guard)
        let tiers = make_tiers(&[0.0, 0.0, 0.0, 0.0, 999.0]);
        assert!(scale_tier_capacities(&tiers, 2000.0, 0.5).is_err());
        // T3's capacity must NOT rescue base: HDD is excluded from the scaled set
        let tiers = make_tiers(&[0.0, 0.0, 0.0, 50.0, 999.0]);
        assert!(scale_tier_capacities(&tiers, 2000.0, 0.5).is_err());
    }

    #[test]
    fn test_single_tier_passthrough() {
        let tiers = make_tiers(&[123.0]);
        let scaled = scale_tier_capacities(&tiers, 2000.0, 0.5).unwrap();
        assert_eq!(scaled.len(), 1);
        assert_eq!(scaled[0].capacity, 123.0);
    }

    #[test]
    fn test_total_cache_capacity() {
        let tiers = make_tiers(&[100.0, 10.0, 1000.0, 50.0, 999.0]);
        // 100+10+1000; T3=50 excluded (HDD is backend)
        assert_eq!(total_cache_capacity(&tiers), 1110.0);
        // Fewer than NUM_CACHE_TIERS tiers: sum what exists
        let single = make_tiers(&[42.0]);
        assert_eq!(total_cache_capacity(&single), 42.0);
        let two = make_tiers(&[10.0, 20.0]);
        assert_eq!(total_cache_capacity(&two), 30.0);
        // 4th tier (HDD-sized) excluded even when present
        let four = make_tiers(&[10.0, 20.0, 30.0, 40.0]);
        assert_eq!(total_cache_capacity(&four), 60.0);
    }

    #[test]
    fn test_cache_capacity_info_fields() {
        let tiers = make_tiers(&[100.0, 10.0, 1000.0, 50.0, 999.0]);
        let info = CacheCapacityInfo::new(&tiers, 2000.0, 0.5);
        assert_eq!(info.dataset_size_bytes, 2000.0);
        // T0-T2 only: 100+10+1000 = 1110 (T3's 50 excluded)
        assert_eq!(info.cache_capacity_bytes, 1110.0);
        // 1110/2000 = 0.555
        assert!((info.working_set_fraction - 0.555).abs() < 1e-9);
        assert_eq!(info.cache_fraction, 0.5);
        assert_eq!(info.tier_capacities.len(), 5);
    }
}
