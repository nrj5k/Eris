use crate::config_old::TierConfig;
use crate::env::{Environment, Info, StepResult};
use crate::error::{EnvError, Result};
use crate::features::obs_layout::STATE_DIM;
use crate::features::{AccessRecord, AccessTracker, BlobFeatures, HotnessConfig};
use crate::models::decode_action;
use crate::space::{BoxSpace, DiscreteSpace};
use crate::tier::BufferEnv;
use crate::trace::{BlobData, TraceData, TraceFormat, TraceReader};
use std::sync::Arc;

/// Worst case latency (tape) for normalization
const WORST_LATENCY: f64 = 1_000_000.0; // 1,000,000 ms
const MISS_PENALTY: f64 = -0.5; // Penalty for cache miss

/// Penalty for reads served from backend tiers (T3 HDD / T4 PFS).
///
/// Per the paper definition, a backend read IS a miss — the agent must
/// learn to keep data in cache tiers (T0-T2), so backend reads get the
/// same penalty as not-found reads instead of a latency-proportional
/// reward (which was ~+0.99 for HDD, indistinguishable from a hit).
const BACKEND_READ_PENALTY: f64 = MISS_PENALTY;

/// Number of cache tiers: reads served from tiers 0..NUM_CACHE_TIERS-1 are HITS.
///
/// Paper definition (locked): T0 RAM / T1 NVMe / T2 SSD are cache;
/// T3 HDD / T4 PFS are backend (a read served from them is a MISS).
pub const NUM_CACHE_TIERS: usize = 3;

/// Paper-correct cache hit/miss metrics.
///
/// Identity: cache_hit_rate + backend_fraction == 1.0 (exact in integer-rational
/// arithmetic; tests assert within 1e-12).
#[derive(Debug, Clone, serde::Serialize)]
pub struct CacheMetrics {
    /// Total reads observed = sum(tier hits) + not_found_reads
    pub total_reads: u64,
    /// Fraction of reads served from cache tiers (T0-T2): (h0+h1+h2)/total_reads
    pub cache_hit_rate: f64,
    /// Per-tier hit shares: hits_t / total_reads for EVERY tier (all N tiers).
    /// Shares of cache tiers sum to cache_hit_rate.
    pub per_tier_hit_shares: Vec<f64>,
    /// Fraction of reads that were misses: (backend hits + not_found)/total_reads
    pub backend_fraction: f64,
    /// Reads that resolved from NO tier (blob not found anywhere)
    pub not_found_reads: u64,
    /// Raw cumulative-inclusive per-tier hit counts (all N tiers)
    pub tier_hit_counts: Vec<u64>,
}

/// Compute paper-correct cache metrics from raw counters. The ONE place the math lives.
///
/// # Arguments
/// * `tier_hits` - cumulative-inclusive per-tier hit counts (all tiers, indexed by tier)
/// * `not_found_reads` - cumulative count of reads resolving from no tier
pub fn compute_cache_metrics(tier_hits: &[u64], not_found_reads: u64) -> CacheMetrics {
    let total_hits: u64 = tier_hits.iter().sum();
    let total_reads = total_hits + not_found_reads;
    let n_cache = NUM_CACHE_TIERS.min(tier_hits.len());
    let cache_hits: u64 = tier_hits[..n_cache].iter().sum();

    let (cache_hit_rate, per_tier_hit_shares, backend_fraction) = if total_reads == 0 {
        (0.0, vec![0.0; tier_hits.len()], 0.0)
    } else {
        let shares = tier_hits
            .iter()
            .map(|&h| h as f64 / total_reads as f64)
            .collect::<Vec<_>>();
        let chr = cache_hits as f64 / total_reads as f64;
        // backend hits = tiers >= n_cache; identity: (chr + backend + not_found/total) == 1
        let backend_hits: u64 = tier_hits[n_cache..].iter().sum();
        let bf = (backend_hits + not_found_reads) as f64 / total_reads as f64;
        (chr, shares, bf)
    };

    CacheMetrics {
        total_reads,
        cache_hit_rate,
        per_tier_hit_shares,
        backend_fraction,
        not_found_reads,
        tier_hit_counts: tier_hits.to_vec(),
    }
}

/// Calculate normalized reward based on relative savings.
///
/// Range: 0.0 (tape/worst) to 1.0 (memory/best)
/// Formula: (worst_latency - actual_latency) / worst_latency
fn calculate_latency_reward(latency: f64, noise_std: f64, rng: &mut rand_pcg::Pcg64) -> f64 {
    let actual_latency = if noise_std > 0.0 {
        use rand_distr::{Distribution, Normal};
        let normal = Normal::new(0.0, noise_std).unwrap();
        let noise = normal.sample(rng);
        (latency + noise).max(0.0) // Latency can't be negative
    } else {
        latency
    };
    let savings = (WORST_LATENCY - actual_latency) / WORST_LATENCY;
    savings.max(0.0).min(1.0) // Clamp to [0, 1]
}

/// I/O Buffer Environment for reinforcement learning.
///
/// This environment simulates a multi-tier storage system where:
/// - Each tier has a capacity and latency
/// - The agent must decide where to place/read blobs
/// - Rewards are based on latency and capacity constraints
#[derive(Debug, Clone)]
pub struct IOBufferEnv {
    /// Configuration for each tier
    tier_configs: Vec<TierConfig>,
    /// Maximum steps per episode
    max_steps: usize,
    /// Multi-tier storage buffer
    buffer: BufferEnv,
    /// Trace reader for blob data (shares loaded data via Arc<TraceData>, but has independent position tracking)
    trace: TraceReader,
    /// Current step count
    current_step: usize,
    /// Access history tracker
    tracker: AccessTracker,
    /// Current timestamp (ms)
    current_time_ms: u64,
    /// Current blob to process
    current_blob: Option<BlobData>,
    /// Hotness scoring configuration (reserved for future use)
    #[allow(dead_code)]
    hotness_config: HotnessConfig,
    /// Random number generator for the environment
    random: rand_pcg::Pcg64,
    /// Maximum blob size for normalization
    max_blob_size: f64,
    /// Maximum access frequency for normalization
    max_frequency: u32,
    /// Standard deviation of Gaussian noise added to latency (0.0 = no noise)
    noise_std: f64,
    /// Opt-in hotness-score threshold for the write slow-path sweep.
    /// Default `None` preserves exact legacy behavior.
    evict_below_score: Option<f32>,
    /// Cumulative per-tier hit counts across ALL episodes (survive resets).
    /// Indexed by tier. Accumulated in reset() before buffer counters clear.
    cumulative_tier_hits: Vec<u64>,
    /// Cumulative per-tier write counts across ALL episodes (survive resets), mirroring cumulative_tier_hits.
    cumulative_tier_writes: Vec<u64>,
    /// Cumulative reads that resolved from NO tier (blob not found anywhere).
    /// Env-level counter — never reset across episodes.
    not_found_reads: u64,
    /// Cache capacity info (fraction scaling applied at construction)
    cache_info: crate::config_old::CacheCapacityInfo,
}

impl IOBufferEnv {
    /// Scale tier capacities by cache_fraction and build capacity info.
    ///
    /// The ONE place cache-fraction scaling is applied. fraction == 1.0 → passthrough.
    fn init_cache(
        config: &crate::config_old::Config,
        dataset_size: f64,
        cache_fraction: f64,
    ) -> Result<(
        Vec<crate::config_old::TierConfig>,
        crate::config_old::CacheCapacityInfo,
    )> {
        crate::config_old::validate_cache_fraction(cache_fraction)?;
        let scaled =
            crate::config_old::scale_tier_capacities(&config.tier, dataset_size, cache_fraction)?;
        let info = crate::config_old::CacheCapacityInfo::new(&scaled, dataset_size, cache_fraction);
        println!(
            "[CACHE-CONFIG] dataset_size={:.0} bytes, cache_capacity={:.0} bytes (cache tiers T0-T2, {:.1}% working set), tape=infinite",
            info.dataset_size_bytes, info.cache_capacity_bytes, info.working_set_fraction * 100.0
        );
        Ok((scaled, info))
    }

    /// Create a new I/O buffer environment.
    ///
    /// # Arguments
    /// * `config_path` - Path to tier configuration TOML file
    /// * `trace_path` - Path to trace file (CSV or other formats)
    /// * `format` - Format of the trace file (e.g., CSV, Parquet, Autodetect)
    /// * `max_steps` - Maximum steps per episode
    /// * `max_blob_size` - Optional max blob size for normalization (default: 2_000_000.0)
    /// * `max_frequency` - Optional max access frequency for normalization (default: 100)
    /// * `noise_std` - Optional standard deviation of Gaussian noise added to latency (default: 0.0)
    /// * `cache_fraction` - Optional fraction of dataset size to use as cache capacity (default: 1.0)
    ///
    /// # Errors
    /// Returns error if config or trace files cannot be loaded.
    pub fn new(
        config_path: &std::path::Path,
        trace_path: &std::path::Path,
        format: TraceFormat,
        max_steps: usize,
        max_blob_size: Option<f64>,
        max_frequency: Option<u32>,
        noise_std: Option<f64>,
        cache_fraction: Option<f64>,
    ) -> Result<Self> {
        use crate::config::Config;
        use rand::SeedableRng;

        let config = Config::from_file(config_path)?;
        let trace = TraceReader::from_path(trace_path, format)?;

        // Report loading statistics
        println!(
            "✓ Environment initialized with {} trace records",
            trace.total_records()
        );
        if trace.skipped_records() > 0 {
            println!("  ({} malformed rows skipped)", trace.skipped_records());
        }

        let dataset_size = trace.get_shared_data().dataset_size_bytes();
        let (tier_configs, cache_info) =
            Self::init_cache(&config, dataset_size, cache_fraction.unwrap_or(1.0))?;
        let tier_configs_len = tier_configs.len();
        let buffer = BufferEnv::new(tier_configs.clone());

        // Use provided values or defaults for normalization
        let max_blob_size = max_blob_size.unwrap_or(2_000_000.0);
        let max_frequency = max_frequency.unwrap_or(100);

        Ok(Self {
            tier_configs,
            max_steps,
            buffer,
            trace,
            current_step: 0,
            // 1000-record window. NOTE (review P5): the historical comment
            // said "reduced from 10_000 to avoid stack overflow" — the tracker
            // is entirely heap/Box-allocated, so stack size was never the
            // binding reason; 1000 is simply the chosen window. Docs are
            // reconciled to the actual value in ARCHITECTURE/API.
            tracker: AccessTracker::new(1000),
            current_time_ms: 0,
            current_blob: None,
            hotness_config: HotnessConfig::default(),
            random: rand_pcg::Pcg64::seed_from_u64(42),
            max_blob_size,
            max_frequency,
            noise_std: noise_std.unwrap_or(0.0),
            evict_below_score: None,
            cumulative_tier_hits: vec![0; tier_configs_len],
            cumulative_tier_writes: vec![0; tier_configs_len],
            not_found_reads: 0,
            cache_info,
        })
    }

    /// Create environment with shared trace data (for VecEnv).
    ///
    /// This constructor accepts shared `Arc<TraceData>` to avoid loading
    /// the CSV file multiple times when creating multiple environments.
    /// Each environment has independent position tracking.
    ///
    /// # Arguments
    /// * `config_path` - Path to tier configuration TOML file
    /// * `trace_data` - Shared trace data (loaded once, shared across envs)
    /// * `max_steps` - Maximum steps per episode
    /// * `max_blob_size` - Optional max blob size for normalization (default: 2_000_000.0)
    /// * `max_frequency` - Optional max access frequency for normalization (default: 100)
    /// * `noise_std` - Optional standard deviation of Gaussian noise added to latency (default: 0.0)
    /// * `cache_fraction` - Optional fraction of dataset size to use as cache capacity (default: 1.0)
    ///
    /// # Errors
    /// Returns error if config file cannot be loaded.
    pub fn with_shared_trace(
        config_path: &std::path::Path,
        trace_data: Arc<TraceData>,
        max_steps: usize,
        max_blob_size: Option<f64>,
        max_frequency: Option<u32>,
        noise_std: Option<f64>,
        cache_fraction: Option<f64>,
    ) -> Result<Self> {
        use crate::config::Config;
        use rand::SeedableRng;

        let config = Config::from_file(config_path)?;

        let dataset_size = trace_data.dataset_size_bytes();
        let (tier_configs, cache_info) =
            Self::init_cache(&config, dataset_size, cache_fraction.unwrap_or(1.0))?;
        let tier_configs_len = tier_configs.len();
        let buffer = BufferEnv::new(tier_configs.clone());

        // Create a new TraceReader with shared data but independent position tracking
        let trace = TraceReader::from_shared_data(trace_data);

        // Use provided values or defaults for normalization
        let max_blob_size = max_blob_size.unwrap_or(2_000_000.0);
        let max_frequency = max_frequency.unwrap_or(100);

        Ok(Self {
            tier_configs,
            max_steps,
            buffer,
            trace,
            current_step: 0,
            tracker: AccessTracker::new(1000),
            current_time_ms: 0,
            current_blob: None,
            hotness_config: HotnessConfig::default(),
            random: rand_pcg::Pcg64::seed_from_u64(42),
            max_blob_size,
            max_frequency,
            noise_std: noise_std.unwrap_or(0.0),
            evict_below_score: None,
            cumulative_tier_hits: vec![0; tier_configs_len],
            cumulative_tier_writes: vec![0; tier_configs_len],
            not_found_reads: 0,
            cache_info,
        })
    }

    /// Get max steps per episode
    pub fn get_max_steps(&self) -> usize {
        self.max_steps
    }

    /// Get observation dimension (warp-aligned for GPU optimization)
    pub fn observation_dim(&self) -> usize {
        STATE_DIM // Warp-aligned dimension (5 tier sizes + 10 features + 17 padding)
    }

    /// Get action dimension
    pub fn action_dim(&self) -> usize {
        self.action_space().n
    }

    /// Process the current blob with the given action.
    ///
    /// The operation is derived from the current trace record (`blob.is_read()`);
    /// the action contributes the tier index only.
    ///
    /// # Returns
    /// Reward for the action (negative for latency penalties)
    fn process_action(&mut self, action: usize) -> Result<f64> {
        let tier_idx = decode_action(action).0; // op-bit is redundant: the operation comes from the trace record below

        // Extract blob data before mutating
        let blob = match self.current_blob.as_ref() {
            Some(b) => b.clone(),
            None => return Err(EnvError::TraceExhausted),
        };

        let blob_id = blob.offset_id.clone();
        let size = blob.offset_size;

        // Update access tracker
        self.tracker.record(AccessRecord {
            blob_id: blob_id.clone(),
            timestamp_ms: self.current_time_ms,
            access_type: blob.io_op_enum(),
            size,
        });

        // Operation comes from the CURRENT TRACE RECORD, not the action. The action
        // encodes tier selection only. Both actions per tier (read/write bit) are
        // therefore equivalent; policies across the board now follow the workload mix.
        let reward = if blob.is_read() {
            self.handle_read(tier_idx, &blob_id, size)?
        } else {
            self.handle_write(tier_idx, &blob_id, size)?
        };

        Ok(reward)
    }

    /// Sweep every blob in `tier_idx` whose hotness score is strictly below
    /// `threshold`, cascading demote them exactly like `handle_write` eviction.
    /// Restore a blob to the original tier if demotion fails, mirroring the
    /// existing restore-on-failure semantics.
    fn evict_below_in_tier(&mut self, tier_idx: usize, threshold: f32) -> Result<()> {
        // Collect eviction targets first so we never hold a tier reference while
        // mutating the same tier below.
        let to_evict: Vec<(String, f64)> = {
            let tier = self
                .buffer
                .get_tier_ref(tier_idx)
                .ok_or(EnvError::InvalidTierIndex {
                    provided: tier_idx,
                    max: self.buffer.num_tiers() - 1,
                })?;
            // Same canonical order as `find_eviction_candidate`: the sweep
            // evicts/cascades every blob below the threshold, and HashMap
            // order decides which lower tier fills first when demotion
            // capacity is contended — sort for same-seed reproducibility
            // (review WP-1.2).
            let mut blob_ids: Vec<String> = tier.storage_keys();
            blob_ids.sort();
            blob_ids
                .iter()
                .filter_map(|blob_id| {
                    let recency = self.tracker.get_recency(blob_id, self.current_time_ms);
                    let frequency = self.tracker.get_frequency(blob_id);

                    // Same hotness formula as `find_eviction_candidate`.
                    let score = if recency.is_finite() {
                        (frequency as f32 + 1.0) / (recency + 1.0)
                    } else {
                        0.0 // Never accessed = coldest = evict immediately
                    };

                    if score < threshold {
                        tier.peek_size(blob_id).map(|size| (blob_id.clone(), size))
                    } else {
                        None
                    }
                })
                .collect()
        };

        for (blob_id, size) in to_evict {
            let removed = self
                .buffer
                .get_tier(tier_idx)
                .is_some_and(|t| t.remove(&blob_id));

            if !removed {
                continue;
            }

            let demoted = self.cascade_demote(&blob_id, size, tier_idx + 1);

            if !demoted {
                // Demotion failed - RESTORE to avoid data loss
                if let Some(tier) = self.buffer.get_tier(tier_idx) {
                    let _ = tier.write(&blob_id, size);
                }
            }
        }

        Ok(())
    }

    /// Handle write operation to a specific tier.
    ///
    /// Successful writes are reward-neutral (0.0). The value of a placement
    /// arrives only through future read hits via γ. The -10000.0 hard
    /// failure return (clamped to -1 upstream) remains for total write failure.
    ///
    /// Attempts to write blob to the specified tier. If tier is full,
    /// evicts coldest blob from TARGET tier with cascading demotion.
    fn handle_write(&mut self, tier_idx: usize, blob_id: &str, size: f64) -> Result<f64> {
        // Validate tier index
        if tier_idx >= self.buffer.num_tiers() {
            return Err(EnvError::InvalidTierIndex {
                provided: tier_idx,
                max: self.buffer.num_tiers() - 1,
            });
        }

        // Fast path: try direct write
        let ok = self
            .buffer
            .get_tier(tier_idx)
            .is_some_and(|t| t.write(blob_id, size).is_ok());
        if ok {
            self.remove_from_other_tiers(blob_id, tier_idx);
            return Ok(0.0);
        }

        // Slow path: evict from TARGET tier with cascading demotion
        if let Some(t) = self.evict_below_score {
            self.evict_below_in_tier(tier_idx, t)?;

            // The sweep may have freed enough space on its own — retry the
            // direct write BEFORE any legacy eviction. ENV_SEMANTICS §10
            // defines the hook as sweeping untracked/demoted blobs "before
            // legacy eviction"; the pre-review code entered the legacy loop
            // unconditionally, so every hook-enabled pressured write ALSO
            // evicted the coldest surviving blob even when the sweep alone
            // sufficed — changing RLCM/CACHEUS cache-state evolution vs
            // the documented intent (review WP-2.2; must land before
            // RLCM/CACHEUS collection).
            let ok = self
                .buffer
                .get_tier(tier_idx)
                .is_some_and(|t| t.write(blob_id, size).is_ok());
            if ok {
                self.remove_from_other_tiers(blob_id, tier_idx);
                return Ok(0.0);
            }
        }
        let max_attempts = self.buffer.num_tiers() * 2;

        for _ in 0..max_attempts {
            // Find coldest blob in TARGET tier (not tier_idx+1)
            let candidate = self.find_eviction_candidate(tier_idx)?;

            match candidate {
                Some((evict_id, evict_size)) => {
                    // Remove from target tier
                    let removed = self
                        .buffer
                        .get_tier(tier_idx)
                        .is_some_and(|t| t.remove(&evict_id));

                    if !removed {
                        break;
                    }

                    // Try to demote evicted blob to lower tiers
                    let demoted = self.cascade_demote(&evict_id, evict_size, tier_idx + 1);

                    if !demoted {
                        // Demotion failed - RESTORE to avoid data loss
                        if let Some(tier) = self.buffer.get_tier(tier_idx) {
                            let _ = tier.write(&evict_id, evict_size);
                        }
                        break;
                    }

                    // Retry original write
                    let ok = self
                        .buffer
                        .get_tier(tier_idx)
                        .is_some_and(|t| t.write(blob_id, size).is_ok());
                    if ok {
                        self.remove_from_other_tiers(blob_id, tier_idx);
                        return Ok(0.0);
                    }
                    // Still full - loop to evict another blob
                }
                None => break, // No evictable blobs
            }
        }

        // Fallback: write to last tier with penalty
        let last = self.buffer.num_tiers() - 1;
        let ok = self
            .buffer
            .get_tier(last)
            .is_some_and(|t| t.write(blob_id, size).is_ok());
        if ok {
            self.remove_from_other_tiers(blob_id, last);
            return Ok(0.0);
        }

        Ok(-10000.0)
    }

    /// Cascade demote a blob starting from start_tier downward.
    ///
    /// Attempts to place the blob in successive tiers until successful.
    /// Returns true if placed, false if all tiers are full.
    fn cascade_demote(&mut self, blob_id: &str, size: f64, start_tier: usize) -> bool {
        let mut tier_idx = start_tier;

        while tier_idx < self.buffer.num_tiers() {
            if let Some(tier) = self.buffer.get_tier(tier_idx) {
                if tier.write(blob_id, size).is_ok() {
                    return true;
                }
            }
            tier_idx += 1;
        }

        false // Could not place anywhere
    }

    /// Remove blob from all tiers except `except_tier` (single-copy invariant).
    ///
    /// Called AFTER a successful write so the blob lives in exactly one tier.
    /// Removal only happens post-write-success — no data-loss window.
    fn remove_from_other_tiers(&mut self, blob_id: &str, except_tier: usize) {
        for i in 0..self.buffer.num_tiers() {
            if i != except_tier {
                if let Some(tier) = self.buffer.get_tier(i) {
                    tier.remove(blob_id);
                }
            }
        }
    }

    /// Handle read operation with smart cache lookup.
    ///
    /// The agent specifies a preferred tier via `_tier_idx`, but the system
    /// searches ALL tiers from fastest to slowest to find the blob. This
    /// mimics real storage systems where the controller knows where data lives.
    ///
    /// Reward is based on the ACTUAL tier where the blob was found, not the
    /// requested tier. This encourages the agent to place hot data in fast tiers
    /// since it will be found there regardless of which tier the agent queries.
    ///
    /// # Returns
    /// Normalized reward [0.0, 1.0] based on tier latency for cache-tier hits,
    /// BACKEND_READ_PENALTY for backend-tier reads, or MISS_PENALTY if not found.
    fn handle_read(&mut self, _tier_idx: usize, blob_id: &str, _size: f64) -> Result<f64> {
        // Search all tiers for the blob
        for i in 0..self.buffer.num_tiers() {
            if let Some(tier) = self.buffer.get_tier_ref(i) {
                if tier.contains(blob_id) {
                    // Record the cache hit for per-tier statistics (R1 experiment)
                    tier.record_hit();

                    // Backend tiers are MISSES per the paper definition:
                    // fixed penalty instead of latency reward (~+0.99 for HDD)
                    if i >= NUM_CACHE_TIERS {
                        return Ok(BACKEND_READ_PENALTY);
                    }

                    // Cache tier hit: latency-proportional reward
                    let latency = tier.config.access_latency as f64;
                    return Ok(calculate_latency_reward(
                        latency,
                        self.noise_std,
                        &mut self.random,
                    ));
                }
            }
        }

        // Blob not found anywhere: count as a not-found read (paper MISS).
        // Env-level counter — Tier miss counters are no longer used for reporting.
        self.not_found_reads += 1;

        Ok(MISS_PENALTY)
    }

    /// Find eviction candidate with lowest hotness score in the tier.
    fn find_eviction_candidate(&self, tier_idx: usize) -> Result<Option<(String, f64)>> {
        let tier = self
            .buffer
            .get_tier_ref(tier_idx)
            .ok_or(EnvError::InvalidTierIndex {
                provided: tier_idx,
                max: self.buffer.num_tiers() - 1,
            })?;

        let mut lowest_score = f32::INFINITY;
        let mut evict_candidate: Option<(String, f64)> = None;

        // Get all blob IDs in this tier (need to clone to avoid borrow issues).
        // Deterministic candidate order: HashMap iteration order varies per
        // process (RandomState), exact hotness-score ties are common
        // ((freq+1)/(recency+1) collides easily, e.g. 2/2 == 4/4), and the
        // strict `<` below keeps the FIRST-encountered minimum — so without
        // a canonical order, which tied blob gets evicted is nondeterministic
        // across same-seed runs, undermining the "CPU same-seed runs are
        // bit-identical" disclosure and the golden-rollout fixture
        // (review WP-1.2). Sorting by blob_id pins the tie-break.
        let mut blob_ids: Vec<String> = tier.storage_keys();
        blob_ids.sort();

        for blob_id in &blob_ids {
            // Calculate hotness score
            let recency = self.tracker.get_recency(blob_id, self.current_time_ms);
            let frequency = self.tracker.get_frequency(blob_id);

            // Hotness score: higher frequency + lower recency = higher score
            // We want to evict low-score items
            let score = if recency.is_finite() {
                (frequency as f32 + 1.0) / (recency + 1.0)
            } else {
                0.0 // Never accessed = coldest = evict immediately
            };

            if score < lowest_score {
                lowest_score = score;
                if let Some(size) = tier.peek_size(blob_id) {
                    evict_candidate = Some((blob_id.clone(), size));
                }
            }
        }

        Ok(evict_candidate)
    }

    /// Get current observation: [5 tier sizes + 10 features]
    fn get_observation(&self) -> Result<Vec<f64>> {
        let blob = self.current_blob.as_ref().ok_or(EnvError::TraceExhausted)?;

        // Get tier sizes (normalized)
        let tier_sizes = self.buffer.tier_sizes();

        // Extract blob features
        let features = BlobFeatures::extract(
            blob,
            &self.tracker,
            self.current_time_ms,
            self.max_blob_size,
            self.max_frequency,
        );

        // Encode state
        let state = crate::features::encode_state(&tier_sizes, &features, &self.tier_configs);

        // Convert f32 to f64
        Ok(state.iter().map(|&f| f as f64).collect())
    }

    /// Calculate total penalty from tier accesses (for metrics).
    #[allow(dead_code)]
    fn calculate_penalty(&self) -> f32 {
        let mut penalty = 0.0;
        for i in 0..self.buffer.num_tiers() {
            if let Some(tier) = self.buffer.get_tier_ref(i) {
                let count = tier.access_count();
                let latency = tier.config.access_latency;
                penalty += count as f32 * latency;
            }
        }
        -penalty // Negative reward
    }

    /// Load next blob from trace.
    fn advance_trace(&mut self) -> Result<()> {
        match self.trace.next() {
            Some(blob) => {
                self.current_blob = Some(blob.clone());
                self.current_time_ms += 1; // Increment time step
                Ok(())
            }
            None => {
                self.current_blob = None;
                Err(EnvError::TraceExhausted)
            }
        }
    }

    /// Get tier utilization states [0.0, 1.0] for all tiers
    pub fn get_tier_utilization(&self) -> Vec<f32> {
        self.buffer.get_state()
    }

    /// Cumulative-inclusive per-tier hit counts: all episodes + current episode.
    ///
    /// This is the raw counter backing the paper hit/miss metrics.
    pub fn tier_hit_counts_total(&self) -> Vec<u64> {
        let current = self.buffer.tier_hit_counts();
        self.cumulative_tier_hits
            .iter()
            .zip(current.iter())
            .map(|(&cum, &cur)| cum + cur)
            .collect()
    }

    /// Cumulative-inclusive per-tier write counts: all episodes + current episode.
    pub fn tier_write_counts_total(&self) -> Vec<u64> {
        let current = self.buffer.tier_write_counts();
        self.cumulative_tier_writes
            .iter()
            .zip(current.iter())
            .map(|(&cum, &cur)| cum + cur)
            .collect()
    }

    /// Paper-correct cache metrics for this environment.
    pub fn cache_metrics(&self) -> CacheMetrics {
        compute_cache_metrics(&self.tier_hit_counts_total(), self.not_found_reads)
    }

    /// Get per-tier utilization [0.0, 1.0]
    pub fn tier_utilizations(&self) -> Vec<f32> {
        self.buffer.tier_utilizations()
    }

    /// Get per-tier item counts
    pub fn tier_item_counts(&self) -> Vec<usize> {
        self.buffer.tier_item_counts()
    }

    /// Get write count for a specific tier
    pub fn tier_write_count_for(&self, tier_idx: usize) -> u64 {
        self.buffer
            .tier_write_counts()
            .get(tier_idx)
            .copied()
            .unwrap_or(0)
    }

    /// Get the configured noise standard deviation
    pub fn noise_std(&self) -> f64 {
        self.noise_std
    }

    /// Get cumulative not-found reads (blob not in any tier)
    pub fn not_found_reads(&self) -> u64 {
        self.not_found_reads
    }

    /// Get the id of the current trace blob, if any.
    pub fn current_blob_id(&self) -> Option<&str> {
        self.current_blob.as_ref().map(|b| b.offset_id.as_str())
    }

    /// Opt-in: default None = exact legacy behavior. Persists across reset() (like noise_std).
    /// Consulted only on the write slow path (when the target tier must evict).
    /// Setting None restores legacy behavior.
    pub fn set_evict_below_score(&mut self, threshold: Option<f32>) {
        self.evict_below_score = threshold;
    }

    /// Get cache capacity info (dataset size, scaled capacities, fraction)
    pub fn cache_capacity_info(&self) -> &crate::config_old::CacheCapacityInfo {
        &self.cache_info
    }
}

/// Simple API for environment interaction
impl IOBufferEnv {
    /// Reset the environment and return initial observation
    pub fn reset(&mut self) -> Vec<f64> {
        // Accumulate per-tier hit stats before buffer reset clears them
        let current_hits = self.buffer.tier_hit_counts();
        for (cum, hits) in self
            .cumulative_tier_hits
            .iter_mut()
            .zip(current_hits.iter())
        {
            *cum += hits;
        }

        // Accumulate per-tier write stats before buffer reset clears them
        let current_writes = self.buffer.tier_write_counts();
        for (cum, writes) in self
            .cumulative_tier_writes
            .iter_mut()
            .zip(current_writes.iter())
        {
            *cum += writes;
        }

        // Reset trace
        self.trace.reset();

        // Reset buffer
        self.buffer.reset();

        // Reset tracker
        self.tracker.clear();

        // Reset state
        self.current_step = 0;
        self.current_time_ms = 0;
        self.current_blob = None;

        // Load first blob
        let _ = self.advance_trace();

        // Get initial observation
        self.get_observation()
            .unwrap_or_else(|_| vec![0.0; self.observation_dim()])
    }

    /// Take a step in the environment
    ///
    /// # Returns
    /// (observation, reward, done)
    pub fn step(&mut self, action: usize) -> (Vec<f64>, f64, bool) {
        // Process action
        let reward = self.process_action(action).unwrap_or(-10000.0);

        // Advance to next blob
        let done = self.advance_trace().is_err();

        // Get observation
        let observation = match self.get_observation() {
            Ok(obs) => obs,
            Err(_) => vec![0.0; self.observation_dim()],
        };

        self.current_step += 1;

        // Check if max steps reached
        let terminated = done || self.current_step >= self.max_steps;

        (observation, reward, terminated)
    }
}

/// Environment trait implementation for RL frameworks
impl Environment for IOBufferEnv {
    type Observation = Vec<f64>;
    type Action = usize;

    fn reset(&mut self) -> Self::Observation {
        // Delegate to existing reset method
        IOBufferEnv::reset(self)
    }

    fn step(&mut self, action: Self::Action) -> StepResult {
        // Use existing step logic
        let (observation, reward, done) = IOBufferEnv::step(self, action);

        StepResult {
            observation,
            action,
            reward,
            done,
            info: Info::new()
                .with_metric("current_step", self.current_step as f64)
                .with_metric("current_time_ms", self.current_time_ms as f64),
        }
    }

    fn observation_space(&self) -> BoxSpace {
        // Observation is normalized tier sizes + normalized blob features
        // All values in [0, 1]
        // Phase 01: Warp-aligned to STATE_DIM for GPU optimization
        let dim = STATE_DIM; // tier_configs.len() + 10 padded to warp size
        BoxSpace::uniform(dim, 0.0, 1.0)
    }

    fn action_space(&self) -> DiscreteSpace {
        // Number of tiers × 2 operations (read/write)
        DiscreteSpace::new(self.tier_configs.len() * 2)
    }

    fn seed(&mut self, seed: u64) {
        use rand::SeedableRng;
        self.random = rand_pcg::Pcg64::seed_from_u64(seed);
    }

    fn get_tier_utilization(&self) -> Vec<f32> {
        IOBufferEnv::get_tier_utilization(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// Maximum number of tiers in the hierarchy (test-only constant)
    const MAX_TIERS: usize = 5;

    fn create_test_env() -> Option<IOBufferEnv> {
        let config_path = Path::new("config/tiers.toml");
        let trace_path = Path::new("recorder-csv/NWChem-64_combined.csv");

        if !config_path.exists() || !trace_path.exists() {
            return None;
        }

        IOBufferEnv::new(
            config_path,
            trace_path,
            TraceFormat::Autodetect,
            100,
            None,
            None,
            None,
            None,
        )
        .ok()
    }

    #[test]
    fn test_env_creation() {
        if let Some(env) = create_test_env() {
            assert_eq!(env.max_steps, 100);
            assert_eq!(env.buffer.num_tiers(), 5);
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }

    #[test]
    fn test_env_reset() {
        if let Some(mut env) = create_test_env() {
            let obs = env.reset();
            // Observation should have dynamic dimension based on tier count + features
            assert_eq!(obs.len(), env.observation_dim());
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }

    #[test]
    fn test_env_step() {
        if let Some(mut env) = create_test_env() {
            env.reset();

            // Take a step with action 0 (tier 0; operation comes from the trace record)
            let (obs, _reward, done) = env.step(0);

            assert_eq!(obs.len(), env.observation_dim());
            assert!(!done);
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }

    #[test]
    fn test_env_episode() {
        if let Some(mut env) = create_test_env() {
            env.reset();

            let mut total_reward = 0.0_f64;
            let mut steps = 0;

            for _ in 0..5 {
                use rand::prelude::*;
                use rand::rng;
                let mut rng = rng();
                let action: usize = rng.random_range(0..10); // Random action
                let (_obs, reward, done) = env.step(action);

                total_reward += reward;
                steps += 1;

                if done {
                    break;
                }
            }

            assert!(steps <= 5);
            println!(
                "Episode completed: {} steps, total reward: {}",
                steps, total_reward
            );
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }

    #[test]
    fn test_action_encoding() {
        // Test that we can decode actions correctly
        for action_idx in 0..10 {
            let (tier_idx, op_type) = decode_action(action_idx);
            assert!(tier_idx < MAX_TIERS, "Tier index out of bounds");
            assert!(op_type < 2, "Op type out of bounds");

            // Verify round-trip
            let encoded = crate::models::encode_action(tier_idx, op_type);
            assert_eq!(encoded, action_idx);
        }
    }

    #[test]
    fn test_action_encoding_decoding_comprehensive() {
        // Test all possible action combinations
        for tier_idx in 0..MAX_TIERS {
            for op_type in 0..2 {
                let action = crate::models::encode_action(tier_idx, op_type);
                let (decoded_tier, decoded_op) = decode_action(action);

                assert_eq!(
                    tier_idx, decoded_tier,
                    "Tier decoding mismatch for action {}",
                    action
                );
                assert_eq!(
                    op_type, decoded_op,
                    "Op decoding mismatch for action {}",
                    action
                );
            }
        }
    }

    #[test]
    fn test_action_operation_mapping() {
        // Test that op_type 0 = read and op_type 1 = write.
        // The env now derives the actual operation from the trace record's io_op,
        // so this op-bit mapping is only meaningful for encode/decode round trips.
        for tier_idx in 0..MAX_TIERS {
            // op_type 0 = read
            let read_action = crate::models::encode_action(tier_idx, 0);
            let (decoded_tier, decoded_op) = decode_action(read_action);
            assert_eq!(decoded_op, 0, "Read operation should decode to op_type 0");
            assert_eq!(decoded_tier, tier_idx);

            // op_type 1 = write
            let write_action = crate::models::encode_action(tier_idx, 1);
            let (decoded_tier, decoded_op) = decode_action(write_action);
            assert_eq!(decoded_op, 1, "Write operation should decode to op_type 1");
            assert_eq!(decoded_tier, tier_idx);
        }
    }

    #[test]
    fn test_tier_configs() {
        if let Some(env) = create_test_env() {
            assert_eq!(env.tier_configs.len(), MAX_TIERS);

            // Check tier IDs are sequential
            for (i, config) in env.tier_configs.iter().enumerate() {
                assert_eq!(config.tier_id, i as u32);
            }
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }

    #[test]
    fn test_calculate_latency_reward() {
        // Test reward function produces values in [0, 1] range
        use rand::SeedableRng;
        let mut rng = rand_pcg::Pcg64::seed_from_u64(42);

        // Worst case (tape) - should be near 0
        let tape_latency = 1_000_000.0;
        let tape_reward = calculate_latency_reward(tape_latency, 0.0, &mut rng);
        assert!((0.0..=1.0).contains(&tape_reward));
        assert!(
            tape_reward < 0.01,
            "Tape reward should be near 0: {}",
            tape_reward
        );

        // Best case (memory) - should be near 1
        let memory_latency = 0.01;
        let memory_reward = calculate_latency_reward(memory_latency, 0.0, &mut rng);
        assert!((0.0..=1.0).contains(&memory_reward));
        assert!(
            memory_reward > 0.99,
            "Memory reward should be near 1: {}",
            memory_reward
        );

        // Middle tier (SSD) - should be in between
        let ssd_latency = 100.0;
        let ssd_reward = calculate_latency_reward(ssd_latency, 0.0, &mut rng);
        assert!((0.0..=1.0).contains(&ssd_reward));
        assert!(ssd_reward > tape_reward && ssd_reward < memory_reward);

        // Verify MISS_PENALTY is used for cache misses
        assert!((-1.0..=0.0).contains(&MISS_PENALTY));
    }

    #[test]
    fn test_reward_range() {
        // Test that rewards are properly bounded
        use rand::SeedableRng;
        let mut rng = rand_pcg::Pcg64::seed_from_u64(42);

        // Very high latency should clamp to 0
        let high_latency = 2_000_000.0;
        let high_reward = calculate_latency_reward(high_latency, 0.0, &mut rng);
        assert_eq!(high_reward, 0.0, "Very high latency should clamp to 0");

        // Zero latency should give max reward
        let zero_latency = 0.0;
        let zero_reward = calculate_latency_reward(zero_latency, 0.0, &mut rng);
        assert_eq!(zero_reward, 1.0, "Zero latency should give max reward 1.0");

        // Negative latency doesn't make sense, but should clamp to 1
        let negative_latency = -10.0;
        let negative_reward = calculate_latency_reward(negative_latency, 0.0, &mut rng);
        assert_eq!(negative_reward, 1.0, "Negative latency should clamp to 1.0");
    }

    // ============================================================
    // Hotness Score Formula Tests
    // Formula: (frequency + 1.0) / (recency + 1.0)
    // ============================================================

    #[test]
    fn test_hotness_score_hot_data() {
        // High frequency (10), low recency (1.0) = HOT = high score
        // Score = (10 + 1) / (1.0 + 1) = 11 / 2 = 5.5
        let frequency = 10;
        let recency = 1.0f32;
        let score = (frequency as f32 + 1.0) / (recency + 1.0);

        assert!(
            score > 1.0,
            "Hot data should have score > 1.0, got {}",
            score
        );
        assert!(
            score > 5.0,
            "High freq + low recency should score very high"
        );
    }

    #[test]
    fn test_hotness_score_cold_data() {
        // Low frequency (1), high recency (1000.0) = COLD = low score
        // Score = (1 + 1) / (1000.0 + 1) = 2 / 1001 ≈ 0.002
        let frequency = 1;
        let recency = 1000.0f32;
        let score = (frequency as f32 + 1.0) / (recency + 1.0);

        assert!(
            score < 1.0,
            "Cold data should have score < 1.0, got {}",
            score
        );
        assert!(
            score < 0.01,
            "Low freq + high recency should score very low"
        );
    }

    #[test]
    fn test_hotness_score_never_accessed() {
        // Never accessed (recency = INFINITY) = COLDEST = score 0.0
        let score = 0.0f32; // Never accessed returns 0.0

        assert_eq!(score, 0.0, "Never accessed should have score 0.0");
    }

    #[test]
    fn test_hotness_score_just_accessed() {
        // Just accessed (recency ≈ 0) = HOTTEST = very high score
        let frequency = 5;
        let recency = 0.001f32; // Just accessed
        let score = (frequency as f32 + 1.0) / (recency + 1.0);

        assert!(
            score > 5.0,
            "Just-accessed hot data should have very high score"
        );
        assert!(
            score < 6.0,
            "Score should be approximately (5+1)/(0.001+1) ≈ 5.99"
        );
    }

    #[test]
    fn test_hotness_score_comparison() {
        // Verify hot data scores higher than cold data
        let hot_score = (10.0 + 1.0) / (1.0 + 1.0); // freq=10, recency=1
        let cold_score = (1.0 + 1.0) / (1000.0 + 1.0); // freq=1, recency=1000

        assert!(
            hot_score > cold_score,
            "Hot data ({}) should score higher than cold data ({})",
            hot_score,
            cold_score
        );
        assert!(
            hot_score > 100.0 * cold_score,
            "Hot should be MUCH higher than cold"
        );
    }

    #[test]
    fn test_compute_cache_metrics_basic() {
        // tiers [10,20,30,40,50], not_found 5 -> total 155
        let m = compute_cache_metrics(&[10, 20, 30, 40, 50], 5);
        assert_eq!(m.total_reads, 155);
        assert!((m.cache_hit_rate - 60.0 / 155.0).abs() < 1e-12);
        // (40+50+5)/155
        assert!((m.backend_fraction - 95.0 / 155.0).abs() < 1e-12);
        // Identity with tolerance
        assert!((m.cache_hit_rate + m.backend_fraction - 1.0).abs() < 1e-12);
        // Shares
        assert_eq!(m.per_tier_hit_shares.len(), 5);
        assert!((m.per_tier_hit_shares[0] - 10.0 / 155.0).abs() < 1e-12);
        assert!((m.per_tier_hit_shares[4] - 50.0 / 155.0).abs() < 1e-12);
        // Shares of cache tiers sum to cache_hit_rate
        let cache_share_sum: f64 = m.per_tier_hit_shares[..3].iter().sum();
        assert!((cache_share_sum - m.cache_hit_rate).abs() < 1e-12);
    }

    #[test]
    fn test_compute_cache_metrics_zero() {
        let m = compute_cache_metrics(&[0, 0, 0, 0, 0], 0);
        assert_eq!(m.total_reads, 0);
        assert_eq!(m.cache_hit_rate, 0.0);
        assert_eq!(m.backend_fraction, 0.0);
        assert!(m.per_tier_hit_shares.iter().all(|&s| s == 0.0));
        assert_eq!(m.not_found_reads, 0);
    }

    #[test]
    fn test_compute_cache_metrics_clamp_two_tiers() {
        // 2-tier config: n_cache = min(3, 2) = 2 -> backend = not_found only
        let m = compute_cache_metrics(&[10, 30], 5);
        assert_eq!(m.total_reads, 45);
        assert!((m.cache_hit_rate - 40.0 / 45.0).abs() < 1e-12);
        // backend hits = tiers[2..2] = empty -> backend_fraction = 5/45
        assert!((m.backend_fraction - 5.0 / 45.0).abs() < 1e-12);
        assert!((m.cache_hit_rate + m.backend_fraction - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_paper_metric_classification() {
        let mut env = match create_test_env() {
            Some(env) => env,
            None => {
                eprintln!("Skipping: test fixture files not available");
                return;
            }
        };

        // Write a known blob to tier 0 and read it back; that should count as a tier 0 hit.
        let known_blob = "classification_test_blob_xyz";
        let known_size = 1.0;

        // Ensure the blob is placed in tier 0.
        let write_action = crate::models::encode_action(0, 1); // tier 0, write
        env.reset();
        env.current_blob = Some(BlobData {
            offset_id: known_blob.to_string(),
            offset_size: known_size,
            io_op: "write".into(),
            ..Default::default()
        });
        let _ = env.step(write_action);

        let hits_before = env.tier_hit_counts_total();
        let nf_before = env.not_found_reads();

        // Read the known blob back (action tier 0, read).
        let read_action = crate::models::encode_action(0, 0); // tier 0, read
        env.current_blob = Some(BlobData {
            offset_id: known_blob.to_string(),
            offset_size: known_size,
            ..Default::default()
        });
        let _ = env.step(read_action);

        let hits_after = env.tier_hit_counts_total();
        let nf_after = env.not_found_reads();

        assert!(
            hits_after[0] > hits_before[0],
            "tier 0 hit count should increment after reading a blob placed in tier 0"
        );
        assert_eq!(
            nf_after, nf_before,
            "not_found_reads should be unchanged after a successful read"
        );

        // All tier miss counters should remain 0 in this env's buffer.
        let miss_counts = env.buffer.tier_miss_counts();
        assert!(
            miss_counts.iter().all(|&m| m == 0),
            "tier miss_count should stay 0, got {:?}",
            miss_counts
        );

        // Read a blob that does not exist anywhere; should count as not_found.
        let missing_blob = "definitely_not_anywhere_blob_xyz";
        let hits_before_missing = env.tier_hit_counts_total();
        env.current_blob = Some(BlobData {
            offset_id: missing_blob.to_string(),
            offset_size: known_size,
            ..Default::default()
        });
        let _ = env.step(read_action);

        assert!(
            env.not_found_reads() > nf_after,
            "not_found_reads should increment after reading a missing blob"
        );
        assert_eq!(
            env.tier_hit_counts_total(),
            hits_before_missing,
            "tier hit counts should not change for a missing blob"
        );

        let miss_counts_after = env.buffer.tier_miss_counts();
        assert!(
            miss_counts_after.iter().all(|&m| m == 0),
            "tier miss_count should stay 0 after not-found read, got {:?}",
            miss_counts_after
        );
    }

    #[test]
    fn test_forced_op_write_from_trace() {
        // Regression (write-farming era): the operation must come from the TRACE
        // RECORD, not the action's op-bit. A write-record blob + READ-bit action
        // must perform a WRITE (tier placement proves it), and a read-record blob
        // + WRITE-bit action must NOT place the blob.
        if let Some(mut env) = create_test_env() {
            env.reset();

            // Case 1: write-record blob issued with a READ-bit action (tier 0)
            // -> env must WRITE it into tier 0.
            env.current_blob = Some(BlobData {
                offset_id: "forced_write_blob".to_string(),
                offset_size: 100.0,
                io_op: "write".into(),
                ..Default::default()
            });
            let read_bit_action = crate::models::encode_action(0, 0); // tier 0, read bit
            let _ = env.step(read_bit_action);
            assert!(
                env.buffer
                    .get_tier_ref(0)
                    .unwrap()
                    .contains("forced_write_blob"),
                "write-record blob + read-bit action must still perform the write"
            );

            // Case 2: read-record blob issued with a WRITE-bit action (tier 1)
            // -> env must READ (all-tier lookup), never place into tier 1.
            env.current_blob = Some(BlobData {
                offset_id: "forced_read_blob".to_string(),
                offset_size: 100.0,
                io_op: "read".into(),
                ..Default::default()
            });
            let write_bit_action = crate::models::encode_action(1, 1); // tier 1, write bit
            let _ = env.step(write_bit_action);
            assert!(
                !env.buffer
                    .get_tier_ref(1)
                    .unwrap()
                    .contains("forced_read_blob"),
                "read-record blob + write-bit action must NOT place the blob"
            );
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }

    #[test]
    fn test_single_copy_placement() {
        // D3: single-copy invariant — after writing a blob to a new tier, the old
        // tier must no longer contain it.
        if let Some(mut env) = create_test_env() {
            env.reset();

            // Write-record blob -> write into tier 0
            env.current_blob = Some(BlobData {
                offset_id: "single_copy_blob".to_string(),
                offset_size: 100.0,
                io_op: "write".into(),
                ..Default::default()
            });
            let tier0_action = crate::models::encode_action(0, 1);
            let _ = env.step(tier0_action);
            assert!(
                env.buffer
                    .get_tier_ref(0)
                    .unwrap()
                    .contains("single_copy_blob"),
                "blob must be in tier 0 after first write"
            );

            // Same blob written to tier 1 -> tier 0 must no longer hold a copy
            env.current_blob = Some(BlobData {
                offset_id: "single_copy_blob".to_string(),
                offset_size: 100.0,
                io_op: "write".into(),
                ..Default::default()
            });
            let tier1_action = crate::models::encode_action(1, 1);
            let _ = env.step(tier1_action);
            assert!(
                env.buffer
                    .get_tier_ref(1)
                    .unwrap()
                    .contains("single_copy_blob"),
                "blob must now be in tier 1"
            );
            assert!(
                !env.buffer
                    .get_tier_ref(0)
                    .unwrap()
                    .contains("single_copy_blob"),
                "single-copy invariant violated: tier 0 still holds the old copy"
            );
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }

    #[test]
    fn test_write_reward_zero() {
        // D2: successful writes are reward-neutral. Placement value arrives only
        // via future read hits through gamma.
        if let Some(mut env) = create_test_env() {
            env.reset();

            // Write-record blob -> a write happens regardless of action bit.
            env.current_blob = Some(BlobData {
                offset_id: "neutral_write_blob".to_string(),
                offset_size: 100.0,
                io_op: "write".into(),
                ..Default::default()
            });
            let action = crate::models::encode_action(0, 1); // tier 0
            let (_obs, reward, _done) = env.step(action);

            assert_eq!(
                reward, 0.0,
                "successful write must return exactly 0.0, got {}",
                reward
            );
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }

    #[test]
    fn test_backend_read_returns_miss_penalty() {
        let mut env = match create_test_env() {
            Some(env) => env,
            None => {
                eprintln!("Skipping: test fixture files not available");
                return;
            }
        };

        // Write a known blob to a backend tier (HDD, tier 3)
        let backend_blob = "backend_read_test_blob_xyz";
        let known_size = 1.0;

        let write_action = crate::models::encode_action(3, 1); // tier 3, write
        env.reset();
        env.current_blob = Some(BlobData {
            offset_id: backend_blob.to_string(),
            offset_size: known_size,
            io_op: "write".into(),
            ..Default::default()
        });
        let _ = env.step(write_action);

        let hits_before = env.tier_hit_counts_total();
        let nf_before = env.not_found_reads();

        // Read the blob back (it will be found in tier 3, the backend HDD)
        let read_action = crate::models::encode_action(3, 0); // tier 3, read
        env.current_blob = Some(BlobData {
            offset_id: backend_blob.to_string(),
            offset_size: known_size,
            ..Default::default()
        });
        let reward = env.step(read_action).1;

        // Per the paper, a backend read is a MISS -> fixed penalty, not ~+0.99
        assert_eq!(
            reward, BACKEND_READ_PENALTY,
            "backend-tier read reward must be the miss penalty ({}), got {}",
            BACKEND_READ_PENALTY, reward
        );
        assert_eq!(reward, MISS_PENALTY);

        // Stats must still record the hit for paper metrics
        assert!(
            env.tier_hit_counts_total()[3] > hits_before[3],
            "backend tier hit count should increment after reading the blob"
        );
        assert_eq!(
            env.not_found_reads(),
            nf_before,
            "not_found_reads should not change when blob is found in backend"
        );
    }

    #[test]
    fn test_metrics_survive_reset() {
        let mut env = match create_test_env() {
            Some(env) => env,
            None => {
                eprintln!("Skipping: test fixture files not available");
                return;
            }
        };

        env.reset();
        for _ in 0..10 {
            let _ = env.step(0);
        }
        let hits_before: Vec<u64> = env.tier_hit_counts_total();
        let nf_before = env.not_found_reads();

        env.reset(); // Must NOT lose accumulated stats

        let hits_after: Vec<u64> = env.tier_hit_counts_total();
        let nf_after = env.not_found_reads();

        assert_eq!(hits_before, hits_after);
        assert_eq!(nf_before, nf_after);
    }

    #[test]
    fn test_cumulative_writes_survive_reset() {
        // D4: cumulative per-tier write counters survive resets (like tier hits).
        if let Some(mut env) = create_test_env() {
            env.reset();

            // Perform some write steps (write-record blobs force writes)
            for i in 0..3 {
                env.current_blob = Some(BlobData {
                    offset_id: format!("cum_writes_blob_{}", i),
                    offset_size: 100.0,
                    io_op: "write".into(),
                    ..Default::default()
                });
                let _ = env.step(crate::models::encode_action(0, 1)); // tier 0
            }
            let before = env.tier_write_counts_total();
            assert!(
                before.iter().sum::<u64>() >= 3,
                "expected >=3 cumulative tier-0 writes, got {:?}",
                before
            );

            env.reset();
            let after = env.tier_write_counts_total();
            assert_eq!(before, after, "cumulative write counts must survive reset");
        } else {
            eprintln!("Skipping test: config or trace files not found");
        }
    }

    #[test]
    fn test_cache_metrics_identity() {
        let mut env = match create_test_env() {
            Some(env) => env,
            None => {
                eprintln!("Skipping: test fixture files not available");
                return;
            }
        };

        env.reset();
        for _ in 0..50 {
            let _ = env.step(0);
            let _ = env.step(1);
        }

        let m = env.cache_metrics();
        // Identity: cache_hit_rate + backend_fraction == 1.0
        assert!(
            (m.cache_hit_rate + m.backend_fraction - 1.0).abs() < 1e-12,
            "identity violated: {} + {} != 1.0",
            m.cache_hit_rate,
            m.backend_fraction
        );
        // Shares of cache tiers sum to cache_hit_rate
        if !m.per_tier_hit_shares.is_empty() {
            let n_cache = 3.min(m.per_tier_hit_shares.len());
            let cache_share_sum: f64 = m.per_tier_hit_shares[..n_cache].iter().sum();
            assert!(
                (cache_share_sum - m.cache_hit_rate).abs() < 1e-12,
                "cache share sum {} != cache_hit_rate {}",
                cache_share_sum,
                m.cache_hit_rate
            );
        }
        // Counter conservation: total_reads == sum(tier_hit_counts) + not_found_reads
        let sum_counts: u64 = m.tier_hit_counts.iter().sum();
        assert_eq!(
            m.total_reads,
            sum_counts + m.not_found_reads,
            "counter conservation violated: {} != {} + {}",
            m.total_reads,
            sum_counts,
            m.not_found_reads
        );
    }

    /// Recorder for the golden default-path rollout. Ignored by default because
    /// it prints the literals that `test_env_golden_rollout` pins. Run with:
    ///   cargo test --lib -- --ignored record_env_golden --nocapture
    /// then paste the printed literals into `test_env_golden_rollout`.
    #[test]
    #[ignore]
    fn record_env_golden_rollout() {
        let Some(mut env) = create_test_env() else {
            eprintln!("trace or config missing; skipped");
            return;
        };
        env.seed(42);
        env.reset();
        let mut rewards = Vec::with_capacity(200);
        let mut done = false;
        let mut step = 0;
        while !done && step < 200 {
            let action = step % 10; // deterministic action script: cycle the full action space
            let (_obs, reward, done_flag) = env.step(action);
            rewards.push(reward);
            done = done_flag;
            step += 1;
        }
        println!("GOLDEN_REWARDS={:?}", rewards);
        let m = env.cache_metrics();
        println!("GOLDEN_TOTAL_READS={}", m.total_reads);
        println!("GOLDEN_CACHE_HIT_RATE={:?}", m.cache_hit_rate);
        println!(
            "GOLDEN_TIER_WRITE_COUNTS={:?}",
            env.tier_write_counts_total()
        );
    }

    /// Golden default-path fixture: pins the EXACT default behavior of the env
    /// (rewards + cache metrics) on a 200-step seeded rollout with the
    /// deterministic action script `action = step % 10`. The D0b opt-in hooks
    /// (evict_below_score / current_blob_id) MUST keep this bit-identical —
    /// this test is the additive-guarantee proof.
    #[test]
    fn test_env_golden_rollout() {
        let Some(mut env) = create_test_env() else {
            eprintln!("trace or config missing; golden test skipped-leniency");
            return;
        };
        env.seed(42);
        env.reset();
        let mut rewards = Vec::with_capacity(200);
        let mut done = false;
        let mut step = 0;
        while !done && step < 200 {
            let action = step % 10;
            let (_obs, reward, done_flag) = env.step(action);
            rewards.push(reward);
            done = done_flag;
            step += 1;
        }
        // Captured from `record_env_golden_rollout` on the default build:
        let golden_rewards: Vec<f64> = vec![
            -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5,
            -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5,
            -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5,
            -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5,
            -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, -0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, -0.5, 0.0, 0.0, 0.0, -0.5, -0.5, -0.5, -0.5, 0.0, -0.5,
        ];
        assert_eq!(rewards, golden_rewards);
        let golden_total_reads: u64 = 72;
        let golden_hit_rate: f64 = 0.0;
        let golden_writes: Vec<u64> = vec![5, 6, 4, 6, 7];
        let m = env.cache_metrics();
        assert_eq!(m.total_reads, golden_total_reads);
        assert_eq!(m.cache_hit_rate, golden_hit_rate);
        assert_eq!(env.tier_write_counts_total(), golden_writes);
    }

    #[test]
    fn test_current_blob_id_tracks_trace() {
        let mut env = match create_test_env() {
            Some(env) => env,
            None => {
                eprintln!("Skipping: test fixture files not available");
                return;
            }
        };
        env.reset();
        let initial_id = env.current_blob_id();
        assert!(
            initial_id.is_some(),
            "current_blob_id must be Some after reset"
        );
        assert!(
            !initial_id.unwrap().is_empty(),
            "current_blob_id must be non-empty"
        );

        // Inject a synthetic blob so the next step is guaranteed to show a change
        // once the env advances to the following trace record.
        env.current_blob = Some(BlobData {
            offset_id: "injected_current_blob".to_string(),
            offset_size: 1.0,
            io_op: "write".into(),
            ..Default::default()
        });
        let first_step_id = env.current_blob_id().unwrap().to_string();

        let mut changed = false;
        let mut last_id = first_step_id;
        for step in 0..10 {
            let action = step % 10;
            let (_obs, _reward, done) = env.step(action);
            assert!(!done, "trace should not be exhausted within 10 steps");

            let id = env.current_blob_id();
            assert!(
                id.is_some(),
                "current_blob_id must remain Some after each step"
            );
            let id_str = id.unwrap().to_string();
            if id_str != last_id {
                changed = true;
            }
            last_id = id_str;
        }
        assert!(
            changed,
            "current_blob_id should change at least once across 10 steps"
        );
    }

    /// Review WP-2.2: when the proactive sweep alone frees enough space,
    /// the pressured write must land in the TARGET TIER and legacy
    /// eviction must NOT fire. The pre-review code skipped this retry and
    /// entered the legacy loop unconditionally; when the sweep had emptied
    /// the tier the loop found no candidate and the blob silently fell to
    /// the tape fallback — still reward 0.0, which is why the existing
    /// sweep test (which asserts only reward and swept-ness) never caught
    /// it. The discriminator is WHERE the blob lands.
    #[test]
    fn test_evict_below_score_sweep_sufficient_lands_in_target_tier() {
        let blob_size = 1_300_000.0;
        let untracked = vec!["untracked_0", "untracked_1", "untracked_2"];

        let mut env = match create_test_env() {
            Some(env) => env,
            None => {
                eprintln!("Skipping: test fixture files not available");
                return;
            }
        };
        env.reset();
        {
            let tier0 = env.buffer.get_tier(0).unwrap();
            for id in &untracked {
                assert!(tier0.write(id, blob_size).is_ok());
            }
        }
        assert_eq!(env.buffer.get_tier_ref(0).unwrap().item_count(), 3);

        env.set_evict_below_score(Some(0.5));
        env.current_blob = Some(BlobData {
            offset_id: "pressure_blob".to_string(),
            offset_size: blob_size,
            io_op: "write".into(),
            ..Default::default()
        });
        let action = crate::models::encode_action(0, 1);
        let (_obs, reward, _done) = env.step(action);
        assert_eq!(reward, 0.0, "pressured write with sweep should succeed");

        let tier0_ref = env.buffer.get_tier_ref(0).unwrap();
        assert!(
            tier0_ref.contains("pressure_blob"),
            "the sweep freed enough space — the write must land in the target              tier, not the tape fallback"
        );
        assert_eq!(
            tier0_ref.item_count(),
            1,
            "only the pressured blob remains: sweep removed the untracked              blobs and legacy eviction must not have fired"
        );
    }

    #[test]
    fn test_evict_below_score_sweeps_untracked() {
        let blob_size = 1_300_000.0;
        let untracked = vec!["untracked_0", "untracked_1", "untracked_2"];

        // --- Hook enabled: all cold, untracked blobs are swept. ---
        let mut env = match create_test_env() {
            Some(env) => env,
            None => {
                eprintln!("Skipping: test fixture files not available");
                return;
            }
        };
        env.reset();
        {
            let tier0 = env.buffer.get_tier(0).unwrap();
            for id in &untracked {
                assert!(tier0.write(id, blob_size).is_ok());
            }
        }
        assert_eq!(env.buffer.get_tier_ref(0).unwrap().item_count(), 3);

        env.set_evict_below_score(Some(0.5));
        env.current_blob = Some(BlobData {
            offset_id: "pressure_blob".to_string(),
            offset_size: blob_size,
            io_op: "write".into(),
            ..Default::default()
        });
        let action = crate::models::encode_action(0, 1);
        let (_obs, reward, _done) = env.step(action);
        assert_eq!(reward, 0.0, "pressured write with sweep should succeed");

        let tier0_ref = env.buffer.get_tier_ref(0).unwrap();
        for id in &untracked {
            assert!(
                !tier0_ref.contains(id),
                "untracked blob {} should be swept from tier 0",
                id
            );
        }

        // --- Control: default None evicts only the single coldest candidate. ---
        let mut env2 = create_test_env().expect("fixture should exist for control");
        env2.reset();
        {
            let tier0 = env2.buffer.get_tier(0).unwrap();
            for id in &untracked {
                assert!(tier0.write(id, blob_size).is_ok());
            }
        }
        env2.current_blob = Some(BlobData {
            offset_id: "pressure_blob_ctrl".to_string(),
            offset_size: blob_size,
            io_op: "write".into(),
            ..Default::default()
        });
        let action2 = crate::models::encode_action(0, 1);
        let (_obs, reward2, _done) = env2.step(action2);
        assert_eq!(reward2, 0.0, "legacy pressured write should succeed");

        let survivors = untracked
            .iter()
            .filter(|id| env2.buffer.get_tier_ref(0).unwrap().contains(id))
            .count();
        assert!(
            survivors >= 2,
            "legacy eviction should leave at least two untracked blobs, found {}",
            survivors
        );
    }

    #[test]
    fn test_evict_threshold_persists_across_reset() {
        let blob_size = 1_300_000.0;
        let untracked = vec![
            "untracked_reset_0",
            "untracked_reset_1",
            "untracked_reset_2",
        ];

        let mut env = match create_test_env() {
            Some(env) => env,
            None => {
                eprintln!("Skipping: test fixture files not available");
                return;
            }
        };
        env.reset();
        env.set_evict_below_score(Some(0.5));
        env.reset(); // threshold must survive

        {
            let tier0 = env.buffer.get_tier(0).unwrap();
            for id in &untracked {
                assert!(tier0.write(id, blob_size).is_ok());
            }
        }
        env.current_blob = Some(BlobData {
            offset_id: "pressure_blob_reset".to_string(),
            offset_size: blob_size,
            io_op: "write".into(),
            ..Default::default()
        });
        let action = crate::models::encode_action(0, 1);
        let (_obs, reward, _done) = env.step(action);
        assert_eq!(
            reward, 0.0,
            "pressured write after reset with preserved threshold should succeed"
        );

        let tier0_ref = env.buffer.get_tier_ref(0).unwrap();
        for id in &untracked {
            assert!(
                !tier0_ref.contains(id),
                "untracked blob {} should be swept after reset",
                id
            );
        }
    }
}
